"""Full MNIST (15 epochs) & scaling benchmark for FloatBitAPOptimizer and fp16/bf16 PackedBoolAP."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms

from gray_ap import (
    FloatBitAPOptimizer,
    PackedBoolAPOptimizer,
    build_mlp,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_mnist_tensors(
    data_dir: Path,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    tfm = transforms.ToTensor()
    train_ds = datasets.MNIST(root=str(data_dir), train=True, download=True, transform=tfm)
    test_ds = datasets.MNIST(root=str(data_dir), train=False, download=True, transform=tfm)

    train_x = train_ds.data.to(torch.float32).unsqueeze(1) / 255.0
    train_y = train_ds.targets.to(torch.long)
    test_x = test_ds.data.to(torch.float32).unsqueeze(1) / 255.0
    test_y = test_ds.targets.to(torch.long)
    return train_x, train_y, test_x, test_y


def iter_batches(x: torch.Tensor, y: torch.Tensor, batch_size: int, shuffle: bool):
    n = int(x.shape[0])
    if shuffle:
        perm = torch.randperm(n, device=x.device)
        x = x[perm]
        y = y[perm]
    for start in range(0, n, batch_size):
        yield x[start : start + batch_size], y[start : start + batch_size]


@torch.no_grad()
def evaluate_accuracy(
    model: nn.Module, test_x: torch.Tensor, test_y: torch.Tensor, batch_size: int = 1024
) -> float:
    was_training = model.training
    model.eval()
    correct = 0
    total = int(test_y.shape[0])
    for x, y in iter_batches(test_x, test_y, batch_size=batch_size, shuffle=False):
        logits = model(x)
        correct += int((logits.argmax(dim=-1) == y).sum().item())
    if was_training:
        model.train()
    return correct / max(total, 1)


def select_device(requested: str = "auto") -> tuple[torch.device, dict]:
    if requested != "auto":
        return torch.device(requested), {"selected_device": requested}
    if torch.backends.mps.is_available():
        return torch.device("mps"), {"mps_available": True, "selected_device": "mps"}
    if torch.cuda.is_available():
        return torch.device("cuda"), {"cuda_available": True, "selected_device": "cuda"}
    return torch.device("cpu"), {"mps_available": False, "cuda_available": False, "selected_device": "cpu"}


def _sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _release_mps(device: torch.device) -> None:
    gc.collect()
    if device.type == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def run_bp_baseline(
    name: str,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    device: torch.device,
    *,
    compute_dtype: torch.dtype = torch.float32,
    eps: float = 1e-8,
    batch_size: int,
    epochs: int,
    seed: int,
    hidden_dims: tuple[int, ...] = (500, 500),
    lr: float = 1e-3,
) -> dict:
    set_seed(seed)
    model = build_mlp(
        in_dim=784,
        hidden_dims=hidden_dims,
        num_classes=10,
        activation="relu",
    ).to(device=device, dtype=compute_dtype)
    opt = torch.optim.Adam(model.parameters(), lr=lr, eps=eps)
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    extra_bytes = param_bytes * 2  # Adam m + v states

    tx_in = train_x.to(compute_dtype)
    vx_in = test_x.to(compute_dtype)
    history: list[dict] = []
    best_acc = 0.0
    total_train_sec = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        _sync_device(device)
        t0 = time.perf_counter()
        loss_sum_t = torch.zeros((), device=device, dtype=torch.float32)
        correct_t = torch.zeros((), device=device, dtype=torch.int64)
        total = 0

        for x, y in iter_batches(tx_in, train_y, batch_size=batch_size, shuffle=True):
            opt.zero_grad()
            logits = model(x)
            loss = F.cross_entropy(logits.float(), y)
            loss.backward()
            opt.step()

            bs = int(y.shape[0])
            loss_sum_t = loss_sum_t + loss.detach() * bs
            correct_t = correct_t + (logits.argmax(dim=-1) == y).sum()
            total += bs

        _sync_device(device)
        epoch_sec = time.perf_counter() - t0
        total_train_sec += epoch_sec

        loss_val = float(loss_sum_t.item())
        correct_val = int(correct_t.item())
        test_acc = evaluate_accuracy(model, vx_in, test_y)
        best_acc = max(best_acc, test_acc)

        rec = {
            "epoch": epoch,
            "train_loss": round(loss_val / total, 5),
            "train_acc": round(correct_val / total, 5),
            "test_acc": round(test_acc, 5),
            "avg_flip_rate": 0.0,
            "epoch_sec": round(epoch_sec, 4),
        }
        history.append(rec)
        print(
            f"[{name}] ep {epoch:2d}/{epochs} | loss={rec['train_loss']:.4f} "
            f"train={rec['train_acc']:.4f} test={rec['test_acc']:.4f} ({epoch_sec:.3f}s)",
            flush=True,
        )

    steady_secs = [float(r["epoch_sec"]) for r in history[1:]] or [total_train_sec / epochs]
    dt_str = str(compute_dtype).replace("torch.", "")
    out = {
        "name": name,
        "kind": "bp_adam",
        "weight_dtype": dt_str,
        "compute_dtype": dt_str,
        "mode": "adam",
        "state_bytes": extra_bytes,
        "extra_state_bytes": extra_bytes,
        "state_mb": round(extra_bytes / (1024 * 1024), 4),
        "extra_state_mb": round(extra_bytes / (1024 * 1024), 4),
        "final_test_acc": history[-1]["test_acc"],
        "best_test_acc": round(best_acc, 5),
        "total_train_sec": round(total_train_sec, 3),
        "avg_epoch_sec": round(total_train_sec / epochs, 4),
        "steady_epoch_sec": round(sum(steady_secs) / len(steady_secs), 4),
        "history": history,
    }
    del model, opt, tx_in, vx_in
    _release_mps(device)
    return out


def run_ap_experiment(
    name: str,
    kind: str,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    device: torch.device,
    *,
    compute_dtype: torch.dtype,
    batch_size: int,
    epochs: int,
    seed: int,
    hidden_dims: tuple[int, ...] = (500, 500),
    opt_kwargs: dict,
) -> dict:
    set_seed(seed)
    model = build_mlp(
        in_dim=784,
        hidden_dims=hidden_dims,
        num_classes=10,
        activation="relu",
    ).to(device=device, dtype=compute_dtype)

    if kind == "float_ap":
        opt = FloatBitAPOptimizer(model, seed=seed, **opt_kwargs)
        weight_dtype_str = str(opt.float_dtype).replace("torch.", "")
        mode_str = f"{opt.update_mode} ({opt.bit_rate_mode})" if opt.update_mode == "bitflip" else (
            f"ordered_ulp (step={opt.ulp_step})" if opt.flip_rule == "io_majority" else f"ulp_stoch (step={opt.ulp_step})"
        )
        state_bytes = opt.state_memory_bytes()
        extra_bytes = opt.extra_state_memory_bytes()
    else:
        opt = PackedBoolAPOptimizer(model, seed=seed, **opt_kwargs)
        weight_dtype_str = str(opt.pack_dtype).replace("torch.", "")
        mode_str = f"{opt.encoding} / {opt.flip_sampling}"
        state_bytes = opt.state_memory_bytes()
        extra_bytes = state_bytes

    tx_in = train_x.to(compute_dtype)
    vx_in = test_x.to(compute_dtype)
    history: list[dict] = []
    best_acc = 0.0
    total_train_sec = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        _sync_device(device)
        t0 = time.perf_counter()
        loss_sum_t = torch.zeros((), device=device, dtype=torch.float32)
        correct_t = torch.zeros((), device=device, dtype=torch.int64)
        total = 0
        epoch_flips_t = torch.zeros((), device=device, dtype=torch.int64)
        epoch_units_total = 0

        with torch.no_grad():
            for x, y in iter_batches(tx_in, train_y, batch_size=batch_size, shuffle=True):
                logits = model(x)
                loss = F.cross_entropy(logits.float(), y)
                opt.step(logits=logits, target=y)

                bs = int(y.shape[0])
                loss_sum_t = loss_sum_t + loss.detach() * bs
                correct_t = correct_t + (logits.argmax(dim=-1) == y).sum()
                total += bs
                epoch_flips_t = epoch_flips_t + opt._last_step_flips_t
                epoch_units_total += opt.last_step_total_bits

        _sync_device(device)
        epoch_sec = time.perf_counter() - t0
        total_train_sec += epoch_sec

        loss_val = float(loss_sum_t.item())
        correct_val = int(correct_t.item())
        test_acc = evaluate_accuracy(model, vx_in, test_y)
        best_acc = max(best_acc, test_acc)
        avg_flip_rate = float(epoch_flips_t.item()) / max(epoch_units_total, 1)

        rec = {
            "epoch": epoch,
            "train_loss": round(loss_val / total, 5),
            "train_acc": round(correct_val / total, 5),
            "test_acc": round(test_acc, 5),
            "avg_flip_rate": round(avg_flip_rate, 6),
            "epoch_sec": round(epoch_sec, 4),
        }
        history.append(rec)
        print(
            f"[{name}] ep {epoch:2d}/{epochs} | loss={rec['train_loss']:.4f} "
            f"train={rec['train_acc']:.4f} test={rec['test_acc']:.4f} "
            f"rate={rec['avg_flip_rate']:.5f} ({epoch_sec:.3f}s)",
            flush=True,
        )

    opt.remove_hooks()
    steady_secs = [float(r["epoch_sec"]) for r in history[1:]] or [total_train_sec / epochs]
    out = {
        "name": name,
        "kind": kind,
        "weight_dtype": weight_dtype_str,
        "compute_dtype": str(compute_dtype).replace("torch.", ""),
        "mode": mode_str,
        "state_bytes": state_bytes,
        "extra_state_bytes": extra_bytes,
        "state_mb": round(state_bytes / (1024 * 1024), 4),
        "extra_state_mb": round(extra_bytes / (1024 * 1024), 4),
        "final_test_acc": history[-1]["test_acc"],
        "best_test_acc": round(best_acc, 5),
        "total_train_sec": round(total_train_sec, 3),
        "avg_epoch_sec": round(total_train_sec / epochs, 4),
        "steady_epoch_sec": round(sum(steady_secs) / len(steady_secs), 4),
        "history": history,
    }
    del model, opt, tx_in, vx_in
    _release_mps(device)
    return out


def _bench_scaling_cell(
    method: str,
    depth: int,
    width: int,
    batch_size: int,
    device: torch.device,
    *,
    warmup: int = 10,
    iters: int = 30,
) -> dict:
    in_dim = 784
    num_classes = 10
    hidden_dims = (width,) * max(depth - 1, 0)
    set_seed(42)

    if method == "bp_adam_fp32":
        compute_dt = torch.float32
    elif method in ("bf16_ulp",):
        compute_dt = torch.bfloat16
    elif method in ("fp32_ulp",):
        compute_dt = torch.float32
    else:
        compute_dt = torch.float16

    model = build_mlp(
        in_dim=in_dim, hidden_dims=hidden_dims, num_classes=num_classes, activation="relu"
    ).to(device=device, dtype=compute_dt)
    num_params = sum(p.numel() for p in model.parameters())
    x = torch.rand(batch_size, in_dim, device=device, dtype=compute_dt)
    y = torch.randint(0, num_classes, (batch_size,), device=device)

    hook_opt = None
    try:
        if method in ("bp_adam_fp32", "bp_adam_fp16"):
            eps = 1e-4 if compute_dt == torch.float16 else 1e-8
            opt = torch.optim.Adam(model.parameters(), lr=1e-3, eps=eps)
            extra_bytes = sum(p.numel() * p.element_size() for p in model.parameters()) * 2

            def step_fn():
                opt.zero_grad()
                logits = model(x)
                loss = F.cross_entropy(logits.float(), y)
                loss.backward()
                opt.step()

        elif method == "fp8_ulp_fp16fwd":
            hook_opt = FloatBitAPOptimizer(
                model, float_dtype=torch.float8_e4m3fn, update_mode="ordered_ulp", flip_prob=2.0, seed=42
            )
            extra_bytes = hook_opt.extra_state_memory_bytes()
        elif method == "fp16_ulp":
            hook_opt = FloatBitAPOptimizer(
                model, float_dtype=torch.float16, update_mode="ordered_ulp", flip_prob=2.0, seed=42
            )
            extra_bytes = hook_opt.extra_state_memory_bytes()
        elif method == "bf16_ulp":
            hook_opt = FloatBitAPOptimizer(
                model, float_dtype=torch.bfloat16, update_mode="ordered_ulp", flip_prob=2.0, seed=42
            )
            extra_bytes = hook_opt.extra_state_memory_bytes()
        elif method == "fp32_ulp":
            hook_opt = FloatBitAPOptimizer(
                model, float_dtype=torch.float32, update_mode="ordered_ulp", flip_prob=2.0, seed=42
            )
            extra_bytes = hook_opt.extra_state_memory_bytes()
        elif method == "fp16_bitflip":
            hook_opt = FloatBitAPOptimizer(
                model, float_dtype=torch.float16, update_mode="bitflip", flip_prob=0.05, seed=42
            )
            extra_bytes = hook_opt.extra_state_memory_bytes()
        else:
            # u8_sp_fp16fwd, u16_sp_fp16fwd, u32_sp_fp16fwd
            dt_tag = method.split("_")[0]
            pack_dt = {"u8": torch.uint8, "u16": torch.uint16, "u32": torch.uint32}[dt_tag]
            nb = {"u8": 8, "u16": 16, "u32": 32}[dt_tag]
            fp = {"u8": 0.25, "u16": 0.08, "u32": 0.04}[dt_tag]
            hook_opt = PackedBoolAPOptimizer(
                model,
                pack_dtype=pack_dt,
                n_bits=nb,
                encoding="popcount",
                flip_sampling="sparse_1bit",
                flip_prob=fp,
                seed=42,
            )
            extra_bytes = hook_opt.state_memory_bytes()

        if hook_opt is not None:
            def step_fn():
                with torch.no_grad():
                    logits = model(x)
                    hook_opt.step(logits=logits, target=y)

        for _ in range(warmup):
            step_fn()
        _sync_device(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            step_fn()
        _sync_device(device)
        ms_per_step = (time.perf_counter() - t0) / iters * 1000.0
        result = {
            "method": method,
            "status": "ok",
            "ms_per_step": round(ms_per_step, 4),
            "extra_mb": round(extra_bytes / (1024 * 1024), 3),
            "num_params": num_params,
        }
    except RuntimeError as exc:
        result = {
            "method": method,
            "status": f"error:{exc.__class__.__name__}",
            "error": str(exc)[:120],
            "ms_per_step": None,
            "extra_mb": None,
            "num_params": num_params,
        }
    finally:
        if hook_opt is not None:
            hook_opt.remove_hooks()
        del model, x, y
        _release_mps(device)

    return result


def run_scaling_benchmark(device: torch.device, *, warmup: int = 10, iters: int = 30) -> dict:
    methods = [
        "bp_adam_fp32",
        "bp_adam_fp16",
        "fp8_ulp_fp16fwd",
        "fp16_ulp",
        "bf16_ulp",
        "fp32_ulp",
        "fp16_bitflip",
        "u8_sp_fp16fwd",
        "u16_sp_fp16fwd",
        "u32_sp_fp16fwd",
    ]
    sweeps_spec = {
        "depth_sweep": [(d, 512, 128) for d in (3, 8, 24, 48)],
        "width_sweep": [(4, w, 128) for w in (256, 512, 1024, 2048, 4096)],
        "batch_sweep": [(4, 1024, b) for b in (128, 512, 2048, 4096)],
    }

    scaling_out: dict[str, list[dict]] = {}
    for sweep_name, configs in sweeps_spec.items():
        print(f"\n=== Scaling Benchmark: {sweep_name} ===", flush=True)
        rows = []
        for depth, width, bs in configs:
            cells: dict[str, dict] = {}
            for m in methods:
                cells[m] = _bench_scaling_cell(
                    m, depth, width, bs, device, warmup=warmup, iters=iters
                )
            bp32_ms = cells["bp_adam_fp32"]["ms_per_step"]
            bp16_ms = cells["bp_adam_fp16"]["ms_per_step"]
            parts = [
                f"{k}={cells[k]['ms_per_step']:.2f}ms"
                if cells[k]["ms_per_step"] is not None
                else f"{k}=ERR"
                for k in ("bp_adam_fp32", "bp_adam_fp16", "fp16_ulp", "fp8_ulp_fp16fwd", "fp32_ulp", "u8_sp_fp16fwd")
            ]
            print(f"  L={depth:2d} H={width:4d} N={bs:4d} | " + " | ".join(parts), flush=True)
            rows.append(
                {
                    "depth": depth,
                    "width": width,
                    "batch_size": bs,
                    "num_params": cells["bp_adam_fp32"]["num_params"],
                    "bp_fp32_ms": bp32_ms,
                    "bp_fp16_ms": bp16_ms,
                    "results": cells,
                }
            )
        scaling_out[sweep_name] = rows
    return scaling_out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MNIST 15-epoch + scaling benchmark for FloatBitAP and fp16/bf16 PackedBoolAP"
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--output", type=Path, default=Path("results/mnist_float_ap_results.json")
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--skip-mnist", action="store_true")
    parser.add_argument("--skip-scaling", action="store_true")
    args = parser.parse_args()

    device, device_info = select_device(args.device)
    print(f"Device info: {device_info}", flush=True)

    train_x_cpu, train_y_cpu, test_x_cpu, test_y_cpu = load_mnist_tensors(args.data_dir)
    train_x = train_x_cpu.to(device)
    train_y = train_y_cpu.to(device)
    test_x = test_x_cpu.to(device)
    test_y = test_y_cpu.to(device)

    experiments: list[dict] = []
    if not args.skip_mnist:
        print("\n=== Part A: MNIST 15-epoch Training Speed & Accuracy (22 configs) ===", flush=True)
        bp_specs = [
            ("bp_adam_fp32", torch.float32, 1e-8),
            ("bp_adam_fp16", torch.float16, 1e-4),
            ("bp_adam_bf16", torch.bfloat16, 1e-5),
        ]
        for name, cdt, eps in bp_specs:
            experiments.append(
                run_bp_baseline(
                    name, train_x, train_y, test_x, test_y, device,
                    compute_dtype=cdt, eps=eps, batch_size=args.batch_size,
                    epochs=args.epochs, seed=args.seed,
                )
            )

        ap_specs = [
            # FloatBitAP ordered_ulp
            ("fp8_ulp_fp32fwd", "float_ap", torch.float32, dict(float_dtype="float8_e4m3fn", update_mode="ordered_ulp", flip_prob=2.0, ulp_step=1)),
            ("fp8_ulp_fp16fwd", "float_ap", torch.float16, dict(float_dtype="float8_e4m3fn", update_mode="ordered_ulp", flip_prob=2.0, ulp_step=1)),
            ("fp16_ulp_inplace", "float_ap", torch.float16, dict(float_dtype="float16", update_mode="ordered_ulp", flip_prob=2.0, ulp_step=64)),
            ("fp16_ulp_stoch_inplace", "float_ap", torch.float16, dict(float_dtype="float16", update_mode="ordered_ulp", flip_rule="io_stochastic", flip_prob=1.0, ulp_step=64)),
            ("bf16_ulp_inplace", "float_ap", torch.bfloat16, dict(float_dtype="bfloat16", update_mode="ordered_ulp", flip_prob=2.0, ulp_step=8)),
            ("fp32_ulp_inplace", "float_ap", torch.float32, dict(float_dtype="float32", update_mode="ordered_ulp", flip_prob=2.0, ulp_step=1 << 19)),
            # FloatBitAP bitflip
            ("fp8_bitflip_unif_fp16fwd", "float_ap", torch.float16, dict(float_dtype="float8_e4m3fn", update_mode="bitflip", bit_rate_mode="uniform", flip_prob=0.10)),
            ("fp8_bitflip_exp_fp32fwd", "float_ap", torch.float32, dict(float_dtype="float8_e4m3fn", update_mode="bitflip", bit_rate_mode="exp", flip_prob=1.5)),
            ("fp16_bitflip_unif_inplace", "float_ap", torch.float16, dict(float_dtype="float16", update_mode="bitflip", bit_rate_mode="uniform", flip_prob=0.05)),
            ("bf16_bitflip_unif_inplace", "float_ap", torch.bfloat16, dict(float_dtype="bfloat16", update_mode="bitflip", bit_rate_mode="uniform", flip_prob=0.05)),
            ("fp32_bitflip_unif_inplace", "float_ap", torch.float32, dict(float_dtype="float32", update_mode="bitflip", bit_rate_mode="uniform", flip_prob=0.03)),
            # PackedBoolAP with native fp16 compute vs fp32 compute
            ("u8_pop8_sp_fp16fwd", "packed", torch.float16, dict(pack_dtype="uint8", n_bits=8, encoding="popcount", flip_sampling="sparse_1bit", flip_prob=0.25)),
            ("u8_red8_sp_fp16fwd", "packed", torch.float16, dict(pack_dtype="uint8", n_bits=8, encoding="redundant", flip_sampling="sparse_1bit", flip_prob=0.10)),
            ("u16_pop16_sp_fp16fwd", "packed", torch.float16, dict(pack_dtype="uint16", n_bits=16, encoding="popcount", flip_sampling="sparse_1bit", flip_prob=0.08)),
            ("u32_pop32_sp_fp16fwd", "packed", torch.float16, dict(pack_dtype="uint32", n_bits=32, encoding="popcount", flip_sampling="sparse_1bit", flip_prob=0.04)),
            ("u32_red32_invw_sp_fp16fwd", "packed", torch.float16, dict(pack_dtype="uint32", n_bits=32, encoding="redundant", bit_rate_mode="inv_weight", flip_sampling="sparse_1bit", flip_prob=0.12)),
            ("u8_pop8_sp_fp32fwd", "packed", torch.float32, dict(pack_dtype="uint8", n_bits=8, encoding="popcount", flip_sampling="sparse_1bit", flip_prob=0.25)),
            ("u16_pop16_sp_fp32fwd", "packed", torch.float32, dict(pack_dtype="uint16", n_bits=16, encoding="popcount", flip_sampling="sparse_1bit", flip_prob=0.08)),
            ("u32_pop32_sp_fp32fwd", "packed", torch.float32, dict(pack_dtype="uint32", n_bits=32, encoding="popcount", flip_sampling="sparse_1bit", flip_prob=0.04)),
        ]
        for name, kind, cdt, kw in ap_specs:
            experiments.append(
                run_ap_experiment(
                    name, kind, train_x, train_y, test_x, test_y, device,
                    compute_dtype=cdt, batch_size=args.batch_size,
                    epochs=args.epochs, seed=args.seed, opt_kwargs=kw,
                )
            )

    scaling = {} if args.skip_scaling else run_scaling_benchmark(device)

    payload = {
        "device_info": device_info,
        "experiments": experiments,
        "scaling": scaling,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved results to {args.output}", flush=True)


if __name__ == "__main__":
    main()
