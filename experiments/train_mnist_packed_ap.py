"""Full MNIST (15 epochs) & scaling benchmark for uint8 / uint16 / uint32 bit-packed AP."""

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
    BoolFlipAPOptimizer,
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
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    # Adam keeps m + v fp32 moments (8 B/param) + grad (4 B/param)
    state_bytes = param_bytes * 2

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

        for x, y in iter_batches(train_x, train_y, batch_size=batch_size, shuffle=True):
            opt.zero_grad()
            logits = model(x)
            loss = F.cross_entropy(logits, y)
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
        test_acc = evaluate_accuracy(model, test_x, test_y)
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
    out = {
        "name": name,
        "kind": "bp_adam",
        "pack_dtype": "float32",
        "encoding": "float32",
        "flip_sampling": "adam",
        "n_bits": 32,
        "state_bytes": state_bytes,
        "state_mb": round(state_bytes / (1024 * 1024), 4),
        "config": {
            "hidden_dims": list(hidden_dims),
            "lr": lr,
            "seed": seed,
            "epochs": epochs,
            "batch_size": batch_size,
        },
        "final_test_acc": history[-1]["test_acc"],
        "best_test_acc": round(best_acc, 5),
        "total_train_sec": round(total_train_sec, 3),
        "avg_epoch_sec": round(total_train_sec / epochs, 4),
        "steady_epoch_sec": round(sum(steady_secs) / len(steady_secs), 4),
        "history": history,
    }
    del model, opt
    _release_mps(device)
    return out


def run_bool_or_packed_experiment(
    name: str,
    kind: str,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    device: torch.device,
    *,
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
    ).to(device)

    if kind == "bool3d":
        opt = BoolFlipAPOptimizer(model, seed=seed, **opt_kwargs)
        state_bytes = sum(
            int(opt.state[p]["bits"].numel()) * int(opt.state[p]["bits"].element_size())
            for p in model.parameters()
        )
        pack_dtype_str = "bool3d"
        flip_sampling_str = "bool3d"
    else:
        opt = PackedBoolAPOptimizer(model, seed=seed, **opt_kwargs)
        state_bytes = opt.state_memory_bytes()
        pack_dtype_str = str(opt.pack_dtype).replace("torch.", "")
        flip_sampling_str = opt.flip_sampling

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
        epoch_bits_total = 0

        with torch.no_grad():
            for x, y in iter_batches(train_x, train_y, batch_size=batch_size, shuffle=True):
                logits = model(x)
                loss = F.cross_entropy(logits, y)
                opt.step(logits=logits, target=y)

                bs = int(y.shape[0])
                loss_sum_t = loss_sum_t + loss.detach() * bs
                correct_t = correct_t + (logits.argmax(dim=-1) == y).sum()
                total += bs
                epoch_flips_t = epoch_flips_t + opt._last_step_flips_t
                epoch_bits_total += opt.last_step_total_bits

        _sync_device(device)
        epoch_sec = time.perf_counter() - t0
        total_train_sec += epoch_sec

        loss_val = float(loss_sum_t.item())
        correct_val = int(correct_t.item())
        test_acc = evaluate_accuracy(model, test_x, test_y)
        best_acc = max(best_acc, test_acc)
        avg_flip_rate = float(epoch_flips_t.item()) / max(epoch_bits_total, 1)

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
            f"flip={rec['avg_flip_rate']:.5f} ({epoch_sec:.3f}s)",
            flush=True,
        )

    opt.remove_hooks()
    steady_secs = [float(r["epoch_sec"]) for r in history[1:]] or [total_train_sec / epochs]
    out = {
        "name": name,
        "kind": kind,
        "pack_dtype": pack_dtype_str,
        "encoding": opt.encoding,
        "flip_sampling": flip_sampling_str,
        "flip_rule": opt.flip_rule,
        "bit_rate_mode": opt.bit_rate_mode,
        "use_parity_wire": opt.use_parity_wire,
        "n_bits": opt.n_bits,
        "flip_prob": opt.flip_prob,
        "state_bytes": state_bytes,
        "state_mb": round(state_bytes / (1024 * 1024), 4),
        "final_test_acc": history[-1]["test_acc"],
        "best_test_acc": round(best_acc, 5),
        "total_train_sec": round(total_train_sec, 3),
        "avg_epoch_sec": round(total_train_sec / epochs, 4),
        "steady_epoch_sec": round(sum(steady_secs) / len(steady_secs), 4),
        "history": history,
    }
    del model, opt
    _release_mps(device)
    return out


def _bench_one_scaling_cell(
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
    model = build_mlp(in_dim=in_dim, hidden_dims=hidden_dims, num_classes=num_classes, activation="relu").to(device)
    num_params = sum(p.numel() for p in model.parameters())
    largest_layer = max(p.numel() for p in model.parameters())

    # Estimate working bytes to prevent catastrophic swap on 16GB unified memory
    if method.startswith("bool3d_"):
        nb = int(method.split("pop")[1])
        est_peak_bytes = num_params * nb + largest_layer * nb * 8
        if est_peak_bytes > 3_200_000_000:
            del model
            _release_mps(device)
            return {
                "method": method,
                "status": "skipped_memory_guard",
                "ms_per_step": None,
                "state_mb": round((num_params * nb) / (1024 * 1024), 3),
                "est_peak_mb": round(est_peak_bytes / (1024 * 1024), 1),
            }

    x = torch.rand(batch_size, in_dim, device=device, dtype=torch.float32)
    y = torch.randint(0, num_classes, (batch_size,), device=device)

    try:
        if method == "bp_adam":
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            state_bytes = num_params * 8
            def step_fn():
                opt.zero_grad()
                logits = model(x)
                loss = F.cross_entropy(logits, y)
                loss.backward()
                opt.step()
            hook_opt = None
        elif method.startswith("bool3d_pop"):
            nb = int(method.split("pop")[1])
            hook_opt = BoolFlipAPOptimizer(
                model, n_bits=nb, encoding="popcount", hidden_io="routed", flip_prob=0.25, seed=42
            )
            state_bytes = num_params * nb
            def step_fn():
                with torch.no_grad():
                    logits = model(x)
                    hook_opt.step(logits=logits, target=y)
        else:
            # e.g. u8_sparse, u16_sparse, u32_sparse, u8_dyadic, u16_dyadic, u32_dyadic
            dt_tag, samp_tag = method.split("_")
            pack_dt = {"u8": torch.uint8, "u16": torch.uint16, "u32": torch.uint32}[dt_tag]
            nb = {"u8": 8, "u16": 16, "u32": 32}[dt_tag]
            samp = "sparse_1bit" if samp_tag == "sparse" else "exact_dyadic"
            hook_opt = PackedBoolAPOptimizer(
                model,
                pack_dtype=pack_dt,
                n_bits=nb,
                encoding="popcount",
                flip_sampling=samp,
                dyadic_bits=10,
                hidden_io="routed",
                flip_prob=0.25,
                seed=42,
            )
            state_bytes = hook_opt.state_memory_bytes()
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
            "state_mb": round(state_bytes / (1024 * 1024), 3),
            "num_params": num_params,
        }
    except RuntimeError as exc:
        result = {
            "method": method,
            "status": f"error:{exc.__class__.__name__}",
            "error": str(exc)[:120],
            "ms_per_step": None,
            "state_mb": None,
            "num_params": num_params,
        }
    finally:
        if "hook_opt" in locals() and hook_opt is not None:
            hook_opt.remove_hooks()
        del model
        _release_mps(device)

    return result


def run_scaling_benchmark(device: torch.device, *, warmup: int = 10, iters: int = 30) -> dict:
    methods = [
        "bp_adam",
        "u8_sparse",
        "u16_sparse",
        "u32_sparse",
        "u8_dyadic",
        "u16_dyadic",
        "u32_dyadic",
        "bool3d_pop8",
        "bool3d_pop16",
        "bool3d_pop32",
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
                res = _bench_one_scaling_cell(
                    m, depth, width, bs, device, warmup=warmup, iters=iters
                )
                cells[m] = res
            bp_ms = cells["bp_adam"]["ms_per_step"]
            summary_parts = [
                f"{m}={cells[m]['ms_per_step']:.2f}ms"
                if cells[m]["ms_per_step"] is not None
                else f"{m}=SKIP"
                for m in ("bp_adam", "u8_sparse", "u16_sparse", "u32_sparse", "bool3d_pop8")
            ]
            print(
                f"  L={depth:2d} H={width:4d} N={bs:4d} | " + " | ".join(summary_parts),
                flush=True,
            )
            num_params = cells["bp_adam"]["num_params"]
            rows.append(
                {
                    "depth": depth,
                    "width": width,
                    "batch_size": bs,
                    "num_params": num_params,
                    "bp_ms": bp_ms,
                    "results": cells,
                }
            )
        scaling_out[sweep_name] = rows
    return scaling_out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MNIST 15-epoch + scaling benchmark for uint8/uint16/uint32 packed AP"
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--output", type=Path, default=Path("results/mnist_packed_ap_results.json")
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
        print("\n=== Part A: MNIST 15-epoch Training Speed & Accuracy ===", flush=True)
        # 1. BP + Adam baseline
        experiments.append(
            run_bp_baseline(
                "bp_adam_fp32",
                train_x,
                train_y,
                test_x,
                test_y,
                device,
                batch_size=args.batch_size,
                epochs=args.epochs,
                seed=args.seed,
            )
        )

        # 2. Unpacked 3D bool baselines
        bool3d_specs = [
            ("bool3d_pop8", dict(n_bits=8, encoding="popcount", flip_rule="io_majority", hidden_io="routed", flip_prob=0.25)),
            ("bool3d_pop16", dict(n_bits=16, encoding="popcount", flip_rule="io_majority", hidden_io="routed", flip_prob=0.25)),
            ("bool3d_pop32", dict(n_bits=32, encoding="popcount", flip_rule="io_majority", hidden_io="routed", flip_prob=0.25)),
        ]
        for name, kw in bool3d_specs:
            experiments.append(
                run_bool_or_packed_experiment(
                    name, "bool3d", train_x, train_y, test_x, test_y, device,
                    batch_size=args.batch_size, epochs=args.epochs, seed=args.seed, opt_kwargs=kw
                )
            )

        # 3. Bit-packed uint8 / uint16 / uint32 variants + fixed-8bit container dtype ablation
        packed_specs = [
            # uint8 (1 B/weight)
            ("u8_pop8_sparse", dict(pack_dtype="uint8", n_bits=8, encoding="popcount", flip_rule="io_majority", flip_sampling="sparse_1bit", bit_rate_mode="uniform", hidden_io="routed", flip_prob=0.25)),
            ("u8_pop8_dyadic", dict(pack_dtype="uint8", n_bits=8, encoding="popcount", flip_rule="io_majority", flip_sampling="exact_dyadic", dyadic_bits=10, bit_rate_mode="uniform", hidden_io="routed", flip_prob=0.25)),
            ("u8_red8_unif_sparse", dict(pack_dtype="uint8", n_bits=8, encoding="redundant", flip_rule="io_majority", flip_sampling="sparse_1bit", bit_rate_mode="uniform", hidden_io="routed", flip_prob=0.1)),
            ("u8_red8_invw_sparse", dict(pack_dtype="uint8", n_bits=8, encoding="redundant", flip_rule="io_majority", flip_sampling="sparse_1bit", bit_rate_mode="inv_weight", hidden_io="routed", flip_prob=0.12)),
            ("u8_red8_invw_dyadic", dict(pack_dtype="uint8", n_bits=8, encoding="redundant", flip_rule="io_majority", flip_sampling="exact_dyadic", dyadic_bits=10, bit_rate_mode="inv_weight", hidden_io="routed", flip_prob=0.12)),
            ("u8_bin8_exp_dyadic", dict(pack_dtype="uint8", n_bits=8, encoding="binary", flip_rule="io_majority", flip_sampling="exact_dyadic", dyadic_bits=10, bit_rate_mode="exp", hidden_io="routed", flip_prob=8.0)),
            ("u8_gray8_xor_exp_dyadic", dict(pack_dtype="uint8", n_bits=8, encoding="gray", flip_rule="io_majority", flip_sampling="exact_dyadic", dyadic_bits=10, bit_rate_mode="exp", use_parity_wire=True, hidden_io="routed", flip_prob=2.0)),
            # uint16 (2 B/weight)
            ("u16_pop16_sparse", dict(pack_dtype="uint16", n_bits=16, encoding="popcount", flip_rule="io_majority", flip_sampling="sparse_1bit", bit_rate_mode="uniform", hidden_io="routed", flip_prob=0.08)),
            ("u16_pop16_sparse_fp025", dict(pack_dtype="uint16", n_bits=16, encoding="popcount", flip_rule="io_majority", flip_sampling="sparse_1bit", bit_rate_mode="uniform", hidden_io="routed", flip_prob=0.25)),
            ("u16_pop16_dyadic", dict(pack_dtype="uint16", n_bits=16, encoding="popcount", flip_rule="io_majority", flip_sampling="exact_dyadic", dyadic_bits=10, bit_rate_mode="uniform", hidden_io="routed", flip_prob=0.25)),
            ("u16_pop16_stoch_sparse", dict(pack_dtype="uint16", n_bits=16, encoding="popcount", flip_rule="io_stochastic", flip_sampling="sparse_1bit", bit_rate_mode="uniform", hidden_io="routed", flip_prob=0.1)),
            ("u16_red16_invw_sparse", dict(pack_dtype="uint16", n_bits=16, encoding="redundant", flip_rule="io_majority", flip_sampling="sparse_1bit", bit_rate_mode="inv_weight", hidden_io="routed", flip_prob=0.12)),
            ("u16_bin16_exp_dyadic", dict(pack_dtype="uint16", n_bits=16, encoding="binary", flip_rule="io_majority", flip_sampling="exact_dyadic", dyadic_bits=10, bit_rate_mode="exp", hidden_io="routed", flip_prob=2048.0)),
            ("u16_gray16_xor_exp_dyadic", dict(pack_dtype="uint16", n_bits=16, encoding="gray", flip_rule="io_majority", flip_sampling="exact_dyadic", dyadic_bits=10, bit_rate_mode="exp", use_parity_wire=True, hidden_io="routed", flip_prob=512.0)),
            # uint32 (4 B/weight)
            ("u32_pop32_sparse", dict(pack_dtype="uint32", n_bits=32, encoding="popcount", flip_rule="io_majority", flip_sampling="sparse_1bit", bit_rate_mode="uniform", hidden_io="routed", flip_prob=0.04)),
            ("u32_pop32_sparse_fp025", dict(pack_dtype="uint32", n_bits=32, encoding="popcount", flip_rule="io_majority", flip_sampling="sparse_1bit", bit_rate_mode="uniform", hidden_io="routed", flip_prob=0.25)),
            ("u32_pop32_dyadic", dict(pack_dtype="uint32", n_bits=32, encoding="popcount", flip_rule="io_majority", flip_sampling="exact_dyadic", dyadic_bits=10, bit_rate_mode="uniform", hidden_io="routed", flip_prob=0.25)),
            ("u32_red32_invw_sparse", dict(pack_dtype="uint32", n_bits=32, encoding="redundant", flip_rule="io_majority", flip_sampling="sparse_1bit", bit_rate_mode="inv_weight", hidden_io="routed", flip_prob=0.12)),
            ("u32_bin32_exp_dyadic", dict(pack_dtype="uint32", n_bits=32, encoding="binary", flip_rule="io_majority", flip_sampling="exact_dyadic", dyadic_bits=10, bit_rate_mode="exp", hidden_io="routed", flip_prob=8.0)),
            ("u32_gray32_xor_exp_dyadic", dict(pack_dtype="uint32", n_bits=32, encoding="gray", flip_rule="io_majority", flip_sampling="exact_dyadic", dyadic_bits=10, bit_rate_mode="exp", use_parity_wire=True, hidden_io="routed", flip_prob=2.0)),
            # Fixed 8-bit workload across container dtypes
            ("u16_pop8_sparse", dict(pack_dtype="uint16", n_bits=8, encoding="popcount", flip_rule="io_majority", flip_sampling="sparse_1bit", bit_rate_mode="uniform", hidden_io="routed", flip_prob=0.25)),
            ("u32_pop8_sparse", dict(pack_dtype="uint32", n_bits=8, encoding="popcount", flip_rule="io_majority", flip_sampling="sparse_1bit", bit_rate_mode="uniform", hidden_io="routed", flip_prob=0.25)),
        ]
        for name, kw in packed_specs:
            experiments.append(
                run_bool_or_packed_experiment(
                    name, "packed", train_x, train_y, test_x, test_y, device,
                    batch_size=args.batch_size, epochs=args.epochs, seed=args.seed, opt_kwargs=kw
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
