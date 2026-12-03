"""MNIST benchmark for BP-free layer-parallel Gray-coded AP optimizer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from gray_ap import (
    GrayAPOptimizer,
    build_mlp,
    decode_hard_binary_int,
    decode_hard_gray_int,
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


def iter_batches(
    x: torch.Tensor, y: torch.Tensor, batch_size: int, shuffle: bool
):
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


def check_mps_codec_and_speed(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    batch_size: int,
    seed: int,
) -> tuple[torch.device, dict]:
    """Verify GPU (MPS/CUDA) compatibility for codec/optimizer ops and benchmark 1 epoch vs CPU."""
    info: dict[str, object] = {
        "mps_available": bool(torch.backends.mps.is_available()),
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if torch.cuda.is_available() and not torch.backends.mps.is_available():
        cuda_dev = torch.device("cuda")
        info["selected_device"] = "cuda"
        return cuda_dev, info
    if not torch.backends.mps.is_available():
        info["selected_device"] = "cpu"
        return torch.device("cpu"), info

    mps_dev = torch.device("mps")
    try:
        set_seed(seed)
        tx_m, ty_m = train_x.to(mps_dev), train_y.to(mps_dev)
        vx_m, vy_m = test_x.to(mps_dev), test_y.to(mps_dev)
        m_mps = build_mlp(784, (500, 500), 10).to(mps_dev)
        opt_mps = GrayAPOptimizer(m_mps, lr=0.05, n_bits=8, routing="group", seed=seed)
        t0 = time.perf_counter()
        m_mps.train()
        with torch.no_grad():
            for x_d, y_d in iter_batches(tx_m, ty_m, batch_size=batch_size, shuffle=True):
                logits = m_mps(x_d)
                opt_mps.step(logits=logits, target=y_d)
        torch.mps.synchronize()
        mps_time = time.perf_counter() - t0
        with opt_mps.use_decoded_weights("hard"):
            mps_acc = evaluate_accuracy(m_mps, vx_m, vy_m)
        opt_mps.remove_hooks()
        info["mps_ok"] = True
        info["mps_1epoch_sec"] = round(mps_time, 4)
        info["mps_1epoch_acc"] = round(mps_acc, 4)
    except Exception as exc:  # noqa: BLE001
        info["mps_ok"] = False
        info["mps_error"] = str(exc)
        info["selected_device"] = "cpu"
        return torch.device("cpu"), info

    cpu_dev = torch.device("cpu")
    set_seed(seed)
    m_cpu = build_mlp(784, (500, 500), 10).to(cpu_dev)
    opt_cpu = GrayAPOptimizer(m_cpu, lr=0.05, n_bits=8, routing="group", seed=seed)
    t0 = time.perf_counter()
    m_cpu.train()
    with torch.no_grad():
        for x_d, y_d in iter_batches(train_x, train_y, batch_size=batch_size, shuffle=True):
            logits = m_cpu(x_d)
            opt_cpu.step(logits=logits, target=y_d)
    cpu_time = time.perf_counter() - t0
    with opt_cpu.use_decoded_weights("hard"):
        cpu_acc = evaluate_accuracy(m_cpu, test_x, test_y)
    opt_cpu.remove_hooks()

    info["cpu_1epoch_sec"] = round(cpu_time, 4)
    info["cpu_1epoch_acc"] = round(cpu_acc, 4)

    selected = mps_dev if mps_time < cpu_time else cpu_dev
    info["selected_device"] = selected.type
    return selected, info


def summarize_integer_weights(
    initial_ints: dict[str, torch.Tensor], final_ints: dict[str, torch.Tensor]
) -> dict[str, dict[str, float | int]]:
    stats: dict[str, dict[str, float | int]] = {}
    for name, q_final in final_ints.items():
        q_init = initial_ints[name]
        changed = float((q_final != q_init).to(torch.float32).mean().item())
        stats[name] = {
            "min": int(q_final.min().item()),
            "max": int(q_final.max().item()),
            "unique_values": int(torch.unique(q_final).numel()),
            "frac_changed_from_init": round(changed, 4),
            "num_params": int(q_final.numel()),
        }
    return stats


def run_gray_ap_experiment(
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
    lr: float = 0.05,
    n_bits: int = 8,
    encoding: str = "gray",
    decode_mode: str = "hard",
    routing: str = "group",
    gate: str = "leaky_relu",
    max_w_step_frac: float | None = 0.01,
    sparse_k: int = 2,
) -> dict:
    set_seed(seed)
    model = build_mlp(
        in_dim=784,
        hidden_dims=hidden_dims,
        num_classes=10,
        activation="leaky_relu",
        leaky_slope=0.05,
    ).to(device)
    opt = GrayAPOptimizer(
        model,
        lr=lr,
        n_bits=n_bits,
        encoding=encoding,
        decode_mode=decode_mode,
        routing=routing,
        gate=gate,
        leaky_slope=0.05,
        max_w_step_frac=max_w_step_frac,
        sparse_k=sparse_k,
        seed=seed,
    )
    initial_ints = opt.get_integer_weights()
    first_w_param = opt.layers[0].weight
    decode_int_fn = decode_hard_binary_int if encoding == "binary" else decode_hard_gray_int

    history: list[dict] = []
    best_hard = 0.0
    best_soft = 0.0
    total_train_sec = 0.0
    max_int_jump = 0
    total_nz_transitions = 0
    total_gt1_transitions = 0

    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.perf_counter()
        loss_sum = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for batch_idx, (x, y) in enumerate(
                iter_batches(train_x, train_y, batch_size=batch_size, shuffle=True)
            ):
                track_jump = epoch == 1 and batch_idx < 20
                if track_jump:
                    q_prev = decode_int_fn(opt.state[first_w_param]["gray_bits"])
                logits = model(x)
                loss = F.cross_entropy(logits, y)
                opt.step(logits=logits, target=y)
                if track_jump:
                    q_now = decode_int_fn(opt.state[first_w_param]["gray_bits"])
                    dq = (q_now - q_prev).abs()
                    nz = dq[dq > 0]
                    if nz.numel() > 0:
                        max_int_jump = max(max_int_jump, int(nz.max().item()))
                        total_nz_transitions += int(nz.numel())
                        total_gt1_transitions += int((nz > 1).sum().item())

                bs = int(y.shape[0])
                loss_sum += float(loss.item()) * bs
                correct += int((logits.argmax(dim=-1) == y).sum().item())
                total += bs

        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()
        epoch_sec = time.perf_counter() - t0
        total_train_sec += epoch_sec

        with opt.use_decoded_weights("hard"):
            test_acc_hard = evaluate_accuracy(model, test_x, test_y)
        with opt.use_decoded_weights("soft"):
            test_acc_soft = evaluate_accuracy(model, test_x, test_y)

        best_hard = max(best_hard, test_acc_hard)
        best_soft = max(best_soft, test_acc_soft)

        rec = {
            "epoch": epoch,
            "train_loss": round(loss_sum / total, 5),
            "train_acc": round(correct / total, 5),
            "test_acc_hard": round(test_acc_hard, 5),
            "test_acc_soft": round(test_acc_soft, 5),
            "epoch_sec": round(epoch_sec, 4),
        }
        history.append(rec)
        print(
            f"[{name}] ep {epoch:2d}/{epochs} | loss={rec['train_loss']:.4f} "
            f"train={rec['train_acc']:.4f} hard={rec['test_acc_hard']:.4f} "
            f"soft={rec['test_acc_soft']:.4f} ({epoch_sec:.2f}s)"
        )

    final_ints = opt.get_integer_weights()
    int_stats = summarize_integer_weights(initial_ints, final_ints)
    opt.remove_hooks()

    return {
        "name": name,
        "type": "gray_ap",
        "config": {
            "hidden_dims": list(hidden_dims),
            "lr": lr,
            "n_bits": n_bits,
            "encoding": encoding,
            "decode_mode": decode_mode,
            "routing": routing,
            "gate": gate,
            "max_w_step_frac": max_w_step_frac,
            "sparse_k": sparse_k,
            "seed": seed,
            "epochs": epochs,
        },
        "final_test_acc_hard": history[-1]["test_acc_hard"],
        "final_test_acc_soft": history[-1]["test_acc_soft"],
        "best_test_acc_hard": round(best_hard, 5),
        "best_test_acc_soft": round(best_soft, 5),
        "total_train_sec": round(total_train_sec, 3),
        "avg_epoch_sec": round(total_train_sec / epochs, 4),
        "jump_stats": {
            "max_int_jump": max_int_jump,
            "frac_jump_gt1": round(total_gt1_transitions / max(total_nz_transitions, 1), 4),
            "nonzero_transitions": total_nz_transitions,
        },
        "integer_weight_stats": int_stats,
        "history": history,
    }


def run_bp_adam_baseline(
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
        activation="leaky_relu",
        leaky_slope=0.05,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    history: list[dict] = []
    best_acc = 0.0
    total_train_sec = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.perf_counter()
        loss_sum = 0.0
        correct = 0
        total = 0

        for x, y in iter_batches(train_x, train_y, batch_size=batch_size, shuffle=True):
            opt.zero_grad()
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()

            bs = int(y.shape[0])
            loss_sum += float(loss.item()) * bs
            correct += int((logits.argmax(dim=-1) == y).sum().item())
            total += bs

        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()
        epoch_sec = time.perf_counter() - t0
        total_train_sec += epoch_sec

        test_acc = evaluate_accuracy(model, test_x, test_y)
        best_acc = max(best_acc, test_acc)

        rec = {
            "epoch": epoch,
            "train_loss": round(loss_sum / total, 5),
            "train_acc": round(correct / total, 5),
            "test_acc_hard": round(test_acc, 5),
            "test_acc_soft": round(test_acc, 5),
            "epoch_sec": round(epoch_sec, 4),
        }
        history.append(rec)
        print(
            f"[{name}] ep {epoch:2d}/{epochs} | loss={rec['train_loss']:.4f} "
            f"train={rec['train_acc']:.4f} test={rec['test_acc_hard']:.4f} ({epoch_sec:.2f}s)"
        )

    return {
        "name": name,
        "type": "bp_adam",
        "config": {
            "hidden_dims": list(hidden_dims),
            "lr": lr,
            "seed": seed,
            "epochs": epochs,
        },
        "final_test_acc_hard": history[-1]["test_acc_hard"],
        "final_test_acc_soft": history[-1]["test_acc_soft"],
        "best_test_acc_hard": round(best_acc, 5),
        "best_test_acc_soft": round(best_acc, 5),
        "total_train_sec": round(total_train_sec, 3),
        "avg_epoch_sec": round(total_train_sec / epochs, 4),
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="MNIST benchmark for GrayAPOptimizer")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/mnist_results.json"))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=0.1, help="Learning rate (default: 0.1)")
    parser.add_argument("--lr-sweep", action="store_true", help="Run 3-epoch LR sweep first")
    parser.add_argument("--lr-check-only", action="store_true")
    parser.add_argument("--device", type=str, choices=["auto", "cpu", "mps", "cuda"], default="auto")
    args = parser.parse_args()

    train_x_cpu, train_y_cpu, test_x_cpu, test_y_cpu = load_mnist_tensors(args.data_dir)

    if args.device == "auto":
        device, device_info = check_mps_codec_and_speed(
            train_x_cpu,
            train_y_cpu,
            test_x_cpu,
            test_y_cpu,
            batch_size=args.batch_size,
            seed=args.seed,
        )
    else:
        device = torch.device(args.device)
        device_info = {"selected_device": args.device}
    print(f"Device info: {device_info}")

    train_x = train_x_cpu.to(device)
    train_y = train_y_cpu.to(device)
    test_x = test_x_cpu.to(device)
    test_y = test_y_cpu.to(device)

    lr_sweep: list[dict] = []
    chosen_lr = args.lr
    if args.lr_sweep or args.lr_check_only:
        print("\n=== Quick 3-epoch LR check (Gray-AP, 8-bit, group, hard) ===")
        for candidate_lr in (0.02, 0.05, 0.1):
            res = run_gray_ap_experiment(
                f"lr_check_{candidate_lr}",
                train_x,
                train_y,
                test_x,
                test_y,
                device,
                batch_size=args.batch_size,
                epochs=3,
                seed=args.seed,
                lr=candidate_lr,
                n_bits=8,
                encoding="gray",
                decode_mode="hard",
                routing="group",
            )
            lr_sweep.append(
                {
                    "lr": candidate_lr,
                    "ep3_test_acc_hard": res["final_test_acc_hard"],
                    "ep3_test_acc_soft": res["final_test_acc_soft"],
                    "ep3_train_loss": res["history"][-1]["train_loss"],
                }
            )
        best_lr_entry = max(lr_sweep, key=lambda r: r["ep3_test_acc_hard"])
        chosen_lr = float(best_lr_entry["lr"])
        print(f"\nSelected lr={chosen_lr} from LR sweep: {lr_sweep}")

    if args.lr_check_only:
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    experiments: list[dict] = []

    print(f"\n=== Running full MNIST benchmark suite (epochs={args.epochs}, lr={chosen_lr}) ===")
    # 1. Primary: Gray-AP (group, 8-bit, hard)
    experiments.append(
        run_gray_ap_experiment(
            "gray_ap_group_8bit_hard",
            train_x,
            train_y,
            test_x,
            test_y,
            device,
            batch_size=args.batch_size,
            epochs=args.epochs,
            seed=args.seed,
            lr=chosen_lr,
            n_bits=8,
            encoding="gray",
            decode_mode="hard",
            routing="group",
        )
    )
    # 2. Soft-trained Gray-AP (group, 8-bit, soft)
    experiments.append(
        run_gray_ap_experiment(
            "gray_ap_group_8bit_soft",
            train_x,
            train_y,
            test_x,
            test_y,
            device,
            batch_size=args.batch_size,
            epochs=args.epochs,
            seed=args.seed,
            lr=chosen_lr,
            n_bits=8,
            encoding="gray",
            decode_mode="soft",
            routing="group",
        )
    )
    # 3. Bit-width sweep (2, 4, 6 bits; 8-bit already run as #1)
    for n_bits in (2, 4, 6):
        experiments.append(
            run_gray_ap_experiment(
                f"gray_ap_group_{n_bits}bit_hard",
                train_x,
                train_y,
                test_x,
                test_y,
                device,
                batch_size=args.batch_size,
                epochs=args.epochs,
                seed=args.seed,
                lr=chosen_lr,
                n_bits=n_bits,
                encoding="gray",
                decode_mode="hard",
                routing="group",
            )
        )
    # 4. Encoding ablations (6-bit and 8-bit, group, hard)
    experiments.append(
        run_gray_ap_experiment(
            "binary_ap_group_6bit_hard",
            train_x,
            train_y,
            test_x,
            test_y,
            device,
            batch_size=args.batch_size,
            epochs=args.epochs,
            seed=args.seed,
            lr=chosen_lr,
            n_bits=6,
            encoding="binary",
            decode_mode="hard",
            routing="group",
        )
    )
    experiments.append(
        run_gray_ap_experiment(
            "binary_ap_group_8bit_hard",
            train_x,
            train_y,
            test_x,
            test_y,
            device,
            batch_size=args.batch_size,
            epochs=args.epochs,
            seed=args.seed,
            lr=chosen_lr,
            n_bits=8,
            encoding="binary",
            decode_mode="hard",
            routing="group",
        )
    )
    experiments.append(
        run_gray_ap_experiment(
            "gray_no_parity_ap_group_8bit_hard",
            train_x,
            train_y,
            test_x,
            test_y,
            device,
            batch_size=args.batch_size,
            epochs=args.epochs,
            seed=args.seed,
            lr=chosen_lr,
            n_bits=8,
            encoding="gray_no_parity",
            decode_mode="hard",
            routing="group",
        )
    )
    # 5. Routing & depth comparisons
    experiments.append(
        run_gray_ap_experiment(
            "gray_ap_linear_1layer_8bit_hard",
            train_x,
            train_y,
            test_x,
            test_y,
            device,
            batch_size=args.batch_size,
            epochs=args.epochs,
            seed=args.seed,
            hidden_dims=(),
            lr=chosen_lr,
            n_bits=8,
            encoding="gray",
            decode_mode="hard",
            routing="group",
        )
    )
    experiments.append(
        run_gray_ap_experiment(
            "gray_ap_sparse_ap_k2_8bit_hard",
            train_x,
            train_y,
            test_x,
            test_y,
            device,
            batch_size=args.batch_size,
            epochs=args.epochs,
            seed=args.seed,
            lr=chosen_lr,
            n_bits=8,
            encoding="gray",
            decode_mode="hard",
            routing="sparse_ap",
            sparse_k=2,
        )
    )
    experiments.append(
        run_gray_ap_experiment(
            "gray_ap_dfa_8bit_hard",
            train_x,
            train_y,
            test_x,
            test_y,
            device,
            batch_size=args.batch_size,
            epochs=args.epochs,
            seed=args.seed,
            lr=chosen_lr,
            n_bits=8,
            encoding="gray",
            decode_mode="hard",
            routing="dfa",
        )
    )
    experiments.append(
        run_bp_adam_baseline(
            "bp_adam_float32",
            train_x,
            train_y,
            test_x,
            test_y,
            device,
            batch_size=args.batch_size,
            epochs=args.epochs,
            seed=args.seed,
            lr=1e-3,
        )
    )

    payload = {
        "device_info": device_info,
        "chosen_lr": chosen_lr,
        "lr_sweep": lr_sweep,
        "experiments": experiments,
    }
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved results to {args.output}")


if __name__ == "__main__":
    main()
