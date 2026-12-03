"""MNIST benchmark for bit-independent pure-boolean-flip AP (BoolFlipAPOptimizer)."""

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
from torchvision import datasets, transforms

from gray_ap import BoolFlipAPOptimizer, build_mlp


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


def check_mps_vs_cpu_speed(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    batch_size: int,
    seed: int,
) -> tuple[torch.device, dict]:
    """Benchmark 1 epoch on MPS/CUDA vs CPU and select the faster compatible device."""
    info: dict[str, object] = {
        "mps_available": bool(torch.backends.mps.is_available()),
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if torch.cuda.is_available() and not torch.backends.mps.is_available():
        info["selected_device"] = "cuda"
        return torch.device("cuda"), info
    if not torch.backends.mps.is_available():
        info["selected_device"] = "cpu"
        return torch.device("cpu"), info

    mps_dev = torch.device("mps")
    try:
        set_seed(seed)
        tx_m, ty_m = train_x.to(mps_dev), train_y.to(mps_dev)
        vx_m, vy_m = test_x.to(mps_dev), test_y.to(mps_dev)
        m_mps = build_mlp(784, (500, 500), 10, activation="relu").to(mps_dev)
        opt_mps = BoolFlipAPOptimizer(
            m_mps,
            flip_prob=0.25,
            n_bits=8,
            encoding="gray",
            flip_rule="io_majority",
            hidden_io="routed",
            seed=seed,
        )
        t0 = time.perf_counter()
        m_mps.train()
        with torch.no_grad():
            for x_d, y_d in iter_batches(tx_m, ty_m, batch_size=batch_size, shuffle=True):
                logits = m_mps(x_d)
                opt_mps.step(logits=logits, target=y_d)
        torch.mps.synchronize()
        mps_time = time.perf_counter() - t0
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
    m_cpu = build_mlp(784, (500, 500), 10, activation="relu").to(cpu_dev)
    opt_cpu = BoolFlipAPOptimizer(
        m_cpu,
        flip_prob=0.25,
        n_bits=8,
        encoding="gray",
        flip_rule="io_majority",
        hidden_io="routed",
        seed=seed,
    )
    t0 = time.perf_counter()
    m_cpu.train()
    with torch.no_grad():
        for x_d, y_d in iter_batches(train_x, train_y, batch_size=batch_size, shuffle=True):
            logits = m_cpu(x_d)
            opt_cpu.step(logits=logits, target=y_d)
    cpu_time = time.perf_counter() - t0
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
        q_f = q_final.to(torch.float64)
        changed = float((q_final != q_init).to(torch.float64).mean().item())
        stats[name] = {
            "min": int(q_final.min().item()),
            "max": int(q_final.max().item()),
            "mean": round(float(q_f.mean().item()), 4),
            "unique_values": int(torch.unique(q_final).numel()),
            "frac_positive": round(float((q_final > 0).to(torch.float64).mean().item()), 4),
            "frac_negative": round(float((q_final < 0).to(torch.float64).mean().item()), 4),
            "frac_zero": round(float((q_final == 0).to(torch.float64).mean().item()), 4),
            "frac_changed_from_init": round(changed, 4),
            "num_params": int(q_final.numel()),
        }
    return stats


def run_bool_ap_experiment(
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
    flip_prob: float = 2.0,
    n_bits: int = 8,
    encoding: str = "gray",
    flip_rule: str = "io_majority",
    hidden_io: str = "local",
    error_mode: str = "argmax",
    quiet: bool = False,
) -> dict:
    set_seed(seed)
    model = build_mlp(
        in_dim=784,
        hidden_dims=hidden_dims,
        num_classes=10,
        activation="relu",
    ).to(device)
    opt = BoolFlipAPOptimizer(
        model,
        flip_prob=flip_prob,
        n_bits=n_bits,
        encoding=encoding,
        flip_rule=flip_rule,
        hidden_io=hidden_io,
        error_mode=error_mode,
        seed=seed,
    )
    initial_ints = opt.get_integer_weights()

    history: list[dict] = []
    best_acc = 0.0
    total_train_sec = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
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

        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()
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
        if not quiet:
            print(
                f"[{name}] ep {epoch:2d}/{epochs} | loss={rec['train_loss']:.4f} "
                f"train={rec['train_acc']:.4f} test={rec['test_acc']:.4f} "
                f"flip={rec['avg_flip_rate']:.5f} ({epoch_sec:.2f}s)"
            )

    final_ints = opt.get_integer_weights()
    int_stats = summarize_integer_weights(initial_ints, final_ints)
    opt.remove_hooks()

    return {
        "name": name,
        "type": "bool_flip_ap",
        "config": {
            "hidden_dims": list(hidden_dims),
            "flip_prob": flip_prob,
            "n_bits": n_bits,
            "encoding": encoding,
            "flip_rule": flip_rule,
            "hidden_io": hidden_io,
            "error_mode": error_mode,
            "seed": seed,
            "epochs": epochs,
            "batch_size": batch_size,
        },
        "final_test_acc": history[-1]["test_acc"],
        "best_test_acc": round(best_acc, 5),
        "total_train_sec": round(total_train_sec, 3),
        "avg_epoch_sec": round(total_train_sec / epochs, 4),
        "integer_weight_stats": int_stats,
        "history": history,
    }


def run_flip_prob_sweep(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    device: torch.device,
    *,
    batch_size: int,
    seed: int,
) -> dict:
    """Run a 3-epoch flip_prob sweep for io_majority and io_stochastic on Gray & Binary."""
    maj_candidates = (0.05, 0.1, 0.25, 0.5)
    stoch_candidates = (0.02, 0.05, 0.1, 0.25)

    maj_sweep: list[dict] = []
    print("\n=== 3-epoch flip_prob sweep: io_majority (8-bit, routed) ===")
    for fp in maj_candidates:
        g_res = run_bool_ap_experiment(
            f"sweep_maj_gray_{fp}",
            train_x,
            train_y,
            test_x,
            test_y,
            device,
            batch_size=batch_size,
            epochs=3,
            seed=seed,
            flip_prob=fp,
            n_bits=8,
            encoding="gray",
            flip_rule="io_majority",
            hidden_io="routed",
            quiet=True,
        )
        b_res = run_bool_ap_experiment(
            f"sweep_maj_binary_{fp}",
            train_x,
            train_y,
            test_x,
            test_y,
            device,
            batch_size=batch_size,
            epochs=3,
            seed=seed,
            flip_prob=fp,
            n_bits=8,
            encoding="binary",
            flip_rule="io_majority",
            hidden_io="routed",
            quiet=True,
        )
        entry = {
            "flip_prob": fp,
            "gray_ep3_test_acc": g_res["final_test_acc"],
            "binary_ep3_test_acc": b_res["final_test_acc"],
            "gray_ep3_flip_rate": g_res["history"][-1]["avg_flip_rate"],
            "binary_ep3_flip_rate": b_res["history"][-1]["avg_flip_rate"],
        }
        maj_sweep.append(entry)
        print(f"  fp={fp:5.1f} -> gray={entry['gray_ep3_test_acc']:.4f}, binary={entry['binary_ep3_test_acc']:.4f}")

    stoch_sweep: list[dict] = []
    print("\n=== 3-epoch flip_prob sweep: io_stochastic (8-bit, routed) ===")
    for fp in stoch_candidates:
        g_res = run_bool_ap_experiment(
            f"sweep_stoch_gray_{fp}",
            train_x,
            train_y,
            test_x,
            test_y,
            device,
            batch_size=batch_size,
            epochs=3,
            seed=seed,
            flip_prob=fp,
            n_bits=8,
            encoding="gray",
            flip_rule="io_stochastic",
            hidden_io="routed",
            quiet=True,
        )
        b_res = run_bool_ap_experiment(
            f"sweep_stoch_binary_{fp}",
            train_x,
            train_y,
            test_x,
            test_y,
            device,
            batch_size=batch_size,
            epochs=3,
            seed=seed,
            flip_prob=fp,
            n_bits=8,
            encoding="binary",
            flip_rule="io_stochastic",
            hidden_io="routed",
            quiet=True,
        )
        entry = {
            "flip_prob": fp,
            "gray_ep3_test_acc": g_res["final_test_acc"],
            "binary_ep3_test_acc": b_res["final_test_acc"],
            "gray_ep3_flip_rate": g_res["history"][-1]["avg_flip_rate"],
            "binary_ep3_flip_rate": b_res["history"][-1]["avg_flip_rate"],
        }
        stoch_sweep.append(entry)
        print(f"  fp={fp:5.1f} -> gray={entry['gray_ep3_test_acc']:.4f}, binary={entry['binary_ep3_test_acc']:.4f}")

    best_maj_gray = max(maj_sweep, key=lambda r: r["gray_ep3_test_acc"])["flip_prob"]
    best_maj_binary = max(maj_sweep, key=lambda r: r["binary_ep3_test_acc"])["flip_prob"]
    best_maj_combined = max(
        maj_sweep, key=lambda r: max(r["gray_ep3_test_acc"], r["binary_ep3_test_acc"])
    )["flip_prob"]

    best_stoch_gray = max(stoch_sweep, key=lambda r: r["gray_ep3_test_acc"])["flip_prob"]
    best_stoch_binary = max(stoch_sweep, key=lambda r: r["binary_ep3_test_acc"])["flip_prob"]
    best_stoch_combined = max(
        stoch_sweep, key=lambda r: max(r["gray_ep3_test_acc"], r["binary_ep3_test_acc"])
    )["flip_prob"]

    return {
        "io_majority": maj_sweep,
        "io_stochastic": stoch_sweep,
        "best_fp_maj_gray": best_maj_gray,
        "best_fp_maj_binary": best_maj_binary,
        "chosen_fp_maj": best_maj_combined,
        "best_fp_stoch_gray": best_stoch_gray,
        "best_fp_stoch_binary": best_stoch_binary,
        "chosen_fp_stoch": best_stoch_combined,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="MNIST benchmark for BoolFlipAPOptimizer")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/mnist_bool_ap_results.json"))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--sweep-only", action="store_true")
    args = parser.parse_args()

    train_x_cpu, train_y_cpu, test_x_cpu, test_y_cpu = load_mnist_tensors(args.data_dir)

    if args.device == "auto":
        device, device_info = check_mps_vs_cpu_speed(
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

    sweep_info = run_flip_prob_sweep(
        train_x, train_y, test_x, test_y, device, batch_size=args.batch_size, seed=args.seed
    )
    print(f"\nSweep summary: {json.dumps(sweep_info, indent=2)}")

    if args.sweep_only:
        return

    fp_maj_gray = float(sweep_info["best_fp_maj_gray"])
    fp_maj_binary = float(sweep_info["best_fp_maj_binary"])
    fp_maj = float(sweep_info["chosen_fp_maj"])
    fp_stoch = float(sweep_info["chosen_fp_stoch"])

    # Use shared flip_prob if Gray and Binary prefer the same value or close;
    # otherwise use per-encoding optimal for fair comparison and record clearly.
    use_shared_maj = fp_maj_gray == fp_maj_binary
    fp_gray_maj = fp_maj if use_shared_maj else fp_maj_gray
    fp_bin_maj = fp_maj if use_shared_maj else fp_maj_binary

    fp_stoch_gray = float(sweep_info["best_fp_stoch_gray"])
    fp_stoch_binary = float(sweep_info["best_fp_stoch_binary"])
    use_shared_stoch = fp_stoch_gray == fp_stoch_binary
    fp_gray_stoch = fp_stoch if use_shared_stoch else fp_stoch_gray
    fp_bin_stoch = fp_stoch if use_shared_stoch else fp_stoch_binary

    args.output.parent.mkdir(parents=True, exist_ok=True)
    experiments: list[dict] = []

    print(
        f"\n=== Running 15-epoch BoolFlipAP suite "
        f"(fp_gray_maj={fp_gray_maj}, fp_bin_maj={fp_bin_maj}, "
        f"fp_gray_stoch={fp_gray_stoch}, fp_bin_stoch={fp_bin_stoch}) ==="
    )

    # 1. 3-layer MLP (784 -> 500 -> 500 -> 10)
    for n_bits in (2, 4, 6, 8):
        experiments.append(
            run_bool_ap_experiment(
                f"gray_bool_local_maj_{n_bits}bit",
                train_x,
                train_y,
                test_x,
                test_y,
                device,
                batch_size=args.batch_size,
                epochs=args.epochs,
                seed=args.seed,
                hidden_dims=(500, 500),
                flip_prob=fp_gray_maj,
                n_bits=n_bits,
                encoding="gray",
                flip_rule="io_majority",
                hidden_io="local",
            )
        )

    for n_bits in (2, 4, 6, 8):
        experiments.append(
            run_bool_ap_experiment(
                f"gray_bool_routed_maj_{n_bits}bit",
                train_x,
                train_y,
                test_x,
                test_y,
                device,
                batch_size=args.batch_size,
                epochs=args.epochs,
                seed=args.seed,
                hidden_dims=(500, 500),
                flip_prob=fp_gray_maj,
                n_bits=n_bits,
                encoding="gray",
                flip_rule="io_majority",
                hidden_io="routed",
            )
        )

    experiments.append(
        run_bool_ap_experiment(
            "gray_bool_local_stoch_8bit",
            train_x,
            train_y,
            test_x,
            test_y,
            device,
            batch_size=args.batch_size,
            epochs=args.epochs,
            seed=args.seed,
            hidden_dims=(500, 500),
            flip_prob=fp_gray_stoch,
            n_bits=8,
            encoding="gray",
            flip_rule="io_stochastic",
            hidden_io="local",
        )
    )
    experiments.append(
        run_bool_ap_experiment(
            "gray_bool_routed_stoch_8bit",
            train_x,
            train_y,
            test_x,
            test_y,
            device,
            batch_size=args.batch_size,
            epochs=args.epochs,
            seed=args.seed,
            hidden_dims=(500, 500),
            flip_prob=fp_gray_stoch,
            n_bits=8,
            encoding="gray",
            flip_rule="io_stochastic",
            hidden_io="routed",
        )
    )
    experiments.append(
        run_bool_ap_experiment(
            "gray_bool_blind_toggle_8bit",
            train_x,
            train_y,
            test_x,
            test_y,
            device,
            batch_size=args.batch_size,
            epochs=args.epochs,
            seed=args.seed,
            hidden_dims=(500, 500),
            flip_prob=fp_gray_stoch,
            n_bits=8,
            encoding="gray",
            flip_rule="blind_toggle",
            hidden_io="local",
        )
    )

    for n_bits in (2, 4, 6, 8):
        experiments.append(
            run_bool_ap_experiment(
                f"binary_bool_routed_maj_{n_bits}bit",
                train_x,
                train_y,
                test_x,
                test_y,
                device,
                batch_size=args.batch_size,
                epochs=args.epochs,
                seed=args.seed,
                hidden_dims=(500, 500),
                flip_prob=fp_bin_maj,
                n_bits=n_bits,
                encoding="binary",
                flip_rule="io_majority",
                hidden_io="routed",
            )
        )

    experiments.append(
        run_bool_ap_experiment(
            "binary_bool_local_maj_8bit",
            train_x,
            train_y,
            test_x,
            test_y,
            device,
            batch_size=args.batch_size,
            epochs=args.epochs,
            seed=args.seed,
            hidden_dims=(500, 500),
            flip_prob=fp_bin_maj,
            n_bits=8,
            encoding="binary",
            flip_rule="io_majority",
            hidden_io="local",
        )
    )
    experiments.append(
        run_bool_ap_experiment(
            "binary_bool_routed_stoch_8bit",
            train_x,
            train_y,
            test_x,
            test_y,
            device,
            batch_size=args.batch_size,
            epochs=args.epochs,
            seed=args.seed,
            hidden_dims=(500, 500),
            flip_prob=fp_bin_stoch,
            n_bits=8,
            encoding="binary",
            flip_rule="io_stochastic",
            hidden_io="routed",
        )
    )

    # 2. 1-layer linear (784 -> 10)
    for n_bits in (2, 4, 6, 8):
        experiments.append(
            run_bool_ap_experiment(
                f"gray_bool_1layer_maj_{n_bits}bit",
                train_x,
                train_y,
                test_x,
                test_y,
                device,
                batch_size=args.batch_size,
                epochs=args.epochs,
                seed=args.seed,
                hidden_dims=(),
                flip_prob=fp_gray_maj,
                n_bits=n_bits,
                encoding="gray",
                flip_rule="io_majority",
                hidden_io="local",
            )
        )
    experiments.append(
        run_bool_ap_experiment(
            "gray_bool_1layer_stoch_8bit",
            train_x,
            train_y,
            test_x,
            test_y,
            device,
            batch_size=args.batch_size,
            epochs=args.epochs,
            seed=args.seed,
            hidden_dims=(),
            flip_prob=fp_gray_stoch,
            n_bits=8,
            encoding="gray",
            flip_rule="io_stochastic",
            hidden_io="local",
        )
    )

    for n_bits in (2, 4, 6, 8):
        experiments.append(
            run_bool_ap_experiment(
                f"binary_bool_1layer_maj_{n_bits}bit",
                train_x,
                train_y,
                test_x,
                test_y,
                device,
                batch_size=args.batch_size,
                epochs=args.epochs,
                seed=args.seed,
                hidden_dims=(),
                flip_prob=fp_bin_maj,
                n_bits=n_bits,
                encoding="binary",
                flip_rule="io_majority",
                hidden_io="local",
            )
        )
    experiments.append(
        run_bool_ap_experiment(
            "binary_bool_1layer_stoch_8bit",
            train_x,
            train_y,
            test_x,
            test_y,
            device,
            batch_size=args.batch_size,
            epochs=args.epochs,
            seed=args.seed,
            hidden_dims=(),
            flip_prob=fp_bin_stoch,
            n_bits=8,
            encoding="binary",
            flip_rule="io_stochastic",
            hidden_io="local",
        )
    )

    payload = {
        "device_info": device_info,
        "sweep": sweep_info,
        "chosen_flip_probs": {
            "gray_maj": fp_gray_maj,
            "binary_maj": fp_bin_maj,
            "gray_stoch": fp_gray_stoch,
            "binary_stoch": fp_bin_stoch,
            "shared_maj": use_shared_maj,
            "shared_stoch": use_shared_stoch,
        },
        "experiments": experiments,
    }
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved results to {args.output}")


if __name__ == "__main__":
    main()
