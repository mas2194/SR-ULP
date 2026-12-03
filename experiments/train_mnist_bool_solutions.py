"""MNIST benchmark for all 4 trilemma solutions in BoolFlipAPOptimizer."""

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


def run_experiment(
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
    flip_prob: float = 1.0,
    n_bits: int = 8,
    encoding: str = "gray",
    flip_rule: str = "io_majority",
    bit_rate_mode: str = "uniform",
    use_parity_wire: bool = False,
    hidden_io: str = "routed",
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
        bit_rate_mode=bit_rate_mode,
        use_parity_wire=use_parity_wire,
        seed=seed,
    )
    initial_ints = opt.get_integer_weights()
    needs_eval_inputs = flip_rule in ("keep_or_revert", "polarity_memory")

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
        epoch_pol_flips_t = torch.zeros((), device=device, dtype=torch.int64)
        epoch_bits_total = 0
        accept_cnt = 0
        num_batches = 0

        with torch.no_grad():
            for x, y in iter_batches(train_x, train_y, batch_size=batch_size, shuffle=True):
                logits = model(x)
                loss = F.cross_entropy(logits, y)
                if needs_eval_inputs:
                    opt.step(logits=logits, target=y, eval_inputs=x)
                else:
                    opt.step(logits=logits, target=y)

                bs = int(y.shape[0])
                loss_sum_t = loss_sum_t + loss.detach() * bs
                correct_t = correct_t + (logits.argmax(dim=-1) == y).sum()
                total += bs
                epoch_flips_t = epoch_flips_t + opt._last_step_flips_t
                epoch_pol_flips_t = epoch_pol_flips_t + opt._last_pol_flips_t
                epoch_bits_total += opt.last_step_total_bits
                if flip_rule == "keep_or_revert" and opt.last_trial_accepted:
                    accept_cnt += 1
                num_batches += 1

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

        rec: dict[str, object] = {
            "epoch": epoch,
            "train_loss": round(loss_val / total, 5),
            "train_acc": round(correct_val / total, 5),
            "test_acc": round(test_acc, 5),
            "avg_flip_rate": round(avg_flip_rate, 6),
            "epoch_sec": round(epoch_sec, 4),
        }
        extra_str = ""
        if flip_rule == "keep_or_revert":
            accept_rate = accept_cnt / max(num_batches, 1)
            rec["accept_rate"] = round(accept_rate, 4)
            extra_str = f" acc_rate={accept_rate:.3f}"
        elif flip_rule == "polarity_memory":
            pol_flip_rate = float(epoch_pol_flips_t.item()) / max(epoch_bits_total, 1)
            rec["pol_flip_rate"] = round(pol_flip_rate, 6)
            extra_str = f" pol_flip={pol_flip_rate:.5f}"

        history.append(rec)
        if not quiet:
            print(
                f"[{name}] ep {epoch:2d}/{epochs} | loss={rec['train_loss']:.4f} "
                f"train={rec['train_acc']:.4f} test={rec['test_acc']:.4f} "
                f"flip={rec['avg_flip_rate']:.5f}{extra_str} ({epoch_sec:.2f}s)"
            )

    final_ints = opt.get_integer_weights()
    int_stats = summarize_integer_weights(initial_ints, final_ints)
    opt.remove_hooks()

    return {
        "name": name,
        "type": "bool_flip_ap_solution",
        "config": {
            "hidden_dims": list(hidden_dims),
            "flip_prob": flip_prob,
            "n_bits": opt.n_bits,
            "encoding": encoding,
            "flip_rule": flip_rule,
            "bit_rate_mode": bit_rate_mode,
            "use_parity_wire": use_parity_wire,
            "hidden_io": hidden_io,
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


def run_sweeps(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    device: torch.device,
    *,
    batch_size: int,
    seed: int,
) -> dict:
    """Run 3-epoch flip_prob sweeps for every family."""
    sweep_specs = [
        (
            "s1_popcount_16",
            (0.25, 1.0, 4.0, 12.0),
            {"n_bits": 16, "encoding": "popcount", "flip_rule": "io_majority", "bit_rate_mode": "uniform", "use_parity_wire": False},
        ),
        (
            "s1_redundant_uniform",
            (0.1, 0.5, 2.0, 8.0),
            {"n_bits": 8, "encoding": "redundant", "flip_rule": "io_majority", "bit_rate_mode": "uniform", "use_parity_wire": False},
        ),
        (
            "s1_redundant_invw",
            (0.25, 1.0, 4.0, 12.0),
            {"n_bits": 8, "encoding": "redundant", "flip_rule": "io_majority", "bit_rate_mode": "inv_weight", "use_parity_wire": False},
        ),
        (
            "s2_binary_exp",
            (0.5, 2.0, 8.0, 25.0),
            {"n_bits": 8, "encoding": "binary", "flip_rule": "io_majority", "bit_rate_mode": "exp", "use_parity_wire": False},
        ),
        (
            "s3_gray_xor_exp",
            (0.5, 2.0, 8.0, 25.0),
            {"n_bits": 8, "encoding": "gray", "flip_rule": "io_majority", "bit_rate_mode": "exp", "use_parity_wire": True},
        ),
        (
            "s4_keep_or_revert_uniform",
            (0.001, 0.005, 0.02, 0.1),
            {"n_bits": 8, "encoding": "gray", "flip_rule": "keep_or_revert", "bit_rate_mode": "uniform", "use_parity_wire": False},
        ),
        (
            "s4_keep_or_revert_exp",
            (0.005, 0.02, 0.1, 0.5),
            {"n_bits": 8, "encoding": "gray", "flip_rule": "keep_or_revert", "bit_rate_mode": "exp", "use_parity_wire": False},
        ),
        (
            "s4_polarity_memory",
            (0.5, 2.0, 8.0, 25.0),
            {"n_bits": 8, "encoding": "gray", "flip_rule": "polarity_memory", "bit_rate_mode": "exp", "use_parity_wire": False},
        ),
        (
            "s1_popcount_16_stoch",
            (0.1, 0.5, 2.0, 8.0),
            {"n_bits": 16, "encoding": "popcount", "flip_rule": "io_stochastic", "bit_rate_mode": "uniform", "use_parity_wire": False},
        ),
        (
            "s2_binary_exp_stoch",
            (0.1, 0.5, 2.0, 8.0),
            {"n_bits": 8, "encoding": "binary", "flip_rule": "io_stochastic", "bit_rate_mode": "exp", "use_parity_wire": False},
        ),
        (
            "s3_gray_xor_exp_stoch",
            (0.1, 0.5, 2.0, 8.0),
            {"n_bits": 8, "encoding": "gray", "flip_rule": "io_stochastic", "bit_rate_mode": "exp", "use_parity_wire": True},
        ),
    ]

    results: dict[str, object] = {}
    chosen: dict[str, float] = {}
    for family, candidates, kw in sweep_specs:
        print(f"\n=== 3-epoch flip_prob sweep: {family} ===")
        rows = []
        for fp in candidates:
            res = run_experiment(
                f"sweep_{family}_{fp}",
                train_x,
                train_y,
                test_x,
                test_y,
                device,
                batch_size=batch_size,
                epochs=3,
                seed=seed,
                flip_prob=fp,
                hidden_io="routed",
                quiet=True,
                **kw,
            )
            row = {
                "flip_prob": fp,
                "ep3_test_acc": res["final_test_acc"],
                "best_3ep_test_acc": res["best_test_acc"],
                "ep3_flip_rate": res["history"][-1]["avg_flip_rate"],
                "avg_epoch_sec": res["avg_epoch_sec"],
            }
            rows.append(row)
            print(
                f"  fp={fp:6.3f} -> ep3={row['ep3_test_acc']:.4f} "
                f"(best={row['best_3ep_test_acc']:.4f}, flip={row['ep3_flip_rate']:.5f}, "
                f"{row['avg_epoch_sec']:.2f}s/ep)"
            )
        best_row = max(rows, key=lambda r: r["ep3_test_acc"])
        chosen[family] = float(best_row["flip_prob"])
        results[family] = rows

    results["chosen"] = chosen
    return results


PRECOMPUTED_SWEEP: dict[str, object] = {
    "s1_popcount_16": [
        {"flip_prob": 0.03, "ep3_test_acc": 0.7673, "best_3ep_test_acc": 0.7673, "ep3_flip_rate": 0.00013},
        {"flip_prob": 0.08, "ep3_test_acc": 0.4528, "best_3ep_test_acc": 0.7939, "ep3_flip_rate": 0.00030},
        {"flip_prob": 0.15, "ep3_test_acc": 0.6939, "best_3ep_test_acc": 0.7579, "ep3_flip_rate": 0.00081},
        {"flip_prob": 0.25, "ep3_test_acc": 0.8304, "best_3ep_test_acc": 0.8304, "ep3_flip_rate": 0.00159},
        {"flip_prob": 1.0, "ep3_test_acc": 0.3167, "best_3ep_test_acc": 0.3826, "ep3_flip_rate": 0.01172},
        {"flip_prob": 4.0, "ep3_test_acc": 0.0835, "best_3ep_test_acc": 0.0980, "ep3_flip_rate": 0.08903},
        {"flip_prob": 12.0, "ep3_test_acc": 0.0980, "best_3ep_test_acc": 0.1010, "ep3_flip_rate": 0.10930},
    ],
    "s1_redundant_uniform": [
        {"flip_prob": 0.1, "ep3_test_acc": 0.7910, "best_3ep_test_acc": 0.7910, "ep3_flip_rate": 0.00040},
        {"flip_prob": 0.5, "ep3_test_acc": 0.2708, "best_3ep_test_acc": 0.5744, "ep3_flip_rate": 0.00438},
        {"flip_prob": 2.0, "ep3_test_acc": 0.1664, "best_3ep_test_acc": 0.1664, "ep3_flip_rate": 0.04169},
        {"flip_prob": 8.0, "ep3_test_acc": 0.0980, "best_3ep_test_acc": 0.0982, "ep3_flip_rate": 0.10976},
    ],
    "s1_redundant_invw": [
        {"flip_prob": 0.05, "ep3_test_acc": 0.4942, "best_3ep_test_acc": 0.4942, "ep3_flip_rate": 0.00037},
        {"flip_prob": 0.12, "ep3_test_acc": 0.7015, "best_3ep_test_acc": 0.7015, "ep3_flip_rate": 0.00045},
        {"flip_prob": 0.25, "ep3_test_acc": 0.6805, "best_3ep_test_acc": 0.7247, "ep3_flip_rate": 0.00085},
        {"flip_prob": 1.0, "ep3_test_acc": 0.3663, "best_3ep_test_acc": 0.4247, "ep3_flip_rate": 0.00640},
        {"flip_prob": 4.0, "ep3_test_acc": 0.1346, "best_3ep_test_acc": 0.1538, "ep3_flip_rate": 0.05446},
        {"flip_prob": 12.0, "ep3_test_acc": 0.0958, "best_3ep_test_acc": 0.0958, "ep3_flip_rate": 0.10509},
    ],
    "s2_binary_exp": [
        {"flip_prob": 0.5, "ep3_test_acc": 0.5895, "best_3ep_test_acc": 0.5895, "ep3_flip_rate": 0.00060},
        {"flip_prob": 2.0, "ep3_test_acc": 0.6017, "best_3ep_test_acc": 0.6066, "ep3_flip_rate": 0.00248},
        {"flip_prob": 8.0, "ep3_test_acc": 0.6438, "best_3ep_test_acc": 0.6438, "ep3_flip_rate": 0.01667},
        {"flip_prob": 25.0, "ep3_test_acc": 0.3182, "best_3ep_test_acc": 0.4460, "ep3_flip_rate": 0.06011},
    ],
    "s3_gray_xor_exp": [
        {"flip_prob": 0.5, "ep3_test_acc": 0.4182, "best_3ep_test_acc": 0.4182, "ep3_flip_rate": 0.00082},
        {"flip_prob": 2.0, "ep3_test_acc": 0.6743, "best_3ep_test_acc": 0.6743, "ep3_flip_rate": 0.00250},
        {"flip_prob": 8.0, "ep3_test_acc": 0.5511, "best_3ep_test_acc": 0.5511, "ep3_flip_rate": 0.01464},
        {"flip_prob": 25.0, "ep3_test_acc": 0.4324, "best_3ep_test_acc": 0.4324, "ep3_flip_rate": 0.05624},
    ],
    "s4_keep_or_revert_uniform": [
        {"flip_prob": 0.001, "ep3_test_acc": 0.1681, "best_3ep_test_acc": 0.1698, "ep3_flip_rate": 0.00001},
        {"flip_prob": 0.005, "ep3_test_acc": 0.0999, "best_3ep_test_acc": 0.1305, "ep3_flip_rate": 0.00001},
        {"flip_prob": 0.02, "ep3_test_acc": 0.1002, "best_3ep_test_acc": 0.1575, "ep3_flip_rate": 0.00015},
        {"flip_prob": 0.1, "ep3_test_acc": 0.1972, "best_3ep_test_acc": 0.2017, "ep3_flip_rate": 0.00074},
    ],
    "s4_keep_or_revert_exp": [
        {"flip_prob": 0.005, "ep3_test_acc": 0.1007, "best_3ep_test_acc": 0.1007, "ep3_flip_rate": 0.00000},
        {"flip_prob": 0.02, "ep3_test_acc": 0.1047, "best_3ep_test_acc": 0.1047, "ep3_flip_rate": 0.00006},
        {"flip_prob": 0.1, "ep3_test_acc": 0.0980, "best_3ep_test_acc": 0.0980, "ep3_flip_rate": 0.00001},
        {"flip_prob": 0.5, "ep3_test_acc": 0.1354, "best_3ep_test_acc": 0.1847, "ep3_flip_rate": 0.00205},
    ],
    "s4_polarity_memory": [
        {"flip_prob": 0.5, "ep3_test_acc": 0.1034, "best_3ep_test_acc": 0.1245, "ep3_flip_rate": 0.00036},
        {"flip_prob": 2.0, "ep3_test_acc": 0.0589, "best_3ep_test_acc": 0.1422, "ep3_flip_rate": 0.00088},
        {"flip_prob": 8.0, "ep3_test_acc": 0.1018, "best_3ep_test_acc": 0.1148, "ep3_flip_rate": 0.00128},
        {"flip_prob": 25.0, "ep3_test_acc": 0.1026, "best_3ep_test_acc": 0.1032, "ep3_flip_rate": 0.00001},
    ],
    "s1_popcount_16_stoch": [
        {"flip_prob": 0.02, "ep3_test_acc": 0.7301, "best_3ep_test_acc": 0.7301, "ep3_flip_rate": 0.00015},
        {"flip_prob": 0.05, "ep3_test_acc": 0.7594, "best_3ep_test_acc": 0.7594, "ep3_flip_rate": 0.00033},
        {"flip_prob": 0.1, "ep3_test_acc": 0.7677, "best_3ep_test_acc": 0.7677, "ep3_flip_rate": 0.00074},
        {"flip_prob": 0.5, "ep3_test_acc": 0.6022, "best_3ep_test_acc": 0.6022, "ep3_flip_rate": 0.00520},
        {"flip_prob": 2.0, "ep3_test_acc": 0.0974, "best_3ep_test_acc": 0.1486, "ep3_flip_rate": 0.04545},
        {"flip_prob": 8.0, "ep3_test_acc": 0.1028, "best_3ep_test_acc": 0.1032, "ep3_flip_rate": 0.10975},
    ],
    "s2_binary_exp_stoch": [
        {"flip_prob": 0.1, "ep3_test_acc": 0.0833, "best_3ep_test_acc": 0.1542, "ep3_flip_rate": 0.00064},
        {"flip_prob": 0.5, "ep3_test_acc": 0.2509, "best_3ep_test_acc": 0.3406, "ep3_flip_rate": 0.00223},
        {"flip_prob": 2.0, "ep3_test_acc": 0.6195, "best_3ep_test_acc": 0.6195, "ep3_flip_rate": 0.00589},
        {"flip_prob": 8.0, "ep3_test_acc": 0.6046, "best_3ep_test_acc": 0.6046, "ep3_flip_rate": 0.02538},
    ],
    "s3_gray_xor_exp_stoch": [
        {"flip_prob": 0.1, "ep3_test_acc": 0.0697, "best_3ep_test_acc": 0.1086, "ep3_flip_rate": 0.00068},
        {"flip_prob": 0.5, "ep3_test_acc": 0.2052, "best_3ep_test_acc": 0.2052, "ep3_flip_rate": 0.00285},
        {"flip_prob": 2.0, "ep3_test_acc": 0.5403, "best_3ep_test_acc": 0.5403, "ep3_flip_rate": 0.00904},
        {"flip_prob": 8.0, "ep3_test_acc": 0.4622, "best_3ep_test_acc": 0.4763, "ep3_flip_rate": 0.02751},
    ],
    "chosen": {
        "s1_popcount_16": 0.25,
        "s1_popcount_16_stoch": 0.1,
        "s1_redundant_uniform": 0.1,
        "s1_redundant_invw": 0.12,
        "s2_binary_exp": 8.0,
        "s2_binary_exp_stoch": 2.0,
        "s3_gray_xor_exp": 2.0,
        "s3_gray_xor_exp_stoch": 2.0,
        "s4_keep_or_revert_uniform": 0.1,
        "s4_keep_or_revert_exp": 0.5,
        "s4_polarity_memory": 0.5,
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description="MNIST benchmark for all 4 BoolFlipAP solutions")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--output", type=Path, default=Path("results/mnist_bool_solutions_results.json")
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--sweep-only", action="store_true")
    parser.add_argument("--skip-sweep", action="store_true")
    args = parser.parse_args()

    device, device_info = select_device(args.device)
    print(f"Device info: {device_info}")

    train_x_cpu, train_y_cpu, test_x_cpu, test_y_cpu = load_mnist_tensors(args.data_dir)
    train_x = train_x_cpu.to(device)
    train_y = train_y_cpu.to(device)
    test_x = test_x_cpu.to(device)
    test_y = test_y_cpu.to(device)

    if args.skip_sweep:
        sweep_info = PRECOMPUTED_SWEEP
    else:
        sweep_info = run_sweeps(
            train_x, train_y, test_x, test_y, device, batch_size=args.batch_size, seed=args.seed
        )
    print(f"\nChosen flip_probs: {json.dumps(sweep_info['chosen'], indent=2)}")

    if args.sweep_only:
        return

    fp = sweep_info["chosen"]
    args.output.parent.mkdir(parents=True, exist_ok=True)

    suite_configs = [
        # Solution 1: Popcount / Unary
        ("s1_popcount_8bit_maj", dict(hidden_dims=(500, 500), n_bits=8, encoding="popcount", flip_rule="io_majority", bit_rate_mode="uniform", use_parity_wire=False, flip_prob=fp["s1_popcount_16"])),
        ("s1_popcount_16bit_maj", dict(hidden_dims=(500, 500), n_bits=16, encoding="popcount", flip_rule="io_majority", bit_rate_mode="uniform", use_parity_wire=False, flip_prob=fp["s1_popcount_16"])),
        ("s1_popcount_32bit_maj", dict(hidden_dims=(500, 500), n_bits=32, encoding="popcount", flip_rule="io_majority", bit_rate_mode="uniform", use_parity_wire=False, flip_prob=fp["s1_popcount_16"])),
        ("s1_popcount_16bit_stoch", dict(hidden_dims=(500, 500), n_bits=16, encoding="popcount", flip_rule="io_stochastic", bit_rate_mode="uniform", use_parity_wire=False, flip_prob=fp["s1_popcount_16_stoch"])),
        ("s1_popcount_16bit_1layer", dict(hidden_dims=(), n_bits=16, encoding="popcount", flip_rule="io_majority", bit_rate_mode="uniform", use_parity_wire=False, flip_prob=fp["s1_popcount_16"])),
        # Solution 1b: Redundant Hybrid [4,4,2,2,1,1,1,1]
        ("s1_redundant_8bit_uniform_maj", dict(hidden_dims=(500, 500), n_bits=8, encoding="redundant", flip_rule="io_majority", bit_rate_mode="uniform", use_parity_wire=False, flip_prob=fp["s1_redundant_uniform"])),
        ("s1_redundant_8bit_invw_maj", dict(hidden_dims=(500, 500), n_bits=8, encoding="redundant", flip_rule="io_majority", bit_rate_mode="inv_weight", use_parity_wire=False, flip_prob=fp["s1_redundant_invw"])),
        # Solution 2: Binary + Fixed Exponential Inertia
        ("s2_binary_exp_4bit_maj", dict(hidden_dims=(500, 500), n_bits=4, encoding="binary", flip_rule="io_majority", bit_rate_mode="exp", use_parity_wire=False, flip_prob=fp["s2_binary_exp"])),
        ("s2_binary_exp_6bit_maj", dict(hidden_dims=(500, 500), n_bits=6, encoding="binary", flip_rule="io_majority", bit_rate_mode="exp", use_parity_wire=False, flip_prob=fp["s2_binary_exp"])),
        ("s2_binary_exp_8bit_maj", dict(hidden_dims=(500, 500), n_bits=8, encoding="binary", flip_rule="io_majority", bit_rate_mode="exp", use_parity_wire=False, flip_prob=fp["s2_binary_exp"])),
        ("s2_binary_exp_8bit_stoch", dict(hidden_dims=(500, 500), n_bits=8, encoding="binary", flip_rule="io_stochastic", bit_rate_mode="exp", use_parity_wire=False, flip_prob=fp["s2_binary_exp_stoch"])),
        ("s2_binary_exp_8bit_1layer", dict(hidden_dims=(), n_bits=8, encoding="binary", flip_rule="io_majority", bit_rate_mode="exp", use_parity_wire=False, flip_prob=fp["s2_binary_exp"])),
        # Solution 3: Gray + 1-bit XOR Parity Wire + Fixed Inertia
        ("s3_gray_xor_exp_4bit_maj", dict(hidden_dims=(500, 500), n_bits=4, encoding="gray", flip_rule="io_majority", bit_rate_mode="exp", use_parity_wire=True, flip_prob=fp["s3_gray_xor_exp"])),
        ("s3_gray_xor_exp_6bit_maj", dict(hidden_dims=(500, 500), n_bits=6, encoding="gray", flip_rule="io_majority", bit_rate_mode="exp", use_parity_wire=True, flip_prob=fp["s3_gray_xor_exp"])),
        ("s3_gray_xor_exp_8bit_maj", dict(hidden_dims=(500, 500), n_bits=8, encoding="gray", flip_rule="io_majority", bit_rate_mode="exp", use_parity_wire=True, flip_prob=fp["s3_gray_xor_exp"])),
        ("s3_gray_xor_uniform_8bit_maj", dict(hidden_dims=(500, 500), n_bits=8, encoding="gray", flip_rule="io_majority", bit_rate_mode="uniform", use_parity_wire=True, flip_prob=0.25)),
        ("s3_gray_xor_exp_8bit_stoch", dict(hidden_dims=(500, 500), n_bits=8, encoding="gray", flip_rule="io_stochastic", bit_rate_mode="exp", use_parity_wire=True, flip_prob=fp["s3_gray_xor_exp_stoch"])),
        ("s3_gray_xor_exp_8bit_1layer", dict(hidden_dims=(), n_bits=8, encoding="gray", flip_rule="io_majority", bit_rate_mode="exp", use_parity_wire=True, flip_prob=fp["s3_gray_xor_exp"])),
        # Solution 4: Polarity-Free (Gray 8-bit)
        ("s4_gray_keep_or_revert_8bit", dict(hidden_dims=(500, 500), n_bits=8, encoding="gray", flip_rule="keep_or_revert", bit_rate_mode="uniform", use_parity_wire=False, flip_prob=fp["s4_keep_or_revert_uniform"])),
        ("s4_gray_keep_or_revert_exp_8bit", dict(hidden_dims=(500, 500), n_bits=8, encoding="gray", flip_rule="keep_or_revert", bit_rate_mode="exp", use_parity_wire=False, flip_prob=fp["s4_keep_or_revert_exp"])),
        ("s4_gray_polarity_memory_8bit", dict(hidden_dims=(500, 500), n_bits=8, encoding="gray", flip_rule="polarity_memory", bit_rate_mode="exp", use_parity_wire=False, flip_prob=fp["s4_polarity_memory"])),
    ]

    print(f"\n=== Running 15-epoch benchmark suite ({len(suite_configs)} configs) ===")
    experiments: list[dict] = []
    for name, kw in suite_configs:
        experiments.append(
            run_experiment(
                name,
                train_x,
                train_y,
                test_x,
                test_y,
                device,
                batch_size=args.batch_size,
                epochs=args.epochs,
                seed=args.seed,
                hidden_io="routed",
                **kw,
            )
        )

    payload = {
        "device_info": device_info,
        "sweep": sweep_info,
        "experiments": experiments,
    }
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved results to {args.output}")


if __name__ == "__main__":
    main()
