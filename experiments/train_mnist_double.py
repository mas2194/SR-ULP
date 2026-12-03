"""Double-precision (float64) MNIST benchmark for GrayAPOptimizer."""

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

from gray_ap import GrayAPOptimizer, build_mlp


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_mnist_float64(
    data_dir: Path,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    tfm = transforms.ToTensor()
    train_ds = datasets.MNIST(root=str(data_dir), train=True, download=True, transform=tfm)
    test_ds = datasets.MNIST(root=str(data_dir), train=False, download=True, transform=tfm)

    train_x = (train_ds.data.to(torch.float64).unsqueeze(1) / 255.0).contiguous()
    train_y = train_ds.targets.to(torch.long).contiguous()
    test_x = (test_ds.data.to(torch.float64).unsqueeze(1) / 255.0).contiguous()
    test_y = test_ds.targets.to(torch.long).contiguous()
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


def snapshot_model_weights(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: param.detach().clone()
        for name, param in model.named_parameters()
    }


def summarize_double_weights(
    init_weights: dict[str, torch.Tensor],
    model: nn.Module,
    opt: GrayAPOptimizer | None = None,
    init_bits: dict[str, torch.Tensor] | None = None,
) -> dict[str, dict[str, float | int]]:
    stats: dict[str, dict[str, float | int]] = {}
    for name, param in model.named_parameters():
        if "weight" not in name:
            continue
        w0 = init_weights[name]
        w1 = param.detach()
        frac_float = float((w1 != w0).to(torch.float64).mean().item())
        entry: dict[str, float | int] = {
            "min_float": float(w1.min().item()),
            "max_float": float(w1.max().item()),
            "unique_values": int(torch.unique(w1).numel()),
            "frac_float_changed": round(frac_float, 6),
            "num_params": int(w1.numel()),
        }
        if opt is not None and init_bits is not None:
            b0 = init_bits[name]
            b1 = opt.state[param]["gray_bits"]
            frac_bits = float((b1 != b0).any(dim=-1).to(torch.float64).mean().item())
            entry["frac_bits_changed"] = round(frac_bits, 6)
            entry["w_max"] = float(opt.state[param]["w_max"])
            if opt.encoding != "ieee_float64":
                entry["resolution"] = float(opt.state[param]["w_max"]) / (2.0 ** (opt.n_bits - 1))
        stats[name] = entry
    return stats


def run_gray_ap_double_experiment(
    name: str,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    *,
    hidden_dims: tuple[int, ...] = (256, 256),
    batch_size: int = 256,
    epochs: int = 10,
    seed: int = 42,
    lr: float = 0.1,
    n_bits: int = 64,
    encoding: str = "gray",
    update_mode: str = "reflect",
    max_w_step_frac: float | None = 0.01,
) -> dict:
    set_seed(seed)
    model = build_mlp(
        in_dim=784,
        hidden_dims=hidden_dims,
        num_classes=10,
        activation="leaky_relu",
        leaky_slope=0.05,
    ).to(torch.float64)

    opt = GrayAPOptimizer(
        model,
        lr=lr,
        n_bits=n_bits,
        encoding=encoding,
        decode_mode="hard",
        update_mode=update_mode,
        routing="group",
        gate="leaky_relu",
        leaky_slope=0.05,
        max_w_step_frac=max_w_step_frac,
        seed=seed,
    )

    init_weights = snapshot_model_weights(model)
    init_bits = {
        name: opt.state[param]["gray_bits"].detach().clone()
        for name, param in model.named_parameters()
    }
    gray_bits_bytes = sum(
        opt.state[p]["gray_bits"].numel() * opt.state[p]["gray_bits"].element_size()
        for g in opt.param_groups
        for p in g["params"]
    )
    gray_bits_mb = gray_bits_bytes / (1024.0 * 1024.0)

    is_ieee = encoding == "ieee_float64"
    l0_w_max = float(opt.state[opt.layers[0].weight]["w_max"])
    eff_resolution = None if is_ieee else (l0_w_max / (2.0 ** (opt.n_bits - 1)))

    history: list[dict] = []
    best_hard = 0.0
    total_train_sec = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.perf_counter()
        loss_sum = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for x, y in iter_batches(train_x, train_y, batch_size=batch_size, shuffle=True):
                logits = model(x)
                loss = F.cross_entropy(logits, y)
                opt.step(logits=logits, target=y)

                bs = int(y.shape[0])
                loss_sum += float(loss.item()) * bs
                correct += int((logits.argmax(dim=-1) == y).sum().item())
                total += bs

        epoch_sec = time.perf_counter() - t0
        total_train_sec += epoch_sec

        with opt.use_decoded_weights("hard"):
            test_acc_hard = evaluate_accuracy(model, test_x, test_y)
        if is_ieee:
            test_acc_soft = None
        else:
            with opt.use_decoded_weights("soft"):
                test_acc_soft = round(evaluate_accuracy(model, test_x, test_y), 5)

        best_hard = max(best_hard, test_acc_hard)
        rec = {
            "epoch": epoch,
            "train_loss": round(loss_sum / total, 5),
            "train_acc": round(correct / total, 5),
            "test_acc_hard": round(test_acc_hard, 5),
            "test_acc_soft": test_acc_soft,
            "epoch_sec": round(epoch_sec, 4),
        }
        history.append(rec)
        soft_str = "n/a" if test_acc_soft is None else f"{test_acc_soft:.4f}"
        print(
            f"[{name}] ep {epoch:2d}/{epochs} | loss={rec['train_loss']:.4f} "
            f"train={rec['train_acc']:.4f} hard={rec['test_acc_hard']:.4f} "
            f"soft={soft_str} ({epoch_sec:.2f}s)"
        )

    weight_stats = summarize_double_weights(init_weights, model, opt=opt, init_bits=init_bits)
    opt.remove_hooks()

    return {
        "name": name,
        "type": "gray_ap_f64",
        "config": {
            "hidden_dims": list(hidden_dims),
            "dtype": "float64",
            "device": "cpu",
            "batch_size": batch_size,
            "epochs": epochs,
            "lr": lr,
            "n_bits": opt.n_bits,
            "encoding": encoding,
            "update_mode": update_mode,
            "max_w_step_frac": max_w_step_frac,
            "seed": seed,
        },
        "final_test_acc_hard": history[-1]["test_acc_hard"],
        "final_test_acc_soft": history[-1]["test_acc_soft"],
        "best_test_acc_hard": round(best_hard, 5),
        "total_train_sec": round(total_train_sec, 3),
        "avg_epoch_sec": round(total_train_sec / epochs, 4),
        "gray_bits_memory_mb": round(gray_bits_mb, 2),
        "effective_resolution_l1": eff_resolution,
        "weight_stats": weight_stats,
        "history": history,
    }


def run_bp_adam_double_baseline(
    name: str,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    *,
    hidden_dims: tuple[int, ...] = (256, 256),
    batch_size: int = 256,
    epochs: int = 10,
    seed: int = 42,
    lr: float = 1e-3,
) -> dict:
    set_seed(seed)
    model = build_mlp(
        in_dim=784,
        hidden_dims=hidden_dims,
        num_classes=10,
        activation="leaky_relu",
        leaky_slope=0.05,
    ).to(torch.float64)
    init_weights = snapshot_model_weights(model)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    param_mb = param_bytes / (1024.0 * 1024.0)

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

        epoch_sec = time.perf_counter() - t0
        total_train_sec += epoch_sec

        test_acc = evaluate_accuracy(model, test_x, test_y)
        best_acc = max(best_acc, test_acc)

        rec = {
            "epoch": epoch,
            "train_loss": round(loss_sum / total, 5),
            "train_acc": round(correct / total, 5),
            "test_acc_hard": round(test_acc, 5),
            "test_acc_soft": None,
            "epoch_sec": round(epoch_sec, 4),
        }
        history.append(rec)
        print(
            f"[{name}] ep {epoch:2d}/{epochs} | loss={rec['train_loss']:.4f} "
            f"train={rec['train_acc']:.4f} test={rec['test_acc_hard']:.4f} ({epoch_sec:.2f}s)"
        )

    weight_stats = summarize_double_weights(init_weights, model)
    return {
        "name": name,
        "type": "bp_adam_f64",
        "config": {
            "hidden_dims": list(hidden_dims),
            "dtype": "float64",
            "device": "cpu",
            "batch_size": batch_size,
            "epochs": epochs,
            "lr": lr,
            "seed": seed,
        },
        "final_test_acc_hard": history[-1]["test_acc_hard"],
        "final_test_acc_soft": None,
        "best_test_acc_hard": round(best_acc, 5),
        "total_train_sec": round(total_train_sec, 3),
        "avg_epoch_sec": round(total_train_sec / epochs, 4),
        "gray_bits_memory_mb": round(param_mb, 2),
        "effective_resolution_l1": None,
        "weight_stats": weight_stats,
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Double-precision MNIST benchmark")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/mnist_double_results.json"))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_x, train_y, test_x, test_y = load_mnist_float64(args.data_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    experiments: list[dict] = []
    for n_bits in (8, 16, 32, 53, 64):
        experiments.append(
            run_gray_ap_double_experiment(
                f"gray_ap_f64_{n_bits}bit_reflect",
                train_x,
                train_y,
                test_x,
                test_y,
                batch_size=args.batch_size,
                epochs=args.epochs,
                seed=args.seed,
                lr=args.lr,
                n_bits=n_bits,
                encoding="gray",
                update_mode="reflect",
            )
        )

    experiments.append(
        run_gray_ap_double_experiment(
            "gray_ap_ieee_float64",
            train_x,
            train_y,
            test_x,
            test_y,
            batch_size=args.batch_size,
            epochs=args.epochs,
            seed=args.seed,
            lr=args.lr,
            n_bits=64,
            encoding="ieee_float64",
            update_mode="auto",
        )
    )

    experiments.append(
        run_gray_ap_double_experiment(
            "gray_ap_f64_64bit_clamp",
            train_x,
            train_y,
            test_x,
            test_y,
            batch_size=args.batch_size,
            epochs=args.epochs,
            seed=args.seed,
            lr=args.lr,
            n_bits=64,
            encoding="gray",
            update_mode="clamp",
        )
    )

    experiments.append(
        run_bp_adam_double_baseline(
            "bp_adam_float64",
            train_x,
            train_y,
            test_x,
            test_y,
            batch_size=args.batch_size,
            epochs=args.epochs,
            seed=args.seed,
            lr=1e-3,
        )
    )

    payload = {
        "device": "cpu",
        "dtype": "float64",
        "architecture": [784, 256, 256, 10],
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "lr": args.lr,
        "experiments": experiments,
    }
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved double-precision results to {args.output}")


if __name__ == "__main__":
    main()
