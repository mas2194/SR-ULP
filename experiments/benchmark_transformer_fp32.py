"""Compare Transformer training methods, running each trial in a fresh process.

Example from the repository root:
    python experiments/benchmark_transformer_fp32.py --task grammar \
        --method sr_fp32 --seed 0 --output /tmp/grammar-fp32.json
"""
import argparse
import json
import math
import threading
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from benchmark_transformer_rnn import (
    _release,
    _sync,
    build_causal_transformer,
    build_sequence_transformer,
    build_sequential_har_dataset,
    build_structured_grammar_dataset,
    load_fashion_mnist_flat,
    set_seed,
)
from gray_ap import SRULPOptimizer

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("grammar", "har", "fashion")
METHODS = ("sr_fp32", "sr_fp16", "adam_fp16", "adamw_fp16", "adamw_fp32", "sgdm_fp16", "rmsprop_fp16")


@torch.no_grad()
def evaluate(model, x, y, dtype, causal):
    model.eval()
    correct = count = loss_sum = 0
    for xb, yb in zip(x.split(128), y.split(128)):
        logits = model(xb if causal else xb.to(dtype)).float()
        if not logits.isfinite().all().item():
            raise ValueError("Non-finite evaluation logits")
        pred = logits.argmax(-1)
        if causal:
            loss_sum += F.cross_entropy(logits.flatten(0, 1), yb.flatten(), reduction="sum").item()
            pred, yb = pred[:, 1:], yb[:, 1:]
        correct += (pred == yb).sum().item()
        count += yb.numel()
    result = {"test_acc_pct": 100 * correct / count}
    if causal:
        result["test_ppl"] = math.exp(loss_sum / y.numel())
    return result


def run(task: str, method: str, seed: int, device: torch.device) -> dict:
    causal = task == "grammar"
    if causal:
        x, y, xt, yt = build_structured_grammar_dataset(device)
    elif task == "har":
        x, y, xt, yt = build_sequential_har_dataset(device)
    else:
        x, y, xt, yt = load_fashion_mnist_flat(ROOT / "data", device)
        x, xt = x.reshape(-1, 28, 28), xt.reshape(-1, 28, 28)
    set_seed(seed)
    _release(device)
    # All resident dataset tensors are allocated before the baseline.
    measure_mps_memory = device.type in ("mps", "cuda")
    baseline = (
        torch.mps.current_allocated_memory()
        if device.type == "mps"
        else (torch.cuda.memory_allocated(device) if device.type == "cuda" else 0)
    )
    dtype = torch.float32 if method in ("sr_fp32", "adamw_fp32") else torch.float16
    if causal:
        model = build_causal_transformer(vocab_size=32, embed_dim=128, num_heads=4,
                                         ffn_dim=256, depth=2, max_seq_len=32)
    else:
        model = build_sequence_transformer(in_dim=x.shape[2], seq_len=x.shape[1], embed_dim=64,
                                           num_heads=4, ffn_dim=128, depth=1, head_dim=256,
                                           num_classes=6 if task == "har" else 10)
    model.to(device=device, dtype=dtype)
    epochs = 15 if task == "har" else 12
    ap = method.startswith("sr_")
    cosine_bp = False
    if ap:
        lr = {"grammar": 0.12, "har": 0.055, "fashion": 0.040}[task]
        opt = SRULPOptimizer(model, float_dtype=dtype, act_cache_mode="fp8",
                             recurrent_mode="concat" if causal else "trace", lr=lr,
                             scale_mult=2.5, bias_w_max=1.0, seed=seed)
        assert all(p.dtype == dtype and opt.state[p]["in_place"] for p in model.parameters())
    elif method == "adam_fp16":
        lr = 0.002 if causal else 0.001
        opt = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-4)
    elif method == "adamw_fp16":
        lr = 0.002 if causal else 0.001
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, eps=1e-4)
        cosine_bp = True
    elif method == "adamw_fp32":
        lr = 0.002
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, eps=1e-8)
        cosine_bp = True
    elif method == "rmsprop_fp16":
        lr = 0.0015 if causal else 0.001
        opt = torch.optim.RMSprop(model.parameters(), lr=lr, alpha=0.99, eps=1e-4)
    elif method == "sgdm_fp16":
        lr = 0.08 if causal else 0.05
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True)
        cosine_bp = True
    else:
        raise ValueError(f"Unknown method: {method}")
    order = torch.Generator(device=device).manual_seed(seed)
    history = []
    observed = baseline
    stop = threading.Event()

    def sample():
        nonlocal observed
        while not stop.is_set():
            cur_mem = (
                torch.mps.current_allocated_memory()
                if device.type == "mps"
                else torch.cuda.memory_allocated(device)
            )
            observed = max(observed, cur_mem)
            stop.wait(0.002)

    for ep in range(epochs):
        model.train()
        if ap:
            opt.param_groups[0]["lr"] = lr * (0.15 + 0.85 * 0.5 * (1 + math.cos(math.pi * ep / epochs)))
        elif cosine_bp:
            opt.param_groups[0]["lr"] = lr * (0.10 + 0.90 * 0.5 * (1 + math.cos(math.pi * ep / epochs)))
        perm = torch.randperm(len(y), device=device, generator=order)
        _sync(device)
        monitor = threading.Thread(target=sample) if measure_mps_memory else None
        stop.clear()
        if monitor:
            monitor.start()
        start = time.perf_counter()
        try:
            for idx in perm.split(128):
                xb, yb = x[idx], y[idx]
                if not causal:
                    xb = xb.to(dtype)
                if not ap:
                    opt.zero_grad(set_to_none=True)
                logits = model(xb)
                if ap:
                    opt.step(logits=logits, target=yb)
                else:
                    loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), yb.reshape(-1))
                    loss.backward()
                    opt.step()
                del logits
            _sync(device)
            elapsed = time.perf_counter() - start
        finally:
            if monitor:
                stop.set()
                monitor.join()
        metrics = evaluate(model, xt, yt, dtype, causal)
        history.append({"epoch": ep + 1, "train_sec": elapsed, **metrics})
        print(task, method, ep + 1, metrics, f"{elapsed:.2f}s", flush=True)
    if ap:
        opt.remove_hooks()
    return {
        "task": task, "method": method, "seed": seed, "device": str(device), "torch": str(torch.__version__),
        "epochs": epochs, "batch_size": 128, "initial_lr": lr, "n_train": len(y), "n_test": len(yt),
        "train_sec": sum(h["train_sec"] for h in history), "history": history,
        "sampled_train_mps_tensor_peak_above_dataset_mib": (
            (observed - baseline) / 2**20 if measure_mps_memory else None
        ),
        "dataset_baseline_mps_tensor_mib": baseline / 2**20 if measure_mps_memory else None,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--task", required=True, choices=TASKS)
    cli.add_argument("--method", required=True, choices=METHODS)
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    result = run(args.task, args.method, args.seed, device)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
