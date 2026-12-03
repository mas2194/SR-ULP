"""Benchmark re-measuring SR-ULP+NDFA training speed with true layer-parallel execution.

Compares Sequential SR-ULP+NDFA (``layer_parallel=False``) vs Layer-Parallel SR-ULP+NDFA
(``layer_parallel=True``: batched surrogate forward/JVP/update + parallel local block backward +
batched AMX ``bmm`` & Newton-Schulz main update + multi-stream ``torch.mps.Stream`` dispatch)
vs ``BP+AdamW (FP16)`` across:
  1. Deep MLP Depth-Scaling Sweep (4L, 8L, 12L, 16L, width=512)
  2. Real CIFAR-100 Frozen Stem + ResMLP (depth=3, 8 layers)
  3. Real CIFAR-10 ViT-p8 (depth=3, 14 layers)
  4. Real CIFAR-10 MLP-Mixer (depth=2, 10 layers)
  5. CausalTransformer Next-Token Prediction (depth=2, 10 layers)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn.functional as F

from gray_ap import (
    SRULPOptimizer,
    build_causal_transformer,
    build_mlp,
    build_mlp_mixer,
    build_res_mlp,
    build_vit,
    convert_to_fp8,
    resolve_kernel_backend,
)
from experiments.benchmark_beyond_mnist import (
    FrozenMultiScaleConvExtractor,
    SavedActivationCounter,
    _release,
    _sync,
    eval_classification,
    load_cifar10_raw,
    measure_ap_memory_mb,
    measure_bp_memory_mb,
    set_seed,
)
from experiments.benchmark_ndfa_sr_ulp import load_cifar100_raw
from experiments.benchmark_transformer_rnn import (
    build_structured_grammar_dataset,
    eval_next_token,
)


def _run_one(
    label: str,
    build_fn,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    device: torch.device,
    *,
    kind: str,  # "bp" | "ndfa"
    fb_mode: str = "ndfa",
    prec: str = "fp16",
    rank: int = 32,
    layer_parallel: bool = True,
    epochs: int = 5,
    batch_size: int = 128,
    lr: float = 0.06,
    next_token: bool = False,
) -> dict:
    set_seed(0)
    _release(device)
    model_dt = torch.float16
    model = build_fn().to(device=device, dtype=model_dt)

    if kind == "bp":
        opt_bp = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, eps=1e-4)
        opt_ap = None
    else:
        if prec == "fp8":
            convert_to_fp8(model, use_fused_forward=False, kernel_backend="auto")
        opt_ap = SRULPOptimizer(
            model,
            float_dtype=prec,
            act_cache_mode="fp8",
            feedback_mode=fb_mode,
            ndfa_rank=rank,
            ortho_mode=True,
            layer_parallel=layer_parallel,
            lr=lr,
            scale_mult=(4.0 if prec == "fp8" else 2.5),
            bias_w_max=(2.0 if prec == "fp8" else 1.0),
            seed=0,
        )
        opt_bp = None

    # 1 warmup batch + memory measurement
    model.train()
    xb0 = x_tr[:batch_size]
    yb0 = y_tr[:batch_size]
    if kind == "bp":
        assert opt_bp is not None
        opt_bp.zero_grad(set_to_none=True)
        with SavedActivationCounter(model) as act_ctr:
            logits0 = model(xb0)
            loss0 = (
                F.cross_entropy(logits0.reshape(-1, logits0.shape[-1]).float(), yb0.reshape(-1))
                if next_token
                else F.cross_entropy(logits0.float(), yb0)
            )
        loss0.backward()
        opt_bp.step()
        mem = measure_bp_memory_mb(model, opt_bp, act_ctr.total_bytes)
    else:
        assert opt_ap is not None
        opt_ap.forward_step(xb0, yb0)
        mem = measure_ap_memory_mb(model, opt_ap)
    _sync(device)

    # Reset cleanly after warmup so accuracy is apples-to-apples
    if opt_ap is not None:
        opt_ap.remove_hooks()
    set_seed(0)
    _release(device)
    model = build_fn().to(device=device, dtype=model_dt)
    if kind == "bp":
        opt_bp = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, eps=1e-4)
        opt_ap = None
    else:
        if prec == "fp8":
            convert_to_fp8(model, use_fused_forward=False, kernel_backend="auto")
        opt_ap = SRULPOptimizer(
            model,
            float_dtype=prec,
            act_cache_mode="fp8",
            feedback_mode=fb_mode,
            ndfa_rank=rank,
            ortho_mode=True,
            layer_parallel=layer_parallel,
            lr=lr,
            scale_mult=(4.0 if prec == "fp8" else 2.5),
            bias_w_max=(2.0 if prec == "fp8" else 1.0),
            seed=0,
        )
        opt_bp = None

    n_tr = int(x_tr.shape[0])
    ep_times: list[float] = []
    hist: list[float] = []

    for ep in range(epochs):
        cos_scale = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * ep / epochs))
        if opt_ap is not None:
            opt_ap.param_groups[0]["lr"] = lr * cos_scale
        elif opt_bp is not None:
            opt_bp.param_groups[0]["lr"] = lr * cos_scale

        perm = torch.randperm(n_tr, device=device)
        _sync(device)
        t0 = time.perf_counter()
        model.train()

        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            xb = x_tr[idx]
            yb = y_tr[idx]
            if kind == "bp":
                assert opt_bp is not None
                opt_bp.zero_grad(set_to_none=True)
                logits = model(xb)
                loss = (
                    F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), yb.reshape(-1))
                    if next_token
                    else F.cross_entropy(logits.float(), yb)
                )
                loss.backward()
                opt_bp.step()
            else:
                assert opt_ap is not None
                opt_ap.forward_step(xb, yb)

        _sync(device)
        ep_times.append(time.perf_counter() - t0)

        if next_token:
            acc_v, _ = eval_next_token(model, x_te, y_te)
        else:
            acc_v = eval_classification(model, x_te, y_te, model_dt)
        hist.append(round(acc_v, 2))

    if opt_ap is not None:
        opt_ap.remove_hooks()

    sec_ep = round(float(np.mean(ep_times)), 4)
    return {
        "best_acc": max(hist),
        "final_acc": hist[-1],
        "sec_per_epoch": sec_ep,
        "epoch_times": [round(t, 4) for t in ep_times],
        "memory": mem,
    }


def _bench_depth_scaling(device: torch.device) -> dict[str, dict]:
    print("\n=== Depth Scaling Sweep: NDFA MLP (width=512, B=128, C=100) ===")
    out: dict[str, dict] = {}
    x = torch.randn(128, 512, device=device, dtype=torch.float16)
    y = torch.randint(0, 100, (128,), device=device)
    n_iters = 40

    for depth in (4, 8, 12, 16):
        hidden = (512,) * (depth - 1)
        row: dict[str, float] = {}
        for tag, fb_mode, rank in (("ndfa_r64", "ndfa", 64), ("ndfa_shared_r32", "ndfa_shared", 32)):
            for lp in (False, True):
                mode = "par" if lp else "seq"
                set_seed(0)
                _release(device)
                m = build_mlp(512, hidden, 100).to(device, torch.float16)
                opt = SRULPOptimizer(
                    m,
                    float_dtype="fp16",
                    act_cache_mode="fp8",
                    feedback_mode=fb_mode,
                    ndfa_rank=rank,
                    ortho_mode=True,
                    layer_parallel=lp,
                    lr=0.06,
                    seed=0,
                )
                for _ in range(4):
                    opt.forward_step(x, y)
                _sync(device)
                t0 = time.perf_counter()
                for _ in range(n_iters):
                    opt.forward_step(x, y)
                _sync(device)
                ms = (time.perf_counter() - t0) * 1000.0 / n_iters
                row[f"{tag}_{mode}_ms"] = round(ms, 3)
                opt.remove_hooks()
            row[f"{tag}_speedup"] = round(row[f"{tag}_seq_ms"] / row[f"{tag}_par_ms"], 2)

        set_seed(0)
        _release(device)
        m_bp = build_mlp(512, hidden, 100).to(device, torch.float16)
        opt_bp = torch.optim.AdamW(m_bp.parameters(), lr=1e-3, eps=1e-4)
        for _ in range(4):
            opt_bp.zero_grad(set_to_none=True)
            F.cross_entropy(m_bp(x).float(), y).backward()
            opt_bp.step()
        _sync(device)
        t0 = time.perf_counter()
        for _ in range(n_iters):
            opt_bp.zero_grad(set_to_none=True)
            F.cross_entropy(m_bp(x).float(), y).backward()
            opt_bp.step()
        _sync(device)
        row["bp_fp16_ms"] = round((time.perf_counter() - t0) * 1000.0 / n_iters, 3)
        out[f"depth_{depth}"] = row
        print(
            f"  MLP-{depth:2d}L | NDFA-r64: {row['ndfa_r64_seq_ms']:6.2f}ms -> {row['ndfa_r64_par_ms']:6.2f}ms ({row['ndfa_r64_speedup']:.2f}x) "
            f"| Shared-r32: {row['ndfa_shared_r32_seq_ms']:6.2f}ms -> {row['ndfa_shared_r32_par_ms']:6.2f}ms ({row['ndfa_shared_r32_speedup']:.2f}x) "
            f"| BP-FP16: {row['bp_fp16_ms']:5.2f}ms"
        )
    return out


def main() -> None:
    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    out_path = root / "results" / "layer_parallel_ndfa_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kb = resolve_kernel_backend("auto", device)
    print(f"Running Layer-Parallel SR-ULP+NDFA Benchmark on device={device.type} (backend={kb})")

    t_start = time.perf_counter()
    results: dict[str, object] = {"device": device.type, "kernel_backend": kb}

    # 1. Depth scaling microbenchmark
    results["depth_scaling_mlp512"] = _bench_depth_scaling(device)

    # 2. Real CIFAR-100 ResMLP (depth=3, 8 layers)
    print("\n=== Task 1: CIFAR-100 ResMLP (depth=3, 8 layers, B=256, 6 epochs) ===")
    x100_tr_img, y100_tr, x100_te_img, y100_te = load_cifar100_raw(data_dir, device)
    extractor = FrozenMultiScaleConvExtractor(device)
    with torch.no_grad():
        feat100_tr = torch.cat(
            [extractor(x100_tr_img[i : i + 2500]) for i in range(0, x100_tr_img.shape[0], 2500)],
            dim=0,
        )
        feat100_te = torch.cat(
            [extractor(x100_te_img[i : i + 2500]) for i in range(0, x100_te_img.shape[0], 2500)],
            dim=0,
        )
        mu100 = feat100_tr.float().mean(dim=0, keepdim=True)
        sd100 = feat100_tr.float().std(dim=0, keepdim=True).clamp_min(1e-3)
        feat100_tr = ((feat100_tr.float() - mu100) / sd100).clamp(-4.0, 4.0).to(torch.float16)
        feat100_te = ((feat100_te.float() - mu100) / sd100).clamp(-4.0, 4.0).to(torch.float16)

    resmlp_fn = lambda: build_res_mlp(3072, 512, 512, depth=3, num_classes=100)
    t1: dict[str, dict] = {}
    for name, kind, fb, prec, rank, lp, lr in [
        ("bp_adamw_fp16", "bp", "bp", "fp16", 64, False, 1e-3),
        ("ndfa_seq_fp16_r64", "ndfa", "ndfa", "fp16", 64, False, 0.06),
        ("ndfa_par_fp16_r64", "ndfa", "ndfa", "fp16", 64, True, 0.06),
        ("ndfa_seq_fp8_r64", "ndfa", "ndfa", "fp8", 64, False, 0.07),
        ("ndfa_par_fp8_r64", "ndfa", "ndfa", "fp8", 64, True, 0.07),
        ("ndfa_shared_seq_fp8_r32", "ndfa", "ndfa_shared", "fp8", 32, False, 0.07),
        ("ndfa_shared_par_fp8_r32", "ndfa", "ndfa_shared", "fp8", 32, True, 0.07),
        ("ndfa_rf_seq_fp8_r32", "ndfa", "ndfa_rf", "fp8", 32, False, 0.07),
        ("ndfa_rf_par_fp8_r32", "ndfa", "ndfa_rf", "fp8", 32, True, 0.07),
    ]:
        r = _run_one(
            name, resmlp_fn, feat100_tr, y100_tr, feat100_te, y100_te, device,
            kind=kind, fb_mode=fb, prec=prec, rank=rank, layer_parallel=lp,
            epochs=6, batch_size=256, lr=lr,
        )
        t1[name] = r
        print(
            f"  [ResMLP-8L] {name:24s} | {r['sec_per_epoch']:.4f} s/ep | Best: {r['best_acc']:5.2f}% "
            f"| RAM: {r['memory']['total_train_mb']:6.2f} MB"
        )
    results["cifar100_resmlp"] = t1

    # 3. Real CIFAR-10 ViT-p8 (depth=3, 14 layers)
    print("\n=== Task 2: CIFAR-10 ViT-p8 (depth=3, 14 layers, B=128, 5 epochs) ===")
    xc_tr_img, yc_tr, xc_te_img, yc_te = load_cifar10_raw(data_dir, device)
    vit_fn = lambda: build_vit(3, 32, 8, 128, 4, 256, depth=3, head_dim=256, num_classes=10)
    t2: dict[str, dict] = {}
    for name, kind, fb, prec, rank, lp, lr in [
        ("bp_adamw_fp16", "bp", "bp", "fp16", 32, False, 1.5e-3),
        ("ndfa_seq_fp16_r32", "ndfa", "ndfa", "fp16", 32, False, 0.04),
        ("ndfa_par_fp16_r32", "ndfa", "ndfa", "fp16", 32, True, 0.04),
        ("ndfa_seq_fp8_r32", "ndfa", "ndfa", "fp8", 32, False, 0.05),
        ("ndfa_par_fp8_r32", "ndfa", "ndfa", "fp8", 32, True, 0.05),
    ]:
        r = _run_one(
            name, vit_fn, xc_tr_img, yc_tr, xc_te_img, yc_te, device,
            kind=kind, fb_mode=fb, prec=prec, rank=rank, layer_parallel=lp,
            epochs=5, batch_size=128, lr=lr,
        )
        t2[name] = r
        print(
            f"  [ViT-14L]   {name:24s} | {r['sec_per_epoch']:.4f} s/ep | Best: {r['best_acc']:5.2f}% "
            f"| RAM: {r['memory']['total_train_mb']:6.2f} MB"
        )
    results["cifar10_vit_p8"] = t2

    # 4. Real CIFAR-10 MLP-Mixer (depth=2, 10 layers)
    print("\n=== Task 3: CIFAR-10 MLP-Mixer (depth=2, 10 layers, B=128, 5 epochs) ===")
    mixer_fn = lambda: build_mlp_mixer(3, 32, 8, 128, 2, 64, 256, 10)
    t3: dict[str, dict] = {}
    for name, kind, fb, prec, rank, lp, lr in [
        ("bp_adamw_fp16", "bp", "bp", "fp16", 32, False, 1e-3),
        ("ndfa_seq_fp16_r32", "ndfa", "ndfa", "fp16", 32, False, 0.05),
        ("ndfa_par_fp16_r32", "ndfa", "ndfa", "fp16", 32, True, 0.05),
        ("ndfa_seq_fp8_r32", "ndfa", "ndfa", "fp8", 32, False, 0.06),
        ("ndfa_par_fp8_r32", "ndfa", "ndfa", "fp8", 32, True, 0.06),
    ]:
        r = _run_one(
            name, mixer_fn, xc_tr_img, yc_tr, xc_te_img, yc_te, device,
            kind=kind, fb_mode=fb, prec=prec, rank=rank, layer_parallel=lp,
            epochs=5, batch_size=128, lr=lr,
        )
        t3[name] = r
        print(
            f"  [Mixer-10L] {name:24s} | {r['sec_per_epoch']:.4f} s/ep | Best: {r['best_acc']:5.2f}% "
            f"| RAM: {r['memory']['total_train_mb']:6.2f} MB"
        )
    results["cifar10_mlpmixer"] = t3

    # 5. CausalTransformer Next-Token Prediction (depth=2, 10 layers)
    print("\n=== Task 4: CausalTF Next-Token (depth=2, 10 layers, B=128, 6 epochs) ===")
    xt_tr, yt_tr, xt_te, yt_te = build_structured_grammar_dataset(
        device, vocab_size=32, seq_len=33
    )
    tf_fn = lambda: build_causal_transformer(
        vocab_size=32, embed_dim=128, num_heads=4, ffn_dim=256, depth=2, max_seq_len=32
    )
    t4: dict[str, dict] = {}
    for name, kind, fb, prec, rank, lp, lr in [
        ("bp_adamw_fp16", "bp", "bp", "fp16", 32, False, 2e-3),
        ("ndfa_seq_fp16_r32", "ndfa", "ndfa", "fp16", 32, False, 0.12),
        ("ndfa_par_fp16_r32", "ndfa", "ndfa", "fp16", 32, True, 0.12),
        ("ndfa_seq_fp8_r32", "ndfa", "ndfa", "fp8", 32, False, 0.14),
        ("ndfa_par_fp8_r32", "ndfa", "ndfa", "fp8", 32, True, 0.14),
    ]:
        r = _run_one(
            name, tf_fn, xt_tr, yt_tr, xt_te, yt_te, device,
            kind=kind, fb_mode=fb, prec=prec, rank=rank, layer_parallel=lp,
            epochs=6, batch_size=128, lr=lr, next_token=True,
        )
        t4[name] = r
        print(
            f"  [CausalTF]  {name:24s} | {r['sec_per_epoch']:.4f} s/ep | Best: {r['best_acc']:5.2f}% "
            f"| RAM: {r['memory']['total_train_mb']:6.2f} MB"
        )
    results["causal_tf_next_token"] = t4

    elapsed = round(time.perf_counter() - t_start, 2)
    results["elapsed_sec"] = elapsed
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved layer-parallel NDFA benchmark results to {out_path} in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
