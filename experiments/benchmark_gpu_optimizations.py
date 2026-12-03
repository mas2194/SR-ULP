"""Benchmark evaluating GPU optimizations and large-vocabulary LLM scaling for SR-ULP.

Measures on the active device (Apple M5 MPS / CUDA / CPU):
  1. Real CIFAR-100 ResMLP-8L (B=256, 6 epochs): BP+AdamW FP16 vs Optimized SR-ULP+NDFA FP8 (oi=1, oi=2)
  2. Real CIFAR-10 ViT-p8 14L (B=128, 5 epochs): BP+AdamW FP16 vs Optimized SR-ULP+NDFA FP8 (oi=1, oi=2)
  3. Real CIFAR-10 MLPMixer-10L (B=128, 5 epochs): BP+AdamW FP16 vs Optimized SR-ULP+NDFA FP8 (oi=1, oi=2)
  4. CausalTransformer Next-Token V=32 (depth=2, B=128, 6 epochs): BP+AdamW FP16 vs Optimized SR-ULP+NDFA FP8
  5. Large-Vocabulary LLM Scaling (V=32,768, d=256, depth=4, seq=32, B=16):
     BP+AdamW FP16 vs SR-ULP+NDFA Subspace FP8 vs SR-ULP+Streaming Block-Local FP8
"""

from __future__ import annotations

import argparse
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
    build_mlp_mixer,
    build_res_mlp,
    build_vit,
    convert_to_fp8,
    convert_to_fp16,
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
    kind: str,
    fb_mode: str = "ndfa",
    prec: str = "fp16",
    rank: int = 32,
    ortho_interval: int = 1,
    ortho_max_dim: int | None = 2048,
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
            ortho_interval=ortho_interval,
            ortho_max_dim=ortho_max_dim,
            layer_parallel=True,
            lr=lr,
            scale_mult=(4.0 if prec == "fp8" else 2.5),
            bias_w_max=(2.0 if prec == "fp8" else 1.0),
            seed=0,
        )
        opt_bp = None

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
        opt_ap.remove_hooks()
    _sync(device)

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
            ortho_interval=ortho_interval,
            ortho_max_dim=ortho_max_dim,
            layer_parallel=True,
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


def _bench_llm_large_vocab(device: torch.device) -> dict[str, dict]:
    vocab = 32768
    embed_dim = 256
    num_heads = 4
    ffn_dim = 512
    depth = 4
    seq_len = 32
    batch_size = 16
    n_warmup = 4
    n_steps = 40

    print(
        f"\n=== Task 5: LLM Large-Vocab CausalTF (V={vocab}, d={embed_dim}, L={depth}, "
        f"T={seq_len}, B={batch_size}, {n_steps} steps) ==="
    )

    # Synthetic learnable modular-shift next-token task spanning full V=32768 output space
    gen_cpu = torch.Generator(device="cpu").manual_seed(1234)
    starts = torch.randint(0, vocab, (batch_size * 4, 1), generator=gen_cpu)
    offsets = torch.arange(seq_len + 1).unsqueeze(0) * 137
    seq_all = ((starts + offsets) % vocab).to(device=device)
    x_batches = [seq_all[(i % 4) * batch_size : ((i % 4) + 1) * batch_size, :-1] for i in range(n_steps + n_warmup)]
    y_batches = [seq_all[(i % 4) * batch_size : ((i % 4) + 1) * batch_size, 1:] for i in range(n_steps + n_warmup)]

    def _build():
        return build_causal_transformer(
            vocab_size=vocab,
            embed_dim=embed_dim,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            depth=depth,
            max_seq_len=seq_len,
        )

    out: dict[str, dict] = {}
    configs = [
        ("bp_adamw_fp16", "bp", "fp16", "none", "local_jacobian", 2e-3),
        ("sr_ulp_ndfa_subspace_fp16", "ap", "fp16", "none", "ndfa", 0.12),
        ("sr_ulp_streaming_block_fp16", "ap", "fp16", "streaming_block_local", "local_jacobian", 0.12),
        ("sr_ulp_ndfa_subspace_fp8", "ap", "fp8", "none", "ndfa", 0.12),
        ("sr_ulp_streaming_block_fp8", "ap", "fp8", "streaming_block_local", "local_jacobian", 0.12),
    ]

    for name, kind, prec, parallel_mode, fb_mode, lr in configs:
        set_seed(0)
        _release(device)
        model = convert_to_fp16(_build()).to(device=device)
        opt_bp = None
        opt_ap = None
        if kind == "bp":
            opt_bp = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, eps=1e-4)
        else:
            if prec == "fp8":
                convert_to_fp8(model, use_fused_forward=False, kernel_backend="auto")
            opt_ap = SRULPOptimizer(
                model,
                float_dtype=prec,
                act_cache_mode=("fp16" if prec == "fp16" else "fp8"),
                feedback_mode=fb_mode,
                parallel_mode=parallel_mode,
                ndfa_rank=64,
                ndfa_head_mode="auto",
                ndfa_subspace_dim=256,
                ortho_mode=True,
                ortho_max_dim=512,
                layer_parallel=True,
                lr=lr,
                scale_mult=(4.0 if prec == "fp8" else 2.5),
                bias_w_max=(2.0 if prec == "fp8" else 1.0),
                seed=0,
            )

        # Memory probe on batch 0
        xb0, yb0 = x_batches[0], y_batches[0]
        model.train()
        if kind == "bp":
            assert opt_bp is not None
            opt_bp.zero_grad(set_to_none=True)
            with SavedActivationCounter(model) as act_ctr:
                logits0 = model(xb0)
                loss0_t = F.cross_entropy(logits0.reshape(-1, vocab).float(), yb0.reshape(-1))
            loss0_t.backward()
            opt_bp.step()
            mem = measure_bp_memory_mb(model, opt_bp, act_ctr.total_bytes)
            extra_state_b = -1
        else:
            assert opt_ap is not None
            opt_ap.forward_step(xb0, yb0)
            mem = measure_ap_memory_mb(model, opt_ap)
            extra_state_b = int(opt_ap.extra_state_memory_bytes())

        for w_i in range(1, n_warmup):
            xb, yb = x_batches[w_i], y_batches[w_i]
            if kind == "bp":
                assert opt_bp is not None
                opt_bp.zero_grad(set_to_none=True)
                logits = model(xb)
                F.cross_entropy(logits.reshape(-1, vocab).float(), yb.reshape(-1)).backward()
                opt_bp.step()
            else:
                assert opt_ap is not None
                opt_ap.forward_step(xb, yb)

        _sync(device)
        t0 = time.perf_counter()
        loss_first = float("nan")
        loss_last = float("nan")
        for s_i in range(n_steps):
            xb, yb = x_batches[n_warmup + s_i], y_batches[n_warmup + s_i]
            if kind == "bp":
                assert opt_bp is not None
                opt_bp.zero_grad(set_to_none=True)
                logits = model(xb)
                loss_v = F.cross_entropy(logits.reshape(-1, vocab).float(), yb.reshape(-1))
                loss_v.backward()
                opt_bp.step()
                lv = float(loss_v.item())
            else:
                assert opt_ap is not None
                logits = opt_ap.forward_step(xb, yb)
                if s_i in (0, n_steps - 1):
                    lv = float(F.cross_entropy(logits.reshape(-1, vocab).float(), yb.reshape(-1)).item())
                else:
                    lv = loss_last
            if s_i == 0:
                loss_first = lv
            loss_last = lv
        _sync(device)
        ms_step = (time.perf_counter() - t0) * 1000.0 / n_steps
        if opt_ap is not None:
            opt_ap.remove_hooks()

        out[name] = {
            "ms_per_step": round(ms_step, 3),
            "memory": mem,
            "extra_state_bytes": extra_state_b,
            "loss_start": round(loss_first, 4),
            "loss_end": round(loss_last, 4),
        }
        print(
            f"  [LLM-V32k]  {name:28s} | {ms_step:6.2f} ms/step "
            f"| RAM: {mem['total_train_mb']:6.2f} MB | Loss: {loss_first:.3f} -> {loss_last:.3f}"
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="SR-ULP GPU Optimizations & LLM Benchmark")
    parser.add_argument(
        "--llm-only",
        action="store_true",
        help="Run only Task 5 (V=32,768 LLM FP16 vs FP8 vs BP) and merge into results JSON.",
    )
    args = parser.parse_args()

    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    prior_path = root / "results" / "layer_parallel_ndfa_results.json"
    out_path = root / "results" / "gpu_optimizations_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kb = resolve_kernel_backend("auto", device)
    print(f"Running GPU Optimizations Benchmark on device={device.type} (backend={kb})")

    if args.llm_only:
        existing: dict[str, object] = {}
        if out_path.exists():
            with open(out_path) as f:
                existing = json.load(f)
        existing["device"] = device.type
        existing["kernel_backend"] = kb
        existing["llm_large_vocab_32k"] = _bench_llm_large_vocab(device)
        with open(out_path, "w") as f:
            json.dump(existing, f, indent=2)
        print(f"\nUpdated LLM benchmark results in {out_path}")
        return

    prior_ref: dict = {}
    if prior_path.exists():
        with open(prior_path) as f:
            prior_ref = json.load(f)

    t_start = time.perf_counter()
    results: dict[str, object] = {"device": device.type, "kernel_backend": kb}

    # 1. CIFAR-100 ResMLP-8L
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
    for name, kind, prec, rank, oi, lr in [
        ("bp_adamw_fp16", "bp", "fp16", 64, 1, 1e-3),
        ("ndfa_par_fp8_r64", "ndfa", "fp8", 64, 1, 0.07),
        ("ndfa_par_fp8_r64_oi2", "ndfa", "fp8", 64, 2, 0.07),
    ]:
        r = _run_one(
            name, resmlp_fn, feat100_tr, y100_tr, feat100_te, y100_te, device,
            kind=kind, prec=prec, rank=rank, ortho_interval=oi,
            epochs=6, batch_size=256, lr=lr,
        )
        t1[name] = r
        print(
            f"  [ResMLP-8L] {name:24s} | {r['sec_per_epoch']:.4f} s/ep | Best: {r['best_acc']:5.2f}% "
            f"| RAM: {r['memory']['total_train_mb']:6.2f} MB"
        )
    if "cifar100_resmlp" in prior_ref and "ndfa_par_fp8_r64" in prior_ref["cifar100_resmlp"]:
        t1["prior_ndfa_par_fp8_r64"] = prior_ref["cifar100_resmlp"]["ndfa_par_fp8_r64"]
    results["cifar100_resmlp"] = t1

    # 2. CIFAR-10 ViT-p8 14L
    print("\n=== Task 2: CIFAR-10 ViT-p8 (depth=3, 14 layers, B=128, 5 epochs) ===")
    xc_tr_img, yc_tr, xc_te_img, yc_te = load_cifar10_raw(data_dir, device)
    vit_fn = lambda: build_vit(3, 32, 8, 128, 4, 256, depth=3, head_dim=256, num_classes=10)
    t2: dict[str, dict] = {}
    for name, kind, prec, rank, oi, lr in [
        ("bp_adamw_fp16", "bp", "fp16", 32, 1, 1.5e-3),
        ("ndfa_par_fp8_r32", "ndfa", "fp8", 32, 1, 0.05),
        ("ndfa_par_fp8_r32_oi2", "ndfa", "fp8", 32, 2, 0.05),
    ]:
        r = _run_one(
            name, vit_fn, xc_tr_img, yc_tr, xc_te_img, yc_te, device,
            kind=kind, prec=prec, rank=rank, ortho_interval=oi,
            epochs=5, batch_size=128, lr=lr,
        )
        t2[name] = r
        print(
            f"  [ViT-14L]   {name:24s} | {r['sec_per_epoch']:.4f} s/ep | Best: {r['best_acc']:5.2f}% "
            f"| RAM: {r['memory']['total_train_mb']:6.2f} MB"
        )
    if "cifar10_vit_p8" in prior_ref and "ndfa_par_fp8_r32" in prior_ref["cifar10_vit_p8"]:
        t2["prior_ndfa_par_fp8_r32"] = prior_ref["cifar10_vit_p8"]["ndfa_par_fp8_r32"]
    results["cifar10_vit_p8"] = t2

    # 3. CIFAR-10 MLP-Mixer 10L
    print("\n=== Task 3: CIFAR-10 MLP-Mixer (depth=2, 10 layers, B=128, 5 epochs) ===")
    mixer_fn = lambda: build_mlp_mixer(3, 32, 8, 128, 2, 64, 256, 10)
    t3: dict[str, dict] = {}
    for name, kind, prec, rank, oi, lr in [
        ("bp_adamw_fp16", "bp", "fp16", 32, 1, 1e-3),
        ("ndfa_par_fp8_r32", "ndfa", "fp8", 32, 1, 0.06),
        ("ndfa_par_fp8_r32_oi2", "ndfa", "fp8", 32, 2, 0.06),
    ]:
        r = _run_one(
            name, mixer_fn, xc_tr_img, yc_tr, xc_te_img, yc_te, device,
            kind=kind, prec=prec, rank=rank, ortho_interval=oi,
            epochs=5, batch_size=128, lr=lr,
        )
        t3[name] = r
        print(
            f"  [Mixer-10L] {name:24s} | {r['sec_per_epoch']:.4f} s/ep | Best: {r['best_acc']:5.2f}% "
            f"| RAM: {r['memory']['total_train_mb']:6.2f} MB"
        )
    if "cifar10_mlpmixer" in prior_ref and "ndfa_par_fp8_r32" in prior_ref["cifar10_mlpmixer"]:
        t3["prior_ndfa_par_fp8_r32"] = prior_ref["cifar10_mlpmixer"]["ndfa_par_fp8_r32"]
    results["cifar10_mlpmixer"] = t3

    # 4. CausalTransformer Next-Token V=32
    print("\n=== Task 4: CausalTF Next-Token (V=32, depth=2, 10 layers, B=128, 6 epochs) ===")
    xt_tr, yt_tr, xt_te, yt_te = build_structured_grammar_dataset(
        device, vocab_size=32, seq_len=33
    )
    tf_fn = lambda: build_causal_transformer(
        vocab_size=32, embed_dim=128, num_heads=4, ffn_dim=256, depth=2, max_seq_len=32
    )
    t4: dict[str, dict] = {}
    for name, kind, prec, rank, oi, lr in [
        ("bp_adamw_fp16", "bp", "fp16", 32, 1, 2e-3),
        ("ndfa_par_fp8_r32", "ndfa", "fp8", 32, 1, 0.14),
        ("ndfa_par_fp8_r32_oi2", "ndfa", "fp8", 32, 2, 0.14),
    ]:
        r = _run_one(
            name, tf_fn, xt_tr, yt_tr, xt_te, yt_te, device,
            kind=kind, prec=prec, rank=rank, ortho_interval=oi,
            epochs=6, batch_size=128, lr=lr, next_token=True,
        )
        t4[name] = r
        print(
            f"  [CausalTF]  {name:24s} | {r['sec_per_epoch']:.4f} s/ep | Best: {r['best_acc']:5.2f}% "
            f"| RAM: {r['memory']['total_train_mb']:6.2f} MB"
        )
    if "causal_tf_next_token" in prior_ref and "ndfa_par_fp8_r32" in prior_ref["causal_tf_next_token"]:
        t4["prior_ndfa_par_fp8_r32"] = prior_ref["causal_tf_next_token"]["ndfa_par_fp8_r32"]
    results["causal_tf_next_token"] = t4

    # 5. Large-Vocabulary LLM Scaling (V=32,768)
    results["llm_large_vocab_32k"] = _bench_llm_large_vocab(device)

    elapsed = round(time.perf_counter() - t_start, 2)
    results["elapsed_sec"] = elapsed
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved GPU optimizations benchmark results to {out_path} in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
