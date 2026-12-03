"""Comprehensive benchmark of ALL 4 SR-ULP forward-propagation pillars and selectable options.

Runs on Apple Silicon MPS (with CPU fallback), evaluates every new flag and combination
across microbenchmarks and real tasks (Fashion-MNIST, CIFAR-10, CIFAR-100, Structured Grammar,
and Content-Based Associative Recall), and writes:
  - ``results/forward_improvements_results.json``
  - ``results/forward_improvements_report.html``
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.benchmark_beyond_mnist import (
    FrozenMultiScaleConvExtractor,
    SavedActivationCounter,
    _model_param_buf_bytes,
    _release,
    _sync,
    eval_classification,
    load_cifar10_raw,
    load_fashion_mnist_flat,
    measure_bp_memory_mb,
    set_seed,
)
from experiments.benchmark_ndfa_sr_ulp import load_cifar100_raw
from experiments.benchmark_transformer_rnn import (
    build_structured_grammar_dataset,
    eval_next_token,
)
from gray_ap import (
    FP8Linear,
    SRULPOptimizer,
    build_causal_transformer,
    build_fp8_mlp,
    build_res_mlp,
    build_vit,
    convert_to_fp8,
    is_metal_available,
    quantize_fp8_activation,
)


def _measure_ap_phys_memory_mb(model: nn.Module, opt_ap: SRULPOptimizer) -> dict[str, float]:
    """Measure live SR-ULP memory including scale metadata and physical vs logical caches."""
    total_params, weight_bytes = _model_param_buf_bytes(model)
    scale_bytes = opt_ap.scale_memory_bytes()
    pure_param_bytes = sum(int(p.numel()) * int(p.element_size()) for p in model.parameters())
    other_buf_bytes = max(weight_bytes - pure_param_bytes - scale_bytes, 0)
    w_only_bytes = pure_param_bytes + other_buf_bytes
    opt_state_bytes = opt_ap.extra_state_memory_bytes() + opt_ap.feedback_memory_bytes()
    log_act_bytes = int(opt_ap.last_cache_bytes)
    phys_act_bytes = int(opt_ap.last_physical_cache_bytes)
    total_phys = w_only_bytes + scale_bytes + opt_state_bytes + phys_act_bytes
    return {
        "total_params": int(total_params),
        "weight_mb": round(w_only_bytes / (1024**2), 4),
        "scale_meta_kb": round(scale_bytes / 1024.0, 2),
        "opt_state_mb": round(opt_state_bytes / (1024**2), 4),
        "logical_act_mb": round(log_act_bytes / (1024**2), 4),
        "physical_act_mb": round(phys_act_bytes / (1024**2), 4),
        "logical_cache_bytes": log_act_bytes,
        "physical_cache_bytes": phys_act_bytes,
        "total_phys_train_mb": round(total_phys / (1024**2), 4),
    }


def _train_eval_run(
    label: str,
    build_fn,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    device: torch.device,
    *,
    kind: str = "ap",
    prec: str = "fp8",
    epochs: int = 5,
    batch_size: int = 256,
    lr: float = 0.08,
    weight_decay: float = 1e-4,
    next_token: bool = False,
    recall_eval_fn=None,
    convert_w_scale_mode: str = "static_tensor",
    use_fused_fwd: bool = False,
    use_forward_step: bool = True,
    opt_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run standardized warmup memory check + fixed-seed cosine training run."""
    opt_kwargs = dict(opt_kwargs or {})
    kb = "auto" if device.type in ("mps", "cuda") else "torch"

    def _make():
        set_seed(0)
        _release(device)
        m = build_fn().to(device=device, dtype=torch.float16)
        if kind == "bp":
            obp = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-2, eps=1e-4)
            return m, obp, None
        if prec == "fp8":
            convert_to_fp8(
                m,
                use_fused_forward=use_fused_fwd,
                kernel_backend=kb,
                weight_scale_mode=convert_w_scale_mode,
            )
        oap = SRULPOptimizer(
            m,
            float_dtype=prec,
            lr=lr,
            weight_decay=weight_decay,
            kernel_backend=kb,
            seed=0,
            **opt_kwargs,
        )
        return m, None, oap

    # Warmup & live memory measurement
    model, opt_bp, opt_ap = _make()
    model.train()
    xb0 = x_tr[: min(batch_size, int(x_tr.shape[0]))]
    yb0 = y_tr[: min(batch_size, int(y_tr.shape[0]))]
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
        bp_mem = measure_bp_memory_mb(model, opt_bp, act_ctr.total_bytes)
        mem = {
            "total_params": int(bp_mem["total_params"]),
            "weight_mb": round(float(bp_mem["weight_mb"]), 4),
            "scale_meta_kb": 0.0,
            "opt_state_mb": round(float(bp_mem["opt_state_mb"]), 4),
            "logical_act_mb": round(float(bp_mem["act_mb"]), 4),
            "physical_act_mb": round(float(bp_mem["act_mb"]), 4),
            "logical_cache_bytes": int(act_ctr.total_bytes),
            "physical_cache_bytes": int(act_ctr.total_bytes),
            "total_phys_train_mb": round(float(bp_mem["total_train_mb"]), 4),
        }
    else:
        assert opt_ap is not None
        if use_forward_step:
            opt_ap.forward_step(xb0, yb0)
        else:
            opt_ap.step(logits=model(xb0), target=yb0)
        mem = _measure_ap_phys_memory_mb(model, opt_ap)
        opt_ap.remove_hooks()
    _sync(device)

    # Fresh reset for training metrics
    model, opt_bp, opt_ap = _make()
    n_tr = int(x_tr.shape[0])
    ep_times: list[float] = []
    hist: list[float] = []
    recall_hist: list[float] = []

    try:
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
                    if use_forward_step:
                        opt_ap.forward_step(xb, yb)
                    else:
                        opt_ap.step(logits=model(xb), target=yb)

            _sync(device)
            ep_times.append(time.perf_counter() - t0)

            if recall_eval_fn is not None:
                tok_acc, rec_acc = recall_eval_fn(model, x_te, y_te)
                hist.append(round(tok_acc, 2))
                recall_hist.append(round(rec_acc, 2))
            elif next_token:
                acc_v, _ = eval_next_token(model, x_te, y_te)
                hist.append(round(acc_v, 2))
            else:
                acc_v = eval_classification(model, x_te, y_te, torch.float16)
                hist.append(round(acc_v, 2))
    finally:
        if opt_ap is not None:
            opt_ap.remove_hooks()

    out: dict[str, Any] = {
        "label": label,
        "best_acc": max(hist),
        "final_acc": hist[-1],
        "acc_history": hist,
        "sec_per_epoch": round(float(np.mean(ep_times)), 4),
        "memory": mem,
    }
    if recall_hist:
        out["best_recall_acc"] = max(recall_hist)
        out["final_recall_acc"] = recall_hist[-1]
    return out


# ---------------------------------------------------------------------------
# Section 1: Pillar 1 (Numerical Precision & Scaling)
# ---------------------------------------------------------------------------


def bench_pillar_1(
    device: torch.device,
    fmnist_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    c100_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> dict[str, Any]:
    print("\n=== Pillar 1: Numerical Precision & Dynamic Scaling ===")
    act_grid: dict[str, dict[str, Any]] = {}
    probes = [("sub_ulp_0.004", 0.004), ("mid_0.5", 0.5), ("outlier_600.0", 600.0)]
    for qm in ("rtn", "sr_ulp"):
        for sm in ("none", "rms_fixed", "dynamic_pot"):
            row: dict[str, Any] = {"act_quant_mode": qm, "act_scale_mode": sm}
            for tag, val in probes:
                x = torch.full((4096, 128), val, device=device, dtype=torch.float16)
                if sm == "none":
                    sc = 1.0
                elif sm == "rms_fixed":
                    sc = 1.0 / 64.0
                else:
                    amax = float(x.abs().max().item())
                    sc = float(2.0 ** math.ceil(math.log2(max(amax, 1e-8) / 224.0)))
                q = quantize_fp8_activation(x, x_scale=sc, quant_mode=qm, seed_step=17)
                rec = q.float() * sc
                row[f"{tag}_bias"] = float(abs(float(rec.mean().item()) - val))
                row[f"{tag}_rmse"] = float((rec - x.float()).square().mean().sqrt().item())
            act_grid[f"{qm}__{sm}"] = row

    torch.manual_seed(0)
    row_scales = torch.logspace(-4.0, 0.0, 512, device=device)
    w_base = torch.randn(512, 512, device=device, dtype=torch.float32) * row_scales.unsqueeze(1)
    lin = nn.Linear(512, 512, bias=False, device=device)
    with torch.no_grad():
        lin.weight.copy_(w_base)

    weight_grid: dict[str, dict[str, Any]] = {}
    for wsm in ("static_tensor", "dynamic_pot", "row_e8m0"):
        fp8_l = FP8Linear.from_linear(lin, weight_scale_mode=wsm)
        w_rec = fp8_l.to_linear(torch.float32).weight
        diff = w_rec - w_base
        quiet_diff = diff[:128]
        quiet_ref = w_base[:128]
        weight_grid[wsm] = {
            "overall_mse": float(diff.square().mean().item()),
            "quiet_rows_mse": float(quiet_diff.square().mean().item()),
            "quiet_rows_rel_rmse": float(
                (quiet_diff.square().mean().sqrt() / quiet_ref.square().mean().sqrt().clamp_min(1e-12)).item()
            ),
            "scale_meta_bytes": int(fp8_l.scale_memory_bytes()),
        }

    xf_tr, yf_tr, xf_te, yf_te = fmnist_data
    xc_tr, yc_tr, xc_te, yc_te = c100_data
    configs = [
        ("rtn_none_static", "ap", "fp8", 0.08, {"act_quant_mode": "rtn", "act_scale_mode": "none", "weight_scale_mode": "static_tensor"}),
        ("sr_ulp_none_static", "ap", "fp8", 0.08, {"act_quant_mode": "sr_ulp", "act_scale_mode": "none", "weight_scale_mode": "static_tensor"}),
        ("rtn_rms_fixed_static", "ap", "fp8", 0.08, {"act_quant_mode": "rtn", "act_scale_mode": "rms_fixed", "weight_scale_mode": "static_tensor"}),
        ("rtn_dynamic_pot_static", "ap", "fp8", 0.08, {"act_quant_mode": "rtn", "act_scale_mode": "dynamic_pot", "weight_scale_mode": "static_tensor"}),
        ("rtn_none_wdynamic_pot", "ap", "fp8", 0.08, {"act_quant_mode": "rtn", "act_scale_mode": "none", "weight_scale_mode": "dynamic_pot", "rescale_interval": 25}),
        ("rtn_none_row_e8m0", "ap", "fp8", 0.08, {"act_quant_mode": "rtn", "act_scale_mode": "none", "weight_scale_mode": "row_e8m0", "rescale_interval": 25}),
        ("pillar1_combined", "ap", "fp8", 0.08, {"act_quant_mode": "sr_ulp", "act_scale_mode": "dynamic_pot", "weight_scale_mode": "row_e8m0", "rescale_interval": 25}),
        ("bp_adamw_fp16", "bp", "fp16", 1e-3, {}),
    ]

    from gray_ap import build_mlp

    mlp_fn = lambda: build_mlp(784, (512, 512, 512), 10)
    res_fn = lambda: build_res_mlp(3072, 512, 512, depth=3, num_classes=100)

    fmnist_runs: dict[str, Any] = {}
    c100_runs: dict[str, Any] = {}
    for name, kind, prec, lr, kw in configs:
        wsm = kw.get("weight_scale_mode", "static_tensor")
        opt_kw = {"act_cache_mode": "fp8", **kw} if kind == "ap" else {}
        r_fm = _train_eval_run(
            name, mlp_fn, xf_tr, yf_tr, xf_te, yf_te, device,
            kind=kind, prec=prec, epochs=5, batch_size=256, lr=lr,
            convert_w_scale_mode=wsm, opt_kwargs=opt_kw,
        )
        fmnist_runs[name] = r_fm
        r_c = _train_eval_run(
            name, res_fn, xc_tr, yc_tr, xc_te, yc_te, device,
            kind=kind, prec=prec, epochs=5, batch_size=256, lr=(0.07 if kind == "ap" else 1e-3),
            convert_w_scale_mode=wsm, opt_kwargs=opt_kw,
        )
        c100_runs[name] = r_c
        print(
            f"  [P1] {name:24s} | FMNIST: {r_fm['best_acc']:5.2f}% ({r_fm['sec_per_epoch']:.3f}s) "
            f"| C100: {r_c['best_acc']:5.2f}% ({r_c['sec_per_epoch']:.3f}s) | scaleKB={r_c['memory']['scale_meta_kb']}"
        )

    return {
        "micro_act_grid": act_grid,
        "micro_weight_grid": weight_grid,
        "fmnist_mlp4l": fmnist_runs,
        "cifar100_resmlp3": c100_runs,
    }


# ---------------------------------------------------------------------------
# Section 2: Pillar 2 (Fused Kernels, 1-Bit Gate Packing, Dedup)
# ---------------------------------------------------------------------------


def bench_pillar_2(
    device: torch.device,
    fmnist_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    grammar_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> dict[str, Any]:
    print("\n=== Pillar 2: Fused Forward, 1-Bit Gate Packing & Cache Dedup ===")
    kb = "auto" if device.type in ("mps", "cuda") else "torch"

    torch.manual_seed(1)
    x_m = torch.randn(256, 1024, device=device, dtype=torch.float16)
    y_m = torch.arange(256, device=device) % 100
    grid_micro: dict[str, Any] = {}
    xf_tr, yf_tr, xf_te, yf_te = fmnist_data
    from gray_ap import build_mlp

    fm_mlp_fn = lambda: build_mlp(784, (1024, 1024), 10)
    grid_fmnist: dict[str, Any] = {}

    for fm in ("auto", "standard", "fused", "fused_epilogue"):
        for gm in ("bool", "bit1"):
            key = f"{fm}__{gm}"
            mlp = build_fp8_mlp(1024, (1024, 1024, 1024), 100, device=device)
            opt = SRULPOptimizer(
                mlp,
                float_dtype="fp8",
                lr=0.05,
                forward_mode=fm,
                gate_pack_mode=gm,
                kernel_backend=kb,
            )
            for _ in range(4):
                opt.step(logits=mlp(x_m), target=y_m)
            _sync(device)

            opt._capture_enabled = False
            t0 = time.perf_counter()
            for _ in range(30):
                mlp(x_m)
            _sync(device)
            fwd_ms = (time.perf_counter() - t0) * 1000.0 / 30.0
            opt._capture_enabled = True

            t0 = time.perf_counter()
            for _ in range(30):
                opt.step(logits=mlp(x_m), target=y_m)
            _sync(device)
            step_ms = (time.perf_counter() - t0) * 1000.0 / 30.0

            grid_micro[key] = {
                "forward_mode": fm,
                "gate_pack_mode": gm,
                "fwd_ms": round(fwd_ms, 3),
                "step_ms": round(step_ms, 3),
                "logical_cache_bytes": int(opt.last_cache_bytes),
                "physical_cache_bytes": int(opt.last_physical_cache_bytes),
            }
            opt.remove_hooks()
            _release(device)

            r_fm = _train_eval_run(
                key, fm_mlp_fn, xf_tr, yf_tr, xf_te, yf_te, device,
                kind="ap", prec="fp8", epochs=5, batch_size=256, lr=0.08,
                use_forward_step=False,
                opt_kwargs={"forward_mode": fm, "gate_pack_mode": gm},
            )
            grid_fmnist[key] = r_fm
            print(
                f"  [P2 4x2] {key:22s} | fwd={fwd_ms:5.2f}ms step={step_ms:5.2f}ms "
                f"| phys={grid_micro[key]['physical_cache_bytes']/1024:6.1f}KB "
                f"| FMNIST={r_fm['best_acc']:5.2f}% ({r_fm['sec_per_epoch']:.3f}s)"
            )

    xg_tr, yg_tr, xg_te, yg_te = grammar_data
    ct_fn = lambda: build_causal_transformer(
        vocab_size=32,
        embed_dim=128,
        num_heads=4,
        ffn_dim=256,
        depth=3,
        max_seq_len=32,
        attn_qk_mode="trainable",
        attn_forward_mode="full",
    )
    dedup_grid: dict[str, Any] = {}
    base_bytes = None
    for dedup in (False, True):
        for gm in ("bool", "bit1"):
            key = f"dedup={dedup}__gate={gm}"
            r_g = _train_eval_run(
                key, ct_fn, xg_tr, yg_tr, xg_te, yg_te, device,
                kind="ap", prec="fp8", epochs=5, batch_size=128, lr=0.10,
                next_token=True, use_forward_step=False,
                opt_kwargs={
                    "act_cache_mode": "fp8",
                    "dedup_act_cache": dedup,
                    "gate_pack_mode": gm,
                },
            )
            pb = int(r_g["memory"]["physical_cache_bytes"])
            if base_bytes is None:
                base_bytes = pb
            r_g["savings_vs_base_pct"] = round(100.0 * (base_bytes - pb) / max(base_bytes, 1), 2)
            dedup_grid[key] = r_g
            print(
                f"  [P2 2x2] {key:24s} | Acc={r_g['best_acc']:5.2f}% | {r_g['sec_per_epoch']:.3f}s/ep "
                f"| phys={pb/1024:6.1f}KB ({r_g['savings_vs_base_pct']:+.1f}%)"
            )

    return {
        "micro_4x2_wide_mlp": grid_micro,
        "fmnist_4x2_mlp1024": grid_fmnist,
        "grammar_2x2_dedup_gate_ct3": dedup_grid,
    }


# ---------------------------------------------------------------------------
# Section 3: Pillar 3 (Streaming Block-Local, Picard Depth, Early Exit)
# ---------------------------------------------------------------------------


def bench_pillar_3(
    device: torch.device,
    c100_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    fmnist_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> dict[str, Any]:
    print("\n=== Pillar 3: Parallel Modes, Picard Depth & NDFA Early Exit ===")
    kb = "auto" if device.type in ("mps", "cuda") else "torch"
    xc_tr, yc_tr, xc_te, yc_te = c100_data
    res4_fn = lambda: build_res_mlp(3072, 512, 512, depth=4, num_classes=100)

    pmode_c100: dict[str, Any] = {}
    for fb in ("local_jacobian", "ndfa"):
        pmodes = (
            ("none", "delayed_pipeline", "block_local", "streaming_block_local")
            if fb == "local_jacobian"
            else ("none", "block_local", "streaming_block_local")
        )
        for pm in pmodes:
            key = f"{fb}__{pm}"
            r = _train_eval_run(
                key, res4_fn, xc_tr, yc_tr, xc_te, yc_te, device,
                kind="ap", prec="fp8", epochs=5, batch_size=256, lr=0.07,
                use_forward_step=True,
                opt_kwargs={"feedback_mode": fb, "parallel_mode": pm, "ndfa_rank": 64},
            )
            pmode_c100[key] = r
            print(
                f"  [P3A] {key:32s} | Acc={r['best_acc']:5.2f}% | {r['sec_per_epoch']:.3f}s/ep "
                f"| phys_act={r['memory']['physical_act_mb']:.4f}MB"
            )

    depth_scaling: dict[str, Any] = {}
    x_ds = torch.randn(256, 512, device=device, dtype=torch.float16)
    y_ds = torch.randint(0, 100, (256,), device=device)
    for depth in (4, 8, 12):
        row_ds: dict[str, Any] = {}
        for pm in ("none", "delayed_pipeline", "block_local", "streaming_block_local"):
            m = convert_to_fp8(build_res_mlp(512, 512, 512, depth=depth, num_classes=100).to(device))
            opt = SRULPOptimizer(m, float_dtype="fp8", lr=0.07, parallel_mode=pm, kernel_backend=kb)
            for _ in range(3):
                opt.forward_step(x_ds, y_ds)
            _sync(device)
            t0 = time.perf_counter()
            for _ in range(25):
                opt.forward_step(x_ds, y_ds)
            _sync(device)
            row_ds[pm] = {
                "ms_per_step": round((time.perf_counter() - t0) * 1000.0 / 25.0, 3),
                "physical_cache_bytes": int(opt.last_physical_cache_bytes),
            }
            opt.remove_hooks()
            _release(device)
        depth_scaling[f"depth_{depth}"] = row_ds

    picard_c100: dict[str, Any] = {}
    set_seed(0)
    m_seq_ref = convert_to_fp8(res4_fn().to(device))
    m_seq_ref.eval()
    ref_out = m_seq_ref(xc_te[:64])

    for name, dmode, psteps, pdamp in [
        ("sequential", "sequential", 2, 1.0),
        ("picard_s1_d1.0", "picard", 1, 1.0),
        ("picard_s2_d1.0", "picard", 2, 1.0),
        ("picard_s2_d0.8", "picard", 2, 0.8),
        ("picard_s4_d1.0_exact", "picard", 4, 1.0),
    ]:
        set_seed(0)
        m_cmp = convert_to_fp8(res4_fn().to(device))
        m_cmp.load_state_dict(m_seq_ref.state_dict())
        o_cmp = SRULPOptimizer(
            m_cmp,
            float_dtype="fp8",
            depth_forward_mode=dmode,
            picard_steps=psteps,
            picard_damping=pdamp,
            kernel_backend=kb,
        )
        m_cmp.eval()
        max_diff = float((m_cmp(xc_te[:64]).float() - ref_out.float()).abs().max().item())
        o_cmp.remove_hooks()

        r_p = _train_eval_run(
            name, res4_fn, xc_tr, yc_tr, xc_te, yc_te, device,
            kind="ap", prec="fp8", epochs=5, batch_size=256, lr=0.07,
            use_forward_step=False,
            opt_kwargs={"depth_forward_mode": dmode, "picard_steps": psteps, "picard_damping": pdamp},
        )
        r_p["init_max_abs_diff_vs_seq"] = round(max_diff, 5)
        picard_c100[name] = r_p
        print(
            f"  [P3B] {name:24s} | Acc={r_p['best_acc']:5.2f}% | {r_p['sec_per_epoch']:.3f}s/ep "
            f"| init_diff={max_diff:.4f}"
        )

    xf_tr, yf_tr, xf_te, yf_te = fmnist_data
    res_fm_fn = lambda: build_res_mlp(784, 256, 256, depth=4, num_classes=10)
    early_exit_res: dict[str, Any] = {}
    for fb in ("ndfa", "ndfa_shared", "ndfa_rf"):
        set_seed(0)
        _release(device)
        m_ee = convert_to_fp8(res_fm_fn().to(device))
        opt_ee = SRULPOptimizer(
            m_ee, float_dtype="fp8", lr=0.09, feedback_mode=fb, ndfa_rank=64, ndfa_lr_mult=2.0, kernel_backend=kb
        )
        n_tr = int(xf_tr.shape[0])
        for _ in range(5):
            perm = torch.randperm(n_tr, device=device)
            m_ee.train()
            for s in range(0, n_tr, 256):
                idx = perm[s : s + 256]
                opt_ee.step(logits=m_ee(xf_tr[idx]), target=yf_tr[idx])

        thresh_res: dict[str, Any] = {}
        m_ee.eval()
        for thr in (0.55, 0.70, 0.80, 0.90, 0.95, 1.01):
            correct = 0
            tot = 0
            blks_sum = 0
            exits = 0
            n_batches = 0
            _sync(device)
            t0 = time.perf_counter()
            for s in range(0, int(xf_te.shape[0]), 64):
                xb = xf_te[s : s + 64]
                yb = yf_te[s : s + 64]
                lg, st = opt_ee.predict_early_exit(xb, confidence_threshold=thr, return_stats=True)
                correct += int((lg.argmax(dim=-1) == yb).sum().item())
                tot += int(yb.shape[0])
                blks_sum += int(st["blocks_executed"])
                exits += 1 if st["early_exited"] else 0
                n_batches += 1
            _sync(device)
            thresh_res[f"thr_{thr:.2f}"] = {
                "threshold": thr,
                "test_acc": round(100.0 * correct / max(tot, 1), 2),
                "avg_blocks_executed": round(blks_sum / max(n_batches, 1), 2),
                "total_blocks": 4,
                "early_exit_pct": round(100.0 * exits / max(n_batches, 1), 1),
                "infer_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        early_exit_res[fb] = thresh_res
        opt_ee.remove_hooks()
        print(
            f"  [P3C] {fb:12s} | thr=0.70 acc={thresh_res['thr_0.70']['test_acc']:5.2f}% "
            f"(avg_blk={thresh_res['thr_0.70']['avg_blocks_executed']}/4) "
            f"| full acc={thresh_res['thr_1.01']['test_acc']:5.2f}%"
        )

    return {
        "cifar100_parallel_modes": pmode_c100,
        "resmlp_depth_scaling": depth_scaling,
        "cifar100_picard_modes": picard_c100,
        "fmnist_early_exit": early_exit_res,
    }


# ---------------------------------------------------------------------------
# Section 4: Pillar 4 (Trainable 1-Byte Q/K & O(1) Chunked Attention)
# ---------------------------------------------------------------------------


def _build_associative_recall_dataset(
    device: torch.device,
    *,
    num_keys: int = 8,
    num_vals: int = 8,
    num_pairs: int = 6,
    num_queries: int = 4,
    n_train: int = 6000,
    n_test: int = 1000,
    seed: int = 123,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    """Content-based Induction/Associative Recall sequence dataset."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n_tot = n_train + n_test
    t_len = 2 * num_pairs + 2 * num_queries
    seqs = torch.empty((n_tot, t_len + 1), dtype=torch.long)

    query_pred_positions = [2 * num_pairs + 2 * j for j in range(num_queries)]
    for i in range(n_tot):
        keys = torch.randperm(num_keys, generator=gen)[:num_pairs]
        vals = torch.randint(num_keys, num_keys + num_vals, (num_pairs,), generator=gen)
        row: list[int] = []
        for k, v in zip(keys.tolist(), vals.tolist(), strict=True):
            row.extend([k, v])
        q_idxs = torch.randint(0, max(num_pairs - 1, 1), (num_queries,), generator=gen).tolist()
        for qi in q_idxs:
            row.extend([int(keys[qi].item()), int(vals[qi].item())])
        row.append(num_keys + num_vals)
        seqs[i] = torch.tensor(row[: t_len + 1], dtype=torch.long)

    x_all = seqs[:, :-1].to(device)
    y_all = seqs[:, 1:].to(device)
    return x_all[:n_train], y_all[:n_train], x_all[n_train:], y_all[n_train:], query_pred_positions


@torch.no_grad()
def _eval_associative_recall(
    model: nn.Module,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    query_positions: list[int],
) -> tuple[float, float]:
    was_train = model.training
    model.eval()
    logits = model(x_te).float()
    preds = logits.argmax(dim=-1)
    tok_acc = float((preds == y_te).float().mean().item()) * 100.0
    pos_t = torch.tensor(query_positions, device=x_te.device, dtype=torch.long)
    rec_acc = float((preds[:, pos_t] == y_te[:, pos_t]).float().mean().item()) * 100.0
    if was_train:
        model.train()
    return tok_acc, rec_acc


def bench_pillar_4(
    device: torch.device,
    grammar_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    c10_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> dict[str, Any]:
    print("\n=== Pillar 4: Trainable 1-Byte Q/K & O(1) Chunked Attention ===")
    kb = "auto" if device.type in ("mps", "cuda") else "torch"

    xr_tr, yr_tr, xr_te, yr_te, q_pos = _build_associative_recall_dataset(device)
    vocab_rec = 20
    rec_eval = lambda m, xt, yt: _eval_associative_recall(m, xt, yt, q_pos)

    rec_runs: dict[str, Any] = {}
    gram_runs: dict[str, Any] = {}
    vit_runs: dict[str, Any] = {}

    xg_tr, yg_tr, xg_te, yg_te = grammar_data
    x10_tr, y10_tr, x10_te, y10_te = c10_data

    combos = [
        ("frozen__full", "ap", "fp8", 0.10, "frozen", "full"),
        ("frozen__chunked", "ap", "fp8", 0.10, "frozen", "chunked"),
        ("trainable__full", "ap", "fp8", 0.10, "trainable", "full"),
        ("trainable__chunked", "ap", "fp8", 0.10, "trainable", "chunked"),
        ("bp_adamw_fp16", "bp", "fp16", 2e-3, "trainable", "full"),
    ]

    for label, kind, prec, lr, qkm, afm in combos:
        rec_fn = lambda _qkm=qkm, _afm=afm: build_causal_transformer(
            vocab_size=vocab_rec,
            embed_dim=96,
            num_heads=4,
            ffn_dim=192,
            depth=2,
            max_seq_len=24,
            attn_qk_mode=_qkm,
            attn_forward_mode=_afm,
            attn_chunk_size=8,
        )
        r_rec = _train_eval_run(
            label, rec_fn, xr_tr, yr_tr, xr_te, yr_te, device,
            kind=kind, prec=prec, epochs=10, batch_size=128, lr=lr,
            next_token=True, recall_eval_fn=rec_eval, use_forward_step=False,
        )
        rec_runs[label] = r_rec

        gram_fn = lambda _qkm=qkm, _afm=afm: build_causal_transformer(
            vocab_size=32,
            embed_dim=128,
            num_heads=4,
            ffn_dim=256,
            depth=2,
            max_seq_len=32,
            attn_qk_mode=_qkm,
            attn_forward_mode=_afm,
            attn_chunk_size=16,
        )
        r_g = _train_eval_run(
            label, gram_fn, xg_tr, yg_tr, xg_te, yg_te, device,
            kind=kind, prec=prec, epochs=5, batch_size=128, lr=lr,
            next_token=True, use_forward_step=False,
        )
        gram_runs[label] = r_g

        vit_fn = lambda _qkm=qkm, _afm=afm: build_vit(
            3, 32, 8, 128, 4, 256, depth=3, head_dim=256, num_classes=10,
            attn_qk_mode=_qkm, attn_forward_mode=_afm, attn_chunk_size=8,
        )
        r_v = _train_eval_run(
            label, vit_fn, x10_tr, y10_tr, x10_te, y10_te, device,
            kind=kind, prec=prec, epochs=5, batch_size=128,
            lr=(0.05 if kind == "ap" else 1.5e-3),
            next_token=False, use_forward_step=False,
        )
        vit_runs[label] = r_v
        print(
            f"  [P4A] {label:20s} | RecallQuery: {r_rec['best_recall_acc']:5.2f}% "
            f"| Grammar: {r_g['best_acc']:5.2f}% | ViT-C10: {r_v['best_acc']:5.2f}%"
        )

    seq_scaling: dict[str, Any] = {}
    for t_len in (64, 128, 256, 512):
        row_t: dict[str, Any] = {}
        x_s = torch.randint(0, 16, (16, t_len), device=device)
        y_s = torch.roll(x_s, -1, dims=1)
        modes_b = [("full", 0)] + [("chunked", cs) for cs in (16, 32, 64) if cs <= t_len]
        for afm, cs in modes_b:
            set_seed(0)
            m = convert_to_fp8(
                build_causal_transformer(
                    vocab_size=16,
                    embed_dim=128,
                    num_heads=4,
                    ffn_dim=256,
                    depth=1,
                    max_seq_len=max(t_len, 64),
                    attn_qk_mode="trainable",
                    attn_forward_mode=afm,
                    attn_chunk_size=(cs if cs > 0 else 64),
                ).to(device)
            )
            opt = SRULPOptimizer(m, float_dtype="fp8", lr=0.08, kernel_backend=kb)
            for _ in range(3):
                opt.step(logits=m(x_s), target=y_s)
            _sync(device)
            t0 = time.perf_counter()
            for _ in range(15):
                opt.step(logits=m(x_s), target=y_s)
            _sync(device)
            ms = (time.perf_counter() - t0) * 1000.0 / 15.0
            score_mat_kb = (
                16 * 4 * t_len * t_len * 4 / 1024.0
                if afm == "full"
                else 16 * 4 * cs * cs * 4 / 1024.0
            )
            row_t[afm if afm == "full" else f"chunked_c{cs}"] = {
                "ms_per_step": round(ms, 3),
                "attn_score_tensor_kb": round(score_mat_kb, 1),
            }
            opt.remove_hooks()
            _release(device)
        seq_scaling[f"T_{t_len}"] = row_t

    return {
        "associative_recall": rec_runs,
        "grammar_next_token": gram_runs,
        "cifar10_vit_p8": vit_runs,
        "seq_length_scaling": seq_scaling,
    }


# ---------------------------------------------------------------------------
# Section 5: Grand Integration Comparison
# ---------------------------------------------------------------------------


def bench_integration(
    device: torch.device,
    c100_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    c10_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> dict[str, Any]:
    print("\n=== Grand Integration Comparison ===")
    xc_tr, yc_tr, xc_te, yc_te = c100_data
    x10_tr, y10_tr, x10_te, y10_te = c10_data

    res4_fn = lambda: build_res_mlp(3072, 512, 512, depth=4, num_classes=100)
    vit_fn_frozen = lambda: build_vit(3, 32, 8, 128, 4, 256, depth=3, head_dim=256, num_classes=10)
    vit_fn_train_qk = lambda: build_vit(
        3, 32, 8, 128, 4, 256, depth=3, head_dim=256, num_classes=10,
        attn_qk_mode="trainable", attn_forward_mode="chunked", attn_chunk_size=8,
    )

    c100_res: dict[str, Any] = {}
    vit_res: dict[str, Any] = {}

    presets = [
        ("bp_adamw_fp16", "bp", "fp16", 1e-3, False, "static_tensor", False, {}),
        (
            "sr_ulp_fp8_legacy",
            "ap",
            "fp8",
            0.07,
            False,
            "static_tensor",
            False,
            {"act_cache_mode": "float", "gate_pack_mode": "bool", "parallel_mode": "none"},
        ),
        (
            "sr_ulp_fp8_all_pillars_fast",
            "ap",
            "fp8",
            0.07,
            True,
            "row_e8m0",
            False,
            {
                "act_cache_mode": "fp8",
                "act_quant_mode": "sr_ulp",
                "act_scale_mode": "dynamic_pot",
                "weight_scale_mode": "row_e8m0",
                "forward_mode": "fused_epilogue",
                "gate_pack_mode": "bit1",
                "dedup_act_cache": True,
                "depth_forward_mode": "picard",
                "picard_steps": 2,
            },
        ),
        (
            "sr_ulp_fp8_all_pillars_streaming_lowmem",
            "ap",
            "fp8",
            0.07,
            True,
            "row_e8m0",
            True,
            {
                "act_cache_mode": "fp8",
                "act_quant_mode": "sr_ulp",
                "act_scale_mode": "dynamic_pot",
                "weight_scale_mode": "row_e8m0",
                "forward_mode": "fused",
                "gate_pack_mode": "bit1",
                "dedup_act_cache": True,
                "parallel_mode": "streaming_block_local",
            },
        ),
    ]

    for name, kind, prec, lr, fused_fwd, wsm, use_fs, kw in presets:
        rc = _train_eval_run(
            name, res4_fn, xc_tr, yc_tr, xc_te, yc_te, device,
            kind=kind, prec=prec, epochs=5, batch_size=256, lr=lr,
            convert_w_scale_mode=wsm, use_fused_fwd=fused_fwd, use_forward_step=use_fs,
            opt_kwargs=kw,
        )
        c100_res[name] = rc

        v_builder = vit_fn_train_qk if ("all_pillars" in name) else vit_fn_frozen
        rv = _train_eval_run(
            name, v_builder, x10_tr, y10_tr, x10_te, y10_te, device,
            kind=kind, prec=prec, epochs=5, batch_size=128,
            lr=(0.05 if kind == "ap" else 1.5e-3),
            convert_w_scale_mode=wsm, use_fused_fwd=fused_fwd, use_forward_step=use_fs,
            opt_kwargs=kw,
        )
        vit_res[name] = rv
        print(
            f"  [INT] {name:40s} | C100: {rc['best_acc']:5.2f}% ({rc['sec_per_epoch']:.3f}s, {rc['memory']['total_phys_train_mb']:.2f}MB) "
            f"| ViT-C10: {rv['best_acc']:5.2f}% ({rv['sec_per_epoch']:.3f}s, {rv['memory']['total_phys_train_mb']:.2f}MB)"
        )

    return {"cifar100_resmlp4": c100_res, "cifar10_vit_p8": vit_res}


# ---------------------------------------------------------------------------
# HTML Report Generator
# ---------------------------------------------------------------------------


def _build_html_report(results: dict[str, Any]) -> str:
    def _tbl(headers: list[str], rows: list[list[str]]) -> str:
        th = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
        trs = "".join(
            "<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>"
            for r in rows
        )
        return f"<table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table>"

    sections: list[str] = []

    p1 = results["pillar_1"]
    p1_rows = [
        [
            k,
            f"{v['best_acc']:.2f}%",
            f"{v['sec_per_epoch']:.3f}s",
            f"{p1['cifar100_resmlp3'][k]['best_acc']:.2f}%",
            f"{p1['cifar100_resmlp3'][k]['sec_per_epoch']:.3f}s",
            f"{v['memory']['scale_meta_kb']:.2f} KB",
            f"{v['memory']['total_phys_train_mb']:.2f} MB",
        ]
        for k, v in p1["fmnist_mlp4l"].items()
    ]
    w_rows = [
        [k, f"{v['overall_mse']:.3e}", f"{v['quiet_rows_mse']:.3e}", f"{v['quiet_rows_rel_rmse']:.4f}", f"{v['scale_meta_bytes']} B"]
        for k, v in p1["micro_weight_grid"].items()
    ]
    sections.append(
        "<h2>Pillar 1: Numerical Precision & Dynamic Scaling</h2>"
        + _tbl(["Weight Scale Mode", "Overall MSE", "Quiet Rows MSE", "Quiet Rel-RMSE", "Scale Meta"], w_rows)
        + _tbl(["Config", "FMNIST Best", "FMNIST s/ep", "C100 Best", "C100 s/ep", "Scale Meta", "Phys RAM"], p1_rows)
    )

    p2 = results["pillar_2"]
    p2a_rows = [
        [
            k,
            f"{v['fwd_ms']:.2f} ms",
            f"{v['step_ms']:.2f} ms",
            f"{v['physical_cache_bytes']/1024:.1f} KB",
            f"{p2['fmnist_4x2_mlp1024'][k]['best_acc']:.2f}%",
            f"{p2['fmnist_4x2_mlp1024'][k]['sec_per_epoch']:.3f}s",
        ]
        for k, v in p2["micro_4x2_wide_mlp"].items()
    ]
    p2b_rows = [
        [
            k,
            f"{v['best_acc']:.2f}%",
            f"{v['sec_per_epoch']:.3f}s",
            f"{v['memory']['physical_cache_bytes']/1024:.1f} KB",
            f"{v['savings_vs_base_pct']:+.1f}%",
        ]
        for k, v in p2["grammar_2x2_dedup_gate_ct3"].items()
    ]
    sections.append(
        "<h2>Pillar 2: Fused Forward Kernels, 1-Bit Gate Packing & Cache Dedup</h2>"
        + _tbl(["forward_mode x gate_pack", "Fwd ms", "Step ms", "Phys Cache", "FMNIST Acc", "FMNIST s/ep"], p2a_rows)
        + _tbl(["CausalTF Dedup x Gate", "Grammar Acc", "s/ep", "Phys Cache", "Cache Savings"], p2b_rows)
    )

    p3 = results["pillar_3"]
    p3a_rows = [
        [
            k,
            f"{v['best_acc']:.2f}%",
            f"{v['sec_per_epoch']:.3f}s",
            f"{v['memory']['physical_act_mb']:.4f} MB",
            f"{v['memory']['total_phys_train_mb']:.2f} MB",
        ]
        for k, v in p3["cifar100_parallel_modes"].items()
    ]
    p3b_rows = [
        [k, f"{v['best_acc']:.2f}%", f"{v['sec_per_epoch']:.3f}s", f"{v['init_max_abs_diff_vs_seq']:.5f}"]
        for k, v in p3["cifar100_picard_modes"].items()
    ]
    p3c_rows = []
    for fb, thrs in p3["fmnist_early_exit"].items():
        for tk, tv in thrs.items():
            p3c_rows.append([fb, tk, f"{tv['test_acc']:.2f}%", f"{tv['avg_blocks_executed']}/4", f"{tv['early_exit_pct']:.1f}%", f"{tv['infer_ms']:.2f} ms"])
    sections.append(
        "<h2>Pillar 3: Parallel Modes, Picard Depth & NDFA Early Exit</h2>"
        + _tbl(["Parallel Mode", "C100 Best", "s/ep", "Phys Act", "Total Phys RAM"], p3a_rows)
        + _tbl(["Depth Mode", "C100 Best", "s/ep", "Init Diff vs Seq"], p3b_rows)
        + _tbl(["NDFA Mode", "Threshold", "FMNIST Acc", "Avg Blocks", "Early Exit %", "Infer ms"], p3c_rows)
    )

    p4 = results["pillar_4"]
    p4_rows = [
        [
            k,
            f"{v['best_recall_acc']:.2f}%",
            f"{p4['grammar_next_token'][k]['best_acc']:.2f}%",
            f"{p4['cifar10_vit_p8'][k]['best_acc']:.2f}%",
            f"{p4['cifar10_vit_p8'][k]['sec_per_epoch']:.3f}s",
        ]
        for k, v in p4["associative_recall"].items()
    ]
    p4b_rows = []
    for tk, modes in p4["seq_length_scaling"].items():
        for mk, mv in modes.items():
            p4b_rows.append([tk, mk, f"{mv['ms_per_step']:.2f} ms", f"{mv['attn_score_tensor_kb']:.1f} KB"])
    sections.append(
        "<h2>Pillar 4: Trainable 1-Byte Q/K & O(1) Chunked Attention</h2>"
        + _tbl(["Q/K x Attn Mode", "Assoc Recall Query%", "Grammar Acc", "ViT-C10 Acc", "ViT s/ep"], p4_rows)
        + _tbl(["Seq Len", "Attention Variant", "Step ms", "Score Tensor KB"], p4b_rows)
    )

    ig = results["integration"]
    ig_rows = [
        [
            k,
            f"{v['best_acc']:.2f}%",
            f"{v['sec_per_epoch']:.3f}s",
            f"{v['memory']['physical_act_mb']:.4f} MB",
            f"{v['memory']['total_phys_train_mb']:.2f} MB",
            f"{ig['cifar10_vit_p8'][k]['best_acc']:.2f}%",
            f"{ig['cifar10_vit_p8'][k]['sec_per_epoch']:.3f}s",
            f"{ig['cifar10_vit_p8'][k]['memory']['total_phys_train_mb']:.2f} MB",
        ]
        for k, v in ig["cifar100_resmlp4"].items()
    ]
    sections.append(
        "<h2>Grand Integration Comparison</h2>"
        + _tbl(["Preset", "C100 Acc", "C100 s/ep", "C100 Phys Act", "C100 Total RAM", "ViT-C10 Acc", "ViT s/ep", "ViT Total RAM"], ig_rows)
    )

    body = "\n".join(sections)
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<title>SR-ULP Forward Propagation Improvements Benchmark</title>"
        "<style>body{font-family:system-ui,sans-serif;max-width:1180px;margin:2rem auto;padding:0 1rem;color:#1f2328}"
        "h1,h2{border-bottom:1px solid #d0d7de;padding-bottom:.3rem}table{border-collapse:collapse;width:100%;margin:1rem 0 2rem;font-size:.9rem}"
        "th,td{border:1px solid #d0d7de;padding:.4rem .6rem;text-align:right}th:first-child,td:first-child{text-align:left}"
        "thead{background:#f6f8fa}</style></head><body>"
        f"<h1>SR-ULP Forward Propagation Benchmark ({html.escape(results['device'])})</h1>"
        f"<p>Total benchmark runtime: {results['elapsed_sec']}s</p>{body}</body></html>"
    )


def main() -> None:
    device = torch.device(
        "mps" if is_metal_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    json_path = root / "results" / "forward_improvements_results.json"
    html_path = root / "results" / "forward_improvements_report.html"
    json_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Running Comprehensive SR-ULP Forward Benchmark on device={device}")
    t_start = time.perf_counter()

    fmnist_data = load_fashion_mnist_flat(data_dir, device)
    c10_data = load_cifar10_raw(data_dir, device)
    x100_tr_img, y100_tr, x100_te_img, y100_te = load_cifar100_raw(data_dir, device)
    extractor = FrozenMultiScaleConvExtractor(device)
    with torch.no_grad():
        f100_tr = torch.cat(
            [extractor(x100_tr_img[i : i + 2500]) for i in range(0, x100_tr_img.shape[0], 2500)],
            dim=0,
        )
        f100_te = torch.cat(
            [extractor(x100_te_img[i : i + 2500]) for i in range(0, x100_te_img.shape[0], 2500)],
            dim=0,
        )
        mu100 = f100_tr.float().mean(dim=0, keepdim=True)
        sd100 = f100_tr.float().std(dim=0, keepdim=True).clamp_min(1e-3)
        c100_data = (
            ((f100_tr.float() - mu100) / sd100).clamp(-4.0, 4.0).to(torch.float16),
            y100_tr,
            ((f100_te.float() - mu100) / sd100).clamp(-4.0, 4.0).to(torch.float16),
            y100_te,
        )
    grammar_data = build_structured_grammar_dataset(device, vocab_size=32, seq_len=33)

    results: dict[str, Any] = {
        "device": str(device),
        "pillar_1": bench_pillar_1(device, fmnist_data, c100_data),
        "pillar_2": bench_pillar_2(device, fmnist_data, grammar_data),
        "pillar_3": bench_pillar_3(device, c100_data, fmnist_data),
        "pillar_4": bench_pillar_4(device, grammar_data, c10_data),
        "integration": bench_integration(device, c100_data, c10_data),
    }
    results["elapsed_sec"] = round(time.perf_counter() - t_start, 2)

    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    html_path.write_text(_build_html_report(results), encoding="utf-8")
    print(f"\nBenchmark complete in {results['elapsed_sec']}s -> {json_path} & {html_path}")


if __name__ == "__main__":
    main()
