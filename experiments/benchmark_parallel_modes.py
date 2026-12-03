"""Benchmark comparing E2E Local Jacobian vs Delayed Microbatch Pipeline vs Stateless Block-Local vs Sign-DFA.

Evaluates 8 methods across 6 representative tasks on Apple M5 MPS (using live physical memory
measurements via ``SavedActivationCounter`` and ``opt_ap.last_cache_bytes``):
  1. bp_adamw_fp32       (FP32 Master-Weight AdamW + Cosine, eps=1e-8)
  2. bp_adamw_fp16       (FP16 AdamW + Cosine, eps=1e-4)
  3. sr_ulp_e2e_fp16     (parallel_mode='none', E2E Local Jacobian + NS-SR-ULP)
  4. sr_ulp_delayed_fp16 (parallel_mode='delayed_pipeline', pipeline_chunks=4)
  5. sr_ulp_delayed_fp8  (1-byte FP8 + parallel_mode='delayed_pipeline', pipeline_chunks=4)
  6. sr_ulp_block_local_fp16 (parallel_mode='block_local', block_local_size=2)
  7. sr_ulp_block_local_fp8  (1-byte FP8 + parallel_mode='block_local', block_local_size=2)
  8. sr_ulp_dfa_sign_fp16    (feedback_mode='stateless_sign_dfa', open-loop 0 B Sign-DFA)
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
import torch.nn as nn
import torch.nn.functional as F

from gray_ap import (
    SRULPOptimizer,
    build_causal_transformer,
    build_mlp,
    build_mlp_mixer,
    build_rnn,
    convert_to_fp8,
    resolve_kernel_backend,
)
from experiments.benchmark_beyond_mnist import (
    FrozenMultiScaleConvExtractor,
    SavedActivationCounter,
    _release,
    _sync,
    build_fine_grained_multiclass_features,
    build_har_sensor_dataset,
    eval_classification,
    eval_mse,
    load_cifar10_raw,
    load_fashion_mnist_flat,
    measure_ap_memory_mb,
    measure_bp_memory_mb,
    set_seed,
)
from experiments.benchmark_transformer_rnn import (
    build_sequential_har_dataset,
    build_structured_grammar_dataset,
    eval_next_token,
)

METHODS = (
    "bp_adamw_fp32",
    "bp_adamw_fp16",
    "sr_ulp_e2e_fp16",
    "sr_ulp_delayed_fp16",
    "sr_ulp_delayed_fp8",
    "sr_ulp_block_local_fp16",
    "sr_ulp_block_local_fp8",
    "sr_ulp_dfa_sign_fp16",
)


def _method_spec(m_id: str) -> tuple[str, str, str, str]:
    """Return (kind='bp'|'ap', prec='fp32'|'fp16'|'fp8', feedback_mode, parallel_mode)."""
    if m_id == "bp_adamw_fp32":
        return "bp", "fp32", "bp", "none"
    if m_id == "bp_adamw_fp16":
        return "bp", "fp16", "bp", "none"
    if m_id == "sr_ulp_e2e_fp16":
        return "ap", "fp16", "local_jacobian", "none"
    if m_id == "sr_ulp_delayed_fp16":
        return "ap", "fp16", "local_jacobian", "delayed_pipeline"
    if m_id == "sr_ulp_delayed_fp8":
        return "ap", "fp8", "local_jacobian", "delayed_pipeline"
    if m_id == "sr_ulp_block_local_fp16":
        return "ap", "fp16", "local_jacobian", "block_local"
    if m_id == "sr_ulp_block_local_fp8":
        return "ap", "fp8", "local_jacobian", "block_local"
    if m_id == "sr_ulp_dfa_sign_fp16":
        return "ap", "fp16", "stateless_sign_dfa", "none"
    raise ValueError(f"Unknown method_id: {m_id}")


def _run_task_methods(
    task_name: str,
    build_model_fn,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    device: torch.device,
    *,
    epochs: int,
    batch_size: int = 128,
    bp_lr_fp32: float = 1e-3,
    bp_lr_fp16: float = 1e-3,
    bp_wd_fp32: float = 1e-2,
    bp_wd_fp16: float = 1e-2,
    ap_lr_fp16: float = 0.08,
    ap_lr_fp8: float = 0.09,
    error_mode: str = "softmax",
    scale_mult_fp16: float = 4.0,
    bias_w_max_fp16: float = 2.0,
    recurrent_mode: str = "trace",
    next_token: bool = False,
) -> dict[str, dict]:
    print(f"\n--- Task: {task_name} ---")
    n_tr = int(x_tr.shape[0])
    out: dict[str, dict] = {}

    for m_id in METHODS:
        kind, prec, fb_mode, par_mode = _method_spec(m_id)
        set_seed(0)
        _release(device)

        model_dt = torch.float32 if prec == "fp32" else torch.float16
        model = build_model_fn().to(device=device, dtype=model_dt)

        cos_bp_base: float | None = None
        if kind == "bp":
            bp_lr = bp_lr_fp32 if prec == "fp32" else bp_lr_fp16
            bp_wd = bp_wd_fp32 if prec == "fp32" else bp_wd_fp16
            bp_eps = 1e-8 if prec == "fp32" else 1e-4
            opt_bp = torch.optim.AdamW(
                model.parameters(), lr=bp_lr, weight_decay=bp_wd, eps=bp_eps
            )
            cos_bp_base = bp_lr
            base_ap_lr = bp_lr
        else:
            if prec == "fp8":
                convert_to_fp8(model, use_fused_forward=False, kernel_backend="auto")
            base_ap_lr = ap_lr_fp8 if prec == "fp8" else ap_lr_fp16
            opt_ap = SRULPOptimizer(
                model,
                float_dtype=prec,
                act_cache_mode="fp8",
                error_mode=error_mode,
                feedback_mode=fb_mode,
                parallel_mode=par_mode,
                pipeline_chunks=4,
                block_local_size=2,
                recurrent_mode=recurrent_mode,
                trace_decay=0.85,
                lr=base_ap_lr,
                scale_mult=(4.0 if prec == "fp8" else scale_mult_fp16),
                bias_w_max=(2.0 if prec == "fp8" else bias_w_max_fp16),
                seed=0,
            )

        mem: dict[str, float] = {}
        hist: list[float] = []
        aux_hist: list[float] = []
        ep_times: list[float] = []

        for ep in range(epochs):
            if kind == "ap":
                min_ratio = 0.20 if error_mode == "mse" else 0.15
                opt_ap.param_groups[0]["lr"] = base_ap_lr * (
                    min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * ep / epochs))
                )
            elif cos_bp_base is not None:
                opt_bp.param_groups[0]["lr"] = cos_bp_base * (
                    0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * ep / epochs))
                )

            perm = torch.randperm(n_tr, device=device)
            _sync(device)
            t0 = time.perf_counter()
            model.train()

            for s in range(0, n_tr, batch_size):
                idx = perm[s : s + batch_size]
                xb = (
                    x_tr[idx]
                    if (model_dt == torch.float16 or not x_tr.is_floating_point())
                    else x_tr[idx].to(model_dt)
                )
                yb = y_tr[idx]
                is_first = ep == 0 and s == 0

                if kind == "bp":
                    opt_bp.zero_grad(set_to_none=True)
                    if is_first:
                        with SavedActivationCounter(model) as act_ctr:
                            logits = model(xb)
                            if error_mode == "mse":
                                loss = F.mse_loss(logits.float(), yb.float())
                            elif next_token:
                                loss = F.cross_entropy(
                                    logits.reshape(-1, logits.shape[-1]).float(), yb.reshape(-1)
                                )
                            else:
                                loss = F.cross_entropy(logits.float(), yb)
                        loss.backward()
                        opt_bp.step()
                        mem = measure_bp_memory_mb(model, opt_bp, act_ctr.total_bytes)
                    else:
                        logits = model(xb)
                        if error_mode == "mse":
                            loss = F.mse_loss(logits.float(), yb.float())
                        elif next_token:
                            loss = F.cross_entropy(
                                logits.reshape(-1, logits.shape[-1]).float(), yb.reshape(-1)
                            )
                        else:
                            loss = F.cross_entropy(logits.float(), yb)
                        loss.backward()
                        opt_bp.step()
                else:
                    opt_ap.forward_step(xb, yb)
                    if is_first:
                        mem = measure_ap_memory_mb(model, opt_ap)

            _sync(device)
            ep_times.append(time.perf_counter() - t0)

            if error_mode == "mse":
                mse_v, r2_v = eval_mse(model, x_te, y_te, model_dt)
                hist.append(round(mse_v, 4))
                aux_hist.append(round(r2_v, 2))
            elif next_token:
                acc_v, ppl_v = eval_next_token(model, x_te, y_te)
                hist.append(round(acc_v, 2))
                aux_hist.append(round(ppl_v, 2))
            else:
                acc_v = eval_classification(model, x_te, y_te, model_dt)
                hist.append(round(acc_v, 2))

        if kind == "ap":
            opt_ap.remove_hooks()

        sec_ep = round(float(np.mean(ep_times)), 4)
        if error_mode == "mse":
            entry = {
                "best_mse": round(min(hist), 4),
                "final_mse": hist[-1],
                "best_r2_pct": round(max(aux_hist), 2),
                "history_mse": hist,
                "history_r2": aux_hist,
                "sec_per_epoch": sec_ep,
                "memory": mem,
            }
            print(
                f"  [{task_name}] {m_id:24s} | Best MSE: {entry['best_mse']:.4f} (R²: {entry['best_r2_pct']:6.2f}%) "
                f"| Act: {mem['act_mb']:6.3f} MB | RAM: {mem['total_train_mb']:6.2f} MB | {sec_ep:.3f} s/ep"
            )
        elif next_token:
            entry = {
                "best_acc": max(hist),
                "final_acc": hist[-1],
                "best_ppl": min(aux_hist),
                "history": hist,
                "sec_per_epoch": sec_ep,
                "memory": mem,
            }
            print(
                f"  [{task_name}] {m_id:24s} | Best Acc: {entry['best_acc']:6.2f}% (PPL: {entry['best_ppl']:.2f}) "
                f"| Act: {mem['act_mb']:6.3f} MB | RAM: {mem['total_train_mb']:6.2f} MB | {sec_ep:.3f} s/ep"
            )
        else:
            entry = {
                "best_acc": max(hist),
                "final_acc": hist[-1],
                "history": hist,
                "sec_per_epoch": sec_ep,
                "memory": mem,
            }
            print(
                f"  [{task_name}] {m_id:24s} | Best Acc: {entry['best_acc']:6.2f}% (Fin: {entry['final_acc']:6.2f}%) "
                f"| Act: {mem['act_mb']:6.3f} MB | RAM: {mem['total_train_mb']:6.2f} MB | {sec_ep:.3f} s/ep"
            )
        out[m_id] = entry

    return out


def main() -> None:
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    out_path = root / "results" / "parallel_modes_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kb = resolve_kernel_backend("auto", device)
    print(f"Running Parallel Modes Benchmark Suite on device={device.type} (backend={kb})")

    t_start = time.perf_counter()
    results: dict[str, object] = {"device": device.type, "kernel_backend": kb}

    # 1. HAR-561 (MLP)
    xh_tr, yh_tr, xh_te, yh_te = build_har_sensor_dataset(device)
    results["har_561"] = _run_task_methods(
        "HAR-561",
        lambda: build_mlp(561, (512, 256), 6),
        xh_tr,
        yh_tr,
        xh_te,
        yh_te,
        device,
        epochs=15,
        bp_lr_fp32=1e-3,
        bp_lr_fp16=1e-3,
        ap_lr_fp16=0.07,
        ap_lr_fp8=0.07 * 1.15,
    )

    # 2. Autoencoder-784 (Fashion-MNIST 20k, MSE)
    xf_tr, _, xf_te, _ = load_fashion_mnist_flat(data_dir, device)
    xf_tr_sub = xf_tr[:20000]
    results["autoencoder_784"] = _run_task_methods(
        "Autoencoder-784",
        lambda: build_mlp(784, (256, 128), 784),
        xf_tr_sub,
        xf_tr_sub,
        xf_te,
        xf_te,
        device,
        epochs=10,
        bp_lr_fp32=3e-3,
        bp_lr_fp16=1e-3,
        bp_wd_fp32=1e-4,
        bp_wd_fp16=1e-2,
        ap_lr_fp16=0.14,
        ap_lr_fp8=0.16,
        error_mode="mse",
        scale_mult_fp16=2.5,
        bias_w_max_fp16=1.0,
    )

    # 3. CIFAR-100 Adapter (C=100)
    xc_tr_img, yc_tr, xc_te_img, yc_te = load_cifar10_raw(data_dir, device)
    extractor = FrozenMultiScaleConvExtractor(device)
    with torch.no_grad():
        feat_tr = torch.cat([extractor(xc_tr_img[i : i + 2500]) for i in range(0, xc_tr_img.shape[0], 2500)], dim=0)
        feat_te = torch.cat([extractor(xc_te_img[i : i + 2500]) for i in range(0, xc_te_img.shape[0], 2500)], dim=0)
        mu = feat_tr.float().mean(dim=0, keepdim=True)
        sd = feat_tr.float().std(dim=0, keepdim=True).clamp_min(1e-3)
        feat_tr = ((feat_tr.float() - mu) / sd).clamp(-4.0, 4.0).to(torch.float16)
        feat_te = ((feat_te.float() - mu) / sd).clamp(-4.0, 4.0).to(torch.float16)
    y100_tr, y100_te, _ = build_fine_grained_multiclass_features(
        feat_tr, yc_tr, feat_te, yc_te, num_classes=100
    )
    results["cifar100_adapter"] = _run_task_methods(
        "CIFAR-100-Adapter",
        lambda: build_mlp(3072, (1024, 512), 100),
        feat_tr,
        y100_tr,
        feat_te,
        y100_te,
        device,
        epochs=12,
        bp_lr_fp32=1e-3,
        bp_lr_fp16=1e-3,
        ap_lr_fp16=0.05,
        ap_lr_fp8=0.05 * 1.15,
    )

    # 4. CIFAR-10 3D-MLPMixer
    results["cifar10_mlpmixer"] = _run_task_methods(
        "CIFAR-10-MLPMixer",
        lambda: build_mlp_mixer(3, 32, 8, 128, 1, 64, 256, 10),
        xc_tr_img,
        yc_tr,
        xc_te_img,
        yc_te,
        device,
        epochs=15,
        bp_lr_fp32=2e-3,
        bp_lr_fp16=1e-3,
        ap_lr_fp16=0.05,
        ap_lr_fp8=0.06,
        scale_mult_fp16=2.5,
        bias_w_max_fp16=1.0,
    )

    # 5. CausalTransformer Next-Token Prediction
    xt_tr, yt_tr, xt_te, yt_te = build_structured_grammar_dataset(
        device, vocab_size=32, seq_len=33
    )
    results["causal_tf_next_token"] = _run_task_methods(
        "CausalTF-NextToken",
        lambda: build_causal_transformer(
            vocab_size=32, embed_dim=128, num_heads=4, ffn_dim=256, depth=2, max_seq_len=32
        ),
        xt_tr,
        yt_tr,
        xt_te,
        yt_te,
        device,
        epochs=12,
        bp_lr_fp32=2e-3,
        bp_lr_fp16=2e-3,
        ap_lr_fp16=0.12,
        ap_lr_fp8=0.14,
        scale_mult_fp16=2.5,
        bias_w_max_fp16=1.0,
        next_token=True,
    )

    # 6. Seq-HAR LeakyRNN (O(1) Trace)
    xs_tr, ys_tr, xs_te, ys_te = build_sequential_har_dataset(device)
    results["seq_har_leaky_rnn"] = _run_task_methods(
        "Seq-HAR-LeakyRNN",
        lambda: build_rnn(in_dim=17, hidden_dim=256, readout_dim=256, num_classes=6),
        xs_tr,
        ys_tr,
        xs_te,
        ys_te,
        device,
        epochs=15,
        bp_lr_fp32=1e-3,
        bp_lr_fp16=1e-3,
        ap_lr_fp16=0.09,
        ap_lr_fp8=0.09 * 1.15,
        scale_mult_fp16=2.5,
        bias_w_max_fp16=1.0,
        recurrent_mode="trace",
    )

    elapsed = round(time.perf_counter() - t_start, 2)
    results["elapsed_sec"] = elapsed
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved parallel modes benchmark results to {out_path} in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
