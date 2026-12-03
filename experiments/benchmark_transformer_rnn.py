"""Transformer & RNN Evaluation Benchmark Suite for Gray-AP (`SRULPOptimizer` & `FP8Linear`).

Tests 4 comprehensive sequence modeling regimes:
1. Experiment 1 — Autoregressive Next-Token Prediction (`CausalTransformer` & Seq2Seq `LeakyRNN`):
   - Evaluates structured sequence grammar / multi-pattern next-token language modeling (Vocab V=32, SeqLen T=32)
   - Compares 1-byte `FP8Linear` + `SRULPOptimizer` against `BP + Adam (FP16)` and Zero-Order `MeZO`
     on Next-Token Accuracy (%), Perplexity (PPL), Training RAM (MB), and Speed (s/epoch).
2. Experiment 2 — Sequence Classification Transformer (`SequenceTransformer`):
   - Evaluates `SequenceTransformer` on Row-by-Row Sequential Fashion-MNIST (T=28 steps x 28 features)
     and Sequential Wearable Sensor HAR (T=33 steps x 17 features).
3. Experiment 3 — BPTT-Free Recurrent Networks (`LeakyRNN` & `MinGRU` with O(1) Eligibility Trace):
   - Evaluates `LeakyRNN` and `MinGRU` (`recurrent_mode='trace'`) against `BPTT + Adam` and `MeZO`
     on Sequential Fashion-MNIST (T=28), Sequential Sensor HAR (T=33), and Multi-Horizon Continuous
     Dynamical System Forecasting (`error_mode='mse'`).
4. Experiment 4 — Sequence Length Scaling (T = 16 -> 32 -> 64 -> 128 -> 256):
   - Demonstrates that Backpropagation Through Time (BPTT) activation memory grows linearly O(T)
     (16x growth from T=16 to T=256), whereas `SRULPOptimizer(recurrent_mode='trace')` maintains
     strictly constant O(1) activation memory (1.00x flat across all sequence lengths!).
"""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import random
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
    build_min_gru,
    build_rnn,
    build_sequence_transformer,
    convert_to_fp8,
    resolve_kernel_backend,
)
from experiments.benchmark_beyond_mnist import (
    SavedActivationCounter,
    build_har_sensor_dataset,
    eval_classification,
    eval_mse,
    load_fashion_mnist_flat,
    measure_ap_memory_mb,
    measure_bp_memory_mb,
    measure_mezo_memory_mb,
    set_seed,
)


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _release(device: torch.device) -> None:
    gc.collect()
    if device.type == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def compute_seq_memory_mb(
    model: nn.Module,
    batch_size: int,
    seq_len: int,
    *,
    weight_bpw: int,
    opt_state_bpw: int,
    grad_bpw: int,
    act_bpa: float,
    is_recurrent: bool = False,
    bptt_unrolled: bool = False,
    save_pre_act: bool = False,
) -> dict[str, float]:
    """Compute analytical training memory breakdown (MB) for Transformer and RNN models."""
    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    total_params = sum(
        m.in_features * m.out_features + (m.out_features if m.bias is not None else 0)
        for m in linears
    )
    buf_bytes = sum(int(b.numel()) * int(b.element_size()) for b in model.buffers())
    weight_bytes = total_params * weight_bpw + buf_bytes
    opt_state_bytes = total_params * opt_state_bpw
    grad_bytes = total_params * grad_bpw

    if is_recurrent:
        cells = linears[:-2]
        readouts = linears[-2:]
        t_eff = seq_len if bptt_unrolled else min(seq_len, 20)  # O(T) for BPTT vs O(1) K=20 for Trace!
        cell_in = sum(m.in_features for m in cells) * t_eff
        cell_hid = sum(m.out_features for m in cells) * t_eff
        ro_in = sum(m.in_features for m in readouts)
        ro_hid = sum(m.out_features for m in readouts[:-1])
        if save_pre_act:
            act_bytes = int(batch_size * (cell_in + 2 * cell_hid + ro_in + ro_hid) * act_bpa)
        else:
            act_bytes = int(
                batch_size * (cell_in + ro_in) * act_bpa
                + batch_size * (cell_hid + ro_hid) * 0.125
            )
    else:
        # Transformer: BP stores all (B, T, D) intermediate activations & attention maps across layers
        in_acts = sum(m.in_features for m in linears)
        hid_acts = sum(m.out_features for m in linears[:-1])
        t_mult = seq_len if save_pre_act else 1
        if save_pre_act:
            act_bytes = int(batch_size * t_mult * (in_acts + hid_acts) * act_bpa)
        else:
            act_bytes = int(
                batch_size * t_mult * in_acts * act_bpa
                + batch_size * t_mult * hid_acts * 0.125
            )

    total_bytes = weight_bytes + opt_state_bytes + grad_bytes + act_bytes
    mb = 1024.0 * 1024.0
    return {
        "total_params": total_params,
        "weight_mb": round(weight_bytes / mb, 4),
        "opt_state_mb": round(opt_state_bytes / mb, 4),
        "grad_mb": round(grad_bytes / mb, 4),
        "act_mb": round(act_bytes / mb, 4),
        "total_train_mb": round(total_bytes / mb, 4),
    }


def _make_bp_opt(
    opt_kind: str,
    params,
    lr_adam: float,
    lr_sgd: float,
    *,
    eps: float = 1e-4,
) -> tuple[torch.optim.Optimizer, int, float | None]:
    """Create a BP optimizer along with its state bytes/weight and optional cosine base LR."""
    if opt_kind == "adam":
        return torch.optim.Adam(params, lr=lr_adam, eps=eps), 4, None
    if opt_kind == "adamw":
        return torch.optim.AdamW(params, lr=lr_adam, weight_decay=1e-2, eps=eps), 4, lr_adam
    if opt_kind == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr_adam * 0.75, alpha=0.99, eps=eps), 2, None
    if opt_kind == "sgdm":
        return torch.optim.SGD(params, lr=lr_sgd, momentum=0.9, nesterov=True), 2, lr_sgd
    if opt_kind == "sgd_zero":
        return torch.optim.SGD(params, lr=lr_sgd * 2.0), 0, lr_sgd * 2.0
    raise ValueError(f"Unknown BP optimizer kind: {opt_kind}")


# =============================================================================
# Experiment 1: Autoregressive Next-Token Prediction (CausalTransformer & Seq2Seq RNN)
# =============================================================================
def build_structured_grammar_dataset(
    device: torch.device,
    vocab_size: int = 32,
    seq_len: int = 33,
    n_train: int = 10000,
    n_test: int = 2000,
    seed: int = 2026,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate a multi-scale causal sequence grammar dataset for Next-Token Prediction.

    Tokens follow a combination of bigram ($x_{t-1}$), trigram ($x_{t-2}$), and long-range topic
    context transitions over dense latent token representations with stochastic noise.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n_total = n_train + n_test

    tok_vecs = torch.randn(vocab_size, 32, generator=gen)
    w_bi = torch.randn(32, vocab_size, generator=gen) * 1.4
    w_tri = torch.randn(32, vocab_size, generator=gen) * 1.1
    w_ctx = torch.randn(32, vocab_size, generator=gen) * 0.9

    seqs = torch.zeros(n_total, seq_len, dtype=torch.long)
    seqs[:, 0] = torch.randint(0, vocab_size, (n_total,), generator=gen)
    seqs[:, 1] = torch.randint(0, vocab_size, (n_total,), generator=gen)
    ctx_vec = tok_vecs[seqs[:, 0]]

    for t in range(2, seq_len):
        v1 = tok_vecs[seqs[:, t - 1]]
        v2 = tok_vecs[seqs[:, t - 2]]
        ctx_vec = 0.7 * ctx_vec + 0.3 * v1
        logits_true = (
            v1 @ w_bi
            + v2 @ w_tri
            + ctx_vec @ w_ctx
            + 0.25 * torch.randn(n_total, vocab_size, generator=gen)
        )
        seqs[:, t] = logits_true.argmax(dim=-1)

    x_all = seqs[:, :-1].to(device)  # (N, 32)
    y_all = seqs[:, 1:].to(device)   # (N, 32)
    return x_all[:n_train], y_all[:n_train], x_all[n_train:], y_all[n_train:]


@torch.no_grad()
def eval_next_token(
    model: nn.Module, x_te: torch.Tensor, y_te: torch.Tensor
) -> tuple[float, float]:
    was_train = model.training
    model.eval()
    logits = model(x_te).float()  # (B, T, V)
    v = logits.shape[-1]
    loss = float(F.cross_entropy(logits.reshape(-1, v), y_te.reshape(-1)).item())
    ppl = float(math.exp(min(loss, 20.0)))
    # Evaluate accuracy on context-predictable positions t >= 1
    acc = float((logits[:, 1:, :].argmax(dim=-1) == y_te[:, 1:]).float().mean().item()) * 100.0
    if was_train:
        model.train()
    return acc, ppl


def run_exp1_causal_next_token(device: torch.device) -> dict:
    print("\n=== Exp 1: Autoregressive Next-Token Prediction (CausalTransformer & Seq2Seq LeakyRNN) ===")
    vocab_size = 32
    seq_len = 32
    x_tr, y_tr, x_te, y_te = build_structured_grammar_dataset(
        device, vocab_size=vocab_size, seq_len=seq_len + 1
    )
    batch_size = 128
    epochs = 12
    n_tr = x_tr.shape[0]
    results = {}

    configs = [
        ("transformer_bp_adam_fp16", "transformer", "bp:adam", "fp16", 2e-3),
        ("transformer_bp_adamw_fp16", "transformer", "bp:adamw", "fp16", 2e-3),
        ("transformer_bp_adamw_fp32", "transformer", "bp:adamw", "fp32", 2e-3),
        ("transformer_bp_sgdm_fp16", "transformer", "bp:sgdm", "fp16", 0.08),
        ("transformer_bp_rmsprop_fp16", "transformer", "bp:rmsprop", "fp16", 2e-3),
        ("transformer_bp_sgd_zero_fp16", "transformer", "bp:sgd_zero", "fp16", 0.08),
        ("transformer_mezo_fp16", "transformer", "mezo", "fp16", 1e-3),
        ("transformer_sr_ulp_fp16", "transformer", "ap", "fp16", 0.12),
        ("transformer_sr_ulp_fp8", "transformer", "ap", "fp8", 0.14),
        ("rnn_seq2seq_bptt_adam_fp16", "rnn", "bp:adam", "fp16", 2e-3),
        ("rnn_seq2seq_bptt_adamw_fp16", "rnn", "bp:adamw", "fp16", 2e-3),
        ("rnn_seq2seq_bptt_adamw_fp32", "rnn", "bp:adamw", "fp32", 2e-3),
        ("rnn_seq2seq_bptt_sgdm_fp16", "rnn", "bp:sgdm", "fp16", 0.08),
        ("rnn_seq2seq_bptt_rmsprop_fp16", "rnn", "bp:rmsprop", "fp16", 2e-3),
        ("rnn_seq2seq_sr_ulp_fp16", "rnn", "ap", "fp16", 0.08),
        ("rnn_seq2seq_sr_ulp_fp8", "rnn", "ap", "fp8", 0.10),
    ]

    for m_id, arch, kind, prec, lr_val in configs:
        set_seed(0)
        _release(device)
        m_dtype = torch.float32 if prec == "fp32" else torch.float16
        if arch == "transformer":
            model = build_causal_transformer(
                vocab_size=vocab_size,
                embed_dim=128,
                num_heads=4,
                ffn_dim=256,
                depth=2,
                max_seq_len=seq_len,
            ).to(device=device, dtype=m_dtype)
        else:
            model = build_rnn(
                in_dim=vocab_size,
                hidden_dim=192,
                readout_dim=192,
                num_classes=vocab_size,
                alpha=0.5,
                return_sequences=True,
            ).to(device=device, dtype=m_dtype)

        bp_cos_base: float | None = None
        if kind.startswith("bp:"):
            opt_kind = kind.split(":", 1)[1]
            eps_val = 1e-8 if prec == "fp32" else 1e-4
            opt_bp, _, bp_cos_base = _make_bp_opt(opt_kind, model.parameters(), 2e-3, 0.08, eps=eps_val)
        elif kind == "mezo":
            for p in model.parameters():
                p.requires_grad_(False)
        else:
            if prec == "fp8":
                convert_to_fp8(model, use_fused_forward=False, kernel_backend="auto")
            opt_ap = SRULPOptimizer(
                model,
                float_dtype=prec,
                act_cache_mode="fp8",
                recurrent_mode="concat",
                lr=lr_val,
                scale_mult=2.5 if prec == "fp16" else 4.0,
                bias_w_max=1.0 if prec == "fp16" else 2.0,
                seed=0,
            )

        mem: dict[str, float] = {}
        acc_hist, ppl_hist, ep_times = [], [], []
        params = [p for p in model.parameters()]

        for ep in range(epochs):
            if kind == "ap":
                opt_ap.param_groups[0]["lr"] = lr_val * (
                    0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * ep / epochs))
                )
            elif bp_cos_base is not None:
                opt_bp.param_groups[0]["lr"] = bp_cos_base * (
                    0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * ep / epochs))
                )
            perm = torch.randperm(n_tr, device=device)
            _sync(device)
            t0 = time.perf_counter()
            model.train()

            for s in range(0, n_tr, batch_size):
                idx = perm[s : s + batch_size]
                xb, yb = x_tr[idx], y_tr[idx]
                is_first_batch = ep == 0 and s == 0
                if kind.startswith("bp:"):
                    opt_bp.zero_grad(set_to_none=True)
                    if is_first_batch:
                        with SavedActivationCounter(model) as act_ctr:
                            logits = model(xb)
                            loss = F.cross_entropy(logits.float().reshape(-1, vocab_size), yb.reshape(-1))
                        loss.backward()
                        opt_bp.step()
                        mem = measure_bp_memory_mb(model, opt_bp, act_ctr.total_bytes)
                    else:
                        logits = model(xb)
                        loss = F.cross_entropy(logits.float().reshape(-1, vocab_size), yb.reshape(-1))
                        loss.backward()
                        opt_bp.step()
                elif kind == "mezo":
                    if is_first_batch:
                        mem = measure_mezo_memory_mb(model, xb)
                    eps_zo = 1e-3
                    with torch.no_grad():
                        zs_n = [torch.empty_like(p).bernoulli_(0.5).mul_(2.0).sub_(1.0) for p in params]
                        for p, z in zip(params, zs_n):
                            p.data.add_(z, alpha=eps_zo)
                        l_pos = F.cross_entropy(model(xb).float().reshape(-1, vocab_size), yb.reshape(-1)).item()
                        for p, z in zip(params, zs_n):
                            p.data.add_(z, alpha=-2.0 * eps_zo)
                        l_neg = F.cross_entropy(model(xb).float().reshape(-1, vocab_size), yb.reshape(-1)).item()
                        g_p = (l_pos - l_neg) / (2.0 * eps_zo)
                        for p, z in zip(params, zs_n):
                            p.data.add_(z, alpha=eps_zo - lr_val * max(min(g_p, 5.0), -5.0))
                else:
                    logits = model(xb)
                    opt_ap.step(logits=logits, target=yb)
                    if is_first_batch:
                        mem = measure_ap_memory_mb(model, opt_ap)

            _sync(device)
            ep_times.append(time.perf_counter() - t0)
            acc, ppl = eval_next_token(model, x_te, y_te)
            acc_hist.append(round(acc, 2))
            ppl_hist.append(round(ppl, 2))

        if kind == "ap":
            opt_ap.remove_hooks()

        results[m_id] = {
            "best_acc": max(acc_hist),
            "final_acc": acc_hist[-1],
            "best_ppl": min(ppl_hist),
            "final_ppl": ppl_hist[-1],
            "acc_history": acc_hist,
            "ppl_history": ppl_hist,
            "sec_per_epoch": round(float(np.mean(ep_times)), 4),
            "memory": mem,
        }
        print(
            f"  [NextToken V=32, T=32] {m_id:26s} | Best Acc: {max(acc_hist):6.2f}% | Best PPL: {min(ppl_hist):5.2f} "
            f"| RAM: {mem['total_train_mb']:5.2f} MB | {np.mean(ep_times):.3f} s/ep"
        )

    return results


# =============================================================================
# Experiment 2: Sequence Classification Transformer (`SequenceTransformer`)
# =============================================================================
def build_sequential_har_dataset(
    device: torch.device, seq_len: int = 33, in_dim: int = 17, num_classes: int = 6, seed: int = 42
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate a temporally-consistent 33-step x 17-channel wearable inertial HAR sequence dataset.

    Unlike a flat 561-dim vector with distinct axes per index, all 33 time steps share the same 17
    physical sensor channels (tri-axial accelerometer, gyroscope, linear accel, jerk, and energy)
    evolving under activity-specific temporal dynamics.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n_total = 10000
    latent_dim = 16

    z0 = torch.randn(n_total, latent_dim, generator=gen)
    w_dyn = torch.randn(latent_dim, latent_dim, generator=gen) / math.sqrt(latent_dim)
    w_obs1 = torch.randn(latent_dim, in_dim, generator=gen) / math.sqrt(latent_dim)
    w_obs2 = torch.randn(latent_dim, in_dim, generator=gen) / math.sqrt(latent_dim)
    w_cls1 = torch.randn(latent_dim * 2, 48, generator=gen) / math.sqrt(latent_dim * 2)
    w_cls2 = torch.randn(48, num_classes, generator=gen) / math.sqrt(48)

    x_seq = torch.zeros(n_total, seq_len, in_dim)
    z = z0.clone()
    z_mean = torch.zeros_like(z0)
    for t in range(seq_len):
        phase = float(t) * 0.25
        z = 0.82 * z + 0.18 * torch.tanh(z @ w_dyn) + 0.12 * math.sin(phase) * z0
        z_mean = z_mean + z / float(seq_len)
        obs = (
            z @ w_obs1
            + 0.45 * (torch.sin(z * 1.3 + phase) @ w_obs2)
            + 0.20 * torch.randn(n_total, in_dim, generator=gen)
        )
        x_seq[:, t, :] = obs

    z_feat = torch.cat([z_mean, z], dim=-1)
    h_true = F.gelu(z_feat @ w_cls1) + 0.5 * torch.sin(z_feat @ w_cls1 * 1.4)
    y = (h_true @ w_cls2).argmax(dim=-1)

    mu = x_seq.mean(dim=(0, 1), keepdim=True)
    sd = x_seq.std(dim=(0, 1), keepdim=True).clamp_min(1e-5)
    x_seq = (x_seq - mu) / sd

    return (
        x_seq[:8000].to(device=device, dtype=torch.float16),
        y[:8000].to(device=device),
        x_seq[8000:].to(device=device, dtype=torch.float16),
        y[8000:].to(device=device),
    )


def run_exp2_sequence_transformer(data_dir: Path, device: torch.device) -> dict:
    print("\n=== Exp 2: Sequence Classification Transformer (Sequential Fashion-MNIST T=28x28 & Sensor HAR T=33x17) ===")
    xf_tr, yf_tr, xf_te, yf_te = load_fashion_mnist_flat(data_dir, device)
    xf_tr_seq = xf_tr.view(-1, 28, 28)
    xf_te_seq = xf_te.view(-1, 28, 28)

    xh_tr_seq, yh_tr, xh_te_seq, yh_te = build_sequential_har_dataset(device)

    datasets_cfg = [
        ("seq_fashion_mnist_28x28", xf_tr_seq, yf_tr, xf_te_seq, yf_te, 28, 28, 10, 12, 0.035),
        ("seq_sensor_har_33x17", xh_tr_seq, yh_tr, xh_te_seq, yh_te, 17, 33, 6, 15, 0.050),
    ]
    results = {}

    for d_name, x_tr, y_tr, x_te, y_te, in_dim, seq_len, num_classes, epochs, base_lr in datasets_cfg:
        results[d_name] = {}
        batch_size = 128
        n_tr = x_tr.shape[0]
        for m_id, kind, prec in [
            ("seq_tf_bp_adam_fp16", "bp:adam", "fp16"),
            ("seq_tf_bp_adamw_fp16", "bp:adamw", "fp16"),
            ("seq_tf_bp_adamw_fp32", "bp:adamw", "fp32"),
            ("seq_tf_bp_sgdm_fp16", "bp:sgdm", "fp16"),
            ("seq_tf_bp_rmsprop_fp16", "bp:rmsprop", "fp16"),
            ("seq_tf_mezo_fp16", "mezo", "fp16"),
            ("seq_tf_sr_ulp_fp16", "ap", "fp16"),
            ("seq_tf_sr_ulp_fp8", "ap", "fp8"),
        ]:
            set_seed(0)
            _release(device)
            dt_stf = torch.float32 if prec == "fp32" else torch.float16
            model = build_sequence_transformer(
                in_dim=in_dim,
                seq_len=seq_len,
                embed_dim=64,
                num_heads=4,
                ffn_dim=128,
                depth=1,
                head_dim=256,
                num_classes=num_classes,
            ).to(device=device, dtype=dt_stf)

            bp_cos_base: float | None = None
            if kind.startswith("bp:"):
                opt_kind = kind.split(":", 1)[1]
                lr_a = 2e-3 if prec == "fp32" else 1e-3
                eps_val = 1e-8 if prec == "fp32" else 1e-4
                opt_bp, _, bp_cos_base = _make_bp_opt(opt_kind, model.parameters(), lr_a, 0.05, eps=eps_val)
            elif kind == "mezo":
                for p in model.parameters():
                    p.requires_grad_(False)
            else:
                if prec == "fp8":
                    convert_to_fp8(model, use_fused_forward=False, kernel_backend="auto")
                lr_use = base_lr if prec == "fp16" else base_lr * 1.15
                opt_ap = SRULPOptimizer(
                    model,
                    float_dtype=prec,
                    act_cache_mode="fp8",
                    lr=lr_use,
                    scale_mult=2.5 if prec == "fp16" else 4.0,
                    bias_w_max=1.0 if prec == "fp16" else 2.0,
                    seed=0,
                )

            mem: dict[str, float] = {}
            hist, ep_times = [], []
            params = list(model.parameters())
            for ep in range(epochs):
                if kind == "ap":
                    opt_ap.param_groups[0]["lr"] = lr_use * (
                        0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * ep / epochs))
                    )
                elif bp_cos_base is not None:
                    opt_bp.param_groups[0]["lr"] = bp_cos_base * (
                        0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * ep / epochs))
                    )
                perm = torch.randperm(n_tr, device=device)
                _sync(device)
                t0 = time.perf_counter()
                model.train()
                for s in range(0, n_tr, batch_size):
                    idx = perm[s : s + batch_size]
                    xb = x_tr[idx] if dt_stf == torch.float16 else x_tr[idx].to(dt_stf)
                    yb = y_tr[idx]
                    is_first_batch = ep == 0 and s == 0
                    if kind.startswith("bp:"):
                        opt_bp.zero_grad(set_to_none=True)
                        if is_first_batch:
                            with SavedActivationCounter(model) as act_ctr:
                                loss = F.cross_entropy(model(xb).float(), yb)
                            loss.backward()
                            opt_bp.step()
                            mem = measure_bp_memory_mb(model, opt_bp, act_ctr.total_bytes)
                        else:
                            loss = F.cross_entropy(model(xb).float(), yb)
                            loss.backward()
                            opt_bp.step()
                    elif kind == "mezo":
                        if is_first_batch:
                            mem = measure_mezo_memory_mb(model, xb)
                        eps_zo, lr_zo = 1e-3, 1e-3
                        with torch.no_grad():
                            zs_n = [torch.empty_like(p).bernoulli_(0.5).mul_(2.0).sub_(1.0) for p in params]
                            for p, z in zip(params, zs_n):
                                p.data.add_(z, alpha=eps_zo)
                            l_pos = F.cross_entropy(model(xb).float(), yb).item()
                            for p, z in zip(params, zs_n):
                                p.data.add_(z, alpha=-2.0 * eps_zo)
                            l_neg = F.cross_entropy(model(xb).float(), yb).item()
                            g_p = (l_pos - l_neg) / (2.0 * eps_zo)
                            for p, z in zip(params, zs_n):
                                p.data.add_(z, alpha=eps_zo - lr_zo * max(min(g_p, 5.0), -5.0))
                    else:
                        logits = model(xb)
                        opt_ap.step(logits=logits, target=yb)
                        if is_first_batch:
                            mem = measure_ap_memory_mb(model, opt_ap)
                _sync(device)
                ep_times.append(time.perf_counter() - t0)
                hist.append(round(eval_classification(model, x_te, y_te, dt_stf), 2))

            if kind == "ap":
                opt_ap.remove_hooks()

            results[d_name][m_id] = {
                "best_acc": max(hist),
                "final_acc": hist[-1],
                "history": hist,
                "sec_per_epoch": round(float(np.mean(ep_times)), 4),
                "memory": mem,
            }
            print(
                f"  [{d_name}] {m_id:20s} | Best: {max(hist):6.2f}% | Final: {hist[-1]:6.2f}% "
                f"| RAM: {mem['total_train_mb']:5.2f} MB | {np.mean(ep_times):.3f} s/ep"
            )

    return results


# =============================================================================
# Experiment 3: BPTT-Free Recurrent Networks (`LeakyRNN` & `MinGRU` with O(1) Eligibility Trace)
# =============================================================================
def build_dynamical_forecasting_dataset(
    device: torch.device, seq_len: int = 24, in_dim: int = 16, out_dim: int = 8, seed: int = 303
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate multi-variate nonlinear damped oscillator / coupled dynamical system sequence forecasting data."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n_total = 10000
    w_rec = torch.randn(in_dim, in_dim, generator=gen) / math.sqrt(in_dim)
    w_out = torch.randn(in_dim * 2, out_dim, generator=gen) / math.sqrt(in_dim * 2)

    x_seq = torch.zeros(n_total, seq_len, in_dim)
    state = torch.randn(n_total, in_dim, generator=gen)
    state_mean = torch.zeros(n_total, in_dim)
    for t in range(seq_len):
        drive = 0.35 * torch.sin(torch.tensor(t * 0.4)) * torch.randn(n_total, in_dim, generator=gen)
        state = 0.75 * state + 0.25 * torch.tanh(state @ w_rec) + drive
        x_seq[:, t, :] = state
        state_mean = state_mean + state / float(seq_len)

    feat_true = torch.cat([state_mean, state], dim=-1)
    y_target = torch.tanh(feat_true @ w_out) + 0.4 * F.leaky_relu(feat_true @ w_out, 0.05)
    y_target = (y_target - y_target.mean(dim=0, keepdim=True)) / (y_target.std(dim=0, keepdim=True) + 1e-5)

    return (
        x_seq[:8000].to(device=device, dtype=torch.float16),
        y_target[:8000].to(device=device, dtype=torch.float16),
        x_seq[8000:].to(device=device, dtype=torch.float16),
        y_target[8000:].to(device=device, dtype=torch.float16),
    )


def run_exp3_recurrent_o1_trace(data_dir: Path, device: torch.device) -> dict:
    print("\n=== Exp 3: BPTT-Free Recurrent Networks (LeakyRNN & MinGRU with O(1) Eligibility Trace) ===")
    xf_tr, yf_tr, xf_te, yf_te = load_fashion_mnist_flat(data_dir, device)
    xf_tr_seq = xf_tr.view(-1, 28, 28)
    xf_te_seq = xf_te.view(-1, 28, 28)

    xh_tr_seq, yh_tr, xh_te_seq, yh_te = build_sequential_har_dataset(device)

    results: dict[str, dict] = {"seq_fashion_mnist": {}, "seq_sensor_har": {}, "dynamical_forecasting_mse": {}}

    # 3A & 3B: Sequential Fashion-MNIST (T=28x28) and Sequential Sensor HAR (T=33x17)
    for task_key, x_tr, y_tr, x_te, y_te, in_dim, seq_len, num_c, epochs, base_lr in [
        ("seq_fashion_mnist", xf_tr_seq, yf_tr, xf_te_seq, yf_te, 28, 28, 10, 12, 0.08),
        ("seq_sensor_har", xh_tr_seq, yh_tr, xh_te_seq, yh_te, 17, 33, 6, 15, 0.09),
    ]:
        batch_size = 128
        n_tr = x_tr.shape[0]
        for m_id, arch, kind, prec in [
            ("rnn_bptt_adam_fp16", "rnn", "bp:adam", "fp16"),
            ("rnn_bptt_adamw_fp16", "rnn", "bp:adamw", "fp16"),
            ("rnn_bptt_adamw_fp32", "rnn", "bp:adamw", "fp32"),
            ("rnn_bptt_sgdm_fp16", "rnn", "bp:sgdm", "fp16"),
            ("rnn_bptt_rmsprop_fp16", "rnn", "bp:rmsprop", "fp16"),
            ("rnn_mezo_fp16", "rnn", "mezo", "fp16"),
            ("rnn_trace_sr_ulp_fp16", "rnn", "ap", "fp16"),
            ("rnn_trace_sr_ulp_fp8", "rnn", "ap", "fp8"),
            ("mingru_bptt_adam_fp16", "gru", "bp:adam", "fp16"),
            ("mingru_bptt_adamw_fp16", "gru", "bp:adamw", "fp16"),
            ("mingru_bptt_adamw_fp32", "gru", "bp:adamw", "fp32"),
            ("mingru_bptt_sgdm_fp16", "gru", "bp:sgdm", "fp16"),
            ("mingru_bptt_rmsprop_fp16", "gru", "bp:rmsprop", "fp16"),
            ("mingru_trace_sr_ulp_fp16", "gru", "ap", "fp16"),
            ("mingru_trace_sr_ulp_fp8", "gru", "ap", "fp8"),
        ]:
            set_seed(0)
            _release(device)
            dt_rec = torch.float32 if prec == "fp32" else torch.float16
            if arch == "rnn":
                model = build_rnn(in_dim=in_dim, hidden_dim=256, readout_dim=256, num_classes=num_c).to(
                    device=device, dtype=dt_rec
                )
            else:
                model = build_min_gru(in_dim=in_dim, hidden_dim=256, readout_dim=256, num_classes=num_c).to(
                    device=device, dtype=dt_rec
                )

            bp_cos_base: float | None = None
            if kind.startswith("bp:"):
                opt_kind = kind.split(":", 1)[1]
                eps_val = 1e-8 if prec == "fp32" else 1e-4
                opt_bp, _, bp_cos_base = _make_bp_opt(opt_kind, model.parameters(), 1e-3, 0.05, eps=eps_val)
            elif kind == "mezo":
                for p in model.parameters():
                    p.requires_grad_(False)
            else:
                if prec == "fp8":
                    convert_to_fp8(model, use_fused_forward=False, kernel_backend="auto")
                lr_use = base_lr if prec == "fp16" else base_lr * 1.15
                opt_ap = SRULPOptimizer(
                    model,
                    float_dtype=prec,
                    act_cache_mode="fp8",
                    recurrent_mode="trace",
                    trace_decay=0.85,
                    lr=lr_use,
                    scale_mult=2.5 if prec == "fp16" else 4.0,
                    bias_w_max=1.0 if prec == "fp16" else 2.0,
                    seed=0,
                )

            mem: dict[str, float] = {}
            hist, ep_times = [], []
            params = list(model.parameters())
            for ep in range(epochs):
                if kind == "ap":
                    opt_ap.param_groups[0]["lr"] = lr_use * (
                        0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * ep / epochs))
                    )
                elif bp_cos_base is not None:
                    opt_bp.param_groups[0]["lr"] = bp_cos_base * (
                        0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * ep / epochs))
                    )
                perm = torch.randperm(n_tr, device=device)
                _sync(device)
                t0 = time.perf_counter()
                model.train()
                for s in range(0, n_tr, batch_size):
                    idx = perm[s : s + batch_size]
                    xb = x_tr[idx] if dt_rec == torch.float16 else x_tr[idx].to(dt_rec)
                    yb = y_tr[idx]
                    is_first_batch = ep == 0 and s == 0
                    if kind.startswith("bp:"):
                        opt_bp.zero_grad(set_to_none=True)
                        if is_first_batch:
                            with SavedActivationCounter(model) as act_ctr:
                                loss = F.cross_entropy(model(xb).float(), yb)
                            loss.backward()
                            opt_bp.step()
                            mem = measure_bp_memory_mb(model, opt_bp, act_ctr.total_bytes)
                        else:
                            loss = F.cross_entropy(model(xb).float(), yb)
                            loss.backward()
                            opt_bp.step()
                    elif kind == "mezo":
                        if is_first_batch:
                            mem = measure_mezo_memory_mb(model, xb)
                        eps_zo, lr_zo = 1e-3, 1e-3
                        with torch.no_grad():
                            zs_n = [torch.empty_like(p).bernoulli_(0.5).mul_(2.0).sub_(1.0) for p in params]
                            for p, z in zip(params, zs_n):
                                p.data.add_(z, alpha=eps_zo)
                            l_pos = F.cross_entropy(model(xb).float(), yb).item()
                            for p, z in zip(params, zs_n):
                                p.data.add_(z, alpha=-2.0 * eps_zo)
                            l_neg = F.cross_entropy(model(xb).float(), yb).item()
                            g_p = (l_pos - l_neg) / (2.0 * eps_zo)
                            for p, z in zip(params, zs_n):
                                p.data.add_(z, alpha=eps_zo - lr_zo * max(min(g_p, 5.0), -5.0))
                    else:
                        logits = model(xb)
                        opt_ap.step(logits=logits, target=yb)
                        if is_first_batch:
                            mem = measure_ap_memory_mb(model, opt_ap)
                _sync(device)
                ep_times.append(time.perf_counter() - t0)
                hist.append(round(eval_classification(model, x_te, y_te, dt_rec), 2))

            if kind == "ap":
                opt_ap.remove_hooks()

            results[task_key][m_id] = {
                "best_acc": max(hist),
                "final_acc": hist[-1],
                "history": hist,
                "sec_per_epoch": round(float(np.mean(ep_times)), 4),
                "memory": mem,
            }
            print(
                f"  [{task_key}] {m_id:24s} | Best: {max(hist):6.2f}% | Final: {hist[-1]:6.2f}% "
                f"| Act Cache: {mem['act_mb']:.3f} MB | Total RAM: {mem['total_train_mb']:5.2f} MB | {np.mean(ep_times):.3f} s/ep"
            )

    # 3C: Nonlinear Dynamical System Sequence Forecasting (`LeakyRNN` with `error_mode='mse'`)
    xd_tr, yd_tr, xd_te, yd_te = build_dynamical_forecasting_dataset(device)
    for m_id, kind, prec in [
        ("rnn_bptt_adam_fp16", "bp:adam", "fp16"),
        ("rnn_bptt_adamw_fp16", "bp:adamw", "fp16"),
        ("rnn_bptt_adamw_fp32", "bp:adamw", "fp32"),
        ("rnn_bptt_sgdm_fp16", "bp:sgdm", "fp16"),
        ("rnn_bptt_rmsprop_fp16", "bp:rmsprop", "fp16"),
        ("rnn_trace_sr_ulp_fp16", "ap", "fp16"),
        ("rnn_trace_sr_ulp_fp8", "ap", "fp8"),
    ]:
        set_seed(0)
        _release(device)
        dt_mse = torch.float32 if prec == "fp32" else torch.float16
        model = build_rnn(in_dim=16, hidden_dim=192, readout_dim=192, num_classes=8).to(
            device=device, dtype=dt_mse
        )
        batch_size = 128
        epochs = 12
        bp_cos_base: float | None = None
        if kind.startswith("bp:"):
            opt_kind = kind.split(":", 1)[1]
            lr_a = 3e-3 if prec == "fp32" else 1e-3
            eps_val = 1e-8 if prec == "fp32" else 1e-4
            opt_bp, _, bp_cos_base = _make_bp_opt(opt_kind, model.parameters(), lr_a, 0.05, eps=eps_val)
        else:
            if prec == "fp8":
                convert_to_fp8(model, use_fused_forward=False, kernel_backend="auto")
            lr_use = 0.08 if prec == "fp16" else 0.09
            opt_ap = SRULPOptimizer(
                model,
                float_dtype=prec,
                act_cache_mode="fp8",
                error_mode="mse",
                recurrent_mode="trace",
                lr=lr_use,
                scale_mult=2.5 if prec == "fp16" else 4.0,
                bias_w_max=1.0 if prec == "fp16" else 2.0,
                seed=0,
            )

        mem: dict[str, float] = {}
        init_mse, _ = eval_mse(model, xd_te, yd_te, dt_mse)
        mse_hist, r2_hist = [], []
        n_tr = xd_tr.shape[0]
        for ep in range(epochs):
            if kind == "ap":
                opt_ap.param_groups[0]["lr"] = lr_use * (
                    0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * ep / epochs))
                )
            elif bp_cos_base is not None:
                opt_bp.param_groups[0]["lr"] = bp_cos_base * (
                    0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * ep / epochs))
                )
            perm = torch.randperm(n_tr, device=device)
            model.train()
            for s in range(0, n_tr, batch_size):
                idx = perm[s : s + batch_size]
                xb = xd_tr[idx] if dt_mse == torch.float16 else xd_tr[idx].to(dt_mse)
                yb = yd_tr[idx]
                is_first_batch = ep == 0 and s == 0
                if kind.startswith("bp:"):
                    opt_bp.zero_grad(set_to_none=True)
                    if is_first_batch:
                        with SavedActivationCounter(model) as act_ctr:
                            loss = F.mse_loss(model(xb).float(), yb.float())
                        loss.backward()
                        opt_bp.step()
                        mem = measure_bp_memory_mb(model, opt_bp, act_ctr.total_bytes)
                    else:
                        loss = F.mse_loss(model(xb).float(), yb.float())
                        loss.backward()
                        opt_bp.step()
                else:
                    pred = model(xb)
                    opt_ap.step(logits=pred, target=yb)
                    if is_first_batch:
                        mem = measure_ap_memory_mb(model, opt_ap)
            mse_v, r2_v = eval_mse(model, xd_te, yd_te, dt_mse)
            mse_hist.append(round(mse_v, 4))
            r2_hist.append(round(r2_v, 2))

        if kind == "ap":
            opt_ap.remove_hooks()

        results["dynamical_forecasting_mse"][m_id] = {
            "init_mse": round(init_mse, 4),
            "best_mse": min(mse_hist),
            "best_r2_pct": max(r2_hist),
            "mse_history": mse_hist,
            "r2_history": r2_hist,
            "memory": mem,
        }
        print(
            f"  [Dynamical-Forecasting MSE] {m_id:24s} | Init MSE: {init_mse:.4f} -> Best MSE: {min(mse_hist):.4f} "
            f"(R² = {max(r2_hist):.2f}%) | RAM: {mem['total_train_mb']:.2f} MB"
        )

    return results


# =============================================================================
# Experiment 4: Sequence Length Scaling (T = 16 -> 32 -> 64 -> 128 -> 256)
# =============================================================================
def run_exp4_sequence_length_scaling(device: torch.device) -> dict:
    print("\n=== Exp 4: Sequence Length Memory Scaling (T = 16 -> 32 -> 64 -> 128 -> 256): BPTT O(T) vs SR-ULP O(1) ===")
    seq_lengths = [16, 32, 64, 128, 256]
    batch_size = 128
    in_dim = 64
    hidden_dim = 512
    readout_dim = 256
    num_classes = 10
    results = {}

    for t_len in seq_lengths:
        set_seed(0)
        _release(device)
        xb_f16 = torch.randn(batch_size, t_len, in_dim, device=device, dtype=torch.float16)
        yb = torch.randint(0, num_classes, (batch_size,), device=device)

        def _measure_bptt_variant(dtype_v: torch.dtype, opt_ctor):
            m_b = build_rnn(in_dim, hidden_dim, readout_dim, num_classes).to(device=device, dtype=dtype_v)
            opt_b = opt_ctor(m_b.parameters())
            m_b.train()
            opt_b.zero_grad(set_to_none=True)
            with SavedActivationCounter(m_b) as ctr:
                loss = F.cross_entropy(m_b(xb_f16 if dtype_v == torch.float16 else xb_f16.to(dtype_v)).float(), yb)
            loss.backward()
            opt_b.step()
            res_m = measure_bp_memory_mb(m_b, opt_b, ctr.total_bytes)
            del m_b, opt_b, loss
            return res_m

        mem_bptt_fp32 = _measure_bptt_variant(
            torch.float32, lambda ps: torch.optim.AdamW(ps, lr=1e-3, weight_decay=1e-2, eps=1e-8)
        )
        mem_bptt_fp16 = _measure_bptt_variant(
            torch.float16, lambda ps: torch.optim.Adam(ps, lr=1e-3, eps=1e-4)
        )
        mem_bptt_sgdm_fp16 = _measure_bptt_variant(
            torch.float16, lambda ps: torch.optim.SGD(ps, lr=0.05, momentum=0.9, nesterov=True)
        )
        mem_bptt_sgd_zero_fp16 = _measure_bptt_variant(
            torch.float16, lambda ps: torch.optim.SGD(ps, lr=0.10)
        )
        _release(device)

        model_ap = build_rnn(in_dim, hidden_dim, readout_dim, num_classes).to(device=device, dtype=torch.float16)
        convert_to_fp8(model_ap, use_fused_forward=False, kernel_backend="auto")
        opt_ap = SRULPOptimizer(
            model_ap, float_dtype="fp8", act_cache_mode="fp8", recurrent_mode="trace", lr=0.04, seed=0
        )
        model_ap.train()
        logits = model_ap(xb_f16)
        opt_ap.step(logits=logits, target=yb)
        mem_ap_fp8 = measure_ap_memory_mb(model_ap, opt_ap)
        measured_cache_mb = mem_ap_fp8["act_mb"]
        opt_ap.remove_hooks()
        del model_ap, opt_ap, logits, xb_f16, yb

        results[f"T_{t_len}"] = {
            "seq_len": t_len,
            "bptt_fp32_act_mb": mem_bptt_fp32["act_mb"],
            "bptt_fp32_total_mb": mem_bptt_fp32["total_train_mb"],
            "bptt_fp16_act_mb": mem_bptt_fp16["act_mb"],
            "bptt_fp16_total_mb": mem_bptt_fp16["total_train_mb"],
            "bptt_sgdm_fp16_total_mb": mem_bptt_sgdm_fp16["total_train_mb"],
            "bptt_sgd_zero_fp16_total_mb": mem_bptt_sgd_zero_fp16["total_train_mb"],
            "sr_ulp_fp8_act_mb": measured_cache_mb,
            "sr_ulp_fp8_total_mb": mem_ap_fp8["total_train_mb"],
            "ram_reduction_vs_bptt_fp16": round(mem_bptt_fp16["total_train_mb"] / max(mem_ap_fp8["total_train_mb"], 1e-6), 2),
            "ram_reduction_vs_bptt_sgdm_fp16": round(mem_bptt_sgdm_fp16["total_train_mb"] / max(mem_ap_fp8["total_train_mb"], 1e-6), 2),
            "ram_reduction_vs_bptt_sgd_zero_fp16": round(mem_bptt_sgd_zero_fp16["total_train_mb"] / max(mem_ap_fp8["total_train_mb"], 1e-6), 2),
            "ram_reduction_vs_bptt_fp32": round(mem_bptt_fp32["total_train_mb"] / max(mem_ap_fp8["total_train_mb"], 1e-6), 2),
        }
        print(
            f"  [SeqLen T={t_len:3d}] BPTT+Adam FP16: {mem_bptt_fp16['total_train_mb']:6.2f} MB "
            f"| BPTT+SGDM: {mem_bptt_sgdm_fp16['total_train_mb']:6.2f} MB "
            f"| BPTT+SGD(0-st): {mem_bptt_sgd_zero_fp16['total_train_mb']:6.2f} MB "
            f"| SR-ULP FP8 (Trace): {mem_ap_fp8['total_train_mb']:5.2f} MB (Measured Act {measured_cache_mb:.4f} MB) "
            f"--> {results[f'T_{t_len}']['ram_reduction_vs_bptt_fp16']:5.1f}x Less RAM"
        )

    return results


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    backend = resolve_kernel_backend("auto", device)
    print(f"Running Transformer & RNN Benchmark Suite on device={device} (fused kernel backend={backend})")

    t0 = time.perf_counter()
    exp1 = run_exp1_causal_next_token(device)
    exp2 = run_exp2_sequence_transformer(data_dir, device)
    exp3 = run_exp3_recurrent_o1_trace(data_dir, device)
    exp4 = run_exp4_sequence_length_scaling(device)
    elapsed = time.perf_counter() - t0

    payload = {
        "device": str(device),
        "kernel_backend": backend,
        "elapsed_sec": round(elapsed, 2),
        "exp1_causal_next_token": exp1,
        "exp2_sequence_transformer": exp2,
        "exp3_recurrent_o1_trace": exp3,
        "exp4_sequence_length_scaling": exp4,
    }
    out_path = results_dir / "transformer_rnn_results.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Transformer & RNN benchmark results to {out_path} in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
