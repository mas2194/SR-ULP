"""Comprehensive Benchmark: NDFA (arXiv:2610.36718) + Zero-State Low-Precision SR-ULP.

Evaluates whether combining Nonlinear Direct Feedback Alignment (NDFA) credit assignment with
Zero-State In-Place Ordered-ULP Stochastic Rounding (SR-ULP) improves upon both:
  (a) Pure backward-locking-free Stateless Sign-DFA + SR-ULP (accuracy gap on C=100, ViT, Mixer, MSE), and
  (b) Standalone NDFA + AdamW (memory / optimizer-state / parameter overhead).

Suites:
  1. Real CIFAR-100 (100 classes) & Real CIFAR-10 across deep ResMLP, VisionTransformer, MLPMixer
  2. High-Dim Fashion-MNIST Autoencoder (784-dim MSE) & CausalTransformer Next-Token Prediction
  3. NDFA Surrogate Parameter & Memory Reduction Sweep (FP8, rank r=128..8, ndfa_shared, ndfa_rf, module vs layer)
  4. Epoch-by-epoch Gradient Alignment cos(delta_l, delta_l^BP) on Real CIFAR-100 ResMLP
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import random
import sys
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms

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
from gray_ap.models import CausalTransformer, MLPMixer, ResMLP, SequenceTransformer, _rms_norm
from experiments.benchmark_beyond_mnist import (
    FrozenMultiScaleConvExtractor,
    SavedActivationCounter,
    eval_classification,
    eval_mse,
    load_cifar10_raw,
    load_fashion_mnist_flat,
    measure_ap_memory_mb,
    measure_bp_memory_mb,
    set_seed,
)
from experiments.benchmark_transformer_rnn import build_structured_grammar_dataset, eval_next_token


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


def _ensure_fast_cifar_archives(data_dir: Path) -> None:
    """Download CIFAR-10/100 tarballs from fast GCS mirror if not yet extracted."""
    data_dir.mkdir(parents=True, exist_ok=True)
    mirrors = [
        (
            "cifar-100-batches-py",
            "cifar-100-python.tar.gz",
            "https://storage.googleapis.com/tensorflow/tf-keras-datasets/cifar-100-python.tar.gz",
        ),
        (
            "cifar-10-batches-py",
            "cifar-10-python.tar.gz",
            "https://storage.googleapis.com/tensorflow/tf-keras-datasets/cifar-10-python.tar.gz",
        ),
    ]
    for extracted_dir, tar_name, url in mirrors:
        if (data_dir / extracted_dir).exists():
            continue
        tar_path = data_dir / tar_name
        if not tar_path.exists() or tar_path.stat().st_size < 100_000_000:
            urllib.request.urlretrieve(url, tar_path)


def load_cifar100_raw(
    data_dir: Path, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _ensure_fast_cifar_archives(data_dir)
    tfm = transforms.ToTensor()
    tr = datasets.CIFAR100(str(data_dir), train=True, download=True, transform=tfm)
    te = datasets.CIFAR100(str(data_dir), train=False, download=True, transform=tfm)
    x_tr_t = torch.from_numpy(tr.data).float() / 255.0
    x_te_t = torch.from_numpy(te.data).float() / 255.0
    mean = torch.tensor([0.5071, 0.4867, 0.4408]).view(1, 1, 1, 3)
    std = torch.tensor([0.2675, 0.2565, 0.2761]).view(1, 1, 1, 3)
    x_tr = ((x_tr_t - mean) / std).permute(0, 3, 1, 2).contiguous()
    x_te = ((x_te_t - mean) / std).permute(0, 3, 1, 2).contiguous()
    y_tr = torch.tensor(tr.targets, dtype=torch.long)
    y_te = torch.tensor(te.targets, dtype=torch.long)
    return (
        x_tr.to(device=device, dtype=torch.float16),
        y_tr.to(device=device),
        x_te.to(device=device, dtype=torch.float16),
        y_te.to(device=device),
    )


class _TorchNDFASurrogate(nn.Module):
    """Standard PyTorch 2-layer nonlinear surrogate G_m(h) for Standalone NDFA + AdamW baseline."""

    def __init__(self, d_in: int, rank: int, out_dim: int, seq_tokens: int = 1) -> None:
        super().__init__()
        self.seq_tokens = int(seq_tokens)
        self.fc1 = nn.Linear(d_in, rank)
        self.act = nn.SiLU()
        if self.seq_tokens > 1:
            self.w_pos = nn.Parameter(
                torch.full((rank, self.seq_tokens), 1.0 / float(self.seq_tokens))
            )
        else:
            self.w_pos = None
        self.fc2 = nn.Linear(rank, out_dim)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        ht = _rms_norm(h)
        s = self.act(self.fc1(ht))
        if self.w_pos is not None:
            zp = torch.einsum("btr,rt->br", s, self.w_pos.to(s.dtype))
            feat = _rms_norm(zp)
        else:
            feat = _rms_norm(s)
        return self.fc2(feat)


def _split_model_modules(model: nn.Module):
    """Return ordered list of module callables ``fn(h) -> h_next`` and output dim per boundary."""
    if isinstance(model, ResMLP):
        mods = [lambda x: model.encode_stem(x)]
        dims = [(model.hidden_dim, 1)]
        for blk in model.blocks:
            mods.append(blk)
            dims.append((model.hidden_dim, 1))
        mods.append(lambda h: model.apply_head(h))
        return mods, dims

    if isinstance(model, (SequenceTransformer, MLPMixer)):
        is_m = isinstance(model, MLPMixer)
        t_len = model.num_patches if is_m else model.seq_len
        mods = [lambda x: model.encode_stem(x)]
        dims = [(model.embed_dim, t_len)]
        for blk in model.blocks:
            mods.append(blk)
            dims.append((model.embed_dim, t_len))
        mods.append(lambda h: model.apply_head(h))
        return mods, dims

    if isinstance(model, nn.Sequential):
        mods = []
        dims = []
        children = list(model.children())
        # Group Flatten + Linear + Act into one stage per Linear
        cur: list[nn.Module] = []
        for ch in children:
            cur.append(ch)
            if isinstance(ch, nn.LeakyReLU) or isinstance(ch, nn.ReLU):
                seg = nn.Sequential(*cur)
                last_lin = [m for m in cur if isinstance(m, nn.Linear)][-1]
                mods.append(seg)
                dims.append((last_lin.out_features, 1))
                cur = []
        if cur:
            mods.append(nn.Sequential(*cur))
        return mods, dims

    raise TypeError(f"Unsupported model for standalone NDFA/DFA module split: {type(model)}")


def _run_method_on_model(
    m_id: str,
    build_model_fn,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    device: torch.device,
    *,
    epochs: int,
    batch_size: int = 128,
    bp_lr: float = 1e-3,
    ndfa_adam_lr: float = 1e-3,
    dfa_adam_lr: float = 5e-4,
    ap_lr_fp16: float = 0.08,
    ap_lr_fp8: float = 0.09,
    error_mode: str = "softmax",
    next_token: bool = False,
    ndfa_rank: int = 64,
    ndfa_lr_mult: float = 1.5,
    ndfa_granularity: str = "module",
    ndfa_act: str = "silu",
    seed: int = 0,
    compute_lr_scale: float = 1.0,
) -> dict:
    """Run one method configuration on any model family and collect accuracy/MSE, RAM, and speed."""
    set_seed(seed)
    _release(device)

    is_fp32 = m_id.endswith("_fp32") or "_fp32_" in m_id
    is_fp8 = "_fp8" in m_id
    model_dt = torch.float32 if is_fp32 else torch.float16
    model = build_model_fn().to(device=device, dtype=model_dt)
    n_tr = int(x_tr.shape[0])

    kind = "ap"
    surrogates: nn.ModuleList | None = None
    b_mats: list[torch.Tensor] = []
    fb_bytes = 0
    fb_params = 0
    base_lr = ap_lr_fp8 if is_fp8 else ap_lr_fp16

    if m_id.startswith("bp_adamw"):
        kind = "bp"
        eps = 1e-8 if is_fp32 else 1e-4
        opt_bp = torch.optim.AdamW(model.parameters(), lr=bp_lr, weight_decay=1e-2, eps=eps)
        base_lr = bp_lr
    elif m_id.startswith("dfa_adamw"):
        kind = "dfa"
        eps = 1e-8 if is_fp32 else 1e-4
        opt_bp = torch.optim.AdamW(model.parameters(), lr=dfa_adam_lr, weight_decay=1e-2, eps=eps)
        base_lr = dfa_adam_lr
        mods, dims = _split_model_modules(model)
        out_c = int([m for m in model.modules() if isinstance(m, nn.Linear)][-1].out_features)
        for bi, (d_in, seq_t) in enumerate(dims):
            g = torch.Generator(device="cpu").manual_seed(seed + 1009 * bi + 17)
            eff_d = d_in * seq_t
            bits = torch.randint(0, 2, (out_c, d_in), generator=g, dtype=torch.int8)
            bm = ((bits.float() * 2.0 - 1.0) / math.sqrt(float(eff_d))).to(device=device, dtype=model_dt)
            b_mats.append(bm)
        fb_params = sum(int(b.numel()) for b in b_mats)
        fb_bytes = sum(int(b.numel()) * int(b.element_size()) for b in b_mats)
    elif m_id.startswith("ndfa_adamw"):
        kind = "ndfa_adam"
        eps = 1e-8 if is_fp32 else 1e-4
        mods, dims = _split_model_modules(model)
        out_c = int([m for m in model.modules() if isinstance(m, nn.Linear)][-1].out_features)
        r_adam = ndfa_rank
        surrogates = nn.ModuleList(
            [_TorchNDFASurrogate(d_in, r_adam, out_c, seq_tokens=seq_t) for (d_in, seq_t) in dims]
        ).to(device=device, dtype=model_dt)
        all_params = list(model.parameters()) + list(surrogates.parameters())
        opt_bp = torch.optim.AdamW(all_params, lr=ndfa_adam_lr, weight_decay=1e-2, eps=eps)
        base_lr = ndfa_adam_lr
        fb_params = sum(int(p.numel()) for p in surrogates.parameters())
        fb_bytes = sum(int(p.numel()) * int(p.element_size()) for p in surrogates.parameters())
    else:
        # SR-ULP variants
        if is_fp8:
            convert_to_fp8(model, use_fused_forward=False, kernel_backend="auto")
        prec = "fp8" if is_fp8 else "fp16"
        par_mode = "none"
        fb_mode = "local_jacobian"
        ortho_override = None
        if "sign_dfa_raw" in m_id:
            fb_mode = "stateless_sign_dfa"
            ortho_override = False
        elif "sign_dfa" in m_id:
            fb_mode = "stateless_sign_dfa"
            ortho_override = True
        elif "block_local" in m_id:
            fb_mode = "local_jacobian"
            par_mode = "block_local"
        elif "ndfa_shared" in m_id:
            fb_mode = "ndfa_shared"
        elif "ndfa_rf" in m_id:
            fb_mode = "ndfa_rf"
        elif "ndfa" in m_id:
            fb_mode = "ndfa"

        base_lr = (ap_lr_fp8 if is_fp8 else ap_lr_fp16) * compute_lr_scale
        opt_ap = SRULPOptimizer(
            model,
            float_dtype=prec,
            act_cache_mode="fp8",
            error_mode=error_mode,
            feedback_mode=fb_mode,
            parallel_mode=par_mode,
            block_local_size=2,
            lr=base_lr,
            scale_mult=(4.0 if is_fp8 else 2.5),
            bias_w_max=(2.0 if is_fp8 else 1.0),
            ortho_mode=ortho_override,
            ndfa_rank=ndfa_rank,
            ndfa_lr_mult=ndfa_lr_mult,
            ndfa_act=ndfa_act,
            ndfa_granularity=ndfa_granularity,
            seed=seed,
        )

    mem: dict[str, float] = {}
    hist: list[float] = []
    aux_hist: list[float] = []
    ep_times: list[float] = []

    for ep in range(epochs):
        if kind == "ap":
            min_r = 0.20 if error_mode == "mse" else 0.15
            opt_ap.param_groups[0]["lr"] = base_lr * (
                min_r + (1.0 - min_r) * 0.5 * (1.0 + math.cos(math.pi * ep / epochs))
            )
        else:
            opt_bp.param_groups[0]["lr"] = base_lr * (
                0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * ep / epochs))
            )

        perm = torch.randperm(n_tr, device=device)
        _sync(device)
        t0 = time.perf_counter()
        model.train()
        if surrogates is not None:
            surrogates.train()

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

            elif kind == "dfa":
                opt_bp.zero_grad(set_to_none=True)
                mods, _ = _split_model_modules(model)
                h_cur = xb
                h_outs = []
                act_bytes = 0
                if is_first:
                    with SavedActivationCounter(model) as act_ctr:
                        for mi in range(len(mods) - 1):
                            h_in = h_cur.detach() if mi > 0 else xb
                            h_cur = mods[mi](h_in)
                            h_outs.append(h_cur)
                        h_last_in = h_cur.detach().requires_grad_(True)
                        logits = mods[-1](h_last_in)
                        loss_out = (
                            F.mse_loss(logits.float(), yb.float())
                            if error_mode == "mse"
                            else F.cross_entropy(logits.float(), yb)
                        )
                    act_bytes = act_ctr.total_bytes
                else:
                    for mi in range(len(mods) - 1):
                        h_in = h_cur.detach() if mi > 0 else xb
                        h_cur = mods[mi](h_in)
                        h_outs.append(h_cur)
                    h_last_in = h_cur.detach().requires_grad_(True)
                    logits = mods[-1](h_last_in)
                    loss_out = (
                        F.mse_loss(logits.float(), yb.float())
                        if error_mode == "mse"
                        else F.cross_entropy(logits.float(), yb)
                    )
                e_out = torch.autograd.grad(loss_out, logits, retain_graph=True)[0]
                loss_out.backward()
                for mi, h_m in enumerate(h_outs):
                    bm = b_mats[mi]
                    e_m = (e_out.to(model_dt) @ bm)
                    if h_m.ndim == 3:
                        e_m = e_m.unsqueeze(1).expand_as(h_m)
                    h_m.backward(e_m)
                opt_bp.step()
                if is_first:
                    mem = measure_bp_memory_mb(model, opt_bp, act_bytes, feedback_bytes=fb_bytes)

            elif kind == "ndfa_adam":
                assert surrogates is not None
                opt_bp.zero_grad(set_to_none=True)
                mods, _ = _split_model_modules(model)
                h_cur = xb
                h_outs = []
                surr_logits = []
                h_probes = []
                if is_first:
                    wrapper = nn.ModuleList([model, surrogates])
                    with SavedActivationCounter(wrapper) as act_ctr:
                        for mi in range(len(mods) - 1):
                            h_in = h_cur.detach() if mi > 0 else xb
                            h_cur = mods[mi](h_in)
                            h_outs.append(h_cur)
                            h_p = h_cur.detach().requires_grad_(True)
                            h_probes.append(h_p)
                            surr_logits.append(surrogates[mi](h_p))
                        h_last_in = h_cur.detach()
                        logits = mods[-1](h_last_in)
                        loss_out = (
                            F.mse_loss(logits.float(), yb.float())
                            if error_mode == "mse"
                            else F.cross_entropy(logits.float(), yb)
                        )
                    act_bytes = act_ctr.total_bytes
                else:
                    for mi in range(len(mods) - 1):
                        h_in = h_cur.detach() if mi > 0 else xb
                        h_cur = mods[mi](h_in)
                        h_outs.append(h_cur)
                        h_p = h_cur.detach().requires_grad_(True)
                        h_probes.append(h_p)
                        surr_logits.append(surrogates[mi](h_p))
                    h_last_in = h_cur.detach()
                    logits = mods[-1](h_last_in)
                    loss_out = (
                        F.mse_loss(logits.float(), yb.float())
                        if error_mode == "mse"
                        else F.cross_entropy(logits.float(), yb)
                    )
                e_out = torch.autograd.grad(loss_out, logits, retain_graph=True)[0]
                loss_out.backward()
                for mi, (h_m, h_p, s_log) in enumerate(zip(h_outs, h_probes, surr_logits)):
                    # 1. Exact pre-update JVP from surrogate (per NDFA Alg. 1)
                    e_m = torch.autograd.grad(
                        s_log, h_p, grad_outputs=e_out.to(model_dt), retain_graph=True
                    )[0]
                    # 2. Local surrogate loss (update surrogate params only, h_p is detached from h_m)
                    l_fb = (
                        F.mse_loss(s_log.float(), yb.float())
                        if error_mode == "mse"
                        else F.cross_entropy(s_log.float(), yb)
                    )
                    l_fb.backward()
                    # Zero h_p.grad (not needed), keep surrogate param grads
                    # 3. Local module backward with e_m
                    h_m.backward(e_m)
                opt_bp.step()
                if is_first:
                    # Include surrogate params in weight_mb / opt_state_mb / grad_mb honestly,
                    # while keeping total_params equal to main_model parameter count.
                    main_params = sum(
                        m.in_features * m.out_features + (m.out_features if m.bias is not None else 0)
                        for m in model.modules()
                        if isinstance(m, nn.Linear)
                    )
                    mem = measure_bp_memory_mb(nn.ModuleList([model, surrogates]), opt_bp, act_bytes)
                    mem["total_params"] = main_params
                    mem["feedback_params"] = fb_params
                    mem["feedback_mb"] = round(fb_bytes / (1024.0 * 1024.0), 4)
            else:
                opt_ap.forward_step(xb, yb)
                if is_first:
                    mem = measure_ap_memory_mb(model, opt_ap)
                    mem["feedback_params"] = opt_ap.feedback_param_count()
                    mem["feedback_mb"] = round(
                        opt_ap.feedback_memory_bytes() / (1024.0 * 1024.0), 4
                    )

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
    elif kind == "dfa":
        mem["feedback_params"] = fb_params
        mem["feedback_mb"] = round(fb_bytes / (1024.0 * 1024.0), 4)
    elif kind == "bp":
        mem["feedback_params"] = 0
        mem["feedback_mb"] = 0.0

    sec_ep = round(float(np.mean(ep_times)), 4)
    if error_mode == "mse":
        return {
            "best_mse": round(min(hist), 4),
            "final_mse": hist[-1],
            "best_r2_pct": round(max(aux_hist), 2),
            "history_mse": hist,
            "history_r2": aux_hist,
            "sec_per_epoch": sec_ep,
            "memory": mem,
        }
    if next_token:
        return {
            "best_acc": max(hist),
            "final_acc": hist[-1],
            "best_ppl": min(aux_hist),
            "history": hist,
            "sec_per_epoch": sec_ep,
            "memory": mem,
        }
    return {
        "best_acc": max(hist),
        "final_acc": hist[-1],
        "history": hist,
        "sec_per_epoch": sec_ep,
        "memory": mem,
    }


def _print_entry(task: str, label: str, res: dict, *, is_mse: bool = False, is_nt: bool = False) -> None:
    mem = res["memory"]
    fb_p = mem.get("feedback_params", 0)
    fb_mb = mem.get("feedback_mb", 0.0)
    if is_mse:
        print(
            f"  [{task}] {label:28s} | Best MSE: {res['best_mse']:.4f} (R2:{res['best_r2_pct']:6.2f}%) "
            f"| FB:{fb_p:7d} ({fb_mb:.3f}MB) | RAM:{mem['total_train_mb']:6.2f}MB | {res['sec_per_epoch']:.3f}s/ep"
        )
    elif is_nt:
        print(
            f"  [{task}] {label:28s} | Best: {res['best_acc']:5.2f}% (PPL:{res['best_ppl']:.2f}) "
            f"| FB:{fb_p:7d} ({fb_mb:.3f}MB) | RAM:{mem['total_train_mb']:6.2f}MB | {res['sec_per_epoch']:.3f}s/ep"
        )
    else:
        print(
            f"  [{task}] {label:28s} | Best: {res['best_acc']:5.2f}% (Fin:{res['final_acc']:5.2f}%) "
            f"| FB:{fb_p:7d} ({fb_mb:.3f}MB) | RAM:{mem['total_train_mb']:6.2f}MB | {res['sec_per_epoch']:.3f}s/ep"
        )


def measure_gradient_alignment(
    feat_tr: torch.Tensor,
    y_tr: torch.Tensor,
    device: torch.device,
    *,
    epochs: int = 10,
    batch_size: int = 128,
) -> dict[str, list[float]]:
    """Measure epoch-by-epoch cosine alignment cos(delta_l, delta_l^BP) on Real CIFAR-100 ResMLP."""
    print("\n=== Exp 4: Hidden-Layer Gradient Cosine Alignment with True BP (CIFAR-100 ResMLP) ===")
    configs = [
        ("sign_dfa_fp16", "fp16", "stateless_sign_dfa", 64),
        ("ndfa_rf_fp8_r32", "fp8", "ndfa_rf", 32),
        ("ndfa_fp8_r32", "fp8", "ndfa", 32),
        ("ndfa_fp16_r128", "fp16", "ndfa", 128),
    ]
    probe_x = feat_tr[:256]
    probe_y = y_tr[:256]
    out: dict[str, list[float]] = {}

    for label, prec, fb_mode, rank in configs:
        set_seed(0)
        _release(device)
        m = build_res_mlp(3072, 512, 512, depth=3, num_classes=100).to(device=device, dtype=torch.float16)
        if prec == "fp8":
            convert_to_fp8(m, use_fused_forward=False, kernel_backend="auto")
        opt = SRULPOptimizer(
            m,
            float_dtype=prec,
            act_cache_mode="fp8",
            feedback_mode=fb_mode,
            ndfa_rank=rank,
            ndfa_lr_mult=1.5,
            lr=0.06 if prec == "fp16" else 0.07,
            ortho_mode=True,
            seed=0,
        )
        cos_hist: list[float] = []
        n_tr = int(feat_tr.shape[0])
        for ep in range(epochs):
            opt.param_groups[0]["lr"] = (0.06 if prec == "fp16" else 0.07) * (
                0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * ep / epochs))
            )
            perm = torch.randperm(n_tr, device=device)
            m.train()
            for s in range(0, n_tr, batch_size):
                idx = perm[s : s + batch_size]
                opt.forward_step(feat_tr[idx], y_tr[idx])

            # Measure alignment on probe_x without updating weights
            m_ref = build_res_mlp(3072, 512, 512, depth=3, num_classes=100).to(device=device, dtype=torch.float32)
            with torch.no_grad():
                for l_ap, l_ref in zip(opt.layers, [mod for mod in m_ref.modules() if isinstance(mod, nn.Linear)]):
                    l_ref.weight.data.copy_(opt._effective_weight(l_ap, torch.float32))
                    if l_ap.bias is not None and l_ref.bias is not None:
                        l_ref.bias.data.copy_(
                            opt.state[l_ap.bias]["storage"].to(torch.float32) * opt.state[l_ap.bias]["scale"]
                        )
            m_ref.train()
            logits_ref = m_ref(probe_x.float())
            loss_ref = F.cross_entropy(logits_ref, probe_y)
            loss_ref.backward()

            m.train()
            with torch.no_grad():
                logits_ap = m(probe_x)
                e_out, tgt_oh = opt._prepare_targets_and_e_out(logits_ap, probe_y)
                if fb_mode == "stateless_sign_dfa":
                    # Compute Sign-DFA hidden errors without weight update
                    dt = opt._model_compute_dtype()
                    layer_errs = {}
                    for l_i, lyr in enumerate(opt.layers[:-1]):
                        xc, gc_t = opt._cache[lyr]
                        b_mat = opt._get_routing_table(l_i, probe_x.device, dt)
                        el = opt._apply_gate(e_out.to(dt) @ b_mat, gc_t, dt)
                        layer_errs[l_i] = el
                else:
                    # Compute NDFA errors without modifying surrogate weights
                    dt = opt._model_compute_dtype()
                    layer_errs = {}
                    res_fn = opt._class_residual_from_logits
                    for bi in range(len(m.blocks)):
                        next_lyr = m.head if bi == len(m.blocks) - 1 else m.blocks[bi + 1].fc1
                        hb = opt._unpack_x_from_cache(opt._cache, next_lyr, dt)
                        assert hb is not None
                        eb = opt._ndfa_bank.project_and_update(
                            bi + 1, hb, e_out, tgt_oh,
                            residual_fn=res_fn, error_mode="softmax",
                            lr=0.0, weight_decay=0.0, step_counter=opt._step_counter, dt=dt,
                            update_surrogate=False,
                        )
                        layer_errs[1 + 2 * bi + 1] = 0.5 * eb
                        layer_errs[1 + 2 * bi] = opt._apply_gate(
                            (0.5 * eb) @ opt._effective_weight(m.blocks[bi].fc2, dt),
                            opt._gate_from_cache(opt._cache, m.blocks[bi].fc1, probe_x.device), dt,
                        )
                    h0 = opt._unpack_x_from_cache(opt._cache, m.blocks[0].fc1, dt)
                    assert h0 is not None
                    e0 = opt._ndfa_bank.project_and_update(
                        0, h0, e_out, tgt_oh,
                        residual_fn=res_fn, error_mode="softmax",
                        lr=0.0, weight_decay=0.0, step_counter=opt._step_counter, dt=dt,
                        update_surrogate=False,
                    )
                    layer_errs[0] = opt._apply_gate(
                        e0, opt._gate_from_cache(opt._cache, m.stem, probe_x.device), dt
                    )

                ref_linears = [mod for mod in m_ref.modules() if isinstance(mod, nn.Linear)]
                sims = []
                for l_i in range(len(opt.layers) - 1):
                    lyr = opt.layers[l_i]
                    xc = opt._unpack_x_from_cache(opt._cache, lyr, torch.float32)
                    assert xc is not None
                    # SR-ULP grad_w is ascending (-dL/dW), BP .grad is descending (+dL/dW)
                    g_ap = (layer_errs[l_i].float().T @ xc) / float(probe_x.shape[0])
                    g_bp = -ref_linears[l_i].weight.grad
                    assert g_bp is not None
                    sim = float(F.cosine_similarity(g_ap.flatten(), g_bp.flatten(), dim=0).item())
                    sims.append(sim)
                opt._cache.clear()
                cos_hist.append(round(float(np.mean(sims)), 4))

        opt.remove_hooks()
        out[label] = cos_hist
        print(f"  [GradAlign] {label:18s} | Epoch cosine sims: {cos_hist}")
    return out


def generate_html_report(results: dict, out_html: Path) -> None:
    def _rows_cls(section: dict | None) -> str:
        if not section:
            return ""
        trs = []
        for k, v in section.items():
            m = v["memory"]
            fb_p = m.get("feedback_params", 0)
            fb_mb = m.get("feedback_mb", 0.0)
            trs.append(
                f"<tr><td><code>{k}</code></td>"
                f"<td><b>{v.get('best_acc', v.get('best_mse'))}</b></td>"
                f"<td>{v.get('final_acc', v.get('best_r2_pct', ''))}</td>"
                f"<td>{fb_p:,}</td><td>{fb_mb:.3f} MB</td>"
                f"<td>{m['opt_state_mb']:.3f} MB</td><td>{m['act_mb']:.3f} MB</td>"
                f"<td><b>{m['total_train_mb']:.2f} MB</b></td>"
                f"<td>{v['sec_per_epoch']:.3f} s</td></tr>"
            )
        return "\n".join(trs)

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>NDFA + Zero-State SR-ULP Benchmark Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 2rem auto; max-width: 1180px; color: #1f2937; background: #f9fafb; }}
  h1, h2 {{ color: #111827; }}
  .card {{ background: #fff; border: 1px solid #e5e7eb; border-radius: 10px; padding: 1.25rem 1.5rem; margin-bottom: 1.5rem; box-shadow: 0 1px 2px rgba(0,0,0,0.04); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.92rem; }}
  th, td {{ padding: 0.5rem 0.65rem; border-bottom: 1px solid #e5e7eb; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ background: #f3f4f6; font-weight: 600; }}
  code {{ background: #f3f4f6; padding: 0.1rem 0.35rem; border-radius: 4px; font-size: 0.85rem; }}
</style>
</head>
<body>
<h1>NDFA (arXiv:2610.36718) + Zero-State Low-Precision SR-ULP</h1>
<p>Device: <code>{results['device']}</code> | Kernel Backend: <code>{results['kernel_backend']}</code> | Total Elapsed: <code>{results.get('elapsed_sec', 0)}s</code></p>

<div class="card">
<h2>Exp 1A: Real CIFAR-100 (100 classes) — Frozen Conv Stem + Deep ResMLP (depth=3, 8 layers)</h2>
<table>
<thead><tr><th>Method</th><th>Best Acc (%)</th><th>Final Acc (%)</th><th>Surrogate Params</th><th>Surrogate MB</th><th>Opt State MB</th><th>Act Cache MB</th><th>Total RAM</th><th>s/epoch</th></tr></thead>
<tbody>{_rows_cls(results.get('exp1a_cifar100_resmlp'))}</tbody>
</table>
</div>

<div class="card">
<h2>Exp 1B-1: Real CIFAR-10 — VisionTransformer (patch=8, depth=3, 15 layers)</h2>
<table>
<thead><tr><th>Method</th><th>Best Acc (%)</th><th>Final Acc (%)</th><th>Surrogate Params</th><th>Surrogate MB</th><th>Opt State MB</th><th>Act Cache MB</th><th>Total RAM</th><th>s/epoch</th></tr></thead>
<tbody>{_rows_cls(results.get('exp1b_cifar10_vit'))}</tbody>
</table>
</div>

<div class="card">
<h2>Exp 1B-2: Real CIFAR-100 — VisionTransformer (patch=8, depth=3, 15 layers)</h2>
<table>
<thead><tr><th>Method</th><th>Best Acc (%)</th><th>Final Acc (%)</th><th>Surrogate Params</th><th>Surrogate MB</th><th>Opt State MB</th><th>Act Cache MB</th><th>Total RAM</th><th>s/epoch</th></tr></thead>
<tbody>{_rows_cls(results.get('exp1b_cifar100_vit'))}</tbody>
</table>
</div>

<div class="card">
<h2>Exp 1B-3: Real CIFAR-10 — Deep 3D MLPMixer (depth=2, 11 layers)</h2>
<table>
<thead><tr><th>Method</th><th>Best Acc (%)</th><th>Final Acc (%)</th><th>Surrogate Params</th><th>Surrogate MB</th><th>Opt State MB</th><th>Act Cache MB</th><th>Total RAM</th><th>s/epoch</th></tr></thead>
<tbody>{_rows_cls(results.get('exp1b_cifar10_mixer'))}</tbody>
</table>
</div>

<div class="card">
<h2>Exp 2A: Fashion-MNIST Autoencoder (784→256→128→784, MSE)</h2>
<table>
<thead><tr><th>Method</th><th>Best MSE</th><th>Best R² (%)</th><th>Surrogate Params</th><th>Surrogate MB</th><th>Opt State MB</th><th>Act Cache MB</th><th>Total RAM</th><th>s/epoch</th></tr></thead>
<tbody>{_rows_cls(results.get('exp2a_autoencoder_mse'))}</tbody>
</table>
</div>

<div class="card">
<h2>Exp 2B: CausalTransformer (depth=3) Next-Token Prediction</h2>
<table>
<thead><tr><th>Method</th><th>Best Acc (%)</th><th>Final Acc (%)</th><th>Surrogate Params</th><th>Surrogate MB</th><th>Opt State MB</th><th>Act Cache MB</th><th>Total RAM</th><th>s/epoch</th></tr></thead>
<tbody>{_rows_cls(results.get('exp2b_causal_tf'))}</tbody>
</table>
</div>

<div class="card">
<h2>Exp 3A: Parameter & Memory Reduction Sweep — CIFAR-100 ResMLP (FP8)</h2>
<table>
<thead><tr><th>Method</th><th>Best Acc (%)</th><th>Final Acc (%)</th><th>Surrogate Params</th><th>Surrogate MB</th><th>Opt State MB</th><th>Act Cache MB</th><th>Total RAM</th><th>s/epoch</th></tr></thead>
<tbody>{_rows_cls(results.get('exp3_param_sweep_resmlp'))}</tbody>
</table>
</div>

<div class="card">
<h2>Exp 3B: Parameter & Memory Reduction Sweep — CIFAR-100 ViT-p8 (FP8)</h2>
<table>
<thead><tr><th>Method</th><th>Best Acc (%)</th><th>Final Acc (%)</th><th>Surrogate Params</th><th>Surrogate MB</th><th>Opt State MB</th><th>Act Cache MB</th><th>Total RAM</th><th>s/epoch</th></tr></thead>
<tbody>{_rows_cls(results.get('exp3_param_sweep_vit'))}</tbody>
</table>
</div>

<div class="card">
<h2>Exp 4: Hidden-Layer Gradient Cosine Alignment with True BP (CIFAR-100 ResMLP)</h2>
<pre>{json.dumps(results.get('exp4_grad_alignment', {}), indent=2)}</pre>
</div>

</body>
</html>
"""
    out_html.write_text(html_doc, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="NDFA + SR-ULP benchmark suite")
    parser.add_argument(
        "--sections",
        nargs="*",
        default=None,
        help="Optional subset of sections: exp1a exp1b exp2 exp3a exp3b exp4",
    )
    parser.add_argument("--resume", action="store_true", help="Load existing JSON and merge")
    args = parser.parse_args()
    run_secs = set(args.sections) if args.sections else {"exp1a", "exp1b", "exp2", "exp3a", "exp3b", "exp4"}

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    out_json = root / "results" / "ndfa_sr_ulp_results.json"
    out_html = root / "results" / "ndfa_sr_ulp_report.html"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    kb = resolve_kernel_backend("auto", device)
    print(f"Running NDFA + SR-ULP Benchmark Suite on device={device.type} (backend={kb}), sections={sorted(run_secs)}")

    t_start = time.perf_counter()
    if args.resume and out_json.exists():
        with open(out_json) as f:
            results: dict[str, object] = json.load(f)
        results["device"] = device.type
        results["kernel_backend"] = kb
    else:
        results = {"device": device.type, "kernel_backend": kb}

    def _save_checkpoint() -> None:
        results["elapsed_sec"] = round(time.perf_counter() - t_start, 2)
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2)
        generate_html_report(results, out_html)

    need_c100 = bool(run_secs & {"exp1a", "exp1b", "exp3a", "exp3b", "exp4"})
    need_resmlp_feat = bool(run_secs & {"exp1a", "exp3a", "exp4"})
    need_c10 = "exp1b" in run_secs

    if need_c100:
        x100_tr_img, y100_tr, x100_te_img, y100_te = load_cifar100_raw(data_dir, device)
    if need_resmlp_feat:
        extractor = FrozenMultiScaleConvExtractor(device)
        with torch.no_grad():
            feat100_tr = torch.cat(
                [extractor(x100_tr_img[i : i + 2500]) for i in range(0, x100_tr_img.shape[0], 2500)], dim=0
            )
            feat100_te = torch.cat(
                [extractor(x100_te_img[i : i + 2500]) for i in range(0, x100_te_img.shape[0], 2500)], dim=0
            )
            mu100 = feat100_tr.float().mean(dim=0, keepdim=True)
            sd100 = feat100_tr.float().std(dim=0, keepdim=True).clamp_min(1e-3)
            feat100_tr = ((feat100_tr.float() - mu100) / sd100).clamp(-4.0, 4.0).to(torch.float16)
            feat100_te = ((feat100_te.float() - mu100) / sd100).clamp(-4.0, 4.0).to(torch.float16)

    resmlp_builder = lambda: build_res_mlp(3072, 512, 512, depth=3, num_classes=100)
    vit100_builder = lambda: build_vit(3, 32, 8, 128, 4, 256, depth=3, head_dim=256, num_classes=100)

    # -------------------------------------------------------------------------
    # Exp 1A: Real CIFAR-100 ResMLP (depth=3, 8 layers)
    # -------------------------------------------------------------------------
    exp1a: dict[str, dict] = dict(results.get("exp1a_cifar100_resmlp", {}))  # type: ignore[arg-type]
    if "exp1a" in run_secs:
        print("\n=== Exp 1A: Real CIFAR-100 Frozen Stem + ResMLP (depth=3, 100 classes) ===")
        exp1a = {}
        exp1a_specs = [
            ("bp_adamw_fp32", 64),
            ("bp_adamw_fp16", 64),
            ("dfa_adamw_fp16", 64),
            ("ndfa_adamw_fp32", 128),
            ("ndfa_adamw_fp16", 128),
            ("sr_ulp_sign_dfa_raw_fp16", 64),
            ("sr_ulp_sign_dfa_fp16", 64),
            ("sr_ulp_sign_dfa_fp8", 64),
            ("sr_ulp_block_local_fp8", 64),
            ("sr_ulp_ndfa_fp16_r64", 64),
            ("sr_ulp_ndfa_fp8_r64", 64),
            ("sr_ulp_ndfa_shared_fp8_r32", 32),
            ("sr_ulp_ndfa_rf_fp8_r32", 32),
        ]
        for m_id, rk in exp1a_specs:
            res = _run_method_on_model(
                m_id,
                resmlp_builder,
                feat100_tr,
                y100_tr,
                feat100_te,
                y100_te,
                device,
                epochs=12,
                batch_size=256,
                bp_lr=1e-3,
                ndfa_adam_lr=1e-3,
                dfa_adam_lr=5e-4,
                ap_lr_fp16=0.06,
                ap_lr_fp8=0.07,
                ndfa_rank=rk,
                ndfa_lr_mult=1.5,
            )
            exp1a[m_id] = res
            _print_entry("CIFAR100-ResMLP", m_id, res)
        results["exp1a_cifar100_resmlp"] = exp1a
        _save_checkpoint()

    # -------------------------------------------------------------------------
    # Exp 1B: Real CIFAR-10 & CIFAR-100 ViT-p8 (depth=3) & CIFAR-10 MLPMixer (depth=2)
    # -------------------------------------------------------------------------
    exp1b_vit100: dict[str, dict] = dict(results.get("exp1b_cifar100_vit", {}))  # type: ignore[arg-type]
    if "exp1b" in run_secs:
        x10_tr_img, y10_tr, x10_te_img, y10_te = load_cifar10_raw(data_dir, device)

        print("\n=== Exp 1B-1: Real CIFAR-10 VisionTransformer (patch=8, depth=3, 15 layers) ===")
        vit10_builder = lambda: build_vit(3, 32, 8, 128, 4, 256, depth=3, head_dim=256, num_classes=10)
        exp1b_vit10: dict[str, dict] = {}
        for m_id, rk in [
            ("bp_adamw_fp32", 32),
            ("bp_adamw_fp16", 32),
            ("dfa_adamw_fp16", 32),
            ("ndfa_adamw_fp16", 128),
            ("sr_ulp_sign_dfa_fp16", 32),
            ("sr_ulp_sign_dfa_fp8", 32),
            ("sr_ulp_ndfa_fp16_r32", 32),
            ("sr_ulp_ndfa_fp8_r32", 32),
        ]:
            res = _run_method_on_model(
                m_id,
                vit10_builder,
                x10_tr_img,
                y10_tr,
                x10_te_img,
                y10_te,
                device,
                epochs=12,
                batch_size=256,
                bp_lr=1e-3,
                ndfa_adam_lr=1e-3,
                dfa_adam_lr=5e-4,
                ap_lr_fp16=0.05,
                ap_lr_fp8=0.06,
                ndfa_rank=rk,
                ndfa_lr_mult=1.5,
            )
            exp1b_vit10[m_id] = res
            _print_entry("CIFAR10-ViT-p8", m_id, res)
        results["exp1b_cifar10_vit"] = exp1b_vit10
        _save_checkpoint()

        print("\n=== Exp 1B-2: Real CIFAR-100 VisionTransformer (patch=8, depth=3, 15 layers) ===")
        exp1b_vit100 = {}
        for m_id, rk in [
            ("bp_adamw_fp32", 32),
            ("bp_adamw_fp16", 32),
            ("dfa_adamw_fp16", 32),
            ("ndfa_adamw_fp16", 128),
            ("sr_ulp_sign_dfa_fp16", 32),
            ("sr_ulp_sign_dfa_fp8", 32),
            ("sr_ulp_ndfa_fp16_r32", 32),
            ("sr_ulp_ndfa_fp8_r32", 32),
        ]:
            res = _run_method_on_model(
                m_id,
                vit100_builder,
                x100_tr_img,
                y100_tr,
                x100_te_img,
                y100_te,
                device,
                epochs=12,
                batch_size=256,
                bp_lr=1e-3,
                ndfa_adam_lr=1e-3,
                dfa_adam_lr=5e-4,
                ap_lr_fp16=0.05,
                ap_lr_fp8=0.06,
                ndfa_rank=rk,
                ndfa_lr_mult=1.5,
            )
            exp1b_vit100[m_id] = res
            _print_entry("CIFAR100-ViT-p8", m_id, res)
        results["exp1b_cifar100_vit"] = exp1b_vit100
        _save_checkpoint()

        print("\n=== Exp 1B-3: Real CIFAR-10 3D MLPMixer (depth=2, 11 layers) ===")
        mixer_builder = lambda: build_mlp_mixer(3, 32, 8, 128, depth=2, token_mlp_dim=64, channel_mlp_dim=256, num_classes=10)
        exp1b_mixer: dict[str, dict] = {}
        for m_id, rk in [
            ("bp_adamw_fp32", 32),
            ("bp_adamw_fp16", 32),
            ("dfa_adamw_fp16", 32),
            ("ndfa_adamw_fp16", 128),
            ("sr_ulp_sign_dfa_fp16", 32),
            ("sr_ulp_sign_dfa_fp8", 32),
            ("sr_ulp_ndfa_fp16_r32", 32),
            ("sr_ulp_ndfa_fp8_r32", 32),
        ]:
            res = _run_method_on_model(
                m_id,
                mixer_builder,
                x10_tr_img,
                y10_tr,
                x10_te_img,
                y10_te,
                device,
                epochs=12,
                batch_size=256,
                bp_lr=1.5e-3,
                ndfa_adam_lr=1.5e-3,
                dfa_adam_lr=5e-4,
                ap_lr_fp16=0.05,
                ap_lr_fp8=0.06,
                ndfa_rank=rk,
                ndfa_lr_mult=1.5,
            )
            exp1b_mixer[m_id] = res
            _print_entry("CIFAR10-Mixer-d2", m_id, res)
        results["exp1b_cifar10_mixer"] = exp1b_mixer
        _save_checkpoint()

    # -------------------------------------------------------------------------
    # Exp 2A & 2B
    # -------------------------------------------------------------------------
    if "exp2" in run_secs:
        print("\n=== Exp 2A: Fashion-MNIST Autoencoder (784->256->128->784, MSE) ===")
        xf_tr, _, xf_te, _ = load_fashion_mnist_flat(data_dir, device)
        xf_tr_sub = xf_tr[:20000]
        ae_builder = lambda: build_mlp(784, (256, 128), 784)
        exp2a: dict[str, dict] = {}
        for m_id, rk in [
            ("bp_adamw_fp32", 64),
            ("bp_adamw_fp16", 64),
            ("ndfa_adamw_fp16", 128),
            ("sr_ulp_sign_dfa_raw_fp16", 64),
            ("sr_ulp_sign_dfa_fp16", 64),
            ("sr_ulp_block_local_fp16", 64),
            ("sr_ulp_ndfa_fp16_r64", 64),
            ("sr_ulp_ndfa_fp8_r64", 64),
            ("sr_ulp_ndfa_shared_fp8_r64", 64),
        ]:
            res = _run_method_on_model(
                m_id,
                ae_builder,
                xf_tr_sub,
                xf_tr_sub,
                xf_te,
                xf_te,
                device,
                epochs=10,
                bp_lr=2e-3 if m_id == "bp_adamw_fp32" else 1e-3,
                ndfa_adam_lr=1e-3,
                ap_lr_fp16=0.14,
                ap_lr_fp8=0.16,
                error_mode="mse",
                ndfa_rank=rk,
                ndfa_lr_mult=1.5,
            )
            exp2a[m_id] = res
            _print_entry("Autoencoder-784", m_id, res, is_mse=True)
        results["exp2a_autoencoder_mse"] = exp2a
        _save_checkpoint()

        print("\n=== Exp 2B: CausalTransformer (depth=3) Next-Token Prediction ===")
        xt_tr, yt_tr, xt_te, yt_te = build_structured_grammar_dataset(device, vocab_size=32, seq_len=33)
        ct_builder = lambda: build_causal_transformer(
            vocab_size=32, embed_dim=128, num_heads=4, ffn_dim=256, depth=3, max_seq_len=32
        )
        exp2b: dict[str, dict] = {}
        for m_id, rk in [
            ("bp_adamw_fp32", 32),
            ("bp_adamw_fp16", 32),
            ("sr_ulp_sign_dfa_fp16", 32),
            ("sr_ulp_ndfa_fp16_r32", 32),
            ("sr_ulp_ndfa_fp8_r32", 32),
        ]:
            res = _run_method_on_model(
                m_id,
                ct_builder,
                xt_tr,
                yt_tr,
                xt_te,
                yt_te,
                device,
                epochs=12,
                bp_lr=2e-3,
                ap_lr_fp16=0.12,
                ap_lr_fp8=0.14,
                next_token=True,
                ndfa_rank=rk,
                ndfa_lr_mult=1.5,
            )
            exp2b[m_id] = res
            _print_entry("CausalTF-d3", m_id, res, is_nt=True)
        results["exp2b_causal_tf"] = exp2b
        _save_checkpoint()

    # -------------------------------------------------------------------------
    # Exp 3: Parameter & Memory Reduction Sweep
    # -------------------------------------------------------------------------
    if "exp3a" in run_secs:
        print("\n=== Exp 3A: NDFA Surrogate Parameter Sweep (CIFAR-100 ResMLP, FP8) ===")
        exp3_resmlp: dict[str, dict] = {}
        sweep_specs_res = [
            ("sr_ulp_ndfa_fp8_r128", "ndfa", 128, "module"),
            ("sr_ulp_ndfa_fp8_r64", "ndfa", 64, "module"),
            ("sr_ulp_ndfa_fp8_r32", "ndfa", 32, "module"),
            ("sr_ulp_ndfa_fp8_r16", "ndfa", 16, "module"),
            ("sr_ulp_ndfa_fp8_r8", "ndfa", 8, "module"),
            ("sr_ulp_ndfa_shared_fp8_r64", "ndfa_shared", 64, "module"),
            ("sr_ulp_ndfa_shared_fp8_r32", "ndfa_shared", 32, "module"),
            ("sr_ulp_ndfa_shared_fp8_r16", "ndfa_shared", 16, "module"),
            ("sr_ulp_ndfa_rf_fp8_r64", "ndfa_rf", 64, "module"),
            ("sr_ulp_ndfa_rf_fp8_r32", "ndfa_rf", 32, "module"),
            ("sr_ulp_ndfa_fp8_r32_layer", "ndfa", 32, "layer"),
        ]
        for label, fb_mode, rk, gran in sweep_specs_res:
            if label in exp1a:
                res = exp1a[label]
            else:
                res = _run_method_on_model(
                    f"sr_ulp_{fb_mode}_fp8",
                    resmlp_builder,
                    feat100_tr,
                    y100_tr,
                    feat100_te,
                    y100_te,
                    device,
                    epochs=12,
                    batch_size=256,
                    ap_lr_fp8=0.07,
                    ndfa_rank=rk,
                    ndfa_lr_mult=1.5,
                    ndfa_granularity=gran,
                )
            exp3_resmlp[label] = res
            _print_entry("Sweep-ResMLP", label, res)
        results["exp3_param_sweep_resmlp"] = exp3_resmlp
        _save_checkpoint()

    if "exp3b" in run_secs:
        print("\n=== Exp 3B: NDFA Surrogate Parameter Sweep (CIFAR-100 ViT-p8, FP8) ===")
        exp3_vit: dict[str, dict] = {}
        sweep_specs_vit = [
            ("sr_ulp_ndfa_fp8_r128", "ndfa", 128, "module"),
            ("sr_ulp_ndfa_fp8_r64", "ndfa", 64, "module"),
            ("sr_ulp_ndfa_fp8_r32", "ndfa", 32, "module"),
            ("sr_ulp_ndfa_fp8_r16", "ndfa", 16, "module"),
            ("sr_ulp_ndfa_fp8_r8", "ndfa", 8, "module"),
            ("sr_ulp_ndfa_shared_fp8_r32", "ndfa_shared", 32, "module"),
            ("sr_ulp_ndfa_shared_fp8_r16", "ndfa_shared", 16, "module"),
            ("sr_ulp_ndfa_rf_fp8_r32", "ndfa_rf", 32, "module"),
        ]
        for label, fb_mode, rk, gran in sweep_specs_vit:
            if label in exp1b_vit100:
                res = exp1b_vit100[label]
            else:
                res = _run_method_on_model(
                    f"sr_ulp_{fb_mode}_fp8",
                    vit100_builder,
                    x100_tr_img,
                    y100_tr,
                    x100_te_img,
                    y100_te,
                    device,
                    epochs=12,
                    batch_size=256,
                    ap_lr_fp8=0.06,
                    ndfa_rank=rk,
                    ndfa_lr_mult=1.5,
                    ndfa_granularity=gran,
                )
            exp3_vit[label] = res
            _print_entry("Sweep-ViT-p8", label, res)
        results["exp3_param_sweep_vit"] = exp3_vit
        _save_checkpoint()

    if "exp4" in run_secs:
        results["exp4_grad_alignment"] = measure_gradient_alignment(
            feat100_tr, y100_tr, device, epochs=10, batch_size=256
        )
        _save_checkpoint()

    _save_checkpoint()
    print(f"\nSaved NDFA + SR-ULP benchmark results to {out_json} and {out_html} in {results['elapsed_sec']}s")


if __name__ == "__main__":
    main()
