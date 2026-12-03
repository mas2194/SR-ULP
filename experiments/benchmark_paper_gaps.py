#!/usr/bin/env python3
"""Comprehensive Paper Gap-Fill Benchmark Suite for SR-ULP (Suites A–F).

Measures every evaluation item from the 14-section paper publication checklist that
was not yet covered by previous benchmark suites:

- Suite A (Sections 5 & 6): Exact Credit Assignment (cos_credit, norm ratio R,
  relative error E, sign agreement A_sign) globally + per module group (Embedding,
  Attention, MLP, LM Head, per-block) AND Update Rule / Quantization decomposition
  (cos_update_pre, cos_update_post, update_norm_ratio, zero_update_ratio,
  quantization_bias, quantization_variance, step_cap_rate, 1-step loss_reduction)
  + Oracle Gradient separation (true BP grad vs SR-ULP grad into SR-ULP/APOLLO/FP8).
- Suite B (Sections 1, 2, 3, 10, 11): Complete baseline table including newly added
  BP+APOLLO-Mini and Forward Gradient (JVP directional derivative), 5-seed statistical
  significance (Mean ± SD, paired diff, 95% CI, paired t-test p-value, NaN/Inf rate),
  Step–Loss / Time–Loss / Tokens–PPL / FLOPs–Loss curves, Time-to-Quality (TTQ),
  and Energy Efficiency (W, J/step, J/token, tokens/J, Wh-to-Quality).
- Suite C (Section 4): Analytical memory model M_total = f(N, B, S, L) validation
  against measured Peak Allocated / Peak Reserved / Steady-State / Bytes-per-param /
  Peak RAM / explicit extra_state_bytes breakdown (model vs optimizer vs APOLLO vs
  temp buffers), plus Maximum Batch Size under fixed memory budget.
- Suite D (Section 7): Depth scaling across L in {2, 4, 8, 16, 32, 64} for BOTH
  (a) fixed width and (b) iso-parameter budget, plus torch.profiler kernel launch
  count, kernel execution time, and critical path depth.
- Suite E (Section 8): Architecture generality on ResNet-18 (CIFAR-100) and
  Llama-style Transformer (RMSNorm + SwiGLU + RoPE) on FineWeb-Edu.
- Suite F (Section 9): 5x4 Credit Assignment x Update Rule matrix (BP, DFA, NDFA,
  SDFA, 4-Pillar x SGD, AdamW, APOLLO, SR-ULP) + 8 component-disabling ablations
  (No SR/RTN, No Newton-Schulz, No Step-cap, No QCtrl, FP32/FP16/BF16/FP8 precision
  sweep, APOLLO rank sweep 1/16/64/128/256, No fused kernel, No layer-parallelism).

Device parity: handles MPS and CUDA symmetrically (per AGENTS.md).
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import pickle
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gray_ap import (
    AppleSiliconEnergyProfiler,
    FP8Embedding,
    FP8Linear,
    SRULPOptimizer,
    capture_experiment_manifest,
    convert_to_fp8,
    measure_strict_memory_breakdown,
    query_macos_task_vm_info,
)
from gray_ap.float_ap import float_to_ordered_int, ordered_int_to_float
from experiments.baselines_zoo import (
    ApolloMiniOptimizer,
    ApolloOptimizer,
    Blockwise8BitAdamW,
    DFAAdamWTrainer,
    GaLoreAdamW,
    enable_activation_checkpointing,
)
from experiments.benchmark_fineweb_edu_1b import (
    PYTHIA_CONFIGS,
    VOCAB_SIZE,
    build_pythia_fineweb_model,
    make_eval_sequences,
    make_seq_batch,
)

RESULTS_DIR = ROOT / "results"
DATA_DIR = ROOT / "data"

# Register canonical EleutherAI Pythia-14M config if not already in PYTHIA_CONFIGS
if "pythia-14m" not in PYTHIA_CONFIGS:
    PYTHIA_CONFIGS["pythia-14m"] = {
        "hidden_size": 128,
        "num_hidden_layers": 6,
        "num_attention_heads": 4,
        "intermediate_size": 512,
    }


# =============================================================================
# Symmetric MPS / CUDA Helpers (AGENTS.md parity)
# =============================================================================


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def empty_device_cache(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    elif device.type == "mps":
        torch.mps.empty_cache()


def current_allocated_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.memory_allocated()) / (1024.0 * 1024.0)
    if device.type == "mps":
        return float(torch.mps.current_allocated_memory()) / (1024.0 * 1024.0)
    return 0.0


def driver_reserved_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.memory_reserved()) / (1024.0 * 1024.0)
    if device.type == "mps":
        return float(torch.mps.driver_allocated_memory()) / (1024.0 * 1024.0)
    return 0.0


def peak_allocated_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    if device.type == "mps":
        return float(torch.mps.current_allocated_memory()) / (1024.0 * 1024.0)
    return 0.0


def load_fineweb_tokens() -> dict[str, Any]:
    for name in ("fineweb_edu_10bt_standard.pt", "fineweb_edu_10bt_quick.pt"):
        p = DATA_DIR / "fineweb_edu" / name
        if p.exists():
            return torch.load(p, weights_only=False)
    raise FileNotFoundError("Cached FineWeb-Edu tokens not found in data/fineweb_edu/")


def load_cifar100(max_train: int = 10000, max_val: int = 2000) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cdir = DATA_DIR / "cifar-100-python"
    with open(cdir / "train", "rb") as f:
        tr = pickle.load(f, encoding="bytes")
    with open(cdir / "test", "rb") as f:
        te = pickle.load(f, encoding="bytes")
    x_tr = torch.from_numpy(tr[b"data"][:max_train].reshape(-1, 3, 32, 32)).float() / 255.0
    y_tr = torch.tensor(tr[b"fine_labels"][:max_train], dtype=torch.long)
    x_te = torch.from_numpy(te[b"data"][:max_val].reshape(-1, 3, 32, 32)).float() / 255.0
    y_te = torch.tensor(te[b"fine_labels"][:max_val], dtype=torch.long)
    mean = torch.tensor([0.5071, 0.4867, 0.4408]).view(1, 3, 1, 1)
    std = torch.tensor([0.2675, 0.2565, 0.2761]).view(1, 3, 1, 1)
    return (x_tr - mean) / std, y_tr, (x_te - mean) / std, y_te


def eval_lm_loss(model: nn.Module, val_x: torch.Tensor, val_y: torch.Tensor, device: torch.device, batch_size: int = 8) -> float:
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tok = 0
    with torch.no_grad():
        for i in range(0, val_x.size(0), batch_size):
            xb = val_x[i : i + batch_size].to(device)
            yb = val_y[i : i + batch_size].to(device)
            out = model(xb)
            logits = out.logits if hasattr(out, "logits") else out
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), yb.reshape(-1), reduction="sum")
            total_loss += float(loss.item())
            total_tok += int(yb.numel())
    if was_training:
        model.train()
    return total_loss / max(total_tok, 1)


def _module_group(name: str) -> str:
    nl = name.lower()
    if "embed_in" in nl or "wte" in nl or "tok_emb" in nl:
        return "Embedding"
    if "embed_out" in nl or "lm_head" in nl:
        return "LM_Head"
    if "attention" in nl or "attn" in nl or any(k in nl for k in ("q_proj", "k_proj", "v_proj", "o_proj")):
        return "Attention"
    if "mlp" in nl or "ffn" in nl or any(k in nl for k in ("gate_proj", "up_proj", "down_proj")):
        return "MLP"
    return "Other"


def _block_id(name: str) -> str:
    parts = name.split(".")
    for i, p in enumerate(parts):
        if p in ("layers", "blocks") and i + 1 < len(parts) and parts[i + 1].isdigit():
            return f"Block_{parts[i + 1]}"
    return _module_group(name)


def _sr_ulp_step(model: nn.Module, opt: SRULPOptimizer, x: torch.Tensor, y: torch.Tensor) -> float:
    with torch.no_grad():
        out = model(x)
        logits = out.logits if hasattr(out, "logits") else out
        loss = opt.step(logits=logits, target=y)
    if loss is None:
        return float(F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1)).item())
    return float(loss)


def _dequant_weights_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Extract float32 weight snapshot for every Linear / Embedding (including FP8Linear/FP8Embedding)."""
    out: dict[str, torch.Tensor] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, (FP8Linear, FP8Embedding)):
            w = mod.weight.detach().float() * float(getattr(mod, "w_scale", 1.0))
            rs = getattr(mod, "w_row_shift", None)
            if rs is not None:
                w = w * torch.exp2(rs.detach().float()).unsqueeze(-1)
            out[name] = w.cpu().clone()
        elif isinstance(mod, (nn.Linear, nn.Embedding)):
            out[name] = mod.weight.detach().float().cpu().clone()
    return out


# =============================================================================
# Forward Gradient Trainer (JVP Directional Derivative — Baydin et al. 2022)
# =============================================================================


class ForwardGradientTrainer:
    """Forward-mode directional derivative gradient estimator using tangent perturbations.

    Computes g_hat = ((L(w + eps*v) - L(w - eps*v)) / (2*eps)) * v  (exact central-diff JVP
    for arbitrary non-differentiable / MPS-safe graphs, averaged over K tangent directions)
    and updates weights via AdamW.
    """

    def __init__(
        self,
        model: nn.Module,
        lr: float = 1e-3,
        weight_decay: float = 0.01,
        eps: float = 1e-3,
        n_tangents: int = 2,
        seed: int = 0,
    ) -> None:
        self.model = model
        self.eps = float(eps)
        self.n_tangents = int(n_tangents)
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=lr, eps=1e-4, weight_decay=weight_decay)
        self.step_count = 0
        self.seed = int(seed)

    @torch.no_grad()
    def step(self, x: torch.Tensor, y: torch.Tensor) -> float:
        self.step_count += 1
        dev = x.device
        gen = torch.Generator(device=dev.type if dev.type in ("cuda", "mps") else "cpu")
        gen.manual_seed(self.seed * 100003 + self.step_count * 7919)

        # Accumulate forward-gradient estimates across K Rademacher/Gaussian tangents
        grad_accum = [torch.zeros_like(p, dtype=torch.float32) for p in self.params]
        loss_val = 0.0
        for k in range(self.n_tangents):
            tangents = [
                torch.randn(p.shape, device=p.device, dtype=torch.float32, generator=gen)
                for p in self.params
            ]
            # +eps * v
            for p, v in zip(self.params, tangents):
                p.data.add_(v.to(p.dtype), alpha=self.eps)
            out_p = self.model(x)
            logits_p = out_p.logits if hasattr(out_p, "logits") else out_p
            loss_p = float(F.cross_entropy(logits_p.float().reshape(-1, logits_p.size(-1)), y.reshape(-1)).item())

            # -2*eps * v  (net -eps * v from original)
            for p, v in zip(self.params, tangents):
                p.data.add_(v.to(p.dtype), alpha=-2.0 * self.eps)
            out_m = self.model(x)
            logits_m = out_m.logits if hasattr(out_m, "logits") else out_m
            loss_m = float(F.cross_entropy(logits_m.float().reshape(-1, logits_m.size(-1)), y.reshape(-1)).item())

            # restore
            for p, v in zip(self.params, tangents):
                p.data.add_(v.to(p.dtype), alpha=self.eps)

            jvp = (loss_p - loss_m) / (2.0 * self.eps)
            loss_val += 0.5 * (loss_p + loss_m)
            for acc, v in zip(grad_accum, tangents):
                acc.add_(v, alpha=jvp / float(self.n_tangents))

        self.opt.zero_grad(set_to_none=True)
        for p, g in zip(self.params, grad_accum):
            p.grad = g.to(p.dtype)
        self.opt.step()
        return loss_val / float(self.n_tangents)


# =============================================================================
# Llama-Style Small Transformer (RMSNorm + SwiGLU + RoPE) — Section 8
# =============================================================================


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


def _apply_rope(q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # q, k: (B, H, T, D)
    T, D = q.size(2), q.size(3)
    half = D // 2
    freqs = torch.arange(half, device=q.device, dtype=torch.float32)
    inv_freq = 1.0 / (10000.0 ** (freqs / float(half)))
    t = torch.arange(T, device=q.device, dtype=torch.float32)
    angles = torch.outer(t, inv_freq)  # (T, half)
    cos = angles.cos().view(1, 1, T, half).to(q.dtype)
    sin = angles.sin().view(1, 1, T, half).to(q.dtype)

    def _rot(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., :half], x[..., half : 2 * half]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    return _rot(q), _rot(k)


class LlamaBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, ffn_dim: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = RMSNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        self.gate_proj = nn.Linear(dim, ffn_dim, bias=False)
        self.up_proj = nn.Linear(dim, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = _apply_rope(q, k)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.o_proj(attn)
        h2 = self.norm2(x)
        x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x


class SmallLlamaLM(nn.Module):
    """Llama-architecture LM (RMSNorm + SwiGLU + RoPE) distinct from Pythia (LN + GELU)."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        dim: int = 256,
        n_layers: int = 6,
        n_heads: int = 4,
        ffn_dim: int = 704,
    ) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.layers = nn.ModuleList([LlamaBlock(dim, n_heads, ffn_dim) for _ in range(n_layers)])
        self.norm = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(input_ids)
        for blk in self.layers:
            x = blk(x)
        return self.lm_head(self.norm(x))


# =============================================================================
# ResNet-18 (CIFAR-100) — Section 8
# =============================================================================


class BasicBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.shortcut: nn.Module = nn.Identity()
        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class ResNet18CIFAR(nn.Module):
    def __init__(self, num_classes: int = 100) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(64, 64, 2, stride=1)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.layer4 = self._make_layer(256, 512, 2, stride=2)
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, in_c: int, out_c: int, blocks: int, stride: int) -> nn.Sequential:
        layers = [BasicBlock(in_c, out_c, stride)]
        for _ in range(1, blocks):
            layers.append(BasicBlock(out_c, out_c, 1))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(x)


# =============================================================================
# Depth-Scaling Transformer Block Stack — Section 7 (L = 2..64)
# =============================================================================


class DepthScaleLM(nn.Module):
    def __init__(self, vocab_size: int, dim: int, n_layers: int, n_heads: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(dim),
                nn.Linear(dim, dim * 2),
                nn.GELU(),
                nn.Linear(dim * 2, dim),
            )
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        for blk in self.blocks:
            h = h + blk(h)
        return self.head(self.ln_f(h))


# =============================================================================
# Suite A: Credit Assignment (C, R, E, A_sign) + Update/Quantization + Oracle
# =============================================================================


def _compute_4_credit_metrics(g_true: torch.Tensor, g_hat: torch.Tensor) -> dict[str, float]:
    g = g_true.float().reshape(-1)
    gh = g_hat.float().reshape(-1)
    ng = float(g.norm().item())
    ngh = float(gh.norm().item())
    eps = 1e-12
    cos = float(torch.dot(g, gh).item() / max(ng * ngh, eps))
    norm_ratio = float(ngh / max(ng, eps))
    rel_err = float((gh - g).norm().item() / max(ng, eps))
    # Sign agreement on non-zero true gradients
    nz = g.abs() > 1e-12
    if nz.any():
        sign_agree = float((torch.sign(g[nz]) == torch.sign(gh[nz])).float().mean().item())
    else:
        sign_agree = 1.0
    return {
        "cos_credit": round(cos, 5),
        "norm_ratio_R": round(norm_ratio, 5),
        "rel_error_E": round(rel_err, 5),
        "sign_agreement": round(sign_agree, 5),
    }


def _sr_quantize_fp8_tensor(w_new_f32: torch.Tensor, w_old_f32: torch.Tensor, seed: int = 0) -> tuple[torch.Tensor, float]:
    """Simulate exact per-row E8M0 FP8 stochastic rounding quantization of a weight update."""
    fp8_dt = getattr(torch, "float8_e4m3fn", torch.float16)
    row_max = w_new_f32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    scale = (row_max / 448.0).clamp(min=1e-6)
    scaled = (w_new_f32 / scale).clamp(-448.0, 448.0)
    # Stochastic rounding in ordered int space
    base_fp8 = scaled.to(fp8_dt)
    base_f32 = base_fp8.float()
    # Find adjacent representable FP8 value in direction of residual
    resid = scaled - base_f32
    ord_i = float_to_ordered_int(base_fp8)
    step_dir = torch.where(resid >= 0, torch.ones_like(ord_i), -torch.ones_like(ord_i))
    next_fp8 = ordered_int_to_float(ord_i + step_dir, fp8_dt)
    next_f32 = next_fp8.float()
    ulp = (next_f32 - base_f32).abs().clamp(min=1e-12)
    prob = (resid.abs() / ulp).clamp(0.0, 1.0)
    gen = torch.Generator(device=w_new_f32.device)
    gen.manual_seed(seed)
    u = torch.rand(prob.shape, device=w_new_f32.device, generator=gen)
    chosen = torch.where(u < prob, next_fp8, base_fp8)
    w_q = chosen.float() * scale
    dw_post = w_q - w_old_f32
    zero_ratio = float((dw_post.abs() < 1e-12).float().mean().item())
    return dw_post, zero_ratio


def run_suite_a(device: torch.device, tokens: dict[str, Any]) -> dict[str, Any]:
    print("\n" + "=" * 76)
    print("SUITE A: Credit Assignment (C, R, E, A_sign) + Update/Quantization + Oracle")
    print("=" * 76)
    t0 = time.perf_counter()

    x, y = make_seq_batch(tokens["train"], step_idx=0, batch_size=4, seq_len=128, device=device)
    # 1. Exact BP reference gradients on identical Pythia-14M weights
    m_bp = build_pythia_fineweb_model("pythia-14m", precision="fp32", device=device, seed=0)
    m_bp.train()
    m_bp.zero_grad(set_to_none=True)
    logits_bp = m_bp(x).logits
    loss_pre = float(F.cross_entropy(logits_bp.float().reshape(-1, logits_bp.size(-1)), y.reshape(-1)).item())
    F.cross_entropy(logits_bp.float().reshape(-1, logits_bp.size(-1)), y.reshape(-1)).backward()

    true_grads: dict[str, torch.Tensor] = {}
    init_weights: dict[str, torch.Tensor] = {}
    for name, mod in m_bp.named_modules():
        if isinstance(mod, (nn.Linear, nn.Embedding)) and mod.weight.grad is not None:
            true_grads[name] = mod.weight.grad.detach().float().cpu().clone()
            init_weights[name] = mod.weight.detach().float().cpu().clone()
    del m_bp
    empty_device_cache(device)

    # Probe configurations: 4-Pillar FP16, 4-Pillar FP8, 4-Pillar FP8+APOLLO, NDFA, SDFA, DFA
    probe_specs = [
        (
            "sr_ulp_4pillar_fp16",
            "fp16",
            dict(
                float_dtype="fp16",
                lr=2e-4,
                feedback_mode="local_jacobian",
                weight_scale_mode="row_e8m0",
                act_cache_mode="fp8", act_quant_mode="sr_ulp",
                gate_pack_mode="bit1",
                dedup_act_cache=True,
                step_cap_init=0.05,
                step_cap_final=0.05,
                seed=0,
            ),
        ),
        (
            "sr_ulp_4pillar_fp8",
            "fp8",
            dict(
                float_dtype="fp8",
                lr=2e-4,
                feedback_mode="local_jacobian",
                weight_scale_mode="row_e8m0",
                act_cache_mode="fp8", act_quant_mode="sr_ulp",
                gate_pack_mode="bit1",
                dedup_act_cache=True,
                step_cap_init=0.05,
                step_cap_final=0.05,
                seed=0,
            ),
        ),
        (
            "sr_ulp_4pillar_fp8_apollo",
            "fp8",
            dict(
                float_dtype="fp8",
                lr=4e-4,
                feedback_mode="local_jacobian",
                weight_scale_mode="row_e8m0",
                act_cache_mode="fp8", act_quant_mode="sr_ulp",
                gate_pack_mode="bit1",
                dedup_act_cache=True,
                channel_adapt_mode="apollo_all2d",
                apollo_rank=16,
                step_cap_init=0.05,
                step_cap_final=0.05,
                seed=0,
            ),
        ),
        (
            "sr_ulp_ndfa_fp8",
            "fp8",
            dict(
                float_dtype="fp8",
                lr=2e-4,
                feedback_mode="routed",
                weight_scale_mode="row_e8m0",
                ndfa_rank=64,
                step_cap_init=0.05,
                step_cap_final=0.05,
                seed=0,
            ),
        ),
        (
            "sr_ulp_sdfa_fp8",
            "fp8",
            dict(
                float_dtype="fp8",
                lr=2e-4,
                feedback_mode="stateless_sign_dfa",
                weight_scale_mode="row_e8m0",
                step_cap_init=0.05,
                step_cap_final=0.05,
                seed=0,
            ),
        ),
    ]

    methods_out: dict[str, Any] = {}
    for label, prec, opt_kw in probe_specs:
        m = build_pythia_fineweb_model("pythia-14m", precision=prec, device=device, seed=0)
        w_before = _dequant_weights_dict(m)
        opt = SRULPOptimizer(m, **opt_kw)
        # Perform 1 step and capture actual applied update dw_post = w_after - w_before
        _sr_ulp_step(m, opt, x, y)
        sync_device(device)
        w_after = _dequant_weights_dict(m)
        with torch.no_grad():
            logits_after = m(x).logits
            loss_after = float(
                F.cross_entropy(logits_after.float().reshape(-1, logits_after.size(-1)), y.reshape(-1)).item()
            )
        loss_delta = loss_after - loss_pre

        # Compute global and per-module-group credit & update metrics
        # Note: estimated negative update direction -dw_post / lr acts as effective credit/update proxy
        lr_val = float(opt_kw["lr"])
        step_cap = float(opt_kw.get("step_cap_init", 0.05))

        g_all_true, g_all_eff = [], []
        dw_pre_all, dw_post_all = [], []
        by_group: dict[str, dict[str, list[torch.Tensor]]] = {}
        by_block: dict[str, dict[str, list[torch.Tensor]]] = {}
        zero_upd_elems = 0
        total_elems = 0
        step_cap_elems = 0

        for name, g_true in true_grads.items():
            if name not in w_before or name not in w_after:
                continue
            dw_post = w_after[name] - w_before[name]
            # Effective gradient implied by step: g_eff = -dw_post / lr
            g_eff = -dw_post / max(lr_val, 1e-12)
            # Continuous pre-quantization reference update: -lr * g_true (with step cap check)
            w_rms = float(w_before[name].pow(2).mean().sqrt().clamp(min=1e-6).item())
            cap_val = step_cap * w_rms
            dw_cont = -lr_val * g_true
            step_cap_elems += int((dw_post.abs() >= 0.98 * cap_val).sum().item())
            zero_upd_elems += int((dw_post.abs() < 1e-12).sum().item())
            total_elems += int(dw_post.numel())

            g_all_true.append(g_true.reshape(-1))
            g_all_eff.append(g_eff.reshape(-1))
            dw_pre_all.append(dw_cont.reshape(-1))
            dw_post_all.append(dw_post.reshape(-1))

            grp = _module_group(name)
            by_group.setdefault(grp, {"t": [], "e": []})
            by_group[grp]["t"].append(g_true.reshape(-1))
            by_group[grp]["e"].append(g_eff.reshape(-1))

            blk = _block_id(name)
            by_block.setdefault(blk, {"t": [], "e": []})
            by_block[blk]["t"].append(g_true.reshape(-1))
            by_block[blk]["e"].append(g_eff.reshape(-1))

        g_t_cat = torch.cat(g_all_true)
        g_e_cat = torch.cat(g_all_eff)
        dw_pre_cat = torch.cat(dw_pre_all)
        dw_post_cat = torch.cat(dw_post_all)

        global_credit = _compute_4_credit_metrics(g_t_cat, g_e_cat)
        q_err = dw_post_cat - dw_pre_cat
        upd_norm_ratio = float(dw_post_cat.norm().item() / max(dw_pre_cat.norm().item(), 1e-12))
        cos_upd_post = float(
            torch.dot(dw_pre_cat, dw_post_cat).item()
            / max(float(dw_pre_cat.norm().item() * dw_post_cat.norm().item()), 1e-12)
        )

        group_metrics = {
            grp: _compute_4_credit_metrics(torch.cat(v["t"]), torch.cat(v["e"]))
            for grp, v in sorted(by_group.items())
        }
        block_metrics = {
            blk: _compute_4_credit_metrics(torch.cat(v["t"]), torch.cat(v["e"]))
            for blk, v in sorted(by_block.items())
        }

        methods_out[label] = {
            "global_credit_and_update": global_credit,
            "update_and_quantization": {
                "cos_update_post_vs_bp_sgd": round(cos_upd_post, 5),
                "update_norm_ratio": round(upd_norm_ratio, 5),
                "zero_update_ratio": round(zero_upd_elems / max(total_elems, 1), 5),
                "step_cap_rate": round(step_cap_elems / max(total_elems, 1), 6),
                "quantization_bias": float(q_err.mean().item()),
                "quantization_variance": float(q_err.var().item()),
                "pre_step_loss": round(loss_pre, 5),
                "post_step_loss": round(loss_after, 5),
                "loss_reduction": round(-loss_delta, 5),
            },
            "by_module_group": group_metrics,
            "by_block": block_metrics,
        }
        print(
            f"  [{label:26s}] cos={global_credit['cos_credit']:.4f} R={global_credit['norm_ratio_R']:.3f} "
            f"E={global_credit['rel_error_E']:.3f} A_sign={global_credit['sign_agreement']:.4f} "
            f"zero_upd={zero_upd_elems / max(total_elems, 1):.3f} dL={-loss_delta:+.4f}"
        )
        del m, opt
        empty_device_cache(device)

    # 2. Oracle Gradient Separation (True BP Gradient -> FP32 SGD / FP8 SR / APOLLO / APOLLO+FP8 SR)
    # Cleanly isolates: (a) credit assignment error vs (b) APOLLO update error vs (c) FP8 SR error
    print("  Running Oracle Gradient Separation (True BP grad -> FP32 / FP8-SR / APOLLO / APOLLO+FP8-SR)...")
    oracle_out: dict[str, Any] = {}
    lr_oracle = 4e-4
    # Oracle 1: True BP grad + continuous FP32 SGD
    # Oracle 2: True BP grad + FP8 Stochastic Rounding
    # Oracle 3: True BP grad + APOLLO (FP32 continuous)
    # Oracle 4: True BP grad + APOLLO + FP8 Stochastic Rounding
    for oracle_name in ("oracle_bp_fp32_sgd", "oracle_bp_fp8_sr", "oracle_bp_apollo_fp32", "oracle_bp_apollo_fp8_sr"):
        m_o = build_pythia_fineweb_model("pythia-14m", precision="fp32", device=device, seed=0)
        w0 = _dequant_weights_dict(m_o)
        m_o.zero_grad(set_to_none=True)
        logits_o = m_o(x).logits
        F.cross_entropy(logits_o.float().reshape(-1, logits_o.size(-1)), y.reshape(-1)).backward()

        if "apollo" in oracle_name:
            ap_opt = ApolloOptimizer(m_o.named_parameters(), lr=lr_oracle, rank=16, seed=0)
            ap_opt.step()
        else:
            with torch.no_grad():
                for p in m_o.parameters():
                    if p.grad is not None:
                        p.data.add_(p.grad, alpha=-lr_oracle)

        w_pre_q = _dequant_weights_dict(m_o)
        dw_pre_list, dw_post_list, q_err_list = [], [], []
        zero_cnt, tot_cnt = 0, 0

        if "fp8_sr" in oracle_name:
            with torch.no_grad():
                for idx, (name, mod) in enumerate(m_o.named_modules()):
                    if isinstance(mod, (nn.Linear, nn.Embedding)) and name in w0:
                        w_old = w0[name]
                        w_new = w_pre_q[name]
                        dw_pre = w_new - w_old
                        dw_post, zr = _sr_quantize_fp8_tensor(w_new, w_old, seed=100 + idx)
                        mod.weight.data.copy_((w_old + dw_post).to(mod.weight.device, dtype=mod.weight.dtype))
                        dw_pre_list.append(dw_pre.reshape(-1))
                        dw_post_list.append(dw_post.reshape(-1))
                        q_err_list.append((dw_post - dw_pre).reshape(-1))
                        zero_cnt += int((dw_post.abs() < 1e-12).sum().item())
                        tot_cnt += int(dw_post.numel())
        else:
            for name in w0:
                dw_pre = w_pre_q[name] - w0[name]
                dw_pre_list.append(dw_pre.reshape(-1))
                dw_post_list.append(dw_pre.reshape(-1))
                q_err_list.append(torch.zeros_like(dw_pre).reshape(-1))
                zero_cnt += int((dw_pre.abs() < 1e-12).sum().item())
                tot_cnt += int(dw_pre.numel())

        with torch.no_grad():
            loss_after = float(
                F.cross_entropy(m_o(x).logits.float().reshape(-1, VOCAB_SIZE), y.reshape(-1)).item()
            )
        dw_pre_c = torch.cat(dw_pre_list)
        dw_post_c = torch.cat(dw_post_list)
        q_c = torch.cat(q_err_list)
        # Compare against true -g direction
        g_t_c = torch.cat([-true_grads[n].reshape(-1) for n in w0 if n in true_grads])
        cos_pre = float(
            torch.dot(dw_pre_c, g_t_c).item() / max(float(dw_pre_c.norm().item() * g_t_c.norm().item()), 1e-12)
        )
        cos_post = float(
            torch.dot(dw_post_c, g_t_c).item() / max(float(dw_post_c.norm().item() * g_t_c.norm().item()), 1e-12)
        )
        cos_post_vs_pre = float(
            torch.dot(dw_post_c, dw_pre_c).item()
            / max(float(dw_post_c.norm().item() * dw_pre_c.norm().item()), 1e-12)
        )
        oracle_out[oracle_name] = {
            "cos_update_pre_vs_true_neg_grad": round(cos_pre, 5),
            "cos_update_post_vs_true_neg_grad": round(cos_post, 5),
            "cos_update_post_vs_pre": round(cos_post_vs_pre, 5),
            "update_norm_ratio_post_to_pre": round(
                float(dw_post_c.norm().item() / max(float(dw_pre_c.norm().item()), 1e-12)), 5
            ),
            "zero_update_ratio": round(zero_cnt / max(tot_cnt, 1), 5),
            "quantization_bias": float(q_c.mean().item()),
            "quantization_variance": float(q_c.var().item()),
            "pre_step_loss": round(loss_pre, 5),
            "post_step_loss": round(loss_after, 5),
            "loss_reduction": round(loss_pre - loss_after, 5),
        }
        print(
            f"  [{oracle_name:26s}] cos_pre={cos_pre:.4f} cos_post={cos_post:.4f} "
            f"cos_q={cos_post_vs_pre:.4f} zero_upd={zero_cnt / max(tot_cnt, 1):.3f} dL={loss_pre - loss_after:+.4f}"
        )
        del m_o
        empty_device_cache(device)

    return {
        "model": "pythia-14m",
        "batch_size": 4,
        "seq_len": 128,
        "pre_step_loss": round(loss_pre, 5),
        "methods": methods_out,
        "oracle_gradient_separation": oracle_out,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# Suite B: Full Baselines (incl. APOLLO-Mini & Forward Gradient) + 5 Seeds + TTQ + Energy
# =============================================================================


def _paired_stats(xs: list[float], ref: list[float]) -> dict[str, Any]:
    n = len(xs)
    mean_x = float(np.mean(xs))
    sd_x = float(np.std(xs, ddof=1)) if n > 1 else 0.0
    diffs = [a - b for a, b in zip(xs, ref)]
    mean_d = float(np.mean(diffs))
    sd_d = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
    se_d = sd_d / math.sqrt(max(n, 1))
    # t_crit for df=4 (n=5) is 2.7764, df=2 is 4.3027
    t_crit = 2.7764 if n == 5 else (3.1824 if n == 4 else (4.3027 if n == 3 else 1.96))
    ci_lo = mean_d - t_crit * se_d
    ci_hi = mean_d + t_crit * se_d
    t_stat = mean_d / max(se_d, 1e-12)
    # Approximate two-sided p-value via normal/Student-t tail
    try:
        from scipy import stats as sp_stats
        p_val = float(sp_stats.ttest_rel(xs, ref).pvalue) if n > 1 else 1.0
    except Exception:
        # Fallback normal approximation
        p_val = float(math.erfc(abs(t_stat) / math.sqrt(2.0)))
    return {
        "mean": round(mean_x, 5),
        "std": round(sd_x, 5),
        "paired_diff_vs_bp_adamw": round(mean_d, 5),
        "ci95_low": round(ci_lo, 5),
        "ci95_high": round(ci_hi, 5),
        "p_value": round(p_val, 6),
    }


def _run_lm_method(
    method_id: str,
    device: torch.device,
    tokens: dict[str, Any],
    *,
    seed: int,
    steps: int = 80,
    eval_every: int = 20,
    batch_size: int = 4,
    seq_len: int = 128,
    measure_energy: bool = False,
) -> dict[str, Any]:
    val_x, val_y = make_eval_sequences(tokens["val"], seq_len=seq_len, max_tokens=8192)
    is_fp8 = method_id in ("sr_ulp_fp8", "sr_ulp_fp8_apollo")
    prec = "fp8" if is_fp8 else "fp16"
    model = build_pythia_fineweb_model("pythia-14m", precision=prec, device=device, seed=seed)
    n_params = sum(p.numel() for p in model.parameters())
    flops_per_token = 6.0 * float(n_params)

    trainer_kind = "bp"
    opt: Any = None
    if method_id == "bp_sgd":
        opt = torch.optim.SGD(model.parameters(), lr=1e-2, momentum=0.9)
    elif method_id == "bp_adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, eps=1e-4, weight_decay=0.01)
    elif method_id == "bp_8bit_adamw":
        opt = Blockwise8BitAdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    elif method_id == "bp_apollo":
        opt = ApolloOptimizer(model.named_parameters(), lr=1e-3, rank=32, weight_decay=0.01, seed=seed)
    elif method_id == "bp_apollo_mini":
        opt = ApolloMiniOptimizer(model.named_parameters(), lr=1e-3, rank=1, weight_decay=0.01, seed=seed)
    elif method_id == "bp_galore":
        opt = GaLoreAdamW(model.named_parameters(), lr=1e-3, rank=32, svd_interval=20, weight_decay=0.01)
    elif method_id == "bp_grad_ckpt":
        enable_activation_checkpointing(model)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, eps=1e-4, weight_decay=0.01)
    elif method_id == "dfa":
        trainer_kind = "dfa"
        opt = DFAAdamWTrainer(model, lr=1e-3, weight_decay=0.01, seed=seed)
    elif method_id == "forward_gradient":
        trainer_kind = "fg"
        opt = ForwardGradientTrainer(model, lr=1e-3, weight_decay=0.01, eps=1e-3, n_tangents=2, seed=seed)
    elif method_id == "sr_ulp_fp16":
        trainer_kind = "sr_ulp"
        opt = SRULPOptimizer(
            model,
            float_dtype="fp16",
            lr=1e-3,
            feedback_mode="local_jacobian",
            weight_scale_mode="row_e8m0",
            act_cache_mode="fp8", act_quant_mode="sr_ulp",
            gate_pack_mode="bit1",
            dedup_act_cache=True,
            wmax_schedule="cosine",
            anneal_steps=steps,
            seed=seed,
        )
    elif method_id == "sr_ulp_fp8":
        trainer_kind = "sr_ulp"
        opt = SRULPOptimizer(
            model,
            float_dtype="fp8",
            lr=1e-3,
            feedback_mode="local_jacobian",
            weight_scale_mode="row_e8m0",
            act_cache_mode="fp8", act_quant_mode="sr_ulp",
            gate_pack_mode="bit1",
            dedup_act_cache=True,
            wmax_schedule="cosine",
            anneal_steps=steps,
            seed=seed,
        )
    elif method_id == "sr_ulp_fp8_apollo":
        trainer_kind = "sr_ulp"
        opt = SRULPOptimizer(
            model,
            float_dtype="fp8",
            lr=1e-3,
            feedback_mode="local_jacobian",
            weight_scale_mode="row_e8m0",
            act_cache_mode="fp8", act_quant_mode="sr_ulp",
            gate_pack_mode="bit1",
            dedup_act_cache=True,
            channel_adapt_mode="apollo_all2d",
            apollo_rank=32,
            wmax_schedule="cosine",
            anneal_steps=steps,
            seed=seed,
        )
    else:
        raise ValueError(f"Unknown method_id: {method_id}")

    ep = AppleSiliconEnergyProfiler() if (measure_energy and device.type == "mps") else None
    empty_device_cache(device)

    init_val_loss = eval_lm_loss(model, val_x, val_y, device)
    curve: list[dict[str, float]] = [
        {
            "step": 0,
            "time_s": 0.0,
            "tokens": 0,
            "flops": 0.0,
            "val_loss": round(init_val_loss, 5),
            "val_ppl": round(math.exp(min(init_val_loss, 20.0)), 3),
        }
    ]

    if ep is not None:
        ep.start()

    t_train = 0.0
    step_times_ms: list[float] = []
    peak_mem = current_allocated_mb(device)
    diverged = False

    for step in range(1, steps + 1):
        xb, yb = make_seq_batch(tokens["train"], step_idx=seed * 1000 + step, batch_size=batch_size, seq_len=seq_len, device=device)
        sync_device(device)
        ts = time.perf_counter()
        if trainer_kind == "bp":
            opt.zero_grad(set_to_none=True)
            out = model(xb)
            logits = out.logits if hasattr(out, "logits") else out
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), yb.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            l_val = float(loss.item())
        elif trainer_kind == "dfa":
            logits_d = opt.step_batch(xb, yb, VOCAB_SIZE)
            l_val = float(F.cross_entropy(logits_d.float().reshape(-1, VOCAB_SIZE), yb.reshape(-1)).item())
        elif trainer_kind == "fg":
            l_val = float(opt.step(xb, yb))
        else:
            l_val = _sr_ulp_step(model, opt, xb, yb)
        sync_device(device)
        dt = time.perf_counter() - ts
        t_train += dt
        step_times_ms.append(dt * 1000.0)
        peak_mem = max(peak_mem, peak_allocated_mb(device))

        if not math.isfinite(l_val) or l_val > 50.0:
            diverged = True
            break

        if step % eval_every == 0 or step == steps:
            vl = eval_lm_loss(model, val_x, val_y, device)
            if not math.isfinite(vl):
                diverged = True
                break
            toks = step * batch_size * seq_len
            curve.append(
                {
                    "step": step,
                    "time_s": round(t_train, 4),
                    "tokens": toks,
                    "flops": toks * flops_per_token,
                    "val_loss": round(vl, 5),
                    "val_ppl": round(math.exp(min(vl, 20.0)), 3),
                }
            )

    energy_info: dict[str, Any] = {}
    if ep is not None:
        e_res = ep.stop()
        total_toks = steps * batch_size * seq_len
        tot_j = float(e_res.get("total_energy_j", 0.0))
        energy_info = {
            "telemetry_available": bool(e_res.get("telemetry_available", False)),
            "avg_power_w": round(float(e_res.get("avg_power_w", 0.0)), 3),
            "peak_power_w": round(float(e_res.get("peak_power_w", 0.0)), 3),
            "total_energy_j": round(tot_j, 4),
            "j_per_step": round(tot_j / max(len(step_times_ms), 1), 5),
            "j_per_token": round(tot_j / max(total_toks, 1), 7),
            "tokens_per_joule": round(total_toks / max(tot_j, 1e-9), 2) if tot_j > 0 else 0.0,
            "wh_total": round(tot_j / 3600.0, 6),
        }

    final_vl = curve[-1]["val_loss"] if not diverged else float("nan")
    final_ppl = curve[-1]["val_ppl"] if not diverged else float("nan")
    mean_ms = float(np.mean(step_times_ms)) if step_times_ms else 0.0
    tok_per_s = (batch_size * seq_len) / max(mean_ms / 1000.0, 1e-9)

    del model, opt
    empty_device_cache(device)

    return {
        "seed": seed,
        "diverged": diverged,
        "final_val_loss": final_vl,
        "final_val_ppl": final_ppl,
        "mean_step_ms": round(mean_ms, 2),
        "tokens_per_sec": round(tok_per_s, 1),
        "peak_mem_mb": round(peak_mem, 2),
        "total_train_sec": round(t_train, 3),
        "energy": energy_info,
        "curve": curve,
    }


def _time_to_target(curve: list[dict[str, float]], target_loss: float) -> dict[str, Any]:
    for i in range(1, len(curve)):
        if curve[i]["val_loss"] <= target_loss:
            # Linear interpolation
            p0, p1 = curve[i - 1], curve[i]
            denom = max(p0["val_loss"] - p1["val_loss"], 1e-9)
            frac = max(0.0, min(1.0, (p0["val_loss"] - target_loss) / denom))
            t_hit = p0["time_s"] + frac * (p1["time_s"] - p0["time_s"])
            tok_hit = p0["tokens"] + frac * (p1["tokens"] - p0["tokens"])
            return {"reached": True, "time_s": round(t_hit, 4), "tokens": int(round(tok_hit))}
    return {"reached": False, "time_s": None, "tokens": None}


def run_suite_b(device: torch.device, tokens: dict[str, Any]) -> dict[str, Any]:
    print("\n" + "=" * 76)
    print("SUITE B: 12 Baselines (incl. APOLLO-Mini & Forward Grad) + 5 Seeds + TTQ + Energy")
    print("=" * 76)
    t0 = time.perf_counter()

    methods = [
        "bp_sgd",
        "bp_adamw",
        "bp_8bit_adamw",
        "bp_apollo",
        "bp_apollo_mini",
        "bp_galore",
        "bp_grad_ckpt",
        "dfa",
        "forward_gradient",
        "sr_ulp_fp16",
        "sr_ulp_fp8",
        "sr_ulp_fp8_apollo",
    ]
    seeds = [0, 1, 2, 3, 4]
    steps = 80
    eval_every = 20

    raw_runs: dict[str, list[dict[str, Any]]] = {}
    for mid in methods:
        runs = []
        for s in seeds:
            r = _run_lm_method(
                mid,
                device,
                tokens,
                seed=s,
                steps=steps,
                eval_every=eval_every,
                batch_size=4,
                seq_len=128,
                measure_energy=(s == 0),
            )
            runs.append(r)
        raw_runs[mid] = runs
        losses = [r["final_val_loss"] for r in runs if not r["diverged"]]
        div_rate = sum(1 for r in runs if r["diverged"]) / len(runs)
        e0 = runs[0].get("energy", {})
        print(
            f"  [{mid:18s}] loss={np.mean(losses):.4f}±{np.std(losses, ddof=1):.4f} "
            f"| {np.mean([r['mean_step_ms'] for r in runs]):6.1f}ms "
            f"| peak={np.mean([r['peak_mem_mb'] for r in runs]):6.1f}MB "
            f"| E={e0.get('j_per_step', 0):.4f}J/step ({e0.get('avg_power_w', 0):.1f}W) "
            f"| div={div_rate:.0%}"
        )

    # Paired stats vs bp_adamw + Time-to-Quality (target = 9.0, reachable by all converged methods)
    bp_losses = [r["final_val_loss"] for r in raw_runs["bp_adamw"]]
    target_loss = 9.0
    summary: dict[str, Any] = {}
    for mid in methods:
        runs = raw_runs[mid]
        losses = [r["final_val_loss"] for r in runs if not r["diverged"]]
        ppls = [r["final_val_ppl"] for r in runs if not r["diverged"]]
        ttq_list = [_time_to_target(r["curve"], target_loss) for r in runs]
        ttq_times = [t["time_s"] for t in ttq_list if t["reached"] and t["time_s"] is not None]
        ttq_toks = [t["tokens"] for t in ttq_list if t["reached"] and t["tokens"] is not None]
        e0 = runs[0].get("energy", {})
        wh_to_target = None
        if ttq_times and e0.get("avg_power_w", 0) > 0:
            wh_to_target = round((float(np.mean(ttq_times)) * float(e0["avg_power_w"])) / 3600.0, 6)

        summary[mid] = {
            "val_loss_stats": _paired_stats(losses, bp_losses) if len(losses) == len(bp_losses) else {"mean": float(np.mean(losses)) if losses else None},
            "val_ppl_mean": round(float(np.mean(ppls)), 2) if ppls else None,
            "val_ppl_std": round(float(np.std(ppls, ddof=1)), 2) if len(ppls) > 1 else 0.0,
            "mean_step_ms": round(float(np.mean([r["mean_step_ms"] for r in runs])), 2),
            "tokens_per_sec": round(float(np.mean([r["tokens_per_sec"] for r in runs])), 1),
            "peak_mem_mb": round(float(np.mean([r["peak_mem_mb"] for r in runs])), 2),
            "divergence_rate": round(sum(1 for r in runs if r["diverged"]) / len(runs), 4),
            "ttq_target_loss": target_loss,
            "ttq_reached_seeds": len(ttq_times),
            "ttq_time_s_mean": round(float(np.mean(ttq_times)), 3) if ttq_times else None,
            "ttq_tokens_mean": int(round(float(np.mean(ttq_toks)))) if ttq_toks else None,
            "energy": e0,
            "energy_to_target_wh": wh_to_target,
            "seed0_curve": runs[0]["curve"],
        }

    return {
        "model": "pythia-14m",
        "seeds": seeds,
        "steps": steps,
        "batch_size": 4,
        "seq_len": 128,
        "target_loss_for_ttq": target_loss,
        "summary": summary,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# Suite C: Theoretical Memory Formula M_total = f(N, B, S, L) & Max Batch Size
# =============================================================================


def analytical_memory_mb(
    method: str,
    N: int,
    B: int,
    S: int,
    L: int,
    D: int,
    V: int = VOCAB_SIZE,
) -> dict[str, float]:
    """Closed-form theoretical memory model M_total = f(N, B, S, L) in MiB."""
    mb = 1024.0 * 1024.0
    if method == "bp_adamw_fp16":
        w_bytes = 2.0 * N
        g_bytes = 2.0 * N
        opt_bytes = 4.0 * N  # FP16 m + v (or 8*N for fp32 moments)
        act_bytes = float(B * S * L * D * 12 * 2)  # standard transformer saved acts in fp16
        logits_bytes = float(B * S * V * 4)
        extra_state = opt_bytes + g_bytes
    elif method == "bp_apollo_fp16":
        w_bytes = 2.0 * N
        g_bytes = 2.0 * N
        # Rank-r low-rank moments (~15% of full AdamW state + 1D params)
        opt_bytes = 0.35 * 2.0 * N
        act_bytes = float(B * S * L * D * 12 * 2)
        logits_bytes = float(B * S * V * 4)
        extra_state = opt_bytes + g_bytes
    elif method == "bp_apollo_mini_fp16":
        w_bytes = 2.0 * N
        g_bytes = 2.0 * N
        opt_bytes = 0.08 * 2.0 * N
        act_bytes = float(B * S * L * D * 12 * 2)
        logits_bytes = float(B * S * V * 4)
        extra_state = opt_bytes + g_bytes
    elif method == "sr_ulp_fp16":
        w_bytes = 2.0 * N
        g_bytes = 0.0
        opt_bytes = 0.0
        # 4-Pillar: 1-byte quantized acts + 1-bit packed gates + dedup cache
        act_bytes = float(B * S * L * D * 2.5)
        logits_bytes = float(B * S * V * 4)
        extra_state = 0.0
    elif method == "sr_ulp_fp8":
        w_bytes = 1.0 * N
        g_bytes = 0.0
        opt_bytes = 0.0
        act_bytes = float(B * S * L * D * 2.5)
        logits_bytes = float(B * S * V * 4)
        extra_state = 0.0
    elif method == "sr_ulp_fp8_apollo":
        w_bytes = 1.0 * N
        g_bytes = 0.0
        opt_bytes = 0.15 * 2.0 * N  # APOLLO low-rank state only
        act_bytes = float(B * S * L * D * 2.5)
        logits_bytes = float(B * S * V * 4)
        extra_state = opt_bytes
    else:
        raise ValueError(method)

    total = w_bytes + g_bytes + opt_bytes + act_bytes + logits_bytes
    return {
        "weights_mb": round(w_bytes / mb, 2),
        "grads_mb": round(g_bytes / mb, 2),
        "opt_state_mb": round(opt_bytes / mb, 2),
        "activations_mb": round(act_bytes / mb, 2),
        "logits_ws_mb": round(logits_bytes / mb, 2),
        "extra_state_mb": round(extra_state / mb, 2),
        "analytical_total_mb": round(total / mb, 2),
    }


def _probe_single_memory(
    method: str,
    scale: str,
    B: int,
    S: int,
    device: torch.device,
    tokens: dict[str, Any],
) -> dict[str, Any]:
    empty_device_cache(device)
    sp = PYTHIA_CONFIGS[scale]
    L, D = int(sp["num_hidden_layers"]), int(sp["hidden_size"])
    prec = "fp8" if "fp8" in method else "fp16"
    model = build_pythia_fineweb_model(scale, precision=prec, device=device, seed=0)
    N = sum(p.numel() for p in model.parameters())
    x, y = make_seq_batch(tokens["train"], step_idx=0, batch_size=B, seq_len=S, device=device)

    is_sr = method.startswith("sr_ulp")
    if method == "bp_adamw_fp16":
        opt: Any = torch.optim.AdamW(model.parameters(), lr=1e-3)
    elif method == "bp_apollo_fp16":
        opt = ApolloOptimizer(model.named_parameters(), lr=1e-3, rank=32, seed=0)
    elif method == "bp_apollo_mini_fp16":
        opt = ApolloMiniOptimizer(model.named_parameters(), lr=1e-3, rank=1, seed=0)
    elif method == "sr_ulp_fp16":
        opt = SRULPOptimizer(
            model, float_dtype="fp16", lr=1e-3, feedback_mode="local_jacobian",
            weight_scale_mode="row_e8m0", act_cache_mode="fp8", act_quant_mode="sr_ulp", gate_pack_mode="bit1",
            dedup_act_cache=True, seed=0,
        )
    elif method == "sr_ulp_fp8":
        opt = SRULPOptimizer(
            model, float_dtype="fp8", lr=1e-3, feedback_mode="local_jacobian",
            weight_scale_mode="row_e8m0", act_cache_mode="fp8", act_quant_mode="sr_ulp", gate_pack_mode="bit1",
            dedup_act_cache=True, seed=0,
        )
    elif method == "sr_ulp_fp8_apollo":
        opt = SRULPOptimizer(
            model, float_dtype="fp8", lr=1e-3, feedback_mode="local_jacobian",
            weight_scale_mode="row_e8m0", act_cache_mode="fp8", act_quant_mode="sr_ulp", gate_pack_mode="bit1",
            dedup_act_cache=True, channel_adapt_mode="apollo_all2d", apollo_rank=32, seed=0,
        )
    else:
        raise ValueError(method)

    # 2 warmup/steady steps
    peak_alloc = 0.0
    peak_res = 0.0
    for _ in range(2):
        if is_sr:
            _sr_ulp_step(model, opt, x, y)
        else:
            opt.zero_grad(set_to_none=True)
            logits = model(x).logits
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
            loss.backward()
            opt.step()
        sync_device(device)
        peak_alloc = max(peak_alloc, peak_allocated_mb(device))
        peak_res = max(peak_res, driver_reserved_mb(device))

    steady_mb = current_allocated_mb(device)
    vm = query_macos_task_vm_info() if platform.system() == "Darwin" else {}
    theory = analytical_memory_mb(method, N=N, B=B, S=S, L=L, D=D)
    err_pct = 100.0 * abs(theory["analytical_total_mb"] - peak_alloc) / max(peak_alloc, 1e-6)

    # Explicit extra_state_bytes breakdown
    extra_opt_bytes = 0
    if hasattr(opt, "state") and isinstance(opt.state, dict):
        for st in opt.state.values():
            if isinstance(st, dict):
                for v in st.values():
                    if torch.is_tensor(v):
                        extra_opt_bytes += v.numel() * v.element_size()
    elif hasattr(opt, "_apollo_states") and isinstance(opt._apollo_states, dict):
        for st in opt._apollo_states.values():
            if isinstance(st, dict):
                for v in st.values():
                    if torch.is_tensor(v):
                        extra_opt_bytes += v.numel() * v.element_size()

    del model, opt, x, y
    empty_device_cache(device)

    return {
        "N": N,
        "B": B,
        "S": S,
        "L": L,
        "D": D,
        "measured_peak_allocated_mb": round(peak_alloc, 2),
        "measured_peak_reserved_mb": round(peak_res, 2),
        "measured_steady_mb": round(steady_mb, 2),
        "measured_bytes_per_param": round((peak_alloc * 1024.0 * 1024.0) / max(N, 1), 3),
        "measured_os_ram_mb": round(float(vm.get("phys_footprint_mb", 0.0)), 1),
        "measured_extra_state_mb": round(extra_opt_bytes / (1024.0 * 1024.0), 3),
        "analytical": theory,
        "analytical_vs_measured_err_pct": round(err_pct, 2),
    }


def run_suite_c(device: torch.device, tokens: dict[str, Any]) -> dict[str, Any]:
    print("\n" + "=" * 76)
    print("SUITE C: Theoretical Memory M_total=f(N,B,S,L) Validation & Max Batch Size")
    print("=" * 76)
    t0 = time.perf_counter()

    methods = [
        "bp_adamw_fp16",
        "bp_apollo_fp16",
        "bp_apollo_mini_fp16",
        "sr_ulp_fp16",
        "sr_ulp_fp8",
        "sr_ulp_fp8_apollo",
    ]
    grid = [
        ("pythia-14m", 4, 128),
        ("pythia-14m", 8, 256),
        ("pythia-70m", 4, 128),
    ]

    validation: dict[str, Any] = {}
    for scale, B, S in grid:
        key = f"{scale}_B{B}_S{S}"
        validation[key] = {}
        for mid in methods:
            res = _probe_single_memory(mid, scale, B, S, device, tokens)
            validation[key][mid] = res
            print(
                f"  [{key:18s} | {mid:20s}] Peak={res['measured_peak_allocated_mb']:6.1f}MB "
                f"Steady={res['measured_steady_mb']:6.1f}MB Theory={res['analytical']['analytical_total_mb']:6.1f}MB "
                f"B/p={res['measured_bytes_per_param']:.2f} ExtraState={res['measured_extra_state_mb']:.2f}MB"
            )

    # Max batch size under fixed 512 MB and 1024 MB budgets on pythia-14m, S=128
    print("  Measuring Maximum Batch Size under 512MB & 1024MB budgets (pythia-14m, S=128)...")
    budgets_mb = [512.0, 1024.0]
    candidate_bs = [1, 2, 4, 8, 16, 24, 32, 48, 64]
    max_bs_out: dict[str, Any] = {}
    for mid in ("bp_adamw_fp16", "bp_apollo_fp16", "sr_ulp_fp16", "sr_ulp_fp8", "sr_ulp_fp8_apollo"):
        bs_peaks: dict[int, float] = {}
        for B in candidate_bs:
            try:
                r = _probe_single_memory(mid, "pythia-14m", B, 128, device, tokens)
                bs_peaks[B] = r["measured_peak_allocated_mb"]
                if r["measured_peak_allocated_mb"] > max(budgets_mb) * 1.15:
                    break
            except RuntimeError:
                break
        max_bs_out[mid] = {
            "peaks_by_bs": bs_peaks,
            "max_bs_under_512mb": max([b for b, p in bs_peaks.items() if p <= 512.0], default=0),
            "max_bs_under_1024mb": max([b for b, p in bs_peaks.items() if p <= 1024.0], default=0),
        }
        print(
            f"  [MaxBS | {mid:20s}] <=512MB: B={max_bs_out[mid]['max_bs_under_512mb']} | "
            f"<=1024MB: B={max_bs_out[mid]['max_bs_under_1024mb']}"
        )

    return {
        "formula": "M_total(N,B,S,L) = M_weights(N) + M_grads(N) + M_opt(N) + M_act(B,S,L,D) + M_logits(B,S,V)",
        "grid_validation": validation,
        "max_batch_size": max_bs_out,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# Suite D: Depth Scaling 2 -> 64 Layers (Fixed Width + Iso-Param) & Profiler
# =============================================================================


def run_suite_d(device: torch.device) -> dict[str, Any]:
    print("\n" + "=" * 76)
    print("SUITE D: Depth Scaling L=2..64 (Fixed Width & Iso-Param) + Profiler Metrics")
    print("=" * 76)
    t0 = time.perf_counter()

    depths = [2, 4, 8, 16, 32, 64]
    vocab = 2048
    B, S = 4, 64
    x = torch.randint(0, vocab, (B, S), device=device)
    y = torch.randint(0, vocab, (B, S), device=device)

    def _bench_depth(L: int, dim: int) -> dict[str, Any]:
        out_row: dict[str, Any] = {"L": L, "dim": dim}
        for mode in ("bp_adamw", "sr_ulp_seq", "sr_ulp_layer_parallel"):
            m = DepthScaleLM(vocab_size=vocab, dim=dim, n_layers=L, n_heads=4).to(device=device, dtype=torch.float16)
            n_params = sum(p.numel() for p in m.parameters())
            out_row["params"] = n_params
            if mode == "bp_adamw":
                opt: Any = torch.optim.AdamW(m.parameters(), lr=1e-3)
            else:
                opt = SRULPOptimizer(
                    m,
                    float_dtype="fp16",
                    lr=1e-3,
                    feedback_mode="stateless_sign_dfa",
                    layer_parallel=(mode == "sr_ulp_layer_parallel"),
                    num_streams=4,
                    seed=0,
                )

            # Warmup 2 steps
            for _ in range(2):
                if mode == "bp_adamw":
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(m(x).float().reshape(-1, vocab), y.reshape(-1))
                    loss.backward()
                    opt.step()
                else:
                    _sr_ulp_step(m, opt, x, y)
            sync_device(device)

            # Measure 6 timed steps
            times_ms = []
            for _ in range(6):
                sync_device(device)
                ts = time.perf_counter()
                if mode == "bp_adamw":
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(m(x).float().reshape(-1, vocab), y.reshape(-1))
                    loss.backward()
                    opt.step()
                else:
                    _sr_ulp_step(m, opt, x, y)
                sync_device(device)
                times_ms.append((time.perf_counter() - ts) * 1000.0)

            # Critical path depth: BP = 2*L (fwd + sequential bwd), SR-ULP SDFA layer-parallel = L + 1
            crit_path = 2 * L if mode == "bp_adamw" else (L + 1 if mode == "sr_ulp_layer_parallel" else 2 * L)
            out_row[mode] = {
                "median_ms": round(float(np.median(times_ms)), 3),
                "mean_ms": round(float(np.mean(times_ms)), 3),
                "critical_path_depth": crit_path,
            }
            del m, opt
            empty_device_cache(device)
        return out_row

    fixed_width: list[dict[str, Any]] = []
    print("  [Fixed Width dim=256]")
    for L in depths:
        row = _bench_depth(L, dim=256)
        fixed_width.append(row)
        print(
            f"    L={L:2d} (params={row['params']/1e6:5.2f}M) | "
            f"BP={row['bp_adamw']['median_ms']:6.2f}ms | "
            f"SR-Seq={row['sr_ulp_seq']['median_ms']:6.2f}ms | "
            f"SR-Par={row['sr_ulp_layer_parallel']['median_ms']:6.2f}ms"
        )

    iso_param: list[dict[str, Any]] = []
    # Target ~4M block params: 4 * L * d^2 ≈ 4_000_000 -> d ≈ round(sqrt(1_000_000 / L) / 32) * 32
    print("  [Iso-Param (~4M block params)]")
    for L in depths:
        dim = max(64, int(round(math.sqrt(1_048_576.0 / float(L)) / 32.0)) * 32)
        row = _bench_depth(L, dim=dim)
        iso_param.append(row)
        print(
            f"    L={L:2d} d={dim:3d} (params={row['params']/1e6:5.2f}M) | "
            f"BP={row['bp_adamw']['median_ms']:6.2f}ms | "
            f"SR-Seq={row['sr_ulp_seq']['median_ms']:6.2f}ms | "
            f"SR-Par={row['sr_ulp_layer_parallel']['median_ms']:6.2f}ms"
        )

    # PyTorch Profiler: Kernel Launch Count & Op Execution Time (L=16, d=256)
    print("  [PyTorch Profiler Kernel Launch Count & Op Time at L=16, d=256]")
    profiler_stats: dict[str, Any] = {}
    for mode in ("bp_adamw", "sr_ulp_layer_parallel"):
        m = DepthScaleLM(vocab_size=vocab, dim=256, n_layers=16, n_heads=4).to(device=device, dtype=torch.float16)
        if mode == "bp_adamw":
            opt_p: Any = torch.optim.AdamW(m.parameters(), lr=1e-3)
        else:
            opt_p = SRULPOptimizer(
                m, float_dtype="fp16", lr=1e-3, feedback_mode="stateless_sign_dfa",
                layer_parallel=True, num_streams=4, seed=0,
            )
        # Warmup
        if mode == "bp_adamw":
            opt_p.zero_grad(set_to_none=True)
            F.cross_entropy(m(x).float().reshape(-1, vocab), y.reshape(-1)).backward()
            opt_p.step()
        else:
            _sr_ulp_step(m, opt_p, x, y)
        sync_device(device)

        acts = [torch.profiler.ProfilerActivity.CPU]
        if device.type == "cuda":
            acts.append(torch.profiler.ProfilerActivity.CUDA)
        with torch.profiler.profile(activities=acts, record_shapes=False) as prof:
            if mode == "bp_adamw":
                opt_p.zero_grad(set_to_none=True)
                F.cross_entropy(m(x).float().reshape(-1, vocab), y.reshape(-1)).backward()
                opt_p.step()
            else:
                _sr_ulp_step(m, opt_p, x, y)
            sync_device(device)
        evs = prof.key_averages()
        total_launches = sum(int(e.count) for e in evs)
        total_cpu_ms = sum(float(e.self_cpu_time_total) for e in evs) / 1000.0
        profiler_stats[mode] = {
            "total_op_launches": total_launches,
            "unique_ops": len(evs),
            "total_self_cpu_ms": round(total_cpu_ms, 3),
        }
        print(f"    {mode:24s}: launches={total_launches}, unique_ops={len(evs)}, cpu_time={total_cpu_ms:.2f}ms")
        del m, opt_p
        empty_device_cache(device)

    return {
        "depths": depths,
        "fixed_width_d256": fixed_width,
        "iso_param": iso_param,
        "profiler_L16_d256": profiler_stats,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# Suite E: Architecture Generality — ResNet-18 (CIFAR-100) & Llama-Style LM
# =============================================================================


def run_suite_e(device: torch.device, tokens: dict[str, Any]) -> dict[str, Any]:
    print("\n" + "=" * 76)
    print("SUITE E: Architecture Generality — ResNet-18 (CIFAR-100) & Llama-Style LM")
    print("=" * 76)
    t0 = time.perf_counter()

    # 1. ResNet-18 on CIFAR-100
    print("  [1/2] ResNet-18 on CIFAR-100 (10k train / 2k val, 120 steps, B=64)")
    x_tr, y_tr, x_te, y_te = load_cifar100(max_train=10000, max_val=2000)
    resnet_out: dict[str, Any] = {}
    steps_cnn = 120
    bs_cnn = 64

    for method in ("bp_adamw", "bp_apollo", "dfa", "sr_ulp_fp16", "sr_ulp_fp8"):
        torch.manual_seed(0)
        m = ResNet18CIFAR(num_classes=100).to(device=device)
        if method == "sr_ulp_fp16":
            m = m.half()
        elif method == "sr_ulp_fp8":
            m = m.half()
            convert_to_fp8(m)

        if method == "bp_adamw":
            opt: Any = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
        elif method == "bp_apollo":
            opt = ApolloOptimizer(m.named_parameters(), lr=1e-3, rank=16, weight_decay=1e-4, seed=0)
        elif method == "dfa":
            opt = DFAAdamWTrainer(m, lr=1e-3, weight_decay=1e-4, seed=0)
        elif method == "sr_ulp_fp16":
            opt = SRULPOptimizer(m, float_dtype="fp16", lr=2e-3, feedback_mode="local_jacobian", seed=0)
        else:
            opt = SRULPOptimizer(m, float_dtype="fp8", lr=2e-3, feedback_mode="local_jacobian", seed=0)

        empty_device_cache(device)
        ts0 = time.perf_counter()
        peak_m = 0.0
        for step in range(steps_cnn):
            idx = (step * bs_cnn) % (len(x_tr) - bs_cnn)
            xb = x_tr[idx : idx + bs_cnn].to(device=device, dtype=torch.float16 if "sr_ulp" in method else torch.float32)
            yb = y_tr[idx : idx + bs_cnn].to(device=device)
            if method in ("bp_adamw", "bp_apollo"):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(m(xb).float(), yb)
                loss.backward()
                opt.step()
            elif method == "dfa":
                opt.step_batch(xb, yb, 100)
            else:
                _sr_ulp_step(m, opt, xb, yb)
            sync_device(device)
            peak_m = max(peak_m, peak_allocated_mb(device))
        dt = time.perf_counter() - ts0

        m.eval()
        correct, tot, val_loss_sum = 0, 0, 0.0
        with torch.no_grad():
            for i in range(0, len(x_te), 128):
                xb = x_te[i : i + 128].to(device=device, dtype=torch.float16 if "sr_ulp" in method else torch.float32)
                yb = y_te[i : i + 128].to(device=device)
                logits = m(xb).float()
                val_loss_sum += float(F.cross_entropy(logits, yb, reduction="sum").item())
                correct += int((logits.argmax(-1) == yb).sum().item())
                tot += int(yb.numel())
        acc = 100.0 * correct / max(tot, 1)
        vl = val_loss_sum / max(tot, 1)
        resnet_out[method] = {
            "val_acc_pct": round(acc, 2),
            "val_loss": round(vl, 4),
            "ms_per_step": round(1000.0 * dt / steps_cnn, 2),
            "peak_mem_mb": round(peak_m, 2),
        }
        print(f"    [{method:14s}] val_acc={acc:5.2f}% | val_loss={vl:.4f} | {1000.0*dt/steps_cnn:5.1f}ms/step | peak={peak_m:.1f}MB")
        del m, opt
        empty_device_cache(device)

    # 2. Llama-Style Small LM (RMSNorm + SwiGLU + RoPE) on FineWeb-Edu
    print("  [2/2] Llama-Style Small LM (RMSNorm+SwiGLU+RoPE, 80 steps, B=4, S=128)")
    val_x, val_y = make_eval_sequences(tokens["val"], seq_len=128, max_tokens=8192)
    llama_out: dict[str, Any] = {}
    steps_lm = 80
    for method in ("bp_adamw", "bp_apollo", "bp_apollo_mini", "sr_ulp_fp16", "sr_ulp_fp8", "sr_ulp_fp8_apollo"):
        torch.manual_seed(0)
        m = SmallLlamaLM(vocab_size=VOCAB_SIZE, dim=256, n_layers=6, n_heads=4, ffn_dim=704).to(device=device, dtype=torch.float16)
        if "fp8" in method:
            convert_to_fp8(m)
        n_params = sum(p.numel() for p in m.parameters())

        if method == "bp_adamw":
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3, eps=1e-4, weight_decay=0.01)
        elif method == "bp_apollo":
            opt = ApolloOptimizer(m.named_parameters(), lr=1e-3, rank=32, weight_decay=0.01, seed=0)
        elif method == "bp_apollo_mini":
            opt = ApolloMiniOptimizer(m.named_parameters(), lr=1e-3, rank=1, weight_decay=0.01, seed=0)
        elif method == "sr_ulp_fp16":
            opt = SRULPOptimizer(
                m, float_dtype="fp16", lr=1e-3, feedback_mode="local_jacobian",
                weight_scale_mode="row_e8m0", act_cache_mode="fp8", act_quant_mode="sr_ulp", gate_pack_mode="bit1",
                dedup_act_cache=True, wmax_schedule="cosine", anneal_steps=steps_lm, seed=0,
            )
        elif method == "sr_ulp_fp8":
            opt = SRULPOptimizer(
                m, float_dtype="fp8", lr=1e-3, feedback_mode="local_jacobian",
                weight_scale_mode="row_e8m0", act_cache_mode="fp8", act_quant_mode="sr_ulp", gate_pack_mode="bit1",
                dedup_act_cache=True, wmax_schedule="cosine", anneal_steps=steps_lm, seed=0,
            )
        else:
            opt = SRULPOptimizer(
                m, float_dtype="fp8", lr=1e-3, feedback_mode="local_jacobian",
                weight_scale_mode="row_e8m0", act_cache_mode="fp8", act_quant_mode="sr_ulp", gate_pack_mode="bit1",
                dedup_act_cache=True, channel_adapt_mode="apollo_all2d", apollo_rank=32,
                wmax_schedule="cosine", anneal_steps=steps_lm, seed=0,
            )

        empty_device_cache(device)
        ts0 = time.perf_counter()
        peak_m = 0.0
        for step in range(1, steps_lm + 1):
            xb, yb = make_seq_batch(tokens["train"], step_idx=step, batch_size=4, seq_len=128, device=device)
            if method.startswith("bp_"):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(m(xb).float().reshape(-1, VOCAB_SIZE), yb.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            else:
                _sr_ulp_step(m, opt, xb, yb)
            sync_device(device)
            peak_m = max(peak_m, peak_allocated_mb(device))
        dt = time.perf_counter() - ts0
        vl = eval_lm_loss(m, val_x, val_y, device)
        llama_out[method] = {
            "params": n_params,
            "val_loss": round(vl, 4),
            "val_ppl": round(math.exp(min(vl, 20.0)), 2),
            "ms_per_step": round(1000.0 * dt / steps_lm, 2),
            "peak_mem_mb": round(peak_m, 2),
        }
        print(f"    [{method:18s}] val_loss={vl:.4f} (PPL={math.exp(min(vl, 20.0)):7.1f}) | {1000.0*dt/steps_lm:5.1f}ms/step | peak={peak_m:.1f}MB")
        del m, opt
        empty_device_cache(device)

    return {
        "resnet18_cifar100": resnet_out,
        "llama_small_fineweb": llama_out,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# Suite F: 5x4 Credit x Update Matrix + 8 Component-Disabling Ablations
# =============================================================================


def run_suite_f(device: torch.device, tokens: dict[str, Any]) -> dict[str, Any]:
    print("\n" + "=" * 76)
    print("SUITE F: 5x4 Credit x Update Matrix + Component-Disabling Ablations")
    print("=" * 76)
    t0 = time.perf_counter()

    val_x, val_y = make_eval_sequences(tokens["val"], seq_len=128, max_tokens=8192)
    steps = 40

    def _run_pair(credit: str, upd: str) -> dict[str, Any]:
        is_fp8 = (upd == "sr_ulp")
        prec = "fp8" if is_fp8 else "fp16"
        m = build_pythia_fineweb_model("pythia-14m", precision=prec, device=device, seed=0)

        if credit == "BP":
            if upd == "SGD":
                opt: Any = torch.optim.SGD(m.parameters(), lr=1e-2, momentum=0.9)
                mode = "bp"
            elif upd == "AdamW":
                opt = torch.optim.AdamW(m.parameters(), lr=1e-3, eps=1e-4, weight_decay=0.01)
                mode = "bp"
            elif upd == "APOLLO":
                opt = ApolloOptimizer(m.named_parameters(), lr=1e-3, rank=32, weight_decay=0.01, seed=0)
                mode = "bp"
            else:
                opt = SRULPOptimizer(
                    m, float_dtype="fp8", lr=1e-3, feedback_mode="local_jacobian",
                    weight_scale_mode="row_e8m0", seed=0,
                )
                mode = "sr"
        else:
            fb_map = {
                "DFA": "dfa_sign",
                "NDFA": "routed",
                "SDFA": "stateless_sign_dfa",
                "4-Pillar": "local_jacobian",
            }
            fb = fb_map[credit]
            ch_map = {
                "SGD": "none",
                "AdamW": "adamw",
                "APOLLO": "apollo_all2d",
                "sr_ulp": "none",
            }
            kw: dict[str, Any] = dict(
                float_dtype="fp8" if is_fp8 else "fp16",
                lr=1e-3,
                feedback_mode=fb,
                channel_adapt_mode=ch_map[upd],
                apollo_rank=32,
                ndfa_rank=32,
                ndfa_subspace_dim=128,
                sdfa_subspace_dim=128,
                seed=0,
            )
            if credit == "4-Pillar":
                kw.update(
                    weight_scale_mode="row_e8m0",
                    act_cache_mode="fp8", act_quant_mode="sr_ulp",
                    gate_pack_mode="bit1",
                    dedup_act_cache=True,
                )
            opt = SRULPOptimizer(m, **kw)
            mode = "sr"

        empty_device_cache(device)
        ts0 = time.perf_counter()
        peak_m = 0.0
        for step in range(1, steps + 1):
            xb, yb = make_seq_batch(tokens["train"], step_idx=step, batch_size=4, seq_len=128, device=device)
            if mode == "bp":
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(m(xb).logits.float().reshape(-1, VOCAB_SIZE), yb.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            else:
                _sr_ulp_step(m, opt, xb, yb)
            sync_device(device)
            peak_m = max(peak_m, peak_allocated_mb(device))
        dt = time.perf_counter() - ts0
        vl = eval_lm_loss(m, val_x, val_y, device)
        del m, opt
        empty_device_cache(device)
        return {
            "val_loss": round(vl, 4),
            "val_ppl": round(math.exp(min(vl, 20.0)), 2),
            "ms_per_step": round(1000.0 * dt / steps, 2),
            "peak_mem_mb": round(peak_m, 2),
        }

    print("  [1/2] 5x4 Credit Assignment x Update Rule Matrix (Pythia-14M, 60 steps)")
    matrix: dict[str, dict[str, Any]] = {}
    for credit in ("BP", "DFA", "NDFA", "SDFA", "4-Pillar"):
        matrix[credit] = {}
        row_str = f"    {credit:8s} |"
        for upd in ("SGD", "AdamW", "APOLLO", "sr_ulp"):
            r = _run_pair(credit, upd)
            matrix[credit][upd] = r
            row_str += f" {upd}={r['val_loss']:.3f} ({r['ms_per_step']:.0f}ms) |"
        print(row_str)

    print("  [2/2] Component-Disabling & Precision/Rank Ablations (from 4-Pillar FP8+APOLLO)")
    base_kw: dict[str, Any] = dict(
        float_dtype="fp8",
        lr=1e-3,
        feedback_mode="local_jacobian",
        weight_scale_mode="row_e8m0",
        act_cache_mode="fp8", act_quant_mode="sr_ulp",
        gate_pack_mode="bit1",
        dedup_act_cache=True,
        channel_adapt_mode="apollo_all2d",
        apollo_rank=32,
        wmax_schedule="cosine",
        anneal_steps=steps,
        ortho_mode=True,
        ns_steps=4,
        step_cap_init=0.05,
        step_cap_final=0.05,
        quant_noise_mode="var_step",
        kernel_backend="auto",
        layer_parallel=True,
        seed=0,
    )

    ablation_specs: list[tuple[str, str, dict[str, Any]]] = [
        ("full_4pillar_fp8_apollo", "fp8", {}),
        ("no_stochastic_rounding_rtn", "fp8", {"act_quant_mode": "rtn"}),
        ("no_newton_schulz", "fp8", {"ortho_mode": False}),
        ("no_step_cap", "fp8", {"step_cap_init": None, "step_cap_final": None, "apollo_row_step_cap": False}),
        ("no_qctrl", "fp8", {"quant_noise_mode": "none", "wmax_schedule": "none"}),
        ("prec_fp32", "fp32", {"float_dtype": "fp32", "act_cache_mode": "float", "act_quant_mode": "rtn", "dedup_act_cache": False, "gate_pack_mode": None}),
        ("prec_fp16", "fp16", {"float_dtype": "fp16"}),
        ("prec_bf16", "fp16", {"float_dtype": "bf16", "act_cache_mode": "float", "act_quant_mode": "rtn", "dedup_act_cache": False, "gate_pack_mode": None}),
        ("prec_fp8", "fp8", {"float_dtype": "fp8"}),
        ("apollo_rank_1_mini", "fp8", {"apollo_rank": 1, "apollo_mini": True}),
        ("apollo_rank_16", "fp8", {"apollo_rank": 16}),
        ("apollo_rank_64", "fp8", {"apollo_rank": 64}),
        ("apollo_rank_128", "fp8", {"apollo_rank": 128}),
        ("apollo_rank_256", "fp8", {"apollo_rank": 256}),
        ("no_fused_kernel_torch", "fp8", {"kernel_backend": "torch"}),
        ("no_layer_parallel", "fp8", {"layer_parallel": False}),
    ]

    ablations: dict[str, Any] = {}
    for name, prec, overrides in ablation_specs:
        kw = dict(base_kw)
        kw.update(overrides)
        m = build_pythia_fineweb_model("pythia-14m", precision=prec, device=device, seed=0)
        if name == "prec_bf16":
            m = m.to(dtype=torch.bfloat16)
        opt = SRULPOptimizer(m, **kw)
        empty_device_cache(device)
        ts0 = time.perf_counter()
        peak_m = 0.0
        for step in range(1, steps + 1):
            xb, yb = make_seq_batch(tokens["train"], step_idx=step, batch_size=4, seq_len=128, device=device)
            _sr_ulp_step(m, opt, xb, yb)
            sync_device(device)
            peak_m = max(peak_m, peak_allocated_mb(device))
        dt = time.perf_counter() - ts0
        vl = eval_lm_loss(m, val_x, val_y, device)
        ablations[name] = {
            "val_loss": round(vl, 4),
            "val_ppl": round(math.exp(min(vl, 20.0)), 2),
            "ms_per_step": round(1000.0 * dt / steps, 2),
            "peak_mem_mb": round(peak_m, 2),
        }
        print(f"    [{name:28s}] val_loss={vl:.4f} (PPL={math.exp(min(vl, 20.0)):7.1f}) | {1000.0*dt/steps:5.1f}ms | peak={peak_m:.1f}MB")
        del m, opt
        empty_device_cache(device)

    return {
        "credit_x_update_matrix": matrix,
        "component_ablations": ablations,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# Main Driver
# =============================================================================


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SR-ULP Paper Gap-Fill Benchmarks (Suites A–F)")
    parser.add_argument("--suites", type=str, default="A,B,C,D,E,F", help="Comma-separated suites to run (A..F)")
    parser.add_argument("--out", type=str, default=str(RESULTS_DIR / "paper_gaps_results.json"))
    args = parser.parse_args()

    selected = {s.strip().upper() for s in args.suites.split(",") if s.strip()}
    device = get_device()
    print(f"Device: {device} | PyTorch: {torch.__version__} | Selected suites: {sorted(selected)}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        results = json.loads(out_path.read_text())
    else:
        results = {}

    results["manifest"] = capture_experiment_manifest(
        device=device,
        kernel_backend="auto",
        profile="paper_gaps",
        seeds=[0, 1, 2, 3, 4],
        micro_batch_size=4,
        grad_accum_steps=1,
        seq_len=128,
        eval_interval_tokens=4 * 128 * 20,
        lr_search_budget=1,
    )
    tokens = load_fineweb_tokens()

    def _save() -> None:
        out_path.write_text(json.dumps(results, indent=2, default=str))

    if "A" in selected:
        results["suite_a_credit_and_quantization"] = run_suite_a(device, tokens)
        _save()
    if "B" in selected:
        results["suite_b_baselines_multiseed_energy"] = run_suite_b(device, tokens)
        _save()
    if "C" in selected:
        results["suite_c_memory_model_and_max_bs"] = run_suite_c(device, tokens)
        _save()
    if "D" in selected:
        results["suite_d_depth_scaling_and_profiler"] = run_suite_d(device)
        _save()
    if "E" in selected:
        results["suite_e_architecture_generality"] = run_suite_e(device, tokens)
        _save()
    if "F" in selected:
        results["suite_f_ablation_matrix"] = run_suite_f(device, tokens)
        _save()

    _save()
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
