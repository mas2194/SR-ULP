"""Self-contained, MPS/CUDA/CPU-compatible zoo of all 16 Section-9 baseline methods.

Implements:
  1. ``bp_adamw_fp32``
  2. ``bp_adamw_bf16_amp``
  3. ``bp_adamw_fp16_amp`` (+ ``bp_adamw_fp16`` native FP16)
  4. ``bp_sgd_fp16`` / ``bp_sgd_fp32``
  5. ``bp_activation_checkpointing``
  6. ``adamw_8bit`` (blockwise FP8 E4M3FN m, v with per-256-elem FP32 scales)
  7. ``adafactor`` (factored row/col second moments)
  8. ``muon`` (Nesterov momentum + 5-step Newton-Schulz orthogonalization on 2D internal layers)
  9. ``galore`` (rank-r SVD gradient projection + subspace AdamW)
 10. ``apollo`` (fixed random-projection low-rank Adam channel scaling)
 11. ``lomo`` (post-accumulate grad hook in-place SGD/update with grad=None)
 12. ``mezo`` (in-place seed-regenerated SPSA 2-forward zeroth-order optimization)
 13. ``dfa_adamw`` (Direct Feedback Alignment with explicit feedback matrices + AdamW)
 14. ``forward_forward`` (block-local contrastive goodness + local LM readout)
 15. ``synthetic_gradients`` (Decoupled Neural Interfaces block-local predictors)
 16. ``LoRALinear`` / ``apply_lora_adapters`` for ``lora_bp_fp16``, ``qlora_fp8_bp``, ``lora_sr_ulp_fp8``.
"""

from __future__ import annotations

import gc
import math
from typing import Any, Callable, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from gray_ap import (
    FP8Embedding,
    FP8Linear,
    SRULPOptimizer,
    fused_fp8_linear_forward,
    metal_newton_schulz_ortho,
    quantize_fp8_activation,
)
from gray_ap.apollo_core import (
    apollo_epoch_seed,
    apollo_gaussian_proj,
    apollo_lowrank_update,
    apollo_proj_spec,
    apollo_regular_adamw_update,
    is_apollo_lowrank_2d,
)
from gray_ap.float_ap import (
    FLOAT_DTYPE_INFO,
    _compute_row_e8m0_shifts,
    _get_gpt_neox_head,
    _is_gpt_neox_causal_lm,
)

_FLOAT8_E4M3FN = getattr(torch, "float8_e4m3fn", None)


def _forward_logits(model: nn.Module, xb: torch.Tensor) -> torch.Tensor:
    if _is_gpt_neox_causal_lm(model):
        return model(xb, use_cache=False).logits
    out = model(xb)
    return out.logits if hasattr(out, "logits") else out


def _is_internal_2d(name: str, p: nn.Parameter) -> bool:
    ln = name.lower()
    if p.ndim != 2:
        return False
    if "embed" in ln or "lm_head" in ln or "embed_out" in ln:
        return False
    return min(p.shape) >= 16


# =============================================================================
# 1-5: Standard BP, AMP Loss Scaler & Activation Checkpointing
# =============================================================================


class DynamicLossScaler:
    """Device-agnostic dynamic loss scaler for FP16 AMP on MPS/CPU/CUDA."""

    def __init__(self, init_scale: float = 512.0, growth_interval: int = 100) -> None:
        self.scale = float(init_scale)
        self.growth_interval = int(growth_interval)
        self._growth_tracker = 0

    def step(self, optimizer: torch.optim.Optimizer, params: Iterable[nn.Parameter]) -> bool:
        inv_scale = 1.0 / max(self.scale, 1e-6)
        found_inf = False
        plist = list(params)
        for p in plist:
            if p.grad is not None:
                if not torch.isfinite(p.grad).all():
                    found_inf = True
                    break
        if found_inf:
            optimizer.zero_grad(set_to_none=True)
            self.scale = max(1.0, self.scale * 0.5)
            self._growth_tracker = 0
            return False
        for p in plist:
            if p.grad is not None:
                p.grad.mul_(inv_scale)
        optimizer.step()
        self._growth_tracker += 1
        if self._growth_tracker >= self.growth_interval:
            self.scale = min(65536.0, self.scale * 2.0)
            self._growth_tracker = 0
        return True


def enable_activation_checkpointing(model: nn.Module) -> list[Callable[[], None]]:
    """Wrap transformer/residual blocks with ``torch.utils.checkpoint.checkpoint``."""
    restorers: list[Callable[[], None]] = []
    if _is_gpt_neox_causal_lm(model):
        layers = list(model.gpt_neox.layers)  # type: ignore[attr-defined]
        for blk in layers:
            orig_fwd = blk.forward

            def _make_ckpt(orig=orig_fwd):
                def _ckpt_fwd(hidden_states, *args, **kwargs):
                    # Ensure checkpoint has at least one tensor with requires_grad=True
                    use_reent = False

                    def _custom(hs):
                        return orig(hs, *args, **kwargs)

                    return torch_checkpoint(_custom, hidden_states, use_reentrant=use_reent)

                return _ckpt_fwd

            blk.forward = _make_ckpt()  # type: ignore[method-assign]
            restorers.append(lambda b=blk, o=orig_fwd: setattr(b, "forward", o))
    elif hasattr(model, "blocks"):
        for blk in list(model.blocks):  # type: ignore[arg-type]
            orig_fwd = blk.forward

            def _make_ckpt_b(orig=orig_fwd):
                def _ckpt_b(hs, *args, **kwargs):
                    return torch_checkpoint(lambda x: orig(x, *args, **kwargs), hs, use_reentrant=False)

                return _ckpt_b

            blk.forward = _make_ckpt_b()  # type: ignore[method-assign]
            restorers.append(lambda b=blk, o=orig_fwd: setattr(b, "forward", o))
    return restorers


# =============================================================================
# 6: Blockwise 8-bit AdamW
# =============================================================================


class Blockwise8BitAdamW(torch.optim.Optimizer):
    """Blockwise 8-bit AdamW storing m, v in ``float8_e4m3fn`` with per-256-elem FP32 scales."""

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-6,
        weight_decay: float = 1e-2,
        block_size: int = 256,
    ) -> None:
        super().__init__(
            params,
            {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay, "block_size": block_size},
        )
        self._q_dtype = _FLOAT8_E4M3FN if _FLOAT8_E4M3FN is not None else torch.int8
        self._q_max = 448.0 if _FLOAT8_E4M3FN is not None else 127.0

    def _quantize(self, x: torch.Tensor, bsz: int) -> tuple[torch.Tensor, torch.Tensor]:
        flat = x.reshape(-1)
        n = int(flat.numel())
        pad = (bsz - (n % bsz)) % bsz
        if pad > 0:
            flat_p = F.pad(flat, (0, pad))
        else:
            flat_p = flat
        blocks = flat_p.view(-1, bsz)
        amax = blocks.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
        scales = (amax / self._q_max).to(torch.float32)
        q = (blocks / scales).clamp(-self._q_max, self._q_max).to(self._q_dtype)
        return q.reshape(-1)[:n].view_as(x), scales.squeeze(1)

    def _dequantize(self, q: torch.Tensor, scales: torch.Tensor, bsz: int) -> torch.Tensor:
        flat = q.reshape(-1).to(torch.float32)
        n = int(flat.numel())
        pad = (bsz - (n % bsz)) % bsz
        flat_p = F.pad(flat, (0, pad)) if pad > 0 else flat
        out = flat_p.view(-1, bsz) * scales.unsqueeze(1)
        return out.reshape(-1)[:n].view_as(q)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for grp in self.param_groups:
            lr = float(grp["lr"])
            b1, b2 = grp["betas"]
            eps = float(grp["eps"])
            wd = float(grp["weight_decay"])
            bsz = int(grp["block_size"])
            for p in grp["params"]:
                if p.grad is None:
                    continue
                g = p.grad.detach().float()
                st = self.state[p]
                if not st:
                    st["step"] = 0
                    z = torch.zeros_like(p, dtype=torch.float32)
                    mq, ms = self._quantize(z, bsz)
                    vq, vs = self._quantize(z, bsz)
                    st["m_q"], st["m_s"] = mq, ms
                    st["v_q"], st["v_s"] = vq, vs
                st["step"] += 1
                t = st["step"]
                m = self._dequantize(st["m_q"], st["m_s"], bsz)
                v = self._dequantize(st["v_q"], st["v_s"], bsz)
                m = b1 * m + (1.0 - b1) * g
                v = b2 * v + (1.0 - b2) * (g * g)
                m_hat = m / (1.0 - b1 ** t)
                v_hat = v / (1.0 - b2 ** t)
                pf = p.data.float()
                if wd > 0.0 and p.ndim >= 2:
                    pf.mul_(1.0 - lr * wd)
                pf.addcdiv_(m_hat, v_hat.sqrt() + eps, value=-lr)
                p.data.copy_(pf.to(p.dtype))
                st["m_q"], st["m_s"] = self._quantize(m, bsz)
                st["v_q"], st["v_s"] = self._quantize(v, bsz)
        return loss


# =============================================================================
# 7: Adafactor (Factored Row/Col Second Moments)
# =============================================================================


class FactoredAdafactor(torch.optim.Optimizer):
    """Memory-efficient Adafactor (beta1=0.0, factored r_t/c_t for 2D weights)."""

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        lr: float = 1e-3,
        eps2: float = 1e-30,
        clip_threshold: float = 1.0,
        decay_rate: float = -0.8,
        weight_decay: float = 1e-2,
    ) -> None:
        super().__init__(
            params,
            {
                "lr": lr,
                "eps2": eps2,
                "clip_threshold": clip_threshold,
                "decay_rate": decay_rate,
                "weight_decay": weight_decay,
            },
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for grp in self.param_groups:
            lr = float(grp["lr"])
            eps2 = float(grp["eps2"])
            clip_t = float(grp["clip_threshold"])
            dr = float(grp["decay_rate"])
            wd = float(grp["weight_decay"])
            for p in grp["params"]:
                if p.grad is None:
                    continue
                g = p.grad.detach().float()
                st = self.state[p]
                if not st:
                    st["step"] = 0
                    if p.ndim == 2:
                        st["exp_avg_sq_row"] = torch.zeros(p.shape[0], device=p.device, dtype=torch.float32)
                        st["exp_avg_sq_col"] = torch.zeros(p.shape[1], device=p.device, dtype=torch.float32)
                    else:
                        st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                st["step"] += 1
                beta2 = 1.0 - (float(st["step"]) ** dr)
                g_sq = g * g + eps2
                if p.ndim == 2:
                    r = st["exp_avg_sq_row"]
                    c = st["exp_avg_sq_col"]
                    r.mul_(beta2).add_(g_sq.mean(dim=1), alpha=1.0 - beta2)
                    c.mul_(beta2).add_(g_sq.mean(dim=0), alpha=1.0 - beta2)
                    r_factor = (r / r.mean().clamp_min(1e-12)).rsqrt().unsqueeze(1)
                    c_factor = c.clamp_min(1e-12).rsqrt().unsqueeze(0)
                    u = g * r_factor * c_factor
                else:
                    v = st["exp_avg_sq"]
                    v.mul_(beta2).add_(g_sq, alpha=1.0 - beta2)
                    u = g * v.clamp_min(1e-12).rsqrt()
                rms_u = u.square().mean().sqrt().clamp_min(1e-8)
                u = u / max(1.0, float(rms_u.item()) / clip_t)
                pf = p.data.float()
                if wd > 0.0 and p.ndim >= 2:
                    pf.mul_(1.0 - lr * wd)
                pf.add_(u, alpha=-lr)
                p.data.copy_(pf.to(p.dtype))
        return loss


# =============================================================================
# 8: Muon (Newton-Schulz Orthogonalized Momentum on 2D + AdamW on Emb/Head/1D)
# =============================================================================


class MuonOptimizer(torch.optim.Optimizer):
    """Muon optimizer: Nesterov + Newton-Schulz on internal 2D weights, AdamW elsewhere."""

    def __init__(
        self,
        named_params: Iterable[tuple[str, nn.Parameter]],
        lr: float = 1e-2,
        adamw_lr: float = 1.5e-3,
        momentum: float = 0.95,
        ns_steps: int = 5,
        weight_decay: float = 1e-2,
    ) -> None:
        muon_p: list[nn.Parameter] = []
        adam_p: list[nn.Parameter] = []
        for name, p in named_params:
            if not p.requires_grad:
                continue
            if _is_internal_2d(name, p):
                muon_p.append(p)
            else:
                adam_p.append(p)
        groups = []
        if muon_p:
            groups.append({"params": muon_p, "kind": "muon", "lr": lr, "momentum": momentum, "ns_steps": ns_steps, "weight_decay": weight_decay})
        if adam_p:
            groups.append({"params": adam_p, "kind": "adamw", "lr": adamw_lr, "betas": (0.9, 0.999), "eps": 1e-5, "weight_decay": weight_decay})
        super().__init__(groups, {})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for grp in self.param_groups:
            if grp["kind"] == "muon":
                lr = float(grp["lr"])
                mom = float(grp["momentum"])
                ns = int(grp["ns_steps"])
                wd = float(grp["weight_decay"])
                for p in grp["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.detach().float()
                    st = self.state[p]
                    if not st:
                        st["buf"] = torch.zeros_like(g)
                    buf = st["buf"]
                    buf.mul_(mom).add_(g)
                    g_nes = g + mom * buf
                    ortho = metal_newton_schulz_ortho(g_nes, ns_steps=ns)
                    scale = math.sqrt(max(1.0, float(p.shape[0]) / max(float(p.shape[1]), 1.0)))
                    pf = p.data.float()
                    if wd > 0.0:
                        pf.mul_(1.0 - lr * wd)
                    pf.add_(ortho, alpha=-lr * scale)
                    p.data.copy_(pf.to(p.dtype))
            else:
                lr = float(grp["lr"])
                b1, b2 = grp["betas"]
                eps = float(grp["eps"])
                wd = float(grp["weight_decay"])
                for p in grp["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.detach().float()
                    st = self.state[p]
                    if not st:
                        st["step"] = 0
                        st["m"] = torch.zeros_like(g)
                        st["v"] = torch.zeros_like(g)
                    st["step"] += 1
                    t = st["step"]
                    st["m"].mul_(b1).add_(g, alpha=1.0 - b1)
                    st["v"].mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    mh = st["m"] / (1.0 - b1 ** t)
                    vh = st["v"] / (1.0 - b2 ** t)
                    pf = p.data.float()
                    if wd > 0.0 and p.ndim >= 2:
                        pf.mul_(1.0 - lr * wd)
                    pf.addcdiv_(mh, vh.sqrt() + eps, value=-lr)
                    p.data.copy_(pf.to(p.dtype))
        return loss


# =============================================================================
# 9: GaLore (Low-Rank Gradient Projection)
# =============================================================================


class GaLoreAdamW(torch.optim.Optimizer):
    """GaLore: rank-r SVD gradient projection on 2D matrices with subspace AdamW states."""

    def __init__(
        self,
        named_params: Iterable[tuple[str, nn.Parameter]],
        lr: float = 1.5e-3,
        rank: int = 64,
        svd_interval: int = 40,
        weight_decay: float = 1e-2,
    ) -> None:
        lr_params: list[nn.Parameter] = []
        full_params: list[nn.Parameter] = []
        for name, p in named_params:
            if not p.requires_grad:
                continue
            if _is_internal_2d(name, p) and min(p.shape) > rank:
                lr_params.append(p)
            else:
                full_params.append(p)
        groups = []
        if lr_params:
            groups.append({"params": lr_params, "galore": True, "lr": lr, "rank": rank, "svd_interval": svd_interval, "weight_decay": weight_decay})
        if full_params:
            groups.append({"params": full_params, "galore": False, "lr": lr, "weight_decay": weight_decay})
        super().__init__(groups, {})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        b1, b2, eps = 0.9, 0.999, 1e-5
        for grp in self.param_groups:
            lr = float(grp["lr"])
            wd = float(grp["weight_decay"])
            is_gl = bool(grp["galore"])
            for p in grp["params"]:
                if p.grad is None:
                    continue
                g = p.grad.detach().float()
                st = self.state[p]
                if not st:
                    st["step"] = 0
                st["step"] += 1
                t = st["step"]
                if is_gl:
                    rk = int(grp["rank"])
                    iv = int(grp["svd_interval"])
                    left_proj = g.shape[0] >= g.shape[1]
                    if "proj" not in st or ((t - 1) % iv == 0):
                        # Run SVD on CPU for MPS compatibility
                        u, _, vh = torch.linalg.svd(g.cpu(), full_matrices=False)
                        if left_proj:
                            st["proj"] = u[:, :rk].to(p.device)  # (O, r)
                        else:
                            st["proj"] = vh[:rk, :].to(p.device)  # (r, I)
                    proj = st["proj"]
                    g_sub = (proj.T @ g) if left_proj else (g @ proj.T)
                    if "m" not in st:
                        st["m"] = torch.zeros_like(g_sub)
                        st["v"] = torch.zeros_like(g_sub)
                    st["m"].mul_(b1).add_(g_sub, alpha=1.0 - b1)
                    st["v"].mul_(b2).addcmul_(g_sub, g_sub, value=1.0 - b2)
                    mh = st["m"] / (1.0 - b1 ** t)
                    vh_s = st["v"] / (1.0 - b2 ** t)
                    u_sub = mh / (vh_s.sqrt() + eps)
                    u_full = (proj @ u_sub) if left_proj else (u_sub @ proj)
                else:
                    if "m" not in st:
                        st["m"] = torch.zeros_like(g)
                        st["v"] = torch.zeros_like(g)
                    st["m"].mul_(b1).add_(g, alpha=1.0 - b1)
                    st["v"].mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    mh = st["m"] / (1.0 - b1 ** t)
                    vh_s = st["v"] / (1.0 - b2 ** t)
                    u_full = mh / (vh_s.sqrt() + eps)
                pf = p.data.float()
                if wd > 0.0 and p.ndim >= 2:
                    pf.mul_(1.0 - lr * wd)
                pf.add_(u_full, alpha=-lr)
                p.data.copy_(pf.to(p.dtype))
        return loss


# =============================================================================
# 10: Canonical APOLLO (Zhu et al., MLSys 2025, zhuhanqing/APOLLO)
# =============================================================================


class ApolloOptimizer(torch.optim.Optimizer):
    """Canonical APOLLO matching ``zhuhanqing/APOLLO`` (``apollo_torch/apollo.py``).

    Implements:
      - Partition: internal 2D Linear weights (``min(O, I) > rank``, excluding
        ``embed``/``lm_head``/``embed_out`` unless ``include_vocab_lowrank=True``)
        use low-rank APOLLO; vocabulary matrices, 1D LayerNorms, biases, and
        small layers use regular AdamW.
      - ``proj_type="std"``: right projection ``G @ P`` when ``O >= I`` (row-wise
        scaling) and left projection ``P.T @ G`` when ``O < I`` (col-wise scaling).
      - Gaussian random projection ``N(0, 1/r)`` refreshed every ``update_proj_gap`` steps.
      - Un-bias-corrected ``denom = sqrt(v) + eps`` with ``eps = 1e-6`` and
        ``step_size = lr * sqrt(1 - b2^t) / (1 - b1^t)``.
      - Fira Norm-Growth Limiter (``nl_gamma = 1.01``) on ``||scaled_grad||_F``
        and ``* sqrt(scale)`` (no ``[0.05, 10.0]`` clamp).
    """

    def __init__(
        self,
        named_params: Iterable[tuple[str, nn.Parameter]],
        lr: float = 1.5e-3,
        rank: int = 32,
        weight_decay: float = 1e-2,
        seed: int = 0,
        *,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-6,
        scale: float | None = None,
        scale_type: str = "channel",
        update_proj_gap: int = 200,
        proj_type: str = "std",
        scale_front: bool = False,
        disable_nl: bool = False,
        nl_gamma: float = 1.01,
        correct_bias: bool = True,
        include_vocab_lowrank: bool = False,
    ) -> None:
        eff_scale = (
            128.0
            if (scale is None and scale_type == "tensor" and int(rank) == 1)
            else (1.0 if scale is None else float(scale))
        )
        lr_entries: list[tuple[nn.Parameter, int]] = []
        reg_entries: list[tuple[nn.Parameter, bool]] = []
        lin_idx = 0
        emb_idx = 0
        for name, p in named_params:
            ap_seed = int(seed)
            if p.ndim == 2:
                ln = str(name).lower()
                is_nn_emb = (
                    ("embed" in ln)
                    and ("embed_out" not in ln)
                    and ("token_embed" not in ln)
                    and ("lm_head" not in ln)
                )
                if is_nn_emb:
                    ap_seed = (int(seed) + 99991 + 1009 * emb_idx) & 0x7FFFFFFF
                    emb_idx += 1
                else:
                    ap_seed = (int(seed) + 1009 * lin_idx + 7) & 0x7FFFFFFF
                    lin_idx += 1
            if not p.requires_grad:
                continue
            if is_apollo_lowrank_2d(name, p.shape, rank, include_vocab=include_vocab_lowrank):
                lr_entries.append((p, ap_seed))
            else:
                reg_entries.append((p, bool(p.ndim >= 2)))

        groups: list[dict[str, Any]] = []
        if lr_entries:
            groups.append(
                {
                    "params": [p for p, _ in lr_entries],
                    "ap_seeds": [s for _, s in lr_entries],
                    "apollo": True,
                    "lr": float(lr),
                    "rank": int(rank),
                    "weight_decay": float(weight_decay),
                    "betas": (float(betas[0]), float(betas[1])),
                    "eps": float(eps),
                    "scale": float(eff_scale),
                    "scale_type": str(scale_type),
                    "update_proj_gap": max(int(update_proj_gap), 1),
                    "proj_type": str(proj_type),
                    "scale_front": bool(scale_front),
                    "disable_nl": bool(disable_nl),
                    "nl_gamma": float(nl_gamma),
                    "correct_bias": bool(correct_bias),
                    "seed": int(seed),
                }
            )
        if reg_entries:
            groups.append(
                {
                    "params": [p for p, _ in reg_entries],
                    "apply_wds": [awd for _, awd in reg_entries],
                    "apollo": False,
                    "lr": float(lr),
                    "weight_decay": float(weight_decay),
                    "betas": (float(betas[0]), float(betas[1])),
                    "eps": float(eps),
                    "correct_bias": bool(correct_bias),
                }
            )
        super().__init__(groups, {})

        for grp in self.param_groups:
            is_ap = bool(grp["apollo"])
            if is_ap:
                rk = int(grp["rank"])
                proj_type_g = str(grp["proj_type"])
                gap = int(grp["update_proj_gap"])
                for p, ap_seed in zip(grp["params"], grp["ap_seeds"], strict=True):
                    st = self.state[p]
                    st["step"] = 0
                    st["ap_seed"] = int(ap_seed)
                    right_proj, lr_shape, _nd, _ca = apollo_proj_spec(
                        (int(p.shape[0]), int(p.shape[1])), rk, proj_type=proj_type_g
                    )
                    p_rows = int(p.shape[1]) if right_proj else int(p.shape[0])
                    seed_ep = apollo_epoch_seed(int(ap_seed), 0, gap)
                    st["_proj_cache"] = (
                        0,
                        apollo_gaussian_proj(p_rows, rk, seed_ep, p.device, torch.float32, rk),
                    )
                    st["m"] = torch.zeros(lr_shape, device=p.device, dtype=torch.float32)
                    st["v"] = torch.zeros(lr_shape, device=p.device, dtype=torch.float32)
                    st["nl_prev"] = torch.full((1,), -1.0, device=p.device, dtype=torch.float32)
            else:
                for p, awd in zip(grp["params"], grp["apply_wds"], strict=True):
                    st = self.state[p]
                    st["step"] = 0
                    st["apply_wd"] = bool(awd)
                    st["m"] = torch.zeros_like(p, dtype=torch.float32)
                    st["v"] = torch.zeros_like(p, dtype=torch.float32)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for grp in self.param_groups:
            lr = float(grp["lr"])
            wd = float(grp["weight_decay"])
            betas = grp["betas"]
            eps = float(grp["eps"])
            correct_bias = bool(grp["correct_bias"])
            is_ap = bool(grp["apollo"])
            if is_ap:
                rk = int(grp["rank"])
                eff_scale = float(grp["scale"])
                scale_type = str(grp["scale_type"])
                gap = int(grp["update_proj_gap"])
                proj_type = str(grp["proj_type"])
                scale_front = bool(grp["scale_front"])
                disable_nl = bool(grp["disable_nl"])
                nl_gamma = float(grp["nl_gamma"])
                for idx, p in enumerate(grp["params"]):
                    if p.grad is None:
                        continue
                    g = p.grad.detach().float()
                    st = self.state[p]
                    step_zero = int(st.get("step", 0))
                    st["step"] = step_zero + 1
                    ap_seed = int(st.get("ap_seed", (int(grp["seed"]) + 1009 * idx + 7) & 0x7FFFFFFF))
                    epoch_idx = step_zero // max(gap, 1)
                    cache = st.get("_proj_cache")
                    if cache is None or int(cache[0]) != epoch_idx or cache[1].device != p.device:
                        right_proj, _, _, _ = apollo_proj_spec(
                            (int(p.shape[0]), int(p.shape[1])), rk, proj_type=proj_type
                        )
                        p_rows = int(p.shape[1]) if right_proj else int(p.shape[0])
                        seed_ep = apollo_epoch_seed(ap_seed, step_zero, gap)
                        proj_t = apollo_gaussian_proj(
                            p_rows, rk, seed_ep, p.device, torch.float32, rk
                        )
                        st["_proj_cache"] = (epoch_idx, proj_t)
                    else:
                        proj_t = cache[1]
                    pf = p.data.float()
                    delta_w = apollo_lowrank_update(
                        g,
                        st["m"],
                        st["v"],
                        st.get("nl_prev"),
                        step_zero_idx=step_zero,
                        base_seed=ap_seed,
                        lr=lr,
                        weight_decay=wd,
                        w_cur=pf,
                        rank=rk,
                        betas=betas,
                        eps=eps,
                        scale=eff_scale,
                        scale_type=scale_type,
                        update_proj_gap=gap,
                        proj_type=proj_type,
                        scale_front=scale_front,
                        disable_nl=disable_nl,
                        nl_gamma=nl_gamma,
                        correct_bias=correct_bias,
                        apply_wd=bool(p.ndim >= 2),
                        dry_run=False,
                        proj_override=proj_t,
                    )
                    p.data.copy_((pf + delta_w).to(p.dtype))
            else:
                for p in grp["params"]:
                    if p.grad is None:
                        continue
                    st = self.state[p]
                    t = int(st.get("step", 0)) + 1
                    st["step"] = t
                    awd = bool(st.get("apply_wd", p.ndim >= 2))
                    if p.ndim == 2 and int(p.shape[0]) > 8192:
                        n0 = int(p.shape[0])
                        for r0 in range(0, n0, 8192):
                            r1 = min(n0, r0 + 8192)
                            g_s = p.grad[r0:r1].detach().float()
                            pf_s = p.data[r0:r1].float()
                            delta_s = apollo_regular_adamw_update(
                                g_s,
                                st["m"][r0:r1],
                                st["v"][r0:r1],
                                step_one_idx=t,
                                lr=lr,
                                weight_decay=wd,
                                w_cur=pf_s,
                                betas=betas,
                                eps=eps,
                                correct_bias=correct_bias,
                                apply_wd=awd,
                                m_sign=1.0,
                                dry_run=False,
                            )
                            p.data[r0:r1].copy_((pf_s + delta_s).to(p.dtype))
                            del g_s, pf_s, delta_s
                    else:
                        g = p.grad.detach().float()
                        pf = p.data.float()
                        delta_w = apollo_regular_adamw_update(
                            g,
                            st["m"],
                            st["v"],
                            step_one_idx=t,
                            lr=lr,
                            weight_decay=wd,
                            w_cur=pf,
                            betas=betas,
                            eps=eps,
                            correct_bias=correct_bias,
                            apply_wd=awd,
                            m_sign=1.0,
                            dry_run=False,
                        )
                        p.data.copy_((pf + delta_w).to(p.dtype))
        return loss


class ApolloAll2DOptimizer(ApolloOptimizer):
    """Canonical APOLLO applied across all 2D matrices including vocab/head (``include_vocab_lowrank=True``)."""

    def __init__(
        self,
        named_params: Iterable[tuple[str, nn.Parameter]],
        lr: float = 1.5e-3,
        rank: int = 32,
        weight_decay: float = 1e-2,
        seed: int = 0,
        **kwargs: Any,
    ) -> None:
        kwargs["include_vocab_lowrank"] = True
        super().__init__(named_params, lr=lr, rank=rank, weight_decay=weight_decay, seed=seed, **kwargs)


class ApolloMiniOptimizer(ApolloOptimizer):
    """Canonical APOLLO-Mini (``rank=1, scale=128.0, scale_type='tensor'``)."""

    def __init__(
        self,
        named_params: Iterable[tuple[str, nn.Parameter]],
        lr: float = 1.5e-3,
        rank: int = 1,
        weight_decay: float = 1e-2,
        seed: int = 0,
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault("scale", 128.0)
        kwargs.setdefault("scale_type", "tensor")
        super().__init__(named_params, lr=lr, rank=rank, weight_decay=weight_decay, seed=seed, **kwargs)


# =============================================================================
# 11: LOMO (Low-Memory Optimization — Fuse Grad Update into Backward Hook)
# =============================================================================


class LOMOTrainer:
    """LOMO: fuses SGD update into ``register_post_accumulate_grad_hook`` and clears ``p.grad = None``."""

    def __init__(self, model: nn.Module, lr: float = 0.05, weight_decay: float = 1e-4) -> None:
        self.model = model
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self._handles: list[Any] = []
        self._install_hooks()

    def _install_hooks(self) -> None:
        for p in self.model.parameters():
            if not p.requires_grad:
                continue

            def _hook(param: nn.Parameter) -> None:
                if param.grad is None:
                    return
                with torch.no_grad():
                    g = param.grad.detach()
                    gnorm = float(g.float().norm().item())
                    if math.isfinite(gnorm):
                        if gnorm > 1.0:
                            g = g * (1.0 / gnorm)
                        if self.weight_decay > 0.0 and param.ndim >= 2:
                            param.data.mul_(1.0 - self.lr * self.weight_decay)
                        param.data.add_(g.to(param.dtype), alpha=-self.lr)
                    param.grad = None

            self._handles.append(p.register_post_accumulate_grad_hook(_hook))

    def step_batch(self, xb: torch.Tensor, yb: torch.Tensor, vocab_size: int) -> torch.Tensor:
        logits = _forward_logits(self.model, xb)
        loss = F.cross_entropy(logits.reshape(-1, vocab_size).float(), yb.reshape(-1))
        loss.backward()
        return logits.detach()

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


# =============================================================================
# 12: MeZO (Memory-Efficient Zeroth-Order Optimization)
# =============================================================================


class MeZOTrainer:
    """MeZO: in-place seed-regenerated SPSA 2-forward zeroth-order optimizer (0 B opt/grad/act)."""

    def __init__(self, model: nn.Module, lr: float = 1e-3, eps: float = 1e-3, weight_decay: float = 1e-4) -> None:
        self.model = model
        self.lr = float(lr)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self._step = 0
        self.params = [p for p in model.parameters() if p.requires_grad]
        for p in self.params:
            p.requires_grad_(False)

    @torch.no_grad()
    def _perturb(self, seed: int, scale: float) -> None:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        for p in self.params:
            z = (torch.randint(0, 2, p.shape, generator=gen, dtype=torch.int8) * 2 - 1).to(
                device=p.device, dtype=p.dtype
            )
            p.data.add_(z, alpha=scale)

    @torch.no_grad()
    def step_batch(self, xb: torch.Tensor, yb: torch.Tensor, vocab_size: int) -> tuple[torch.Tensor, float]:
        self._step += 1
        seed = 10007 + self._step * 7919
        self._perturb(seed, +self.eps)
        lg_p = _forward_logits(self.model, xb)
        l_p = float(F.cross_entropy(lg_p.reshape(-1, vocab_size).float(), yb.reshape(-1)).item())
        self._perturb(seed, -2.0 * self.eps)
        lg_m = _forward_logits(self.model, xb)
        l_m = float(F.cross_entropy(lg_m.reshape(-1, vocab_size).float(), yb.reshape(-1)).item())
        self._perturb(seed, +self.eps)

        proj_grad = (l_p - l_m) / (2.0 * self.eps)
        proj_grad = max(-5.0, min(5.0, proj_grad))
        gen = torch.Generator(device="cpu").manual_seed(seed)
        for p in self.params:
            z = (torch.randint(0, 2, p.shape, generator=gen, dtype=torch.int8) * 2 - 1).to(
                device=p.device, dtype=p.dtype
            )
            if self.weight_decay > 0.0 and p.ndim >= 2:
                p.data.mul_(1.0 - self.lr * self.weight_decay)
            p.data.add_(z, alpha=-self.lr * proj_grad)
        return lg_p, 0.5 * (l_p + l_m)


# =============================================================================
# 13: DFA + AdamW (Explicit Stored Feedback Matrices + Continuous AdamW)
# =============================================================================


class DFAAdamWTrainer:
    """Standard Direct Feedback Alignment with stored Rademacher ``B_l`` matrices + AdamW."""

    def __init__(self, model: nn.Module, lr: float = 1e-3, weight_decay: float = 1e-2, seed: int = 0) -> None:
        self.model = model
        self.layers: list[nn.Linear] = [m for m in model.modules() if isinstance(m, nn.Linear)]
        self.out_dim = int(self.layers[-1].out_features)
        self.feedback_mats: list[torch.Tensor] = []
        self._cache: dict[nn.Linear, tuple[torch.Tensor, torch.Tensor]] = {}
        self._handles: list[Any] = []
        dev = self.layers[0].weight.device
        dt = self.layers[0].weight.dtype
        gen = torch.Generator(device="cpu").manual_seed(seed + 4242)
        for idx, lyr in enumerate(self.layers[:-1]):
            b_mat = (
                (torch.randint(0, 2, (self.out_dim, lyr.out_features), generator=gen, dtype=torch.int8) * 2 - 1)
                .to(dtype=torch.float32)
                / math.sqrt(max(float(lyr.out_features), 1.0))
            ).to(device=dev, dtype=dt)
            self.feedback_mats.append(b_mat)
        for lyr in self.layers:
            def _hk(m, inp, out, _l=lyr):
                self._cache[_l] = (inp[0].detach().reshape(-1, m.in_features), (out.detach().reshape(-1, m.out_features) > 0))
            self._handles.append(lyr.register_forward_hook(_hk))
        for p in model.parameters():
            p.requires_grad_(False)
        train_p = []
        for lyr in self.layers:
            train_p.append(lyr.weight)
            if lyr.bias is not None:
                train_p.append(lyr.bias)
        self.opt = torch.optim.AdamW(train_p, lr=lr, weight_decay=weight_decay, eps=1e-4)

    def feedback_memory_bytes(self) -> int:
        return sum(int(b.numel()) * int(b.element_size()) for b in self.feedback_mats)

    @torch.no_grad()
    def step_batch(self, xb: torch.Tensor, yb: torch.Tensor, vocab_size: int) -> torch.Tensor:
        self._cache.clear()
        logits = _forward_logits(self.model, xb)
        lg2 = logits.reshape(-1, vocab_size)
        probs = F.softmax(lg2.float(), dim=-1)
        tgt = yb.reshape(-1)
        # dL/dz_out = softmax(z) - onehot(y)
        e_out = probs
        e_out.scatter_add_(1, tgt.unsqueeze(1), torch.full_like(tgt, -1.0, dtype=torch.float32).unsqueeze(1))
        dt = self.layers[0].weight.dtype
        for idx, lyr in enumerate(self.layers):
            x_in, gate = self._cache[lyr]
            if idx == len(self.layers) - 1:
                e_l = e_out.to(dt)
            else:
                e_l = (e_out.to(dt) @ self.feedback_mats[idx]) * torch.where(gate, 1.0, 0.05).to(dt)
            bs = max(float(e_l.shape[0]), 1.0)
            lyr.weight.grad = (e_l.T @ x_in.to(dt)) / bs
            if lyr.bias is not None:
                lyr.bias.grad = e_l.mean(dim=0)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self._cache.clear()
        return logits

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


# =============================================================================
# 14: Forward-Forward (Block-Local Contrastive Goodness + Local LM Head)
# =============================================================================


class ForwardForwardTrainer:
    """Hinton Forward-Forward adapted to GPTNeoX blocks (local goodness + local readout head)."""

    def __init__(self, model: nn.Module, lr: float = 1e-3, vocab_size: int = 50304) -> None:
        self.model = model
        self.vocab_size = int(vocab_size)
        if not _is_gpt_neox_causal_lm(model):
            raise ValueError("ForwardForwardTrainer expects GPTNeoXForCausalLM")
        gnx = model.gpt_neox  # type: ignore[attr-defined]
        self.blocks = list(gnx.layers)  # type: ignore[arg-type]
        self.block_opts = [
            torch.optim.AdamW(blk.parameters(), lr=lr, weight_decay=1e-2, eps=1e-4)
            for blk in self.blocks
        ]
        self.head = _get_gpt_neox_head(model)
        assert self.head is not None
        head_p = list(gnx.embed_in.parameters()) + list(gnx.final_layer_norm.parameters()) + list(self.head.parameters())  # type: ignore[attr-defined]
        self.head_opt = torch.optim.AdamW(head_p, lr=lr, weight_decay=1e-2, eps=1e-4)

    def step_batch(self, xb: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
        gnx = self.model.gpt_neox  # type: ignore[attr-defined]
        b_sz, t_len = int(xb.shape[0]), int(xb.shape[1])
        # Negative sample: cyclic token shift within batch (zero-overhead corrupted sequence)
        xb_neg = torch.roll(xb, shifts=1, dims=0)
        if b_sz == 1:
            xb_neg = torch.roll(xb, shifts=1, dims=1)

        with torch.no_grad():
            h_pos = gnx.emb_dropout(gnx.embed_in(xb))  # type: ignore[operator]
            h_neg = gnx.emb_dropout(gnx.embed_in(xb_neg))  # type: ignore[operator]
            pos_ids = torch.arange(t_len, device=xb.device).unsqueeze(0)
            pos_emb = gnx.rotary_emb(h_pos, position_ids=pos_ids)  # type: ignore[operator]
            cm = torch.triu(
                torch.full((1, 1, t_len, t_len), float("-inf"), device=xb.device, dtype=h_pos.dtype),
                diagonal=1,
            )

        thresh = float(h_pos.shape[-1]) * 0.5
        for blk, opt in zip(self.blocks, self.block_opts):
            opt.zero_grad(set_to_none=True)
            hp_in = h_pos.detach()
            hn_in = h_neg.detach()
            hp_out = blk(hp_in, attention_mask=cm, position_ids=pos_ids, use_cache=False, position_embeddings=pos_emb)
            hn_out = blk(hn_in, attention_mask=cm, position_ids=pos_ids, use_cache=False, position_embeddings=pos_emb)
            g_pos = hp_out.float().square().mean(dim=-1)
            g_neg = hn_out.float().square().mean(dim=-1)
            ff_loss = (
                F.softplus(-(g_pos - thresh)).mean() + F.softplus(g_neg - thresh).mean()
            )
            ff_loss.backward()
            opt.step()
            h_pos = hp_out.detach()
            h_neg = hn_out.detach()

        self.head_opt.zero_grad(set_to_none=True)
        h_final = h_pos.detach().requires_grad_(True)
        logits = self.head(gnx.final_layer_norm(h_final))  # type: ignore[attr-defined]
        ce = F.cross_entropy(logits.reshape(-1, self.vocab_size).float(), yb.reshape(-1))
        ce.backward()
        self.head_opt.step()
        return logits.detach()


# =============================================================================
# 15: Synthetic Gradients (Decoupled Neural Interfaces)
# =============================================================================


class SyntheticGradientsTrainer:
    """DNI: each Transformer block receives immediate local backward target from a linear predictor."""

    def __init__(self, model: nn.Module, lr: float = 1e-3, vocab_size: int = 50304) -> None:
        self.model = model
        self.vocab_size = int(vocab_size)
        if not _is_gpt_neox_causal_lm(model):
            raise ValueError("SyntheticGradientsTrainer expects GPTNeoXForCausalLM")
        gnx = model.gpt_neox  # type: ignore[attr-defined]
        d = int(gnx.config.hidden_size)
        dev = gnx.embed_in.weight.device  # type: ignore[attr-defined]
        dt = gnx.embed_in.weight.dtype  # type: ignore[attr-defined]
        self.blocks = list(gnx.layers)  # type: ignore[arg-type]
        self.predictors = nn.ModuleList(
            [nn.Linear(d, d, bias=False, device=dev, dtype=dt) for _ in range(max(0, len(self.blocks) - 1))]
        )
        for p_lin in self.predictors:
            nn.init.zeros_(p_lin.weight)
        self.block_opts = [
            torch.optim.AdamW(blk.parameters(), lr=lr, weight_decay=1e-2, eps=1e-4)
            for blk in self.blocks
        ]
        self.pred_opts = [
            torch.optim.AdamW(pred.parameters(), lr=lr * 2.0, weight_decay=0.0, eps=1e-4)
            for pred in self.predictors
        ]
        self.head = _get_gpt_neox_head(model)
        assert self.head is not None
        head_p = list(gnx.embed_in.parameters()) + list(gnx.final_layer_norm.parameters()) + list(self.head.parameters())  # type: ignore[attr-defined]
        self.head_opt = torch.optim.AdamW(head_p, lr=lr, weight_decay=1e-2, eps=1e-4)

    def surrogate_memory_bytes(self) -> int:
        return sum(int(p.numel()) * int(p.element_size()) for p in self.predictors.parameters())

    def step_batch(self, xb: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
        gnx = self.model.gpt_neox  # type: ignore[attr-defined]
        t_len = int(xb.shape[1])
        h_in0 = gnx.emb_dropout(gnx.embed_in(xb))  # type: ignore[operator]
        pos_ids = torch.arange(t_len, device=xb.device).unsqueeze(0)
        pos_emb = gnx.rotary_emb(h_in0, position_ids=pos_ids)  # type: ignore[operator]
        cm = torch.triu(
            torch.full((1, 1, t_len, t_len), float("-inf"), device=xb.device, dtype=h_in0.dtype),
            diagonal=1,
        )

        n_blk = len(self.blocks)
        prev_true_g: torch.Tensor | None = None
        h_cur = h_in0.detach()
        for bi, blk in enumerate(self.blocks):
            self.block_opts[bi].zero_grad(set_to_none=True)
            h_in_b = h_cur.detach().requires_grad_(True)
            h_out_b = blk(h_in_b, attention_mask=cm, position_ids=pos_ids, use_cache=False, position_embeddings=pos_emb)
            if bi < n_blk - 1:
                with torch.no_grad():
                    g_syn = self.predictors[bi](h_out_b.detach())
                h_out_b.backward(g_syn, retain_graph=False)
                torch.nn.utils.clip_grad_norm_(blk.parameters(), 1.0)
                self.block_opts[bi].step()
                true_g_in = h_in_b.grad.detach() if h_in_b.grad is not None else torch.zeros_like(h_in_b)
                if bi > 0 and prev_true_g is not None:
                    self.pred_opts[bi - 1].zero_grad(set_to_none=True)
                    p_out = self.predictors[bi - 1](h_in_b.detach())
                    F.mse_loss(p_out.float(), true_g_in.float()).backward()
                    torch.nn.utils.clip_grad_norm_(self.predictors[bi - 1].parameters(), 1.0)
                    self.pred_opts[bi - 1].step()
                prev_true_g = true_g_in
            else:
                # Last block coupled with final head CE loss
                self.head_opt.zero_grad(set_to_none=True)
                logits = self.head(gnx.final_layer_norm(h_out_b))  # type: ignore[attr-defined]
                ce = F.cross_entropy(logits.reshape(-1, self.vocab_size).float(), yb.reshape(-1))
                ce.backward()
                torch.nn.utils.clip_grad_norm_(blk.parameters(), 1.0)
                self.block_opts[bi].step()
                self.head_opt.step()
                if bi > 0 and h_in_b.grad is not None:
                    self.pred_opts[bi - 1].zero_grad(set_to_none=True)
                    p_out = self.predictors[bi - 1](h_in_b.detach())
                    F.mse_loss(p_out.float(), h_in_b.grad.detach().float()).backward()
                    torch.nn.utils.clip_grad_norm_(self.predictors[bi - 1].parameters(), 1.0)
                    self.pred_opts[bi - 1].step()
                return logits.detach()
            h_cur = h_out_b.detach()
        return _forward_logits(self.model, xb)


# =============================================================================
# 16: LoRA / QLoRA-FP8 Adapters (Fine-Tuning Only Comparison)
# =============================================================================


class LoRALinear(nn.Module):
    """Drop-in LoRA adapter wrapping a frozen base ``nn.Linear`` or ``FP8Linear``."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        fp8_adapters: bool = False,
        base_as_buffer: bool = False,
    ) -> None:
        super().__init__()
        self._base_as_buffer = bool(base_as_buffer)
        if self._base_as_buffer:
            self.register_buffer("base_weight", base.weight.detach().clone())
            if base.bias is not None:
                self.register_buffer("base_bias", base.bias.detach().clone())
            else:
                self.register_buffer("base_bias", None)
            self.base_w_scale = float(getattr(base, "w_scale", 1.0))
            self.base_b_scale = float(getattr(base, "b_scale", 1.0))
            rs = getattr(base, "w_row_shift", None)
            self.register_buffer("base_w_row_shift", rs.detach().clone() if rs is not None else None)
            self.base = None
        else:
            self.base = base
            for p in self.base.parameters():
                p.requires_grad_(False)
        dev = base.weight.device
        dt = torch.float16 if base.weight.dtype == _FLOAT8_E4M3FN else base.weight.dtype
        self.rank = int(rank)
        self.scale = float(alpha) / float(max(rank, 1))
        self.lora_A = nn.Linear(base.in_features, rank, bias=False, device=dev, dtype=dt)
        self.lora_B = nn.Linear(rank, base.out_features, bias=False, device=dev, dtype=dt)
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5.0))
            nn.init.zeros_(self.lora_B.weight)
        if fp8_adapters:
            self.lora_A = FP8Linear.from_linear(self.lora_A, scale_mult=4.0, weight_scale_mode="static_tensor")
            self.lora_B = FP8Linear.from_linear(self.lora_B, scale_mult=4.0, weight_scale_mode="static_tensor")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.base is not None:
            out = self.base(x)
        else:
            dt = x.dtype if x.dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float16
            w = self.base_weight.to(dt) * self.base_w_scale  # type: ignore[union-attr]
            if self.base_w_row_shift is not None:
                w = w * torch.exp2(self.base_w_row_shift.float()).to(dt).unsqueeze(1)
            b = (self.base_bias.to(dt) * self.base_b_scale) if self.base_bias is not None else None  # type: ignore[union-attr]
            out = F.linear(x.to(dt), w, b)
        a_dt = x.dtype if self.lora_A.weight.dtype == _FLOAT8_E4M3FN else self.lora_A.weight.dtype
        dx = self.lora_B(self.lora_A(x.to(a_dt)))
        return out + dx.to(out.dtype) * self.scale


def apply_lora_adapters(
    model: nn.Module,
    *,
    rank: int = 8,
    alpha: float = 16.0,
    fp8_adapters: bool = False,
    base_as_buffer: bool = False,
) -> list[nn.Parameter]:
    """Freeze base model and attach LoRA adapters to attention/MLP projection Linear layers."""
    for p in model.parameters():
        p.requires_grad_(False)

    targets: list[tuple[nn.Module, str, nn.Linear]] = []
    for _mod_name, mod in model.named_modules():
        for child_name, child in mod.named_children():
            if isinstance(child, nn.Linear) and any(
                k in child_name for k in ("query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h", "q_proj", "v_proj", "fc1", "fc2")
            ):
                targets.append((mod, child_name, child))

    trainable: list[nn.Parameter] = []
    for parent, cname, lin in targets:
        wrapped = LoRALinear(
            lin, rank=rank, alpha=alpha, fp8_adapters=fp8_adapters, base_as_buffer=base_as_buffer
        )
        setattr(parent, cname, wrapped)
        trainable.extend([wrapped.lora_A.weight, wrapped.lora_B.weight])
    return trainable


# =============================================================================
# 17: ECO (Error-Compensating Optimizer — Master-Weight-Free FP8 + Momentum EF)
# =============================================================================


class _ECOFP8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: torch.Tensor,
        anchor: torch.Tensor,
        trainer: "ECOTrainer",
        layer: FP8Linear,
    ) -> torch.Tensor:
        compute_dt = (
            x.dtype
            if x.dtype in (torch.float16, torch.bfloat16, torch.float32)
            else torch.float16
        )
        x_c = x.to(compute_dt)
        ctx.save_for_backward(x_c)
        ctx.trainer = trainer
        ctx.layer = layer
        ctx.in_dtype = x.dtype
        if layer.use_metal_forward or layer.use_fused_forward:
            return fused_fp8_linear_forward(
                x_c,
                layer.weight.data,
                layer.bias.data if layer.bias is not None else None,
                w_scale=layer.w_scale,
                b_scale=layer.b_scale,
                w_row_shift=layer.w_row_shift,
                backend=layer.kernel_backend,
            )
        w_tmp = layer.weight.data.to(compute_dt)
        if layer.w_scale != 1.0:
            w_tmp.mul_(layer.w_scale)
        if layer.w_row_shift is not None:
            w_tmp.mul_(torch.exp2(layer.w_row_shift.float()).to(compute_dt).unsqueeze(1))
        if layer.bias is not None:
            b_tmp: torch.Tensor | None = layer.bias.data.to(compute_dt)
            if layer.b_scale != 1.0:
                b_tmp.mul_(layer.b_scale)
        else:
            b_tmp = None
        out = F.linear(x_c, w_tmp, b_tmp)
        del w_tmp, b_tmp
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):  # type: ignore[override]
        (x_c,) = ctx.saved_tensors
        trainer: ECOTrainer = ctx.trainer
        layer: FP8Linear = ctx.layer
        compute_dt = x_c.dtype
        grad_in: torch.Tensor | None = None
        if ctx.needs_input_grad[0]:
            w_tmp = layer.weight.data.to(compute_dt)
            if layer.w_scale != 1.0:
                w_tmp.mul_(layer.w_scale)
            if layer.w_row_shift is not None:
                w_tmp.mul_(torch.exp2(layer.w_row_shift.float()).to(compute_dt).unsqueeze(1))
            grad_in = grad_out.to(compute_dt) @ w_tmp
            del w_tmp
            if grad_in.dtype != ctx.in_dtype:
                grad_in = grad_in.to(ctx.in_dtype)

        go_2d = grad_out.reshape(-1, grad_out.shape[-1])
        x_2d = x_c.reshape(-1, x_c.shape[-1])
        # AMX FP16 outer-product GEMM with pre-scale to avoid FP16 subnormal underflow on N>=512
        n_tok = int(go_2d.shape[0])
        pre_sc = min(16.0, max(1.0, float(n_tok) / 64.0))
        go_h = (go_2d.to(torch.float16) * pre_sc) if pre_sc != 1.0 else go_2d.to(torch.float16)
        x_h = x_2d.to(torch.float16)
        grad_w_h = go_h.T @ x_h
        grad_b = go_2d.float().sum(dim=0) if layer.bias is not None else None
        trainer._eco_step_fp8_linear(layer, grad_w_h, grad_b, grad_pre_scale=pre_sc)
        del grad_w_h, grad_b, go_h, x_h
        return grad_in, None, None, None


class _ECOFP8EmbeddingFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        input_ids: torch.Tensor,
        anchor: torch.Tensor,
        trainer: "ECOTrainer",
        emb: FP8Embedding,
    ) -> torch.Tensor:
        ctx.save_for_backward(input_ids.detach())
        ctx.trainer = trainer
        ctx.emb = emb
        out = emb.weight.data[input_ids].to(emb.compute_dtype)
        if emb.w_scale != 1.0:
            out.mul_(emb.w_scale)
        if emb.w_row_shift is not None:
            out.mul_(torch.exp2(emb.w_row_shift[input_ids].float()).to(emb.compute_dtype).unsqueeze(-1))
        if emb.padding_idx is not None:
            mask = (input_ids == emb.padding_idx).unsqueeze(-1)
            if bool(mask.any()):
                out = out.masked_fill(mask, 0.0)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):  # type: ignore[override]
        (input_ids,) = ctx.saved_tensors
        ctx.trainer._eco_step_fp8_embedding(ctx.emb, input_ids, grad_out)
        return None, None, None, None


_ECO_V_SCALE = 1024.0


class ECOTrainer:
    """Error-Compensating Optimizer (ECO) for master-weight-free FP8 pretraining.

    Stores model weights in 1-byte/param ``float8_e4m3fn`` (zero FP16/FP32 master weights),
    computes exact backpropagation gradients, fuses layerwise stochastic-rounded FP8 updates
    into backward pass hooks (zero persistent full-model gradient buffer), and injects the
    resulting quantization error into FP16 momentum states ``(m, v)``.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        lr: float = 2e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-4,
        weight_decay: float = 0.05,
        rescale_interval: int = 25,
        seed: int = 0,
    ) -> None:
        if _FLOAT8_E4M3FN is None:
            raise RuntimeError("torch.float8_e4m3fn is required for ECOTrainer")
        self.model: nn.Module | None = model
        self.lr = float(lr)
        self.beta1 = float(betas[0])
        self.beta2 = float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.rescale_interval = max(1, int(rescale_interval))
        self.seed = int(seed)
        self._step_num = 0

        self.fp8_linears: list[FP8Linear] = []
        self.fp8_embeddings: list[FP8Embedding] = []
        self.aux_params: list[nn.Parameter] = []
        self._orig_forwards: list[tuple[nn.Module, Any]] = []
        self._fp8_states: dict[nn.Parameter, dict[str, Any]] = {}
        self._aux_states: dict[nn.Parameter, dict[str, Any]] = {}

        first_p = next(model.parameters())
        dev = first_p.device
        self._dev = dev
        self._mag_mask_i8 = torch.tensor(
            int(FLOAT_DTYPE_INFO[_FLOAT8_E4M3FN]["mag_mask"]), device=dev, dtype=torch.int8
        )
        self._dummy_anchor = torch.zeros(1, device=dev, dtype=torch.float16, requires_grad=True)

        seen_pids: set[int] = set()
        for mod in model.modules():
            if isinstance(mod, FP8Linear):
                self.fp8_linears.append(mod)
                mod.weight.requires_grad_(False)
                seen_pids.add(id(mod.weight))
                self._fp8_states[mod.weight] = {
                    "m": torch.zeros(mod.weight.shape, device=dev, dtype=torch.float16),
                    "v": torch.zeros(mod.weight.shape, device=dev, dtype=torch.float16),
                    "step": 0,
                }
                if mod.bias is not None:
                    mod.bias.requires_grad_(False)
                    seen_pids.add(id(mod.bias))
                    self._fp8_states[mod.bias] = {
                        "m": torch.zeros(mod.bias.shape, device=dev, dtype=torch.float16),
                        "v": torch.zeros(mod.bias.shape, device=dev, dtype=torch.float16),
                        "step": 0,
                    }
                orig_fwd = mod.forward
                self._orig_forwards.append((mod, orig_fwd))

                def _make_lin_fwd(_lyr: FP8Linear, _trainer: ECOTrainer):
                    def _fwd(inp: torch.Tensor) -> torch.Tensor:
                        return _ECOFP8LinearFn.apply(inp, _trainer._dummy_anchor, _trainer, _lyr)  # type: ignore[return-value]

                    return _fwd

                mod.forward = _make_lin_fwd(mod, self)  # type: ignore[method-assign]
            elif isinstance(mod, FP8Embedding):
                self.fp8_embeddings.append(mod)
                mod.weight.requires_grad_(False)
                seen_pids.add(id(mod.weight))
                self._fp8_states[mod.weight] = {
                    "m": torch.zeros(mod.weight.shape, device=dev, dtype=torch.float16),
                    "v": torch.zeros(mod.weight.shape, device=dev, dtype=torch.float16),
                    "step": 0,
                }
                orig_fwd_e = mod.forward
                self._orig_forwards.append((mod, orig_fwd_e))

                def _make_emb_fwd(_emb: FP8Embedding, _trainer: ECOTrainer):
                    def _fwd(inp: torch.Tensor) -> torch.Tensor:
                        return _ECOFP8EmbeddingFn.apply(inp, _trainer._dummy_anchor, _trainer, _emb)  # type: ignore[return-value]

                    return _fwd

                mod.forward = _make_emb_fwd(mod, self)  # type: ignore[method-assign]

        for p in model.parameters():
            if id(p) in seen_pids:
                continue
            p.requires_grad_(True)
            self.aux_params.append(p)
            self._aux_states[p] = {
                "m": torch.zeros(p.shape, device=p.device, dtype=torch.float32),
                "v": torch.zeros(p.shape, device=p.device, dtype=torch.float32),
                "step": 0,
            }

    def set_lr(self, new_lr: float) -> None:
        self.lr = float(new_lr)

    def optimizer_state_bytes(self) -> int:
        total = 0
        for st in self._fp8_states.values():
            total += int(st["m"].numel()) * int(st["m"].element_size())
            total += int(st["v"].numel()) * int(st["v"].element_size())
        for st in self._aux_states.values():
            total += int(st["m"].numel()) * int(st["m"].element_size())
            total += int(st["v"].numel()) * int(st["v"].element_size())
        return total

    def _sr_ulp_fp8_quantize(self, st_tgt: torch.Tensor, seed_off: int = 0) -> torch.Tensor:
        assert _FLOAT8_E4M3FN is not None
        if st_tgt.device.type == "mps" and st_tgt.numel() >= 256:
            return quantize_fp8_activation(
                st_tgt.to(torch.float16).contiguous(),
                x_scale=1.0,
                quant_mode="sr_ulp",
                seed_step=(self.seed + self._step_num * 7919 + seed_off) & 0x7FFFFFFF,
                backend="metal",
            )
        clamped = st_tgt.clamp(-448.0, 448.0)
        q0 = clamped.to(_FLOAT8_E4M3FN)
        s0 = q0.view(torch.int8)
        mag_m = self._mag_mask_i8
        o0 = torch.where(s0 < 0, s0 ^ mag_m, s0).to(torch.int16)
        v0 = q0.float()
        diff = clamped - v0
        dir_s = torch.where(diff > 0.0, 1, torch.where(diff < 0.0, -1, 0)).to(torch.int16)
        o1 = (o0 + dir_s).clamp(-127, 126)
        o1_i8 = o1.to(torch.int8)
        v1 = torch.where(o1_i8 < 0, o1_i8 ^ mag_m, o1_i8).view(_FLOAT8_E4M3FN).float()
        prob = (diff.abs() / (v1 - v0).abs().clamp_min(1e-30)).clamp(0.0, 1.0)
        u = torch.rand(clamped.shape, device=clamped.device, dtype=torch.float32)
        o_new = torch.where(u < prob, o1_i8, o0.to(torch.int8)).clamp(-127, 126)
        return torch.where(o_new < 0, o_new ^ mag_m, o_new).view(_FLOAT8_E4M3FN)

    @torch.no_grad()
    def _eco_update_2d_rows(
        self,
        w_fp8: torch.Tensor,
        m_f16: torch.Tensor,
        v_f16: torch.Tensor,
        grad_w: torch.Tensor,
        *,
        grad_pre_scale: float = 1.0,
        step_t: int,
        w_scale: float,
        row_shift: torch.Tensor | None,
        allow_rescale: bool,
    ) -> torch.Tensor | None:
        # Device-side L2 norm clip (zero CPU-GPU sync inside backward!)
        inv_pre = 1.0 / max(float(grad_pre_scale), 1e-6)
        g_norm_t = grad_w.float().square().sum().sqrt() * inv_pre
        g_clip_t = inv_pre / g_norm_t.clamp_min(1.0)

        b1, b2, eps, lr, wd = self.beta1, self.beta2, self.eps, self.lr, self.weight_decay
        bc1 = 1.0 - b1 ** step_t
        bc2 = 1.0 - b2 ** step_t
        ef_coef = -((1.0 - b1) / b1)
        new_rs = row_shift
        n_rows = int(w_fp8.shape[0])
        chunk = 4096 if n_rows > 4096 else n_rows

        for ci, r0 in enumerate(range(0, n_rows, chunk)):
            r1 = min(n_rows, r0 + chunk)
            w_c = w_fp8[r0:r1]
            m_c = m_f16[r0:r1].float()
            v_c = v_f16[r0:r1].float() * (1.0 / _ECO_V_SCALE)
            g_c = grad_w[r0:r1].float() * g_clip_t
            g_c = torch.nan_to_num(g_c, nan=0.0, posinf=0.0, neginf=0.0)

            m_c.mul_(b1).add_(g_c, alpha=1.0 - b1)
            v_c.mul_(b2).addcmul_(g_c, g_c, value=1.0 - b2)

            if row_shift is not None:
                sc_c = (float(w_scale) * torch.exp2(row_shift[r0:r1].float())).unsqueeze(1)
            else:
                sc_c = torch.full((r1 - r0, 1), float(w_scale), device=w_c.device, dtype=torch.float32)

            w_hat_prev = w_c.float() * sc_c
            step_scale = (lr / bc1) / ((v_c / bc2).sqrt() + eps)
            w_tilde = w_hat_prev * (1.0 - lr * wd) - step_scale * m_c

            if allow_rescale and row_shift is not None:
                assert new_rs is not None
                rs_c = _compute_row_e8m0_shifts(w_tilde, float(w_scale))
                new_rs[r0:r1] = rs_c
                sc_c = (float(w_scale) * torch.exp2(rs_c.float())).unsqueeze(1)

            st_clamped = (w_tilde / sc_c).clamp(-448.0, 448.0)
            q_new = self._sr_ulp_fp8_quantize(st_clamped, seed_off=ci * 131 + step_t)
            w_c.copy_(q_new)
            w_hat_new = q_new.float() * sc_c

            err = (st_clamped - q_new.float()) * sc_c
            inj = ef_coef * (err / step_scale.clamp_min(1e-6))
            m_comp = (m_c + inj).clamp(-65000.0, 65000.0)
            m_f16[r0:r1].copy_(m_comp.to(torch.float16))
            v_f16[r0:r1].copy_((v_c * _ECO_V_SCALE).clamp_max(65000.0).to(torch.float16))

        return new_rs

    @torch.no_grad()
    def _eco_step_fp8_linear(
        self,
        layer: FP8Linear,
        grad_w: torch.Tensor,
        grad_b: torch.Tensor | None,
        *,
        grad_pre_scale: float = 1.0,
    ) -> None:
        st_w = self._fp8_states[layer.weight]
        st_w["step"] += 1
        t = int(st_w["step"])
        allow_rs = (layer.w_row_shift is not None) and (t % self.rescale_interval == 0)
        new_rs = self._eco_update_2d_rows(
            layer.weight.data,
            st_w["m"],
            st_w["v"],
            grad_w,
            grad_pre_scale=grad_pre_scale,
            step_t=t,
            w_scale=float(layer.w_scale),
            row_shift=layer.w_row_shift,
            allow_rescale=allow_rs,
        )
        if allow_rs and new_rs is not None:
            layer.w_row_shift = new_rs

        if layer.bias is not None and grad_b is not None:
            st_b = self._fp8_states[layer.bias]
            st_b["step"] += 1
            tb = int(st_b["step"])
            gn_b = grad_b.float().norm().clamp_min(1.0)
            gb = torch.nan_to_num(grad_b.float() / gn_b, nan=0.0, posinf=0.0, neginf=0.0)
            b1, b2, eps, lr = self.beta1, self.beta2, self.eps, self.lr
            bc1 = 1.0 - b1 ** tb
            bc2 = 1.0 - b2 ** tb
            ef_coef = -((1.0 - b1) / b1)
            m_b = st_b["m"].float()
            v_b = st_b["v"].float() * (1.0 / _ECO_V_SCALE)
            m_b.mul_(b1).add_(gb, alpha=1.0 - b1)
            v_b.mul_(b2).addcmul_(gb, gb, value=1.0 - b2)
            b_sc = float(layer.b_scale)
            b_hat_prev = layer.bias.data.float() * b_sc
            step_sc = (lr / bc1) / ((v_b / bc2).sqrt() + eps)
            b_tilde = b_hat_prev - step_sc * m_b
            st_b_clamped = (b_tilde / b_sc).clamp(-448.0, 448.0)
            qb_new = self._sr_ulp_fp8_quantize(st_b_clamped, seed_off=tb)
            layer.bias.data.copy_(qb_new)
            err_b = (st_b_clamped - qb_new.float()) * b_sc
            inj_b = ef_coef * (err_b / step_sc.clamp_min(1e-6))
            st_b["m"].copy_((m_b + inj_b).clamp(-65000.0, 65000.0).to(torch.float16))
            st_b["v"].copy_((v_b * _ECO_V_SCALE).clamp_max(65000.0).to(torch.float16))

    @torch.no_grad()
    def _eco_step_fp8_embedding(
        self, emb: FP8Embedding, input_ids: torch.Tensor, grad_out: torch.Tensor
    ) -> None:
        st_e = self._fp8_states[emb.weight]
        st_e["step"] += 1
        t = int(st_e["step"])
        flat_ids = input_ids.reshape(-1).long()
        flat_go = grad_out.reshape(-1, emb.embedding_dim).float()
        if emb.padding_idx is not None:
            keep = flat_ids != emb.padding_idx
            flat_ids = flat_ids[keep]
            flat_go = flat_go[keep]
        if flat_ids.numel() == 0:
            return
        u_toks, inv = torch.unique(flat_ids, return_inverse=True)
        g_u = torch.zeros((int(u_toks.numel()), emb.embedding_dim), device=emb.weight.device, dtype=torch.float32)
        g_u.index_add_(0, inv, flat_go)
        gn = g_u.norm().clamp_min(1.0)
        g_u = torch.nan_to_num(g_u / gn, nan=0.0, posinf=0.0, neginf=0.0)

        b1, b2, eps, lr, wd = self.beta1, self.beta2, self.eps, self.lr, self.weight_decay
        bc1 = 1.0 - b1 ** t
        bc2 = 1.0 - b2 ** t
        ef_coef = -((1.0 - b1) / b1)
        m_u = st_e["m"][u_toks].float()
        v_u = st_e["v"][u_toks].float() * (1.0 / _ECO_V_SCALE)
        m_u.mul_(b1).add_(g_u, alpha=1.0 - b1)
        v_u.mul_(b2).addcmul_(g_u, g_u, value=1.0 - b2)
        rs_e = emb.w_row_shift
        if rs_e is not None:
            sc_u = (float(emb.w_scale) * torch.exp2(rs_e[u_toks].float())).unsqueeze(1)
        else:
            sc_u = torch.full((int(u_toks.numel()), 1), float(emb.w_scale), device=emb.weight.device, dtype=torch.float32)

        w_hat_prev = emb.weight.data[u_toks].float() * sc_u
        step_scale = (lr / bc1) / ((v_u / bc2).sqrt() + eps)
        w_tilde = w_hat_prev * (1.0 - lr * wd) - step_scale * m_u
        if rs_e is not None and (t % self.rescale_interval == 0):
            rs_new = _compute_row_e8m0_shifts(w_tilde, float(emb.w_scale))
            rs_e[u_toks] = rs_new
            sc_u = (float(emb.w_scale) * torch.exp2(rs_new.float())).unsqueeze(1)

        st_clamped = (w_tilde / sc_u).clamp(-448.0, 448.0)
        q_new = self._sr_ulp_fp8_quantize(st_clamped, seed_off=t)
        emb.weight.data[u_toks] = q_new
        err = (st_clamped - q_new.float()) * sc_u
        inj = ef_coef * (err / step_scale.clamp_min(1e-6))
        st_e["m"][u_toks] = (m_u + inj).clamp(-65000.0, 65000.0).to(torch.float16)
        st_e["v"][u_toks] = (v_u * _ECO_V_SCALE).clamp_max(65000.0).to(torch.float16)

    def _step_aux_params(self) -> None:
        b1, b2, eps, lr, wd = self.beta1, self.beta2, self.eps, self.lr, self.weight_decay
        with torch.no_grad():
            for p in self.aux_params:
                if p.grad is None:
                    continue
                g = p.grad.detach().float()
                st = self._aux_states[p]
                st["step"] += 1
                t = int(st["step"])
                st["m"].mul_(b1).add_(g, alpha=1.0 - b1)
                st["v"].mul_(b2).addcmul_(g, g, value=1.0 - b2)
                mh = st["m"] / (1.0 - b1 ** t)
                vh = st["v"] / (1.0 - b2 ** t)
                pf = p.data.float()
                if wd > 0.0 and p.ndim >= 2:
                    pf.mul_(1.0 - lr * wd)
                pf.addcdiv_(mh, vh.sqrt() + eps, value=-lr)
                p.data.copy_(pf.to(p.dtype))
                p.grad = None

    def step_batch(self, xb: torch.Tensor, yb: torch.Tensor, vocab_size: int) -> torch.Tensor:
        self._step_num += 1
        assert self.model is not None
        logits = _forward_logits(self.model, xb)
        loss = F.cross_entropy(logits.reshape(-1, vocab_size).float(), yb.reshape(-1))
        loss.backward()
        self._step_aux_params()
        self._dummy_anchor.grad = None
        return logits.detach()

    def remove_hooks(self) -> None:
        for mod, orig_fwd in self._orig_forwards:
            mod.forward = orig_fwd  # type: ignore[method-assign]
        self._orig_forwards.clear()
        self._fp8_states.clear()
        self._aux_states.clear()
        self.fp8_linears.clear()
        self.fp8_embeddings.clear()
        self.aux_params.clear()
        self.model = None
        gc.collect()
        if self._dev.type == "mps":
            torch.mps.empty_cache()
        elif self._dev.type == "cuda":
            torch.cuda.empty_cache()


# =============================================================================
# 18: Phase B-1 Confounder Controls — FP32-Moment AdamW (Zero-Grad-Buffer) & Pure All-2D APOLLO
# =============================================================================


class LOMOAdamWFP32MomentsTrainer:
    """Exact BP + AdamW with FP16 weights and full FP32 moments (eps=1e-5), freeing p.grad in backward hooks.

    Eliminates the 2 B/param persistent gradient buffer (+ optional Activation Checkpointing) so
    1B-parameter FP16-weight + FP32-moment AdamW (~10 B/param persistent) fits comfortably inside
    16 GB Unified Memory while isolating FP32 vs FP16 moment precision against APOLLO.
    """

    def __init__(
        self,
        model: nn.Module,
        lr: float = 4e-4,
        weight_decay: float = 0.05,
        eps: float = 1e-5,
        beta1: float = 0.9,
        beta2: float = 0.999,
        use_ckpt: bool = True,
    ) -> None:
        self.model: nn.Module | None = model
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.eps = float(eps)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self._handles: list[Any] = []
        self._ckpt_restorers: list[Any] = enable_activation_checkpointing(model) if use_ckpt else []
        self._states: dict[nn.Parameter, dict[str, Any]] = {}
        self._dev = next(model.parameters()).device

        # Keep FP32 m,v on MPS up to a safe wired budget (~8.0 GiB; full 1B FP32 m,v is 7.54 GiB!)
        # and only spill to CPU FP32 if a larger model exceeds 8.0 GiB.
        mps_mv_budget = int(8.0 * (1024 ** 3)) if self._dev.type == "mps" else (1 << 60)
        mps_mv_used = 0
        for p in model.parameters():
            if not p.requires_grad:
                continue
            need_b = int(p.numel()) * 8
            if self._dev.type == "mps" and (mps_mv_used + need_b > mps_mv_budget):
                st_dev = torch.device("cpu")
            else:
                st_dev = p.device
                mps_mv_used += need_b
            self._states[p] = {
                "step": 0,
                "dev": st_dev,
                "m": torch.zeros(p.shape, dtype=torch.float32, device=st_dev),
                "v": torch.zeros(p.shape, dtype=torch.float32, device=st_dev),
            }

        self._install_hooks()

    def _install_hooks(self) -> None:
        assert self.model is not None
        for p in self.model.parameters():
            if not p.requires_grad:
                continue

            def _hook(param: nn.Parameter, trainer_ref: LOMOAdamWFP32MomentsTrainer = self) -> None:
                if param.grad is None:
                    return
                with torch.no_grad():
                    g_raw = param.grad.detach()
                    param.grad = None
                    inv_clip = torch.clamp_max(torch.rsqrt(g_raw.float().square().sum() + 1e-12), 1.0)
                    st = trainer_ref._states[param]
                    st["step"] += 1
                    t = int(st["step"])
                    st_dev: torch.device = st["dev"]
                    b1, b2 = trainer_ref.beta1, trainer_ref.beta2
                    m_t: torch.Tensor = st["m"]
                    v_t: torch.Tensor = st["v"]
                    lr = trainer_ref.lr
                    wd = trainer_ref.weight_decay
                    eps = trainer_ref.eps
                    step_size = lr / (1.0 - b1 ** t)
                    inv_bc2_sqrt = 1.0 / math.sqrt(1.0 - b2 ** t)

                    if st_dev.type != param.device.type:
                        g_cpu = g_raw.to(device=st_dev, dtype=torch.float32).mul_(inv_clip.to(st_dev))
                        del g_raw
                        m_t.mul_(b1).add_(g_cpu, alpha=1.0 - b1)
                        v_t.mul_(b2).addcmul_(g_cpu, g_cpu, value=1.0 - b2)
                        del g_cpu
                        denom = v_t.sqrt().mul_(inv_bc2_sqrt).add_(eps)
                        p_cpu = param.data.to(device=st_dev, dtype=torch.float32)
                        if wd > 0.0 and param.ndim >= 2:
                            p_cpu.mul_(1.0 - lr * wd)
                        p_cpu.addcdiv_(m_t, denom, value=-step_size)
                        param.data.copy_(p_cpu.to(dtype=param.dtype).to(device=param.device))
                        del denom, p_cpu
                        return

                    # Chunk large 2D matrices on MPS to avoid temporary FP32 spikes
                    n0 = int(param.shape[0]) if param.ndim >= 2 else 0
                    chunk = 8192
                    if param.ndim == 2 and n0 > chunk:
                        for r0 in range(0, n0, chunk):
                            r1 = min(n0, r0 + chunk)
                            gc = g_raw[r0:r1].float().mul_(inv_clip)
                            mc = m_t[r0:r1]
                            vc = v_t[r0:r1]
                            mc.mul_(b1).add_(gc, alpha=1.0 - b1)
                            vc.mul_(b2).addcmul_(gc, gc, value=1.0 - b2)
                            denom = vc.sqrt().mul_(inv_bc2_sqrt).add_(eps)
                            pc = param.data[r0:r1].float()
                            if wd > 0.0:
                                pc.mul_(1.0 - lr * wd)
                            pc.addcdiv_(mc, denom, value=-step_size)
                            param.data[r0:r1].copy_(pc.to(param.dtype))
                            del gc, denom, pc
                    else:
                        gf = g_raw.float().mul_(inv_clip)
                        m_t.mul_(b1).add_(gf, alpha=1.0 - b1)
                        v_t.mul_(b2).addcmul_(gf, gf, value=1.0 - b2)
                        denom = v_t.sqrt().mul_(inv_bc2_sqrt).add_(eps)
                        pf = param.data.float()
                        if wd > 0.0 and param.ndim >= 2:
                            pf.mul_(1.0 - lr * wd)
                        pf.addcdiv_(m_t, denom, value=-step_size)
                        param.data.copy_(pf.to(param.dtype))
                        del gf, denom, pf
                    del g_raw

            self._handles.append(p.register_post_accumulate_grad_hook(_hook))

    def set_lr(self, new_lr: float) -> None:
        self.lr = float(new_lr)

    def optimizer_state_bytes(self) -> int:
        return sum(
            int(v.numel()) * int(v.element_size())
            for st in self._states.values()
            for k, v in st.items()
            if k in ("m", "v") and isinstance(v, torch.Tensor)
        )

    def step_batch(self, xb: torch.Tensor, yb: torch.Tensor, vocab_size: int) -> torch.Tensor:
        assert self.model is not None
        logits = _forward_logits(self.model, xb)
        loss = F.cross_entropy(logits.reshape(-1, vocab_size).float(), yb.reshape(-1))
        loss.backward()
        return logits.detach()

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        for r in self._ckpt_restorers:
            r()
        self._ckpt_restorers.clear()
        self._states.clear()
        self.model = None
        gc.collect()
        if self._dev.type == "mps":
            torch.mps.empty_cache()
        elif self._dev.type == "cuda":
            torch.cuda.empty_cache()


class All2DRankScaledOptimizer(torch.optim.Optimizer):
    """Custom all-2D rank-scaled (``sqrt(d_proj / r)``) low-rank + vocab-RMSProp baseline.

    NOTE: This is NOT the canonical ``zhuhanqing/APOLLO`` algorithm (unlike
    :class:`ApolloOptimizer` / :class:`ApolloAll2DOptimizer`). It uses a custom
    ``sqrt(d_proj / r)`` multiplier, direction-aligned momentum gating, and
    per-active-token scalar-``v`` RMSProp on vocabulary matrices without momentum
    carry-over or Fira norm-growth limiting. Kept under a distinct name for honest
    attribution; ``PureApolloOptimizer`` remains exported as a deprecated alias.
    """

    def __init__(
        self,
        named_params: Iterable[tuple[str, nn.Parameter]],
        lr: float = 4e-4,
        rank: int = 32,
        weight_decay: float = 0.05,
        seed: int = 0,
    ) -> None:
        lr_entries: list[tuple[str, nn.Parameter]] = []
        full_p: list[nn.Parameter] = []
        for name, p in named_params:
            if not p.requires_grad:
                continue
            if p.ndim == 2 and min(p.shape) > rank:
                lr_entries.append((name, p))
            else:
                full_p.append(p)
        groups: list[dict[str, Any]] = []
        if lr_entries:
            groups.append(
                {
                    "params": [p for _, p in lr_entries],
                    "names": [n for n, _ in lr_entries],
                    "apollo": True,
                    "lr": lr,
                    "rank": rank,
                    "weight_decay": weight_decay,
                    "seed": seed,
                }
            )
        if full_p:
            groups.append({"params": full_p, "apollo": False, "lr": lr, "weight_decay": weight_decay})
        super().__init__(groups, {})

        for grp in self.param_groups:
            is_ap = bool(grp["apollo"])
            names = grp.get("names", [""] * len(grp["params"]))
            for idx, (nm, p) in enumerate(zip(names, grp["params"])):
                st = self.state[p]
                st["step"] = 0
                if is_ap:
                    rk = int(grp["rank"])
                    ln = nm.lower()
                    is_vocab = ("embed" in ln) or ("lm_head" in ln)
                    left_proj = (p.shape[0] >= p.shape[1]) and (not is_vocab)
                    proj_dim = p.shape[0] if left_proj else p.shape[1]
                    sub_cols = p.shape[1] if left_proj else p.shape[0]
                    gen = torch.Generator(device="cpu").manual_seed(int(grp["seed"]) + 1009 * idx + 7)
                    st["left"] = left_proj
                    st["is_vocab"] = is_vocab
                    st["d_proj"] = int(proj_dim)
                    st["proj"] = (
                        torch.randn((proj_dim, rk), generator=gen, dtype=torch.float32)
                        / math.sqrt(float(rk))
                    ).to(device=p.device, dtype=torch.float16)
                    if is_vocab:
                        st["t_row"] = torch.zeros((sub_cols,), device=p.device, dtype=torch.int32)
                    else:
                        st["m"] = torch.zeros((rk, sub_cols), device=p.device, dtype=torch.float32)
                    st["v"] = torch.zeros((rk, sub_cols), device=p.device, dtype=torch.float32)
                else:
                    st["m"] = torch.zeros_like(p, dtype=torch.float32)
                    st["v"] = torch.zeros_like(p, dtype=torch.float32)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        b1, b2, eps = 0.9, 0.999, 1e-5
        for grp in self.param_groups:
            lr = float(grp["lr"])
            wd = float(grp["weight_decay"])
            is_ap = bool(grp["apollo"])
            for p in grp["params"]:
                if p.grad is None:
                    continue
                g_raw = p.grad.detach()
                st = self.state[p]
                st["step"] += 1
                t = int(st["step"])
                if is_ap:
                    rk = int(grp["rank"])
                    proj_f: torch.Tensor = st["proj"].float()
                    left_proj = bool(st["left"])
                    is_vocab = bool(st.get("is_vocab", False))
                    rk_scale = math.sqrt(float(st["d_proj"]) / float(rk))
                    n0 = int(p.shape[0])
                    if (not left_proj) and n0 > 8192:
                        # Chunked FP32 projection + update for (V=50304, H) vocabulary matrices:
                        # avoids FP16 subnormal underflow in g@P while keeping transient memory <64 MB.
                        chunk = 8192
                        for r0 in range(0, n0, chunk):
                            r1 = min(n0, r0 + chunk)
                            gc = g_raw[r0:r1].float()
                            gs = (gc @ proj_f).T  # (rk, chunk)
                            gn = gs.norm(dim=0, keepdim=True)
                            vc = st["v"][:, r0:r1]
                            if is_vocab:
                                active = gn.squeeze(0) > 1e-12
                                tr_c = st["t_row"][r0:r1]
                                tr_c.add_(active.to(torch.int32))
                                vc[:, active] = vc[:, active].mul(b2).addcmul(
                                    gs[:, active], gs[:, active], value=1.0 - b2
                                )
                                denom_bc = 1.0 - torch.pow(b2, tr_c.clamp_min(1).float()).unsqueeze(0)
                                vh = vc / denom_bc
                                us = gs / (vh.sqrt() + eps)
                            else:
                                vc.mul_(b2).addcmul_(gs, gs, value=1.0 - b2)
                                vh = vc / (1.0 - b2 ** t)
                                mc = st["m"][:, r0:r1]
                                mc.mul_(b1).add_(gs, alpha=1.0 - b1)
                                mh = mc / (1.0 - b1 ** t)
                                dot_c = (mh * gs).sum(dim=0, keepdim=True)
                                mh_eff = torch.where(dot_c >= 0.0, mh, gs)
                                us = mh_eff / (vh.sqrt() + eps)
                            sv = torch.where(
                                gn > 1e-12,
                                rk_scale * (us.norm(dim=0, keepdim=True) / gn.clamp_min(1e-12)),
                                torch.zeros_like(gn),
                            )
                            pc = p.data[r0:r1].float()
                            if wd > 0.0:
                                pc.mul_(1.0 - lr * wd)
                            pc.addcmul_(gc, sv.T, value=-lr)
                            p.data[r0:r1].copy_(pc.to(p.dtype))
                            del gc, gs, vh, us, gn, sv, pc
                        del proj_f
                        continue
                    gf = g_raw.float()
                    g_sub = (proj_f.T @ gf) if left_proj else (gf @ proj_f).T
                    gn = g_sub.norm(dim=0, keepdim=True)
                    if is_vocab:
                        active = gn.squeeze(0) > 1e-12
                        tr_all = st["t_row"]
                        tr_all.add_(active.to(torch.int32))
                        st["v"][:, active] = st["v"][:, active].mul(b2).addcmul(
                            g_sub[:, active], g_sub[:, active], value=1.0 - b2
                        )
                        denom_bc = 1.0 - torch.pow(b2, tr_all.clamp_min(1).float()).unsqueeze(0)
                        vh = st["v"] / denom_bc
                        u_sub = g_sub / (vh.sqrt() + eps)
                    else:
                        st["v"].mul_(b2).addcmul_(g_sub, g_sub, value=1.0 - b2)
                        vh = st["v"] / (1.0 - b2 ** t)
                        st["m"].mul_(b1).add_(g_sub, alpha=1.0 - b1)
                        mh = st["m"] / (1.0 - b1 ** t)
                        dot_c = (mh * g_sub).sum(dim=0, keepdim=True)
                        mh_eff = torch.where(dot_c >= 0.0, mh, g_sub)
                        u_sub = mh_eff / (vh.sqrt() + eps)
                    s_vec = torch.where(
                        gn > 1e-12,
                        rk_scale * (u_sub.norm(dim=0, keepdim=True) / gn.clamp_min(1e-12)),
                        torch.zeros_like(gn),
                    )
                    u_full = (gf * s_vec) if left_proj else (gf * s_vec.T)
                    del proj_f
                else:
                    gf = g_raw.float()
                    st["m"].mul_(b1).add_(gf, alpha=1.0 - b1)
                    st["v"].mul_(b2).addcmul_(gf, gf, value=1.0 - b2)
                    mh = st["m"] / (1.0 - b1 ** t)
                    vh = st["v"] / (1.0 - b2 ** t)
                    u_full = mh / (vh.sqrt() + eps)
                pf = p.data.float()
                if wd > 0.0 and p.ndim >= 2:
                    pf.mul_(1.0 - lr * wd)
                pf.add_(u_full, alpha=-lr)
                p.data.copy_(pf.to(p.dtype))
        return loss


PureApolloOptimizer = All2DRankScaledOptimizer


class WideExpAdamW(torch.optim.Optimizer):
    """Standard AdamW on FP16 parameters using 8-bit FP32-exponent BFloat16 moments + FP32 arithmetic.

    Matches ``bp_adamw_fp16``'s exact 8.0 B/param persistent footprint and global ``clip_grad_norm_``
    while completely eliminating FP16 second-moment underflow (BF16 min normal = 1.18e-38 vs FP16 6.1e-5;
    verified within 0.0004 nats of literal FP32 moments on FineWeb-Edu) without exceeding the 12.12 GiB
    Apple Silicon MPS wired limit on 1B models.
    """

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        lr: float = 4e-4,
        weight_decay: float = 0.05,
        eps: float = 1e-5,
    ) -> None:
        p_list = [p for p in params if p.requires_grad]
        super().__init__(p_list, {"lr": lr, "weight_decay": weight_decay, "eps": eps})
        for p in p_list:
            st = self.state[p]
            st["step"] = 0
            st["m"] = torch.zeros_like(p, dtype=torch.bfloat16)
            st["v"] = torch.zeros_like(p, dtype=torch.bfloat16)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        b1, b2 = 0.9, 0.999
        for grp in self.param_groups:
            lr = float(grp["lr"])
            wd = float(grp["weight_decay"])
            eps = float(grp["eps"])
            for p in grp["params"]:
                if p.grad is None:
                    continue
                g_raw = p.grad.detach()
                st = self.state[p]
                st["step"] += 1
                t = int(st["step"])
                mt: torch.Tensor = st["m"]
                vt: torch.Tensor = st["v"]
                step_sz = lr / (1.0 - b1 ** t)
                inv_bc2 = 1.0 / math.sqrt(1.0 - b2 ** t)
                n0 = int(p.shape[0]) if p.ndim >= 2 else 0
                chunk = 8192
                if p.ndim == 2 and n0 > chunk:
                    for r0 in range(0, n0, chunk):
                        r1 = min(n0, r0 + chunk)
                        gc = g_raw[r0:r1].float()
                        mf = mt[r0:r1].float().mul_(b1).add_(gc, alpha=1.0 - b1)
                        vf = vt[r0:r1].float().mul_(b2).addcmul_(gc, gc, value=1.0 - b2)
                        mt[r0:r1].copy_(mf.to(torch.bfloat16))
                        vt[r0:r1].copy_(vf.to(torch.bfloat16))
                        denom = vf.sqrt().mul_(inv_bc2).add_(eps)
                        pc = p.data[r0:r1].float()
                        if wd > 0.0:
                            pc.mul_(1.0 - lr * wd)
                        pc.addcdiv_(mf, denom, value=-step_sz)
                        p.data[r0:r1].copy_(pc.to(p.dtype))
                        del gc, mf, vf, denom, pc
                else:
                    gf = g_raw.float()
                    mf = mt.float().mul_(b1).add_(gf, alpha=1.0 - b1)
                    vf = vt.float().mul_(b2).addcmul_(gf, gf, value=1.0 - b2)
                    mt.copy_(mf.to(torch.bfloat16))
                    vt.copy_(vf.to(torch.bfloat16))
                    denom = vf.sqrt().mul_(inv_bc2).add_(eps)
                    pf = p.data.float()
                    if wd > 0.0 and p.ndim >= 2:
                        pf.mul_(1.0 - lr * wd)
                    pf.addcdiv_(mf, denom, value=-step_sz)
                    p.data.copy_(pf.to(p.dtype))
                    del gf, mf, vf, denom, pf
        return loss


