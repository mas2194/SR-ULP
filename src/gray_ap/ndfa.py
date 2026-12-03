"""Low-Precision Zero-State Nonlinear Direct Feedback Alignment (NDFA) surrogate engine.

Combines representation-dependent nonlinear surrogate subnetworks (Lin et al., 2026,
arXiv:2610.36718) with Zero-State In-Place Ordered-ULP Stochastic Rounding (SR-ULP) and
parameter-reduction schemes:
- ``ndfa``: per-module/layer 2-layer RMS-normalized nonlinear surrogate ``G_m(h)``.
- ``ndfa_shared``: shared output projection ``(M2, b2)`` across all surrogate slots.
- ``ndfa_rf``: stateless PCG32 Rademacher first projection ``R_m`` (0 B) + learned ``(b1, M2, b2)``.
- Token-factorized 3D surrogates for ``(B, T, D)`` Vision Transformer / MLP-Mixer representations.
"""

from __future__ import annotations

from collections.abc import Callable
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .bool_ap import _make_device_generator
from .kernels import (
    fused_sr_ulp_update_layer,
    metal_fused_sr_ulp_from_grad_group,
    metal_fused_sr_ulp_update_group,
    metal_ndfa_act_and_grad,
    metal_newton_schulz_ortho,
    metal_rms_norm_vjp,
    metal_rms_norm_with_inv,
    parallel_dispatch_tasks,
    resolve_kernel_backend,
)

VALID_NDFA_MODES = ("ndfa", "ndfa_shared", "ndfa_rf")
VALID_NDFA_ACTS = ("silu", "leaky_relu", "sigmoid")
VALID_NDFA_GRANULARITIES = ("module", "layer")
VALID_NDFA_HEAD_MODES = ("auto", "full", "subspace")


def _ndfa_act_and_grad(
    u: Tensor, act: str, leaky_slope: float = 0.05, *, use_metal: bool = False
) -> tuple[Tensor, Tensor]:
    """Compute activation ``s = sigma(u)`` and exact derivative ``ds/du``."""
    if use_metal and u.device.type == "mps" and u.dtype == torch.float16:
        return metal_ndfa_act_and_grad(u, act, leaky_slope)
    uf = u.float()
    if act == "silu":
        sig = torch.sigmoid(uf)
        s = uf * sig
        ds = sig * (1.0 + uf * (1.0 - sig))
        return s, ds
    if act == "leaky_relu":
        s = F.leaky_relu(uf, negative_slope=leaky_slope)
        ds = torch.where(uf > 0.0, 1.0, float(leaky_slope))
        return s, ds
    if act == "sigmoid":
        sig = torch.sigmoid(uf)
        ds = sig * (1.0 - sig)
        return sig, ds
    raise ValueError(f"Unsupported NDFA activation {act!r}; expected one of {VALID_NDFA_ACTS}")


def _rms_norm_with_inv(
    x: Tensor, eps: float = 1e-5, *, use_metal: bool = False
) -> tuple[Tensor, Tensor]:
    """Compute ``(rms_norm(x), rsqrt(mean(x^2) + eps))`` safely in float32."""
    if use_metal and x.device.type == "mps" and x.dtype == torch.float16:
        return metal_rms_norm_with_inv(x, eps=eps)
    xf = x.float()
    r_inv = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    y = (xf * r_inv).to(x.dtype)
    return y, r_inv


def _rms_norm_vjp(
    g: Tensor,
    y: Tensor,
    r_inv: Tensor,
    dt: torch.dtype,
    *,
    use_metal: bool = False,
    pair_mode: bool = False,
) -> Tensor:
    """Exact vector-Jacobian product (transposed Jacobian-vector product) of RMSNorm."""
    if use_metal and g.device.type == "mps" and g.dtype == torch.float16 and y.dtype == torch.float16 and dt == torch.float16:
        return metal_rms_norm_vjp(g, y, r_inv, dt, pair_mode=pair_mode)
    gf = g.float()
    if pair_mode:
        yf = y.unsqueeze(1).float()
        rf = r_inv.unsqueeze(1).float()
    else:
        yf = y.float()
        rf = r_inv.float()
    return ((gf - yf * (gf * yf).mean(dim=-1, keepdim=True)) * rf).to(dt)


# Backward-compatible alias
_rms_norm_jvp_t = _rms_norm_vjp


def _stateless_rademacher(
    rows: int,
    cols: int,
    seed_val: int,
    device: torch.device,
    dtype: torch.dtype,
    scale: float,
) -> Tensor:
    """Synthesize deterministic Rademacher matrix on-the-fly from integer hash (0 B storage)."""
    r_idx = torch.arange(rows, device=device, dtype=torch.int32).unsqueeze(1) + 1
    c_idx = torch.arange(cols, device=device, dtype=torch.int32).unsqueeze(0) + 1
    s = int(seed_val) & 0x7FFFFFFF
    h = ((r_idx * 29943) ^ (c_idx * 17371) ^ s) & 0x7FFFFFFF
    h = ((h ^ (h >> 11)) * 21013 + 12345) & 0x7FFFFFFF
    h = (h ^ (h >> 13)) * 15973 + 98765
    bits = ((h ^ (h >> 15)) & 1).to(dtype) * 2.0 - 1.0
    return bits * scale


def _stateless_rademacher_batched(
    seeds_i32: Tensor,
    rows: int,
    cols: int,
    device: torch.device,
    dtype: torch.dtype,
    scale: float,
) -> Tensor:
    """Synthesize ``(K, rows, cols)`` Rademacher matrices in one batched tensor op."""
    r_idx = (torch.arange(rows, device=device, dtype=torch.int32) + 1).view(1, rows, 1)
    c_idx = (torch.arange(cols, device=device, dtype=torch.int32) + 1).view(1, 1, cols)
    s = seeds_i32.view(-1, 1, 1)
    h = ((r_idx * 29943) ^ (c_idx * 17371) ^ s) & 0x7FFFFFFF
    h = ((h ^ (h >> 11)) * 21013 + 12345) & 0x7FFFFFFF
    h = (h ^ (h >> 13)) * 15973 + 98765
    bits = ((h ^ (h >> 15)) & 1).to(dtype) * 2.0 - 1.0
    return bits * scale


def _stateless_rademacher_codewords(
    indices: Tensor,
    sub_dim: int,
    seed_val: int,
    dtype: torch.dtype,
    scale: float,
) -> Tensor:
    """Synthesize ``(N, sub_dim)`` Rademacher codewords for integer class/token ``indices`` (0 B table)."""
    r_idx = indices.reshape(-1, 1).to(torch.int32) + 1
    c_idx = (torch.arange(sub_dim, device=indices.device, dtype=torch.int32) + 1).unsqueeze(0)
    s = int(seed_val) & 0x7FFFFFFF
    h = ((r_idx * 29943) ^ (c_idx * 17371) ^ s) & 0x7FFFFFFF
    h = ((h ^ (h >> 11)) * 21013 + 12345) & 0x7FFFFFFF
    h = (h ^ (h >> 13)) * 15973 + 98765
    bits = ((h ^ (h >> 15)) & 1).to(dtype) * 2.0 - 1.0
    return bits * scale


def _project_vocab_to_subspace(
    x_vocab: Tensor,
    sub_dim: int,
    seed_val: int,
    out_dtype: torch.dtype,
    *,
    v_chunk: int = 16384,
) -> Tensor:
    """Project ``(N, V)`` tensor into ``(N, sub_dim)`` via chunked stateless Rademacher matrix."""
    n_rows, v_dim = int(x_vocab.shape[0]), int(x_vocab.shape[1])
    dev = x_vocab.device
    scale = 1.0 / math.sqrt(float(sub_dim))
    c_idx = (torch.arange(sub_dim, device=dev, dtype=torch.int32) + 1).unsqueeze(0)
    s = int(seed_val) & 0x7FFFFFFF
    acc = torch.zeros((n_rows, sub_dim), device=dev, dtype=torch.float32)
    gemm_dt = (
        out_dtype
        if out_dtype in (torch.float16, torch.bfloat16, torch.float32)
        else torch.float16
    )
    for v0 in range(0, v_dim, v_chunk):
        v1 = min(v_dim, v0 + v_chunk)
        r_idx = torch.arange(v0 + 1, v1 + 1, device=dev, dtype=torch.int32).unsqueeze(1)
        h = ((r_idx * 29943) ^ (c_idx * 17371) ^ s) & 0x7FFFFFFF
        h = ((h ^ (h >> 11)) * 21013 + 12345) & 0x7FFFFFFF
        h = (h ^ (h >> 13)) * 15973 + 98765
        p_chunk = (((h ^ (h >> 15)) & 1).to(gemm_dt) * 2.0 - 1.0) * scale
        acc.add_((x_vocab[:, v0:v1].to(gemm_dt) @ p_chunk).float())
    return acc.to(out_dtype)


class _SurrogateParam:
    """Low-precision in-place tensor state for an NDFA surrogate parameter (0 B optimizer state)."""

    def __init__(
        self,
        init_f32: Tensor,
        *,
        float_dtype: torch.dtype,
        signed_dtype: torch.dtype,
        mag_mask: int,
        max_finite: float,
        word_bits: int,
        w_max: float,
        rng_seed: int,
    ) -> None:
        self.float_dtype = float_dtype
        self.signed_dtype = signed_dtype
        self.mag_mask = int(mag_mask)
        self.max_finite = float(max_finite)
        self.word_bits = int(word_bits)
        self.w_max = float(w_max)
        dev = init_f32.device

        is_fp8 = word_bits == 8
        if is_fp8:
            self.scale = float(w_max) / self.max_finite
            self.lim = self.max_finite
            storage = (
                (init_f32.float() / self.scale)
                .clamp(-self.max_finite, self.max_finite)
                .to(float_dtype)
            )
        else:
            self.scale = 1.0
            self.lim = min(float(w_max), self.max_finite)
            storage = init_f32.float().clamp(-self.lim, self.lim).to(float_dtype)

        mag_mask_t = torch.tensor(self.mag_mask, device=dev, dtype=signed_dtype)
        lim_lo = torch.tensor([-self.lim], device=dev, dtype=torch.float32).to(float_dtype)
        lim_hi = torch.tensor([self.lim], device=dev, dtype=torch.float32).to(float_dtype)
        s_lo = lim_lo.view(signed_dtype)
        s_hi = lim_hi.view(signed_dtype)
        self.ord_min = int(torch.where(s_lo < 0, s_lo ^ mag_mask_t, s_lo).item())
        self.ord_max = int(torch.where(s_hi < 0, s_hi ^ mag_mask_t, s_hi).item())

        s = storage.view(signed_dtype)
        ord_init = torch.where(s < 0, s ^ mag_mask_t, s).clamp(self.ord_min, self.ord_max)
        s.copy_(torch.where(ord_init < 0, ord_init ^ mag_mask_t, ord_init))
        self.storage: Tensor = storage.contiguous()
        self.mag_mask_t = mag_mask_t
        self.rng = _make_device_generator(rng_seed, dev)

    def effective(self, dtype: torch.dtype) -> Tensor:
        """Decode stored weights into compute ``dtype``."""
        w = self.storage.to(dtype)
        return w * self.scale if self.scale != 1.0 else w

    def storage_bytes(self) -> int:
        return int(self.storage.numel()) * int(self.storage.element_size())

    def param_count(self) -> int:
        return int(self.storage.numel())

    def _rand_f32(self, shape: tuple[int, ...], device: torch.device) -> Tensor:
        u = torch.rand(shape, generator=self.rng, device=self.rng.device, dtype=torch.float32)
        return u if u.device == device else u.to(device)

    def update_sr_ulp(
        self,
        grad: Tensor,
        *,
        lr: float,
        weight_decay: float,
        row_rms_norm: bool = True,
        rms_div: float = 3.0,
        ortho_mode: bool = True,
        ns_steps: int = 4,
    ) -> None:
        """Apply zero-state in-place Ordered-ULP stochastic rounding update from ``grad``."""
        dev = self.storage.device
        shape = tuple(self.storage.shape)
        w_cur = (
            self.storage.to(torch.float32) * self.scale
            if self.scale != 1.0
            else self.storage.to(torch.float32)
        )
        g32 = grad.to(torch.float32)
        lr_use = float(lr)

        if ortho_mode:
            if self.storage.ndim == 2:
                g32 = metal_newton_schulz_ortho(g32, ns_steps=ns_steps)
                aspect = math.sqrt(
                    max(1.0, float(shape[0]) / max(float(shape[1]), 1.0))
                )
                lr_use = float(lr) * 0.22 * aspect
                if self.word_bits == 8:
                    eff_max = 0.12 * self.scale * 448.0 * math.sqrt(float(max(shape)))
                    lr_use = min(lr_use, eff_max)
            else:
                g32 = g32 * torch.rsqrt(g32.square().mean() + 1e-4) * 0.15
                lr_use = float(lr)
        elif row_rms_norm:
            if self.storage.ndim == 2:
                inv_i = 1.0 / max(float(shape[1]), 1.0)
                row_rms = g32.square().mean(dim=1, keepdim=True).sqrt()
                w_rms_lo = 0.35 * math.sqrt(inv_i) if int(shape[1]) > 1024 else 0.03
                w_rms_hi = (
                    2.5 * math.sqrt(inv_i)
                    if int(shape[1]) > 1024
                    else max(2.5 * math.sqrt(inv_i), 0.05)
                )
                w_rms = (
                    w_cur.square()
                    .mean(dim=1, keepdim=True)
                    .sqrt()
                    .clamp(w_rms_lo, w_rms_hi)
                )
                target_r = w_rms / float(rms_div)
                floor_r = target_r * (1.0 / 5.5)
                gain = target_r * torch.rsqrt(row_rms.square() + (floor_r * floor_r) + 1e-12)
                g32 = g32 * gain
            else:
                lr_use = float(lr) * 0.5

        if weight_decay > 0.0 and self.storage.ndim == 2:
            if ortho_mode:
                w_tgt = w_cur + lr_use * g32 - (float(lr) * weight_decay) * w_cur
            elif row_rms_norm:
                w_tgt = w_cur + lr_use * g32 - weight_decay * w_cur
            else:
                g32 = g32 - weight_decay * w_cur
                w_tgt = w_cur + lr_use * g32
        else:
            w_tgt = w_cur + lr_use * g32

        st_tgt = (w_tgt / self.scale if self.scale != 1.0 else w_tgt).clamp(-self.lim, self.lim)

        work_int = torch.int32 if self.word_bits <= 16 else torch.int64
        q0 = st_tgt.to(self.float_dtype)
        s0 = q0.view(self.signed_dtype)
        o0 = torch.where(s0 < 0, s0 ^ self.mag_mask_t, s0).to(work_int)
        v0 = q0.to(torch.float32) * self.scale if self.scale != 1.0 else q0.to(torch.float32)
        diff = (st_tgt * self.scale if self.scale != 1.0 else st_tgt) - v0

        dir_s = torch.where(diff > 0.0, 1, torch.where(diff < 0.0, -1, 0)).to(work_int)
        o1 = (o0 + dir_s).clamp(self.ord_min, self.ord_max)
        o1_sdt = o1.to(self.signed_dtype)
        s1 = torch.where(o1_sdt < 0, o1_sdt ^ self.mag_mask_t, o1_sdt)
        q1 = s1.view(self.float_dtype)
        v1 = q1.to(torch.float32) * self.scale if self.scale != 1.0 else q1.to(torch.float32)

        denom = (v1 - v0).abs().clamp_min(1e-30)
        prob = (diff.abs() / denom).clamp(0.0, 1.0)
        u = self._rand_f32(shape, dev)
        o_new = torch.where(u < prob, o1_sdt, o0.to(self.signed_dtype)).clamp(
            self.ord_min, self.ord_max
        )
        s = self.storage.view(self.signed_dtype)
        s.copy_(torch.where(o_new < 0, o_new ^ self.mag_mask_t, o_new))


def _update_pair_sr_ulp(
    w_param: _SurrogateParam,
    b_param: _SurrogateParam | None,
    e_top: Tensor,
    x_in: Tensor,
    *,
    lr: float,
    weight_decay: float,
    ortho_mode: bool,
    ns_steps: int,
    seed_step: int,
    kernel_backend: str,
    b_grad_override: Tensor | None = None,
) -> None:
    """Update a ``(weight, bias)`` surrogate pair via fused Metal/Triton/CUDA kernel or PyTorch fallback."""
    resolved = resolve_kernel_backend(kernel_backend, w_param.storage.device)
    can_fuse = (
        (resolved == "metal" and w_param.word_bits in (8, 16, 32) and w_param.float_dtype != torch.bfloat16)
        or (resolved in ("triton", "cuda") and w_param.word_bits in (8, 16) and w_param.float_dtype != torch.bfloat16)
    )
    if can_fuse:
        ok = fused_sr_ulp_update_layer(
            w_param.storage,
            b_param.storage if b_param is not None else None,
            e_top,
            x_in,
            lr=lr,
            weight_decay=weight_decay,
            w_scale=w_param.scale,
            b_scale=b_param.scale if b_param is not None else 1.0,
            w_lim=w_param.lim,
            b_lim=b_param.lim if b_param is not None else 1.0,
            w_ord_lims=(w_param.ord_min, w_param.ord_max),
            b_ord_lims=(
                (b_param.ord_min, b_param.ord_max)
                if b_param is not None
                else (-127, 126)
            ),
            seed_step=seed_step,
            x_is_bit1_packed=False,
            row_rms_norm=True,
            rms_div=3.0,
            ortho_mode=ortho_mode,
            ns_steps=ns_steps,
            ortho_step_scale=1.0,
            b_grad_override=b_grad_override,
            backend=resolved,
        )
        if ok:
            return

    bsz = max(float(e_top.shape[0]), 1.0)
    grad_w = (e_top.float().T @ x_in.float()) / bsz
    w_param.update_sr_ulp(
        grad_w,
        lr=lr,
        weight_decay=weight_decay,
        row_rms_norm=True,
        rms_div=3.0,
        ortho_mode=ortho_mode,
        ns_steps=ns_steps,
    )
    if b_param is not None:
        grad_b = (
            b_grad_override.float()
            if b_grad_override is not None
            else e_top.float().mean(dim=0)
        )
        b_param.update_sr_ulp(
            grad_b,
            lr=lr,
            weight_decay=0.0,
            row_rms_norm=True,
            rms_div=3.0,
            ortho_mode=ortho_mode,
            ns_steps=ns_steps,
        )


def _update_pair_group_sr_ulp(
    w_params: list[_SurrogateParam],
    b_params: list[_SurrogateParam | None],
    e_batched: Tensor,
    x_batched: Tensor,
    *,
    lr: float,
    weight_decay: float,
    ortho_mode: bool,
    ns_steps: int,
    seed_steps: list[int],
    kernel_backend: str,
    w_pack: Tensor | None = None,
    b_pack: Tensor | None = None,
) -> None:
    """Update ``K`` same-shape ``(weight, bias)`` surrogate pairs in parallel."""
    k_cnt = len(w_params)
    if k_cnt == 0:
        return
    w0 = w_params[0]
    resolved = resolve_kernel_backend(kernel_backend, w0.storage.device)
    can_fuse_metal = (
        resolved == "metal"
        and w0.word_bits in (8, 16, 32)
        and w0.float_dtype != torch.bfloat16
    )
    if can_fuse_metal and k_cnt >= 2:
        metal_fused_sr_ulp_update_group(
            [w.storage for w in w_params],
            [b.storage if b is not None else None for b in b_params],
            e_batched,
            [x_batched[k] for k in range(k_cnt)],
            lr=lr,
            weight_decay=weight_decay,
            w_scales=[w.scale for w in w_params],
            b_scales=[b.scale if b is not None else 1.0 for b in b_params],
            w_lims=[w.lim for w in w_params],
            b_lims=[b.lim if b is not None else 1.0 for b in b_params],
            w_ord_lims_list=[(w.ord_min, w.ord_max) for w in w_params],
            b_ord_lims_list=[
                (b.ord_min, b.ord_max) if b is not None else (-127, 126) for b in b_params
            ],
            seed_steps=seed_steps,
            row_rms_flags=[True] * k_cnt,
            rms_div=3.0,
            ortho_mode=ortho_mode,
            ns_steps=ns_steps,
            ortho_step_scale=1.0,
            w_pack=w_pack,
            b_pack=b_pack,
        )
        return

    for k in range(k_cnt):
        _update_pair_sr_ulp(
            w_params[k],
            b_params[k],
            e_batched[k],
            x_batched[k],
            lr=lr,
            weight_decay=weight_decay,
            ortho_mode=ortho_mode,
            ns_steps=ns_steps,
            seed_step=seed_steps[k],
            kernel_backend=kernel_backend,
        )


class NDFASurrogateBank:
    """Bank of low-precision zero-state NDFA surrogate subnetworks ``{G_m}``."""

    def __init__(
        self,
        *,
        mode: str,
        rank: int,
        out_dim: int,
        float_dtype: torch.dtype,
        signed_dtype: torch.dtype,
        mag_mask: int,
        max_finite: float,
        word_bits: int,
        act: str = "silu",
        leaky_slope: float = 0.05,
        lr_mult: float = 1.5,
        ortho_mode: bool = True,
        ns_steps: int = 2,
        ortho_interval: int = 1,
        ortho_max_dim: int | None = 2048,
        head_mode: str = "auto",
        subspace_dim: int = 256,
        scale_mult: float = 4.0,
        bias_w_max: float = 2.0,
        kernel_backend: str = "auto",
        seed: int = 0,
    ) -> None:
        if mode not in VALID_NDFA_MODES:
            raise ValueError(f"Unsupported NDFA mode {mode!r}; expected one of {VALID_NDFA_MODES}")
        if act not in VALID_NDFA_ACTS:
            raise ValueError(f"Unsupported NDFA act {act!r}; expected one of {VALID_NDFA_ACTS}")
        if rank < 1:
            raise ValueError(f"ndfa_rank must be >= 1, got {rank}")
        if head_mode not in VALID_NDFA_HEAD_MODES:
            raise ValueError(
                f"Unsupported head_mode {head_mode!r}; expected one of {VALID_NDFA_HEAD_MODES}"
            )
        if int(subspace_dim) < 1:
            raise ValueError(f"subspace_dim must be >= 1, got {subspace_dim}")
        if int(ortho_interval) < 1:
            raise ValueError(f"ortho_interval must be >= 1, got {ortho_interval}")
        if ortho_max_dim is not None and int(ortho_max_dim) < 1:
            raise ValueError(f"ortho_max_dim must be >= 1 or None, got {ortho_max_dim}")

        self.mode = mode
        self.rank = int(rank)
        self.out_dim = int(out_dim)
        self.head_mode = str(head_mode)
        self.subspace_dim = int(subspace_dim)
        self.effective_head_mode = (
            "subspace"
            if (self.head_mode == "subspace" or (self.head_mode == "auto" and self.out_dim > self.subspace_dim))
            else "full"
        )
        self.head_out_dim = (
            self.subspace_dim if self.effective_head_mode == "subspace" else self.out_dim
        )
        self.float_dtype = float_dtype
        self.signed_dtype = signed_dtype
        self.mag_mask = int(mag_mask)
        self.max_finite = float(max_finite)
        self.word_bits = int(word_bits)
        self.act = act
        self.leaky_slope = float(leaky_slope)
        self.lr_mult = float(lr_mult)
        self.ortho_mode = bool(ortho_mode)
        self.ns_steps = int(ns_steps)
        self.ortho_interval = int(ortho_interval)
        self.ortho_max_dim = int(ortho_max_dim) if ortho_max_dim is not None else None
        self.scale_mult = float(scale_mult)
        self.bias_w_max = float(bias_w_max)
        self.kernel_backend = kernel_backend
        self.seed = int(seed)

        # slot key: (slot_idx, d_in, seq_tokens) -> dict of _SurrogateParam / metadata
        self._slots: dict[tuple[int, int, int], dict[str, object]] = {}
        self._shared_head: tuple[_SurrogateParam, _SurrogateParam] | None = None
        self._shared_grad_accum: list[tuple[Tensor, Tensor]] = []
        self._group_packs: dict[tuple[tuple[int, ...], int, int, torch.device, str], dict[str, object]] = {}
        self._packed_slot_ids: set[tuple[int, int, int]] = set()
        self._subspace_seed = (self.seed * 2654435761 + 40503) & 0x7FFFFFFF

    def _effective_use_ortho(self, shape: tuple[int, ...], step_counter: int) -> bool:
        if not self.ortho_mode:
            return False
        if self.ortho_interval > 1 and ((int(step_counter) - 1) % self.ortho_interval != 0):
            return False
        if self.ortho_max_dim is not None and len(shape) == 2 and min(shape) > self.ortho_max_dim:
            return False
        return True

    def _use_metal_elemwise(self, device: torch.device, dt: torch.dtype) -> bool:
        return (
            dt == torch.float16
            and resolve_kernel_backend(self.kernel_backend, device) == "metal"
        )

    def _make_param(
        self,
        init_f32: Tensor,
        w_max: float,
        rng_seed: int,
    ) -> _SurrogateParam:
        return _SurrogateParam(
            init_f32,
            float_dtype=self.float_dtype,
            signed_dtype=self.signed_dtype,
            mag_mask=self.mag_mask,
            max_finite=self.max_finite,
            word_bits=self.word_bits,
            w_max=w_max,
            rng_seed=rng_seed,
        )

    def _init_linear_pair(
        self,
        in_dim: int,
        out_dim: int,
        device: torch.device,
        rng_seed: int,
    ) -> tuple[_SurrogateParam, _SurrogateParam]:
        g_cpu = torch.Generator(device="cpu").manual_seed(rng_seed)
        bound = 1.0 / math.sqrt(max(float(in_dim), 1.0))
        w_init = torch.empty(out_dim, in_dim, dtype=torch.float32).uniform_(
            -bound, bound, generator=g_cpu
        ).to(device)
        b_init = torch.zeros(out_dim, dtype=torch.float32, device=device)
        w_max = max(self.scale_mult / math.sqrt(max(float(in_dim), 1.0)), 2.5 * bound)
        b_max = max(self.bias_w_max, 1.0)
        return (
            self._make_param(w_init, w_max, rng_seed + 11),
            self._make_param(b_init, b_max, rng_seed + 23),
        )

    def _get_or_create_slot(
        self,
        slot_idx: int,
        d_in: int,
        seq_tokens: int,
        device: torch.device,
    ) -> dict[str, object]:
        key = (int(slot_idx), int(d_in), int(seq_tokens))
        slot = self._slots.get(key)
        if slot is not None:
            return slot

        r = self.rank
        slot_seed = self.seed + 10007 * (int(slot_idx) + 1) + 37 * int(d_in)
        slot = {"rf_seed": (slot_seed + 7919) & 0x7FFFFFFF}

        if self.mode == "ndfa_rf":
            slot["m1"] = None
            b1_init = torch.zeros(r, dtype=torch.float32, device=device)
            slot["b1"] = self._make_param(b1_init, max(self.bias_w_max, 1.0), slot_seed + 23)
        else:
            m1, b1 = self._init_linear_pair(d_in, r, device, slot_seed)
            slot["m1"] = m1
            slot["b1"] = b1

        if seq_tokens > 1:
            g_cpu = torch.Generator(device="cpu").manual_seed(slot_seed + 101)
            base = torch.full((r, seq_tokens), 1.0 / float(seq_tokens), dtype=torch.float32)
            jitter = torch.randn((r, seq_tokens), generator=g_cpu, dtype=torch.float32) * (
                0.08 / math.sqrt(float(seq_tokens))
            )
            w_pos_init = (base + jitter).to(device)
            w_pos_max = max(
                self.scale_mult / math.sqrt(float(seq_tokens)),
                2.5 * float(w_pos_init.abs().max().item()),
            )
            slot["w_pos"] = self._make_param(w_pos_init, w_pos_max, slot_seed + 131)
        else:
            slot["w_pos"] = None

        if self.mode == "ndfa_shared":
            if self._shared_head is None:
                self._shared_head = self._init_linear_pair(
                    r, self.head_out_dim, device, self.seed + 999983
                )
            slot["m2"] = self._shared_head[0]
            slot["b2"] = self._shared_head[1]
        else:
            m2, b2 = self._init_linear_pair(r, self.head_out_dim, device, slot_seed + 401)
            slot["m2"] = m2
            slot["b2"] = b2

        self._slots[key] = slot
        return slot

    def _get_or_create_group_pack(
        self,
        slot_indices: list[int],
        slots: list[dict[str, object]],
        d_in: int,
        seq_tokens: int,
        dev: torch.device,
    ) -> dict[str, object] | None:
        """Pack K same-shape slot storages into contiguous ``(K, ...)`` tensors with zero extra RAM."""
        pack_key = (tuple(slot_indices), d_in, seq_tokens, dev, self.mode)
        cached = self._group_packs.get(pack_key)
        if cached is not None:
            return cached

        slot_keys = [(int(s_idx), int(d_in), int(seq_tokens)) for s_idx in slot_indices]
        if any(sk in self._packed_slot_ids for sk in slot_keys) or len(set(slot_keys)) != len(slot_keys):
            return None

        k_cnt = len(slots)
        self._packed_slot_ids.update(slot_keys)

        def _pack_params(params: list[_SurrogateParam]) -> tuple[Tensor, Tensor | float]:
            packed = torch.stack([p.storage for p in params], dim=0).contiguous()
            for k in range(k_cnt):
                params[k].storage = packed[k]
            sc0 = params[0].scale
            if all(p.scale == sc0 for p in params):
                return packed, float(sc0)
            sc_t = torch.tensor(
                [float(p.scale) for p in params], device=dev, dtype=torch.float32
            ).view(k_cnt, *([1] * (packed.ndim - 1)))
            return packed, sc_t

        b1_params: list[_SurrogateParam] = [sl["b1"] for sl in slots]  # type: ignore[misc]
        b1_pack, b1_sc = _pack_params(b1_params)

        pack: dict[str, object] = {"b1_pack": b1_pack, "b1_scale": b1_sc}
        if self.mode == "ndfa_rf":
            pack["rf_seeds"] = torch.tensor(
                [int(sl["rf_seed"]) for sl in slots], device=dev, dtype=torch.int32
            )
            pack["m1_pack"] = None
        else:
            m1_params: list[_SurrogateParam] = [sl["m1"] for sl in slots]  # type: ignore[misc]
            m1_pack, m1_sc = _pack_params(m1_params)
            pack["m1_pack"] = m1_pack
            pack["m1_scale"] = m1_sc

        if self.mode != "ndfa_shared":
            m2_params: list[_SurrogateParam] = [sl["m2"] for sl in slots]  # type: ignore[misc]
            b2_params: list[_SurrogateParam] = [sl["b2"] for sl in slots]  # type: ignore[misc]
            m2_pack, m2_sc = _pack_params(m2_params)
            b2_pack, b2_sc = _pack_params(b2_params)
            pack["m2_pack"] = m2_pack
            pack["m2_scale"] = m2_sc
            pack["b2_pack"] = b2_pack
            pack["b2_scale"] = b2_sc

        if seq_tokens > 1:
            wpos_params: list[_SurrogateParam] = [sl["w_pos"] for sl in slots]  # type: ignore[misc]
            wpos_pack, wpos_sc = _pack_params(wpos_params)
            pack["wpos_pack"] = wpos_pack
            pack["wpos_scale"] = wpos_sc

        self._group_packs[pack_key] = pack
        return pack

    @staticmethod
    def _decode_pack(pack: Tensor, scale: Tensor | float, dt: torch.dtype) -> Tensor:
        w = pack.to(dt)
        if isinstance(scale, Tensor):
            return w * scale.to(dt)
        return w * scale if scale != 1.0 else w

    def _compute_subspace_residual(
        self,
        logits_fb_f: Tensor,
        target_oh_f: Tensor,
        target_idx: Tensor | None,
    ) -> Tensor:
        """Compute local surrogate residual in ``R^{subspace_dim}`` using 0 B stateless codewords."""
        n_rows = int(logits_fb_f.shape[0])
        if target_idx is not None:
            t_idx = target_idx.reshape(-1)
            if int(t_idx.shape[0]) != n_rows and n_rows % max(int(t_idx.shape[0]), 1) == 0:
                t_idx = t_idx.repeat(n_rows // int(t_idx.shape[0]))
            t_code = _stateless_rademacher_codewords(
                t_idx, self.head_out_dim, self._subspace_seed, torch.float32, 1.0
            )
        else:
            t_code = _project_vocab_to_subspace(
                target_oh_f, self.head_out_dim, self._subspace_seed, torch.float32
            )
            if int(t_code.shape[0]) != n_rows and n_rows % max(int(t_code.shape[0]), 1) == 0:
                t_code = t_code.repeat(n_rows // int(t_code.shape[0]), 1)
        return (t_code - torch.tanh(logits_fb_f)) * (1.0 / math.sqrt(float(self.head_out_dim)))

    def _m1_effective(
        self, slot: dict[str, object], d_in: int, device: torch.device, dt: torch.dtype
    ) -> Tensor:
        m1: _SurrogateParam | None = slot["m1"]  # type: ignore[assignment]
        if m1 is not None:
            return m1.effective(dt)
        return _stateless_rademacher(
            self.rank,
            d_in,
            int(slot["rf_seed"]),  # type: ignore[arg-type]
            device,
            dt,
            1.0 / math.sqrt(max(float(d_in), 1.0)),
        )

    def project_and_update(
        self,
        slot_idx: int,
        h_in: Tensor,
        e_global: Tensor | None,
        target_oh_f: Tensor,
        *,
        residual_fn: Callable[[Tensor, Tensor], Tensor],
        error_mode: str,
        lr: float,
        weight_decay: float,
        step_counter: int,
        dt: torch.dtype,
        update_surrogate: bool = True,
        target_idx: Tensor | None = None,
    ) -> Tensor:
        """Compute exact pre-update VJP ``J_{G_m}(h_in)^T @ e_proj`` and update ``G_m`` locally."""
        is_3d = h_in.ndim == 3
        if is_3d:
            b_sz, seq_tokens, d_in = int(h_in.shape[0]), int(h_in.shape[1]), int(h_in.shape[2])
            t_check = int(target_idx.shape[0]) if target_idx is not None else int(target_oh_f.shape[0])
            if t_check != b_sz:
                raise ValueError(
                    f"3D NDFA expects sequence-level target batch {b_sz}, got {t_check}"
                )
        elif h_in.ndim == 2:
            seq_tokens = 1
            d_in = int(h_in.shape[1])
        else:
            raise ValueError(f"Expected 2D or 3D h_in for NDFA, got shape {tuple(h_in.shape)}")

        use_metal = self._use_metal_elemwise(h_in.device, dt)
        slot = self._get_or_create_slot(slot_idx, d_in, seq_tokens, h_in.device)
        m1_eff = self._m1_effective(slot, d_in, h_in.device, dt)
        b1_param: _SurrogateParam = slot["b1"]  # type: ignore[assignment]
        b1_eff = b1_param.effective(dt)
        m2_param: _SurrogateParam = slot["m2"]  # type: ignore[assignment]
        b2_param: _SurrogateParam = slot["b2"]  # type: ignore[assignment]
        m2_eff = m2_param.effective(dt)
        b2_eff = b2_param.effective(dt)
        w_pos_param: _SurrogateParam | None = slot["w_pos"]  # type: ignore[assignment]

        # 1. Forward pass of surrogate subnetwork G_m(h_in)
        h_tilde, r_inv_h = _rms_norm_with_inv(h_in, use_metal=use_metal)
        u = F.linear(h_tilde.to(dt), m1_eff, b1_eff)
        s, ds = _ndfa_act_and_grad(u, self.act, self.leaky_slope, use_metal=use_metal)

        if is_3d:
            assert w_pos_param is not None
            w_pos_eff = w_pos_param.effective(dt)
            z_pool = torch.einsum("btr,rt->br", s.to(dt), w_pos_eff)
            feat_tilde, r_inv_f = _rms_norm_with_inv(z_pool, use_metal=use_metal)
        else:
            w_pos_eff = None
            feat_tilde, r_inv_f = _rms_norm_with_inv(s.to(dt), use_metal=use_metal)

        logits_fb = F.linear(feat_tilde.to(dt), m2_eff, b2_eff)

        # 2. Local surrogate residual e_fb
        if self.effective_head_mode == "subspace":
            e_fb_hid = self._compute_subspace_residual(logits_fb.float(), target_oh_f, target_idx)
        else:
            e_fb = residual_fn(logits_fb.float(), target_oh_f)
            if error_mode == "mse":
                e_fb_hid = e_fb * (1.0 / math.sqrt(max(float(e_fb.shape[-1]), 1.0)))
            else:
                e_fb_hid = e_fb

        # 3. Exact pre-update VJP J_{G_m}(h_in)^T @ e_proj (merged with e_fb when updating)
        if e_global is not None and self.effective_head_mode == "subspace":
            e_global_eff = _project_vocab_to_subspace(
                e_global, self.head_out_dim, self._subspace_seed, dt
            )
        else:
            e_global_eff = e_global

        e_proj = e_fb_hid if e_global_eff is None else e_global_eff
        e_proj_dt = e_proj.to(dt)
        e_fb_dt = e_fb_hid.to(dt)
        merge_vjp = update_surrogate and (e_global_eff is not None)

        if merge_vjp:
            e_cat = torch.cat([e_proj_dt, e_fb_dt], dim=0)
            g_ft_cat = e_cat @ m2_eff
            n_b = int(e_proj_dt.shape[0])
            g_f_pair = _rms_norm_vjp(
                g_ft_cat.view(1, 2, n_b, self.rank),
                feat_tilde.unsqueeze(0),
                r_inv_f.unsqueeze(0),
                dt,
                use_metal=use_metal,
                pair_mode=True,
            ).squeeze(0)  # (2, B, R)
            g_f = g_f_pair[0]
            g_fb_f = g_f_pair[1]
            if is_3d:
                assert w_pos_eff is not None
                g_s_pair = g_f_pair.unsqueeze(2) * w_pos_eff.T.unsqueeze(0).unsqueeze(0)
            else:
                g_s_pair = g_f_pair
            g_u_pair = (g_s_pair.float() * ds.unsqueeze(0)).to(dt)
            g_u = g_u_pair[0]
            g_fb_u = g_u_pair[1]
        else:
            g_ft = e_proj_dt @ m2_eff
            g_f = _rms_norm_vjp(g_ft, feat_tilde, r_inv_f, dt, use_metal=use_metal)
            if is_3d:
                assert w_pos_eff is not None
                g_s = g_f.unsqueeze(1) * w_pos_eff.T.unsqueeze(0)
            else:
                g_s = g_f
            g_u = (g_s.float() * ds).to(dt)
            g_fb_f = g_f
            g_fb_u = g_u

        g_ht = torch.matmul(g_u, m1_eff)
        vjp_h = _rms_norm_vjp(g_ht, h_tilde, r_inv_h, dt, use_metal=use_metal)

        # 4. Update surrogate parameters with zero-state SR-ULP (using local e_fb, never e_global)
        if update_surrogate:
            lr_fb = float(lr) * self.lr_mult
            seed_slot = (
                self.seed * 1315423911
                + int(step_counter) * 2654435761
                + int(slot_idx) * 97531
                + 5557
            ) & 0x7FFFFFFF

            feat_dt = feat_tilde.to(dt)
            if self.mode == "ndfa_shared":
                self._shared_grad_accum.append((e_fb_dt, feat_dt))
            else:
                use_ortho_m2 = self._effective_use_ortho(
                    tuple(m2_param.storage.shape), step_counter
                )
                _update_pair_sr_ulp(
                    m2_param,
                    b2_param,
                    e_fb_dt,
                    feat_dt,
                    lr=lr_fb,
                    weight_decay=weight_decay,
                    ortho_mode=use_ortho_m2,
                    ns_steps=self.ns_steps,
                    seed_step=seed_slot + 1,
                    kernel_backend=self.kernel_backend,
                )

            if is_3d:
                assert w_pos_param is not None
                b_cnt = max(float(g_fb_f.shape[0]), 1.0)
                grad_wpos = torch.einsum("br,btr->rt", g_fb_f.float(), s.float()) / b_cnt
                use_ortho_wp = self._effective_use_ortho(
                    tuple(w_pos_param.storage.shape), step_counter
                )
                w_pos_param.update_sr_ulp(
                    grad_wpos,
                    lr=lr_fb,
                    weight_decay=weight_decay,
                    row_rms_norm=True,
                    rms_div=3.0,
                    ortho_mode=use_ortho_wp,
                    ns_steps=self.ns_steps,
                )

            m1_param: _SurrogateParam | None = slot["m1"]  # type: ignore[assignment]
            g_fb_u_2d = g_fb_u.reshape(-1, self.rank)
            h_tilde_2d = h_tilde.reshape(-1, d_in).to(dt)
            if m1_param is not None:
                use_ortho_m1 = self._effective_use_ortho(
                    tuple(m1_param.storage.shape), step_counter
                )
                _update_pair_sr_ulp(
                    m1_param,
                    b1_param,
                    g_fb_u_2d,
                    h_tilde_2d,
                    lr=lr_fb,
                    weight_decay=weight_decay,
                    ortho_mode=use_ortho_m1,
                    ns_steps=self.ns_steps,
                    seed_step=seed_slot + 2,
                    kernel_backend=self.kernel_backend,
                )
            else:
                b1_param.update_sr_ulp(
                    g_fb_u_2d.float().mean(dim=0),
                    lr=lr_fb,
                    weight_decay=0.0,
                    row_rms_norm=True,
                    rms_div=3.0,
                    ortho_mode=self._effective_use_ortho((self.rank,), step_counter),
                    ns_steps=self.ns_steps,
                )

        return vjp_h

    def _project_and_update_same_shape_group(
        self,
        slot_indices: list[int],
        h_list: list[Tensor],
        e_global: Tensor | None,
        target_oh_f: Tensor,
        *,
        residual_fn: Callable[[Tensor, Tensor], Tensor],
        error_mode: str,
        lr: float,
        weight_decay: float,
        step_counter: int,
        dt: torch.dtype,
        update_surrogate: bool = True,
        target_idx: Tensor | None = None,
    ) -> list[Tensor]:
        """Batched forward, exact pre-update VJP, and parallel SR-ULP update for ``K`` same-shape slots."""
        k_cnt = len(slot_indices)
        h0 = h_list[0]
        dev = h0.device
        use_metal = self._use_metal_elemwise(dev, dt)
        is_3d = h0.ndim == 3
        if is_3d:
            b_sz, seq_tokens, d_in = int(h0.shape[0]), int(h0.shape[1]), int(h0.shape[2])
        else:
            b_sz, seq_tokens, d_in = int(h0.shape[0]), 1, int(h0.shape[1])

        slots = [
            self._get_or_create_slot(s_idx, d_in, seq_tokens, dev) for s_idx in slot_indices
        ]
        pack = self._get_or_create_group_pack(slot_indices, slots, d_in, seq_tokens, dev)

        b1_params: list[_SurrogateParam] = [sl["b1"] for sl in slots]  # type: ignore[misc]
        m2_params: list[_SurrogateParam] = [sl["m2"] for sl in slots]  # type: ignore[misc]
        b2_params: list[_SurrogateParam] = [sl["b2"] for sl in slots]  # type: ignore[misc]

        if pack is not None:
            m1_pack: Tensor | None = pack["m1_pack"]  # type: ignore[assignment]
            b1_pack: Tensor = pack["b1_pack"]  # type: ignore[assignment]
            if m1_pack is not None:
                m1_eff_b = self._decode_pack(m1_pack, pack["m1_scale"], dt)  # type: ignore[arg-type]
            else:
                rf_seeds: Tensor = pack["rf_seeds"]  # type: ignore[assignment]
                m1_eff_b = _stateless_rademacher_batched(
                    rf_seeds, self.rank, d_in, dev, dt, 1.0 / math.sqrt(max(float(d_in), 1.0))
                )
            b1_eff_b = self._decode_pack(b1_pack, pack["b1_scale"], dt)  # type: ignore[arg-type]

            if self.mode == "ndfa_shared":
                m2_shared_eff = m2_params[0].effective(dt)
                b2_shared_eff = b2_params[0].effective(dt)
                m2_eff_b: Tensor | None = None
                m2_pack: Tensor | None = None
                b2_pack: Tensor | None = None
            else:
                m2_shared_eff = None
                b2_shared_eff = None
                m2_pack = pack["m2_pack"]  # type: ignore[assignment]
                b2_pack = pack["b2_pack"]  # type: ignore[assignment]
                m2_eff_b = self._decode_pack(m2_pack, pack["m2_scale"], dt)  # type: ignore[arg-type]
                b2_eff_b = self._decode_pack(b2_pack, pack["b2_scale"], dt)  # type: ignore[arg-type]
        else:
            m1_pack = None
            b1_pack = None  # type: ignore[assignment]
            m2_pack = None
            b2_pack = None
            m1_eff_b = torch.stack(
                [self._m1_effective(sl, d_in, dev, dt) for sl in slots], dim=0
            )
            b1_eff_b = torch.stack([p.effective(dt) for p in b1_params], dim=0)
            if self.mode == "ndfa_shared":
                m2_shared_eff = m2_params[0].effective(dt)
                b2_shared_eff = b2_params[0].effective(dt)
                m2_eff_b = None
            else:
                m2_shared_eff = None
                b2_shared_eff = None
                m2_eff_b = torch.stack([p.effective(dt) for p in m2_params], dim=0)
                b2_eff_b = torch.stack([p.effective(dt) for p in b2_params], dim=0)

        # 1. Batched forward pass of G_m(h_m) across all K slots
        h_b = torch.stack(h_list, dim=0)  # (K, B, D) or (K, B, T, D)
        h_tilde_b, r_inv_h_b = _rms_norm_with_inv(h_b, use_metal=use_metal)
        h_tilde_2d_b = h_tilde_b.reshape(k_cnt, -1, d_in).to(dt)  # (K, B*T, D)
        u_2d_b = torch.bmm(h_tilde_2d_b, m1_eff_b.transpose(1, 2)) + b1_eff_b.unsqueeze(1)
        u_b = u_2d_b.view(k_cnt, b_sz, seq_tokens, self.rank) if is_3d else u_2d_b
        s_b, ds_b = _ndfa_act_and_grad(u_b, self.act, self.leaky_slope, use_metal=use_metal)

        if is_3d:
            w_pos_params: list[_SurrogateParam] = [sl["w_pos"] for sl in slots]  # type: ignore[misc]
            if pack is not None and "wpos_pack" in pack:
                wpos_pack: Tensor | None = pack["wpos_pack"]  # type: ignore[assignment]
                assert wpos_pack is not None
                w_pos_eff_b = self._decode_pack(wpos_pack, pack["wpos_scale"], dt)  # type: ignore[arg-type]
            else:
                wpos_pack = None
                w_pos_eff_b = torch.stack([p.effective(dt) for p in w_pos_params], dim=0)
            z_pool_b = torch.einsum("kbtr,krt->kbr", s_b.to(dt), w_pos_eff_b)
            feat_tilde_b, r_inv_f_b = _rms_norm_with_inv(z_pool_b, use_metal=use_metal)
        else:
            w_pos_params = []
            wpos_pack = None
            w_pos_eff_b = None
            feat_tilde_b, r_inv_f_b = _rms_norm_with_inv(s_b.to(dt), use_metal=use_metal)

        feat_dt_b = feat_tilde_b.to(dt)  # (K, B, R)
        if self.mode == "ndfa_shared":
            assert m2_shared_eff is not None and b2_shared_eff is not None
            logits_fb_b = F.linear(feat_dt_b, m2_shared_eff, b2_shared_eff)  # (K, B, C_eff)
        else:
            assert m2_eff_b is not None
            logits_fb_b = torch.bmm(feat_dt_b, m2_eff_b.transpose(1, 2)) + b2_eff_b.unsqueeze(1)

        # 2. Batched local surrogate residual e_fb
        c_dim = int(logits_fb_b.shape[-1])
        if self.effective_head_mode == "subspace":
            e_fb_hid_b = self._compute_subspace_residual(
                logits_fb_b.float().reshape(k_cnt * b_sz, c_dim), target_oh_f, target_idx
            ).view(k_cnt, b_sz, c_dim)
        else:
            tgt_rep = target_oh_f.unsqueeze(0).expand(k_cnt, b_sz, c_dim).reshape(k_cnt * b_sz, c_dim)
            e_fb_b = residual_fn(logits_fb_b.float().reshape(k_cnt * b_sz, c_dim), tgt_rep).view(
                k_cnt, b_sz, c_dim
            )
            if error_mode == "mse":
                e_fb_hid_b = e_fb_b * (1.0 / math.sqrt(max(float(c_dim), 1.0)))
            else:
                e_fb_hid_b = e_fb_b

        # 3. Exact pre-update VJP J_{G_m}(h_m)^T @ e_proj (merged with e_fb when updating)
        if e_global is not None and self.effective_head_mode == "subspace":
            e_global_eff = _project_vocab_to_subspace(
                e_global, self.head_out_dim, self._subspace_seed, dt
            )
        else:
            e_global_eff = e_global

        e_fb_dt_b = e_fb_hid_b.to(dt)
        if e_global_eff is None:
            e_proj_dt_b = e_fb_dt_b
        else:
            e_proj_dt_b = e_global_eff.to(dt).unsqueeze(0).expand(k_cnt, b_sz, c_dim).contiguous()

        merge_vjp = update_surrogate and (e_global_eff is not None)
        if merge_vjp:
            e_pair_b = torch.cat([e_proj_dt_b, e_fb_dt_b], dim=1)  # (K, 2*B, C_eff)
            if self.mode == "ndfa_shared":
                assert m2_shared_eff is not None
                g_ft_pair = torch.matmul(e_pair_b, m2_shared_eff).view(k_cnt, 2, b_sz, self.rank)
            else:
                assert m2_eff_b is not None
                g_ft_pair = torch.bmm(e_pair_b, m2_eff_b).view(k_cnt, 2, b_sz, self.rank)
            g_f_pair = _rms_norm_vjp(
                g_ft_pair,
                feat_tilde_b,
                r_inv_f_b,
                dt,
                use_metal=use_metal,
                pair_mode=True,
            )  # (K, 2, B, R)
            if is_3d:
                assert w_pos_eff_b is not None
                g_s_pair = g_f_pair.unsqueeze(3) * w_pos_eff_b.transpose(1, 2).unsqueeze(1).unsqueeze(2)
            else:
                g_s_pair = g_f_pair
            g_u_pair = (g_s_pair.float() * ds_b.unsqueeze(1)).to(dt)
            g_u_b = g_u_pair[:, 0]
            g_fb_u_b = g_u_pair[:, 1]
            g_fb_f_b = g_f_pair[:, 1]
        else:
            if self.mode == "ndfa_shared":
                assert m2_shared_eff is not None
                g_ft_b = torch.matmul(e_proj_dt_b, m2_shared_eff)
            else:
                assert m2_eff_b is not None
                g_ft_b = torch.bmm(e_proj_dt_b, m2_eff_b)

            g_f_b = _rms_norm_vjp(g_ft_b, feat_tilde_b, r_inv_f_b, dt, use_metal=use_metal)
            if is_3d:
                assert w_pos_eff_b is not None
                g_s_b = g_f_b.unsqueeze(2) * w_pos_eff_b.transpose(1, 2).unsqueeze(1)
            else:
                g_s_b = g_f_b
            g_u_b = (g_s_b.float() * ds_b).to(dt)
            g_fb_u_b = g_u_b
            g_fb_f_b = g_f_b

        g_u_2d_b = g_u_b.reshape(k_cnt, -1, self.rank)
        g_ht_2d_b = torch.bmm(g_u_2d_b, m1_eff_b)
        g_ht_b = g_ht_2d_b.view(k_cnt, b_sz, seq_tokens, d_in) if is_3d else g_ht_2d_b
        vjp_h_b = _rms_norm_vjp(g_ht_b, h_tilde_b, r_inv_h_b, dt, use_metal=use_metal)

        # 4. Batched parallel SR-ULP updates for surrogate parameters
        if update_surrogate:
            lr_fb = float(lr) * self.lr_mult
            seed_slots = [
                (
                    self.seed * 1315423911
                    + int(step_counter) * 2654435761
                    + int(s_idx) * 97531
                    + 5557
                )
                & 0x7FFFFFFF
                for s_idx in slot_indices
            ]

            if self.mode == "ndfa_shared":
                self._shared_grad_accum.append(
                    (e_fb_dt_b.reshape(k_cnt * b_sz, c_dim), feat_dt_b.reshape(k_cnt * b_sz, self.rank))
                )
            else:
                use_ortho_m2 = self._effective_use_ortho(
                    tuple(m2_params[0].storage.shape), step_counter
                )
                _update_pair_group_sr_ulp(
                    m2_params,
                    b2_params,  # type: ignore[arg-type]
                    e_fb_dt_b,
                    feat_dt_b,
                    lr=lr_fb,
                    weight_decay=weight_decay,
                    ortho_mode=use_ortho_m2,
                    ns_steps=self.ns_steps,
                    seed_steps=[s + 1 for s in seed_slots],
                    kernel_backend=self.kernel_backend,
                    w_pack=m2_pack,
                    b_pack=b2_pack,
                )

            if is_3d:
                b_cnt = max(float(b_sz), 1.0)
                grad_wpos_b = torch.einsum("kbr,kbtr->krt", g_fb_f_b.float(), s_b.float())
                use_ortho_wp = self._effective_use_ortho(
                    tuple(w_pos_params[0].storage.shape), step_counter
                )
                w0_p = w_pos_params[0]
                resolved_wp = resolve_kernel_backend(self.kernel_backend, w0_p.storage.device)
                if (
                    resolved_wp == "metal"
                    and k_cnt >= 2
                    and w0_p.word_bits in (8, 16, 32)
                    and w0_p.float_dtype != torch.bfloat16
                ):
                    g_wpos_in = (grad_wpos_b / b_cnt) if use_ortho_wp else grad_wpos_b
                    metal_fused_sr_ulp_from_grad_group(
                        [p.storage for p in w_pos_params],
                        [None] * k_cnt,
                        g_wpos_in,
                        None,
                        lr=lr_fb,
                        weight_decay=weight_decay,
                        w_scales=[p.scale for p in w_pos_params],
                        b_scales=[1.0] * k_cnt,
                        w_lims=[p.lim for p in w_pos_params],
                        b_lims=[1.0] * k_cnt,
                        w_ord_lims_list=[(p.ord_min, p.ord_max) for p in w_pos_params],
                        b_ord_lims_list=[(-127, 126)] * k_cnt,
                        seed_steps=[s + 3 for s in seed_slots],
                        row_rms_flags=[True] * k_cnt,
                        rms_div=3.0,
                        ortho_mode=use_ortho_wp,
                        ns_steps=self.ns_steps,
                        ortho_step_scale=1.0,
                        grad_divisor=b_cnt,
                        w_pack=wpos_pack,
                        b_pack=None,
                    )
                else:
                    grad_wpos_mean = grad_wpos_b / b_cnt
                    for k in range(k_cnt):
                        w_pos_params[k].update_sr_ulp(
                            grad_wpos_mean[k],
                            lr=lr_fb,
                            weight_decay=weight_decay,
                            row_rms_norm=True,
                            rms_div=3.0,
                            ortho_mode=use_ortho_wp,
                            ns_steps=self.ns_steps,
                        )

            g_fb_u_2d_b = g_fb_u_b.reshape(k_cnt, -1, self.rank)
            if self.mode != "ndfa_rf":
                m1_params: list[_SurrogateParam] = [sl["m1"] for sl in slots]  # type: ignore[misc]
                use_ortho_m1 = self._effective_use_ortho(
                    tuple(m1_params[0].storage.shape), step_counter
                )
                _update_pair_group_sr_ulp(
                    m1_params,
                    b1_params,  # type: ignore[arg-type]
                    g_fb_u_2d_b,
                    h_tilde_2d_b,
                    lr=lr_fb,
                    weight_decay=weight_decay,
                    ortho_mode=use_ortho_m1,
                    ns_steps=self.ns_steps,
                    seed_steps=[s + 2 for s in seed_slots],
                    kernel_backend=self.kernel_backend,
                    w_pack=m1_pack,
                    b_pack=b1_pack if pack is not None else None,
                )
            else:
                b1_grads = g_fb_u_2d_b.float().mean(dim=1)
                use_ortho_b1 = self._effective_use_ortho((self.rank,), step_counter)
                for k in range(k_cnt):
                    b1_params[k].update_sr_ulp(
                        b1_grads[k],
                        lr=lr_fb,
                        weight_decay=0.0,
                        row_rms_norm=True,
                        rms_div=3.0,
                        ortho_mode=use_ortho_b1,
                        ns_steps=self.ns_steps,
                    )

        return [vjp_h_b[k] for k in range(k_cnt)]

    def project_and_update_batched(
        self,
        slot_indices: list[int],
        h_list: list[Tensor],
        e_global: Tensor | None,
        target_oh_f: Tensor,
        *,
        residual_fn: Callable[[Tensor, Tensor], Tensor],
        error_mode: str,
        lr: float,
        weight_decay: float,
        step_counter: int,
        dt: torch.dtype,
        update_surrogate: bool = True,
        layer_parallel: bool = True,
        num_streams: int = 4,
        target_idx: Tensor | None = None,
    ) -> list[Tensor]:
        """Execute ``project_and_update`` across multiple independent slots in parallel.

        Groups slots sharing identical input shape into single batched GPU/AMX passes, and
        dispatches heterogeneous groups/singletons concurrently across MPS/CUDA streams or CPU threads.
        """
        n_slots = len(slot_indices)
        if n_slots == 0:
            return []
        if not layer_parallel or n_slots == 1:
            return [
                self.project_and_update(
                    slot_indices[i],
                    h_list[i],
                    e_global,
                    target_oh_f,
                    residual_fn=residual_fn,
                    error_mode=error_mode,
                    lr=lr,
                    weight_decay=weight_decay,
                    step_counter=step_counter,
                    dt=dt,
                    update_surrogate=update_surrogate,
                    target_idx=target_idx,
                )
                for i in range(n_slots)
            ]

        # Group slots by exact input tensor shape
        groups: dict[tuple[int, ...], list[int]] = {}
        for pos, h in enumerate(h_list):
            groups.setdefault(tuple(int(s) for s in h.shape), []).append(pos)

        results: list[Tensor | None] = [None] * n_slots
        dev = h_list[0].device
        zero_t = torch.zeros((), dtype=torch.int64, device=dev)

        if len(groups) == 1:
            only_positions = next(iter(groups.values()))
            grp_out = self._project_and_update_same_shape_group(
                [slot_indices[p] for p in only_positions],
                [h_list[p] for p in only_positions],
                e_global,
                target_oh_f,
                residual_fn=residual_fn,
                error_mode=error_mode,
                lr=lr,
                weight_decay=weight_decay,
                step_counter=step_counter,
                dt=dt,
                update_surrogate=update_surrogate,
                target_idx=target_idx,
            )
            return grp_out

        # Heterogeneous shapes: batch each K>=2 group and run groups concurrently across streams
        tasks: list[Callable[[], tuple[Tensor, int]]] = []
        for positions in groups.values():
            if len(positions) >= 2:
                def _make_grp(pos_list: list[int]) -> Callable[[], tuple[Tensor, int]]:
                    def _run() -> tuple[Tensor, int]:
                        outs = self._project_and_update_same_shape_group(
                            [slot_indices[p] for p in pos_list],
                            [h_list[p] for p in pos_list],
                            e_global,
                            target_oh_f,
                            residual_fn=residual_fn,
                            error_mode=error_mode,
                            lr=lr,
                            weight_decay=weight_decay,
                            step_counter=step_counter,
                            dt=dt,
                            update_surrogate=update_surrogate,
                            target_idx=target_idx,
                        )
                        for p, o in zip(pos_list, outs):
                            results[p] = o
                        return zero_t, 0
                    return _run
                tasks.append(_make_grp(positions))
            else:
                p0 = positions[0]
                def _make_single(p_idx: int) -> Callable[[], tuple[Tensor, int]]:
                    def _run() -> tuple[Tensor, int]:
                        results[p_idx] = self.project_and_update(
                            slot_indices[p_idx],
                            h_list[p_idx],
                            e_global,
                            target_oh_f,
                            residual_fn=residual_fn,
                            error_mode=error_mode,
                            lr=lr,
                            weight_decay=weight_decay,
                            step_counter=step_counter,
                            dt=dt,
                            update_surrogate=update_surrogate,
                            target_idx=target_idx,
                        )
                        return zero_t, 0
                    return _run
                tasks.append(_make_single(p0))

        parallel_dispatch_tasks(
            tasks,
            device=dev,
            layer_parallel=layer_parallel,
            num_streams=num_streams,
        )
        return [r for r in results if r is not None]

    @torch.no_grad()
    def predict_slot(
        self,
        slot_idx: int,
        h_in: Tensor,
        dt: torch.dtype | None = None,
    ) -> Tensor:
        """Pure inference forward pass of surrogate ``G_m(h_in)`` for dynamic early-exit."""
        is_3d = h_in.ndim == 3
        if is_3d:
            seq_tokens = int(h_in.shape[1])
            d_in = int(h_in.shape[2])
        elif h_in.ndim == 2:
            seq_tokens = 1
            d_in = int(h_in.shape[1])
        else:
            raise ValueError(f"Expected 2D or 3D h_in for NDFA predict_slot, got {tuple(h_in.shape)}")

        key = (int(slot_idx), int(d_in), int(seq_tokens))
        slot = self._slots.get(key)
        if slot is None:
            raise RuntimeError(
                f"NDFA surrogate slot {key} has not been initialized/trained yet."
            )

        use_dt = (
            dt
            if dt is not None
            else (
                h_in.dtype
                if h_in.dtype in (torch.float16, torch.bfloat16, torch.float32)
                else torch.float16
            )
        )
        m1_eff = self._m1_effective(slot, d_in, h_in.device, use_dt)
        b1_param: _SurrogateParam = slot["b1"]  # type: ignore[assignment]
        b1_eff = b1_param.effective(use_dt)
        m2_param: _SurrogateParam = slot["m2"]  # type: ignore[assignment]
        b2_param: _SurrogateParam = slot["b2"]  # type: ignore[assignment]
        m2_eff = m2_param.effective(use_dt)
        b2_eff = b2_param.effective(use_dt)
        w_pos_param: _SurrogateParam | None = slot["w_pos"]  # type: ignore[assignment]

        h_tilde, _ = _rms_norm_with_inv(h_in)
        u = F.linear(h_tilde.to(use_dt), m1_eff, b1_eff)
        s, _ = _ndfa_act_and_grad(u, self.act, self.leaky_slope)
        if is_3d:
            assert w_pos_param is not None
            w_pos_eff = w_pos_param.effective(use_dt)
            z_pool = torch.einsum("btr,rt->br", s.to(use_dt), w_pos_eff)
            feat_tilde, _ = _rms_norm_with_inv(z_pool)
        else:
            feat_tilde, _ = _rms_norm_with_inv(s)
        return F.linear(feat_tilde.to(use_dt), m2_eff, b2_eff)

    def flush_shared_updates(
        self,
        *,
        lr: float,
        weight_decay: float,
        step_counter: int,
    ) -> None:
        """Apply one averaged SR-ULP step to the shared output projection in ``ndfa_shared`` mode."""
        if self.mode != "ndfa_shared" or self._shared_head is None or not self._shared_grad_accum:
            self._shared_grad_accum.clear()
            return

        m2_param, b2_param = self._shared_head
        # Concatenating across K slots and dividing the outer product by K*B gives the exact mean gradient
        e_raw = torch.cat([e for e, _ in self._shared_grad_accum], dim=0)
        f_cat = torch.cat([f for _, f in self._shared_grad_accum], dim=0)
        self._shared_grad_accum.clear()

        seed_shared = (
            self.seed * 1315423911 + int(step_counter) * 2654435761 + 888887
        ) & 0x7FFFFFFF
        _update_pair_sr_ulp(
            m2_param,
            b2_param,
            e_raw,
            f_cat,
            lr=float(lr) * self.lr_mult,
            weight_decay=weight_decay,
            ortho_mode=self._effective_use_ortho(tuple(m2_param.storage.shape), step_counter),
            ns_steps=self.ns_steps,
            seed_step=seed_shared,
            kernel_backend=self.kernel_backend,
        )

    def memory_bytes(self) -> int:
        """Return total persistent storage bytes across all NDFA surrogate parameters."""
        total = 0
        if self._shared_head is not None:
            total += self._shared_head[0].storage_bytes() + self._shared_head[1].storage_bytes()
        for slot in self._slots.values():
            for k in ("m1", "b1", "w_pos"):
                p = slot.get(k)
                if isinstance(p, _SurrogateParam):
                    total += p.storage_bytes()
            if self.mode != "ndfa_shared":
                for k in ("m2", "b2"):
                    p = slot.get(k)
                    if isinstance(p, _SurrogateParam):
                        total += p.storage_bytes()
        return total

    def param_count(self) -> int:
        """Return total number of learnable NDFA surrogate parameters."""
        total = 0
        if self._shared_head is not None:
            total += self._shared_head[0].param_count() + self._shared_head[1].param_count()
        for slot in self._slots.values():
            for k in ("m1", "b1", "w_pos"):
                p = slot.get(k)
                if isinstance(p, _SurrogateParam):
                    total += p.param_count()
            if self.mode != "ndfa_shared":
                for k in ("m2", "b2"):
                    p = slot.get(k)
                    if isinstance(p, _SurrogateParam):
                        total += p.param_count()
        return total


class TDNDFASurrogateBank:
    """Layer-parallel bilinear-gated TD-NDFA surrogate bank for residual Transformers.

    Predicts block-input error residuals relative to the broadcast top-anchor signal ``e_top``:
        ``e_tilde_l = e_top + ||e_top||_rms * alpha_max * tanh( (silu(h_tilde @ W_l) * ((e_top / ||e_top||_rms) @ V_l)) @ U_l )``
    with ``U_l`` initialized to zero so step-0 exactly reproduces ``skip_sdfa``. Every training step,
    all ``L`` blocks execute 1-hop local VJPs completely in parallel, and each surrogate slot ``l < L-1``
    updates toward a spectral-cone-contracted 1-hop Bellman bootstrap target satisfying
    ``gamma_eff + beta_r * sigma_hat <= rho < 1``.
    """

    def __init__(
        self,
        *,
        n_blocks: int,
        hidden_dim: int,
        rank: int = 64,
        lr_td: float = 2e-3,
        gamma: float = 0.80,
        rho: float = 0.85,
        tau_r: float = 0.45,
        alpha_max: float = 0.65,
        device: torch.device,
        seed: int = 0,
    ) -> None:
        self.n_slots = max(int(n_blocks) - 1, 0)
        self.hidden_dim = int(hidden_dim)
        self.rank = int(rank)
        self.lr_td = float(lr_td)
        self.gamma = float(gamma)
        self.rho = float(rho)
        self.tau_r = float(tau_r)
        self.alpha_max = float(alpha_max)
        self.device = device
        self.seed = int(seed)
        self.step = 0
        self.last_td_loss = 0.0
        self.last_max_sigma_r = 0.0
        self.last_max_contraction_mod = 0.0

        k = self.n_slots
        d = self.hidden_dim
        r = self.rank
        if k > 0:
            gen = torch.Generator(device="cpu").manual_seed((self.seed * 2654435761 + 7717) & 0x7FFFFFFF)
            inv_sd = 1.0 / math.sqrt(max(float(d), 1.0))
            self.w_h = (torch.randn((k, d, r), generator=gen, dtype=torch.float32) * inv_sd).to(
                device=device, dtype=torch.bfloat16
            )
            self.v_e = (torch.randn((k, d, r), generator=gen, dtype=torch.float32) * inv_sd).to(
                device=device, dtype=torch.bfloat16
            )
            self.u_out = torch.zeros((k, r, d), device=device, dtype=torch.bfloat16)
            self.m_wh = torch.zeros((k, d, r), device=device, dtype=torch.bfloat16)
            self.m_ve = torch.zeros((k, d, r), device=device, dtype=torch.bfloat16)
            self.m_uo = torch.zeros((k, r, d), device=device, dtype=torch.bfloat16)
            self.v_wh = torch.zeros((k, 1, r), device=device, dtype=torch.float32)
            self.v_ve = torch.zeros((k, 1, r), device=device, dtype=torch.float32)
            self.v_uo = torch.zeros((k, r, 1), device=device, dtype=torch.float32)
            self.sigma_ema = torch.zeros((k,), device=device, dtype=torch.float32)
        else:
            empty_bf = torch.empty((0, d, r), device=device, dtype=torch.bfloat16)
            self.w_h = empty_bf
            self.v_e = empty_bf
            self.u_out = torch.empty((0, r, d), device=device, dtype=torch.bfloat16)
            self.m_wh = empty_bf
            self.m_ve = empty_bf
            self.m_uo = torch.empty((0, r, d), device=device, dtype=torch.bfloat16)
            self.v_wh = torch.empty((0, 1, r), device=device, dtype=torch.float32)
            self.v_ve = torch.empty((0, 1, r), device=device, dtype=torch.float32)
            self.v_uo = torch.empty((0, r, 1), device=device, dtype=torch.float32)
            self.sigma_ema = torch.empty((0,), device=device, dtype=torch.float32)

    def predict_all(
        self,
        h_stack: Tensor,
        e_top_flat: Tensor,
        out_dtype: torch.dtype,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Predict block-boundary errors ``(K, N, D)`` in parallel for blocks ``0 .. L-2``."""
        if self.n_slots == 0:
            empty = torch.empty((0, int(e_top_flat.shape[0]), self.hidden_dim), device=e_top_flat.device, dtype=out_dtype)
            return empty, {}
        et_f = e_top_flat.float()
        et_rms = et_f.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        et_norm = et_f / et_rms
        hf = h_stack.float()
        h_tilde = hf * torch.rsqrt(hf.square().mean(dim=-1, keepdim=True) + 1e-5)

        u_act = torch.bmm(h_tilde.to(torch.bfloat16), self.w_h).float()
        gate = F.silu(u_act)
        et_exp = et_norm.to(torch.bfloat16).unsqueeze(0).expand(self.n_slots, -1, -1)
        v_proj = torch.bmm(et_exp, self.v_e).float()
        z = gate * v_proj
        delta_raw = torch.bmm(z.to(torch.bfloat16), self.u_out).float()
        th = torch.tanh(delta_raw)
        delta_norm = float(self.alpha_max) * th
        e_preds = (et_f.unsqueeze(0) + delta_norm * et_rms.unsqueeze(0)).to(out_dtype)
        cache = {
            "h_tilde": h_tilde,
            "et_f": et_f,
            "et_rms": et_rms,
            "et_norm": et_norm,
            "u_act": u_act,
            "gate": gate,
            "v_proj": v_proj,
            "z": z,
            "th": th,
            "delta_norm": delta_norm,
        }
        return e_preds, cache

    def update_bellman(
        self,
        cache: dict[str, Tensor],
        e_ins_upper: Tensor,
        *,
        e_preds_upper: Tensor | None = None,
        lr: float | None = None,
        weight_decay: float = 0.02,
    ) -> float:
        """Update all ``K = L-1`` surrogate slots in parallel toward spectral-contractive 1-hop Bellman target."""
        if self.n_slots == 0 or not cache:
            return 0.0
        self.step += 1
        t = self.step
        b1, b2, eps = 0.9, 0.999, 1e-6
        n_rows = max(float(cache["et_f"].shape[0]), 1.0)
        et_f = cache["et_f"]
        et_rms = cache["et_rms"]
        et_norm = cache["et_norm"]
        h_tilde = cache["h_tilde"]
        u_act = cache["u_act"]
        gate = cache["gate"]
        v_proj = cache["v_proj"]
        z = cache["z"]
        th = cache["th"]
        delta_norm = cache["delta_norm"]

        if e_preds_upper is not None:
            ep_f = e_preds_upper.float()
            hop_upper = e_ins_upper.float() - ep_f
            prev_delta_upper = ep_f - et_f.unsqueeze(0)
            tok_gain = hop_upper.norm(dim=-1) / ep_f.norm(dim=-1).clamp_min(1e-6)
            sigma_batch = (
                torch.quantile(tok_gain, 0.98, dim=-1)
                if int(tok_gain.shape[1]) >= 4
                else tok_gain.amax(dim=-1)
            )
            if t == 1:
                self.sigma_ema.copy_(sigma_batch)
            else:
                self.sigma_ema.copy_(
                    torch.maximum(
                        0.95 * self.sigma_ema + 0.05 * sigma_batch,
                        0.70 * self.sigma_ema + 0.30 * sigma_batch,
                    )
                )
            sigma_hat = torch.maximum(self.sigma_ema, sigma_batch)
            beta_r = torch.clamp(float(self.tau_r) / sigma_hat.clamp_min(1e-6), max=1.0)
            gamma_eff = torch.clamp(
                float(self.rho) - beta_r * sigma_hat,
                min=0.0,
                max=float(self.gamma),
            )
            self.last_max_sigma_r = float(sigma_hat.max().item())
            self.last_max_contraction_mod = float((gamma_eff + beta_r * sigma_hat).max().item())
            target_delta = (
                gamma_eff.view(-1, 1, 1) * prev_delta_upper
                + beta_r.view(-1, 1, 1) * hop_upper
            )
        else:
            target_delta = e_ins_upper.float() - et_f.unsqueeze(0)

        t_lim = 0.95 * float(self.alpha_max)
        target_norm = (target_delta / et_rms.unsqueeze(0)).clamp(-t_lim, t_lim)
        diff = delta_norm - target_norm
        self.last_td_loss = float(diff.square().mean().item())

        lr_td = float(self.lr_td if lr is None else lr)
        if lr_td <= 0.0:
            return self.last_td_loss

        inv_bc1 = 1.0 / (1.0 - b1 ** t)
        inv_bc2 = 1.0 / (1.0 - b2 ** t)
        d_raw = (diff / n_rows) * (float(self.alpha_max) * (1.0 - th.square()))

        g_u = torch.bmm(z.transpose(1, 2), d_raw)
        dz = torch.bmm(d_raw.to(torch.bfloat16), self.u_out.transpose(1, 2)).float()
        et_exp = et_norm.unsqueeze(0).expand(self.n_slots, -1, -1)
        g_v = torch.bmm(et_exp.transpose(1, 2), dz * gate)
        sig = torch.sigmoid(u_act)
        dsilu = sig * (1.0 + u_act * (1.0 - sig))
        g_w = torch.bmm(h_tilde.transpose(1, 2), dz * v_proj * dsilu)

        decay = 1.0 - lr_td * float(weight_decay)

        mu = self.m_uo.float().mul_(b1).add_(g_u, alpha=1.0 - b1)
        self.m_uo.copy_(mu.to(torch.bfloat16))
        self.v_uo.mul_(b2).add_(g_u.square().mean(dim=-1, keepdim=True), alpha=1.0 - b2)
        step_u = (mu * inv_bc1) * (lr_td * torch.rsqrt(self.v_uo * inv_bc2 + eps * eps))
        self.u_out.copy_((self.u_out.float() * decay - step_u).clamp(-1.0, 1.0).to(torch.bfloat16))

        mv = self.m_ve.float().mul_(b1).add_(g_v, alpha=1.0 - b1)
        self.m_ve.copy_(mv.to(torch.bfloat16))
        self.v_ve.mul_(b2).add_(g_v.square().mean(dim=1, keepdim=True), alpha=1.0 - b2)
        step_v = (mv * inv_bc1) * (lr_td * torch.rsqrt(self.v_ve * inv_bc2 + eps * eps))
        self.v_e.copy_((self.v_e.float() * decay - step_v).clamp(-1.0, 1.0).to(torch.bfloat16))

        mw = self.m_wh.float().mul_(b1).add_(g_w, alpha=1.0 - b1)
        self.m_wh.copy_(mw.to(torch.bfloat16))
        self.v_wh.mul_(b2).add_(g_w.square().mean(dim=1, keepdim=True), alpha=1.0 - b2)
        step_w = (mw * inv_bc1) * (lr_td * torch.rsqrt(self.v_wh * inv_bc2 + eps * eps))
        self.w_h.copy_((self.w_h.float() * decay - step_w).clamp(-1.0, 1.0).to(torch.bfloat16))

        return self.last_td_loss

    def memory_bytes(self) -> int:
        """Return persistent memory footprint in bytes of all TD-NDFA surrogate parameters and moments."""
        total = 0
        for t in (
            self.w_h,
            self.v_e,
            self.u_out,
            self.m_wh,
            self.m_ve,
            self.m_uo,
            self.v_wh,
            self.v_ve,
            self.v_uo,
            self.sigma_ema,
        ):
            total += int(t.numel()) * int(t.element_size())
        return total

    def param_count(self) -> int:
        """Return total number of trainable TD-NDFA surrogate parameters."""
        return int(self.w_h.numel() + self.v_e.numel() + self.u_out.numel())

