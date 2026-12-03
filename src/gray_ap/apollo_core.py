"""Canonical APOLLO optimizer core (Zhu et al., MLSys 2025, arXiv:2412.05270).

Implements the exact specification of ``zhuhanqing/APOLLO`` (``apollo_torch/apollo.py``,
``apollo_torch/random_projector.py``, ``main_pretrain.py``) as a single shared source of truth
used by:
  - BP baselines (:class:`ApolloOptimizer`, :class:`ApolloAll2DOptimizer`, :class:`ApolloMiniOptimizer`)
  - BP-free :class:`SRULPOptimizer` (``channel_adapt_mode in ("apollo", "apollo_all2d")``)
  - Same-state ``cos_update`` / ``relative_error_update`` telemetry probes in ``gray_ap.telemetry``

All gradient inputs in this module follow standard **descent** convention ``G = +dL/dW`` so
updates are ``W <- W + delta_w`` where ``delta_w = -step_size * scaled_grad - lr * wd * W``.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import Tensor

_VOCAB_HEAD_LEAVES = frozenset({"head", "classifier", "readout"})


def is_apollo_lowrank_2d(
    name: str,
    shape: Sequence[int],
    rank: int,
    *,
    include_vocab: bool = False,
) -> bool:
    """Return ``True`` iff parameter ``name`` with ``shape`` uses low-rank APOLLO scaling.

    Matches ``zhuhanqing/APOLLO/main_pretrain.py`` (``target_modules_list = ["attn", "mlp"]``):
    internal 2D linear projections with ``min(shape) > rank`` use low-rank APOLLO while
    vocabulary embeddings, output heads (``lm_head``, ``embed_out``, ``head``), 1D LayerNorms,
    biases, and small 2D layers use regular AdamW. Setting ``include_vocab=True`` applies
    low-rank APOLLO across all 2D matrices with ``min(shape) > rank`` (``apollo_all2d``).
    """
    if len(shape) != 2:
        return False
    if min(int(shape[0]), int(shape[1])) <= int(rank):
        return False
    if include_vocab:
        return True
    ln = str(name).lower()
    base = ln[:-7] if ln.endswith(".weight") else ln
    leaf = base.rsplit(".", 1)[-1]
    if "embed" in ln or "lm_head" in ln or "embed_out" in ln or leaf in _VOCAB_HEAD_LEAVES:
        return False
    return True


def apollo_epoch_seed(
    base_seed: int,
    step_zero_idx: int,
    update_proj_gap: int = 200,
) -> int:
    """Return deterministic projection seed refreshed every ``update_proj_gap`` steps."""
    gap = max(int(update_proj_gap), 1)
    epoch = max(int(step_zero_idx), 0) // gap
    x = (int(base_seed) & 0x7FFFFFFF) + epoch * 0x9E3779B9 + 0x5BD1E995
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & 0x7FFFFFFF
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & 0x7FFFFFFF
    x = (x ^ (x >> 16)) & 0x7FFFFFFF
    return x if x != 0 else 1


def apollo_gaussian_proj(
    rows: int,
    cols: int,
    seed_val: int,
    device: torch.device,
    dtype: torch.dtype,
    rank: int,
) -> Tensor:
    """Generate deterministic i.i.d. ``N(0, 1/rank)`` projection matrix via Box-Muller.

    Identical across CPU, MPS, and CUDA devices for a given ``seed_val`` so stateless
    projection regeneration in ``SRULPOptimizer`` and reference ``ApolloOptimizer`` match
    to machine precision.
    """
    if device.type == "cuda":
        from .kernels.cuda_triton import cuda_apollo_gaussian_proj

        out_cuda = cuda_apollo_gaussian_proj(rows, cols, seed_val, device, dtype, rank)
        if out_cuda is not None:
            return out_cuda
    r_idx = torch.arange(int(rows), device=device, dtype=torch.int32).unsqueeze(1) + 1
    c_idx = torch.arange(int(cols), device=device, dtype=torch.int32).unsqueeze(0) + 1
    s1 = int(seed_val) & 0x7FFFFFFF
    s2 = (int(seed_val) ^ 0x5BD1E995) & 0x7FFFFFFF
    h1 = ((r_idx * 29943) ^ (c_idx * 17371) ^ s1) & 0x7FFFFFFF
    h1 = ((h1 ^ (h1 >> 11)) * 21013 + 12345) & 0x7FFFFFFF
    h1 = ((h1 ^ (h1 >> 13)) * 15973 + 98765) & 0x7FFFFFFF
    h2 = ((r_idx * 19349) ^ (c_idx * 83493) ^ s2) & 0x7FFFFFFF
    h2 = ((h2 ^ (h2 >> 12)) * 26543 + 54321) & 0x7FFFFFFF
    h2 = ((h2 ^ (h2 >> 14)) * 22469 + 13579) & 0x7FFFFFFF
    inv_23 = 1.0 / float(1 << 23)
    u1 = ((h1 >> 8) & 0x7FFFFF).float().mul_(inv_23).clamp(1e-6, 1.0 - 1e-6)
    u2 = ((h2 >> 8) & 0x7FFFFF).float().mul_(inv_23)
    z = torch.sqrt(-2.0 * torch.log(u1)) * torch.cos((2.0 * math.pi) * u2)
    scale = 1.0 / math.sqrt(max(float(rank), 1.0))
    return (z * scale).to(dtype)


def apollo_proj_spec(
    shape: tuple[int, int],
    rank: int,
    proj_type: str = "std",
) -> tuple[bool, tuple[int, int], int, int]:
    """Return ``(right_proj, lowrank_shape, norm_dim, ch_scale_axis)`` for 2D shape ``(O, I)``.

    Matches ``zhuhanqing/APOLLO/apollo_torch/apollo.py`` and ``random_projector.py``:
      - ``right_proj=True``: ``P`` is ``(I, r)``, ``R_t = G @ P`` has shape ``(O, r)``,
        ``norm_dim = 1``, ``ch_scale_axis = 0`` (row-wise scaling of length ``O``).
      - ``right_proj=False``: ``P`` is ``(O, r)``, ``R_t = P.T @ G`` has shape ``(r, I)``,
        ``norm_dim = 0``, ``ch_scale_axis = 1`` (col-wise scaling of length ``I``).
    """
    o_dim, i_dim = int(shape[0]), int(shape[1])
    rk = int(rank)
    if proj_type == "std":
        right_proj = o_dim >= i_dim
    elif proj_type == "reverse_std":
        right_proj = o_dim < i_dim
    elif proj_type == "right":
        right_proj = True
    elif proj_type == "left":
        right_proj = False
    else:
        raise ValueError(f"Unsupported proj_type={proj_type!r}")

    if right_proj:
        return True, (o_dim, rk), 1, 0
    return False, (rk, i_dim), 0, 1


def round_f32_to_bf16_sr(x: Tensor, seed_val: int) -> Tensor:
    """Stochastically round float32 tensor ``x`` to ``bfloat16`` with stateless hash PRNG.

    Operates in bounded chunks (``<= 4M`` elements) so large vocabulary tensors never spike
    transient memory, and guarantees ``E[round_f32_to_bf16_sr(x)] == x`` across all finite
    normal/subnormal values while preserving exact ``0.0``, ``+/-inf``, and ``NaN``.
    """
    xf = x.detach().float().contiguous()
    n = int(xf.numel())
    if n == 0:
        return xf.to(torch.bfloat16)

    out_i16 = torch.empty((n,), device=xf.device, dtype=torch.int16)
    u_flat = xf.view(torch.int32).reshape(-1)
    s1 = int(seed_val) & 0x7FFFFFFF
    chunk = 4_194_304
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        u = u_flat[start:end]
        idx = torch.arange(start, end, device=xf.device, dtype=torch.int32)
        h = ((idx & 0xFFFF) * 29943) ^ ((idx >> 16) * 19349) ^ s1
        h = h & 0x7FFFFFFF
        h = ((h ^ (h >> 11)) * 21013 + 12345) & 0x7FFFFFFF
        h = ((h ^ (h >> 13)) * 15973 + 98765) & 0x7FFFFFFF
        r = (h >> 8) & 0xFFFF

        sign = u & (-0x80000000)
        mag = u & 0x7FFFFFFF
        is_nan = mag > 0x7F800000
        is_inf = mag == 0x7F800000
        is_ovf = (mag >= 0x7F7F0000) & (mag < 0x7F800000)
        mag_sr = (mag + r) & 0x7FFF0000
        mag_sr = torch.where(is_ovf, 0x7F7F0000, mag_sr)
        mag_sr = torch.where(is_inf, 0x7F800000, mag_sr)
        mag_sr = torch.where(is_nan, 0x7FC00000, mag_sr)
        u_out = sign | mag_sr
        out_i16[start:end] = ((u_out >> 16) & 0xFFFF).to(torch.int16)
    return out_i16.view(torch.bfloat16).reshape(xf.shape)


def round_f32_to_bf16_sr_rows(xf_2d: Tensor, row_seeds: Tensor) -> Tensor:
    """Batched 2D ``[K, D]`` equivalent of per-row :func:`round_f32_to_bf16_sr` (bit-exact for ``D <= 4_194_304``)."""
    xf = xf_2d.detach().float().contiguous()
    k_rows, d_cols = int(xf.shape[0]), int(xf.shape[1])
    if k_rows == 0 or d_cols == 0:
        return xf.to(torch.bfloat16)
    u = xf.view(torch.int32)
    idx = torch.arange(d_cols, device=xf.device, dtype=torch.int32).unsqueeze(0)
    s1 = row_seeds.to(device=xf.device, dtype=torch.int32).reshape(k_rows, 1) & 0x7FFFFFFF
    h = ((idx & 0xFFFF) * 29943) ^ ((idx >> 16) * 19349) ^ s1
    h = h & 0x7FFFFFFF
    h = ((h ^ (h >> 11)) * 21013 + 12345) & 0x7FFFFFFF
    h = ((h ^ (h >> 13)) * 15973 + 98765) & 0x7FFFFFFF
    r = (h >> 8) & 0xFFFF
    sign = u & (-0x80000000)
    mag = u & 0x7FFFFFFF
    is_nan = mag > 0x7F800000
    is_inf = mag == 0x7F800000
    is_ovf = (mag >= 0x7F7F0000) & (mag < 0x7F800000)
    mag_sr = (mag + r) & 0x7FFF0000
    mag_sr = torch.where(is_ovf, 0x7F7F0000, mag_sr)
    mag_sr = torch.where(is_inf, 0x7F800000, mag_sr)
    mag_sr = torch.where(is_nan, 0x7FC00000, mag_sr)
    u_out = sign | mag_sr
    return ((u_out >> 16) & 0xFFFF).to(torch.int16).view(torch.bfloat16)


def apollo_lowrank_scale_from_projected(
    r_t: Tensor,
    m_buf: Tensor,
    v_buf: Tensor,
    *,
    step_one_idx: int,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-6,
    scale_type: str = "channel",
    norm_dim: int = 1,
    correct_bias: bool = True,
    dry_run: bool = False,
    moment_sr: bool = False,
    sr_seed: int = 0,
) -> tuple[Tensor, float]:
    """Compute canonical APOLLO ``grad_scaling_factor`` and ``bias_step_mult`` from ``R_t``.

    ``r_t`` is the projected **descent** gradient (``+dL/dW`` projected). When ``dry_run=True``,
    moment buffers are not modified, while deterministic lower-precision rounding (BF16 RNE) is
    simulated; when ``moment_sr=True`` on BF16 buffers, stochastic rounding is applied on real
    steps and unbiased continuous moments are used for ``dry_run=True`` probes.
    """
    b1, b2 = float(betas[0]), float(betas[1])
    t = max(int(step_one_idx), 1)
    rf = r_t.float()

    mf = m_buf.float() * b1 + rf * (1.0 - b1)
    vf = v_buf.float() * b2 + (rf * rf) * (1.0 - b2)
    if m_buf.dtype != torch.float32:
        if moment_sr and m_buf.dtype == torch.bfloat16:
            if not dry_run:
                m_q = round_f32_to_bf16_sr(mf, int(sr_seed) ^ 0x9E3779B9)
                v_q = round_f32_to_bf16_sr(vf.clamp_min(0.0), int(sr_seed) ^ 0x5BD1E995)
                m_buf.copy_(m_q)
                v_buf.copy_(v_q)
                mf = m_q.float()
                vf = v_q.float()
        else:
            m_q = mf.to(m_buf.dtype)
            v_q = vf.to(v_buf.dtype)
            if not dry_run:
                m_buf.copy_(m_q)
                v_buf.copy_(v_q)
            mf = m_q.float()
            vf = v_q.float()
    elif not dry_run:
        m_buf.copy_(mf)
        v_buf.copy_(vf)

    denom = vf.sqrt().add_(float(eps))
    norm_grad = mf / denom
    if correct_bias:
        bc1 = 1.0 - (b1 ** t)
        bc2 = 1.0 - (b2 ** t)
        bias_step_mult = math.sqrt(max(bc2, 1e-30)) / max(bc1, 1e-30)
    else:
        bias_step_mult = 1.0

    if scale_type == "channel":
        s_raw = torch.linalg.vector_norm(norm_grad, dim=norm_dim) / (
            torch.linalg.vector_norm(rf, dim=norm_dim) + 1e-8
        )
    elif scale_type == "tensor":
        s_raw = (
            torch.linalg.vector_norm(norm_grad) / (torch.linalg.vector_norm(rf) + 1e-8)
        ).reshape(1)
    else:
        raise ValueError(f"Unsupported scale_type={scale_type!r}")
    return s_raw.float(), float(bias_step_mult)


def apollo_apply_fira_nl(
    sg_norm: Tensor,
    nl_prev: Tensor | None,
    *,
    nl_gamma: float = 1.01,
    disable_nl: bool = False,
    dry_run: bool = False,
) -> Tensor:
    """Apply Fira Norm-Growth Limiter on ``||scaled_grad||_F`` without CPU-GPU sync.

    ``nl_prev`` is a 1-element ``float32`` tensor initialized to ``-1.0`` before step 1.
    Returns scalar 0-D ``float32`` ``limiter >= 1.0`` so ``scaled_grad / limiter`` satisfies
    ``||scaled_grad_t|| / ||scaled_grad_{t-1}|| <= nl_gamma``.
    """
    if disable_nl or nl_prev is None:
        return torch.ones((), device=sg_norm.device, dtype=torch.float32)

    gamma = float(nl_gamma)
    sg_f = sg_norm.float().reshape(())
    prev_f = nl_prev.float().reshape(())
    has_prev = prev_f >= 0.0
    raw_lim = torch.clamp(sg_f / (prev_f.clamp_min(0.0) + 1e-8), min=gamma) / gamma
    limiter = torch.where(has_prev, raw_lim, torch.ones_like(raw_lim))
    if not dry_run:
        new_prev = torch.where(has_prev, sg_f / limiter, sg_f)
        nl_prev.copy_(new_prev.reshape_as(nl_prev))
    return limiter


def apollo_lowrank_update(
    g_descent: Tensor,
    m_buf: Tensor,
    v_buf: Tensor,
    nl_prev: Tensor | None,
    *,
    step_zero_idx: int,
    base_seed: int,
    lr: float,
    weight_decay: float,
    w_cur: Tensor,
    rank: int,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-6,
    scale: float = 1.0,
    scale_type: str = "channel",
    update_proj_gap: int = 200,
    proj_type: str = "std",
    scale_front: bool = False,
    disable_nl: bool = False,
    nl_gamma: float = 1.01,
    correct_bias: bool = True,
    apply_wd: bool = True,
    dry_run: bool = False,
    proj_override: Tensor | None = None,
    moment_sr: bool = False,
    sr_seed: int = 0,
) -> Tensor:
    """Compute canonical APOLLO weight update ``delta_w`` for a 2D parameter ``W``.

    Returns ``delta_w`` in ``float32`` such that ``W_{t+1} = W_t + delta_w``.
    """
    gf = g_descent.float()
    o_dim, i_dim = int(gf.shape[0]), int(gf.shape[1])
    right_proj, _, norm_dim, ch_axis = apollo_proj_spec((o_dim, i_dim), rank, proj_type=proj_type)

    if proj_override is not None:
        p_mat = proj_override.to(device=gf.device, dtype=torch.float32)
    else:
        seed_ep = apollo_epoch_seed(base_seed, step_zero_idx, update_proj_gap)
        p_rows = i_dim if right_proj else o_dim
        p_mat = apollo_gaussian_proj(p_rows, rank, seed_ep, gf.device, torch.float32, rank)

    r_t = (gf @ p_mat) if right_proj else (p_mat.T @ gf)
    s_raw, bias_step_mult = apollo_lowrank_scale_from_projected(
        r_t,
        m_buf,
        v_buf,
        step_one_idx=step_zero_idx + 1,
        betas=betas,
        eps=eps,
        scale_type=scale_type,
        norm_dim=norm_dim,
        correct_bias=correct_bias,
        dry_run=dry_run,
        moment_sr=moment_sr,
        sr_seed=sr_seed,
    )
    if s_raw.numel() == 1:
        scaled_grad = gf * s_raw.reshape(1, 1)
    elif ch_axis == 0:
        scaled_grad = gf * s_raw.unsqueeze(1)
    else:
        scaled_grad = gf * s_raw.unsqueeze(0)

    sqrt_scale = math.sqrt(max(float(scale), 0.0)) if float(scale) != 1.0 else 1.0
    if scale_front and sqrt_scale != 1.0:
        scaled_grad = scaled_grad * sqrt_scale

    if not disable_nl and nl_prev is not None:
        sg_norm = torch.linalg.vector_norm(scaled_grad)
        limiter = apollo_apply_fira_nl(
            sg_norm, nl_prev, nl_gamma=nl_gamma, disable_nl=False, dry_run=dry_run
        )
        scaled_grad = scaled_grad / limiter

    if (not scale_front) and sqrt_scale != 1.0:
        scaled_grad = scaled_grad * sqrt_scale

    step_size = float(lr) * bias_step_mult
    delta_w = -step_size * scaled_grad
    if apply_wd and float(weight_decay) > 0.0:
        delta_w = delta_w - (float(lr) * float(weight_decay)) * w_cur.float()
    return delta_w


def apollo_regular_adamw_update(
    g_descent: Tensor,
    m_buf: Tensor,
    v_buf: Tensor,
    *,
    step_one_idx: int,
    lr: float,
    weight_decay: float,
    w_cur: Tensor,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-6,
    correct_bias: bool = True,
    apply_wd: bool = True,
    m_sign: float = 1.0,
    dry_run: bool = False,
    moment_sr: bool = False,
    sr_seed: int = 0,
) -> Tensor:
    """Compute canonical ``apollo_torch.AdamW`` regular-group update ``delta_w``.

    Matches ``apollo_torch/apollo.py`` non-lowrank path:
      ``m = b1*m + (1-b1)*g``, ``v = b2*v + (1-b2)*g^2``,
      ``step_size = lr * sqrt(1-b2^t)/(1-b1^t)``,
      ``delta_w = -step_size * m / (sqrt(v) + eps) - lr * wd * W``.
    """
    b1, b2 = float(betas[0]), float(betas[1])
    t = max(int(step_one_idx), 1)
    if g_descent.ndim == 2 and int(g_descent.shape[0]) > 8192:
        n0 = int(g_descent.shape[0])
        out = torch.empty(g_descent.shape, device=g_descent.device, dtype=torch.float32)
        for r0 in range(0, n0, 8192):
            r1 = min(n0, r0 + 8192)
            out[r0:r1] = apollo_regular_adamw_update(
                g_descent[r0:r1],
                m_buf[r0:r1],
                v_buf[r0:r1],
                step_one_idx=t,
                lr=lr,
                weight_decay=weight_decay,
                w_cur=w_cur[r0:r1],
                betas=betas,
                eps=eps,
                correct_bias=correct_bias,
                apply_wd=apply_wd,
                m_sign=m_sign,
                dry_run=dry_run,
                moment_sr=moment_sr,
                sr_seed=(int(sr_seed) + r0 * 2654435761) & 0x7FFFFFFF,
            )
        return out
    gf = g_descent.float()
    m_prev = m_buf.float() * float(m_sign)
    mf = m_prev * b1 + gf * (1.0 - b1)
    vf = v_buf.float() * b2 + (gf * gf) * (1.0 - b2)
    if m_buf.dtype != torch.float32:
        if moment_sr and m_buf.dtype == torch.bfloat16:
            if not dry_run:
                m_q = round_f32_to_bf16_sr(mf * float(m_sign), int(sr_seed) ^ 0x9E3779B9)
                v_q = round_f32_to_bf16_sr(vf.clamp_min(0.0), int(sr_seed) ^ 0x5BD1E995)
                m_buf.copy_(m_q)
                v_buf.copy_(v_q)
                mf = m_q.float() * float(m_sign)
                vf = v_q.float()
        else:
            m_q = (mf * float(m_sign)).to(m_buf.dtype)
            v_q = vf.to(v_buf.dtype)
            if not dry_run:
                m_buf.copy_(m_q)
                v_buf.copy_(v_q)
            mf = m_q.float() * float(m_sign)
            vf = v_q.float()
    elif not dry_run:
        m_buf.copy_(mf * float(m_sign))
        v_buf.copy_(vf)

    if correct_bias:
        bc1 = 1.0 - (b1 ** t)
        bc2 = 1.0 - (b2 ** t)
        step_mult = math.sqrt(max(bc2, 1e-30)) / max(bc1, 1e-30)
    else:
        step_mult = 1.0
    step_size = float(lr) * step_mult
    delta_w = -(step_size * (mf / (vf.sqrt() + float(eps))))
    if apply_wd and float(weight_decay) > 0.0:
        delta_w = delta_w - (float(lr) * float(weight_decay)) * w_cur.float()
    return delta_w
