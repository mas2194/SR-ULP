"""Fused NVIDIA CUDA / OpenAI Triton compute kernels for SR-ULP training.

Provides GPU-resident execution paths on CUDA devices with strict mathematical parity to
Apple Silicon Metal and PyTorch references:
1. **Row-parallel & Tiled Triton JIT kernels** (``backend='triton'``):
   - Chunked cuBLAS FP16 GEMM (<= 32 MB temporary workspace) + fused Triton Row-RMS
     normalization, per-row step-cap, APOLLO channel scaling + Fira NL, BF16/BF16-SR/FP32
     AdamW, stateless PCG32 PRNG, and IEEE-754/FP8 Ordered-ULP in-place weight updates.
   - Fused FP8 activation quantization (RTN & stateless-PCG32 SR-ULP, static & dynamic PoT)
     and fused FP8 row-e8m0 -> FP16 weight dequantization.
   - Direct SM89+ Ada/Hopper FP8 Tensor Core GEMM (``torch._scaled_mm``) supporting both
     tensor-wise and ``row_e8m0`` weight scaling without host synchronizations.
2. **CUDA C++ inline extension** (``backend='cuda'``) + **chunked stateless-GPU fallback**
   when Triton is unavailable.

Zero CPU ``torch.Generator`` allocations and zero host-to-device PRNG transfers occur on any
CUDA execution path.
"""

from __future__ import annotations

import importlib.util
import math
import torch
from torch import Tensor

_HAS_TRITON = importlib.util.find_spec("triton") is not None
if _HAS_TRITON:
    try:
        import triton
        import triton.language as tl
    except Exception:  # pragma: no cover
        _HAS_TRITON = False

_CUDA_TABLES: dict[torch.device, dict[str, Tensor]] = {}
_CUDA_EXT: object | None = None
_FP16_GEMM_CHUNK_ELEMS = 16_777_216


def is_triton_available() -> bool:
    """Return True if CUDA is available and OpenAI Triton can compile kernels."""
    return bool(torch.cuda.is_available() and _HAS_TRITON)


def is_cuda_available() -> bool:
    """Return True if an NVIDIA CUDA device is available."""
    return bool(torch.cuda.is_available())


_SM89_CAPS: dict[int, bool] = {}


def is_cuda_fp8_tensorcore_available(device: torch.device | str | None = None) -> bool:
    """Return True if a CUDA SM89+ (Ada/Hopper+) device with FP8 ``_scaled_mm`` is available."""
    if not torch.cuda.is_available():
        return False
    dev = torch.device(device) if device is not None else torch.device("cuda", torch.cuda.current_device())
    if dev.type != "cuda":
        return False
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    cached = _SM89_CAPS.get(idx)
    if cached is not None:
        return cached
    try:
        major, minor = torch.cuda.get_device_capability(idx)
        ok = (major, minor) >= (8, 9) and (
            hasattr(torch, "_scaled_mm") or hasattr(torch.nn.functional, "scaled_mm")
        )
    except Exception:
        ok = False
    _SM89_CAPS[idx] = ok
    return ok


def get_cuda_luts(device: torch.device) -> dict[str, Tensor]:
    """Return cached FP8 ordered-int8 -> float32 LUT, raw-uint8 -> float16 LUT, and dummies."""
    cached = _CUDA_TABLES.get(device)
    if cached is not None:
        return cached

    ord_all = torch.arange(-128, 128, dtype=torch.int8)
    raw_s = torch.where(ord_all < 0, ord_all ^ 0x7F, ord_all)
    ord_lut_f32 = raw_s.view(torch.float8_e4m3fn).to(torch.float32)
    ord_lut_f32[0] = -448.0
    ord_lut_f32[255] = 448.0

    raw_u8 = torch.arange(256, dtype=torch.uint8)
    raw_lut_f16 = raw_u8.view(torch.float8_e4m3fn).to(torch.float16)
    raw_lut_f16[0x7F] = 0.0
    raw_lut_f16[0xFF] = 0.0

    tables = {
        "ord_lut_f32": ord_lut_f32.to(device=device),
        "raw_lut_f16": raw_lut_f16.to(device=device),
        "dummy_u8": torch.zeros(1, device=device, dtype=torch.uint8),
        "dummy_i8": torch.zeros(1, device=device, dtype=torch.int8),
        "dummy_i16": torch.zeros(1, device=device, dtype=torch.int16),
        "dummy_f16": torch.zeros(1, device=device, dtype=torch.float16),
        "dummy_f32": torch.zeros(1, device=device, dtype=torch.float32),
        "one_f32": torch.ones(1, device=device, dtype=torch.float32),
        "zero_f32": torch.zeros((), device=device, dtype=torch.float32),
        "shifts_bit1_i32": torch.arange(32, device=device, dtype=torch.int32),
        "shifts_bit1_i64": torch.arange(32, device=device, dtype=torch.int64),
        "shifts_bit2_i32": torch.arange(0, 32, 2, device=device, dtype=torch.int32),
        "shifts_bit2_i64": torch.arange(0, 32, 2, device=device, dtype=torch.int64),
    }
    _CUDA_TABLES[device] = tables
    return tables


def _gpu_stateless_u01(
    shape: tuple[int, ...],
    seed_val: int,
    device: torch.device,
    *,
    row_offset: int = 0,
) -> Tensor:
    """Generate uniform ``[0, 1)`` FP32 tensor strictly on ``device`` with zero CPU RNG/transfers."""
    n_elems = 1
    for d in shape:
        n_elems *= int(d)
    if n_elems == 0:
        return torch.empty(shape, device=device, dtype=torch.float32)

    s_u = int(seed_val) & 0x7FFFFFFF
    if len(shape) == 2:
        o_dim, i_dim = int(shape[0]), int(shape[1])
        r = (torch.arange(o_dim, device=device, dtype=torch.int64) + int(row_offset)).unsqueeze(1)
        c = torch.arange(i_dim, device=device, dtype=torch.int64).unsqueeze(0)
        h = (s_u ^ (r * 73856093) ^ (c * 19349663)) & 0xFFFFFFFF
    else:
        idx = torch.arange(n_elems, device=device, dtype=torch.int64)
        h = (s_u ^ (idx * 73856093)) & 0xFFFFFFFF

    st = (h * 747796405 + 2891336453) & 0xFFFFFFFF
    sh = ((st >> 28) & 15) + 4
    word = (((st >> sh) ^ st) * 277803737) & 0xFFFFFFFF
    out = ((word >> 22) ^ word) & 0x7FFFFFFF
    return (out.to(torch.float32) * (1.0 / 2147483648.0)).reshape(shape)


def _gpu_stateless_fp8_sr_chunked(
    scaled: Tensor,
    ord_min: int,
    ord_max: int,
    seed_step: int,
) -> Tensor:
    """Stateless GPU-only Ordered-ULP FP8 stochastic rounding fallback (0 CPU RNGs)."""
    fp8_dt = getattr(torch, "float8_e4m3fn", None)
    assert fp8_dt is not None
    dev = scaled.device
    mag_mask = torch.tensor(0x7F, device=dev, dtype=torch.int8)
    s_base = int(seed_step) & 0x7FFFFFFF
    flat = scaled.reshape(-1)
    n = int(flat.numel())
    out = torch.empty(n, device=dev, dtype=fp8_dt)
    chunk = 8_388_608
    for p0 in range(0, n, chunk):
        p1 = min(n, p0 + chunk)
        sc = flat[p0:p1]
        q0 = sc.to(fp8_dt)
        s0 = q0.view(torch.int8)
        o0 = torch.where(s0 < 0, s0 ^ mag_mask, s0).to(torch.int32)
        v0 = q0.float()
        diff = sc - v0
        dir_s = torch.where(diff > 0.0, 1, torch.where(diff < 0.0, -1, 0)).to(torch.int32)
        o1 = (o0 + dir_s).clamp(ord_min, ord_max)
        o1_i8 = o1.to(torch.int8)
        s1 = torch.where(o1_i8 < 0, o1_i8 ^ mag_mask, o1_i8)
        v1 = s1.view(fp8_dt).float()
        prob = (diff.abs() / (v1 - v0).abs().clamp_min(1e-30)).clamp(0.0, 1.0)
        seed_c = (s_base + p0 * 2654435761) & 0x7FFFFFFF
        u = _gpu_stateless_u01((p1 - p0,), seed_c, dev)
        o_new = torch.where(u < prob, o1_i8, o0.to(torch.int8)).clamp(ord_min, ord_max)
        out[p0:p1] = torch.where(o_new < 0, o_new ^ mag_mask, o_new).view(fp8_dt)
    return out.reshape(scaled.shape)


def _gpu_stateless_sr_quantize(
    w_tgt: Tensor,
    eff_dt: torch.dtype,
    ord_min: int,
    ord_max: int,
    seed_val: int,
    row_offset: int,
    *,
    w_lim: float | None = None,
) -> Tensor:
    """Stateless GPU-only Ordered-ULP SR quantizer for FP16 or FP8 targets."""
    dev = w_tgt.device
    is_fp8 = eff_dt.itemsize == 1
    tgt = w_tgt.clamp(-448.0, 448.0) if is_fp8 else w_tgt.clamp(-float(w_lim or 65504.0), float(w_lim or 65504.0))
    mag_val = 0x7F if is_fp8 else 0x7FFF
    sdt = torch.int8 if is_fp8 else torch.int16
    mag_mask = torch.tensor(mag_val, device=dev, dtype=sdt)

    q0 = tgt.to(eff_dt)
    s0 = q0.view(sdt)
    o0 = torch.where(s0 < 0, s0 ^ mag_mask, s0).to(torch.int32)
    v0 = q0.float()
    diff = tgt - v0
    dir_s = torch.where(diff > 0.0, 1, torch.where(diff < 0.0, -1, 0)).to(torch.int32)
    o1 = (o0 + dir_s).clamp(ord_min, ord_max)
    o1_sdt = o1.to(sdt)
    s1 = torch.where(o1_sdt < 0, o1_sdt ^ mag_mask, o1_sdt)
    v1 = s1.view(eff_dt).float()
    prob = (diff.abs() / (v1 - v0).abs().clamp_min(1e-30)).clamp(0.0, 1.0)
    u = _gpu_stateless_u01(tuple(tgt.shape), seed_val, dev, row_offset=row_offset)
    o_new = torch.where(u < prob, o1_sdt, o0.to(sdt)).clamp(ord_min, ord_max)
    return torch.where(o_new < 0, o_new ^ mag_mask, o_new).view(eff_dt)


def _cuda_fp8_abs_amax(x_fp8: Tensor) -> Tensor:
    """Compute ``abs(x_fp8).amax()`` as 0-D ``float32`` on CUDA without full-tensor FP16 copy."""
    dev = x_fp8.device
    n = int(x_fp8.numel())
    luts = get_cuda_luts(dev)
    if n == 0:
        return luts["zero_f32"]
    if dev.type == "cuda" and is_triton_available():
        block_n = 2048
        n_blks = triton.cdiv(n, block_n)
        bmax = torch.empty((n_blks,), device=dev, dtype=torch.float32)
        _triton_block_amax_f8_kernel[(n_blks,)](
            x_fp8.contiguous().view(torch.int8),
            bmax,
            n,
            BLOCK_N=block_n,
        )
        return bmax.amax() if n_blks > 1 else bmax.reshape(())
    return x_fp8.to(torch.float16).abs().amax().to(torch.float32)


def _cuda_prepare_fp16_gemm_inputs_gpu(
    e_l: Tensor,
    x_in: Tensor,
    B: int,
    x_scale: float | Tensor = 1.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Sync-free GPU power-of-2 pre-scaling of ``(e_l, x_in)`` returning ``(e_h, x_h, inv_b_t)``."""
    dev = e_l.device
    luts = get_cuda_luts(dev) if dev.type == "cuda" else None
    act_rs = getattr(x_in, "_ap_row_shift", None)
    x_sc_t_attr = getattr(x_in, "_ap_scale_t", None)
    if isinstance(x_scale, Tensor):
        x_sc_t = x_scale.to(device=dev, dtype=torch.float32).reshape(())
    elif isinstance(x_sc_t_attr, Tensor) and float(x_scale) == 1.0:
        x_sc_t = x_sc_t_attr.to(device=dev, dtype=torch.float32).reshape(())
    elif luts is not None and float(x_scale) == 1.0:
        x_sc_t = luts["one_f32"][0]
    else:
        x_sc_t = torch.tensor(float(x_scale), device=dev, dtype=torch.float32)

    if (
        dev.type == "cuda"
        and is_triton_available()
        and act_rs is None
        and e_l.numel() > 0
        and x_in.numel() > 0
    ):
        assert luts is not None
        x_is_f8 = x_in.element_size() == 1
        x_amax = _cuda_fp8_abs_amax(x_in) if x_is_f8 else x_in.abs().amax().to(torch.float32)
        e_amax = _cuda_fp8_abs_amax(e_l) if e_l.element_size() == 1 else e_l.abs().amax().to(torch.float32)
        b_f = max(float(B), 1.0)
        max_prod = min(4096.0, max(0.5, 32768.0 / b_f))
        k_e_max_i = 15 if e_l.dtype == torch.float16 else 20

        scales_buf = torch.empty((3,), device=dev, dtype=torch.float32)
        _triton_compute_gemm_prescales_kernel[(1,)](
            x_amax,
            e_amax,
            x_sc_t,
            scales_buf,
            b_f,
            max_prod,
            k_e_max_i,
        )

        n_e = int(e_l.numel())
        n_x = int(x_in.numel())
        e_h = torch.empty(e_l.shape, device=dev, dtype=torch.float16)
        x_h = torch.empty(x_in.shape, device=dev, dtype=torch.float16)
        blk_n = 2048
        if e_l.element_size() == 1:
            _triton_scale_f8_to_fp16_kernel[(triton.cdiv(n_e, blk_n),)](
                e_l.contiguous().view(torch.int8), scales_buf, 1, e_h, n_e, BLOCK_N=blk_n
            )
        else:
            _triton_scale_flt_to_fp16_kernel[(triton.cdiv(n_e, blk_n),)](
                e_l.contiguous(), scales_buf, 1, e_h, n_e, BLOCK_N=blk_n
            )
        if x_is_f8:
            _triton_scale_f8_to_fp16_kernel[(triton.cdiv(n_x, blk_n),)](
                x_in.contiguous().view(torch.int8), scales_buf, 0, x_h, n_x, BLOCK_N=blk_n
            )
        else:
            _triton_scale_flt_to_fp16_kernel[(triton.cdiv(n_x, blk_n),)](
                x_in.contiguous(), scales_buf, 0, x_h, n_x, BLOCK_N=blk_n
            )
        inv_b_t = scales_buf[2:3].contiguous()
        return e_h, x_h, inv_b_t

    if act_rs is not None:
        x_f32 = x_in.float() * (x_sc_t * torch.exp2(act_rs.float())).unsqueeze(1)
        x_amax = (
            x_f32.abs().amax()
            if x_f32.numel() > 0
            else torch.zeros((), device=dev, dtype=torch.float32)
        )
        eff_sc_t = torch.ones((), device=dev, dtype=torch.float32)
        x_h0 = None
    else:
        x_f32 = None
        x_h0 = x_in if x_in.dtype == torch.float16 else x_in.to(torch.float16)
        x_amax = (
            x_h0.abs().amax().to(torch.float32)
            if x_h0.numel() > 0
            else torch.zeros((), device=dev, dtype=torch.float32)
        )
        eff_sc_t = x_sc_t
    e_amax = (
        e_l.abs().amax().to(torch.float32)
        if e_l.numel() > 0
        else torch.zeros((), device=dev, dtype=torch.float32)
    )

    x_ok = torch.isfinite(x_amax) & (x_amax > 1e-12)
    k_x = torch.floor(torch.log2((4.0 / x_amax.clamp_min(1e-12)).clamp_min(1e-12))).clamp(-12.0, 12.0)
    x_pre = torch.where(x_ok, torch.exp2(k_x), torch.ones_like(k_x))

    x_top = torch.where(
        torch.isfinite(x_amax) & (x_amax > 0.0),
        (x_amax * x_pre).clamp_min(1e-12),
        torch.ones_like(x_amax),
    )
    max_prod = min(4096.0, max(0.5, 32768.0 / max(float(B), 1.0)))
    e_tgt = torch.clamp(max_prod / x_top, max=2048.0)

    e_ok = torch.isfinite(e_amax) & (e_amax > 1e-20)
    k_e_max = 15.0 if e_l.dtype == torch.float16 else 20.0
    k_e = torch.floor(torch.log2((e_tgt / e_amax.clamp_min(1e-20)).clamp_min(1e-20))).clamp(-14.0, k_e_max)
    e_pre = torch.where(e_ok, torch.exp2(k_e), torch.ones_like(k_e))

    if e_l.dtype == torch.float16:
        e_h = (e_l * e_pre.to(torch.float16)).contiguous()
    else:
        e_h = (e_l.float() * e_pre).to(torch.float16).contiguous()

    if x_f32 is not None:
        x_h = (x_f32 * x_pre).to(torch.float16).contiguous()
    else:
        assert x_h0 is not None
        x_h = (x_h0 * x_pre.to(torch.float16)).contiguous()

    inv_b_t = (eff_sc_t / (max(float(B), 1.0) * e_pre * x_pre)).reshape(1).contiguous()
    return e_h, x_h, inv_b_t


# =============================================================================
# 1. OpenAI Triton @triton.jit Fused Kernels
# =============================================================================
if _HAS_TRITON:

    @triton.jit
    def _tl_pcg32_bits(seed_u32):
        s = seed_u32.to(tl.uint32)
        st = s * tl.cast(747796405, tl.uint32) + tl.cast(2891336453, tl.uint32)
        shift = ((st >> tl.cast(28, tl.uint32)) & tl.cast(15, tl.uint32)) + tl.cast(4, tl.uint32)
        word = ((st >> shift) ^ st) * tl.cast(277803737, tl.uint32)
        return (word >> tl.cast(22, tl.uint32)) ^ word

    @triton.jit
    def _tl_pcg32_u01(seed_u32):
        out = _tl_pcg32_bits(seed_u32) & tl.cast(0x7FFFFFFF, tl.uint32)
        return out.to(tl.float32) * (1.0 / 2147483648.0)

    @triton.jit
    def _tl_row_hash(seed_i, r_idx, c_idx):
        return (
            seed_i.to(tl.uint32)
            ^ (r_idx.to(tl.uint32) * tl.cast(73856093, tl.uint32))
            ^ (c_idx.to(tl.uint32) * tl.cast(19349663, tl.uint32))
        )

    @triton.jit
    def _tl_bf16_bits_to_f32(bits_i16):
        return ((bits_i16.to(tl.int32) & 0xFFFF) << 16).to(tl.float32, bitcast=True)

    @triton.jit
    def _tl_f32_to_bf16_rne_bits(v_f32):
        return v_f32.to(tl.bfloat16).to(tl.int16, bitcast=True)

    @triton.jit
    def _tl_f32_to_bf16_sr_bits(v_f32, h_u32):
        u = v_f32.to(tl.int32, bitcast=True).to(tl.uint32)
        sign = u & tl.cast(0x80000000, tl.uint32)
        mag = u & tl.cast(0x7FFFFFFF, tl.uint32)
        r = _tl_pcg32_bits(h_u32) & tl.cast(0xFFFF, tl.uint32)
        mag_sr = (mag + r) & tl.cast(0x7FFF0000, tl.uint32)
        out_u16 = ((sign | mag_sr) >> tl.cast(16, tl.uint32)).to(tl.int32)
        sat_u16 = ((sign | tl.cast(0x7F7F0000, tl.uint32)) >> tl.cast(16, tl.uint32)).to(tl.int32)
        inf_u16 = ((sign | tl.cast(0x7F800000, tl.uint32)) >> tl.cast(16, tl.uint32)).to(tl.int32)
        res_u16 = tl.where(
            mag > tl.cast(0x7F800000, tl.uint32),
            0x7FC0,
            tl.where(
                mag == tl.cast(0x7F800000, tl.uint32),
                inf_u16,
                tl.where(mag >= tl.cast(0x7F7F0000, tl.uint32), sat_u16, out_u16),
            ),
        )
        return res_u16.to(tl.int16)

    @triton.jit
    def _tl_fp16_sr_ord_s16(w_tgt, ord_min, ord_max, w_lim, u):
        w_c = tl.minimum(tl.maximum(w_tgt, -w_lim), w_lim)
        q0 = w_c.to(tl.float16)
        v0 = q0.to(tl.float32)
        diff = w_c - v0
        s0 = q0.to(tl.int16, bitcast=True).to(tl.int32)
        o0 = tl.where(s0 < 0, s0 ^ 0x7FFF, s0)
        dir_step = tl.where(diff > 0.0, 1, tl.where(diff < 0.0, -1, 0))
        o1 = tl.minimum(tl.maximum(o0 + dir_step, ord_min), ord_max)
        s1 = tl.where(o1 < 0, o1 ^ 0x7FFF, o1).to(tl.int16)
        v1 = s1.to(tl.float16, bitcast=True).to(tl.float32)
        denom = tl.maximum(tl.abs(v1 - v0), 1e-30)
        prob = tl.minimum(tl.maximum(tl.abs(diff) / denom, 0.0), 1.0)
        o_new = tl.minimum(tl.maximum(tl.where(u < prob, o1, o0), ord_min), ord_max)
        return tl.where(o_new < 0, o_new ^ 0x7FFF, o_new).to(tl.int16)

    @triton.jit
    def _tl_f8_ord_to_f32(o):
        mag = tl.where(o < 0, -1 - o, o)
        e4 = (mag >> 3) & 0xF
        m3 = mag & 7
        sub = mag.to(tl.float32) * (1.0 / 512.0)
        norm_bits = ((e4 + 120) << 23) | (m3 << 20)
        norm = norm_bits.to(tl.float32, bitcast=True)
        v_abs = tl.where(e4 == 0, sub, norm)
        return tl.where(o < 0, -v_abs, v_abs)

    @triton.jit
    def _tl_f8_raw_to_f32(raw_i32):
        mag = raw_i32 & 0x7F
        e4 = (mag >> 3) & 0xF
        m3 = mag & 7
        sub = mag.to(tl.float32) * (1.0 / 512.0)
        norm_bits = ((e4 + 120) << 23) | (m3 << 20)
        norm = norm_bits.to(tl.float32, bitcast=True)
        v_abs = tl.where(mag == 0x7F, 0.0, tl.where(e4 == 0, sub, norm))
        return tl.where((raw_i32 & 0x80) != 0, -v_abs, v_abs)

    @triton.jit
    def _tl_exp2_i8_shift(rs_i8):
        exp_i = tl.minimum(tl.maximum(rs_i8.to(tl.int32) + 127, 1), 254)
        return (exp_i << 23).to(tl.float32, bitcast=True)

    @triton.jit
    def _tl_fp8_sr_ord_o1(st_tgt, ord_min, ord_max, u):
        v_min = _tl_f8_ord_to_f32(ord_min)
        v_max = _tl_f8_ord_to_f32(ord_max)
        a_c = tl.minimum(tl.abs(st_tgt), 448.0)
        mag_sub = tl.minimum(tl.maximum((a_c * 512.0).to(tl.int32), 0), 7)
        fb = a_c.to(tl.int32, bitcast=True)
        e4 = ((fb >> 23) & 0xFF) - 120
        m3 = (fb >> 20) & 7
        mag_norm = tl.minimum(tl.maximum((e4 << 3) | m3, 8), 126)
        mag_lo = tl.where(a_c < 0.015625, mag_sub, mag_norm)
        mag_hi = tl.minimum(mag_lo + 1, 126)

        is_neg = st_tgt < 0.0
        o_lo = tl.where(is_neg, -1 - mag_hi, mag_lo)
        o_hi = tl.where(is_neg, -1 - mag_lo, mag_hi)
        v0 = _tl_f8_ord_to_f32(o_lo)
        v1 = _tl_f8_ord_to_f32(o_hi)
        denom = tl.maximum(v1 - v0, 1e-30)
        prob = tl.minimum(tl.maximum((st_tgt - v0) / denom, 0.0), 1.0)
        o_mid = tl.minimum(tl.maximum(tl.where(u < prob, o_hi, o_lo), ord_min), ord_max)
        return tl.where(st_tgt <= v_min, ord_min, tl.where(st_tgt >= v_max, ord_max, o_mid))

    @triton.jit
    def _triton_quantize_fp8_act_kernel(
        X_ptr,
        Out_i8_ptr,
        Scale_ptr,
        N,
        seed_i,
        IS_SR: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < N
        sc_v = tl.maximum(tl.load(Scale_ptr), 1e-12)
        x_v = tl.load(X_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        st_tgt = tl.minimum(tl.maximum(x_v / sc_v, -448.0), 448.0)
        if IS_SR != 0:
            h = seed_i.to(tl.uint32) ^ (offs.to(tl.uint32) * tl.cast(73856093, tl.uint32))
            u = _tl_pcg32_u01(h)
            o_new = _tl_fp8_sr_ord_o1(st_tgt, -127, 126, u)
        else:
            a_c = tl.abs(st_tgt)
            mag_sub = tl.minimum(tl.maximum((a_c * 512.0).to(tl.int32), 0), 7)
            fb = a_c.to(tl.int32, bitcast=True)
            e4 = ((fb >> 23) & 0xFF) - 120
            m3 = (fb >> 20) & 7
            mag_norm = tl.minimum(tl.maximum((e4 << 3) | m3, 8), 126)
            mag_lo = tl.where(a_c < 0.015625, mag_sub, mag_norm)
            mag_hi = tl.minimum(mag_lo + 1, 126)
            v_lo = _tl_f8_ord_to_f32(mag_lo)
            v_hi = _tl_f8_ord_to_f32(mag_hi)
            d_lo = a_c - v_lo
            d_hi = v_hi - a_c
            # IEEE-754 round-to-nearest-even in magnitude
            pick_hi = (d_lo > d_hi) | ((d_lo == d_hi) & ((mag_lo & 1) != 0))
            mag_res = tl.minimum(tl.maximum(tl.where(pick_hi, mag_hi, mag_lo), 0), 126)
            o_new = tl.where(st_tgt < 0.0, -1 - mag_res, mag_res)
        s_new = tl.where(o_new < 0, o_new ^ 0x7F, o_new).to(tl.int8)
        tl.store(Out_i8_ptr + offs, s_new, mask=mask)

    @triton.jit
    def _triton_dequant_fp8_to_fp16_kernel(
        W_i8_ptr,
        RowShift_ptr,
        Out_f16_ptr,
        O,
        I,
        w_scale,
        HAS_RS: tl.constexpr,
        BLOCK_O: tl.constexpr,
        BLOCK_I: tl.constexpr,
    ):
        pid_i = tl.program_id(0)
        pid_o = tl.program_id(1)
        offs_o = pid_o * BLOCK_O + tl.arange(0, BLOCK_O)
        offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
        mask_o = offs_o < O
        mask = mask_o[:, None] & (offs_i[None, :] < I)
        raw_i32 = tl.load(W_i8_ptr + offs_o[:, None] * I + offs_i[None, :], mask=mask, other=0).to(tl.int32)
        w_f32 = _tl_f8_raw_to_f32(raw_i32)
        if HAS_RS != 0:
            rs = tl.load(RowShift_ptr + offs_o, mask=mask_o, other=0)
            r_sc = w_scale * _tl_exp2_i8_shift(rs)[:, None]
        else:
            r_sc = w_scale
        tl.store(Out_f16_ptr + offs_o[:, None] * I + offs_i[None, :], (w_f32 * r_sc).to(tl.float16), mask=mask)

    @triton.jit
    def _triton_fused_row_rms_grad_sr_ulp_fp16_kernel(
        W_i16_ptr,
        G_sum_ptr,
        inv_b_ptr,
        O,
        I,
        seed_i,
        ord_min,
        ord_max,
        use_row_rms,
        lr,
        w_lim,
        wd,
        rms_div,
        use_fanin_wrms,
        step_cap,
        BLOCK_I: tl.constexpr,
        SINGLE_PASS: tl.constexpr = 0,
    ):
        r = tl.program_id(0)
        if r >= O:
            return
        inv_b = tl.load(inv_b_ptr)
        row_off = r * I
        eff_lr = lr
        if SINGLE_PASS != 0:
            offs_c = tl.arange(0, BLOCK_I)
            m_c = offs_c < I
            g_v = tl.load(G_sum_ptr + row_off + offs_c, mask=m_c, other=0.0).to(tl.float32)
            w_s = tl.load(W_i16_ptr + row_off + offs_c, mask=m_c, other=0).to(tl.int16)
            w_cur = w_s.to(tl.float16, bitcast=True).to(tl.float32)
            if (use_row_rms != 0) or (step_cap > 0.0):
                g_h = g_v * inv_b
                sum_g2 = tl.sum(tl.where(m_c, g_h * g_h, 0.0), axis=0)
                sum_w2 = tl.sum(tl.where(m_c, w_cur * w_cur, 0.0), axis=0)
                inv_i = 1.0 / tl.maximum(I.to(tl.float32), 1.0)
                g_rms = tl.sqrt(sum_g2 * inv_i)
                s_i = tl.sqrt(inv_i)
                fanin_mode = (use_fanin_wrms != 0) and (I > 1024)
                lo_w = tl.where(fanin_mode, 0.35 * s_i, 0.03)
                hi_w = tl.where(fanin_mode, 2.5 * s_i, tl.maximum(2.5 * s_i, 0.05))
                w_rms = tl.minimum(tl.maximum(tl.sqrt(sum_w2 * inv_i), lo_w), hi_w)
                if use_row_rms != 0:
                    target_r = w_rms / rms_div
                    floor_r = target_r * (1.0 / 5.5)
                    eff_lr = lr * (target_r / tl.sqrt(g_rms * g_rms + floor_r * floor_r + 1e-12))
                if step_cap > 0.0:
                    cur_step_rms = eff_lr * g_rms
                    max_step_rms = step_cap * w_rms
                    eff_lr = tl.where(
                        cur_step_rms > max_step_rms,
                        eff_lr * (max_step_rms / tl.maximum(cur_step_rms, 1e-12)),
                        eff_lr,
                    )
            w_tgt = w_cur + (eff_lr * inv_b) * g_v - wd * w_cur
            u = _tl_pcg32_u01(_tl_row_hash(seed_i, r, offs_c))
            s_new = _tl_fp16_sr_ord_s16(w_tgt, ord_min, ord_max, w_lim, u)
            tl.store(W_i16_ptr + row_off + offs_c, s_new, mask=m_c)
            return

        if (use_row_rms != 0) or (step_cap > 0.0):
            sum_g2 = 0.0
            sum_w2 = 0.0
            for c0 in range(0, I, BLOCK_I):
                offs_c = c0 + tl.arange(0, BLOCK_I)
                m_c = offs_c < I
                g_h = tl.load(G_sum_ptr + row_off + offs_c, mask=m_c, other=0.0).to(tl.float32) * inv_b
                w_s = tl.load(W_i16_ptr + row_off + offs_c, mask=m_c, other=0).to(tl.int16)
                w_v = w_s.to(tl.float16, bitcast=True).to(tl.float32)
                sum_g2 += tl.sum(tl.where(m_c, g_h * g_h, 0.0), axis=0)
                sum_w2 += tl.sum(tl.where(m_c, w_v * w_v, 0.0), axis=0)
            inv_i = 1.0 / tl.maximum(I.to(tl.float32), 1.0)
            g_rms = tl.sqrt(sum_g2 * inv_i)
            s_i = tl.sqrt(inv_i)
            fanin_mode = (use_fanin_wrms != 0) and (I > 1024)
            lo_w = tl.where(fanin_mode, 0.35 * s_i, 0.03)
            hi_w = tl.where(fanin_mode, 2.5 * s_i, tl.maximum(2.5 * s_i, 0.05))
            w_rms = tl.minimum(tl.maximum(tl.sqrt(sum_w2 * inv_i), lo_w), hi_w)
            if use_row_rms != 0:
                target_r = w_rms / rms_div
                floor_r = target_r * (1.0 / 5.5)
                eff_lr = lr * (target_r / tl.sqrt(g_rms * g_rms + floor_r * floor_r + 1e-12))
            if step_cap > 0.0:
                cur_step_rms = eff_lr * g_rms
                max_step_rms = step_cap * w_rms
                eff_lr = tl.where(
                    cur_step_rms > max_step_rms,
                    eff_lr * (max_step_rms / tl.maximum(cur_step_rms, 1e-12)),
                    eff_lr,
                )

        eff_lr_inv_b = eff_lr * inv_b
        for c0 in range(0, I, BLOCK_I):
            offs_c = c0 + tl.arange(0, BLOCK_I)
            m_c = offs_c < I
            w_s = tl.load(W_i16_ptr + row_off + offs_c, mask=m_c, other=0).to(tl.int16)
            w_cur = w_s.to(tl.float16, bitcast=True).to(tl.float32)
            g_v = tl.load(G_sum_ptr + row_off + offs_c, mask=m_c, other=0.0).to(tl.float32)
            w_tgt = w_cur + eff_lr_inv_b * g_v - wd * w_cur
            u = _tl_pcg32_u01(_tl_row_hash(seed_i, r, offs_c))
            s_new = _tl_fp16_sr_ord_s16(w_tgt, ord_min, ord_max, w_lim, u)
            tl.store(W_i16_ptr + row_off + offs_c, s_new, mask=m_c)

    @triton.jit
    def _triton_fused_row_rms_grad_sr_ulp_fp8_kernel(
        W_i8_ptr,
        G_sum_ptr,
        RowShift_ptr,
        inv_b_ptr,
        O,
        I,
        seed_i,
        ord_min,
        ord_max,
        use_row_rms,
        lr,
        w_scale,
        wd,
        rms_div,
        has_row_shift,
        use_fanin_wrms,
        step_cap,
        BLOCK_I: tl.constexpr,
        SINGLE_PASS: tl.constexpr = 0,
    ):
        r = tl.program_id(0)
        if r >= O:
            return
        inv_b = tl.load(inv_b_ptr)
        rs_r = tl.load(RowShift_ptr + r, mask=(has_row_shift != 0), other=0)
        row_scale = tl.where(has_row_shift != 0, w_scale * _tl_exp2_i8_shift(rs_r), w_scale)
        inv_scale = 1.0 / row_scale
        row_off = r * I
        eff_lr = lr
        if SINGLE_PASS != 0:
            offs_c = tl.arange(0, BLOCK_I)
            m_c = offs_c < I
            g_v = tl.load(G_sum_ptr + row_off + offs_c, mask=m_c, other=0.0).to(tl.float32)
            s_c = tl.load(W_i8_ptr + row_off + offs_c, mask=m_c, other=0).to(tl.int32)
            o_cur = tl.where(s_c < 0, s_c ^ 0x7F, s_c)
            w_cur = _tl_f8_ord_to_f32(o_cur) * row_scale
            if (use_row_rms != 0) or (step_cap > 0.0):
                g_h = g_v * inv_b
                sum_g2 = tl.sum(tl.where(m_c, g_h * g_h, 0.0), axis=0)
                sum_w2 = tl.sum(tl.where(m_c, w_cur * w_cur, 0.0), axis=0)
                inv_i = 1.0 / tl.maximum(I.to(tl.float32), 1.0)
                g_rms = tl.sqrt(sum_g2 * inv_i)
                s_i = tl.sqrt(inv_i)
                fanin_mode = (use_fanin_wrms != 0) and (I > 1024)
                lo_w = tl.where(fanin_mode, 0.35 * s_i, 0.03)
                hi_w = tl.where(fanin_mode, 2.5 * s_i, tl.maximum(2.5 * s_i, 0.05))
                w_rms = tl.minimum(tl.maximum(tl.sqrt(sum_w2 * inv_i), lo_w), hi_w)
                if use_row_rms != 0:
                    target_r = w_rms / rms_div
                    floor_r = target_r * (1.0 / 5.5)
                    eff_lr = lr * (target_r / tl.sqrt(g_rms * g_rms + floor_r * floor_r + 1e-12))
                if step_cap > 0.0:
                    cur_step_rms = eff_lr * g_rms
                    max_step_rms = step_cap * w_rms
                    eff_lr = tl.where(
                        cur_step_rms > max_step_rms,
                        eff_lr * (max_step_rms / tl.maximum(cur_step_rms, 1e-12)),
                        eff_lr,
                    )
            st_tgt = (w_cur + (eff_lr * inv_b) * g_v - wd * w_cur) * inv_scale
            u = _tl_pcg32_u01(_tl_row_hash(seed_i, r, offs_c))
            o_new = _tl_fp8_sr_ord_o1(st_tgt, ord_min, ord_max, u)
            s_new = tl.where(o_new < 0, o_new ^ 0x7F, o_new).to(tl.int8)
            tl.store(W_i8_ptr + row_off + offs_c, s_new, mask=m_c)
            return

        if (use_row_rms != 0) or (step_cap > 0.0):
            sum_g2 = 0.0
            sum_w2 = 0.0
            for c0 in range(0, I, BLOCK_I):
                offs_c = c0 + tl.arange(0, BLOCK_I)
                m_c = offs_c < I
                g_h = tl.load(G_sum_ptr + row_off + offs_c, mask=m_c, other=0.0).to(tl.float32) * inv_b
                s_c = tl.load(W_i8_ptr + row_off + offs_c, mask=m_c, other=0).to(tl.int32)
                o_c = tl.where(s_c < 0, s_c ^ 0x7F, s_c)
                w_v = _tl_f8_ord_to_f32(o_c) * row_scale
                sum_g2 += tl.sum(tl.where(m_c, g_h * g_h, 0.0), axis=0)
                sum_w2 += tl.sum(tl.where(m_c, w_v * w_v, 0.0), axis=0)
            inv_i = 1.0 / tl.maximum(I.to(tl.float32), 1.0)
            g_rms = tl.sqrt(sum_g2 * inv_i)
            s_i = tl.sqrt(inv_i)
            fanin_mode = (use_fanin_wrms != 0) and (I > 1024)
            lo_w = tl.where(fanin_mode, 0.35 * s_i, 0.03)
            hi_w = tl.where(fanin_mode, 2.5 * s_i, tl.maximum(2.5 * s_i, 0.05))
            w_rms = tl.minimum(tl.maximum(tl.sqrt(sum_w2 * inv_i), lo_w), hi_w)
            if use_row_rms != 0:
                target_r = w_rms / rms_div
                floor_r = target_r * (1.0 / 5.5)
                eff_lr = lr * (target_r / tl.sqrt(g_rms * g_rms + floor_r * floor_r + 1e-12))
            if step_cap > 0.0:
                cur_step_rms = eff_lr * g_rms
                max_step_rms = step_cap * w_rms
                eff_lr = tl.where(
                    cur_step_rms > max_step_rms,
                    eff_lr * (max_step_rms / tl.maximum(cur_step_rms, 1e-12)),
                    eff_lr,
                )

        eff_lr_inv_b = eff_lr * inv_b
        for c0 in range(0, I, BLOCK_I):
            offs_c = c0 + tl.arange(0, BLOCK_I)
            m_c = offs_c < I
            s_c = tl.load(W_i8_ptr + row_off + offs_c, mask=m_c, other=0).to(tl.int32)
            o_cur = tl.where(s_c < 0, s_c ^ 0x7F, s_c)
            w_cur = _tl_f8_ord_to_f32(o_cur) * row_scale
            g_v = tl.load(G_sum_ptr + row_off + offs_c, mask=m_c, other=0.0).to(tl.float32)
            st_tgt = (w_cur + eff_lr_inv_b * g_v - wd * w_cur) * inv_scale
            u = _tl_pcg32_u01(_tl_row_hash(seed_i, r, offs_c))
            o_new = _tl_fp8_sr_ord_o1(st_tgt, ord_min, ord_max, u)
            s_new = tl.where(o_new < 0, o_new ^ 0x7F, o_new).to(tl.int8)
            tl.store(W_i8_ptr + row_off + offs_c, s_new, mask=m_c)

    @triton.jit
    def _triton_fused_ch_scale_grad_sr_ulp_fp16_kernel(
        W_i16_ptr,
        G_sum_ptr,
        ChScale_ptr,
        O,
        I,
        seed_i,
        ord_min,
        ord_max,
        scale_axis,
        lr,
        w_lim,
        wd,
        use_fanin_wrms,
        step_cap,
        BLOCK_I: tl.constexpr,
        SINGLE_PASS: tl.constexpr = 0,
    ):
        r = tl.program_id(0)
        if r >= O:
            return
        row_off = r * I
        row_mult = tl.where(scale_axis == 0, lr * tl.load(ChScale_ptr + r), lr)
        alpha_row = 1.0
        if SINGLE_PASS != 0:
            offs_c = tl.arange(0, BLOCK_I)
            m_c = offs_c < I
            g_v = tl.load(G_sum_ptr + row_off + offs_c, mask=m_c, other=0.0).to(tl.float32)
            eff_mult = tl.where(
                scale_axis == 0,
                row_mult,
                row_mult * tl.load(ChScale_ptr + offs_c, mask=m_c, other=1.0),
            )
            w_s = tl.load(W_i16_ptr + row_off + offs_c, mask=m_c, other=0).to(tl.int16)
            w_cur = w_s.to(tl.float16, bitcast=True).to(tl.float32)
            u_v = eff_mult * g_v
            if step_cap > 0.0:
                sum_u2 = tl.sum(tl.where(m_c, u_v * u_v, 0.0), axis=0)
                sum_w2 = tl.sum(tl.where(m_c, w_cur * w_cur, 0.0), axis=0)
                inv_i = 1.0 / tl.maximum(I.to(tl.float32), 1.0)
                u_rms = tl.sqrt(sum_u2 * inv_i)
                s_i = tl.sqrt(inv_i)
                fanin_mode = (use_fanin_wrms != 0) and (I > 1024)
                lo_w = tl.where(fanin_mode, 0.35 * s_i, 0.03)
                hi_w = tl.where(fanin_mode, 2.5 * s_i, tl.maximum(2.5 * s_i, 0.05))
                w_rms = tl.minimum(tl.maximum(tl.sqrt(sum_w2 * inv_i), lo_w), hi_w)
                max_step_rms = step_cap * w_rms
                alpha_row = tl.where(u_rms > max_step_rms, max_step_rms / tl.maximum(u_rms, 1e-12), 1.0)
            w_tgt = w_cur + alpha_row * u_v - wd * w_cur
            u = _tl_pcg32_u01(_tl_row_hash(seed_i, r, offs_c))
            s_new = _tl_fp16_sr_ord_s16(w_tgt, ord_min, ord_max, w_lim, u)
            tl.store(W_i16_ptr + row_off + offs_c, s_new, mask=m_c)
            return

        if step_cap > 0.0:
            sum_u2 = 0.0
            sum_w2 = 0.0
            for c0 in range(0, I, BLOCK_I):
                offs_c = c0 + tl.arange(0, BLOCK_I)
                m_c = offs_c < I
                g_v = tl.load(G_sum_ptr + row_off + offs_c, mask=m_c, other=0.0).to(tl.float32)
                eff_mult = tl.where(
                    scale_axis == 0,
                    row_mult,
                    row_mult * tl.load(ChScale_ptr + offs_c, mask=m_c, other=1.0),
                )
                u_v = eff_mult * g_v
                w_s = tl.load(W_i16_ptr + row_off + offs_c, mask=m_c, other=0).to(tl.int16)
                w_v = w_s.to(tl.float16, bitcast=True).to(tl.float32)
                sum_u2 += tl.sum(tl.where(m_c, u_v * u_v, 0.0), axis=0)
                sum_w2 += tl.sum(tl.where(m_c, w_v * w_v, 0.0), axis=0)
            inv_i = 1.0 / tl.maximum(I.to(tl.float32), 1.0)
            u_rms = tl.sqrt(sum_u2 * inv_i)
            s_i = tl.sqrt(inv_i)
            fanin_mode = (use_fanin_wrms != 0) and (I > 1024)
            lo_w = tl.where(fanin_mode, 0.35 * s_i, 0.03)
            hi_w = tl.where(fanin_mode, 2.5 * s_i, tl.maximum(2.5 * s_i, 0.05))
            w_rms = tl.minimum(tl.maximum(tl.sqrt(sum_w2 * inv_i), lo_w), hi_w)
            max_step_rms = step_cap * w_rms
            alpha_row = tl.where(u_rms > max_step_rms, max_step_rms / tl.maximum(u_rms, 1e-12), 1.0)

        for c0 in range(0, I, BLOCK_I):
            offs_c = c0 + tl.arange(0, BLOCK_I)
            m_c = offs_c < I
            eff_mult = (
                tl.where(
                    scale_axis == 0,
                    row_mult,
                    row_mult * tl.load(ChScale_ptr + offs_c, mask=m_c, other=1.0),
                )
                * alpha_row
            )
            w_s = tl.load(W_i16_ptr + row_off + offs_c, mask=m_c, other=0).to(tl.int16)
            w_cur = w_s.to(tl.float16, bitcast=True).to(tl.float32)
            g_v = tl.load(G_sum_ptr + row_off + offs_c, mask=m_c, other=0.0).to(tl.float32)
            w_tgt = w_cur + eff_mult * g_v - wd * w_cur
            u = _tl_pcg32_u01(_tl_row_hash(seed_i, r, offs_c))
            s_new = _tl_fp16_sr_ord_s16(w_tgt, ord_min, ord_max, w_lim, u)
            tl.store(W_i16_ptr + row_off + offs_c, s_new, mask=m_c)

    @triton.jit
    def _triton_fused_ch_scale_grad_sr_ulp_fp8_kernel(
        W_i8_ptr,
        G_sum_ptr,
        RowShift_ptr,
        ChScale_ptr,
        O,
        I,
        seed_i,
        ord_min,
        ord_max,
        scale_axis,
        lr,
        w_scale,
        wd,
        has_row_shift,
        use_fanin_wrms,
        step_cap,
        BLOCK_I: tl.constexpr,
        SINGLE_PASS: tl.constexpr = 0,
    ):
        r = tl.program_id(0)
        if r >= O:
            return
        rs_r = tl.load(RowShift_ptr + r, mask=(has_row_shift != 0), other=0)
        row_scale = tl.where(has_row_shift != 0, w_scale * _tl_exp2_i8_shift(rs_r), w_scale)
        inv_scale = 1.0 / row_scale
        row_off = r * I
        row_mult = tl.where(scale_axis == 0, lr * tl.load(ChScale_ptr + r), lr)
        alpha_row = 1.0
        if SINGLE_PASS != 0:
            offs_c = tl.arange(0, BLOCK_I)
            m_c = offs_c < I
            g_v = tl.load(G_sum_ptr + row_off + offs_c, mask=m_c, other=0.0).to(tl.float32)
            eff_mult = tl.where(
                scale_axis == 0,
                row_mult,
                row_mult * tl.load(ChScale_ptr + offs_c, mask=m_c, other=1.0),
            )
            s_c = tl.load(W_i8_ptr + row_off + offs_c, mask=m_c, other=0).to(tl.int32)
            o_cur = tl.where(s_c < 0, s_c ^ 0x7F, s_c)
            w_cur = _tl_f8_ord_to_f32(o_cur) * row_scale
            u_v = eff_mult * g_v
            if step_cap > 0.0:
                sum_u2 = tl.sum(tl.where(m_c, u_v * u_v, 0.0), axis=0)
                sum_w2 = tl.sum(tl.where(m_c, w_cur * w_cur, 0.0), axis=0)
                inv_i = 1.0 / tl.maximum(I.to(tl.float32), 1.0)
                u_rms = tl.sqrt(sum_u2 * inv_i)
                s_i = tl.sqrt(inv_i)
                fanin_mode = (use_fanin_wrms != 0) and (I > 1024)
                lo_w = tl.where(fanin_mode, 0.35 * s_i, 0.03)
                hi_w = tl.where(fanin_mode, 2.5 * s_i, tl.maximum(2.5 * s_i, 0.05))
                w_rms = tl.minimum(tl.maximum(tl.sqrt(sum_w2 * inv_i), lo_w), hi_w)
                max_step_rms = step_cap * w_rms
                alpha_row = tl.where(u_rms > max_step_rms, max_step_rms / tl.maximum(u_rms, 1e-12), 1.0)
            st_tgt = (w_cur + alpha_row * u_v - wd * w_cur) * inv_scale
            u = _tl_pcg32_u01(_tl_row_hash(seed_i, r, offs_c))
            o_new = _tl_fp8_sr_ord_o1(st_tgt, ord_min, ord_max, u)
            s_new = tl.where(o_new < 0, o_new ^ 0x7F, o_new).to(tl.int8)
            tl.store(W_i8_ptr + row_off + offs_c, s_new, mask=m_c)
            return

        if step_cap > 0.0:
            sum_u2 = 0.0
            sum_w2 = 0.0
            for c0 in range(0, I, BLOCK_I):
                offs_c = c0 + tl.arange(0, BLOCK_I)
                m_c = offs_c < I
                g_v = tl.load(G_sum_ptr + row_off + offs_c, mask=m_c, other=0.0).to(tl.float32)
                eff_mult = tl.where(
                    scale_axis == 0,
                    row_mult,
                    row_mult * tl.load(ChScale_ptr + offs_c, mask=m_c, other=1.0),
                )
                u_v = eff_mult * g_v
                s_c = tl.load(W_i8_ptr + row_off + offs_c, mask=m_c, other=0).to(tl.int32)
                o_c = tl.where(s_c < 0, s_c ^ 0x7F, s_c)
                w_v = _tl_f8_ord_to_f32(o_c) * row_scale
                sum_u2 += tl.sum(tl.where(m_c, u_v * u_v, 0.0), axis=0)
                sum_w2 += tl.sum(tl.where(m_c, w_v * w_v, 0.0), axis=0)
            inv_i = 1.0 / tl.maximum(I.to(tl.float32), 1.0)
            u_rms = tl.sqrt(sum_u2 * inv_i)
            s_i = tl.sqrt(inv_i)
            fanin_mode = (use_fanin_wrms != 0) and (I > 1024)
            lo_w = tl.where(fanin_mode, 0.35 * s_i, 0.03)
            hi_w = tl.where(fanin_mode, 2.5 * s_i, tl.maximum(2.5 * s_i, 0.05))
            w_rms = tl.minimum(tl.maximum(tl.sqrt(sum_w2 * inv_i), lo_w), hi_w)
            max_step_rms = step_cap * w_rms
            alpha_row = tl.where(u_rms > max_step_rms, max_step_rms / tl.maximum(u_rms, 1e-12), 1.0)

        for c0 in range(0, I, BLOCK_I):
            offs_c = c0 + tl.arange(0, BLOCK_I)
            m_c = offs_c < I
            eff_mult = (
                tl.where(
                    scale_axis == 0,
                    row_mult,
                    row_mult * tl.load(ChScale_ptr + offs_c, mask=m_c, other=1.0),
                )
                * alpha_row
            )
            s_c = tl.load(W_i8_ptr + row_off + offs_c, mask=m_c, other=0).to(tl.int32)
            o_cur = tl.where(s_c < 0, s_c ^ 0x7F, s_c)
            w_cur = _tl_f8_ord_to_f32(o_cur) * row_scale
            g_v = tl.load(G_sum_ptr + row_off + offs_c, mask=m_c, other=0.0).to(tl.float32)
            st_tgt = (w_cur + eff_mult * g_v - wd * w_cur) * inv_scale
            u = _tl_pcg32_u01(_tl_row_hash(seed_i, r, offs_c))
            o_new = _tl_fp8_sr_ord_o1(st_tgt, ord_min, ord_max, u)
            s_new = tl.where(o_new < 0, o_new ^ 0x7F, o_new).to(tl.int8)
            tl.store(W_i8_ptr + row_off + offs_c, s_new, mask=m_c)

    @triton.jit
    def _triton_fused_adamw_grad_sr_ulp_fp16_kernel(
        W_i16_ptr,
        G_sum_ptr,
        M_i16_ptr,
        V_i16_ptr,
        inv_b_ptr,
        O,
        I,
        seed_i,
        ord_min,
        ord_max,
        step_sz,
        inv_bc2,
        eps,
        w_lim,
        wd,
        use_fanin_wrms,
        step_cap,
        mom_sr,
        BLOCK_I: tl.constexpr,
        SINGLE_PASS: tl.constexpr = 0,
    ):
        r = tl.program_id(0)
        if r >= O:
            return
        inv_b = tl.load(inv_b_ptr)
        row_off = r * I
        if SINGLE_PASS != 0:
            offs_c = tl.arange(0, BLOCK_I)
            m_c = offs_c < I
            g_v = tl.load(G_sum_ptr + row_off + offs_c, mask=m_c, other=0.0).to(tl.float32) * inv_b
            m_prev = _tl_bf16_bits_to_f32(tl.load(M_i16_ptr + row_off + offs_c, mask=m_c, other=0))
            v_prev = _tl_bf16_bits_to_f32(tl.load(V_i16_ptr + row_off + offs_c, mask=m_c, other=0))
            m_new = 0.9 * m_prev + 0.1 * g_v
            v_new = 0.999 * v_prev + 0.001 * (g_v * g_v)
            h = _tl_row_hash(seed_i, r, offs_c)
            mb = tl.where(
                mom_sr != 0,
                _tl_f32_to_bf16_sr_bits(m_new, h ^ tl.cast(0x9E3779B9, tl.uint32)),
                _tl_f32_to_bf16_rne_bits(m_new),
            )
            vb = tl.where(
                mom_sr != 0,
                _tl_f32_to_bf16_sr_bits(tl.maximum(v_new, 0.0), h ^ tl.cast(0x5BD1E995, tl.uint32)),
                _tl_f32_to_bf16_rne_bits(v_new),
            )
            tl.store(M_i16_ptr + row_off + offs_c, mb, mask=m_c)
            tl.store(V_i16_ptr + row_off + offs_c, vb, mask=m_c)
            m_dec = _tl_bf16_bits_to_f32(mb)
            v_dec = _tl_bf16_bits_to_f32(vb)
            raw_dir = m_dec / (tl.sqrt(tl.maximum(v_dec, 0.0)) * inv_bc2 + eps)
            w_cur = tl.load(W_i16_ptr + row_off + offs_c, mask=m_c, other=0).to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
            step_sz_eff = step_sz
            if step_cap > 0.0:
                u_step = step_sz * raw_dir
                sum_u2 = tl.sum(tl.where(m_c, u_step * u_step, 0.0), axis=0)
                sum_w2 = tl.sum(tl.where(m_c, w_cur * w_cur, 0.0), axis=0)
                inv_i = 1.0 / tl.maximum(I.to(tl.float32), 1.0)
                u_rms = tl.sqrt(sum_u2 * inv_i)
                s_i = tl.sqrt(inv_i)
                fanin_mode = (use_fanin_wrms != 0) and (I > 1024)
                lo_w = tl.where(fanin_mode, 0.35 * s_i, 0.03)
                hi_w = tl.where(fanin_mode, 2.5 * s_i, tl.maximum(2.5 * s_i, 0.05))
                w_rms = tl.minimum(tl.maximum(tl.sqrt(sum_w2 * inv_i), lo_w), hi_w)
                max_step_rms = step_cap * w_rms
                alpha_row = tl.where(u_rms > max_step_rms, max_step_rms / tl.maximum(u_rms, 1e-12), 1.0)
                step_sz_eff = step_sz * alpha_row
            w_tgt = w_cur + step_sz_eff * raw_dir - wd * w_cur
            u = _tl_pcg32_u01(h)
            s_new = _tl_fp16_sr_ord_s16(w_tgt, ord_min, ord_max, w_lim, u)
            tl.store(W_i16_ptr + row_off + offs_c, s_new, mask=m_c)
            return

        if step_cap > 0.0:
            sum_u2 = 0.0
            sum_w2 = 0.0
            for c0 in range(0, I, BLOCK_I):
                offs_c = c0 + tl.arange(0, BLOCK_I)
                m_c = offs_c < I
                g_v = tl.load(G_sum_ptr + row_off + offs_c, mask=m_c, other=0.0).to(tl.float32) * inv_b
                m_prev = _tl_bf16_bits_to_f32(tl.load(M_i16_ptr + row_off + offs_c, mask=m_c, other=0))
                v_prev = _tl_bf16_bits_to_f32(tl.load(V_i16_ptr + row_off + offs_c, mask=m_c, other=0))
                m_new = 0.9 * m_prev + 0.1 * g_v
                v_new = 0.999 * v_prev + 0.001 * (g_v * g_v)
                h = _tl_row_hash(seed_i, r, offs_c)
                mb = tl.where(
                    mom_sr != 0,
                    _tl_f32_to_bf16_sr_bits(m_new, h ^ tl.cast(0x9E3779B9, tl.uint32)),
                    _tl_f32_to_bf16_rne_bits(m_new),
                )
                vb = tl.where(
                    mom_sr != 0,
                    _tl_f32_to_bf16_sr_bits(tl.maximum(v_new, 0.0), h ^ tl.cast(0x5BD1E995, tl.uint32)),
                    _tl_f32_to_bf16_rne_bits(v_new),
                )
                tl.store(M_i16_ptr + row_off + offs_c, mb, mask=m_c)
                tl.store(V_i16_ptr + row_off + offs_c, vb, mask=m_c)
                m_dec = _tl_bf16_bits_to_f32(mb)
                v_dec = _tl_bf16_bits_to_f32(vb)
                u_step = step_sz * (m_dec / (tl.sqrt(tl.maximum(v_dec, 0.0)) * inv_bc2 + eps))
                wc = tl.load(W_i16_ptr + row_off + offs_c, mask=m_c, other=0).to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
                sum_u2 += tl.sum(tl.where(m_c, u_step * u_step, 0.0), axis=0)
                sum_w2 += tl.sum(tl.where(m_c, wc * wc, 0.0), axis=0)
            inv_i = 1.0 / tl.maximum(I.to(tl.float32), 1.0)
            u_rms = tl.sqrt(sum_u2 * inv_i)
            s_i = tl.sqrt(inv_i)
            fanin_mode = (use_fanin_wrms != 0) and (I > 1024)
            lo_w = tl.where(fanin_mode, 0.35 * s_i, 0.03)
            hi_w = tl.where(fanin_mode, 2.5 * s_i, tl.maximum(2.5 * s_i, 0.05))
            w_rms = tl.minimum(tl.maximum(tl.sqrt(sum_w2 * inv_i), lo_w), hi_w)
            max_step_rms = step_cap * w_rms
            alpha_row = tl.where(u_rms > max_step_rms, max_step_rms / tl.maximum(u_rms, 1e-12), 1.0)
            step_sz_eff = step_sz * alpha_row
            for c0 in range(0, I, BLOCK_I):
                offs_c = c0 + tl.arange(0, BLOCK_I)
                m_c = offs_c < I
                m_dec = _tl_bf16_bits_to_f32(tl.load(M_i16_ptr + row_off + offs_c, mask=m_c, other=0))
                v_dec = _tl_bf16_bits_to_f32(tl.load(V_i16_ptr + row_off + offs_c, mask=m_c, other=0))
                denom = tl.sqrt(tl.maximum(v_dec, 0.0)) * inv_bc2 + eps
                w_cur = tl.load(W_i16_ptr + row_off + offs_c, mask=m_c, other=0).to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
                w_tgt = w_cur + step_sz_eff * (m_dec / denom) - wd * w_cur
                u = _tl_pcg32_u01(_tl_row_hash(seed_i, r, offs_c))
                s_new = _tl_fp16_sr_ord_s16(w_tgt, ord_min, ord_max, w_lim, u)
                tl.store(W_i16_ptr + row_off + offs_c, s_new, mask=m_c)
        else:
            for c0 in range(0, I, BLOCK_I):
                offs_c = c0 + tl.arange(0, BLOCK_I)
                m_c = offs_c < I
                g_v = tl.load(G_sum_ptr + row_off + offs_c, mask=m_c, other=0.0).to(tl.float32) * inv_b
                m_prev = _tl_bf16_bits_to_f32(tl.load(M_i16_ptr + row_off + offs_c, mask=m_c, other=0))
                v_prev = _tl_bf16_bits_to_f32(tl.load(V_i16_ptr + row_off + offs_c, mask=m_c, other=0))
                m_new = 0.9 * m_prev + 0.1 * g_v
                v_new = 0.999 * v_prev + 0.001 * (g_v * g_v)
                h = _tl_row_hash(seed_i, r, offs_c)
                mb = tl.where(
                    mom_sr != 0,
                    _tl_f32_to_bf16_sr_bits(m_new, h ^ tl.cast(0x9E3779B9, tl.uint32)),
                    _tl_f32_to_bf16_rne_bits(m_new),
                )
                vb = tl.where(
                    mom_sr != 0,
                    _tl_f32_to_bf16_sr_bits(tl.maximum(v_new, 0.0), h ^ tl.cast(0x5BD1E995, tl.uint32)),
                    _tl_f32_to_bf16_rne_bits(v_new),
                )
                tl.store(M_i16_ptr + row_off + offs_c, mb, mask=m_c)
                tl.store(V_i16_ptr + row_off + offs_c, vb, mask=m_c)
                m_dec = _tl_bf16_bits_to_f32(mb)
                v_dec = _tl_bf16_bits_to_f32(vb)
                denom = tl.sqrt(tl.maximum(v_dec, 0.0)) * inv_bc2 + eps
                w_cur = tl.load(W_i16_ptr + row_off + offs_c, mask=m_c, other=0).to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
                w_tgt = w_cur + step_sz * (m_dec / denom) - wd * w_cur
                u = _tl_pcg32_u01(h)
                s_new = _tl_fp16_sr_ord_s16(w_tgt, ord_min, ord_max, w_lim, u)
                tl.store(W_i16_ptr + row_off + offs_c, s_new, mask=m_c)

    @triton.jit
    def _triton_fused_adamw_grad_sr_ulp_fp8_kernel(
        W_i8_ptr,
        G_sum_ptr,
        RowShift_ptr,
        M_i16_ptr,
        V_i16_ptr,
        inv_b_ptr,
        O,
        I,
        seed_i,
        ord_min,
        ord_max,
        step_sz,
        inv_bc2,
        eps,
        w_scale,
        wd,
        has_row_shift,
        use_fanin_wrms,
        step_cap,
        mom_sr,
        BLOCK_I: tl.constexpr,
        SINGLE_PASS: tl.constexpr = 0,
    ):
        r = tl.program_id(0)
        if r >= O:
            return
        inv_b = tl.load(inv_b_ptr)
        rs_r = tl.load(RowShift_ptr + r, mask=(has_row_shift != 0), other=0)
        row_scale = tl.where(has_row_shift != 0, w_scale * _tl_exp2_i8_shift(rs_r), w_scale)
        inv_scale = 1.0 / row_scale
        row_off = r * I
        if SINGLE_PASS != 0:
            offs_c = tl.arange(0, BLOCK_I)
            m_c = offs_c < I
            g_v = tl.load(G_sum_ptr + row_off + offs_c, mask=m_c, other=0.0).to(tl.float32) * inv_b
            m_prev = _tl_bf16_bits_to_f32(tl.load(M_i16_ptr + row_off + offs_c, mask=m_c, other=0))
            v_prev = _tl_bf16_bits_to_f32(tl.load(V_i16_ptr + row_off + offs_c, mask=m_c, other=0))
            m_new = 0.9 * m_prev + 0.1 * g_v
            v_new = 0.999 * v_prev + 0.001 * (g_v * g_v)
            h = _tl_row_hash(seed_i, r, offs_c)
            mb = tl.where(
                mom_sr != 0,
                _tl_f32_to_bf16_sr_bits(m_new, h ^ tl.cast(0x9E3779B9, tl.uint32)),
                _tl_f32_to_bf16_rne_bits(m_new),
            )
            vb = tl.where(
                mom_sr != 0,
                _tl_f32_to_bf16_sr_bits(tl.maximum(v_new, 0.0), h ^ tl.cast(0x5BD1E995, tl.uint32)),
                _tl_f32_to_bf16_rne_bits(v_new),
            )
            tl.store(M_i16_ptr + row_off + offs_c, mb, mask=m_c)
            tl.store(V_i16_ptr + row_off + offs_c, vb, mask=m_c)
            m_dec = _tl_bf16_bits_to_f32(mb)
            v_dec = _tl_bf16_bits_to_f32(vb)
            raw_dir = m_dec / (tl.sqrt(tl.maximum(v_dec, 0.0)) * inv_bc2 + eps)
            s_c = tl.load(W_i8_ptr + row_off + offs_c, mask=m_c, other=0).to(tl.int32)
            o_cur = tl.where(s_c < 0, s_c ^ 0x7F, s_c)
            w_cur = _tl_f8_ord_to_f32(o_cur) * row_scale
            step_sz_eff = step_sz
            if step_cap > 0.0:
                u_step = step_sz * raw_dir
                sum_u2 = tl.sum(tl.where(m_c, u_step * u_step, 0.0), axis=0)
                sum_w2 = tl.sum(tl.where(m_c, w_cur * w_cur, 0.0), axis=0)
                inv_i = 1.0 / tl.maximum(I.to(tl.float32), 1.0)
                u_rms = tl.sqrt(sum_u2 * inv_i)
                s_i = tl.sqrt(inv_i)
                fanin_mode = (use_fanin_wrms != 0) and (I > 1024)
                lo_w = tl.where(fanin_mode, 0.35 * s_i, 0.03)
                hi_w = tl.where(fanin_mode, 2.5 * s_i, tl.maximum(2.5 * s_i, 0.05))
                w_rms = tl.minimum(tl.maximum(tl.sqrt(sum_w2 * inv_i), lo_w), hi_w)
                max_step_rms = step_cap * w_rms
                alpha_row = tl.where(u_rms > max_step_rms, max_step_rms / tl.maximum(u_rms, 1e-12), 1.0)
                step_sz_eff = step_sz * alpha_row
            st_tgt = (w_cur + step_sz_eff * raw_dir - wd * w_cur) * inv_scale
            u = _tl_pcg32_u01(h)
            o_new = _tl_fp8_sr_ord_o1(st_tgt, ord_min, ord_max, u)
            s_new = tl.where(o_new < 0, o_new ^ 0x7F, o_new).to(tl.int8)
            tl.store(W_i8_ptr + row_off + offs_c, s_new, mask=m_c)
            return

        if step_cap > 0.0:
            sum_u2 = 0.0
            sum_w2 = 0.0
            for c0 in range(0, I, BLOCK_I):
                offs_c = c0 + tl.arange(0, BLOCK_I)
                m_c = offs_c < I
                g_v = tl.load(G_sum_ptr + row_off + offs_c, mask=m_c, other=0.0).to(tl.float32) * inv_b
                m_prev = _tl_bf16_bits_to_f32(tl.load(M_i16_ptr + row_off + offs_c, mask=m_c, other=0))
                v_prev = _tl_bf16_bits_to_f32(tl.load(V_i16_ptr + row_off + offs_c, mask=m_c, other=0))
                m_new = 0.9 * m_prev + 0.1 * g_v
                v_new = 0.999 * v_prev + 0.001 * (g_v * g_v)
                h = _tl_row_hash(seed_i, r, offs_c)
                mb = tl.where(
                    mom_sr != 0,
                    _tl_f32_to_bf16_sr_bits(m_new, h ^ tl.cast(0x9E3779B9, tl.uint32)),
                    _tl_f32_to_bf16_rne_bits(m_new),
                )
                vb = tl.where(
                    mom_sr != 0,
                    _tl_f32_to_bf16_sr_bits(tl.maximum(v_new, 0.0), h ^ tl.cast(0x5BD1E995, tl.uint32)),
                    _tl_f32_to_bf16_rne_bits(v_new),
                )
                tl.store(M_i16_ptr + row_off + offs_c, mb, mask=m_c)
                tl.store(V_i16_ptr + row_off + offs_c, vb, mask=m_c)
                m_dec = _tl_bf16_bits_to_f32(mb)
                v_dec = _tl_bf16_bits_to_f32(vb)
                u_step = step_sz * (m_dec / (tl.sqrt(tl.maximum(v_dec, 0.0)) * inv_bc2 + eps))
                s_c = tl.load(W_i8_ptr + row_off + offs_c, mask=m_c, other=0).to(tl.int32)
                o_c = tl.where(s_c < 0, s_c ^ 0x7F, s_c)
                wc = _tl_f8_ord_to_f32(o_c) * row_scale
                sum_u2 += tl.sum(tl.where(m_c, u_step * u_step, 0.0), axis=0)
                sum_w2 += tl.sum(tl.where(m_c, wc * wc, 0.0), axis=0)
            inv_i = 1.0 / tl.maximum(I.to(tl.float32), 1.0)
            u_rms = tl.sqrt(sum_u2 * inv_i)
            s_i = tl.sqrt(inv_i)
            fanin_mode = (use_fanin_wrms != 0) and (I > 1024)
            lo_w = tl.where(fanin_mode, 0.35 * s_i, 0.03)
            hi_w = tl.where(fanin_mode, 2.5 * s_i, tl.maximum(2.5 * s_i, 0.05))
            w_rms = tl.minimum(tl.maximum(tl.sqrt(sum_w2 * inv_i), lo_w), hi_w)
            max_step_rms = step_cap * w_rms
            alpha_row = tl.where(u_rms > max_step_rms, max_step_rms / tl.maximum(u_rms, 1e-12), 1.0)
            step_sz_eff = step_sz * alpha_row
            for c0 in range(0, I, BLOCK_I):
                offs_c = c0 + tl.arange(0, BLOCK_I)
                m_c = offs_c < I
                m_dec = _tl_bf16_bits_to_f32(tl.load(M_i16_ptr + row_off + offs_c, mask=m_c, other=0))
                v_dec = _tl_bf16_bits_to_f32(tl.load(V_i16_ptr + row_off + offs_c, mask=m_c, other=0))
                denom = tl.sqrt(tl.maximum(v_dec, 0.0)) * inv_bc2 + eps
                s_c = tl.load(W_i8_ptr + row_off + offs_c, mask=m_c, other=0).to(tl.int32)
                o_cur = tl.where(s_c < 0, s_c ^ 0x7F, s_c)
                w_cur = _tl_f8_ord_to_f32(o_cur) * row_scale
                st_tgt = (w_cur + step_sz_eff * (m_dec / denom) - wd * w_cur) * inv_scale
                u = _tl_pcg32_u01(_tl_row_hash(seed_i, r, offs_c))
                o_new = _tl_fp8_sr_ord_o1(st_tgt, ord_min, ord_max, u)
                s_new = tl.where(o_new < 0, o_new ^ 0x7F, o_new).to(tl.int8)
                tl.store(W_i8_ptr + row_off + offs_c, s_new, mask=m_c)
        else:
            for c0 in range(0, I, BLOCK_I):
                offs_c = c0 + tl.arange(0, BLOCK_I)
                m_c = offs_c < I
                g_v = tl.load(G_sum_ptr + row_off + offs_c, mask=m_c, other=0.0).to(tl.float32) * inv_b
                m_prev = _tl_bf16_bits_to_f32(tl.load(M_i16_ptr + row_off + offs_c, mask=m_c, other=0))
                v_prev = _tl_bf16_bits_to_f32(tl.load(V_i16_ptr + row_off + offs_c, mask=m_c, other=0))
                m_new = 0.9 * m_prev + 0.1 * g_v
                v_new = 0.999 * v_prev + 0.001 * (g_v * g_v)
                h = _tl_row_hash(seed_i, r, offs_c)
                mb = tl.where(
                    mom_sr != 0,
                    _tl_f32_to_bf16_sr_bits(m_new, h ^ tl.cast(0x9E3779B9, tl.uint32)),
                    _tl_f32_to_bf16_rne_bits(m_new),
                )
                vb = tl.where(
                    mom_sr != 0,
                    _tl_f32_to_bf16_sr_bits(tl.maximum(v_new, 0.0), h ^ tl.cast(0x5BD1E995, tl.uint32)),
                    _tl_f32_to_bf16_rne_bits(v_new),
                )
                tl.store(M_i16_ptr + row_off + offs_c, mb, mask=m_c)
                tl.store(V_i16_ptr + row_off + offs_c, vb, mask=m_c)
                m_dec = _tl_bf16_bits_to_f32(mb)
                v_dec = _tl_bf16_bits_to_f32(vb)
                denom = tl.sqrt(tl.maximum(v_dec, 0.0)) * inv_bc2 + eps
                s_c = tl.load(W_i8_ptr + row_off + offs_c, mask=m_c, other=0).to(tl.int32)
                o_cur = tl.where(s_c < 0, s_c ^ 0x7F, s_c)
                w_cur = _tl_f8_ord_to_f32(o_cur) * row_scale
                st_tgt = (w_cur + step_sz * (m_dec / denom) - wd * w_cur) * inv_scale
                u = _tl_pcg32_u01(h)
                o_new = _tl_fp8_sr_ord_o1(st_tgt, ord_min, ord_max, u)
                s_new = tl.where(o_new < 0, o_new ^ 0x7F, o_new).to(tl.int8)
                tl.store(W_i8_ptr + row_off + offs_c, s_new, mask=m_c)

    @triton.jit
    def _triton_fused_adamw_grad_sr_ulp_f32mom_fp16_kernel(
        W_i16_ptr,
        G_sum_ptr,
        M_f32_ptr,
        V_f32_ptr,
        inv_b_ptr,
        O,
        I,
        seed_i,
        ord_min,
        ord_max,
        step_sz,
        inv_bc2,
        eps,
        w_lim,
        wd,
        use_fanin_wrms,
        step_cap,
        BLOCK_I: tl.constexpr,
        SINGLE_PASS: tl.constexpr = 0,
    ):
        r = tl.program_id(0)
        if r >= O:
            return
        inv_b = tl.load(inv_b_ptr)
        row_off = r * I
        if SINGLE_PASS != 0:
            offs_c = tl.arange(0, BLOCK_I)
            m_c = offs_c < I
            g_v = tl.load(G_sum_ptr + row_off + offs_c, mask=m_c, other=0.0).to(tl.float32) * inv_b
            m_new = 0.9 * tl.load(M_f32_ptr + row_off + offs_c, mask=m_c, other=0.0) + 0.1 * g_v
            v_new = 0.999 * tl.load(V_f32_ptr + row_off + offs_c, mask=m_c, other=0.0) + 0.001 * (g_v * g_v)
            tl.store(M_f32_ptr + row_off + offs_c, m_new, mask=m_c)
            tl.store(V_f32_ptr + row_off + offs_c, v_new, mask=m_c)
            raw_dir = m_new / (tl.sqrt(tl.maximum(v_new, 0.0)) * inv_bc2 + eps)
            w_cur = tl.load(W_i16_ptr + row_off + offs_c, mask=m_c, other=0).to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
            step_sz_eff = step_sz
            if step_cap > 0.0:
                u_step = step_sz * raw_dir
                sum_u2 = tl.sum(tl.where(m_c, u_step * u_step, 0.0), axis=0)
                sum_w2 = tl.sum(tl.where(m_c, w_cur * w_cur, 0.0), axis=0)
                inv_i = 1.0 / tl.maximum(I.to(tl.float32), 1.0)
                u_rms = tl.sqrt(sum_u2 * inv_i)
                s_i = tl.sqrt(inv_i)
                fanin_mode = (use_fanin_wrms != 0) and (I > 1024)
                lo_w = tl.where(fanin_mode, 0.35 * s_i, 0.03)
                hi_w = tl.where(fanin_mode, 2.5 * s_i, tl.maximum(2.5 * s_i, 0.05))
                w_rms = tl.minimum(tl.maximum(tl.sqrt(sum_w2 * inv_i), lo_w), hi_w)
                max_step_rms = step_cap * w_rms
                alpha_row = tl.where(u_rms > max_step_rms, max_step_rms / tl.maximum(u_rms, 1e-12), 1.0)
                step_sz_eff = step_sz * alpha_row
            w_tgt = w_cur + step_sz_eff * raw_dir - wd * w_cur
            u = _tl_pcg32_u01(_tl_row_hash(seed_i, r, offs_c))
            s_new = _tl_fp16_sr_ord_s16(w_tgt, ord_min, ord_max, w_lim, u)
            tl.store(W_i16_ptr + row_off + offs_c, s_new, mask=m_c)
            return

        if step_cap > 0.0:
            sum_u2 = 0.0
            sum_w2 = 0.0
            for c0 in range(0, I, BLOCK_I):
                offs_c = c0 + tl.arange(0, BLOCK_I)
                m_c = offs_c < I
                g_v = tl.load(G_sum_ptr + row_off + offs_c, mask=m_c, other=0.0).to(tl.float32) * inv_b
                m_new = 0.9 * tl.load(M_f32_ptr + row_off + offs_c, mask=m_c, other=0.0) + 0.1 * g_v
                v_new = 0.999 * tl.load(V_f32_ptr + row_off + offs_c, mask=m_c, other=0.0) + 0.001 * (g_v * g_v)
                tl.store(M_f32_ptr + row_off + offs_c, m_new, mask=m_c)
                tl.store(V_f32_ptr + row_off + offs_c, v_new, mask=m_c)
                u_step = step_sz * (m_new / (tl.sqrt(tl.maximum(v_new, 0.0)) * inv_bc2 + eps))
                wc = tl.load(W_i16_ptr + row_off + offs_c, mask=m_c, other=0).to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
                sum_u2 += tl.sum(tl.where(m_c, u_step * u_step, 0.0), axis=0)
                sum_w2 += tl.sum(tl.where(m_c, wc * wc, 0.0), axis=0)
            inv_i = 1.0 / tl.maximum(I.to(tl.float32), 1.0)
            u_rms = tl.sqrt(sum_u2 * inv_i)
            s_i = tl.sqrt(inv_i)
            fanin_mode = (use_fanin_wrms != 0) and (I > 1024)
            lo_w = tl.where(fanin_mode, 0.35 * s_i, 0.03)
            hi_w = tl.where(fanin_mode, 2.5 * s_i, tl.maximum(2.5 * s_i, 0.05))
            w_rms = tl.minimum(tl.maximum(tl.sqrt(sum_w2 * inv_i), lo_w), hi_w)
            max_step_rms = step_cap * w_rms
            alpha_row = tl.where(u_rms > max_step_rms, max_step_rms / tl.maximum(u_rms, 1e-12), 1.0)
            step_sz_eff = step_sz * alpha_row
            for c0 in range(0, I, BLOCK_I):
                offs_c = c0 + tl.arange(0, BLOCK_I)
                m_c = offs_c < I
                m_cur = tl.load(M_f32_ptr + row_off + offs_c, mask=m_c, other=0.0)
                v_cur = tl.load(V_f32_ptr + row_off + offs_c, mask=m_c, other=0.0)
                denom = tl.sqrt(tl.maximum(v_cur, 0.0)) * inv_bc2 + eps
                w_cur = tl.load(W_i16_ptr + row_off + offs_c, mask=m_c, other=0).to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
                w_tgt = w_cur + step_sz_eff * (m_cur / denom) - wd * w_cur
                u = _tl_pcg32_u01(_tl_row_hash(seed_i, r, offs_c))
                s_new = _tl_fp16_sr_ord_s16(w_tgt, ord_min, ord_max, w_lim, u)
                tl.store(W_i16_ptr + row_off + offs_c, s_new, mask=m_c)
        else:
            for c0 in range(0, I, BLOCK_I):
                offs_c = c0 + tl.arange(0, BLOCK_I)
                m_c = offs_c < I
                g_v = tl.load(G_sum_ptr + row_off + offs_c, mask=m_c, other=0.0).to(tl.float32) * inv_b
                m_new = 0.9 * tl.load(M_f32_ptr + row_off + offs_c, mask=m_c, other=0.0) + 0.1 * g_v
                v_new = 0.999 * tl.load(V_f32_ptr + row_off + offs_c, mask=m_c, other=0.0) + 0.001 * (g_v * g_v)
                tl.store(M_f32_ptr + row_off + offs_c, m_new, mask=m_c)
                tl.store(V_f32_ptr + row_off + offs_c, v_new, mask=m_c)
                denom = tl.sqrt(tl.maximum(v_new, 0.0)) * inv_bc2 + eps
                w_cur = tl.load(W_i16_ptr + row_off + offs_c, mask=m_c, other=0).to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
                w_tgt = w_cur + step_sz * (m_new / denom) - wd * w_cur
                u = _tl_pcg32_u01(_tl_row_hash(seed_i, r, offs_c))
                s_new = _tl_fp16_sr_ord_s16(w_tgt, ord_min, ord_max, w_lim, u)
                tl.store(W_i16_ptr + row_off + offs_c, s_new, mask=m_c)

    @triton.jit
    def _triton_fused_adamw_grad_sr_ulp_f32mom_fp8_kernel(
        W_i8_ptr,
        G_sum_ptr,
        RowShift_ptr,
        M_f32_ptr,
        V_f32_ptr,
        inv_b_ptr,
        O,
        I,
        seed_i,
        ord_min,
        ord_max,
        step_sz,
        inv_bc2,
        eps,
        w_scale,
        wd,
        has_row_shift,
        use_fanin_wrms,
        step_cap,
        BLOCK_I: tl.constexpr,
        SINGLE_PASS: tl.constexpr = 0,
    ):
        r = tl.program_id(0)
        if r >= O:
            return
        inv_b = tl.load(inv_b_ptr)
        rs_r = tl.load(RowShift_ptr + r, mask=(has_row_shift != 0), other=0)
        row_scale = tl.where(has_row_shift != 0, w_scale * _tl_exp2_i8_shift(rs_r), w_scale)
        inv_scale = 1.0 / row_scale
        row_off = r * I
        if SINGLE_PASS != 0:
            offs_c = tl.arange(0, BLOCK_I)
            m_c = offs_c < I
            g_v = tl.load(G_sum_ptr + row_off + offs_c, mask=m_c, other=0.0).to(tl.float32) * inv_b
            m_new = 0.9 * tl.load(M_f32_ptr + row_off + offs_c, mask=m_c, other=0.0) + 0.1 * g_v
            v_new = 0.999 * tl.load(V_f32_ptr + row_off + offs_c, mask=m_c, other=0.0) + 0.001 * (g_v * g_v)
            tl.store(M_f32_ptr + row_off + offs_c, m_new, mask=m_c)
            tl.store(V_f32_ptr + row_off + offs_c, v_new, mask=m_c)
            raw_dir = m_new / (tl.sqrt(tl.maximum(v_new, 0.0)) * inv_bc2 + eps)
            s_c = tl.load(W_i8_ptr + row_off + offs_c, mask=m_c, other=0).to(tl.int32)
            o_cur = tl.where(s_c < 0, s_c ^ 0x7F, s_c)
            w_cur = _tl_f8_ord_to_f32(o_cur) * row_scale
            step_sz_eff = step_sz
            if step_cap > 0.0:
                u_step = step_sz * raw_dir
                sum_u2 = tl.sum(tl.where(m_c, u_step * u_step, 0.0), axis=0)
                sum_w2 = tl.sum(tl.where(m_c, w_cur * w_cur, 0.0), axis=0)
                inv_i = 1.0 / tl.maximum(I.to(tl.float32), 1.0)
                u_rms = tl.sqrt(sum_u2 * inv_i)
                s_i = tl.sqrt(inv_i)
                fanin_mode = (use_fanin_wrms != 0) and (I > 1024)
                lo_w = tl.where(fanin_mode, 0.35 * s_i, 0.03)
                hi_w = tl.where(fanin_mode, 2.5 * s_i, tl.maximum(2.5 * s_i, 0.05))
                w_rms = tl.minimum(tl.maximum(tl.sqrt(sum_w2 * inv_i), lo_w), hi_w)
                max_step_rms = step_cap * w_rms
                alpha_row = tl.where(u_rms > max_step_rms, max_step_rms / tl.maximum(u_rms, 1e-12), 1.0)
                step_sz_eff = step_sz * alpha_row
            st_tgt = (w_cur + step_sz_eff * raw_dir - wd * w_cur) * inv_scale
            u = _tl_pcg32_u01(_tl_row_hash(seed_i, r, offs_c))
            o_new = _tl_fp8_sr_ord_o1(st_tgt, ord_min, ord_max, u)
            s_new = tl.where(o_new < 0, o_new ^ 0x7F, o_new).to(tl.int8)
            tl.store(W_i8_ptr + row_off + offs_c, s_new, mask=m_c)
            return

        if step_cap > 0.0:
            sum_u2 = 0.0
            sum_w2 = 0.0
            for c0 in range(0, I, BLOCK_I):
                offs_c = c0 + tl.arange(0, BLOCK_I)
                m_c = offs_c < I
                g_v = tl.load(G_sum_ptr + row_off + offs_c, mask=m_c, other=0.0).to(tl.float32) * inv_b
                m_new = 0.9 * tl.load(M_f32_ptr + row_off + offs_c, mask=m_c, other=0.0) + 0.1 * g_v
                v_new = 0.999 * tl.load(V_f32_ptr + row_off + offs_c, mask=m_c, other=0.0) + 0.001 * (g_v * g_v)
                tl.store(M_f32_ptr + row_off + offs_c, m_new, mask=m_c)
                tl.store(V_f32_ptr + row_off + offs_c, v_new, mask=m_c)
                u_step = step_sz * (m_new / (tl.sqrt(tl.maximum(v_new, 0.0)) * inv_bc2 + eps))
                s_c = tl.load(W_i8_ptr + row_off + offs_c, mask=m_c, other=0).to(tl.int32)
                o_c = tl.where(s_c < 0, s_c ^ 0x7F, s_c)
                wc = _tl_f8_ord_to_f32(o_c) * row_scale
                sum_u2 += tl.sum(tl.where(m_c, u_step * u_step, 0.0), axis=0)
                sum_w2 += tl.sum(tl.where(m_c, wc * wc, 0.0), axis=0)
            inv_i = 1.0 / tl.maximum(I.to(tl.float32), 1.0)
            u_rms = tl.sqrt(sum_u2 * inv_i)
            s_i = tl.sqrt(inv_i)
            fanin_mode = (use_fanin_wrms != 0) and (I > 1024)
            lo_w = tl.where(fanin_mode, 0.35 * s_i, 0.03)
            hi_w = tl.where(fanin_mode, 2.5 * s_i, tl.maximum(2.5 * s_i, 0.05))
            w_rms = tl.minimum(tl.maximum(tl.sqrt(sum_w2 * inv_i), lo_w), hi_w)
            max_step_rms = step_cap * w_rms
            alpha_row = tl.where(u_rms > max_step_rms, max_step_rms / tl.maximum(u_rms, 1e-12), 1.0)
            step_sz_eff = step_sz * alpha_row
            for c0 in range(0, I, BLOCK_I):
                offs_c = c0 + tl.arange(0, BLOCK_I)
                m_c = offs_c < I
                m_cur = tl.load(M_f32_ptr + row_off + offs_c, mask=m_c, other=0.0)
                v_cur = tl.load(V_f32_ptr + row_off + offs_c, mask=m_c, other=0.0)
                denom = tl.sqrt(tl.maximum(v_cur, 0.0)) * inv_bc2 + eps
                s_c = tl.load(W_i8_ptr + row_off + offs_c, mask=m_c, other=0).to(tl.int32)
                o_cur = tl.where(s_c < 0, s_c ^ 0x7F, s_c)
                w_cur = _tl_f8_ord_to_f32(o_cur) * row_scale
                st_tgt = (w_cur + step_sz_eff * (m_cur / denom) - wd * w_cur) * inv_scale
                u = _tl_pcg32_u01(_tl_row_hash(seed_i, r, offs_c))
                o_new = _tl_fp8_sr_ord_o1(st_tgt, ord_min, ord_max, u)
                s_new = tl.where(o_new < 0, o_new ^ 0x7F, o_new).to(tl.int8)
                tl.store(W_i8_ptr + row_off + offs_c, s_new, mask=m_c)
        else:
            for c0 in range(0, I, BLOCK_I):
                offs_c = c0 + tl.arange(0, BLOCK_I)
                m_c = offs_c < I
                g_v = tl.load(G_sum_ptr + row_off + offs_c, mask=m_c, other=0.0).to(tl.float32) * inv_b
                m_new = 0.9 * tl.load(M_f32_ptr + row_off + offs_c, mask=m_c, other=0.0) + 0.1 * g_v
                v_new = 0.999 * tl.load(V_f32_ptr + row_off + offs_c, mask=m_c, other=0.0) + 0.001 * (g_v * g_v)
                tl.store(M_f32_ptr + row_off + offs_c, m_new, mask=m_c)
                tl.store(V_f32_ptr + row_off + offs_c, v_new, mask=m_c)
                denom = tl.sqrt(tl.maximum(v_new, 0.0)) * inv_bc2 + eps
                s_c = tl.load(W_i8_ptr + row_off + offs_c, mask=m_c, other=0).to(tl.int32)
                o_cur = tl.where(s_c < 0, s_c ^ 0x7F, s_c)
                w_cur = _tl_f8_ord_to_f32(o_cur) * row_scale
                st_tgt = (w_cur + step_sz * (m_new / denom) - wd * w_cur) * inv_scale
                u = _tl_pcg32_u01(_tl_row_hash(seed_i, r, offs_c))
                o_new = _tl_fp8_sr_ord_o1(st_tgt, ord_min, ord_max, u)
                s_new = tl.where(o_new < 0, o_new ^ 0x7F, o_new).to(tl.int8)
                tl.store(W_i8_ptr + row_off + offs_c, s_new, mask=m_c)

    @triton.jit
    def _triton_fused_fp16_sr_ulp_kernel(
        W_i16_ptr,
        E_ptr,
        X_ptr,
        B,
        O,
        I,
        seed_i,
        ord_min,
        ord_max,
        lr_inv_b,
        w_lim,
        wd,
        BLOCK_O: tl.constexpr,
        BLOCK_I: tl.constexpr,
        BLOCK_B: tl.constexpr,
    ):
        pid_i = tl.program_id(0)
        pid_o = tl.program_id(1)
        offs_o = pid_o * BLOCK_O + tl.arange(0, BLOCK_O)
        offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)

        acc = tl.zeros((BLOCK_O, BLOCK_I), dtype=tl.float32)
        for k0 in range(0, B, BLOCK_B):
            offs_b = k0 + tl.arange(0, BLOCK_B)
            e_mask = (offs_b[:, None] < B) & (offs_o[None, :] < O)
            x_mask = (offs_b[:, None] < B) & (offs_i[None, :] < I)
            e_tile = tl.load(E_ptr + offs_b[:, None] * O + offs_o[None, :], mask=e_mask, other=0.0)
            x_tile = tl.load(X_ptr + offs_b[:, None] * I + offs_i[None, :], mask=x_mask, other=0.0)
            acc += tl.dot(tl.trans(e_tile), x_tile, allow_tf32=False)

        w_ptrs = W_i16_ptr + offs_o[:, None] * I + offs_i[None, :]
        w_mask = (offs_o[:, None] < O) & (offs_i[None, :] < I)
        s_cur = tl.load(w_ptrs, mask=w_mask, other=0).to(tl.int16)
        w_cur = s_cur.to(tl.float16, bitcast=True).to(tl.float32)
        w_tgt = w_cur + lr_inv_b * acc - wd * w_cur
        u = _tl_pcg32_u01(_tl_row_hash(seed_i, offs_o[:, None], offs_i[None, :]))
        s_new = _tl_fp16_sr_ord_s16(w_tgt, ord_min, ord_max, w_lim, u)
        tl.store(w_ptrs, s_new, mask=w_mask)

    @triton.jit
    def _triton_fused_fp8_sr_ulp_kernel(
        W_i8_ptr,
        E_ptr,
        X_ptr,
        B,
        O,
        I,
        seed_i,
        ord_min,
        ord_max,
        lr_inv_b,
        scale,
        wd,
        BLOCK_O: tl.constexpr,
        BLOCK_I: tl.constexpr,
        BLOCK_B: tl.constexpr,
    ):
        pid_i = tl.program_id(0)
        pid_o = tl.program_id(1)
        offs_o = pid_o * BLOCK_O + tl.arange(0, BLOCK_O)
        offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)

        acc = tl.zeros((BLOCK_O, BLOCK_I), dtype=tl.float32)
        for k0 in range(0, B, BLOCK_B):
            offs_b = k0 + tl.arange(0, BLOCK_B)
            e_mask = (offs_b[:, None] < B) & (offs_o[None, :] < O)
            x_mask = (offs_b[:, None] < B) & (offs_i[None, :] < I)
            e_tile = tl.load(E_ptr + offs_b[:, None] * O + offs_o[None, :], mask=e_mask, other=0.0)
            x_tile = tl.load(X_ptr + offs_b[:, None] * I + offs_i[None, :], mask=x_mask, other=0.0)
            acc += tl.dot(tl.trans(e_tile), x_tile, allow_tf32=False)

        w_ptrs = W_i8_ptr + offs_o[:, None] * I + offs_i[None, :]
        w_mask = (offs_o[:, None] < O) & (offs_i[None, :] < I)
        s_cur = tl.load(w_ptrs, mask=w_mask, other=0).to(tl.int32)
        o_cur = tl.where(s_cur < 0, s_cur ^ 0x7F, s_cur)
        w_cur = _tl_f8_ord_to_f32(o_cur) * scale
        st_tgt = (w_cur + lr_inv_b * acc - wd * w_cur) / scale
        u = _tl_pcg32_u01(_tl_row_hash(seed_i, offs_o[:, None], offs_i[None, :]))
        o_new = _tl_fp8_sr_ord_o1(st_tgt, ord_min, ord_max, u)
        s_new = tl.where(o_new < 0, o_new ^ 0x7F, o_new).to(tl.int8)
        tl.store(w_ptrs, s_new, mask=w_mask)

    @triton.jit
    def _triton_fused_fp8_sr_ulp_fp8act_kernel(
        W_i8_ptr,
        E_ptr,
        X_i8_ptr,
        B,
        O,
        I,
        seed_i,
        ord_min,
        ord_max,
        lr_inv_b,
        scale,
        wd,
        BLOCK_O: tl.constexpr,
        BLOCK_I: tl.constexpr,
        BLOCK_B: tl.constexpr,
    ):
        pid_i = tl.program_id(0)
        pid_o = tl.program_id(1)
        offs_o = pid_o * BLOCK_O + tl.arange(0, BLOCK_O)
        offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)

        acc = tl.zeros((BLOCK_O, BLOCK_I), dtype=tl.float32)
        for k0 in range(0, B, BLOCK_B):
            offs_b = k0 + tl.arange(0, BLOCK_B)
            e_mask = (offs_b[:, None] < B) & (offs_o[None, :] < O)
            x_mask = (offs_b[:, None] < B) & (offs_i[None, :] < I)
            e_tile = tl.load(E_ptr + offs_b[:, None] * O + offs_o[None, :], mask=e_mask, other=0.0)
            x_raw = tl.load(X_i8_ptr + offs_b[:, None] * I + offs_i[None, :], mask=x_mask, other=0).to(tl.int32)
            x_tile = _tl_f8_raw_to_f32(x_raw).to(tl.float16)
            acc += tl.dot(tl.trans(e_tile), x_tile, allow_tf32=False)

        w_ptrs = W_i8_ptr + offs_o[:, None] * I + offs_i[None, :]
        w_mask = (offs_o[:, None] < O) & (offs_i[None, :] < I)
        s_cur = tl.load(w_ptrs, mask=w_mask, other=0).to(tl.int32)
        o_cur = tl.where(s_cur < 0, s_cur ^ 0x7F, s_cur)
        w_cur = _tl_f8_ord_to_f32(o_cur) * scale
        st_tgt = (w_cur + lr_inv_b * acc - wd * w_cur) / scale
        u = _tl_pcg32_u01(_tl_row_hash(seed_i, offs_o[:, None], offs_i[None, :]))
        o_new = _tl_fp8_sr_ord_o1(st_tgt, ord_min, ord_max, u)
        s_new = tl.where(o_new < 0, o_new ^ 0x7F, o_new).to(tl.int8)
        tl.store(w_ptrs, s_new, mask=w_mask)

    @triton.jit
    def _triton_fused_bias_fp16_sr_ulp_kernel(
        b_i16_ptr,
        E_ptr,
        B,
        O,
        seed_i,
        ord_min,
        ord_max,
        lr_inv_b,
        b_lim,
        BLOCK_O: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_o = pid * BLOCK_O + tl.arange(0, BLOCK_O)
        mask_o = offs_o < O

        acc = tl.zeros((BLOCK_O,), dtype=tl.float32)
        for k in range(0, B):
            e_row = tl.load(E_ptr + k * O + offs_o, mask=mask_o, other=0.0).to(tl.float32)
            acc += e_row

        s_cur = tl.load(b_i16_ptr + offs_o, mask=mask_o, other=0).to(tl.int16)
        b_cur = s_cur.to(tl.float16, bitcast=True).to(tl.float32)
        b_tgt = b_cur + lr_inv_b * acc
        h = seed_i.to(tl.uint32) ^ (offs_o.to(tl.uint32) * tl.cast(83492791, tl.uint32))
        s_new = _tl_fp16_sr_ord_s16(b_tgt, ord_min, ord_max, b_lim, _tl_pcg32_u01(h))
        tl.store(b_i16_ptr + offs_o, s_new, mask=mask_o)

    @triton.jit
    def _triton_fused_bias_fp8_sr_ulp_kernel(
        b_i8_ptr,
        E_ptr,
        B,
        O,
        seed_i,
        ord_min,
        ord_max,
        lr_inv_b,
        scale,
        BLOCK_O: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_o = pid * BLOCK_O + tl.arange(0, BLOCK_O)
        mask_o = offs_o < O

        acc = tl.zeros((BLOCK_O,), dtype=tl.float32)
        for k in range(0, B):
            e_row = tl.load(E_ptr + k * O + offs_o, mask=mask_o, other=0.0).to(tl.float32)
            acc += e_row

        s_cur = tl.load(b_i8_ptr + offs_o, mask=mask_o, other=0).to(tl.int32)
        o_cur = tl.where(s_cur < 0, s_cur ^ 0x7F, s_cur)
        b_cur = _tl_f8_ord_to_f32(o_cur) * scale
        st_tgt = (b_cur + lr_inv_b * acc) / scale

        h = seed_i.to(tl.uint32) ^ (offs_o.to(tl.uint32) * tl.cast(83492791, tl.uint32))
        o_new = _tl_fp8_sr_ord_o1(st_tgt, ord_min, ord_max, _tl_pcg32_u01(h))
        s_new = tl.where(o_new < 0, o_new ^ 0x7F, o_new).to(tl.int8)
        tl.store(b_i8_ptr + offs_o, s_new, mask=mask_o)

    @triton.jit
    def _triton_ortho_fp16_sr_ulp_kernel(
        W_i16_ptr,
        Ortho_ptr,
        O,
        I,
        seed_i,
        ord_min,
        ord_max,
        eff_lr,
        wd,
        w_lim,
        BLOCK_O: tl.constexpr,
        BLOCK_I: tl.constexpr,
    ):
        pid_i = tl.program_id(0)
        pid_o = tl.program_id(1)
        offs_o = pid_o * BLOCK_O + tl.arange(0, BLOCK_O)
        offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
        w_ptrs = W_i16_ptr + offs_o[:, None] * I + offs_i[None, :]
        o_ptrs = Ortho_ptr + offs_o[:, None] * I + offs_i[None, :]
        w_mask = (offs_o[:, None] < O) & (offs_i[None, :] < I)
        s_cur = tl.load(w_ptrs, mask=w_mask, other=0).to(tl.int16)
        w_cur = s_cur.to(tl.float16, bitcast=True).to(tl.float32)
        ortho_v = tl.load(o_ptrs, mask=w_mask, other=0.0).to(tl.float32)
        w_tgt = w_cur + eff_lr * ortho_v - wd * w_cur
        u = _tl_pcg32_u01(_tl_row_hash(seed_i, offs_o[:, None], offs_i[None, :]))
        s_new = _tl_fp16_sr_ord_s16(w_tgt, ord_min, ord_max, w_lim, u)
        tl.store(w_ptrs, s_new, mask=w_mask)

    @triton.jit
    def _triton_ortho_fp8_sr_ulp_kernel(
        W_i8_ptr,
        Ortho_ptr,
        O,
        I,
        seed_i,
        ord_min,
        ord_max,
        eff_lr,
        scale,
        wd,
        BLOCK_O: tl.constexpr,
        BLOCK_I: tl.constexpr,
    ):
        pid_i = tl.program_id(0)
        pid_o = tl.program_id(1)
        offs_o = pid_o * BLOCK_O + tl.arange(0, BLOCK_O)
        offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
        w_ptrs = W_i8_ptr + offs_o[:, None] * I + offs_i[None, :]
        o_ptrs = Ortho_ptr + offs_o[:, None] * I + offs_i[None, :]
        w_mask = (offs_o[:, None] < O) & (offs_i[None, :] < I)
        s_cur = tl.load(w_ptrs, mask=w_mask, other=0).to(tl.int32)
        o_cur = tl.where(s_cur < 0, s_cur ^ 0x7F, s_cur)
        w_cur = _tl_f8_ord_to_f32(o_cur) * scale
        ortho_v = tl.load(o_ptrs, mask=w_mask, other=0.0).to(tl.float32)
        st_tgt = (w_cur + eff_lr * ortho_v - wd * w_cur) / scale
        u = _tl_pcg32_u01(_tl_row_hash(seed_i, offs_o[:, None], offs_i[None, :]))
        o_new = _tl_fp8_sr_ord_o1(st_tgt, ord_min, ord_max, u)
        s_new = tl.where(o_new < 0, o_new ^ 0x7F, o_new).to(tl.int8)
        tl.store(w_ptrs, s_new, mask=w_mask)

    @triton.jit
    def _tl_exp2_clamped(exp_i):
        ec = tl.minimum(tl.maximum(exp_i + 127, 1), 254)
        return (ec << 23).to(tl.float32, bitcast=True)

    @triton.jit
    def _tl_floor_log2_pos(v_pos):
        bits = v_pos.to(tl.int32, bitcast=True)
        return ((bits >> 23) & 0xFF) - 127

    @triton.jit
    def _triton_compute_pot_act_scale_kernel(Amax_ptr, OutScale_ptr):
        amax_f = tl.load(Amax_ptr).to(tl.float32)
        ok = (amax_f == amax_f) & (amax_f <= 3.4e38) & (amax_f > 1e-8)
        y = tl.maximum(amax_f * (1.0 / 224.0), 1e-12)
        bits = y.to(tl.int32, bitcast=True)
        e = ((bits >> 23) & 0xFF) - 127
        ceil_e = e + tl.where((bits & 0x7FFFFF) != 0, 1, 0)
        sc = tl.where(ok, _tl_exp2_clamped(ceil_e), 1.0)
        tl.store(OutScale_ptr, sc)

    @triton.jit
    def _triton_block_amax_f8_kernel(X_i8_ptr, Out_f32_ptr, N, BLOCK_N: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        m = offs < N
        raw = tl.load(X_i8_ptr + offs, mask=m, other=0).to(tl.int32)
        v_abs = tl.abs(_tl_f8_raw_to_f32(raw))
        bmax = tl.max(tl.where(m, v_abs, 0.0), axis=0)
        tl.store(Out_f32_ptr + pid, bmax)

    @triton.jit
    def _triton_compute_gemm_prescales_kernel(
        X_amax_ptr,
        E_amax_ptr,
        Eff_sc_ptr,
        Out_f32_ptr,
        B_f,
        max_prod,
        k_e_max_i,
    ):
        x_amax = tl.load(X_amax_ptr).to(tl.float32)
        e_amax = tl.load(E_amax_ptr).to(tl.float32)
        eff_sc = tl.load(Eff_sc_ptr).to(tl.float32)

        x_ok = (x_amax == x_amax) & (x_amax <= 3.4e38) & (x_amax > 1e-12)
        y_x = tl.maximum(4.0 / tl.maximum(x_amax, 1e-12), 1e-12)
        k_x = tl.minimum(tl.maximum(_tl_floor_log2_pos(y_x), -12), 12)
        x_pre = tl.where(x_ok, _tl_exp2_clamped(k_x), 1.0)

        x_pos = (x_amax == x_amax) & (x_amax <= 3.4e38) & (x_amax > 0.0)
        x_top = tl.where(x_pos, tl.maximum(x_amax * x_pre, 1e-12), 1.0)
        e_tgt = tl.minimum(max_prod / x_top, 2048.0)

        e_ok = (e_amax == e_amax) & (e_amax <= 3.4e38) & (e_amax > 1e-20)
        y_e = tl.maximum(e_tgt / tl.maximum(e_amax, 1e-20), 1e-20)
        k_e = tl.minimum(tl.maximum(_tl_floor_log2_pos(y_e), -14), k_e_max_i)
        e_pre = tl.where(e_ok, _tl_exp2_clamped(k_e), 1.0)

        inv_b = eff_sc / (B_f * e_pre * x_pre)
        tl.store(Out_f32_ptr + 0, x_pre)
        tl.store(Out_f32_ptr + 1, e_pre)
        tl.store(Out_f32_ptr + 2, inv_b)

    @triton.jit
    def _triton_scale_f8_to_fp16_kernel(
        In_i8_ptr,
        Scale_ptr,
        scale_idx,
        Out_f16_ptr,
        N,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        m = offs < N
        sc = tl.load(Scale_ptr + scale_idx)
        raw = tl.load(In_i8_ptr + offs, mask=m, other=0).to(tl.int32)
        v = _tl_f8_raw_to_f32(raw) * sc
        tl.store(Out_f16_ptr + offs, v.to(tl.float16), mask=m)

    @triton.jit
    def _triton_scale_flt_to_fp16_kernel(
        In_ptr,
        Scale_ptr,
        scale_idx,
        Out_f16_ptr,
        N,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        m = offs < N
        sc = tl.load(Scale_ptr + scale_idx)
        v = tl.load(In_ptr + offs, mask=m, other=0.0).to(tl.float32) * sc
        tl.store(Out_f16_ptr + offs, v.to(tl.float16), mask=m)

    @triton.jit
    def _triton_pack_bit1_kernel(
        X_ptr,
        Out_i32_ptr,
        B,
        I,
        I_words,
        N_words,
        thresh,
        BLOCK_W: tl.constexpr,
    ):
        pid = tl.program_id(0)
        w_idx = pid * BLOCK_W + tl.arange(0, BLOCK_W)
        b = w_idx // I_words
        w_col = w_idx % I_words
        k = tl.arange(0, 32)
        c = w_col[:, None] * 32 + k[None, :]
        m = (w_idx[:, None] < N_words) & (b[:, None] < B) & (c < I)
        xv = tl.load(X_ptr + b[:, None] * I + c, mask=m, other=thresh - 1.0).to(tl.float32)
        bit = tl.where(m & (xv > thresh), 1, 0).to(tl.uint32)
        shifted = (bit << k[None, :].to(tl.uint32)).to(tl.int32)
        word = tl.sum(shifted, axis=1)
        tl.store(Out_i32_ptr + w_idx, word, mask=(w_idx < N_words))

    @triton.jit
    def _triton_unpack_bit1_kernel(
        Packed_i32_ptr,
        Out_ptr,
        B,
        H,
        H_words,
        BLOCK_H: tl.constexpr,
    ):
        pid_h = tl.program_id(0)
        b = tl.program_id(1)
        if b >= B:
            return
        offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        m_h = offs_h < H
        w_col = offs_h >> 5
        shift = (offs_h & 31).to(tl.uint32)
        word = tl.load(Packed_i32_ptr + b * H_words + w_col, mask=m_h, other=0).to(tl.uint32)
        bit = ((word >> shift) & tl.cast(1, tl.uint32)).to(tl.float32)
        tl.store(Out_ptr + b * H + offs_h, bit.to(Out_ptr.dtype.element_ty), mask=m_h)

    @triton.jit
    def _triton_apply_packed_gate_bit1_kernel(
        Err_ptr,
        Gate_i32_ptr,
        Out_ptr,
        B,
        H,
        H_words,
        slope,
        BLOCK_H: tl.constexpr,
    ):
        pid_h = tl.program_id(0)
        b = tl.program_id(1)
        if b >= B:
            return
        offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        m_h = offs_h < H
        w_col = offs_h >> 5
        shift = (offs_h & 31).to(tl.uint32)
        word = tl.load(Gate_i32_ptr + b * H_words + w_col, mask=m_h, other=0).to(tl.uint32)
        bit = ((word >> shift) & tl.cast(1, tl.uint32)).to(tl.float32)
        gv = bit * (1.0 - slope) + slope
        ev = tl.load(Err_ptr + b * H + offs_h, mask=m_h, other=0.0).to(tl.float32)
        tl.store(Out_ptr + b * H + offs_h, (ev * gv).to(Out_ptr.dtype.element_ty), mask=m_h)

    @triton.jit
    def _triton_pack_bit2_kernel(
        X_ptr,
        Out_i32_ptr,
        B,
        H,
        H_words,
        N_words,
        t0,
        t1,
        t2,
        BLOCK_W: tl.constexpr,
    ):
        pid = tl.program_id(0)
        w_idx = pid * BLOCK_W + tl.arange(0, BLOCK_W)
        b = w_idx // H_words
        w_col = w_idx % H_words
        k = tl.arange(0, 16)
        c = w_col[:, None] * 16 + k[None, :]
        m = (w_idx[:, None] < N_words) & (b[:, None] < B) & (c < H)
        xv = tl.load(X_ptr + b[:, None] * H + c, mask=m, other=0.0).to(tl.float32)
        code = tl.where(xv < t0, 0, tl.where(xv < t1, 1, tl.where(xv < t2, 2, 3)))
        code_u = tl.where(m, code, 0).to(tl.uint32)
        shifted = (code_u << (k[None, :] * 2).to(tl.uint32)).to(tl.int32)
        word = tl.sum(shifted, axis=1)
        tl.store(Out_i32_ptr + w_idx, word, mask=(w_idx < N_words))

    @triton.jit
    def _triton_unpack_bit2_kernel(
        Packed_i32_ptr,
        Out_ptr,
        B,
        H,
        H_words,
        v0,
        v1,
        v2,
        v3,
        BLOCK_H: tl.constexpr,
    ):
        pid_h = tl.program_id(0)
        b = tl.program_id(1)
        if b >= B:
            return
        offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        m_h = offs_h < H
        w_col = offs_h >> 4
        shift = ((offs_h & 15) * 2).to(tl.uint32)
        word = tl.load(Packed_i32_ptr + b * H_words + w_col, mask=m_h, other=0).to(tl.uint32)
        code = ((word >> shift) & tl.cast(3, tl.uint32)).to(tl.int32)
        gv = tl.where(code == 0, v0, tl.where(code == 1, v1, tl.where(code == 2, v2, v3)))
        tl.store(Out_ptr + b * H + offs_h, gv.to(Out_ptr.dtype.element_ty), mask=m_h)

    @triton.jit
    def _triton_apply_packed_gate_bit2_kernel(
        Err_ptr,
        Gate_i32_ptr,
        Out_ptr,
        B,
        H,
        H_words,
        v0,
        v1,
        v2,
        v3,
        BLOCK_H: tl.constexpr,
    ):
        pid_h = tl.program_id(0)
        b = tl.program_id(1)
        if b >= B:
            return
        offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        m_h = offs_h < H
        w_col = offs_h >> 4
        shift = ((offs_h & 15) * 2).to(tl.uint32)
        word = tl.load(Gate_i32_ptr + b * H_words + w_col, mask=m_h, other=0).to(tl.uint32)
        code = ((word >> shift) & tl.cast(3, tl.uint32)).to(tl.int32)
        gv = tl.where(code == 0, v0, tl.where(code == 1, v1, tl.where(code == 2, v2, v3)))
        ev = tl.load(Err_ptr + b * H + offs_h, mask=m_h, other=0.0).to(tl.float32)
        tl.store(Out_ptr + b * H + offs_h, (ev * gv).to(Out_ptr.dtype.element_ty), mask=m_h)

    @triton.jit
    def _triton_softmax_ce_residual_kernel(
        Logits_ptr,
        Target_ptr,
        Out_ptr,
        LossRow_ptr,
        N,
        V,
        stride_l,
        inv_tau,
        BLOCK_V: tl.constexpr,
    ):
        r = tl.program_id(0)
        if r >= N:
            return
        y = tl.load(Target_ptr + r).to(tl.int32)
        m1 = -1.0e30
        d1 = 0.0
        mt = -1.0e30
        dt_sum = 0.0
        z_y = 0.0
        row_l = r * stride_l
        for c0 in range(0, V, BLOCK_V):
            offs_c = c0 + tl.arange(0, BLOCK_V)
            m_c = offs_c < V
            z = tl.load(Logits_ptr + row_l + offs_c, mask=m_c, other=-1.0e30).to(tl.float32)
            z_blk_max = tl.max(z, axis=0)
            m1_new = tl.maximum(m1, z_blk_max)
            d1 = d1 * tl.exp(m1 - m1_new) + tl.sum(tl.where(m_c, tl.exp(z - m1_new), 0.0), axis=0)
            m1 = m1_new

            zt = tl.where(m_c, z * inv_tau, -1.0e30)
            zt_blk_max = tl.max(zt, axis=0)
            mt_new = tl.maximum(mt, zt_blk_max)
            dt_sum = dt_sum * tl.exp(mt - mt_new) + tl.sum(tl.where(m_c, tl.exp(zt - mt_new), 0.0), axis=0)
            mt = mt_new

            z_y += tl.sum(tl.where(offs_c == y, z, 0.0), axis=0)

        lse1 = m1 + tl.log(tl.maximum(d1, 1e-30))
        tl.store(LossRow_ptr + r, lse1 - z_y)
        lset = mt + tl.log(tl.maximum(dt_sum, 1e-30))

        row_o = r * V
        for c0 in range(0, V, BLOCK_V):
            offs_c = c0 + tl.arange(0, BLOCK_V)
            m_c = offs_c < V
            z = tl.load(Logits_ptr + row_l + offs_c, mask=m_c, other=-1.0e30).to(tl.float32)
            p = tl.exp(z * inv_tau - lset)
            ind = tl.where(offs_c == y, 1.0, 0.0)
            res = (ind - p) * inv_tau
            tl.store(Out_ptr + row_o + offs_c, res.to(Out_ptr.dtype.element_ty), mask=m_c)

    @triton.jit
    def _triton_apollo_gaussian_proj_kernel(
        Out_ptr,
        rows,
        cols,
        s1_i,
        s2_i,
        scale,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        pid_r = tl.program_id(1)
        offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        m = (offs_r[:, None] < rows) & (offs_c[None, :] < cols)
        r_u = (offs_r[:, None] + 1).to(tl.uint32)
        c_u = (offs_c[None, :] + 1).to(tl.uint32)
        s1 = s1_i.to(tl.uint32)
        s2 = s2_i.to(tl.uint32)
        mask31 = tl.cast(0x7FFFFFFF, tl.uint32)

        h1 = ((r_u * tl.cast(29943, tl.uint32)) ^ (c_u * tl.cast(17371, tl.uint32)) ^ s1) & mask31
        h1 = (((h1 ^ (h1 >> tl.cast(11, tl.uint32))) * tl.cast(21013, tl.uint32)) + tl.cast(12345, tl.uint32)) & mask31
        h1 = (((h1 ^ (h1 >> tl.cast(13, tl.uint32))) * tl.cast(15973, tl.uint32)) + tl.cast(98765, tl.uint32)) & mask31

        h2 = ((r_u * tl.cast(19349, tl.uint32)) ^ (c_u * tl.cast(83493, tl.uint32)) ^ s2) & mask31
        h2 = (((h2 ^ (h2 >> tl.cast(12, tl.uint32))) * tl.cast(26543, tl.uint32)) + tl.cast(54321, tl.uint32)) & mask31
        h2 = (((h2 ^ (h2 >> tl.cast(14, tl.uint32))) * tl.cast(22469, tl.uint32)) + tl.cast(13579, tl.uint32)) & mask31

        inv_23 = 1.0 / 8388608.0
        u1_raw = ((h1 >> tl.cast(8, tl.uint32)) & tl.cast(0x7FFFFF, tl.uint32)).to(tl.float32) * inv_23
        u1 = tl.minimum(tl.maximum(u1_raw, 1e-6), 1.0 - 1e-6)
        u2 = ((h2 >> tl.cast(8, tl.uint32)) & tl.cast(0x7FFFFF, tl.uint32)).to(tl.float32) * inv_23
        z = tl.sqrt(-2.0 * tl.log(u1)) * tl.cos(6.283185307179586 * u2) * scale
        tl.store(Out_ptr + offs_r[:, None] * cols + offs_c[None, :], z.to(Out_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _triton_apollo_rademacher_proj_kernel(
        Out_ptr,
        rows,
        cols,
        s_i,
        scale,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        pid_r = tl.program_id(1)
        offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        m = (offs_r[:, None] < rows) & (offs_c[None, :] < cols)
        r_u = (offs_r[:, None] + 1).to(tl.uint32)
        c_u = (offs_c[None, :] + 1).to(tl.uint32)
        s_u = s_i.to(tl.uint32)
        mask31 = tl.cast(0x7FFFFFFF, tl.uint32)
        h = ((r_u * tl.cast(29943, tl.uint32)) ^ (c_u * tl.cast(17371, tl.uint32)) ^ s_u) & mask31
        h = (((h ^ (h >> tl.cast(11, tl.uint32))) * tl.cast(21013, tl.uint32)) + tl.cast(12345, tl.uint32)) & mask31
        h = ((h ^ (h >> tl.cast(13, tl.uint32))) * tl.cast(15973, tl.uint32)) + tl.cast(98765, tl.uint32)
        bits = ((h ^ (h >> tl.cast(15, tl.uint32))) & tl.cast(1, tl.uint32)).to(tl.float32) * 2.0 - 1.0
        v = bits * scale
        tl.store(Out_ptr + offs_r[:, None] * cols + offs_c[None, :], v.to(Out_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _triton_fp16_f32_split_mm_kernel(
        A_f16_ptr,
        B_f32_ptr,
        B_amax_ptr,
        OutScale_ptr,
        Out_f32_ptr,
        M,
        R,
        K,
        stride_am,
        stride_ak,
        stride_om,
        stride_or,
        USE_B_AMAX: tl.constexpr,
        HAS_OUT_SCALE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        pid_m = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        m_m = offs_m < M
        m_r = offs_r < R

        b_sc = 1.0
        inv_b_sc = 1.0
        if USE_B_AMAX != 0:
            ba = tl.load(B_amax_ptr).to(tl.float32)
            b_ok = (ba == ba) & (ba <= 3.4e38) & (ba > 1e-12)
            k_b = tl.minimum(tl.maximum(_tl_floor_log2_pos(tl.maximum(ba * 0.25, 1e-30)), -60), 60)
            b_sc = tl.where(b_ok, _tl_exp2_clamped(k_b), 1.0)
            inv_b_sc = 1.0 / b_sc

        acc = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            m_k = offs_k < K
            a_tile = tl.load(
                A_f16_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
                mask=(m_m[:, None] & m_k[None, :]),
                other=0.0,
            )
            b_f = tl.load(
                B_f32_ptr + offs_k[:, None] * R + offs_r[None, :],
                mask=(m_k[:, None] & m_r[None, :]),
                other=0.0,
            ).to(tl.float32)
            b_s = b_f * inv_b_sc
            b_hi = b_s.to(tl.float16)
            b_lo = ((b_s - b_hi.to(tl.float32)) * 2048.0).to(tl.float16)
            acc += tl.dot(a_tile, b_hi, allow_tf32=False) + tl.dot(a_tile, b_lo, allow_tf32=False) * (1.0 / 2048.0)

        tot_sc = b_sc
        if HAS_OUT_SCALE != 0:
            tot_sc = tot_sc * tl.load(OutScale_ptr).to(tl.float32)
        out_v = acc * tot_sc
        tl.store(
            Out_f32_ptr + offs_m[:, None] * stride_om + offs_r[None, :] * stride_or,
            out_v,
            mask=(m_m[:, None] & m_r[None, :]),
        )

    @triton.jit
    def _triton_weighted_grad_sq_norm_kernel(
        G_h_ptr,
        Ch_f32_ptr,
        OutRowSq_ptr,
        oc,
        I,
        r0,
        SC_AXIS: tl.constexpr,
        BLOCK_I: tl.constexpr,
    ):
        r = tl.program_id(0)
        if r >= oc:
            return
        row_off = r * I
        acc_sq = 0.0
        for c0 in range(0, I, BLOCK_I):
            offs_c = c0 + tl.arange(0, BLOCK_I)
            m_c = offs_c < I
            gv = tl.load(G_h_ptr + row_off + offs_c, mask=m_c, other=0.0).to(tl.float32)
            if SC_AXIS == 0:
                acc_sq += tl.sum(tl.where(m_c, gv * gv, 0.0), axis=0)
            else:
                ch_c = tl.load(Ch_f32_ptr + offs_c, mask=m_c, other=0.0).to(tl.float32)
                acc_sq += tl.sum(tl.where(m_c, (gv * ch_c) * (gv * ch_c), 0.0), axis=0)
        if SC_AXIS == 0:
            ch_r = tl.load(Ch_f32_ptr + r0 + r).to(tl.float32)
            acc_sq = acc_sq * (ch_r * ch_r)
        tl.store(OutRowSq_ptr + r, acc_sq)

    @triton.jit
    def _triton_scatter_chunk_rows_kernel(
        ActIdx_ptr,
        GAct_ptr,
        GChunk_ptr,
        U,
        I,
        r0,
        oc,
        BLOCK_I: tl.constexpr,
    ):
        u = tl.program_id(0)
        if u >= U:
            return
        rel = tl.load(ActIdx_ptr + u).to(tl.int32) - r0
        if (rel < 0) or (rel >= oc):
            return
        src_off = u * I
        dst_off = rel * I
        for c0 in range(0, I, BLOCK_I):
            offs_c = c0 + tl.arange(0, BLOCK_I)
            m_c = offs_c < I
            gv = tl.load(GAct_ptr + src_off + offs_c, mask=m_c, other=0.0)
            tl.store(GChunk_ptr + dst_off + offs_c, gv, mask=m_c)

    @triton.jit
    def _triton_fp8_row_shift_bias_epilogue_kernel(
        In_ptr,
        RowShift_ptr,
        Bias_ptr,
        Out_ptr,
        M,
        N,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_n = offs_n < N
        mask = (offs_m[:, None] < M) & m_n[None, :]
        rs = tl.load(RowShift_ptr + offs_n, mask=m_n, other=0)
        r_sc = _tl_exp2_i8_shift(rs)[None, :]
        raw = tl.load(In_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0).to(tl.float32)
        val = raw * r_sc
        if HAS_BIAS != 0:
            b = tl.load(Bias_ptr + offs_n, mask=m_n, other=0.0).to(tl.float32)
            val = val + b[None, :]
        tl.store(Out_ptr + offs_m[:, None] * N + offs_n[None, :], val.to(Out_ptr.dtype.element_ty), mask=mask)


def cuda_quantize_fp8_activation(
    x: Tensor,
    *,
    x_scale: float | Tensor = 1.0,
    quant_mode: str = "rtn",
    seed_step: int = 0,
) -> Tensor:
    """Quantize an activation tensor on CUDA to ``float8_e4m3fn`` with zero CPU RNG/sync."""
    fp8_dt = getattr(torch, "float8_e4m3fn", None)
    if fp8_dt is None:
        return x
    if quant_mode not in ("rtn", "sr_ulp"):
        raise ValueError(f"Unsupported act_quant_mode {quant_mode!r}")

    dev = x.device
    n = int(x.numel())
    if n == 0:
        return torch.empty(x.shape, device=dev, dtype=fp8_dt)

    if (
        dev.type == "cuda"
        and is_triton_available()
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        x_c = x.contiguous()
        sc_t = (
            x_scale.to(device=dev, dtype=torch.float32).reshape(())
            if isinstance(x_scale, Tensor)
            else torch.tensor(max(float(x_scale), 1e-12), device=dev, dtype=torch.float32)
        )
        out_u8 = torch.empty(x.shape, device=dev, dtype=torch.uint8)
        block_n = 1024
        grid = (triton.cdiv(n, block_n),)
        _triton_quantize_fp8_act_kernel[grid](
            x_c,
            out_u8.view(torch.int8),
            sc_t,
            n,
            int(seed_step) & 0x7FFFFFFF,
            IS_SR=(1 if quant_mode == "sr_ulp" else 0),
            BLOCK_N=block_n,
        )
        return out_u8.view(fp8_dt)

    sc_f = x_scale.to(device=dev, dtype=torch.float32) if isinstance(x_scale, Tensor) else max(float(x_scale), 1e-12)
    scaled = (x.float() / sc_f).clamp(-448.0, 448.0)
    if quant_mode == "rtn":
        return scaled.to(fp8_dt)
    return _gpu_stateless_fp8_sr_chunked(scaled, -127, 126, int(seed_step))


def cuda_quantize_fp8_activation_dynamic(
    x: Tensor,
    *,
    quant_mode: str = "rtn",
    seed_step: int = 0,
) -> tuple[Tensor, Tensor]:
    """Quantize activation tensor ``x`` on CUDA to ``float8_e4m3fn`` with sync-free PoT scaling."""
    fp8_dt = getattr(torch, "float8_e4m3fn", None)
    if fp8_dt is None:
        return x, torch.ones((), device=x.device, dtype=torch.float32)
    if quant_mode not in ("rtn", "sr_ulp"):
        raise ValueError(f"Unsupported act_quant_mode {quant_mode!r}")

    dev = x.device
    if x.numel() == 0:
        return torch.empty(x.shape, device=dev, dtype=fp8_dt), torch.ones((), device=dev, dtype=torch.float32)
    amax_f = x.detach().abs().amax()
    if dev.type == "cuda" and is_triton_available():
        scale_t = torch.empty((), device=dev, dtype=torch.float32)
        _triton_compute_pot_act_scale_kernel[(1,)](amax_f, scale_t)
        return (
            cuda_quantize_fp8_activation(x, x_scale=scale_t, quant_mode=quant_mode, seed_step=seed_step),
            scale_t,
        )
    amax_f32 = amax_f.to(torch.float32)
    ok = torch.isfinite(amax_f32) & (amax_f32 > 1e-8)
    exp_t = torch.ceil(torch.log2((amax_f32 / 224.0).clamp_min(1e-12)))
    scale_t = torch.where(ok, torch.exp2(exp_t), torch.ones_like(amax_f32))
    return (
        cuda_quantize_fp8_activation(x, x_scale=scale_t, quant_mode=quant_mode, seed_step=seed_step),
        scale_t,
    )


_CUDA_BIT2_PROFILES: dict[str, tuple[tuple[float, float, float], tuple[float, float, float, float]]] = {
    "gelu": ((-0.68, 0.0, 0.68), (-0.075, 0.24, 0.74, 1.05)),
    "silu": ((-1.28, -0.22, 0.68), (-0.065, 0.25, 0.64, 1.03)),
    "leaky_relu": ((-1.0, 0.0, 1.0), (0.05, 0.05, 1.0, 1.0)),
    "relu": ((-1.0, 0.0, 1.0), (0.0, 0.0, 1.0, 1.0)),
}


def _cuda_bit2_profile(
    gate_mode: str, leaky_slope: float
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    if gate_mode == "leaky_relu":
        slp = float(leaky_slope)
        return (-1.0, 0.0, 1.0), (slp, slp, 1.0, 1.0)
    return _CUDA_BIT2_PROFILES.get(gate_mode, _CUDA_BIT2_PROFILES["gelu"])


def cuda_pack_activations_bit1(x: Tensor, thresh: float = 0.0) -> Tensor:
    """Pack ``x > thresh`` (shape ``[B, I]``) into ``uint32`` ``[B, ceil(I/32)]`` in 1 Triton pass."""
    B, I = int(x.shape[0]), int(x.shape[1])
    I_words = (I + 31) // 32
    dev = x.device
    if B == 0 or I == 0:
        return torch.empty((B, I_words), device=dev, dtype=torch.uint32)
    if (
        dev.type == "cuda"
        and is_triton_available()
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        n_words = B * I_words
        out = torch.empty((B, I_words), device=dev, dtype=torch.uint32)
        block_w = 64
        _triton_pack_bit1_kernel[(triton.cdiv(n_words, block_w),)](
            x.contiguous(),
            out.view(torch.int32),
            B,
            I,
            I_words,
            n_words,
            float(thresh),
            BLOCK_W=block_w,
        )
        return out
    luts = get_cuda_luts(dev) if dev.type == "cuda" else None
    bits = (x > thresh).to(torch.int64)
    pad = I_words * 32 - I
    if pad > 0:
        bits = torch.nn.functional.pad(bits, (0, pad))
    bits = bits.view(B, I_words, 32)
    shifts = luts["shifts_bit1_i64"] if luts is not None else torch.arange(32, device=dev, dtype=torch.int64)
    return (bits << shifts).sum(dim=-1).to(torch.int32).view(torch.uint32)


def cuda_unpack_activations_bit1(x_packed: Tensor, in_features: int, dtype: torch.dtype) -> Tensor:
    """Unpack ``uint32`` bit1 cache ``[B, ceil(I/32)]`` back to ``[B, I]`` in ``dtype``."""
    B, I_words = int(x_packed.shape[0]), int(x_packed.shape[1])
    dev = x_packed.device
    if B == 0 or in_features == 0:
        return torch.empty((B, in_features), device=dev, dtype=dtype)
    if (
        dev.type == "cuda"
        and is_triton_available()
        and dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        out = torch.empty((B, in_features), device=dev, dtype=dtype)
        block_h = 256
        _triton_unpack_bit1_kernel[(triton.cdiv(in_features, block_h), B)](
            x_packed.contiguous().view(torch.int32),
            out,
            B,
            int(in_features),
            I_words,
            BLOCK_H=block_h,
        )
        return out
    luts = get_cuda_luts(dev) if dev.type == "cuda" else None
    s32 = x_packed.view(torch.int32).unsqueeze(-1)
    shifts = luts["shifts_bit1_i32"] if luts is not None else torch.arange(32, device=dev, dtype=torch.int32)
    bits = ((s32 >> shifts) & 1).view(B, I_words * 32)[:, :in_features]
    return bits.to(dtype)


def cuda_pack_activations_bit2(
    x: Tensor,
    *,
    gate_mode: str = "gelu",
    leaky_slope: float = 0.05,
) -> Tensor:
    """Pack smooth derivative codes (2 bits/neuron) into ``uint32`` ``[B, ceil(H/16)]`` in 1 Triton pass."""
    B, H = int(x.shape[0]), int(x.shape[1])
    H_words = (H + 15) // 16
    dev = x.device
    (t0, t1, t2), _ = _cuda_bit2_profile(gate_mode, leaky_slope)
    if B == 0 or H == 0:
        out = torch.empty((B, H_words), device=dev, dtype=torch.uint32)
        out._ap_gate_bits = 2  # type: ignore[attr-defined]
        return out
    if (
        dev.type == "cuda"
        and is_triton_available()
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        n_words = B * H_words
        out = torch.empty((B, H_words), device=dev, dtype=torch.uint32)
        block_w = 64
        _triton_pack_bit2_kernel[(triton.cdiv(n_words, block_w),)](
            x.contiguous(),
            out.view(torch.int32),
            B,
            H,
            H_words,
            n_words,
            float(t0),
            float(t1),
            float(t2),
            BLOCK_W=block_w,
        )
        out._ap_gate_bits = 2  # type: ignore[attr-defined]
        return out
    luts = get_cuda_luts(dev) if dev.type == "cuda" else None
    xf = x.float()
    codes = torch.where(
        xf < t0, 0, torch.where(xf < t1, 1, torch.where(xf < t2, 2, 3))
    ).to(torch.int64)
    pad = H_words * 16 - H
    if pad > 0:
        codes = torch.nn.functional.pad(codes, (0, pad))
    codes = codes.view(B, H_words, 16)
    shifts = luts["shifts_bit2_i64"] if luts is not None else torch.arange(0, 32, 2, device=dev, dtype=torch.int64)
    out = (codes << shifts).sum(dim=-1).to(torch.int32).view(torch.uint32)
    out._ap_gate_bits = 2  # type: ignore[attr-defined]
    return out


def cuda_unpack_activations_bit2(
    x_packed: Tensor,
    features: int,
    *,
    gate_mode: str = "gelu",
    leaky_slope: float = 0.05,
    dtype: torch.dtype = torch.float16,
) -> Tensor:
    """Unpack 2-bit ``uint32`` smooth gate codes ``[B, ceil(H/16)]`` without CPU->GPU LUT copies."""
    B, H_words = int(x_packed.shape[0]), int(x_packed.shape[1])
    dev = x_packed.device
    _, (v0, v1, v2, v3) = _cuda_bit2_profile(gate_mode, leaky_slope)
    if B == 0 or features == 0:
        return torch.empty((B, features), device=dev, dtype=dtype)
    if (
        dev.type == "cuda"
        and is_triton_available()
        and dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        out = torch.empty((B, features), device=dev, dtype=dtype)
        block_h = 256
        _triton_unpack_bit2_kernel[(triton.cdiv(features, block_h), B)](
            x_packed.contiguous().view(torch.int32),
            out,
            B,
            int(features),
            H_words,
            float(v0),
            float(v1),
            float(v2),
            float(v3),
            BLOCK_H=block_h,
        )
        return out
    luts = get_cuda_luts(dev) if dev.type == "cuda" else None
    s32 = x_packed.view(torch.int32).unsqueeze(-1)
    shifts = luts["shifts_bit2_i32"] if luts is not None else torch.arange(0, 32, 2, device=dev, dtype=torch.int32)
    codes = ((s32 >> shifts) & 3).view(B, H_words * 16)[:, :features]
    out_f = torch.where(
        codes == 0,
        float(v0),
        torch.where(codes == 1, float(v1), torch.where(codes == 2, float(v2), float(v3))),
    )
    return out_f.to(dtype)


def cuda_apply_packed_gate(
    err: Tensor,
    gate_u32: Tensor,
    *,
    gate_mode: str = "leaky_relu",
    leaky_slope: float = 0.05,
    is_bit2: bool = False,
) -> Tensor:
    """Fused ``err * unpack(gate_u32)`` in 1 Triton pass with zero unpacked buffer or host transfers."""
    if gate_u32.numel() == 0 or gate_mode == "none":
        return err
    b_sz, h_dim = int(err.shape[0]), int(err.shape[1])
    h_words = int(gate_u32.shape[1])
    dev = err.device
    if b_sz == 0 or h_dim == 0:
        return err
    if (
        dev.type == "cuda"
        and is_triton_available()
        and err.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        out = torch.empty_like(err, memory_format=torch.contiguous_format)
        block_h = 256
        grid = (triton.cdiv(h_dim, block_h), b_sz)
        if is_bit2:
            _, (v0, v1, v2, v3) = _cuda_bit2_profile(gate_mode, leaky_slope)
            _triton_apply_packed_gate_bit2_kernel[grid](
                err.contiguous(),
                gate_u32.contiguous().view(torch.int32),
                out,
                b_sz,
                h_dim,
                h_words,
                float(v0),
                float(v1),
                float(v2),
                float(v3),
                BLOCK_H=block_h,
            )
        else:
            slope = float(leaky_slope) if gate_mode == "leaky_relu" else 0.0
            _triton_apply_packed_gate_bit1_kernel[grid](
                err.contiguous(),
                gate_u32.contiguous().view(torch.int32),
                out,
                b_sz,
                h_dim,
                h_words,
                slope,
                BLOCK_H=block_h,
            )
        return out
    if is_bit2:
        return err * cuda_unpack_activations_bit2(
            gate_u32, h_dim, gate_mode=gate_mode, leaky_slope=leaky_slope, dtype=err.dtype
        )
    slope = float(leaky_slope) if gate_mode == "leaky_relu" else 0.0
    gb = cuda_unpack_activations_bit1(gate_u32, h_dim, err.dtype)
    return err * (gb * (1.0 - slope) + slope)


def cuda_softmax_ce_residual(
    logits_2d: Tensor,
    target_idx: Tensor,
    *,
    tau: float = 1.0,
    out_dtype: torch.dtype = torch.float32,
) -> tuple[Tensor, Tensor] | None:
    """Fused 1-kernel vocab ``(one_hot(y) - softmax(z / tau)) / tau`` + unscaled NLL mean loss on CUDA."""
    dev = logits_2d.device
    if (
        dev.type != "cuda"
        or not is_triton_available()
        or logits_2d.ndim != 2
        or logits_2d.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or out_dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return None
    n_rows, v_dim = int(logits_2d.shape[0]), int(logits_2d.shape[1])
    if n_rows == 0 or v_dim == 0:
        return None
    lg = logits_2d if logits_2d.stride(1) == 1 else logits_2d.contiguous()
    tgt = target_idx.contiguous()
    e_out = torch.empty((n_rows, v_dim), device=dev, dtype=out_dtype)
    loss_rows = torch.empty((n_rows,), device=dev, dtype=torch.float32)
    block_v = 2048 if v_dim >= 2048 else max(256, 1 << (max(v_dim, 1) - 1).bit_length())
    inv_tau = 1.0 / max(float(tau), 1e-12)
    _triton_softmax_ce_residual_kernel[(n_rows,)](
        lg,
        tgt,
        e_out,
        loss_rows,
        n_rows,
        v_dim,
        int(lg.stride(0)),
        inv_tau,
        BLOCK_V=block_v,
    )
    return e_out, loss_rows.mean()


def cuda_apollo_gaussian_proj(
    rows: int,
    cols: int,
    seed_val: int,
    device: torch.device,
    dtype: torch.dtype,
    rank: int,
    *,
    scale_override: float | None = None,
) -> Tensor | None:
    """Single-kernel Triton Box-Muller ``N(0, 1/rank)`` projection matrix matching ``apollo_gaussian_proj``."""
    if (
        device.type != "cuda"
        or not is_triton_available()
        or dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or rows <= 0
        or cols <= 0
    ):
        return None
    out = torch.empty((int(rows), int(cols)), device=device, dtype=dtype)
    s1 = int(seed_val) & 0x7FFFFFFF
    s2 = (int(seed_val) ^ 0x5BD1E995) & 0x7FFFFFFF
    scale = float(scale_override) if scale_override is not None else (1.0 / math.sqrt(max(float(rank), 1.0)))
    block_c = 32 if cols <= 32 else 64
    block_r = 64
    grid = (triton.cdiv(int(cols), block_c), triton.cdiv(int(rows), block_r))
    _triton_apollo_gaussian_proj_kernel[grid](
        out,
        int(rows),
        int(cols),
        s1,
        s2,
        scale,
        BLOCK_R=block_r,
        BLOCK_C=block_c,
    )
    return out


def cuda_apollo_rademacher_proj(
    rows: int,
    cols: int,
    seed_val: int,
    device: torch.device,
    dtype: torch.dtype,
    scale: float,
) -> Tensor | None:
    """Single-kernel Triton stateless Rademacher projection matrix matching ``_stateless_rademacher``."""
    if (
        device.type != "cuda"
        or not is_triton_available()
        or dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or rows <= 0
        or cols <= 0
    ):
        return None
    out = torch.empty((int(rows), int(cols)), device=device, dtype=dtype)
    s_i = int(seed_val) & 0x7FFFFFFF
    block_c = 32 if cols <= 32 else 64
    block_r = 64
    grid = (triton.cdiv(int(cols), block_c), triton.cdiv(int(rows), block_r))
    _triton_apollo_rademacher_proj_kernel[grid](
        out,
        int(rows),
        int(cols),
        s_i,
        float(scale),
        BLOCK_R=block_r,
        BLOCK_C=block_c,
    )
    return out


def cuda_apollo_lowrank_project(
    e_h: Tensor,
    x_h: Tensor,
    p_f32: Tensor,
    inv_b_t: Tensor,
    *,
    right_proj: bool,
    transpose_output: bool = False,
) -> Tensor | None:
    """Compute ``(E^T @ (X @ P)) * inv_b`` or ``((E @ P)^T @ X) * inv_b`` via FP16-split Tensor Cores in FP32.

    Avoids materializing ``x_h.float()`` and ``e_h.float()`` (saving up to 64 MB HBM traffic per layer)
    while maintaining full FP32 exponent range and ~22-bit mantissa accuracy.
    """
    dev = e_h.device
    if (
        dev.type != "cuda"
        or not is_triton_available()
        or e_h.dtype != torch.float16
        or x_h.dtype != torch.float16
        or p_f32.dtype != torch.float32
    ):
        return None
    b_dim, o_dim = int(e_h.shape[0]), int(e_h.shape[1])
    i_dim = int(x_h.shape[1])
    rk = int(p_f32.shape[1])
    if b_dim == 0 or o_dim == 0 or i_dim == 0 or rk == 0 or rk > 128:
        return None
    luts = get_cuda_luts(dev)
    p_c = p_f32.contiguous()
    e_c = e_h.contiguous()
    x_c = x_h.contiguous()
    inv_b_ptr = inv_b_t.reshape(())
    blk_r = 16 if rk <= 16 else (32 if rk <= 32 else (64 if rk <= 64 else 128))
    blk_m = 64
    blk_k = 64

    if right_proj:
        # 1) x_proj_f (B, rk) = x_c (B, I) @ p_c (I, rk)
        x_proj_f = torch.empty((b_dim, rk), device=dev, dtype=torch.float32)
        _triton_fp16_f32_split_mm_kernel[(triton.cdiv(rk, blk_r), triton.cdiv(b_dim, blk_m))](
            x_c,
            p_c,
            luts["one_f32"],
            luts["one_f32"],
            x_proj_f,
            b_dim,
            rk,
            i_dim,
            i_dim,
            1,
            rk,
            1,
            USE_B_AMAX=0,
            HAS_OUT_SCALE=0,
            BLOCK_M=blk_m,
            BLOCK_R=blk_r,
            BLOCK_K=blk_k,
        )
        xp_amax = x_proj_f.abs().amax()
        # 2) out: (O, rk) or transposed (rk, O) = (e_c.T (O, B) @ x_proj_f (B, rk)) * inv_b
        if transpose_output:
            out_t = torch.empty((rk, o_dim), device=dev, dtype=torch.float32)
            o_sm, o_sr = 1, o_dim
            res = out_t
        else:
            out_n = torch.empty((o_dim, rk), device=dev, dtype=torch.float32)
            o_sm, o_sr = rk, 1
            res = out_n
        _triton_fp16_f32_split_mm_kernel[(triton.cdiv(rk, blk_r), triton.cdiv(o_dim, blk_m))](
            e_c,
            x_proj_f,
            xp_amax,
            inv_b_ptr,
            res,
            o_dim,
            rk,
            b_dim,
            1,
            o_dim,
            o_sm,
            o_sr,
            USE_B_AMAX=1,
            HAS_OUT_SCALE=1,
            BLOCK_M=blk_m,
            BLOCK_R=blk_r,
            BLOCK_K=blk_k,
        )
        return res

    # Left projection: 1) e_proj_f (B, rk) = e_c (B, O) @ p_c (O, rk)
    e_proj_f = torch.empty((b_dim, rk), device=dev, dtype=torch.float32)
    _triton_fp16_f32_split_mm_kernel[(triton.cdiv(rk, blk_r), triton.cdiv(b_dim, blk_m))](
        e_c,
        p_c,
        luts["one_f32"],
        luts["one_f32"],
        e_proj_f,
        b_dim,
        rk,
        o_dim,
        o_dim,
        1,
        rk,
        1,
        USE_B_AMAX=0,
        HAS_OUT_SCALE=0,
        BLOCK_M=blk_m,
        BLOCK_R=blk_r,
        BLOCK_K=blk_k,
    )
    ep_amax = e_proj_f.abs().amax()
    # 2) Compute (x_c.T (I, B) @ e_proj_f (B, rk))^T = (rk, I) directly via output strides!
    if transpose_output:
        out_nt = torch.empty((i_dim, rk), device=dev, dtype=torch.float32)
        i_sm, i_sr = rk, 1
        res_l = out_nt
    else:
        out_l = torch.empty((rk, i_dim), device=dev, dtype=torch.float32)
        i_sm, i_sr = 1, i_dim
        res_l = out_l
    _triton_fp16_f32_split_mm_kernel[(triton.cdiv(rk, blk_r), triton.cdiv(i_dim, blk_m))](
        x_c,
        e_proj_f,
        ep_amax,
        inv_b_ptr,
        res_l,
        i_dim,
        rk,
        b_dim,
        1,
        i_dim,
        i_sm,
        i_sr,
        USE_B_AMAX=1,
        HAS_OUT_SCALE=1,
        BLOCK_M=blk_m,
        BLOCK_R=blk_r,
        BLOCK_K=blk_k,
    )
    return res_l


def cuda_dequant_fp8_to_fp16(
    w_fp8: Tensor,
    w_scale: float = 1.0,
    w_row_shift: Tensor | None = None,
) -> Tensor:
    """De-quantize a 2D ``float8_e4m3fn`` weight matrix to ``float16`` in one fused Triton pass."""
    if (
        w_fp8.device.type == "cuda"
        and is_triton_available()
        and w_fp8.ndim == 2
        and w_fp8.element_size() == 1
        and w_fp8.numel() > 0
    ):
        o_d, i_d = int(w_fp8.shape[0]), int(w_fp8.shape[1])
        out = torch.empty((o_d, i_d), device=w_fp8.device, dtype=torch.float16)
        has_rs = 1 if w_row_shift is not None else 0
        rs_arg = (
            w_row_shift.contiguous().view(torch.int8)
            if w_row_shift is not None
            else get_cuda_luts(w_fp8.device)["dummy_i8"]
        )
        block_o, block_i = 16, 64
        grid = (triton.cdiv(i_d, block_i), triton.cdiv(o_d, block_o))
        _triton_dequant_fp8_to_fp16_kernel[grid](
            w_fp8.contiguous().view(torch.int8),
            rs_arg,
            out,
            o_d,
            i_d,
            float(w_scale),
            HAS_RS=has_rs,
            BLOCK_O=block_o,
            BLOCK_I=block_i,
        )
        return out

    w = w_fp8.to(torch.float16)
    if float(w_scale) != 1.0:
        w.mul_(float(w_scale))
    if w_row_shift is not None:
        w.mul_(torch.exp2(w_row_shift.float()).to(torch.float16).unsqueeze(1))
    return w


def cuda_fp8_linear_forward(
    x_2d: Tensor,
    w_fp8: Tensor,
    b_fp8: Tensor | None,
    w_scale: float,
    b_scale: float = 1.0,
    *,
    w_row_shift: Tensor | None = None,
) -> Tensor | None:
    """Run SM89+ Tensor Core FP8 GEMM via ``_scaled_mm`` (supporting ``row_e8m0`` and zero host sync)."""
    if (
        x_2d.device.type != "cuda"
        or w_fp8.element_size() != 1
        or not is_cuda_fp8_tensorcore_available(x_2d.device)
    ):
        return None
    m_dim, k_dim = int(x_2d.shape[0]), int(x_2d.shape[1])
    n_dim = int(w_fp8.shape[0])
    if m_dim < 16 or (k_dim % 16) != 0 or (n_dim % 16) != 0:
        return None
    dev = x_2d.device
    fp8_dt = w_fp8.dtype

    x_use = x_2d
    if x_use.dtype == fp8_dt:
        x_rs = getattr(x_use, "_ap_row_shift", None)
        if x_rs is not None:
            sc_f = getattr(x_use, "_ap_scale_t", None)
            sc_base = sc_f.to(device=dev, dtype=torch.float32) if isinstance(sc_f, Tensor) else float(getattr(x_use, "_ap_scale", 1.0))
            x_use = (x_use.float() * (sc_base * torch.exp2(x_rs.float())).unsqueeze(1)).to(torch.float16)
        else:
            x_q = x_use.contiguous()
            sc_attr = getattr(x_use, "_ap_scale_t", None)
            scale_a_t = (
                sc_attr.to(device=dev, dtype=torch.float32).reshape(())
                if isinstance(sc_attr, Tensor)
                else torch.tensor(float(getattr(x_use, "_ap_scale", 1.0)), device=dev, dtype=torch.float32)
            )
    if x_use.dtype != fp8_dt:
        amax_f = x_use.detach().abs().amax().to(torch.float32) if x_use.numel() > 0 else torch.zeros((), device=dev, dtype=torch.float32)
        scale_a_t = (amax_f / 448.0).clamp_min(1e-8).reshape(())
        x_q = cuda_quantize_fp8_activation(x_use, x_scale=scale_a_t, quant_mode="rtn")

    out_dt = x_use.dtype if x_use.dtype in (torch.float16, torch.bfloat16) else torch.float16
    scale_b_t = torch.tensor(float(w_scale), device=dev, dtype=torch.float32)
    bias_h = (b_fp8.to(out_dt) * float(b_scale)) if b_fp8 is not None else None
    w_col_major = w_fp8.t()
    mm_out_dt = torch.bfloat16 if w_row_shift is not None else out_dt
    mm_bias = None if w_row_shift is not None else bias_h

    out_raw: Tensor | None = None
    try:
        if hasattr(torch, "_scaled_mm"):
            res = torch._scaled_mm(
                x_q,
                w_col_major,
                scale_a=scale_a_t,
                scale_b=scale_b_t,
                bias=mm_bias,
                out_dtype=mm_out_dt,
            )
            out_raw = res[0] if isinstance(res, tuple) else res
        else:
            import torch.nn.functional as F

            if hasattr(F, "scaled_mm") and hasattr(F, "ScalingType"):
                res = F.scaled_mm(
                    x_q,
                    w_col_major,
                    scale_a_t,
                    F.ScalingType.TensorWise,
                    scale_b_t,
                    F.ScalingType.TensorWise,
                    bias=mm_bias,
                    output_dtype=mm_out_dt,
                )
                out_raw = res[0] if isinstance(res, tuple) else res
    except Exception:
        return None

    if out_raw is None:
        return None
    if w_row_shift is not None:
        if (
            dev.type == "cuda"
            and is_triton_available()
            and out_dt in (torch.float16, torch.bfloat16, torch.float32)
        ):
            m_rows, n_cols = int(out_raw.shape[0]), int(out_raw.shape[1])
            if m_rows > 0 and n_cols > 0:
                luts = get_cuda_luts(dev)
                out_scaled = torch.empty((m_rows, n_cols), device=dev, dtype=out_dt)
                has_b = 1 if bias_h is not None else 0
                b_ptr = bias_h.contiguous() if bias_h is not None else luts["one_f32"]
                block_m, block_n = 32, 128
                _triton_fp8_row_shift_bias_epilogue_kernel[(triton.cdiv(n_cols, block_n), triton.cdiv(m_rows, block_m))](
                    out_raw.contiguous(),
                    w_row_shift.to(device=dev).contiguous().view(torch.int8),
                    b_ptr,
                    out_scaled,
                    m_rows,
                    n_cols,
                    HAS_BIAS=has_b,
                    BLOCK_M=block_m,
                    BLOCK_N=block_n,
                )
                return out_scaled
        rs_scale = torch.exp2(w_row_shift.to(device=dev, dtype=torch.float32)).to(out_raw.dtype).unsqueeze(0)
        out_scaled = (out_raw * rs_scale).to(out_dt)
        if bias_h is not None:
            out_scaled = out_scaled + bias_h
        return out_scaled
    return out_raw


# =============================================================================
# 2. CUDA C++ Shared-Memory 64x64 Kernels (via torch.utils.cpp_extension.load_inline)
# =============================================================================
_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

__device__ __forceinline__ uint32_t pcg32_dev(uint32_t state) {
    state = state * 747796405u + 2891336453u;
    uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

__device__ __forceinline__ float rand_u01_dev(uint32_t seed) {
    return float(pcg32_dev(seed)) * (1.0f / 4294967296.0f);
}

__device__ __forceinline__ int16_t f16_to_ord_dev(int16_t s) {
    return (s < 0) ? (int16_t)(s ^ 0x7FFF) : s;
}

__device__ __forceinline__ int16_t ord_to_f16_dev(int16_t o) {
    return (o < 0) ? (int16_t)(o ^ 0x7FFF) : o;
}

__device__ __forceinline__ int8_t f8_to_ord_dev(int8_t s) {
    return (s < 0) ? (int8_t)(s ^ 0x7F) : s;
}

__device__ __forceinline__ int8_t ord_to_f8_dev(int8_t o) {
    return (o < 0) ? (int8_t)(o ^ 0x7F) : o;
}

__device__ __forceinline__ float f8_ord_to_f32_dev(int o) {
    int mag = (o < 0) ? (-1 - o) : o;
    int e4 = (mag >> 3) & 0xF;
    int m3 = mag & 7;
    float v_abs = (e4 == 0)
        ? (float(mag) * (1.0f / 512.0f))
        : __int_as_float(((e4 + 120) << 23) | (m3 << 20));
    return (o < 0) ? -v_abs : v_abs;
}

__device__ __forceinline__ int fp8_sr_ord_o1_dev(
    float st_tgt, int ord_min, int ord_max, float u
) {
    float v_min = f8_ord_to_f32_dev(ord_min);
    if (st_tgt <= v_min) return ord_min;
    float v_max = f8_ord_to_f32_dev(ord_max);
    if (st_tgt >= v_max) return ord_max;
    float a_c = fminf(fabsf(st_tgt), 448.0f);
    int mag_lo;
    if (a_c < 0.015625f) {
        mag_lo = min(max(int(a_c * 512.0f), 0), 7);
    } else {
        int fb = __float_as_int(a_c);
        int e4 = ((fb >> 23) & 0xFF) - 120;
        int m3 = (fb >> 20) & 7;
        mag_lo = min(max((e4 << 3) | m3, 8), 126);
    }
    int mag_hi = min(mag_lo + 1, 126);
    int o_lo = (st_tgt < 0.0f) ? (-1 - mag_hi) : mag_lo;
    int o_hi = (st_tgt < 0.0f) ? (-1 - mag_lo) : mag_hi;
    float v0 = f8_ord_to_f32_dev(o_lo);
    float v1 = f8_ord_to_f32_dev(o_hi);
    float denom = fmaxf(v1 - v0, 1e-30f);
    float prob = fminf(fmaxf((st_tgt - v0) / denom, 0.0f), 1.0f);
    int o_new = (u < prob) ? o_hi : o_lo;
    return min(max(o_new, ord_min), ord_max);
}

__global__ void cuda_fused_fp16_sr_ulp_64x64(
    int16_t* __restrict__ W_s16,
    const __half* __restrict__ E,
    const __half* __restrict__ X,
    int B, int O, int I,
    int seed_i, int ord_min, int ord_max,
    float lr_inv_b, float w_lim, float wd
) {
    const uint32_t seed_base = uint32_t(seed_i);
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row0 = blockIdx.y * 64 + ty * 4;
    const int col0 = blockIdx.x * 64 + tx * 4;

    __shared__ float tileE[64][16];
    __shared__ float tileX[16][64];

    float acc[4][4] = {{0.0f}};
    for (int k0 = 0; k0 < B; k0 += 16) {
        int kb_e = k0 + tx;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int rr = row0 + r;
            tileE[ty * 4 + r][tx] = (rr < O && kb_e < B) ? __half2float(E[kb_e * O + rr]) : 0.0f;
        }
        int kb_x = k0 + ty;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int cc = col0 + c;
            tileX[ty][tx * 4 + c] = (cc < I && kb_x < B) ? __half2float(X[kb_x * I + cc]) : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float e_reg[4], x_reg[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) e_reg[r] = tileE[ty * 4 + r][k];
            #pragma unroll
            for (int c = 0; c < 4; ++c) x_reg[c] = tileX[k][tx * 4 + c];
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                #pragma unroll
                for (int c = 0; c < 4; ++c)
                    acc[r][c] = fmaf(e_reg[r], x_reg[c], acc[r][c]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int rr = row0 + r;
        if (rr >= O) continue;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int cc = col0 + c;
            if (cc >= I) continue;
            int idx = rr * I + cc;
            __half h_cur = *reinterpret_cast<const __half*>(&W_s16[idx]);
            float w_cur = __half2float(h_cur);
            float g_val = lr_inv_b * acc[r][c] - wd * w_cur;
            float w_tgt = fminf(fmaxf(w_cur + g_val, -w_lim), w_lim);
            __half q0 = __float2half(w_tgt);
            float v0 = __half2float(q0);
            float diff = w_tgt - v0;
            int16_t s0 = *reinterpret_cast<int16_t*>(&q0);
            int o0 = int(f16_to_ord_dev(s0));
            int dir = (diff > 0.0f) ? 1 : ((diff < 0.0f) ? -1 : 0);
            int o1 = min(max(o0 + dir, ord_min), ord_max);
            int16_t s1 = ord_to_f16_dev(int16_t(o1));
            __half q1 = *reinterpret_cast<__half*>(&s1);
            float denom = fmaxf(fabsf(__half2float(q1) - v0), 1e-30f);
            float prob = fminf(fmaxf(fabsf(diff) / denom, 0.0f), 1.0f);
            uint32_t h = seed_base ^ (uint32_t(rr) * 73856093u) ^ (uint32_t(cc) * 19349663u);
            float u = rand_u01_dev(h);
            int16_t o_new = int16_t(min(max((u < prob) ? o1 : o0, ord_min), ord_max));
            W_s16[idx] = ord_to_f16_dev(o_new);
        }
    }
}

__global__ void cuda_fused_fp8_sr_ulp_64x64(
    int8_t* __restrict__ W_s8,
    const __half* __restrict__ E,
    const __half* __restrict__ X,
    const float* __restrict__ ord_lut_g,
    int B, int O, int I,
    int seed_i, int ord_min, int ord_max,
    float lr_inv_b, float scale, float wd
) {
    const uint32_t seed_base = uint32_t(seed_i);
    const float inv_scale = 1.0f / scale;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int lin_t = ty * 16 + tx;
    const int row0 = blockIdx.y * 64 + ty * 4;
    const int col0 = blockIdx.x * 64 + tx * 4;

    __shared__ float shOrdLut[256];
    __shared__ float tileE[64][16];
    __shared__ float tileX[16][64];

    shOrdLut[lin_t] = ord_lut_g[lin_t];

    float acc[4][4] = {{0.0f}};
    for (int k0 = 0; k0 < B; k0 += 16) {
        int kb_e = k0 + tx;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int rr = row0 + r;
            tileE[ty * 4 + r][tx] = (rr < O && kb_e < B) ? __half2float(E[kb_e * O + rr]) : 0.0f;
        }
        int kb_x = k0 + ty;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int cc = col0 + c;
            tileX[ty][tx * 4 + c] = (cc < I && kb_x < B) ? __half2float(X[kb_x * I + cc]) : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float e_reg[4], x_reg[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) e_reg[r] = tileE[ty * 4 + r][k];
            #pragma unroll
            for (int c = 0; c < 4; ++c) x_reg[c] = tileX[k][tx * 4 + c];
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                #pragma unroll
                for (int c = 0; c < 4; ++c)
                    acc[r][c] = fmaf(e_reg[r], x_reg[c], acc[r][c]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int rr = row0 + r;
        if (rr >= O) continue;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int cc = col0 + c;
            if (cc >= I) continue;
            int idx = rr * I + cc;
            int o_cur = int(f8_to_ord_dev(W_s8[idx]));
            float w_cur = f8_ord_to_f32_dev(o_cur) * scale;
            float w_tgt = w_cur + lr_inv_b * acc[r][c] - wd * w_cur;
            float st_tgt = w_tgt * inv_scale;
            uint32_t h = seed_base ^ (uint32_t(rr) * 73856093u) ^ (uint32_t(cc) * 19349663u);
            int o_new = fp8_sr_ord_o1_dev(st_tgt, ord_min, ord_max, rand_u01_dev(h));
            W_s8[idx] = ord_to_f8_dev(int8_t(o_new));
        }
    }
}

void launch_cuda_fp16_sr_ulp(
    torch::Tensor W_s16, torch::Tensor E, torch::Tensor X,
    int B, int O, int I, int seed_i, int ord_min, int ord_max,
    double lr_inv_b, double w_lim, double wd
) {
    dim3 block(16, 16, 1);
    dim3 grid((I + 63) / 64, (O + 63) / 64, 1);
    cuda_fused_fp16_sr_ulp_64x64<<<grid, block>>>(
        reinterpret_cast<int16_t*>(W_s16.data_ptr()),
        reinterpret_cast<const __half*>(E.data_ptr()),
        reinterpret_cast<const __half*>(X.data_ptr()),
        B, O, I, seed_i, ord_min, ord_max,
        float(lr_inv_b), float(w_lim), float(wd)
    );
}

void launch_cuda_fp8_sr_ulp(
    torch::Tensor W_s8, torch::Tensor E, torch::Tensor X, torch::Tensor LUT,
    int B, int O, int I, int seed_i, int ord_min, int ord_max,
    double lr_inv_b, double scale, double wd
) {
    dim3 block(16, 16, 1);
    dim3 grid((I + 63) / 64, (O + 63) / 64, 1);
    cuda_fused_fp8_sr_ulp_64x64<<<grid, block>>>(
        reinterpret_cast<int8_t*>(W_s8.data_ptr()),
        reinterpret_cast<const __half*>(E.data_ptr()),
        reinterpret_cast<const __half*>(X.data_ptr()),
        reinterpret_cast<const float*>(LUT.data_ptr()),
        B, O, I, seed_i, ord_min, ord_max,
        float(lr_inv_b), float(scale), float(wd)
    );
}
"""


def get_cuda_ext() -> object:
    """Compile and cache the inline CUDA C++ extension on first call."""
    global _CUDA_EXT
    if _CUDA_EXT is None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA C++ kernel compilation requires torch.cuda.is_available()")
        from torch.utils.cpp_extension import load_inline

        cpp_decls = """
        void launch_cuda_fp16_sr_ulp(
            torch::Tensor W_s16, torch::Tensor E, torch::Tensor X,
            int B, int O, int I, int seed_i, int ord_min, int ord_max,
            double lr_inv_b, double w_lim, double wd);
        void launch_cuda_fp8_sr_ulp(
            torch::Tensor W_s8, torch::Tensor E, torch::Tensor X, torch::Tensor LUT,
            int B, int O, int I, int seed_i, int ord_min, int ord_max,
            double lr_inv_b, double scale, double wd);
        """
        _CUDA_EXT = load_inline(
            name="gray_ap_cuda_kernels",
            cpp_sources=cpp_decls,
            cuda_sources=_CUDA_SOURCE,
            functions=["launch_cuda_fp16_sr_ulp", "launch_cuda_fp8_sr_ulp"],
            verbose=False,
        )
    return _CUDA_EXT


def _cuda_newton_schulz_ortho(g_mat: Tensor, ns_steps: int = 3) -> Tensor:
    """Compute zero-state Newton-Schulz semi-orthogonalization on CUDA."""
    M, N = int(g_mat.shape[0]), int(g_mat.shape[1])
    if M == 0 or N == 0:
        return g_mat
    a_c, b_c, c_c = 3.4445, -4.7750, 2.0315
    tr = M > N
    x = g_mat.T if tr else g_mat
    if g_mat.dtype == torch.float32:
        x = x * torch.rsqrt(x.square().sum() + 1e-12)
        for _ in range(int(ns_steps)):
            a = x @ x.T
            b_mat = torch.addmm(a, a, a, beta=b_c, alpha=c_c)
            x = torch.addmm(x, b_mat, x, beta=a_c, alpha=1.0)
        return (x.T if tr else x).contiguous()
    xf = x.float()
    x_h = (xf * torch.rsqrt(xf.square().sum() + 1e-12)).to(torch.float16)
    for _ in range(int(ns_steps)):
        a = x_h @ x_h.T
        b_mat = torch.addmm(a, a, a, beta=b_c, alpha=c_c)
        x_h = torch.addmm(x_h, b_mat, x_h, beta=a_c, alpha=1.0)
    return (x_h.T if tr else x_h).contiguous()


def _launch_bias_sr_ulp_cuda(
    b_storage: Tensor | None,
    e_b: Tensor,
    *,
    b_sz_eff: int,
    O: int,
    seed_b: int,
    b_ord_lims: tuple[int, int] | None,
    lr_inv_b_bias: float,
    b_lim: float,
    b_scale: float,
    is_fp8: bool,
    use_triton: bool,
) -> None:
    if b_storage is None:
        return
    if b_ord_lims is None:
        b_ord_lims = (-127, 126) if is_fp8 else (-31744, 31743)
    if use_triton and is_triton_available():
        grid_b = (triton.cdiv(O, 64),)
        if not is_fp8:
            _triton_fused_bias_fp16_sr_ulp_kernel[grid_b](
                b_storage.view(torch.int16),
                e_b,
                b_sz_eff,
                O,
                seed_b,
                int(b_ord_lims[0]),
                int(b_ord_lims[1]),
                lr_inv_b_bias,
                float(b_lim),
                BLOCK_O=64,
            )
        else:
            _triton_fused_bias_fp8_sr_ulp_kernel[grid_b](
                b_storage.view(torch.int8),
                e_b,
                b_sz_eff,
                O,
                seed_b,
                int(b_ord_lims[0]),
                int(b_ord_lims[1]),
                lr_inv_b_bias,
                float(b_scale),
                BLOCK_O=64,
            )
        return

    b_grad_f = e_b.float().sum(dim=0) * float(lr_inv_b_bias)
    b_cur_f = b_storage.float() * float(b_scale) if is_fp8 else b_storage.float()
    b_tgt_f = b_cur_f + b_grad_f
    st_tgt = (b_tgt_f / float(b_scale)).clamp(-448.0, 448.0) if is_fp8 else b_tgt_f.clamp(-float(b_lim), float(b_lim))
    b_new = _gpu_stateless_sr_quantize(
        st_tgt,
        b_storage.dtype,
        int(b_ord_lims[0]),
        int(b_ord_lims[1]),
        seed_b,
        row_offset=0,
        w_lim=b_lim,
    )
    b_storage.copy_(b_new)


def _compute_row_cap_alpha(
    step_rms: Tensor,
    w_cur_f: Tensor,
    *,
    I: int,
    step_cap: float,
    w_rms_scaling: str,
) -> Tensor:
    fanin_mode = (w_rms_scaling == "fan_in") and (int(I) > 1024)
    s_i = 1.0 / math.sqrt(max(float(I), 1.0))
    lo_w = 0.35 * s_i if fanin_mode else 0.03
    hi_w = 2.5 * s_i if fanin_mode else max(2.5 * s_i, 0.05)
    w_rms = w_cur_f.square().mean(dim=1, keepdim=True).sqrt().clamp(lo_w, hi_w)
    max_rms = float(step_cap) * w_rms
    return torch.where(
        step_rms > max_rms,
        max_rms / step_rms.clamp_min(1e-12),
        torch.ones_like(step_rms),
    )


def _row_kernel_cfg(i_dim: int, max_single_i: int) -> tuple[int, int]:
    """Select ``(BLOCK_I, SINGLE_PASS)`` so rows up to ``max_single_i`` load HBM only once."""
    if int(i_dim) <= int(max_single_i):
        blk_i = max(256, 1 << (max(int(i_dim), 1) - 1).bit_length())
        return blk_i, 1
    return (1024 if int(i_dim) >= 512 else 256), 0


def cuda_triton_fused_sr_ulp_update_layer(
    w_storage: Tensor,
    b_storage: Tensor | None,
    e_l: Tensor,
    x_in: Tensor,
    *,
    lr: float,
    weight_decay: float,
    w_scale: float,
    b_scale: float,
    w_lim: float,
    b_lim: float,
    w_ord_lims: tuple[int, int],
    b_ord_lims: tuple[int, int],
    seed_step: int,
    x_is_bit1_packed: bool = False,
    row_rms_norm: bool = False,
    rms_div: float = 3.0,
    ortho_mode: bool = False,
    ns_steps: int = 3,
    ortho_step_scale: float = 1.0,
    b_grad_override: Tensor | None = None,
    prefer_triton: bool = True,
    w_row_shift: Tensor | None = None,
    x_scale: float = 1.0,
    step_cap: float | None = None,
    w_max: float | None = None,
    w_rms_scaling: str = "fan_in",
    ch_scale: Tensor | None = None,
    ch_scale_axis: int = 0,
    adam_m: Tensor | None = None,
    adam_v: Tensor | None = None,
    adam_step: int = 0,
    adam_eps: float = 1e-5,
    x_scale_t: Tensor | None = None,
    preprepared_fp16: tuple[Tensor, Tensor, Tensor] | None = None,
    apollo_nl_prev: Tensor | None = None,
    apollo_nl_gamma: float = 1.01,
    apollo_post_mult: float = 1.0,
    adam_moment_sr: bool = False,
    precomputed_g_sum_h: Tensor | None = None,
) -> None:
    """Run fused Triton or CUDA C++ / chunked-GPU SR-ULP in-place layer update on CUDA."""
    from ..apollo_core import apollo_apply_fira_nl, round_f32_to_bf16_sr

    dev = w_storage.device
    B = int(e_l.shape[0])
    O, I = int(w_storage.shape[0]), int(w_storage.shape[1])
    seed_w = int(seed_step) & 0x7FFFFFFF
    seed_b = (int(seed_step) + 7919) & 0x7FFFFFFF
    is_fp8 = w_storage.element_size() == 1
    if w_ord_lims is None:
        w_ord_lims = (-127, 126) if is_fp8 else (-31744, 31743)
    if b_ord_lims is None:
        b_ord_lims = (-127, 126) if is_fp8 else (-31744, 31743)
    use_triton = bool(prefer_triton and is_triton_available())
    luts = get_cuda_luts(dev)
    has_rs = 1 if w_row_shift is not None else 0
    wd_eff = float(lr) * float(weight_decay)
    cap_f = float(step_cap) if (step_cap is not None and float(step_cap) > 0.0) else 0.0
    use_fanin = 1 if w_rms_scaling == "fan_in" else 0
    block_i, single_pass_row = _row_kernel_cfg(I, 4096)
    block_i_adam, single_pass_adam = _row_kernel_cfg(I, 2048)
    chunk_o = O if O * I <= _FP16_GEMM_CHUNK_ELEMS else max(64, ((_FP16_GEMM_CHUNK_ELEMS // max(I, 1)) // 64) * 64 or 64)

    def _run_bias(e_h_buf: Tensor | None, *, lr_b_val: float, use_mean_override: bool = False) -> None:
        if b_storage is None:
            return
        if b_grad_override is not None:
            e_b = b_grad_override.to(torch.float16).unsqueeze(0).contiguous()
            b_sz_eff = 1
            lr_inv_b_b = lr_b_val
        elif use_mean_override or B >= 128:
            e_b = e_l.float().mean(dim=0).to(torch.float16).unsqueeze(0).contiguous()
            b_sz_eff = 1
            lr_inv_b_b = lr_b_val
        else:
            assert e_h_buf is not None
            e_b = e_h_buf
            b_sz_eff = B
            lr_inv_b_b = lr_b_val / max(float(B), 1.0)
        _launch_bias_sr_ulp_cuda(
            b_storage,
            e_b,
            b_sz_eff=b_sz_eff,
            O=O,
            seed_b=seed_b,
            b_ord_lims=b_ord_lims,
            lr_inv_b_bias=lr_inv_b_b,
            b_lim=b_lim,
            b_scale=b_scale,
            is_fp8=is_fp8,
            use_triton=use_triton,
        )

    # Path 0a: Fused Wide-Exponent (BF16 / BF16-SR) or FP32 AdamW + SR-ULP (<= 32 MB chunked workspace)
    if (
        adam_m is not None
        and adam_v is not None
        and (not x_is_bit1_packed)
        and w_storage.element_size() in (1, 2)
        and adam_m.dtype in (torch.bfloat16, torch.float32)
        and adam_v.dtype == adam_m.dtype
    ):
        t_ad = max(int(adam_step), 1)
        step_sz = float(lr) / (1.0 - 0.9 ** t_ad)
        inv_bc2 = 1.0 / math.sqrt(1.0 - 0.999 ** t_ad)
        mom_is_f32 = adam_m.dtype == torch.float32
        mom_sr_i = 1 if (adam_moment_sr and not mom_is_f32) else 0
        if preprepared_fp16 is not None:
            e_h, x_h, inv_b_t = preprepared_fp16
        else:
            e_h, x_h, inv_b_t = _cuda_prepare_fp16_gemm_inputs_gpu(
                e_l, x_in, B, x_scale_t if x_scale_t is not None else x_scale
            )
        inv_b_ptr = inv_b_t.reshape(())
        for r0 in range(0, O, chunk_o):
            r1 = min(O, r0 + chunk_o)
            oc = r1 - r0
            g_sum_h = (
                precomputed_g_sum_h.contiguous()
                if (precomputed_g_sum_h is not None and r0 == 0 and r1 == O)
                else torch.matmul(e_h[:, r0:r1].T, x_h).contiguous()
            )
            sw_c = seed_w if r0 == 0 else ((seed_w + r0 * 2654435761) & 0x7FFFFFFF)
            if use_triton:
                rs_arg = (
                    w_row_shift[r0:r1].contiguous().view(torch.int8)
                    if w_row_shift is not None
                    else luts["dummy_i8"]
                )
                grid_r = (oc,)
                if mom_is_f32:
                    m_c = adam_m[r0:r1]
                    v_c = adam_v[r0:r1]
                    if not is_fp8:
                        _triton_fused_adamw_grad_sr_ulp_f32mom_fp16_kernel[grid_r](
                            w_storage[r0:r1].view(torch.int16),
                            g_sum_h,
                            m_c,
                            v_c,
                            inv_b_ptr,
                            oc,
                            I,
                            sw_c,
                            int(w_ord_lims[0]),
                            int(w_ord_lims[1]),
                            step_sz,
                            inv_bc2,
                            float(adam_eps),
                            float(w_lim),
                            wd_eff,
                            use_fanin,
                            cap_f,
                            BLOCK_I=block_i_adam,
                            SINGLE_PASS=single_pass_adam,
                        )
                    else:
                        _triton_fused_adamw_grad_sr_ulp_f32mom_fp8_kernel[grid_r](
                            w_storage[r0:r1].view(torch.int8),
                            g_sum_h,
                            rs_arg,
                            m_c,
                            v_c,
                            inv_b_ptr,
                            oc,
                            I,
                            sw_c,
                            int(w_ord_lims[0]),
                            int(w_ord_lims[1]),
                            step_sz,
                            inv_bc2,
                            float(adam_eps),
                            float(w_scale),
                            wd_eff,
                            has_rs,
                            use_fanin,
                            cap_f,
                            BLOCK_I=block_i_adam,
                            SINGLE_PASS=single_pass_adam,
                        )
                else:
                    m_i16 = adam_m[r0:r1].view(torch.int16)
                    v_i16 = adam_v[r0:r1].view(torch.int16)
                    if not is_fp8:
                        _triton_fused_adamw_grad_sr_ulp_fp16_kernel[grid_r](
                            w_storage[r0:r1].view(torch.int16),
                            g_sum_h,
                            m_i16,
                            v_i16,
                            inv_b_ptr,
                            oc,
                            I,
                            sw_c,
                            int(w_ord_lims[0]),
                            int(w_ord_lims[1]),
                            step_sz,
                            inv_bc2,
                            float(adam_eps),
                            float(w_lim),
                            wd_eff,
                            use_fanin,
                            cap_f,
                            mom_sr_i,
                            BLOCK_I=block_i_adam,
                            SINGLE_PASS=single_pass_adam,
                        )
                    else:
                        _triton_fused_adamw_grad_sr_ulp_fp8_kernel[grid_r](
                            w_storage[r0:r1].view(torch.int8),
                            g_sum_h,
                            rs_arg,
                            m_i16,
                            v_i16,
                            inv_b_ptr,
                            oc,
                            I,
                            sw_c,
                            int(w_ord_lims[0]),
                            int(w_ord_lims[1]),
                            step_sz,
                            inv_bc2,
                            float(adam_eps),
                            float(w_scale),
                            wd_eff,
                            has_rs,
                            use_fanin,
                            cap_f,
                            mom_sr_i,
                            BLOCK_I=block_i_adam,
                            SINGLE_PASS=single_pass_adam,
                        )
            else:
                g_c = g_sum_h.float() * inv_b_ptr
                m_c = adam_m[r0:r1]
                v_c = adam_v[r0:r1]
                m_new = 0.9 * m_c.float() + 0.1 * g_c
                v_new = 0.999 * v_c.float() + 0.001 * (g_c * g_c)
                if mom_is_f32:
                    m_c.copy_(m_new)
                    v_c.copy_(v_new)
                    m_dec, v_dec = m_new, v_new
                elif mom_sr_i != 0:
                    m_q = round_f32_to_bf16_sr(m_new, sw_c ^ 0x9E3779B9)
                    v_q = round_f32_to_bf16_sr(v_new.clamp_min(0.0), sw_c ^ 0x5BD1E995)
                    m_c.copy_(m_q)
                    v_c.copy_(v_q)
                    m_dec, v_dec = m_q.float(), v_q.float()
                else:
                    m_q = m_new.to(torch.bfloat16)
                    v_q = v_new.to(torch.bfloat16)
                    m_c.copy_(m_q)
                    v_c.copy_(v_q)
                    m_dec, v_dec = m_q.float(), v_q.float()
                denom = v_dec.clamp_min(0.0).sqrt() * inv_bc2 + float(adam_eps)
                u_step = step_sz * (m_dec / denom)
                rs_c = (float(w_scale) * torch.exp2(w_row_shift[r0:r1].float())).unsqueeze(1) if w_row_shift is not None else float(w_scale)
                w_cur_c = w_storage[r0:r1].float() * rs_c if is_fp8 else w_storage[r0:r1].float()
                if cap_f > 0.0:
                    step_rms = u_step.square().mean(dim=1, keepdim=True).sqrt()
                    u_step = u_step * _compute_row_cap_alpha(step_rms, w_cur_c, I=I, step_cap=cap_f, w_rms_scaling=w_rms_scaling)
                w_tgt_c = w_cur_c + u_step - wd_eff * w_cur_c
                st_tgt_c = (w_tgt_c / rs_c) if is_fp8 else w_tgt_c
                w_new_c = _gpu_stateless_sr_quantize(
                    st_tgt_c, w_storage.dtype, int(w_ord_lims[0]), int(w_ord_lims[1]), sw_c, row_offset=0, w_lim=w_lim
                )
                w_storage[r0:r1].copy_(w_new_c)
        _run_bias(None, lr_b_val=float(lr) * 0.5, use_mean_override=True)
        return

    # Path 0: Channel-scaled GEMM + Fused float32 ch_scale SR-ULP (APOLLO / Sketch-Trust / Row-RMS-EMA)
    if ch_scale is not None and (not x_is_bit1_packed):
        sc_axis = int(ch_scale_axis)
        if preprepared_fp16 is not None:
            e_h, x_h, inv_b_t = preprepared_fp16
        else:
            e_h, x_h, inv_b_t = _cuda_prepare_fp16_gemm_inputs_gpu(
                e_l, x_in, B, x_scale_t if x_scale_t is not None else x_scale
            )
        ch_raw = ch_scale.to(device=dev, dtype=torch.float32).reshape(-1)
        if ch_raw.numel() == 1:
            ch_raw = ch_raw.expand(O if sc_axis == 0 else I)

        cached_g_sum_h: Tensor | None = (
            precomputed_g_sum_h.contiguous()
            if (precomputed_g_sum_h is not None and O == chunk_o)
            else None
        )
        if apollo_nl_prev is not None:
            ch_raw_c = ch_raw.contiguous()
            norm_blk_i = 1024 if I >= 512 else 256
            if O == chunk_o:
                if cached_g_sum_h is None:
                    cached_g_sum_h = torch.matmul(e_h.T, x_h).contiguous()
                if use_triton:
                    row_sq = torch.empty((O,), device=dev, dtype=torch.float32)
                    _triton_weighted_grad_sq_norm_kernel[(O,)](
                        cached_g_sum_h,
                        ch_raw_c,
                        row_sq,
                        O,
                        I,
                        0,
                        SC_AXIS=sc_axis,
                        BLOCK_I=norm_blk_i,
                    )
                    sg_norm = row_sq.sum().sqrt() * inv_b_t.reshape(())
                else:
                    g_sq_ch = cached_g_sum_h.float().square().sum(dim=(1 if sc_axis == 0 else 0))
                    sg_norm = (g_sq_ch * ch_raw.square()).sum().sqrt() * inv_b_t.reshape(())
            else:
                sg_sq = torch.zeros((), device=dev, dtype=torch.float32)
                for r0 in range(0, O, chunk_o):
                    r1 = min(O, r0 + chunk_o)
                    oc_n = r1 - r0
                    g_c_h = torch.matmul(e_h[:, r0:r1].T, x_h).contiguous()
                    if use_triton:
                        row_sq = torch.empty((oc_n,), device=dev, dtype=torch.float32)
                        _triton_weighted_grad_sq_norm_kernel[(oc_n,)](
                            g_c_h,
                            ch_raw_c,
                            row_sq,
                            oc_n,
                            I,
                            r0,
                            SC_AXIS=sc_axis,
                            BLOCK_I=norm_blk_i,
                        )
                        sg_sq = sg_sq + row_sq.sum()
                    elif sc_axis == 0:
                        sg_sq = sg_sq + (g_c_h.float().square().sum(dim=1) * ch_raw[r0:r1].square()).sum()
                    else:
                        sg_sq = sg_sq + (g_c_h.float().square().sum(dim=0) * ch_raw.square()).sum()
                    del g_c_h
                sg_norm = sg_sq.sqrt() * inv_b_t.reshape(())
            limiter_t = apollo_apply_fira_nl(
                sg_norm, apollo_nl_prev, nl_gamma=apollo_nl_gamma, disable_nl=False, dry_run=False
            )
            ch_f32 = (ch_raw * (float(apollo_post_mult) / limiter_t) * inv_b_t.reshape(())).contiguous()
        else:
            ch_f32 = (ch_raw * float(apollo_post_mult) * inv_b_t.reshape(())).contiguous()

        for r0 in range(0, O, chunk_o):
            r1 = min(O, r0 + chunk_o)
            oc = r1 - r0
            g_sum_h = (
                cached_g_sum_h
                if (cached_g_sum_h is not None and r0 == 0 and r1 == O)
                else torch.matmul(e_h[:, r0:r1].T, x_h).contiguous()
            )
            sw_c = seed_w if r0 == 0 else ((seed_w + r0 * 2654435761) & 0x7FFFFFFF)
            ch_arg = ch_f32[r0:r1].contiguous() if sc_axis == 0 else ch_f32
            if use_triton:
                grid_r = (oc,)
                if not is_fp8:
                    _triton_fused_ch_scale_grad_sr_ulp_fp16_kernel[grid_r](
                        w_storage[r0:r1].view(torch.int16),
                        g_sum_h,
                        ch_arg,
                        oc,
                        I,
                        sw_c,
                        int(w_ord_lims[0]),
                        int(w_ord_lims[1]),
                        sc_axis,
                        float(lr),
                        float(w_lim),
                        wd_eff,
                        use_fanin,
                        cap_f,
                        BLOCK_I=block_i,
                        SINGLE_PASS=single_pass_row,
                    )
                else:
                    rs_arg = (
                        w_row_shift[r0:r1].contiguous().view(torch.int8)
                        if w_row_shift is not None
                        else luts["dummy_i8"]
                    )
                    _triton_fused_ch_scale_grad_sr_ulp_fp8_kernel[grid_r](
                        w_storage[r0:r1].view(torch.int8),
                        g_sum_h,
                        rs_arg,
                        ch_arg,
                        oc,
                        I,
                        sw_c,
                        int(w_ord_lims[0]),
                        int(w_ord_lims[1]),
                        sc_axis,
                        float(lr),
                        float(w_scale),
                        wd_eff,
                        has_rs,
                        use_fanin,
                        cap_f,
                        BLOCK_I=block_i,
                        SINGLE_PASS=single_pass_row,
                    )
            else:
                g_scaled = g_sum_h.float() * (ch_arg.unsqueeze(1) if sc_axis == 0 else ch_arg.unsqueeze(0))
                rs_c = (float(w_scale) * torch.exp2(w_row_shift[r0:r1].float())).unsqueeze(1) if w_row_shift is not None else float(w_scale)
                w_cur_c = w_storage[r0:r1].float() * rs_c if is_fp8 else w_storage[r0:r1].float()
                u_step = float(lr) * g_scaled
                if cap_f > 0.0:
                    step_rms = u_step.square().mean(dim=1, keepdim=True).sqrt()
                    u_step = u_step * _compute_row_cap_alpha(step_rms, w_cur_c, I=I, step_cap=cap_f, w_rms_scaling=w_rms_scaling)
                w_tgt_c = w_cur_c + u_step - wd_eff * w_cur_c
                st_tgt_c = (w_tgt_c / rs_c) if is_fp8 else w_tgt_c
                w_new_c = _gpu_stateless_sr_quantize(
                    st_tgt_c, w_storage.dtype, int(w_ord_lims[0]), int(w_ord_lims[1]), sw_c, row_offset=0, w_lim=w_lim
                )
                w_storage[r0:r1].copy_(w_new_c)
        _run_bias(None, lr_b_val=float(lr) * 0.5, use_mean_override=True)
        return

    # Orthogonalized update mode (Newton-Schulz)
    if ortho_mode and (not x_is_bit1_packed):
        e_h_s, x_h_s, inv_b_t = _cuda_prepare_fp16_gemm_inputs_gpu(
            e_l, x_in, B, x_scale_t if x_scale_t is not None else x_scale
        )
        del inv_b_t
        g_sum_h = torch.matmul(e_h_s.T, x_h_s).contiguous()
        ortho_h = _cuda_newton_schulz_ortho(g_sum_h, ns_steps=ns_steps)
        aspect = 0.22 * math.sqrt(max(1.0, float(O) / max(float(I), 1.0))) * float(ortho_step_scale)
        eff_lr = float(lr) * aspect
        if step_cap is not None:
            w_max_eff = (
                float(w_max)
                if w_max is not None
                else ((float(w_scale) * float(w_lim)) if is_fp8 else float(w_lim))
            )
            eff_lr = min(eff_lr, float(step_cap) * w_max_eff * math.sqrt(float(max(O, I))))
        elif is_fp8 and w_row_shift is None:
            eff_lr = min(eff_lr, 0.12 * float(w_scale) * 448.0 * math.sqrt(float(max(O, I))))

        if use_triton and w_row_shift is None:
            grid_w = (triton.cdiv(I, 32), triton.cdiv(O, 32))
            if not is_fp8:
                _triton_ortho_fp16_sr_ulp_kernel[grid_w](
                    w_storage.view(torch.int16),
                    ortho_h,
                    O,
                    I,
                    seed_w,
                    int(w_ord_lims[0]),
                    int(w_ord_lims[1]),
                    eff_lr,
                    wd_eff,
                    float(w_lim),
                    BLOCK_O=32,
                    BLOCK_I=32,
                )
            else:
                _triton_ortho_fp8_sr_ulp_kernel[grid_w](
                    w_storage.view(torch.int8),
                    ortho_h,
                    O,
                    I,
                    seed_w,
                    int(w_ord_lims[0]),
                    int(w_ord_lims[1]),
                    eff_lr,
                    float(w_scale),
                    wd_eff,
                    BLOCK_O=32,
                    BLOCK_I=32,
                )
        elif use_triton and is_fp8 and w_row_shift is not None:
            _triton_fused_row_rms_grad_sr_ulp_fp8_kernel[(O,)](
                w_storage.view(torch.int8),
                ortho_h,
                w_row_shift.contiguous().view(torch.int8),
                luts["one_f32"],
                O,
                I,
                seed_w,
                int(w_ord_lims[0]),
                int(w_ord_lims[1]),
                0,
                eff_lr,
                float(w_scale),
                wd_eff,
                float(rms_div),
                1,
                use_fanin,
                0.0,
                BLOCK_I=block_i,
                SINGLE_PASS=single_pass_row,
            )
        else:
            rs_c = (float(w_scale) * torch.exp2(w_row_shift.float())).unsqueeze(1) if w_row_shift is not None else float(w_scale)
            w_cur = w_storage.float() * rs_c if is_fp8 else w_storage.float()
            w_tgt = w_cur + eff_lr * ortho_h.float() - wd_eff * w_cur
            st_tgt = (w_tgt / rs_c) if is_fp8 else w_tgt
            w_new = _gpu_stateless_sr_quantize(
                st_tgt, w_storage.dtype, int(w_ord_lims[0]), int(w_ord_lims[1]), seed_w, row_offset=0, w_lim=w_lim
            )
            w_storage.copy_(w_new)

        if b_storage is not None:
            bm_h = b_grad_override.to(torch.float16) if b_grad_override is not None else e_l.float().mean(dim=0).to(torch.float16)
            b_step_h = (
                bm_h * torch.rsqrt(bm_h.float().square().mean() + 1e-4).to(torch.float16) * 0.15
            ).unsqueeze(0).contiguous()
            _launch_bias_sr_ulp_cuda(
                b_storage,
                b_step_h,
                b_sz_eff=1,
                O=O,
                seed_b=seed_b,
                b_ord_lims=b_ord_lims,
                lr_inv_b_bias=float(lr) * float(ortho_step_scale),
                b_lim=b_lim,
                b_scale=b_scale,
                is_fp8=is_fp8,
                use_triton=use_triton,
            )
        return

    # Path 1: Fast cuBLAS GEMM (<= 32 MB chunks) + Exact Row-Parallel Row-RMS / Step-Cap / Row-E8M0 SR-ULP
    if (not x_is_bit1_packed) and (row_rms_norm or cap_f > 0.0 or w_row_shift is not None or B >= 256):
        use_rms = 1 if row_rms_norm else 0
        if preprepared_fp16 is not None:
            e_h, x_h, inv_b_t = preprepared_fp16
        else:
            e_h, x_h, inv_b_t = _cuda_prepare_fp16_gemm_inputs_gpu(
                e_l, x_in, B, x_scale_t if x_scale_t is not None else x_scale
            )
        inv_b_ptr = inv_b_t.reshape(())
        for r0 in range(0, O, chunk_o):
            r1 = min(O, r0 + chunk_o)
            oc = r1 - r0
            g_sum_h = (
                precomputed_g_sum_h.contiguous()
                if (precomputed_g_sum_h is not None and r0 == 0 and r1 == O)
                else torch.matmul(e_h[:, r0:r1].T, x_h).contiguous()
            )
            sw_c = seed_w if r0 == 0 else ((seed_w + r0 * 2654435761) & 0x7FFFFFFF)
            if use_triton:
                grid_r = (oc,)
                if not is_fp8:
                    _triton_fused_row_rms_grad_sr_ulp_fp16_kernel[grid_r](
                        w_storage[r0:r1].view(torch.int16),
                        g_sum_h,
                        inv_b_ptr,
                        oc,
                        I,
                        sw_c,
                        int(w_ord_lims[0]),
                        int(w_ord_lims[1]),
                        use_rms,
                        float(lr),
                        float(w_lim),
                        wd_eff,
                        float(rms_div),
                        use_fanin,
                        cap_f,
                        BLOCK_I=block_i,
                        SINGLE_PASS=single_pass_row,
                    )
                else:
                    rs_arg = (
                        w_row_shift[r0:r1].contiguous().view(torch.int8)
                        if w_row_shift is not None
                        else luts["dummy_i8"]
                    )
                    _triton_fused_row_rms_grad_sr_ulp_fp8_kernel[grid_r](
                        w_storage[r0:r1].view(torch.int8),
                        g_sum_h,
                        rs_arg,
                        inv_b_ptr,
                        oc,
                        I,
                        sw_c,
                        int(w_ord_lims[0]),
                        int(w_ord_lims[1]),
                        use_rms,
                        float(lr),
                        float(w_scale),
                        wd_eff,
                        float(rms_div),
                        has_rs,
                        use_fanin,
                        cap_f,
                        BLOCK_I=block_i,
                        SINGLE_PASS=single_pass_row,
                    )
            else:
                g32 = g_sum_h.float() * inv_b_ptr
                rs_c = (float(w_scale) * torch.exp2(w_row_shift[r0:r1].float())).unsqueeze(1) if w_row_shift is not None else float(w_scale)
                w_cur_c = w_storage[r0:r1].float() * rs_c if is_fp8 else w_storage[r0:r1].float()
                fanin_mode = (use_fanin != 0) and (I > 1024)
                s_i = 1.0 / math.sqrt(max(float(I), 1.0))
                lo_w = 0.35 * s_i if fanin_mode else 0.03
                hi_w = 2.5 * s_i if fanin_mode else max(2.5 * s_i, 0.05)
                w_rms_c = w_cur_c.square().mean(dim=1, keepdim=True).sqrt().clamp(lo_w, hi_w)
                lr_eff_row: Tensor | float = float(lr)
                if use_rms != 0:
                    g_rms_c = g32.square().mean(dim=1, keepdim=True).sqrt()
                    target_r = w_rms_c / float(rms_div)
                    floor_r = target_r * (1.0 / 5.5)
                    lr_eff_row = float(lr) * (target_r * torch.rsqrt(g_rms_c.square() + floor_r * floor_r + 1e-12))
                    if cap_f > 0.0:
                        step_rms_c = lr_eff_row * g_rms_c
                        max_rms_c = cap_f * w_rms_c
                        lr_eff_row = torch.where(
                            step_rms_c > max_rms_c,
                            lr_eff_row * (max_rms_c / step_rms_c.clamp_min(1e-12)),
                            lr_eff_row,
                        )
                elif cap_f > 0.0:
                    g_rms_c = g32.square().mean(dim=1, keepdim=True).sqrt()
                    step_rms_c = float(lr) * g_rms_c
                    max_rms_c = cap_f * w_rms_c
                    lr_eff_row = torch.where(
                        step_rms_c > max_rms_c,
                        float(lr) * (max_rms_c / step_rms_c.clamp_min(1e-12)),
                        float(lr),
                    )
                w_tgt_c = w_cur_c + lr_eff_row * g32 - wd_eff * w_cur_c
                st_tgt_c = (w_tgt_c / rs_c) if is_fp8 else w_tgt_c
                w_new_c = _gpu_stateless_sr_quantize(
                    st_tgt_c, w_storage.dtype, int(w_ord_lims[0]), int(w_ord_lims[1]), sw_c, row_offset=0, w_lim=w_lim
                )
                w_storage[r0:r1].copy_(w_new_c)

        _run_bias(e_l.to(torch.float16).contiguous(), lr_b_val=float(lr) * (0.5 if row_rms_norm else 1.0))
        return

    # Path 2: Zero-Grad 2D Tiled Outer-Product + PCG32 + SR-ULP (strictly 0 B (O, I) grad allocation)
    x_is_fp8 = (not x_is_bit1_packed) and (x_in.element_size() == 1)
    if x_is_fp8 and use_triton and is_fp8:
        sc_eff = float(x_scale_t.item()) if x_scale_t is not None else float(getattr(x_in, "_ap_scale", x_scale))
        e_h = e_l.to(torch.float16).contiguous()
        x_h = x_in.contiguous()
        lr_inv_b = (float(lr) * sc_eff) / max(float(B), 1.0)
        grid_w = (triton.cdiv(I, 32), triton.cdiv(O, 32))
        _triton_fused_fp8_sr_ulp_fp8act_kernel[grid_w](
            w_storage.view(torch.int8),
            e_h,
            x_h.view(torch.int8),
            B,
            O,
            I,
            seed_w,
            int(w_ord_lims[0]),
            int(w_ord_lims[1]),
            lr_inv_b,
            float(w_scale),
            wd_eff,
            BLOCK_O=32,
            BLOCK_I=32,
            BLOCK_B=32,
        )
        _run_bias(e_h, lr_b_val=float(lr))
        return

    x_raw = cuda_unpack_activations_bit1(x_in, I, torch.float16).contiguous() if x_is_bit1_packed else x_in
    e_h, x_h, inv_b_t = _cuda_prepare_fp16_gemm_inputs_gpu(
        e_l, x_raw, B, x_scale_t if x_scale_t is not None else x_scale
    )
    lr_inv_b = float(lr) * float(inv_b_t.item())

    if use_triton:
        block_o, block_i, block_b = 32, 32, 32
        grid_w = (triton.cdiv(I, block_i), triton.cdiv(O, block_o))
        if not is_fp8:
            _triton_fused_fp16_sr_ulp_kernel[grid_w](
                w_storage.view(torch.int16),
                e_h,
                x_h,
                B,
                O,
                I,
                seed_w,
                int(w_ord_lims[0]),
                int(w_ord_lims[1]),
                lr_inv_b,
                float(w_lim),
                wd_eff,
                BLOCK_O=block_o,
                BLOCK_I=block_i,
                BLOCK_B=block_b,
            )
        else:
            _triton_fused_fp8_sr_ulp_kernel[grid_w](
                w_storage.view(torch.int8),
                e_h,
                x_h,
                B,
                O,
                I,
                seed_w,
                int(w_ord_lims[0]),
                int(w_ord_lims[1]),
                lr_inv_b,
                float(w_scale),
                wd_eff,
                BLOCK_O=block_o,
                BLOCK_I=block_i,
                BLOCK_B=block_b,
            )
        _run_bias(e_l.to(torch.float16).contiguous(), lr_b_val=float(lr))
        return

    # Fallback to CUDA C++ 64x64 inline extension
    ext = get_cuda_ext()
    if not is_fp8:
        ext.launch_cuda_fp16_sr_ulp(  # type: ignore[attr-defined]
            w_storage.view(torch.int16),
            e_h,
            x_h,
            B,
            O,
            I,
            seed_w,
            int(w_ord_lims[0]),
            int(w_ord_lims[1]),
            lr_inv_b,
            float(w_lim),
            wd_eff,
        )
    else:
        ext.launch_cuda_fp8_sr_ulp(  # type: ignore[attr-defined]
            w_storage.view(torch.int8),
            e_h,
            x_h,
            luts["ord_lut_f32"],
            B,
            O,
            I,
            seed_w,
            int(w_ord_lims[0]),
            int(w_ord_lims[1]),
            lr_inv_b,
            float(w_scale),
            wd_eff,
        )
    _run_bias(e_l.to(torch.float16).contiguous(), lr_b_val=float(lr))


def cuda_triton_fused_adamw_dense_rows(
    w_storage: Tensor,
    active_rows: Tensor,
    g_active_rows: Tensor,
    adam_m: Tensor,
    adam_v: Tensor,
    *,
    adam_step: int,
    lr: float,
    weight_decay: float,
    w_scale: float,
    w_lim: float,
    w_ord_lims: tuple[int, int],
    seed_step: int,
    adam_eps: float = 1e-6,
    w_row_shift: Tensor | None = None,
    step_cap: float | None = None,
    w_rms_scaling: str = "fan_in",
    adam_moment_sr: bool = False,
    prefer_triton: bool = True,
) -> bool:
    """Apply chunked dense BF16/BF16-SR/FP32-moment AdamW + SR-ULP across ALL rows on CUDA."""
    from ..apollo_core import round_f32_to_bf16_sr

    if (
        w_storage.element_size() not in (1, 2)
        or adam_m.dtype not in (torch.bfloat16, torch.float32)
        or adam_v.dtype != adam_m.dtype
    ):
        return False

    dev = w_storage.device
    luts = get_cuda_luts(dev)
    O, I = int(w_storage.shape[0]), int(w_storage.shape[1])
    is_fp8 = w_storage.element_size() == 1
    if w_ord_lims is None:
        w_ord_lims = (-127, 126) if is_fp8 else (-31744, 31743)
    mom_is_f32 = adam_m.dtype == torch.float32
    mom_sr_i = 1 if (adam_moment_sr and not mom_is_f32) else 0
    t_ad = max(int(adam_step), 1)
    step_sz = float(lr) / (1.0 - 0.9 ** t_ad)
    inv_bc2 = 1.0 / math.sqrt(1.0 - 0.999 ** t_ad)
    eps_eff = float(adam_eps) * inv_bc2
    wd_eff = float(lr) * float(weight_decay)
    cap_f = float(step_cap) if (step_cap is not None and float(step_cap) > 0.0) else 0.0
    use_fanin = 1 if w_rms_scaling == "fan_in" else 0
    use_triton = bool(prefer_triton and is_triton_available())
    block_i_adam, single_pass_adam = _row_kernel_cfg(I, 2048)
    scatter_blk_i = 1024 if I >= 512 else 256

    act_idx = active_rows.long().contiguous()
    g_act_h = g_active_rows.to(dtype=torch.float16).contiguous()
    u_cnt = int(act_idx.numel())
    chunk_o = min(8192, max(64, O))
    has_rs = 1 if w_row_shift is not None else 0
    inv_b_one = luts["one_f32"][0]

    for r0 in range(0, O, chunk_o):
        r1 = min(O, r0 + chunk_o)
        oc = r1 - r0
        if use_triton:
            g_chunk = torch.zeros((oc, I), device=dev, dtype=torch.float16)
            if u_cnt > 0:
                _triton_scatter_chunk_rows_kernel[(u_cnt,)](
                    act_idx,
                    g_act_h,
                    g_chunk,
                    u_cnt,
                    I,
                    r0,
                    oc,
                    BLOCK_I=scatter_blk_i,
                )
        else:
            g_buf = torch.zeros((oc + 1, I), device=dev, dtype=torch.float16)
            if u_cnt > 0:
                rel = act_idx - r0
                dst = torch.where((rel >= 0) & (rel < oc), rel, oc)
                g_buf.index_add_(0, dst, g_act_h)
            g_chunk = g_buf[:oc]
        sw_c = int(seed_step) & 0x7FFFFFFF if r0 == 0 else ((int(seed_step) + r0 * 2654435761) & 0x7FFFFFFF)
        if use_triton:
            grid_r = (oc,)
            rs_arg = (
                w_row_shift[r0:r1].contiguous().view(torch.int8)
                if w_row_shift is not None
                else luts["dummy_i8"]
            )
            if mom_is_f32:
                m_c = adam_m[r0:r1]
                v_c = adam_v[r0:r1]
                if not is_fp8:
                    _triton_fused_adamw_grad_sr_ulp_f32mom_fp16_kernel[grid_r](
                        w_storage[r0:r1].view(torch.int16),
                        g_chunk,
                        m_c,
                        v_c,
                        inv_b_one,
                        oc,
                        I,
                        sw_c,
                        int(w_ord_lims[0]),
                        int(w_ord_lims[1]),
                        step_sz,
                        inv_bc2,
                        eps_eff,
                        float(w_lim),
                        wd_eff,
                        use_fanin,
                        cap_f,
                        BLOCK_I=block_i_adam,
                        SINGLE_PASS=single_pass_adam,
                    )
                else:
                    _triton_fused_adamw_grad_sr_ulp_f32mom_fp8_kernel[grid_r](
                        w_storage[r0:r1].view(torch.int8),
                        g_chunk,
                        rs_arg,
                        m_c,
                        v_c,
                        inv_b_one,
                        oc,
                        I,
                        sw_c,
                        int(w_ord_lims[0]),
                        int(w_ord_lims[1]),
                        step_sz,
                        inv_bc2,
                        eps_eff,
                        float(w_scale),
                        wd_eff,
                        has_rs,
                        use_fanin,
                        cap_f,
                        BLOCK_I=block_i_adam,
                        SINGLE_PASS=single_pass_adam,
                    )
            else:
                m_i16 = adam_m[r0:r1].view(torch.int16)
                v_i16 = adam_v[r0:r1].view(torch.int16)
                if not is_fp8:
                    _triton_fused_adamw_grad_sr_ulp_fp16_kernel[grid_r](
                        w_storage[r0:r1].view(torch.int16),
                        g_chunk,
                        m_i16,
                        v_i16,
                        inv_b_one,
                        oc,
                        I,
                        sw_c,
                        int(w_ord_lims[0]),
                        int(w_ord_lims[1]),
                        step_sz,
                        inv_bc2,
                        eps_eff,
                        float(w_lim),
                        wd_eff,
                        use_fanin,
                        cap_f,
                        mom_sr_i,
                        BLOCK_I=block_i_adam,
                        SINGLE_PASS=single_pass_adam,
                    )
                else:
                    _triton_fused_adamw_grad_sr_ulp_fp8_kernel[grid_r](
                        w_storage[r0:r1].view(torch.int8),
                        g_chunk,
                        rs_arg,
                        m_i16,
                        v_i16,
                        inv_b_one,
                        oc,
                        I,
                        sw_c,
                        int(w_ord_lims[0]),
                        int(w_ord_lims[1]),
                        step_sz,
                        inv_bc2,
                        eps_eff,
                        float(w_scale),
                        wd_eff,
                        has_rs,
                        use_fanin,
                        cap_f,
                        mom_sr_i,
                        BLOCK_I=block_i_adam,
                        SINGLE_PASS=single_pass_adam,
                    )
        else:
            g_c = g_chunk.float()
            m_c = adam_m[r0:r1]
            v_c = adam_v[r0:r1]
            m_new = 0.9 * m_c.float() + 0.1 * g_c
            v_new = 0.999 * v_c.float() + 0.001 * (g_c * g_c)
            if mom_is_f32:
                m_c.copy_(m_new)
                v_c.copy_(v_new)
                m_dec, v_dec = m_new, v_new
            elif mom_sr_i != 0:
                m_q = round_f32_to_bf16_sr(m_new, sw_c ^ 0x9E3779B9)
                v_q = round_f32_to_bf16_sr(v_new.clamp_min(0.0), sw_c ^ 0x5BD1E995)
                m_c.copy_(m_q)
                v_c.copy_(v_q)
                m_dec, v_dec = m_q.float(), v_q.float()
            else:
                m_q = m_new.to(torch.bfloat16)
                v_q = v_new.to(torch.bfloat16)
                m_c.copy_(m_q)
                v_c.copy_(v_q)
                m_dec, v_dec = m_q.float(), v_q.float()
            denom = v_dec.clamp_min(0.0).sqrt() * inv_bc2 + eps_eff
            u_step = step_sz * (m_dec / denom)
            rs_c = (float(w_scale) * torch.exp2(w_row_shift[r0:r1].float())).unsqueeze(1) if w_row_shift is not None else float(w_scale)
            w_cur_c = w_storage[r0:r1].float() * rs_c if is_fp8 else w_storage[r0:r1].float()
            if cap_f > 0.0:
                step_rms = u_step.square().mean(dim=1, keepdim=True).sqrt()
                u_step = u_step * _compute_row_cap_alpha(step_rms, w_cur_c, I=I, step_cap=cap_f, w_rms_scaling=w_rms_scaling)
            w_tgt_c = w_cur_c + u_step - wd_eff * w_cur_c
            st_tgt_c = (w_tgt_c / rs_c) if is_fp8 else w_tgt_c
            w_new_c = _gpu_stateless_sr_quantize(
                st_tgt_c, w_storage.dtype, int(w_ord_lims[0]), int(w_ord_lims[1]), sw_c, row_offset=0, w_lim=w_lim
            )
            w_storage[r0:r1].copy_(w_new_c)
    return True
