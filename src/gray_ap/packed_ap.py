"""Bit-packed (uint8 / uint16 / uint32) pure-boolean-flip Akiho Propagation optimizer."""

from __future__ import annotations

import math
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .bool_ap import (
    DEFAULT_REDUNDANT_WEIGHTS,
    _make_device_generator,
    _resolve_bit_weights,
    encode_bool_bits,
)

DEFAULT_REDUNDANT_WEIGHTS_16: tuple[int, ...] = (
    8, 8, 4, 4, 4, 4, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1
)
DEFAULT_REDUNDANT_WEIGHTS_32: tuple[int, ...] = (
    8, 8, 8, 8,
    4, 4, 4, 4, 4, 4,
    2, 2, 2, 2, 2, 2, 2, 2,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
)

PACK_DTYPE_INFO: dict[torch.dtype, dict[str, object]] = {
    torch.uint8: {"word_bits": 8, "signed_dtype": torch.int8, "bytes_per_word": 1},
    torch.uint16: {"word_bits": 16, "signed_dtype": torch.int16, "bytes_per_word": 2},
    torch.uint32: {"word_bits": 32, "signed_dtype": torch.int32, "bytes_per_word": 4},
}

_STR_TO_PACK_DTYPE: dict[str, torch.dtype] = {
    "uint8": torch.uint8,
    "torch.uint8": torch.uint8,
    "u8": torch.uint8,
    "uint16": torch.uint16,
    "torch.uint16": torch.uint16,
    "u16": torch.uint16,
    "uint32": torch.uint32,
    "torch.uint32": torch.uint32,
    "u32": torch.uint32,
}

_IS_LITTLE_ENDIAN = sys.byteorder == "little"


def _normalize_pack_dtype(pack_dtype: torch.dtype | str) -> torch.dtype:
    if isinstance(pack_dtype, str):
        dt = _STR_TO_PACK_DTYPE.get(pack_dtype.strip().lower())
        if dt is None:
            raise ValueError(
                f"pack_dtype must be uint8, uint16, or uint32, got {pack_dtype!r}"
            )
        return dt
    if pack_dtype not in PACK_DTYPE_INFO:
        raise ValueError(
            f"pack_dtype must be torch.uint8, torch.uint16, or torch.uint32, got {pack_dtype!r}"
        )
    return pack_dtype


def resolve_pack_dtype(
    pack_dtype: torch.dtype | str | None,
    n_bits: int | None,
) -> tuple[torch.dtype, int]:
    """Validate and resolve ``(pack_dtype, n_bits)`` pair."""
    if pack_dtype is None:
        if n_bits is None:
            return torch.uint8, 8
        if n_bits <= 8:
            return torch.uint8, int(n_bits)
        if n_bits <= 16:
            return torch.uint16, int(n_bits)
        if n_bits <= 32:
            return torch.uint32, int(n_bits)
        raise ValueError(f"n_bits must be <= 32 for bit-packed storage, got {n_bits}")

    dt = _normalize_pack_dtype(pack_dtype)
    word_bits = int(PACK_DTYPE_INFO[dt]["word_bits"])
    resolved_bits = word_bits if n_bits is None else int(n_bits)
    if not (1 <= resolved_bits <= word_bits):
        raise ValueError(
            f"n_bits ({resolved_bits}) must be in [1, {word_bits}] for pack_dtype={dt}"
        )
    return dt, resolved_bits


def _resolve_packed_redundant_weights(
    bit_weights: tuple[int, ...] | list[int] | None,
    n_bits: int,
) -> tuple[int, ...]:
    if bit_weights is not None:
        return _resolve_bit_weights(bit_weights, n_bits=n_bits)
    if n_bits == 8:
        return DEFAULT_REDUNDANT_WEIGHTS
    if n_bits == 16:
        return DEFAULT_REDUNDANT_WEIGHTS_16
    if n_bits == 32:
        return DEFAULT_REDUNDANT_WEIGHTS_32
    raise ValueError(
        f"bit_weights must be provided explicitly for redundant encoding when n_bits={n_bits} "
        "(built-in defaults exist for n_bits in (8, 16, 32))"
    )


def _split_u32_to_u16(packed: Tensor) -> tuple[Tensor, Tensor]:
    """Split contiguous or non-contiguous ``uint32`` tensor into ``(lo16, hi16)`` uint16 views."""
    halves = packed.contiguous().view(torch.uint16).reshape(*packed.shape, 2)
    if _IS_LITTLE_ENDIAN:
        return halves[..., 0], halves[..., 1]
    return halves[..., 1], halves[..., 0]


def _int32_to_signed_word(val: Tensor, pack_dtype: torch.dtype) -> Tensor:
    """Truncate low ``word_bits`` of non-negative/signed int32 into the container's signed view."""
    if pack_dtype == torch.uint8:
        return (val & 0xFF).to(torch.uint8).view(torch.int8)
    if pack_dtype == torch.uint16:
        return (val & 0xFFFF).to(torch.uint16).view(torch.int16)
    return val if val.dtype == torch.int32 else val.to(torch.int32)


def _signed_word_to_uint16_halves(signed: Tensor, pack_dtype: torch.dtype) -> Tensor:
    """Return byte-packed view as ``uint16`` tensor (or ``uint8`` for 8-bit) without copies."""
    assert pack_dtype == torch.uint32
    u32 = signed.view(torch.uint32)
    return u32.contiguous().view(torch.uint16).reshape(*signed.shape, 2)


# Shared per-device static LUTs keyed by device (and encoded specs when needed).
_STATIC_LUT_CACHE: dict[tuple[object, ...], Tensor] = {}


def _get_popcount_lut_float(bits: int, out_dtype: torch.dtype, device: torch.device) -> Tensor:
    key = ("popcount_float", bits, str(out_dtype), str(device))
    t = _STATIC_LUT_CACHE.get(key)
    if t is None:
        size = 1 << bits
        vals = [i.bit_count() for i in range(size)]
        t = torch.tensor(vals, device=device, dtype=out_dtype)
        _STATIC_LUT_CACHE[key] = t
    return t


def _get_popcount_lut_i64(bits: int, device: torch.device) -> Tensor:
    key = ("popcount_i64", bits, str(device))
    t = _STATIC_LUT_CACHE.get(key)
    if t is None:
        size = 1 << bits
        vals = [i.bit_count() for i in range(size)]
        t = torch.tensor(vals, device=device, dtype=torch.int64)
        _STATIC_LUT_CACHE[key] = t
    return t


def _get_gray2bin_lut(bits: int, dtype: torch.dtype, device: torch.device) -> Tensor:
    key = ("gray2bin", bits, str(dtype), str(device))
    t = _STATIC_LUT_CACHE.get(key)
    if t is None:
        size = 1 << bits
        vals = []
        for g in range(size):
            b = g
            shift = 1
            while shift < bits:
                b ^= b >> shift
                shift <<= 1
            vals.append(b)
        if dtype == torch.int8:
            # Map unsigned 0..255 bit pattern directly into signed int8 bit pattern
            t = torch.tensor(vals, device=device, dtype=torch.uint8).view(torch.int8)
        elif dtype == torch.int16:
            t = torch.tensor(vals, device=device, dtype=torch.uint16).view(torch.int16)
        else:
            t = torch.tensor(vals, device=device, dtype=dtype)
        _STATIC_LUT_CACHE[key] = t
    return t


def _popcount_packed_int64(packed: Tensor) -> Tensor:
    """Count 1-bits per element in a packed uint8/uint16/uint32 tensor, returning int64."""
    dt = packed.dtype
    if dt == torch.uint8:
        lut = _get_popcount_lut_i64(8, packed.device)
        return lut[packed.to(torch.int32)]
    if dt == torch.uint16:
        lut = _get_popcount_lut_i64(16, packed.device)
        return lut[packed.to(torch.int64)]
    if dt == torch.uint32:
        lut = _get_popcount_lut_i64(16, packed.device)
        lo, hi = _split_u32_to_u16(packed)
        return lut[lo.to(torch.int64)] + lut[hi.to(torch.int64)]
    raise TypeError(f"Expected packed uint8/uint16/uint32, got {dt}")


def _build_decode_luts_for_spec(
    pack_dtype: torch.dtype,
    n_bits: int,
    encoding: str,
    bit_weights: tuple[int, ...] | None,
    device: torch.device,
    out_dtype: torch.dtype = torch.float32,
) -> dict[str, Tensor]:
    """Build all device-resident lookup tables for one optimizer / codec configuration."""
    luts: dict[str, Tensor] = {}
    float_lut_dtype = (
        out_dtype
        if out_dtype in (torch.float32, torch.float16, torch.bfloat16)
        else torch.float32
    )

    if encoding == "popcount":
        if pack_dtype == torch.uint8:
            pop8 = _get_popcount_lut_float(8, float_lut_dtype, device)
            luts["decode_float"] = 2.0 * pop8 - float(n_bits)
        elif pack_dtype == torch.uint16:
            pop16 = _get_popcount_lut_float(16, float_lut_dtype, device)
            luts["decode_float"] = 2.0 * pop16 - float(n_bits)
        else:  # uint32
            luts["pop16_float"] = _get_popcount_lut_float(16, float_lut_dtype, device)

    elif encoding == "redundant":
        assert bit_weights is not None
        half_w = sum(bit_weights) // 2
        if pack_dtype in (torch.uint8, torch.uint16):
            w_bits = 8 if pack_dtype == torch.uint8 else 16
            size = 1 << w_bits
            q_vals = [0] * size
            # bit k corresponds to integer bit position shift = n_bits - 1 - k
            for idx in range(size):
                s = 0
                for k, cw in enumerate(bit_weights):
                    shift = n_bits - 1 - k
                    if (idx >> shift) & 1:
                        s += cw
                q_vals[idx] = s - half_w
            luts["decode_float"] = torch.tensor(q_vals, device=device, dtype=float_lut_dtype)
            luts["decode_i64"] = torch.tensor(q_vals, device=device, dtype=torch.int64)
        else:  # uint32 -> two 16-bit LUTs (lo16 with -half_w folded in, hi16)
            size = 1 << 16
            lo_shifts = [(n_bits - 1 - k, cw) for k, cw in enumerate(bit_weights) if (n_bits - 1 - k) < 16]
            hi_shifts = [(n_bits - 1 - k - 16, cw) for k, cw in enumerate(bit_weights) if (n_bits - 1 - k) >= 16]
            lo_vals = [-half_w] * size
            for idx in range(size):
                s = -half_w
                for sh, cw in lo_shifts:
                    if (idx >> sh) & 1:
                        s += cw
                lo_vals[idx] = s
            hi_vals = [0] * size
            if hi_shifts:
                for idx in range(size):
                    s = 0
                    for sh, cw in hi_shifts:
                        if (idx >> sh) & 1:
                            s += cw
                    hi_vals[idx] = s
            luts["decode_lo_float"] = torch.tensor(lo_vals, device=device, dtype=float_lut_dtype)
            luts["decode_hi_float"] = torch.tensor(hi_vals, device=device, dtype=float_lut_dtype)
            luts["decode_lo_i64"] = torch.tensor(lo_vals, device=device, dtype=torch.int64)
            luts["decode_hi_i64"] = torch.tensor(hi_vals, device=device, dtype=torch.int64)

    elif encoding == "gray":
        offset = 1 << (n_bits - 1)
        if pack_dtype == torch.uint8:
            g2b = _get_gray2bin_lut(8, torch.int64, device)
            mask = (1 << n_bits) - 1
            luts["decode_i64"] = (g2b & mask) - offset
            luts["decode_float"] = luts["decode_i64"].to(float_lut_dtype)
            luts["g2b_signed"] = _get_gray2bin_lut(8, torch.int8, device)
        elif pack_dtype == torch.uint16:
            g2b = _get_gray2bin_lut(16, torch.int64, device)
            mask = (1 << n_bits) - 1
            luts["decode_i64"] = (g2b & mask) - offset
            luts["decode_float"] = luts["decode_i64"].to(float_lut_dtype)
            luts["g2b_signed"] = _get_gray2bin_lut(16, torch.int16, device)
        else:  # uint32
            luts["g2b16_i32"] = _get_gray2bin_lut(16, torch.int32, device)
            luts["g2b16_i64"] = _get_gray2bin_lut(16, torch.int64, device)

    return luts


def pack_bool_bits(bits: Tensor, pack_dtype: torch.dtype | str | None = None) -> Tensor:
    """Pack a trailing-bit ``torch.bool`` tensor ``(..., n_bits)`` into ``uint8/uint16/uint32``."""
    if bits.dtype != torch.bool:
        raise TypeError(f"bits must have dtype torch.bool, got {bits.dtype}")
    if bits.ndim < 1:
        raise ValueError(f"bits must have at least 1 dimension, got shape {tuple(bits.shape)}")
    n_bits = int(bits.shape[-1])
    dt, _ = resolve_pack_dtype(pack_dtype, n_bits)

    shifts = torch.arange(n_bits - 1, -1, -1, device=bits.device, dtype=torch.int64)
    packed_i64 = (bits.to(torch.int64) << shifts).sum(dim=-1)
    if dt == torch.uint32:
        # Preserve exact 32-bit unsigned bit pattern cleanly even when bit 31 is set
        return packed_i64.to(torch.int32).view(torch.uint32)
    return packed_i64.to(dt)


def unpack_bool_bits(packed: Tensor, n_bits: int) -> Tensor:
    """Unpack ``uint8/uint16/uint32`` packed weights into ``torch.bool`` shape ``(..., n_bits)``."""
    if packed.dtype not in PACK_DTYPE_INFO:
        raise TypeError(
            f"packed must have dtype uint8, uint16, or uint32, got {packed.dtype}"
        )
    word_bits = int(PACK_DTYPE_INFO[packed.dtype]["word_bits"])
    if not (1 <= n_bits <= word_bits):
        raise ValueError(
            f"n_bits must be in [1, {word_bits}] for {packed.dtype}, got {n_bits}"
        )
    shifts = torch.arange(n_bits - 1, -1, -1, device=packed.device, dtype=torch.int64)
    val = packed.to(torch.int64)
    return ((val.unsqueeze(-1) >> shifts) & 1).to(torch.bool)


def encode_packed_bits(
    w: Tensor,
    scale: float,
    n_bits: int | None = None,
    encoding: str = "popcount",
    pack_dtype: torch.dtype | str | None = None,
    bit_weights: tuple[int, ...] | None = None,
) -> Tensor:
    """Quantize continuous weights directly into packed ``uint8/uint16/uint32`` words."""
    if encoding not in ("gray", "binary", "popcount", "redundant"):
        raise ValueError(
            f"encoding must be 'gray', 'binary', 'popcount', or 'redundant', got {encoding!r}"
        )
    if scale <= 0.0:
        raise ValueError(f"scale must be > 0, got {scale}")

    if encoding == "redundant" and bit_weights is not None and n_bits is None:
        n_bits = len(bit_weights)
    dt, resolved_bits = resolve_pack_dtype(pack_dtype, n_bits)

    resolved_w: tuple[int, ...] | None = None
    if encoding == "redundant":
        resolved_w = _resolve_packed_redundant_weights(bit_weights, n_bits=resolved_bits)

    if encoding == "popcount":
        work_dtype = torch.float32 if w.device.type == "mps" else torch.float64
        c = (
            torch.round((w.to(work_dtype) / float(scale) + float(resolved_bits)) * 0.5)
            .clamp(0.0, float(resolved_bits))
            .to(torch.int64)
        )
        # slots < c in MSB-first layout corresponds to top c bits set in an n_bits integer
        ones = torch.ones_like(c)
        all_ones = (ones << resolved_bits) - 1
        code = all_ones ^ ((ones << (resolved_bits - c)) - 1)
    elif encoding == "redundant":
        assert resolved_w is not None
        total_w = sum(resolved_w)
        half_w = total_w // 2
        work_dtype = torch.float32 if w.device.type == "mps" else torch.float64
        u = (
            torch.round(w.to(work_dtype) / float(scale) + float(half_w))
            .clamp(0.0, float(total_w))
            .to(torch.int64)
        )
        rem = u.clone()
        code = torch.zeros(w.shape, device=w.device, dtype=torch.int64)
        for k in sorted(range(len(resolved_w)), key=lambda i: (-resolved_w[i], i)):
            cw = resolved_w[k]
            take = rem >= cw
            shift = resolved_bits - 1 - k
            code = code | (take.to(torch.int64) << shift)
            rem = rem - take.to(torch.int64) * cw
    else:
        if w.device.type == "mps" and resolved_bits > 24:
            bits_cpu = encode_bool_bits(w.detach().cpu(), scale, resolved_bits, encoding)
            return pack_bool_bits(bits_cpu.to(device=w.device), pack_dtype=dt)
        work_dtype = (
            torch.float32 if (w.device.type == "mps" and resolved_bits <= 24) else torch.float64
        )
        offset = 1 << (resolved_bits - 1)
        max_u = (1 << resolved_bits) - 1
        if resolved_bits <= 53:
            upper_f = float(max_u)
        else:
            upper_f = float((1 << resolved_bits) - (1 << (resolved_bits - 53)))
        u_cont = torch.round(w.to(work_dtype) / float(scale)) + float(offset)
        u = u_cont.clamp(0.0, upper_f).to(torch.int64).clamp(0, max_u)
        code = (u ^ (u >> 1)) if encoding == "gray" else u

    if dt == torch.uint32:
        return code.to(torch.int32).view(torch.uint32)
    return code.to(dt)


def decode_packed_bits_int(
    packed: Tensor,
    n_bits: int | None = None,
    encoding: str = "popcount",
    bit_weights: tuple[int, ...] | None = None,
    _luts: dict[str, Tensor] | None = None,
) -> Tensor:
    """Decode packed ``uint8/uint16/uint32`` weights into signed ``int64`` integers."""
    if packed.dtype not in PACK_DTYPE_INFO:
        raise TypeError(
            f"packed must have dtype uint8, uint16, or uint32, got {packed.dtype}"
        )
    if encoding not in ("gray", "binary", "popcount", "redundant"):
        raise ValueError(
            f"encoding must be 'gray', 'binary', 'popcount', or 'redundant', got {encoding!r}"
        )

    dt, resolved_bits = resolve_pack_dtype(packed.dtype, n_bits)
    if encoding == "binary":
        mask = (1 << resolved_bits) - 1
        return (packed.to(torch.int64) & mask) - (1 << (resolved_bits - 1))

    if encoding == "popcount":
        pop = _popcount_packed_int64(packed)
        return 2 * pop - resolved_bits

    luts = _luts
    if luts is None:
        resolved_w = (
            _resolve_packed_redundant_weights(bit_weights, n_bits=resolved_bits)
            if encoding == "redundant"
            else None
        )
        luts = _build_decode_luts_for_spec(dt, resolved_bits, encoding, resolved_w, packed.device)

    if encoding == "redundant":
        if dt == torch.uint8:
            return luts["decode_i64"][packed.to(torch.int32)]
        if dt == torch.uint16:
            return luts["decode_i64"][packed.to(torch.int64)]
        lo, hi = _split_u32_to_u16(packed)
        return luts["decode_lo_i64"][lo.to(torch.int64)] + luts["decode_hi_i64"][hi.to(torch.int64)]

    # gray
    if dt == torch.uint8:
        return luts["decode_i64"][packed.to(torch.int32)]
    if dt == torch.uint16:
        return luts["decode_i64"][packed.to(torch.int64)]
    lo, hi = _split_u32_to_u16(packed)
    g2b16 = luts["g2b16_i64"]
    b_hi = g2b16[hi.to(torch.int64)]
    b_lo_raw = g2b16[lo.to(torch.int64)]
    b_lo = torch.where((b_hi & 1).to(torch.bool), 65535 - b_lo_raw, b_lo_raw)
    u = ((b_hi << 16) | b_lo) & ((1 << resolved_bits) - 1)
    return u - (1 << (resolved_bits - 1))


def decode_packed_bits(
    packed: Tensor,
    scale: float,
    n_bits: int | None = None,
    encoding: str = "popcount",
    out_dtype: torch.dtype = torch.float32,
    bit_weights: tuple[int, ...] | None = None,
    _luts: dict[str, Tensor] | None = None,
) -> Tensor:
    """Decode packed ``uint8/uint16/uint32`` weights into floating-point weights."""
    if packed.dtype not in PACK_DTYPE_INFO:
        raise TypeError(
            f"packed must have dtype uint8, uint16, or uint32, got {packed.dtype}"
        )
    if encoding not in ("gray", "binary", "popcount", "redundant"):
        raise ValueError(
            f"encoding must be 'gray', 'binary', 'popcount', or 'redundant', got {encoding!r}"
        )
    if scale <= 0.0:
        raise ValueError(f"scale must be > 0, got {scale}")

    dt, resolved_bits = resolve_pack_dtype(packed.dtype, n_bits)
    if out_dtype not in (torch.float32, torch.float16, torch.bfloat16):
        q = decode_packed_bits_int(
            packed, n_bits=resolved_bits, encoding=encoding, bit_weights=bit_weights, _luts=_luts
        )
        return q.to(out_dtype) * scale

    if encoding == "binary":
        if dt == torch.uint32 and resolved_bits == 32:
            res = (packed.view(torch.int32) ^ (-1 << 31)).to(torch.float32) * scale
            return res if out_dtype == torch.float32 else res.to(out_dtype)
        if dt == torch.uint16 and resolved_bits == 16 and out_dtype in (torch.float16, torch.bfloat16):
            return (packed.view(torch.int16) ^ (-1 << 15)).to(out_dtype) * scale
        if out_dtype != torch.float32 and resolved_bits > 7:
            res = (packed.to(torch.float32) - float(1 << (resolved_bits - 1))) * scale
            return res.to(out_dtype)
        # All unused upper bits are guaranteed 0
        q_f = packed.to(out_dtype) - float(1 << (resolved_bits - 1))
        return q_f * scale

    luts = _luts
    if luts is None:
        resolved_w = (
            _resolve_packed_redundant_weights(bit_weights, n_bits=resolved_bits)
            if encoding == "redundant"
            else None
        )
        luts = _build_decode_luts_for_spec(
            dt, resolved_bits, encoding, resolved_w, packed.device, out_dtype=out_dtype
        )

    if encoding == "popcount":
        if dt == torch.uint8:
            return luts["decode_float"][packed.to(torch.int32)] * scale
        if dt == torch.uint16:
            return luts["decode_float"][packed.to(torch.int64)] * scale
        # uint32: single 2-slice uint16 -> out_dtype LUT gather + sum
        halves = packed.contiguous().view(torch.uint16).reshape(*packed.shape, 2)
        pop_sum = luts["pop16_float"][halves.to(torch.int64)].sum(dim=-1)
        return (2.0 * pop_sum - float(resolved_bits)) * scale

    if encoding == "redundant":
        if dt == torch.uint8:
            return luts["decode_float"][packed.to(torch.int32)] * scale
        if dt == torch.uint16:
            return luts["decode_float"][packed.to(torch.int64)] * scale
        lo, hi = _split_u32_to_u16(packed)
        q_f = (
            luts["decode_lo_float"][lo.to(torch.int64)]
            + luts["decode_hi_float"][hi.to(torch.int64)]
        )
        return q_f * scale

    # gray
    if dt == torch.uint8:
        return luts["decode_float"][packed.to(torch.int32)] * scale
    if dt == torch.uint16:
        return luts["decode_float"][packed.to(torch.int64)] * scale

    lo, hi = _split_u32_to_u16(packed)
    g2b16 = luts["g2b16_i32"]
    b_hi = g2b16[hi.to(torch.int64)]
    b_lo_raw = g2b16[lo.to(torch.int64)]
    b_lo = torch.where((b_hi & 1).to(torch.bool), 65535 - b_lo_raw, b_lo_raw)
    if resolved_bits == 32:
        signed_q = ((b_hi << 16) | b_lo) ^ (-1 << 31)
        res = signed_q.to(torch.float32) * scale
        return res if out_dtype == torch.float32 else res.to(out_dtype)
    u_f = b_hi.to(torch.float32) * 65536.0 + b_lo.to(torch.float32)
    res = (u_f - float(1 << (resolved_bits - 1))) * scale
    return res if out_dtype == torch.float32 else res.to(out_dtype)


class PackedBoolAPOptimizer(torch.optim.Optimizer):
    """Bit-packed (``uint8`` / ``uint16`` / ``uint32``) pure-boolean-flip AP optimizer.

    Stores every parameter's boolean bits as a compact 2D/1D unsigned integer tensor
    (``1``, ``2``, or ``4`` bytes per weight — an 8x memory reduction vs 3D ``bool``)
    and performs weight decoding via LUTs and updates directly through zero-copy signed
    integer views without materializing 3D float/bool tensors.
    """

    VALID_ENCODINGS = ("gray", "binary", "popcount", "redundant")
    VALID_FLIP_RULES = ("io_majority", "io_stochastic")
    VALID_FLIP_SAMPLINGS = ("sparse_1bit", "exact_dyadic")
    VALID_BIT_RATE_MODES = ("uniform", "exp", "inv_weight")
    VALID_HIDDEN_IO = ("local", "routed")
    VALID_ERROR_MODES = ("argmax", "threshold")

    def __init__(
        self,
        model: nn.Module,
        pack_dtype: torch.dtype | str = torch.uint8,
        flip_prob: float = 0.25,
        n_bits: int | None = None,
        encoding: str = "popcount",
        flip_rule: str = "io_majority",
        flip_sampling: str = "sparse_1bit",
        dyadic_bits: int = 10,
        hidden_io: str = "routed",
        error_mode: str = "argmax",
        x_thresh: float = 0.0,
        scale_mult: float = 2.5,
        bias_w_max: float = 1.0,
        seed: int = 0,
        freeze_autograd: bool = True,
        bit_rate_mode: str = "uniform",
        use_parity_wire: bool = False,
        bit_weights: tuple[int, ...] | None = None,
    ) -> None:
        if encoding not in self.VALID_ENCODINGS:
            raise ValueError(f"encoding must be one of {self.VALID_ENCODINGS}, got {encoding!r}")
        if flip_rule not in self.VALID_FLIP_RULES:
            raise ValueError(f"flip_rule must be one of {self.VALID_FLIP_RULES}, got {flip_rule!r}")
        if flip_sampling not in self.VALID_FLIP_SAMPLINGS:
            raise ValueError(
                f"flip_sampling must be one of {self.VALID_FLIP_SAMPLINGS}, got {flip_sampling!r}"
            )
        if not (1 <= int(dyadic_bits) <= 16):
            raise ValueError(f"dyadic_bits must be in [1, 16], got {dyadic_bits}")
        if bit_rate_mode not in self.VALID_BIT_RATE_MODES:
            raise ValueError(
                f"bit_rate_mode must be one of {self.VALID_BIT_RATE_MODES}, got {bit_rate_mode!r}"
            )
        if hidden_io not in self.VALID_HIDDEN_IO:
            raise ValueError(f"hidden_io must be one of {self.VALID_HIDDEN_IO}, got {hidden_io!r}")
        if error_mode not in self.VALID_ERROR_MODES:
            raise ValueError(f"error_mode must be one of {self.VALID_ERROR_MODES}, got {error_mode!r}")
        if flip_prob <= 0.0:
            raise ValueError(f"flip_prob must be > 0, got {flip_prob}")

        if encoding == "redundant" and bit_weights is not None and n_bits is None:
            n_bits = len(bit_weights)
        resolved_dtype, resolved_bits = resolve_pack_dtype(pack_dtype, n_bits)
        dtype_info = PACK_DTYPE_INFO[resolved_dtype]
        self.pack_dtype: torch.dtype = resolved_dtype
        self.signed_dtype: torch.dtype = dtype_info["signed_dtype"]  # type: ignore[assignment]
        self.word_bits: int = int(dtype_info["word_bits"])
        self.bytes_per_word: int = int(dtype_info["bytes_per_word"])
        self.n_bits: int = resolved_bits

        resolved_bit_weights: tuple[int, ...] | None = None
        if encoding == "redundant":
            resolved_bit_weights = _resolve_packed_redundant_weights(
                bit_weights, n_bits=self.n_bits
            )

        if use_parity_wire and encoding != "gray":
            raise ValueError(
                f"use_parity_wire=True requires encoding='gray', got {encoding!r}"
            )
        if bit_rate_mode == "exp" and encoding not in ("binary", "gray"):
            raise ValueError(
                f"bit_rate_mode='exp' requires encoding='binary' or 'gray', got {encoding!r}"
            )
        if bit_rate_mode == "inv_weight" and encoding != "redundant":
            raise ValueError(
                f"bit_rate_mode='inv_weight' requires encoding='redundant', got {encoding!r}"
            )

        self.model = model
        self.flip_prob = float(flip_prob)
        self.encoding = encoding
        self.flip_rule = flip_rule
        self.flip_sampling = flip_sampling
        self.dyadic_bits = int(dyadic_bits)
        self.bit_rate_mode = bit_rate_mode
        self.use_parity_wire = bool(use_parity_wire)
        self.bit_weights = resolved_bit_weights
        self.hidden_io = hidden_io
        self.error_mode = error_mode
        self.x_thresh = float(x_thresh)
        self.scale_mult = float(scale_mult)
        self.bias_w_max = float(bias_w_max)
        self.seed = int(seed)

        # Rate metadata used by sparse_1bit & exact_dyadic
        rates_host = self._compute_shift_rates_list()
        self._rate_sum: float = float(sum(rates_host))
        self._rates_host: list[float] = rates_host

        valid_mask_u = (1 << self.n_bits) - 1
        if self.word_bits == 32:
            # signed int32 representation of 0xFFFFFFFF is -1
            self._valid_mask_i: int = (
                -1 if self.n_bits == 32 else valid_mask_u
            )
        elif self.word_bits == 16:
            self._valid_mask_i = (
                valid_mask_u - (1 << 16) if (valid_mask_u >> 15) else valid_mask_u
            )
        else:
            self._valid_mask_i = (
                valid_mask_u - (1 << 8) if (valid_mask_u >> 7) else valid_mask_u
            )

        self.layers: list[nn.Linear] = []
        self._layer_names: list[str] = []
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                self.layers.append(module)
                self._layer_names.append(name or f"linear_{len(self.layers) - 1}")

        if not self.layers:
            raise ValueError("Model must contain at least one nn.Linear layer")

        params: list[nn.Parameter] = []
        for layer in self.layers:
            params.append(layer.weight)
            if layer.bias is not None:
                params.append(layer.bias)

        super().__init__(params, {"flip_prob": self.flip_prob})

        if freeze_autograd:
            for p in params:
                p.requires_grad_(False)

        self._cache: dict[nn.Linear, tuple[Tensor, Tensor]] = {}
        self._capture_enabled = True
        self._hooks = [
            layer.register_forward_hook(self._make_hook(layer))
            for layer in self.layers
        ]

        self._routing_tables: list[Tensor | None] = []
        self._routing_dev_cache: dict[tuple[int, torch.device], Tensor] = {}
        self._dev_tables_cache: dict[torch.device, dict[str, object]] = {}
        self._decode_luts_cache: dict[tuple[torch.device, torch.dtype], dict[str, Tensor]] = {}
        self._param_rngs: dict[nn.Parameter, torch.Generator] = {}

        self._last_step_flips_t: Tensor = torch.zeros((), dtype=torch.int64)
        self.last_step_total_bits: int = 0

        self._init_packed_states()
        self._build_routing_tables()

    def _compute_shift_rates_list(self) -> list[float]:
        """Return per-bit-position rate ordered by integer bit shift ``j = 0 .. n_bits - 1``."""
        if self.bit_rate_mode == "uniform":
            return [1.0] * self.n_bits
        if self.bit_rate_mode == "exp":
            # shift j=0 is LSB -> 2^0 = 1.0; shift j=n_bits-1 is MSB -> 2^-(n_bits-1)
            return [2.0 ** (-j) for j in range(self.n_bits)]
        # inv_weight: bit k is at shift j = n_bits - 1 - k
        assert self.bit_weights is not None
        min_w = float(min(self.bit_weights))
        rates = [0.0] * self.n_bits
        for k, cw in enumerate(self.bit_weights):
            j = self.n_bits - 1 - k
            rates[j] = min_w / float(cw)
        return rates

    def _get_decode_luts(self, device: torch.device, out_dtype: torch.dtype) -> dict[str, Tensor]:
        float_dt = (
            out_dtype
            if out_dtype in (torch.float32, torch.float16, torch.bfloat16)
            else torch.float32
        )
        key = (device, float_dt)
        cached = self._decode_luts_cache.get(key)
        if cached is not None:
            return cached
        luts = _build_decode_luts_for_spec(
            self.pack_dtype,
            self.n_bits,
            self.encoding,
            self.bit_weights,
            device,
            out_dtype=float_dt,
        )
        self._decode_luts_cache[key] = luts
        return luts

    def _get_device_tables(self, device: torch.device) -> dict[str, object]:
        cached = self._dev_tables_cache.get(device)
        if cached is not None:
            return cached

        decode_luts = self._get_decode_luts(device, torch.float32)
        tables: dict[str, object] = {"decode_luts": decode_luts}

        if self.bit_rate_mode == "inv_weight":
            # Build exact integer slot table so sparse_1bit reproduces inv_weight proportions
            assert self.bit_weights is not None
            lcm_w = math.lcm(*self.bit_weights)
            slots: list[int] = []
            for k, cw in enumerate(self.bit_weights):
                j = self.n_bits - 1 - k
                slots.extend([j] * (lcm_w // cw))
            tables["slot_shifts"] = torch.tensor(slots, device=device, dtype=self.signed_dtype)

            # Group shifts with identical weight/rate for exact_dyadic
            groups_map: dict[float, int] = {}
            for k, cw in enumerate(self.bit_weights):
                j = self.n_bits - 1 - k
                r = float(min(self.bit_weights)) / float(cw)
                groups_map[r] = groups_map.get(r, 0) | (1 << j)
            rate_groups: list[tuple[float, Tensor]] = []
            for r, mask_u in sorted(groups_map.items(), key=lambda x: x[0]):
                if self.pack_dtype == torch.uint32:
                    m_i = mask_u - (1 << 32) if (mask_u >> 31) else mask_u
                elif self.pack_dtype == torch.uint16:
                    m_i = mask_u - (1 << 16) if (mask_u >> 15) else mask_u
                else:
                    m_i = mask_u - (1 << 8) if (mask_u >> 7) else mask_u
                rate_groups.append(
                    (r, torch.tensor(m_i, device=device, dtype=self.signed_dtype))
                )
            tables["invw_groups"] = rate_groups

        elif self.bit_rate_mode == "exp":
            if self.n_bits <= 16:
                slots = []
                for j in range(self.n_bits):
                    slots.extend([j] * (1 << (self.n_bits - 1 - j)))
                tables["slot_shifts"] = torch.tensor(
                    slots, device=device, dtype=self.signed_dtype
                )
            else:
                weights_f = torch.tensor(
                    self._rates_host, device=device, dtype=torch.float32
                )
                cdf = torch.cumsum(weights_f / weights_f.sum(), dim=0)
                cdf[-1] = 1.0
                tables["exp_cdf"] = cdf

        # Valid bit mask tensor in signed_dtype for fast clamping of upper unused bits
        tables["valid_mask_s"] = torch.tensor(
            self._valid_mask_i, device=device, dtype=self.signed_dtype
        )
        self._dev_tables_cache[device] = tables
        return tables

    def _make_hook(self, layer: nn.Linear):
        def _hook(module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor) -> None:
            if self._capture_enabled and module.training:
                self._cache[layer] = (inputs[0].detach(), output.detach())

        return _hook

    def _init_packed_states(self) -> None:
        with torch.no_grad():
            for idx, layer in enumerate(self.layers):
                in_dim = layer.in_features
                w = layer.weight
                w_max = max(
                    self.scale_mult / math.sqrt(in_dim),
                    2.0 * float(w.data.abs().max().item()),
                )
                self._init_param_state(w, w_max, self.seed + 1009 * idx)

                if layer.bias is not None:
                    b = layer.bias
                    b_max = max(self.bias_w_max, 2.0 * float(b.data.abs().max().item()))
                    self._init_param_state(b, b_max, self.seed + 1009 * idx + 503)

        self.sync_weights()

    def _init_param_state(self, param: nn.Parameter, w_max: float, rng_seed: int) -> None:
        if self.encoding == "popcount":
            scale = float(w_max) / float(self.n_bits)
        elif self.encoding == "redundant":
            assert self.bit_weights is not None
            scale = float(w_max) / float(sum(self.bit_weights) // 2)
        else:
            scale = float(w_max) / (2.0 ** (self.n_bits - 1))

        packed = encode_packed_bits(
            param.data,
            scale=scale,
            n_bits=self.n_bits,
            encoding=self.encoding,
            pack_dtype=self.pack_dtype,
            bit_weights=self.bit_weights,
        )
        self.state[param] = {
            "packed": packed,
            "scale": scale,
            "w_max": float(w_max),
            "n_bits": self.n_bits,
            "pack_dtype": self.pack_dtype,
        }
        self._param_rngs[param] = _make_device_generator(rng_seed, param.device)

    def _build_routing_tables(self) -> None:
        num_classes = self.layers[-1].out_features
        self._routing_tables = []
        for idx, layer in enumerate(self.layers):
            if idx == len(self.layers) - 1:
                self._routing_tables.append(None)
                continue
            table = torch.arange(layer.out_features, dtype=torch.long) % num_classes
            self._routing_tables.append(table)

    def _get_routing_table(self, idx: int, device: torch.device) -> Tensor:
        key = (idx, device)
        cached = self._routing_dev_cache.get(key)
        if cached is None:
            table = self._routing_tables[idx]
            assert table is not None
            cached = table.to(device=device)
            self._routing_dev_cache[key] = cached
        return cached

    def _decode_param(self, param: nn.Parameter) -> Tensor:
        st = self.state[param]
        packed: Tensor = st["packed"]
        decode_luts = self._get_decode_luts(packed.device, param.dtype)
        return decode_packed_bits(
            packed,
            scale=st["scale"],
            n_bits=self.n_bits,
            encoding=self.encoding,
            out_dtype=param.dtype,
            bit_weights=self.bit_weights,
            _luts=decode_luts,
        )

    def sync_weights(self) -> None:
        """Decode every parameter's packed bit state into ``param.data``."""
        with torch.no_grad():
            for group in self.param_groups:
                for p in group["params"]:
                    p.data.copy_(self._decode_param(p))

    def get_integer_weights(self) -> dict[str, Tensor]:
        """Return exact integer-decoded weights (int64) keyed by parameter name."""
        result: dict[str, Tensor] = {}
        with torch.no_grad():
            for name, layer in zip(self._layer_names, self.layers, strict=True):
                for suffix, p in (("weight", layer.weight), ("bias", layer.bias)):
                    if p is None:
                        continue
                    packed = self.state[p]["packed"]
                    decode_luts = self._get_device_tables(packed.device)["decode_luts"]
                    q = decode_packed_bits_int(
                        packed,
                        n_bits=self.n_bits,
                        encoding=self.encoding,
                        bit_weights=self.bit_weights,
                        _luts=decode_luts,  # type: ignore[arg-type]
                    )
                    result[f"{name}.{suffix}"] = q.cpu()
        return result

    def state_memory_bytes(self) -> int:
        """Return total GPU/CPU memory bytes used by packed weight/bias state tensors."""
        total = 0
        for group in self.param_groups:
            for p in group["params"]:
                t: Tensor = self.state[p]["packed"]
                total += int(t.numel()) * int(t.element_size())
        return total

    @property
    def last_step_flips(self) -> int:
        """Number of bit flips performed in the most recent ``step()``."""
        return int(self._last_step_flips_t.item())

    @property
    def last_flip_rate(self) -> float:
        """Fraction of active bits flipped in the most recent ``step()``."""
        return float(self._last_step_flips_t.item()) / max(self.last_step_total_bits, 1)

    def _rand_f32(self, shape: tuple[int, ...], gen: torch.Generator, device: torch.device) -> Tensor:
        u = torch.rand(shape, generator=gen, device=gen.device, dtype=torch.float32)
        return u if u.device == device else u.to(device)

    def _randint(
        self,
        low: int,
        high: int,
        shape: tuple[int, ...],
        gen: torch.Generator,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        t = torch.randint(low, high, shape, generator=gen, device=gen.device, dtype=dtype)
        return t if t.device == device else t.to(device)

    def _rand_signed_word(
        self, shape: tuple[int, ...], gen: torch.Generator, device: torch.device
    ) -> Tensor:
        """Draw uniformly random packed words directly in ``self.signed_dtype``."""
        if self.pack_dtype == torch.uint8:
            t = torch.randint(
                -128, 128, shape, generator=gen, device=gen.device, dtype=torch.int8
            )
        elif self.pack_dtype == torch.uint16:
            t = torch.randint(
                -32768, 32768, shape, generator=gen, device=gen.device, dtype=torch.int16
            )
        else:
            # Two full-range 16-bit draws form an unbiased full 32-bit random word
            halves = torch.randint(
                -32768, 32768, (*shape, 2), generator=gen, device=gen.device, dtype=torch.int16
            )
            t = halves.view(torch.int32).squeeze(-1)
        return t if t.device == device else t.to(device)

    def _sample_candidate_mask(
        self,
        p_base: Tensor,
        shape: tuple[int, ...],
        device: torch.device,
        gen: torch.Generator,
    ) -> Tensor:
        """Sample candidate bit-flip masks directly in ``self.signed_dtype``."""
        tables = self._get_device_tables(device)

        if self.flip_sampling == "sparse_1bit":
            p_tot = (p_base * self._rate_sum).clamp_(0.0, 1.0)
            u = self._rand_f32(shape, gen, device)
            active = (u < p_tot).to(self.signed_dtype)

            if self.bit_rate_mode == "uniform":
                k = self._randint(0, self.n_bits, shape, gen, device, self.signed_dtype)
            elif "slot_shifts" in tables:
                slot_shifts: Tensor = tables["slot_shifts"]  # type: ignore[assignment]
                idx = self._randint(0, int(slot_shifts.numel()), shape, gen, device, torch.int64)
                k = slot_shifts[idx]
            else:  # exp with n_bits > 16
                cdf: Tensor = tables["exp_cdf"]  # type: ignore[assignment]
                u2 = self._rand_f32(shape, gen, device)
                k = torch.searchsorted(cdf, u2).clamp_max(self.n_bits - 1).to(self.signed_dtype)
            return active << k

        # exact_dyadic: K-level dyadic Bernoulli tree per bit directly on packed words
        k_bits = self.dyadic_bits
        valid_mask_s: Tensor = tables["valid_mask_s"]  # type: ignore[assignment]

        if self.bit_rate_mode == "uniform":
            q = (p_base.clamp(0.0, 1.0) * float(1 << k_bits)).round_().to(torch.int32).clamp_(
                0, 1 << k_bits
            )
            m = torch.zeros(shape, device=device, dtype=self.signed_dtype)
            for b in range(k_bits):
                r = self._rand_signed_word(shape, gen, device)
                bit_set = ((q >> b) & 1).to(torch.bool)
                m = torch.where(bit_set, m | r, m & r)
            m = torch.where(q >= (1 << k_bits), valid_mask_s, m)
            if self.n_bits < self.word_bits:
                m = m & valid_mask_s
            return m

        if self.bit_rate_mode == "exp":
            q = (p_base * float(1 << k_bits)).round_().clamp_(
                0.0, float((1 << 30) - 1)
            ).to(torch.int32)
            m = torch.zeros(shape, device=device, dtype=self.signed_dtype)
            for b in range(k_bits):
                r = self._rand_signed_word(shape, gen, device)
                bp = _int32_to_signed_word(q >> b, self.pack_dtype)
                m = (m & r) | (bp & (m | r))
            # Bitwise saturate bit j whenever (q >> K) >= 2^j (all bits <= floor(log2(q>>K)) become 1)
            t = q >> k_bits
            t = t | (t >> 1)
            t = t | (t >> 2)
            t = t | (t >> 4)
            t = t | (t >> 8)
            t = t | (t >> 16)
            sat_mask = _int32_to_signed_word(t, self.pack_dtype)
            m = m | sat_mask
            if self.n_bits < self.word_bits:
                m = m & valid_mask_s
            return m

        # inv_weight: exact dyadic per distinct bit-rate group
        rate_groups: list[tuple[float, Tensor]] = tables["invw_groups"]  # type: ignore[assignment]
        q_groups = [
            ((p_base * r).clamp_(0.0, 1.0) * float(1 << k_bits)).round_().to(torch.int32).clamp_(
                0, 1 << k_bits
            )
            for r, _ in rate_groups
        ]
        m = torch.zeros(shape, device=device, dtype=self.signed_dtype)
        for b in range(k_bits):
            r_word = self._rand_signed_word(shape, gen, device)
            bp = torch.zeros(shape, device=device, dtype=self.signed_dtype)
            for q_g, (_, gm) in zip(q_groups, rate_groups, strict=True):
                bp = torch.where(((q_g >> b) & 1).to(torch.bool), bp | gm, bp)
            m = (m & r_word) | (bp & (m | r_word))
        for q_g, (_, gm) in zip(q_groups, rate_groups, strict=True):
            m = torch.where(q_g >= (1 << k_bits), m | gm, m)
        return m

    def _effective_word(self, packed: Tensor, s: Tensor) -> Tensor:
        """Return effective polarity word (Gray->Binary when ``use_parity_wire=True``)."""
        if not self.use_parity_wire:
            return s
        luts = self._get_device_tables(packed.device)["decode_luts"]  # type: ignore[index]
        if self.pack_dtype == torch.uint8:
            return luts["g2b_signed"][packed.to(torch.int32)]
        if self.pack_dtype == torch.uint16:
            return luts["g2b_signed"][packed.to(torch.int64)]
        # uint32: combine lo/hi 16-bit gray2bin signed/unsigned
        lo, hi = _split_u32_to_u16(packed)
        g2b16 = luts["g2b16_i32"]
        b_hi = g2b16[hi.to(torch.int64)]
        b_lo_raw = g2b16[lo.to(torch.int64)]
        b_lo = torch.where((b_hi & 1).to(torch.bool), 65535 - b_lo_raw, b_lo_raw)
        return (b_hi << 16) | b_lo

    def _popcount_signed_sum(self, flip_s: Tensor) -> Tensor:
        flip_u = flip_s.view(self.pack_dtype)
        return _popcount_packed_int64(flip_u).sum()

    def _flip_param_bits(
        self,
        param: nn.Parameter,
        err_l: Tensor,
        y_out_l: Tensor,
        x_active: Tensor | None,
        flip_prob: float,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, int]:
        """Update packed bit state for a single parameter."""
        st = self.state[param]
        packed: Tensor = st["packed"]
        s = packed.view(self.signed_dtype)
        device = packed.device
        shape = tuple(packed.shape)
        batch_size = float(err_l.shape[0])
        gen = generator if generator is not None else self._param_rngs[param]

        eff = self._effective_word(packed, s)
        gemm_dtype = (
            param.dtype
            if param.dtype in (torch.float16, torch.bfloat16, torch.float32)
            else torch.float32
        )

        if self.flip_rule == "io_majority":
            # 1 GEMM via signed error signal (+1 on false-0 error, -1 on false-1 error)
            signed_err = err_l.to(gemm_dtype) * (1.0 - 2.0 * y_out_l.to(gemm_dtype))
            if param.ndim == 2:
                assert x_active is not None
                x_f = x_active.to(gemm_dtype)
                if gemm_dtype == torch.float16 and err_l.shape[0] > 16384:
                    net = (signed_err * (1.0 / batch_size)).T @ x_f
                else:
                    net = (signed_err.T @ x_f) / batch_size
            else:
                net = signed_err.mean(dim=0)

            p_base = net.abs().to(torch.float32) * flip_prob
            m = self._sample_candidate_mask(p_base, shape, device, gen)
            flip = torch.where(net > 0.0, m & (~eff), m & eff)
            if self.flip_sampling == "sparse_1bit":
                flips_t = (flip != 0).sum()
            else:
                flips_t = self._popcount_signed_sum(flip)
        else:  # io_stochastic
            a_up = (err_l & (~y_out_l)).to(gemm_dtype)
            a_down = (err_l & y_out_l).to(gemm_dtype)
            if param.ndim == 2:
                assert x_active is not None
                x_f = x_active.to(gemm_dtype)
                if gemm_dtype == torch.float16 and err_l.shape[0] > 16384:
                    inv_bs = 1.0 / batch_size
                    r_up = (a_up * inv_bs).T @ x_f
                    r_down = (a_down * inv_bs).T @ x_f
                else:
                    r_up = (a_up.T @ x_f) / batch_size
                    r_down = (a_down.T @ x_f) / batch_size
            else:
                r_up = a_up.mean(dim=0)
                r_down = a_down.mean(dim=0)

            m_up = self._sample_candidate_mask(
                r_up.to(torch.float32) * flip_prob, shape, device, gen
            )
            m_dn = self._sample_candidate_mask(
                r_down.to(torch.float32) * flip_prob, shape, device, gen
            )
            flip = (m_up & (~eff)) | (m_dn & eff)
            flips_t = self._popcount_signed_sum(flip)

        s.bitwise_xor_(flip)
        param.data.copy_(self._decode_param(param))
        return flips_t, int(packed.numel()) * self.n_bits

    def _layer_signals(
        self, idx: int, err_out: Tensor, pred_out: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        layer = self.layers[idx]
        if layer not in self._cache:
            raise RuntimeError(
                f"Layer {self._layer_names[idx]} missing from forward cache; "
                "ensure model.train() and run forward before optimizer.step()."
            )
        x_in, z_out = self._cache[layer]
        x_active = x_in > self.x_thresh

        if idx == len(self.layers) - 1:
            return err_out, pred_out, x_active

        group_idx = self._get_routing_table(idx, err_out.device)
        err_l = err_out[:, group_idx]
        if self.hidden_io == "local":
            y_out_l = z_out > 0.0
        else:
            y_out_l = pred_out[:, group_idx]
        return err_l, y_out_l, x_active

    def _update_layer(
        self,
        idx: int,
        err_out: Tensor,
        pred_out: Tensor,
        flip_prob: float,
    ) -> tuple[Tensor, int]:
        layer = self.layers[idx]
        err_l, y_out_l, x_active = self._layer_signals(idx, err_out, pred_out)
        flips_w, total_w = self._flip_param_bits(
            layer.weight, err_l, y_out_l, x_active, flip_prob=flip_prob
        )
        if layer.bias is not None:
            flips_b, total_b = self._flip_param_bits(
                layer.bias, err_l, y_out_l, None, flip_prob=flip_prob
            )
            return flips_w + flips_b, total_w + total_b
        return flips_w, total_w

    @torch.no_grad()
    def step(
        self,
        closure=None,
        *,
        logits: Tensor | None = None,
        target: Tensor | None = None,
        reverse_layer_order: bool = False,
    ) -> float | None:
        """Perform one BP-free bit-packed pure-boolean AP update step."""
        loss: float | None = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        if target is None:
            raise ValueError("target must be provided to PackedBoolAPOptimizer.step(target=...)")

        if logits is None:
            last_layer = self.layers[-1]
            if last_layer not in self._cache:
                raise RuntimeError("No cached forward pass found; run model(x) before step().")
            logits = self._cache[last_layer][1]

        num_classes = logits.shape[-1]
        target_dev = target.to(logits.device)
        target_oh = F.one_hot(target_dev, num_classes=num_classes).to(torch.bool)
        if self.error_mode == "argmax":
            pred_out = F.one_hot(logits.argmax(dim=-1), num_classes=num_classes).to(torch.bool)
        else:
            pred_out = logits > 0.0

        err_out = pred_out ^ target_oh
        flip_prob = float(self.param_groups[0]["flip_prob"])
        order = (
            range(len(self.layers) - 1, -1, -1)
            if reverse_layer_order
            else range(len(self.layers))
        )

        total_flips_t: Tensor | None = None
        total_bits = 0
        for idx in order:
            f_cnt_t, b_cnt = self._update_layer(idx, err_out, pred_out, flip_prob=flip_prob)
            total_flips_t = f_cnt_t if total_flips_t is None else (total_flips_t + f_cnt_t)
            total_bits += b_cnt

        self._last_step_flips_t = (
            total_flips_t
            if total_flips_t is not None
            else torch.zeros((), dtype=torch.int64, device=logits.device)
        )
        self.last_step_total_bits = total_bits
        self._cache.clear()
        return loss

    def remove_hooks(self) -> None:
        """Detach forward hooks registered on the model."""
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
