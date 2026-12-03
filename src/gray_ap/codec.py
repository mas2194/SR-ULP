"""Vectorized Gray-coded and plain offset-binary integer & IEEE-754 codecs."""

from __future__ import annotations

import torch
from torch import Tensor

_INT64_MIN = -(1 << 62) - (1 << 62)
_FINITE_S64_MAX = 0x7FEFFFFFFFFFFFFF
_FINITE_S64_MIN = -_FINITE_S64_MAX - 1
_SIGN_MASK_63 = 0x7FFFFFFFFFFFFFFF


def bit_powers(
    n_bits: int,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Return MSB-first place values ``[2^(B-1), ..., 2, 1]``."""
    if n_bits < 1:
        raise ValueError(f"n_bits must be >= 1, got {n_bits}")
    exponents = torch.arange(n_bits - 1, -1, -1, device=device, dtype=torch.int64)
    if dtype.is_floating_point:
        return torch.pow(2.0, exponents.to(dtype))
    ones = torch.ones(n_bits, device=device, dtype=torch.int64)
    return torch.bitwise_left_shift(ones, exponents).to(dtype)


def bit_rates(
    n_bits: int,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Return MSB-first triangle-wave slopes ``[2^-B, 2^-(B-1), ..., 2^-1]``."""
    if n_bits < 1:
        raise ValueError(f"n_bits must be >= 1, got {n_bits}")
    neg_exponents = -torch.arange(n_bits, 0, -1, device=device, dtype=dtype)
    return torch.pow(2.0, neg_exponents)


def _bits_from_offset_to_gray_probs(
    b0: Tensor, low_val: Tensor, n_bits: int, out_dtype: torch.dtype
) -> Tensor:
    """Convert MSB ``b0`` in {0,1} and lower ``n_bits-1`` bits ``low_val`` to centered Gray probs."""
    shape = b0.shape
    device = b0.device
    b = torch.empty((*shape, n_bits), device=device, dtype=torch.int64)
    b[..., 0] = b0
    for k in range(1, n_bits):
        shift = n_bits - 1 - k
        b[..., k] = (low_val >> shift) & 1

    b_above = torch.zeros_like(b)
    if n_bits > 1:
        b_above[..., 1:] = b[..., :-1]

    guard = 1e-6 if out_dtype == torch.float32 else 1e-15
    p = torch.empty((*shape, n_bits), device=device, dtype=out_dtype)

    for k in range(n_bits):
        low_bits = n_bits - 1 - k
        if low_bits == 0:
            rem_frac = torch.full(shape, 0.5, device=device, dtype=torch.float64)
        elif low_bits <= 52:
            mask = (1 << low_bits) - 1
            denom = float(1 << low_bits)
            rem_frac = ((low_val & mask).to(torch.float64) + 0.5) / denom
        else:
            shift = low_bits - 52
            mask52 = (1 << 52) - 1
            top52 = (low_val >> shift) & mask52
            rem_frac = (top52.to(torch.float64) + 0.5) / float(1 << 52)

        rem_frac = rem_frac.clamp(guard, 1.0 - guard)
        bk_f = b[..., k].to(torch.float64)
        rising = 0.5 * (bk_f + rem_frac)
        pk = torch.where(b_above[..., k] == 0, rising, 1.0 - rising)
        p[..., k] = pk.to(out_dtype)

    return p


def encode_continuous_gray(w: Tensor, scale: float, n_bits: int) -> Tensor:
    """Encode float weights into continuous Gray-bit probabilities in ``[0, 1]``.

    Supports ``n_bits`` from 1 to 64 without overflow or near-zero cancellation.
    For ``n_bits <= 24``, evaluates the continuous reflected-Gray triangle wave directly
    in ``float64`` (preserving sub-LSB fractional offsets); for ``n_bits > 24``, quantizes
    to exact ``n_bits`` signed integers and builds exact centered triangle-wave probabilities.
    """
    if not (1 <= n_bits <= 64):
        raise ValueError(f"n_bits must be in [1, 64], got {n_bits}")
    if scale <= 0.0:
        raise ValueError(f"scale must be > 0, got {scale}")

    if n_bits <= 24:
        offset = float(1 << (n_bits - 1))
        max_u = float((1 << n_bits) - 1)
        work_dtype = torch.float32 if w.device.type == "mps" else torch.float64
        u_cont = torch.clamp(w.to(work_dtype) / scale + offset, 0.0, max_u)
        x = u_cont + 0.5

        p = torch.empty((*w.shape, n_bits), device=w.device, dtype=work_dtype)
        p[..., 0] = x / float(1 << n_bits)
        for k in range(1, n_bits):
            m = n_bits - 1 - k
            period = float(1 << (m + 2))
            half = float(1 << (m + 1))
            phi = torch.remainder(x, period) / half
            p[..., k] = 1.0 - torch.abs(phi - 1.0)
        return p.clamp(0.0, 1.0).to(w.dtype)

    if w.device.type == "mps":
        return encode_continuous_gray(w.detach().cpu(), scale, n_bits).to(
            device=w.device, dtype=w.dtype
        )

    w_max = float(scale) * (2.0 ** (n_bits - 1))
    w64 = w.to(torch.float64)
    if n_bits < 64:
        low_q = -(1 << (n_bits - 1))
        high_q = (1 << (n_bits - 1)) - 1
        q = torch.clamp(torch.round(w64 / float(scale)), float(low_q), float(high_q)).to(torch.int64)
        u = q + (1 << (n_bits - 1))
        b0 = (u >> (n_bits - 1)) & 1
        low_val = u & ((1 << (n_bits - 1)) - 1)
    else:
        upper_t = 1.0 - torch.finfo(torch.float64).eps
        t = torch.clamp(w64 / w_max, -1.0, upper_t)
        q = torch.round(t * (2.0 ** 63)).to(torch.int64)
        b0 = (q >= 0).to(torch.int64)
        low_val = q & _SIGN_MASK_63

    return _bits_from_offset_to_gray_probs(b0, low_val, n_bits=n_bits, out_dtype=w.dtype)


def decode_hard_gray_int(gray_bits: Tensor) -> Tensor:
    """Threshold Gray probabilities at 0.5 and decode to offset-binary signed int64."""
    n_bits = gray_bits.shape[-1]
    if not (1 <= n_bits <= 64):
        raise ValueError(f"n_bits must be in [1, 64], got {n_bits}")

    g_hard = (gray_bits > 0.5).to(torch.int64)
    b_hard = torch.remainder(torch.cumsum(g_hard, dim=-1), 2)
    if n_bits < 64:
        powers = bit_powers(n_bits, device=gray_bits.device, dtype=torch.int64)
        u_int = (b_hard * powers).sum(dim=-1)
        return u_int - (1 << (n_bits - 1))

    shifts = torch.arange(62, -1, -1, device=gray_bits.device, dtype=torch.int64)
    low63 = (b_hard[..., 1:] << shifts).sum(dim=-1)
    return torch.where(b_hard[..., 0] == 1, low63, low63 + _INT64_MIN)


def decode_hard_gray(
    gray_bits: Tensor,
    scale: float,
    neg_powers: Tensor | None = None,
) -> Tensor:
    """Decode Gray probabilities via thresholding (hard) without overflow or cancellation."""
    n_bits = gray_bits.shape[-1]
    w_max = float(scale) * (2.0 ** (n_bits - 1))

    g_hard = (gray_bits > 0.5).to(gray_bits.dtype)
    b_hard = 0.5 * (1.0 - torch.cumprod(1.0 - 2.0 * g_hard, dim=-1))
    if n_bits == 1:
        return (b_hard[..., 0] - 1.0) * w_max

    if neg_powers is None:
        neg_powers = torch.pow(
            2.0,
            -torch.arange(1, n_bits, device=gray_bits.device, dtype=gray_bits.dtype),
        )
    b_low = b_hard[..., 1:]
    pos_t = (b_low * neg_powers).flip(-1).sum(dim=-1)
    neg_t = -((1.0 - b_low) * neg_powers).flip(-1).sum(dim=-1) - (2.0 ** (-(n_bits - 1)))
    t = torch.where(b_hard[..., 0] > 0.5, pos_t, neg_t)
    return t * w_max


def decode_soft_gray(
    gray_bits: Tensor,
    scale: float,
    neg_powers: Tensor | None = None,
) -> Tensor:
    """Expectation-exact soft decoding of independent Gray-bit probabilities."""
    n_bits = gray_bits.shape[-1]
    w_max = float(scale) * (2.0 ** (n_bits - 1))

    z = 1.0 - 2.0 * gray_bits
    b_soft = 0.5 * (1.0 - torch.cumprod(z, dim=-1))
    if n_bits == 1:
        return (b_soft[..., 0] - 1.0) * w_max

    if neg_powers is None:
        neg_powers = torch.pow(
            2.0,
            -torch.arange(1, n_bits, device=gray_bits.device, dtype=gray_bits.dtype),
        )
    t_soft = (b_soft[..., 0] - 1.0) + (b_soft[..., 1:] * neg_powers).flip(-1).sum(dim=-1)
    return t_soft * w_max


def gray_prefix_parity(gray_bits: Tensor) -> Tensor:
    """Return triangle-wave slope sign ``(+1 / -1)`` for each Gray bit from higher-bit parity."""
    n_bits = gray_bits.shape[-1]
    g_hard = (gray_bits > 0.5).to(torch.int64)
    b_hard = torch.remainder(torch.cumsum(g_hard, dim=-1), 2)
    b_above = torch.zeros_like(b_hard)
    if n_bits > 1:
        b_above[..., 1:] = b_hard[..., :-1]
    return 1.0 - 2.0 * b_above.to(gray_bits.dtype)


def float64_to_ordered_int64(w: Tensor) -> Tensor:
    """Biject finite ``float64`` values onto order-preserving signed ``int64``."""
    if w.dtype != torch.float64:
        raise ValueError(f"float64_to_ordered_int64 requires torch.float64, got {w.dtype}")
    r = w.contiguous().view(torch.int64)
    return r ^ ((r >> 63) & _SIGN_MASK_63)


def ordered_int64_to_float64(s: Tensor) -> Tensor:
    """Invert ``float64_to_ordered_int64`` (clamping to finite ``float64`` bounds)."""
    s_clamped = s.clamp(_FINITE_S64_MIN, _FINITE_S64_MAX)
    r = s_clamped ^ ((s_clamped >> 63) & _SIGN_MASK_63)
    return r.contiguous().view(torch.float64)


def encode_ieee_float64_gray(w: Tensor) -> Tensor:
    """Encode finite ``torch.float64`` weights into 64-bit Gray probabilities."""
    s = float64_to_ordered_int64(w)
    b0 = (s >= 0).to(torch.int64)
    low63 = s & _SIGN_MASK_63
    return _bits_from_offset_to_gray_probs(b0, low63, n_bits=64, out_dtype=torch.float64)


def decode_hard_ieee_float64_gray(gray_bits: Tensor) -> Tensor:
    """Threshold 64-bit Gray probabilities and decode to exact IEEE 754 ``torch.float64``."""
    if gray_bits.shape[-1] != 64:
        raise ValueError(f"IEEE float64 Gray decode requires 64 bits, got {gray_bits.shape[-1]}")
    g_hard = (gray_bits > 0.5).to(torch.int64)
    b_hard = torch.remainder(torch.cumsum(g_hard, dim=-1), 2)
    shifts = torch.arange(62, -1, -1, device=gray_bits.device, dtype=torch.int64)
    low63 = (b_hard[..., 1:] << shifts).sum(dim=-1)
    s = torch.where(b_hard[..., 0] == 1, low63, low63 + _INT64_MIN)
    return ordered_int64_to_float64(s)


def encode_continuous_binary(w: Tensor, scale: float, n_bits: int) -> Tensor:
    """Encode float weights into plain offset-binary bit probabilities ``{0.25, 0.75}``."""
    if not (1 <= n_bits <= 63):
        raise ValueError(f"n_bits must be in [1, 63] for plain binary, got {n_bits}")
    if scale <= 0.0:
        raise ValueError(f"scale must be > 0, got {scale}")

    offset = 1 << (n_bits - 1)
    max_u = (1 << n_bits) - 1
    u = torch.clamp(torch.round(w / scale) + offset, 0, max_u).to(torch.int64)
    powers = bit_powers(n_bits, device=w.device, dtype=torch.int64)
    bits = torch.remainder(torch.div(u.unsqueeze(-1), powers, rounding_mode="floor"), 2)
    return torch.where(bits > 0, 0.75, 0.25).to(w.dtype)


def decode_hard_binary_int(bits: Tensor) -> Tensor:
    """Threshold plain offset-binary bit probabilities at 0.5 to signed int64."""
    n_bits = bits.shape[-1]
    b_hard = (bits > 0.5).to(torch.int64)
    powers = bit_powers(n_bits, device=bits.device, dtype=torch.int64)
    u_int = (b_hard * powers).sum(dim=-1)
    return u_int - (1 << (n_bits - 1))


def decode_hard_binary(bits: Tensor, scale: float) -> Tensor:
    """Decode plain offset-binary bit probabilities via thresholding (hard)."""
    return decode_hard_binary_int(bits).to(bits.dtype) * scale


def decode_soft_binary(bits: Tensor, scale: float) -> Tensor:
    """Decode plain offset-binary bit probabilities linearly (soft)."""
    n_bits = bits.shape[-1]
    powers = bit_powers(n_bits, device=bits.device, dtype=bits.dtype)
    u_soft = (bits * powers).sum(dim=-1)
    return (u_soft - float(1 << (n_bits - 1))) * scale
