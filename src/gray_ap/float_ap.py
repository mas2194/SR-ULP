"""IEEE-754 direct bit-level (float8 / float16 / bfloat16 / float32) Akiho Propagation optimizer.

Includes:
- ``FloatBitAPOptimizer``:
  - Legacy bit/ULP modes: ``update_mode='ordered_ulp'`` and ``update_mode='bitflip'``
  - Route A Zero-State In-Place mode: ``update_mode='stochastic_ulp'`` with 1-bit hidden ReLU/LeakyReLU
    gating (``gate_mode='relu' | 'leaky_relu'``), signed fixed random projection
    (``feedback_mode='dfa_sign' | 'dfa_gauss' | 'drtp_sign' | 'routed'``), continuous/margin error
    (``error_mode='softmax' | 'margin' | 'argmax' | 'threshold'``), compressed activation caches
    (``act_cache_mode='float' | 'fp8' | 'bit1'``), and fused Apple Silicon Metal kernels
    (``use_metal_kernel=True``) that eliminate ``(out_features, in_features)`` gradient allocation.
- ``FP8Linear`` & ``build_fp8_mlp``: true 1-byte/param ``torch.float8_e4m3fn`` linear layer with
  ``extra_state_memory_bytes() == 0`` and optional zero-weight-copy Metal forward GEMM.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
import math
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .apollo_core import (
    apollo_apply_fira_nl,
    apollo_epoch_seed,
    apollo_gaussian_proj,
    apollo_lowrank_scale_from_projected,
    apollo_proj_spec,
    apollo_regular_adamw_update,
    is_apollo_lowrank_2d,
    round_f32_to_bf16_sr,
    round_f32_to_bf16_sr_rows,
)
from .bool_ap import _make_device_generator
from .ndfa import (
    NDFASurrogateBank,
    TDNDFASurrogateBank,
    VALID_NDFA_ACTS,
    VALID_NDFA_GRANULARITIES,
    VALID_NDFA_HEAD_MODES,
    VALID_NDFA_MODES,
    _project_vocab_to_subspace,
    _stateless_rademacher_batched,
    _stateless_rademacher_codewords,
)
from .kernels import (
    VALID_KERNEL_BACKENDS,
    _cuda_prepare_fp16_gemm_inputs_gpu,
    apply_packed_gate,
    cuda_apollo_gaussian_proj,
    cuda_apollo_lowrank_project,
    cuda_apollo_rademacher_proj,
    cuda_dequant_fp8_to_fp16,
    cuda_softmax_ce_residual,
    fused_adamw_dense_rows,
    fused_fp8_linear_forward,
    fused_sr_ulp_update_layer,
    is_cuda_available,
    is_metal_available,
    is_triton_available,
    metal_dequant_fp8_to_fp16,
    metal_fp8_linear_forward,
    metal_fused_adamw_dense_rows,
    metal_fused_linear_epilogue_forward,
    metal_fused_sr_ulp_update_group,
    metal_fused_sr_ulp_update_layer,
    metal_newton_schulz_ortho,
    metal_pack_activations_bit1,
    metal_pack_activations_bit2,
    metal_stateless_dfa_gate,
    metal_stateless_dfa_gate_batched,
    metal_unpack_activations_bit1,
    metal_unpack_activations_bit2,
    parallel_dispatch_layer_updates,
    parallel_dispatch_tasks,
    quantize_fp8_activation,
    quantize_fp8_activation_dynamic,
    resolve_kernel_backend,
)
from .kernels.metal import _FP16_GEMM_CHUNK_ELEMS, _prepare_fp16_gemm_inputs, _prepare_fp16_gemm_inputs_gpu


def _prepare_fp16_gemm_inputs_dev(
    e_l: Tensor,
    x_in: Tensor,
    B: int,
    x_scale: float | Tensor = 1.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Dispatch FP16 GEMM power-of-2 pre-scaling symmetrically across CUDA/Triton and MPS/Metal."""
    if e_l.device.type == "cuda":
        return _cuda_prepare_fp16_gemm_inputs_gpu(e_l, x_in, B, x_scale)
    return _prepare_fp16_gemm_inputs_gpu(e_l, x_in, B, x_scale)


def _sdpa_causal_vjp(
    q_rope: Tensor,
    k_rope: Tensor,
    v_raw: Tensor,
    e_ctx_h: Tensor,
    scale: float,
    dt: torch.dtype,
) -> tuple[Tensor, Tensor, Tensor]:
    """Single-block fused causal SDPA VJP with PoT cotangent pre-scaling (0 B persistent state)."""
    sdpa_dt = dt if dt in (torch.float16, torch.bfloat16) else torch.float32
    with torch.enable_grad():
        q_ag = q_rope.detach().to(sdpa_dt).contiguous().requires_grad_(True)
        k_ag = k_rope.detach().to(sdpa_dt).contiguous().requires_grad_(True)
        v_ag = v_raw.detach().to(sdpa_dt).contiguous().requires_grad_(True)
        if sdpa_dt in (torch.float16, torch.bfloat16) and e_ctx_h.numel() > 0:
            e_amax = e_ctx_h.detach().abs().amax().float()
            e_ok = torch.isfinite(e_amax) & (e_amax > 1e-20)
            e_exp = torch.floor(torch.log2(e_amax.clamp_min(1e-30))).clamp(-20.0, 20.0)
            e_sc = torch.where(e_ok, torch.exp2(-e_exp), torch.ones_like(e_amax))
            inv_e_sc: Tensor | float = 1.0 / e_sc
            e_cot = (e_ctx_h.detach().float() * e_sc).to(sdpa_dt).contiguous()
        else:
            inv_e_sc = 1.0
            e_cot = e_ctx_h.detach().to(sdpa_dt).contiguous()
        attn_out = F.scaled_dot_product_attention(
            q_ag, k_ag, v_ag, attn_mask=None, dropout_p=0.0, is_causal=True, scale=scale
        )
        dq_s, dk_s, dv_s = torch.autograd.grad(
            attn_out, (q_ag, k_ag, v_ag), e_cot, retain_graph=False, create_graph=False
        )
    if isinstance(inv_e_sc, Tensor):
        return (
            (dq_s.float() * inv_e_sc).to(dt),
            (dk_s.float() * inv_e_sc).to(dt),
            (dv_s.float() * inv_e_sc).to(dt),
        )
    return dq_s.to(dt), dk_s.to(dt), dv_s.to(dt)

FLOAT_DTYPE_INFO: dict[torch.dtype, dict[str, object]] = {
    torch.float16: {
        "word_bits": 16,
        "signed_dtype": torch.int16,
        "mag_mask": 0x7FFF,
        "sign_mask": -32768,
        "bytes_per_word": 2,
        "max_finite": 65504.0,
        "default_ulp_step": 64,
        "signed_min": -32768,
        "signed_max": 32767,
    },
    torch.bfloat16: {
        "word_bits": 16,
        "signed_dtype": torch.int16,
        "mag_mask": 0x7FFF,
        "sign_mask": -32768,
        "bytes_per_word": 2,
        "max_finite": 3.38953139e38,
        "default_ulp_step": 8,
        "signed_min": -32768,
        "signed_max": 32767,
    },
    torch.float32: {
        "word_bits": 32,
        "signed_dtype": torch.int32,
        "mag_mask": 0x7FFFFFFF,
        "sign_mask": -(1 << 31),
        "bytes_per_word": 4,
        "max_finite": 3.40282347e38,
        "default_ulp_step": 1 << 19,
        "signed_min": -(1 << 31),
        "signed_max": (1 << 31) - 1,
    },
}

_FLOAT8_E4M3FN = getattr(torch, "float8_e4m3fn", None)
if _FLOAT8_E4M3FN is not None:
    FLOAT_DTYPE_INFO[_FLOAT8_E4M3FN] = {
        "word_bits": 8,
        "signed_dtype": torch.int8,
        "mag_mask": 0x7F,
        "sign_mask": -128,
        "bytes_per_word": 1,
        "max_finite": 448.0,
        "default_ulp_step": 1,
        "signed_min": -128,
        "signed_max": 127,
    }

_FLOAT8_E5M2 = getattr(torch, "float8_e5m2", None)
if _FLOAT8_E5M2 is not None:
    FLOAT_DTYPE_INFO[_FLOAT8_E5M2] = {
        "word_bits": 8,
        "signed_dtype": torch.int8,
        "mag_mask": 0x7F,
        "sign_mask": -128,
        "bytes_per_word": 1,
        "max_finite": 57344.0,
        "default_ulp_step": 1,
        "signed_min": -128,
        "signed_max": 127,
    }

_STR_TO_FLOAT_DTYPE: dict[str, torch.dtype] = {
    "fp16": torch.float16,
    "float16": torch.float16,
    "torch.float16": torch.float16,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "torch.bfloat16": torch.bfloat16,
    "fp32": torch.float32,
    "float32": torch.float32,
    "torch.float32": torch.float32,
}
if _FLOAT8_E4M3FN is not None:
    _STR_TO_FLOAT_DTYPE.update(
        {
            "fp8": _FLOAT8_E4M3FN,
            "fp8_e4m3fn": _FLOAT8_E4M3FN,
            "float8_e4m3fn": _FLOAT8_E4M3FN,
            "torch.float8_e4m3fn": _FLOAT8_E4M3FN,
        }
    )
if _FLOAT8_E5M2 is not None:
    _STR_TO_FLOAT_DTYPE.update(
        {
            "fp8_e5m2": _FLOAT8_E5M2,
            "float8_e5m2": _FLOAT8_E5M2,
            "torch.float8_e5m2": _FLOAT8_E5M2,
        }
    )


def resolve_float_dtype(float_dtype: torch.dtype | str) -> torch.dtype:
    """Validate and normalize a supported IEEE-754 / FP8 dtype or string alias."""
    if isinstance(float_dtype, str):
        dt = _STR_TO_FLOAT_DTYPE.get(float_dtype.strip().lower())
        if dt is None:
            raise ValueError(
                f"float_dtype must be float8_e4m3fn, float8_e5m2, float16, bfloat16, or float32, "
                f"got {float_dtype!r}"
            )
        return dt
    if float_dtype not in FLOAT_DTYPE_INFO:
        raise ValueError(
            f"Unsupported float_dtype {float_dtype!r}; expected float8_e4m3fn, float8_e5m2, "
            "float16, bfloat16, or float32"
        )
    return float_dtype


def float_to_ordered_int(x: Tensor) -> Tensor:
    """Biject finite floats monotonically into signed integers (``-max < -0.0 < +0.0 < +max``)."""
    if x.dtype not in FLOAT_DTYPE_INFO:
        raise TypeError(f"Unsupported float dtype {x.dtype}")
    info = FLOAT_DTYPE_INFO[x.dtype]
    sdt: torch.dtype = info["signed_dtype"]  # type: ignore[assignment]
    mag_mask = int(info["mag_mask"])
    s = x.view(sdt)
    mask_t = torch.tensor(mag_mask, device=x.device, dtype=sdt)
    return torch.where(s < 0, s ^ mask_t, s)


def ordered_int_to_float(ord_s: Tensor, float_dtype: torch.dtype | str) -> Tensor:
    """Invert :func:`float_to_ordered_int` back into an IEEE-754 / FP8 float tensor."""
    dt = resolve_float_dtype(float_dtype)
    info = FLOAT_DTYPE_INFO[dt]
    sdt: torch.dtype = info["signed_dtype"]  # type: ignore[assignment]
    if ord_s.dtype != sdt:
        raise TypeError(f"ord_s must have dtype {sdt} for {dt}, got {ord_s.dtype}")
    mag_mask = int(info["mag_mask"])
    mask_t = torch.tensor(mag_mask, device=ord_s.device, dtype=sdt)
    s = torch.where(ord_s < 0, ord_s ^ mask_t, ord_s)
    return s.view(dt)


VALID_WEIGHT_SCALE_MODES = ("static_tensor", "dynamic_pot", "row_e8m0")


def _compute_row_e8m0_shifts(
    w_f: Tensor,
    w_scale: float,
    min_shift: int = -12,
    max_shift: int = 12,
) -> Tensor:
    """Compute per-output-row int8 power-of-two shifts so row amax maps near [112, 224] in FP8."""
    row_amax = w_f.abs().amax(dim=1).clamp_min(1e-8)
    target = max(float(w_scale) * 160.0, 1e-12)
    shifts = torch.round(torch.log2((row_amax / target).clamp_min(1e-6)))
    shifts = shifts.clamp(float(min_shift), float(max_shift)).to(torch.int8)
    eff = float(w_scale) * torch.exp2(shifts.float())
    over = (row_amax / eff.clamp_min(1e-12)) > 448.0
    shifts = torch.where(over, (shifts + 1).clamp(min_shift, max_shift), shifts)
    return shifts.contiguous()


def _compute_hysteretic_tight_e8m0_shifts(
    w_f: Tensor,
    w_scale: float,
    old_rs: Tensor | None,
    min_shift: int = -12,
    max_shift: int = 12,
) -> Tensor:
    """Compute tight hysteretic per-row E8M0 shifts leaving [160, 384] deadband unchanged."""
    row_amax = w_f.abs().amax(dim=1).clamp_min(1e-8)
    if old_rs is None:
        target = max(float(w_scale) * 260.0, 1e-12)
        shifts = torch.round(torch.log2((row_amax / target).clamp_min(1e-6)))
        shifts = shifts.clamp(float(min_shift), float(max_shift)).to(torch.int8)
    else:
        shifts_i = old_rs.to(device=w_f.device, dtype=torch.int32).clone()
        ratio = row_amax / (float(w_scale) * torch.exp2(shifts_i.float())).clamp_min(1e-12)
        hi_mask = ratio > 384.0
        lo_mask = ratio < 160.0
        step_up = torch.ceil(torch.log2((ratio / 384.0).clamp_min(1.0))).to(torch.int32)
        shifts_i = torch.where(hi_mask, shifts_i + step_up, shifts_i)
        step_dn = torch.ceil(torch.log2((ratio / 320.0).clamp_min(1e-6))).to(torch.int32)
        shifts_i = torch.where(lo_mask, shifts_i + step_dn, shifts_i)
        shifts = shifts_i.clamp(min_shift, max_shift).to(torch.int8)
    eff = float(w_scale) * torch.exp2(shifts.float())
    over = (row_amax / eff.clamp_min(1e-12)) > 448.0
    shifts = torch.where(over, (shifts + 1).clamp(min_shift, max_shift), shifts)
    return shifts.contiguous()


class FP8Linear(nn.Linear):
    """True 1-byte/param ``float8_e4m3fn`` linear layer with zero persistent FP16/FP32 weight copy.

    Stores ``weight`` and ``bias`` directly as ``torch.float8_e4m3fn`` parameters (``requires_grad=False``)
    with scalar ``w_scale`` and ``b_scale`` (and optional 1-byte/row ``w_row_shift`` buffer under
    ``weight_scale_mode='row_e8m0'``). During ``forward()``, uses either the fused Metal /
    CUDA direct-FP8 GEMM kernel (zero temporary ``(O, I)`` FP16 weight buffer on MPS) or a transient
    per-layer cast that is freed immediately after ``F.linear``. Supports arbitrary N-D inputs
    ``(..., in_features)`` including 3D Transformer token tensors ``(B, T, D)``.
    """

    w_row_shift: Tensor | None

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device: torch.device | str | None = None,
        scale_mult: float = 4.0,
        bias_w_max: float = 2.0,
        use_metal_forward: bool = False,
        use_fused_forward: bool | None = None,
        kernel_backend: str = "auto",
        weight_scale_mode: str = "static_tensor",
    ) -> None:
        if _FLOAT8_E4M3FN is None:
            raise RuntimeError("torch.float8_e4m3fn is required for FP8Linear")
        if weight_scale_mode not in VALID_WEIGHT_SCALE_MODES:
            raise ValueError(
                f"Unknown weight_scale_mode={weight_scale_mode!r}; expected one of {VALID_WEIGHT_SCALE_MODES}"
            )
        super().__init__(
            in_features, out_features, bias=bias, device=device, dtype=torch.float16
        )
        fused_flag = bool(use_metal_forward) if use_fused_forward is None else bool(use_fused_forward)
        self.use_metal_forward = fused_flag
        self.use_fused_forward = fused_flag
        self.kernel_backend = kernel_backend
        self.weight_scale_mode = weight_scale_mode
        self.scale_mult = float(scale_mult)
        self.register_buffer("w_row_shift", None)
        with torch.no_grad():
            w_f = self.weight.data.to(torch.float32)
            w_max = max(
                float(scale_mult) / math.sqrt(in_features),
                2.5 * float(w_f.abs().max().item()),
            )
            self.w_max = float(w_max)
            self.w_scale = float(w_max) / 448.0
            if weight_scale_mode == "row_e8m0":
                row_shift = _compute_row_e8m0_shifts(w_f, self.w_scale)
                self.w_row_shift = row_shift
                row_scales = (self.w_scale * torch.exp2(row_shift.float())).unsqueeze(1)
                w_fp8 = (w_f / row_scales).clamp(-448.0, 448.0).to(_FLOAT8_E4M3FN)
            else:
                w_fp8 = (w_f / self.w_scale).clamp(-448.0, 448.0).to(_FLOAT8_E4M3FN)
            self.weight = nn.Parameter(w_fp8, requires_grad=False)

            if self.bias is not None:
                b_f = self.bias.data.to(torch.float32)
                b_max = max(float(bias_w_max), 2.5 * float(b_f.abs().max().item()))
                self.b_max = float(b_max)
                self.b_scale = float(b_max) / 448.0
                b_fp8 = (b_f / self.b_scale).clamp(-448.0, 448.0).to(_FLOAT8_E4M3FN)
                self.bias = nn.Parameter(b_fp8, requires_grad=False)
            else:
                self.b_max = float(bias_w_max)
                self.b_scale = 1.0

    def scale_memory_bytes(self) -> int:
        """Return auxiliary per-row scale metadata bytes held by this layer."""
        rs = getattr(self, "w_row_shift", None)
        return int(rs.numel() * rs.element_size()) if isinstance(rs, Tensor) else 0

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        scale_mult: float = 4.0,
        bias_w_max: float = 2.0,
        use_metal_forward: bool = False,
        use_fused_forward: bool | None = None,
        kernel_backend: str = "auto",
        weight_scale_mode: str = "static_tensor",
    ) -> FP8Linear:
        """Convert an existing :class:`torch.nn.Linear` into a 1-byte/param :class:`FP8Linear`."""
        if weight_scale_mode not in VALID_WEIGHT_SCALE_MODES:
            raise ValueError(
                f"Unknown weight_scale_mode={weight_scale_mode!r}; expected one of {VALID_WEIGHT_SCALE_MODES}"
            )
        fused_flag = bool(use_metal_forward) if use_fused_forward is None else bool(use_fused_forward)
        if isinstance(linear, FP8Linear):
            linear.use_metal_forward = fused_flag
            linear.use_fused_forward = fused_flag
            linear.kernel_backend = kernel_backend
            if weight_scale_mode == "row_e8m0" and linear.w_row_shift is None:
                with torch.no_grad():
                    w_f = linear.weight.data.to(torch.float32) * float(linear.w_scale)
                    rs = _compute_row_e8m0_shifts(w_f, float(linear.w_scale))
                    linear.w_row_shift = rs
                    row_scales = (float(linear.w_scale) * torch.exp2(rs.float())).unsqueeze(1)
                    linear.weight.data.copy_((w_f / row_scales).clamp(-448.0, 448.0).to(_FLOAT8_E4M3FN))
            elif weight_scale_mode != "row_e8m0" and linear.w_row_shift is not None:
                with torch.no_grad():
                    row_scales = (float(linear.w_scale) * torch.exp2(linear.w_row_shift.float())).unsqueeze(1)
                    w_f = linear.weight.data.to(torch.float32) * row_scales
                    linear.w_row_shift = None
                    linear.weight.data.copy_((w_f / float(linear.w_scale)).clamp(-448.0, 448.0).to(_FLOAT8_E4M3FN))
            linear.weight_scale_mode = weight_scale_mode
            return linear
        if _FLOAT8_E4M3FN is None:
            raise RuntimeError("torch.float8_e4m3fn is required for FP8Linear")

        dev = linear.weight.device
        has_bias = linear.bias is not None
        fp8_layer = cls(
            linear.in_features,
            linear.out_features,
            bias=has_bias,
            device=dev,
            scale_mult=scale_mult,
            bias_w_max=bias_w_max,
            use_metal_forward=fused_flag,
            use_fused_forward=fused_flag,
            kernel_backend=kernel_backend,
            weight_scale_mode=weight_scale_mode,
        )
        with torch.no_grad():
            w_f = linear.weight.data.to(torch.float32)
            w_max = max(
                float(scale_mult) / math.sqrt(linear.in_features),
                2.5 * float(w_f.abs().max().item()),
            )
            fp8_layer.w_max = float(w_max)
            fp8_layer.w_scale = float(w_max) / 448.0
            if weight_scale_mode == "row_e8m0":
                rs = _compute_row_e8m0_shifts(w_f, fp8_layer.w_scale)
                fp8_layer.w_row_shift = rs
                row_scales = (fp8_layer.w_scale * torch.exp2(rs.float())).unsqueeze(1)
                w_fp8 = (w_f / row_scales).clamp(-448.0, 448.0).to(_FLOAT8_E4M3FN)
            else:
                fp8_layer.w_row_shift = None
                w_fp8 = (w_f / fp8_layer.w_scale).clamp(-448.0, 448.0).to(_FLOAT8_E4M3FN)
            fp8_layer.weight.data.copy_(w_fp8)

            if has_bias and linear.bias is not None and fp8_layer.bias is not None:
                b_f = linear.bias.data.to(torch.float32)
                b_max = max(float(bias_w_max), 2.5 * float(b_f.abs().max().item()))
                fp8_layer.b_max = float(b_max)
                fp8_layer.b_scale = float(b_max) / 448.0
                b_fp8 = (b_f / fp8_layer.b_scale).clamp(-448.0, 448.0).to(_FLOAT8_E4M3FN)
                fp8_layer.bias.data.copy_(b_fp8)
        if getattr(linear, "_ap_no_gate", False):
            fp8_layer._ap_no_gate = True  # type: ignore[attr-defined]
        return fp8_layer

    def to_linear(self, dtype: torch.dtype = torch.float16) -> nn.Linear:
        """Export this 1-byte :class:`FP8Linear` back to a standard :class:`torch.nn.Linear` in ``dtype``."""
        has_bias = self.bias is not None
        out = nn.Linear(
            self.in_features,
            self.out_features,
            bias=has_bias,
            device=self.weight.device,
            dtype=dtype,
        )
        with torch.no_grad():
            w_eff = self.weight.data.to(dtype) * self.w_scale
            if self.w_row_shift is not None:
                w_eff = w_eff * torch.exp2(self.w_row_shift.float()).to(dtype).unsqueeze(1)
            out.weight.data.copy_(w_eff)
            if has_bias and self.bias is not None and out.bias is not None:
                out.bias.data.copy_(self.bias.data.to(dtype) * self.b_scale)
        return out

    def forward(self, input: Tensor) -> Tensor:
        if self.use_metal_forward or self.use_fused_forward:
            return fused_fp8_linear_forward(
                input,
                self.weight.data,
                self.bias.data if self.bias is not None else None,
                w_scale=self.w_scale,
                b_scale=self.b_scale,
                w_row_shift=self.w_row_shift,
                backend=self.kernel_backend,
            )
        compute_dt = (
            input.dtype
            if input.dtype in (torch.float16, torch.bfloat16, torch.float32)
            else torch.float16
        )
        if (
            compute_dt == torch.float16
            and self.kernel_backend != "torch"
            and (
                (input.device.type == "mps" and is_metal_available())
                or (input.device.type == "cuda" and is_cuda_available())
            )
        ):
            if input.device.type == "mps":
                w_tmp = metal_dequant_fp8_to_fp16(
                    self.weight.data, self.w_scale, self.w_row_shift
                )
            else:
                w_tmp = cuda_dequant_fp8_to_fp16(
                    self.weight.data, self.w_scale, self.w_row_shift
                )
            if self.bias is not None:
                b_tmp: Tensor | None = self.bias.data.to(compute_dt)
                if self.b_scale != 1.0:
                    b_tmp.mul_(self.b_scale)
            else:
                b_tmp = None
            return F.linear(
                input if input.dtype == compute_dt else input.to(compute_dt), w_tmp, b_tmp
            )
        w_tmp = self.weight.data.to(compute_dt)
        if self.w_scale != 1.0:
            w_tmp.mul_(self.w_scale)
        if self.w_row_shift is not None:
            w_tmp.mul_(torch.exp2(self.w_row_shift.float()).to(compute_dt).unsqueeze(1))
        if self.bias is not None:
            b_tmp = self.bias.data.to(compute_dt)
            if self.b_scale != 1.0:
                b_tmp.mul_(self.b_scale)
        else:
            b_tmp = None
        return F.linear(input.to(compute_dt), w_tmp, b_tmp)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, dtype=float8_e4m3fn, "
            f"w_scale={self.w_scale:.5f}, weight_scale_mode={self.weight_scale_mode!r}, "
            f"fused_forward={self.use_fused_forward}"
        )


class FP8Embedding(nn.Embedding):
    """True 1-byte/param ``float8_e4m3fn`` embedding layer with zero persistent FP16/FP32 weight copy.

    Stores ``weight`` directly as a ``torch.float8_e4m3fn`` parameter (``requires_grad=False``)
    with scalar ``w_scale`` (and optional 1-byte/row ``w_row_shift`` buffer under
    ``weight_scale_mode='row_e8m0'``). During ``forward()``, gathers only the active token
    rows before casting to ``compute_dtype`` and scaling.
    """

    w_row_shift: Tensor | None

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        padding_idx: int | None = None,
        max_norm: float | None = None,
        norm_type: float = 2.0,
        scale_grad_by_freq: bool = False,
        sparse: bool = False,
        device: torch.device | str | None = None,
        scale_mult: float = 4.0,
        weight_scale_mode: str = "static_tensor",
        compute_dtype: torch.dtype = torch.float16,
    ) -> None:
        if _FLOAT8_E4M3FN is None:
            raise RuntimeError("torch.float8_e4m3fn is required for FP8Embedding")
        if weight_scale_mode not in VALID_WEIGHT_SCALE_MODES:
            raise ValueError(
                f"Unknown weight_scale_mode={weight_scale_mode!r}; expected one of {VALID_WEIGHT_SCALE_MODES}"
            )
        super().__init__(
            num_embeddings,
            embedding_dim,
            padding_idx=padding_idx,
            max_norm=max_norm,
            norm_type=norm_type,
            scale_grad_by_freq=scale_grad_by_freq,
            sparse=sparse,
            device=device,
            dtype=torch.float16,
        )
        self.weight_scale_mode = weight_scale_mode
        self.scale_mult = float(scale_mult)
        self.compute_dtype = (
            compute_dtype
            if compute_dtype in (torch.float16, torch.bfloat16, torch.float32)
            else torch.float16
        )
        self.register_buffer("w_row_shift", None)
        with torch.no_grad():
            w_f = self.weight.data.to(torch.float32)
            w_max = max(
                float(scale_mult) / math.sqrt(max(embedding_dim, 1)),
                2.5 * max(float(w_f.abs().max().item()), 0.08),
            )
            self.w_max = float(w_max)
            self.w_scale = float(w_max) / 448.0
            if weight_scale_mode == "row_e8m0":
                row_shift = _compute_row_e8m0_shifts(w_f, self.w_scale)
                self.w_row_shift = row_shift
                row_scales = (self.w_scale * torch.exp2(row_shift.float())).unsqueeze(1)
                w_fp8 = (w_f / row_scales).clamp(-448.0, 448.0).to(_FLOAT8_E4M3FN)
            else:
                w_fp8 = (w_f / self.w_scale).clamp(-448.0, 448.0).to(_FLOAT8_E4M3FN)
            self.weight = nn.Parameter(w_fp8, requires_grad=False)

    def scale_memory_bytes(self) -> int:
        """Return auxiliary per-row scale metadata bytes held by this embedding."""
        rs = getattr(self, "w_row_shift", None)
        return int(rs.numel() * rs.element_size()) if isinstance(rs, Tensor) else 0

    @classmethod
    def from_embedding(
        cls,
        emb: nn.Embedding,
        *,
        scale_mult: float = 4.0,
        weight_scale_mode: str = "static_tensor",
        compute_dtype: torch.dtype | None = None,
    ) -> FP8Embedding:
        """Convert an existing :class:`torch.nn.Embedding` into a 1-byte/param :class:`FP8Embedding`."""
        if weight_scale_mode not in VALID_WEIGHT_SCALE_MODES:
            raise ValueError(
                f"Unknown weight_scale_mode={weight_scale_mode!r}; expected one of {VALID_WEIGHT_SCALE_MODES}"
            )
        if isinstance(emb, FP8Embedding):
            if compute_dtype is not None and compute_dtype in (torch.float16, torch.bfloat16, torch.float32):
                emb.compute_dtype = compute_dtype
            if weight_scale_mode == "row_e8m0" and emb.w_row_shift is None:
                with torch.no_grad():
                    w_f = emb.weight.data.to(torch.float32) * float(emb.w_scale)
                    rs = _compute_row_e8m0_shifts(w_f, float(emb.w_scale))
                    emb.w_row_shift = rs
                    row_scales = (float(emb.w_scale) * torch.exp2(rs.float())).unsqueeze(1)
                    emb.weight.data.copy_((w_f / row_scales).clamp(-448.0, 448.0).to(_FLOAT8_E4M3FN))
            elif weight_scale_mode != "row_e8m0" and emb.w_row_shift is not None:
                with torch.no_grad():
                    row_scales = (float(emb.w_scale) * torch.exp2(emb.w_row_shift.float())).unsqueeze(1)
                    w_f = emb.weight.data.to(torch.float32) * row_scales
                    emb.w_row_shift = None
                    emb.weight.data.copy_((w_f / float(emb.w_scale)).clamp(-448.0, 448.0).to(_FLOAT8_E4M3FN))
            emb.weight_scale_mode = weight_scale_mode
            return emb
        if _FLOAT8_E4M3FN is None:
            raise RuntimeError("torch.float8_e4m3fn is required for FP8Embedding")

        cdt = (
            compute_dtype
            if (compute_dtype is not None and compute_dtype in (torch.float16, torch.bfloat16, torch.float32))
            else (
                emb.weight.dtype
                if emb.weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
                else torch.float16
            )
        )
        fp8_emb = cls(
            emb.num_embeddings,
            emb.embedding_dim,
            padding_idx=emb.padding_idx,
            max_norm=emb.max_norm,
            norm_type=emb.norm_type,
            scale_grad_by_freq=emb.scale_grad_by_freq,
            sparse=emb.sparse,
            device=emb.weight.device,
            scale_mult=scale_mult,
            weight_scale_mode=weight_scale_mode,
            compute_dtype=cdt,
        )
        with torch.no_grad():
            w_f = emb.weight.data.to(torch.float32)
            w_max = max(
                float(scale_mult) / math.sqrt(max(emb.embedding_dim, 1)),
                2.5 * max(float(w_f.abs().max().item()), 0.08),
            )
            fp8_emb.w_max = float(w_max)
            fp8_emb.w_scale = float(w_max) / 448.0
            if weight_scale_mode == "row_e8m0":
                rs = _compute_row_e8m0_shifts(w_f, fp8_emb.w_scale)
                fp8_emb.w_row_shift = rs
                row_scales = (fp8_emb.w_scale * torch.exp2(rs.float())).unsqueeze(1)
                w_fp8 = (w_f / row_scales).clamp(-448.0, 448.0).to(_FLOAT8_E4M3FN)
            else:
                fp8_emb.w_row_shift = None
                w_fp8 = (w_f / fp8_emb.w_scale).clamp(-448.0, 448.0).to(_FLOAT8_E4M3FN)
            fp8_emb.weight.data.copy_(w_fp8)
        return fp8_emb

    def to_embedding(self, dtype: torch.dtype = torch.float16) -> nn.Embedding:
        """Export this 1-byte :class:`FP8Embedding` back to a standard :class:`torch.nn.Embedding` in ``dtype``."""
        out = nn.Embedding(
            self.num_embeddings,
            self.embedding_dim,
            padding_idx=self.padding_idx,
            max_norm=self.max_norm,
            norm_type=self.norm_type,
            scale_grad_by_freq=self.scale_grad_by_freq,
            sparse=self.sparse,
            device=self.weight.device,
            dtype=dtype,
        )
        with torch.no_grad():
            w_eff = self.weight.data.to(dtype) * self.w_scale
            if self.w_row_shift is not None:
                w_eff = w_eff * torch.exp2(self.w_row_shift.float()).to(dtype).unsqueeze(1)
            out.weight.data.copy_(w_eff)
        return out

    def forward(self, input: Tensor) -> Tensor:
        out = self.weight.data[input].to(self.compute_dtype)
        if self.w_scale != 1.0:
            out.mul_(self.w_scale)
        if self.w_row_shift is not None:
            out.mul_(torch.exp2(self.w_row_shift[input].float()).to(self.compute_dtype).unsqueeze(-1))
        if self.padding_idx is not None:
            mask = (input == self.padding_idx).unsqueeze(-1)
            if bool(mask.any()):
                out = out.masked_fill(mask, 0.0)
        return out

    def extra_repr(self) -> str:
        return (
            f"{self.num_embeddings}, {self.embedding_dim}, dtype=float8_e4m3fn, "
            f"w_scale={self.w_scale:.5f}, weight_scale_mode={self.weight_scale_mode!r}"
        )


def _apply_ln_bias_1ulp_compensation(
    fp8_linear: FP8Linear,
    orig_w_f32: Tensor,
    ln_bias: Tensor,
) -> None:
    """Apply 0-byte 1-ULP error-compensated FP8 rounding to cancel ``LayerNorm.bias`` logit drift.

    Every entry stays strictly within 1 FP8 ULP of ``orig_w_f32`` while greedily cancelling
    ``(Q - W) @ ln_bias`` across large-bias input channels.
    """
    if (
        _FLOAT8_E4M3FN is None
        or ln_bias.ndim != 1
        or orig_w_f32.ndim != 2
        or int(ln_bias.shape[0]) != int(orig_w_f32.shape[1])
        or float(ln_bias.abs().max().item()) < 0.05
    ):
        return
    with torch.no_grad():
        dev = fp8_linear.weight.device
        wf = orig_w_f32.to(device=dev, dtype=torch.float32)
        b_ln = ln_bias.to(device=dev, dtype=torch.float32)
        if fp8_linear.w_row_shift is not None:
            sc_r = (
                float(fp8_linear.w_scale) * torch.exp2(fp8_linear.w_row_shift.to(device=dev, dtype=torch.float32))
            ).unsqueeze(1)
        else:
            sc_r = torch.full(
                (int(wf.shape[0]), 1), float(fp8_linear.w_scale), device=dev, dtype=torch.float32
            )
        st = (wf / sc_r).clamp(-448.0, 448.0)
        q0 = st.to(_FLOAT8_E4M3FN)
        mm = torch.tensor(0x7F, device=dev, dtype=torch.int8)
        s0 = q0.view(torch.int8)
        o0 = torch.where(s0 < 0, s0 ^ mm, s0).to(torch.int32)
        diff = st - q0.float()
        ds = torch.where(diff > 0.0, 1, torch.where(diff < 0.0, -1, 0)).to(torch.int32)
        o1 = (o0 + ds).clamp(-126, 126).to(torch.int8)
        q1 = torch.where(o1 < 0, o1 ^ mm, o1).view(_FLOAT8_E4M3FN)

        v0 = q0.float() * sc_r
        v1 = q1.float() * sc_r
        res = ((v0 - wf) * b_ln.unsqueeze(0)).sum(dim=1)
        delta_v = (v1 - v0) * b_ln.unsqueeze(0)
        o_chosen = o0.to(torch.int8).clone()

        order_j = torch.argsort(b_ln.abs(), descending=True)
        for j in order_j[:128].tolist():
            if abs(float(b_ln[j].item())) < 0.05:
                break
            dv_j = delta_v[:, j]
            use_1 = (res + dv_j).abs() < res.abs()
            res = torch.where(use_1, res + dv_j, res)
            o_chosen[:, j] = torch.where(use_1, o1[:, j], o_chosen[:, j])

        s_final = torch.where(o_chosen < 0, o_chosen ^ mm, o_chosen)
        fp8_linear.weight.data.copy_(s_final.view(_FLOAT8_E4M3FN))


def _get_gpt_neox_head(model: nn.Module) -> nn.Linear | None:
    head = getattr(model, "lm_head", None)
    if isinstance(head, nn.Linear):
        return head
    head = getattr(model, "embed_out", None)
    return head if isinstance(head, nn.Linear) else None


def _is_gpt_neox_causal_lm(model: nn.Module) -> bool:
    gnx = getattr(model, "gpt_neox", None)
    if gnx is None:
        return False
    return (
        hasattr(gnx, "embed_in")
        and hasattr(gnx, "layers")
        and hasattr(gnx, "final_layer_norm")
        and hasattr(gnx, "rotary_emb")
        and _get_gpt_neox_head(model) is not None
    )


def _unwrap_logits(out: object) -> Tensor:
    if isinstance(out, Tensor):
        return out
    logits = getattr(out, "logits", None)
    if isinstance(logits, Tensor):
        return logits
    if isinstance(out, (tuple, list)) and len(out) > 0 and isinstance(out[0], Tensor):
        return out[0]
    raise TypeError(
        f"Expected Tensor or model output with .logits, got {type(out).__name__}"
    )


def _gpt_neox_apply_rope(
    q: Tensor, k: Tensor, cos: Tensor, sin: Tensor
) -> tuple[Tensor, Tensor]:
    """Apply rotary position embeddings (or inverse RoPE with ``-sin``) to ``(B, H, T, D_h)``."""
    cos_u = cos.to(dtype=q.dtype, device=q.device).unsqueeze(1)
    sin_u = sin.to(dtype=q.dtype, device=q.device).unsqueeze(1)
    rot_dim = int(cos_u.shape[-1])
    q_rot, q_pass = q[..., :rot_dim], q[..., rot_dim:]
    k_rot, k_pass = k[..., :rot_dim], k[..., rot_dim:]
    half = rot_dim // 2
    q_rh = torch.cat((-q_rot[..., half:], q_rot[..., :half]), dim=-1)
    k_rh = torch.cat((-k_rot[..., half:], k_rot[..., :half]), dim=-1)
    q_out = (q_rot * cos_u) + (q_rh * sin_u)
    k_out = (k_rot * cos_u) + (k_rh * sin_u)
    if rot_dim < int(q.shape[-1]):
        q_out = torch.cat((q_out, q_pass), dim=-1)
        k_out = torch.cat((k_out, k_pass), dim=-1)
    return q_out, k_out


def _layernorm_vjp(
    g: Tensor,
    y_post_ln: Tensor | None,
    ln: nn.LayerNorm,
    rstd: Tensor | None,
    dt: torch.dtype,
) -> Tensor:
    """Exact vector-Jacobian product of ``nn.LayerNorm`` using cached ``rstd`` and post-LN activation."""
    gf = g.float()
    if ln.elementwise_affine and ln.weight is not None:
        w_ln = ln.weight.detach().float()
        g_hat = gf * w_ln
    else:
        w_ln = None
        g_hat = gf
    r_f = rstd.float() if (rstd is not None and rstd.shape[0] == gf.shape[0]) else 1.0
    dx = g_hat - g_hat.mean(dim=-1, keepdim=True)
    if y_post_ln is not None and y_post_ln.shape == gf.shape:
        yc = y_post_ln.float()
        if ln.elementwise_affine and ln.bias is not None:
            yc = yc - ln.bias.detach().float()
        if w_ln is not None:
            w_safe = torch.where(w_ln.abs() > 1e-4, w_ln, torch.ones_like(w_ln))
            y_hat = torch.where(w_ln.abs() > 1e-4, yc / w_safe, torch.zeros_like(yc))
        else:
            y_hat = yc
        dx = dx - y_hat * (g_hat * y_hat).mean(dim=-1, keepdim=True)
    return (dx * r_f).to(dt)


def build_fp8_mlp(
    in_dim: int = 784,
    hidden_dims: Sequence[int] = (500, 500),
    num_classes: int = 10,
    activation: str = "leaky_relu",
    leaky_slope: float = 0.05,
    scale_mult: float = 4.0,
    use_metal_forward: bool = False,
    device: torch.device | str | None = None,
    weight_scale_mode: str = "static_tensor",
    use_fused_forward: bool | None = None,
) -> nn.Sequential:
    """Build an MLP whose linear layers are true 1-byte/param :class:`FP8Linear` modules."""
    fused_flag = bool(use_metal_forward) if use_fused_forward is None else bool(use_fused_forward)
    layers: list[nn.Module] = [nn.Flatten()]
    prev_dim = in_dim
    for h in hidden_dims:
        layers.append(
            FP8Linear(
                prev_dim,
                h,
                scale_mult=scale_mult,
                use_metal_forward=fused_flag,
                device=device,
                weight_scale_mode=weight_scale_mode,
            )
        )
        if activation == "leaky_relu":
            layers.append(nn.LeakyReLU(negative_slope=leaky_slope))
        elif activation == "relu":
            layers.append(nn.ReLU())
        elif activation == "none":
            pass
        else:
            raise ValueError(f"Unsupported activation: {activation!r}")
        prev_dim = h
    layers.append(
        FP8Linear(
            prev_dim,
            num_classes,
            scale_mult=scale_mult,
            use_metal_forward=fused_flag,
            device=device,
            weight_scale_mode=weight_scale_mode,
        )
    )
    return nn.Sequential(*layers)


class FloatBitAPOptimizer(torch.optim.Optimizer):
    """BP-free AP optimizer operating directly on ``float8/float16/bfloat16/float32`` bits.

    Supports three update modes over the strictly monotonic signed ordered-float integer mapping:
    - ``'ordered_ulp'``: probabilistic ``±ulp_step`` integer steps in ordered-float space
      (zero exponent-jump cliff, clamped strictly finite in ``[-w_max, +w_max]``).
    - ``'bitflip'``: direct pure bitwise flips over offset ordered bits ``ord ^ sign_mask``
      using single-bit sampling with optional ``'exp'`` inertia across bit positions.
    - ``'stochastic_ulp'`` (Route A Zero-State In-Place Ordered-ULP): unbiased stochastic rounding
      between adjacent ordered-float ULPs with 1-bit hidden activation gating
      (``gate_mode='relu' | 'leaky_relu'``), feedback mode selection
      (``feedback_mode='local_jacobian' | 'dfa_sign' | 'stateless_sign_dfa' | 'dfa_gauss' | 'drtp_sign' | 'routed'``),
      continuous softmax or margin error (``error_mode='softmax' | 'margin' | 'mse'``), compressed
      activation caches (``act_cache_mode='float' | 'fp8' | 'bit1'``; ``'bit1'`` automatically uses
      Stateless Sign-DFA), and optional fused Metal compute kernels (``use_metal_kernel=True``)
      that eliminate ``(out_features, in_features)`` gradient buffers.

    When ``model`` parameters already use ``float_dtype`` (including ``float16``, ``bfloat16``,
    ``float32``, or ``float8_e4m3fn`` via :class:`FP8Linear`), updates run directly in-place on
    ``param.data`` with zero extra optimizer state bytes (``extra_state_memory_bytes() == 0``).
    """

    VALID_UPDATE_MODES = ("bitflip", "ordered_ulp", "stochastic_ulp")
    VALID_FLIP_RULES = ("io_majority", "io_stochastic")
    VALID_BIT_RATE_MODES = ("uniform", "exp")
    VALID_HIDDEN_IO = ("local", "routed")
    VALID_ERROR_MODES = ("argmax", "threshold", "softmax", "margin", "mse")
    VALID_FEEDBACK_MODES = (
        "local_jacobian",
        "routed",
        "dfa_sign",
        "stateless_sign_dfa",
        "skip_sdfa",
        "td_ndfa",
        "dfa_gauss",
        "drtp_sign",
        "ndfa",
        "ndfa_shared",
        "ndfa_rf",
    )
    VALID_GATE_MODES = ("none", "relu", "leaky_relu", "gelu", "silu", "auto")
    VALID_ACT_CACHE_MODES = ("float", "fp16", "fp8", "bit1")
    VALID_RECURRENT_MODES = ("trace", "concat", "last")
    VALID_PARALLEL_MODES = ("none", "delayed_pipeline", "block_local", "streaming_block_local")
    VALID_ACT_QUANT_MODES = ("rtn", "sr_ulp")
    VALID_ACT_SCALE_MODES = ("none", "rms_fixed", "dynamic_pot", "token_e8m0")
    VALID_WEIGHT_SCALE_MODES = VALID_WEIGHT_SCALE_MODES
    VALID_GATE_PACK_MODES = ("bool", "bit1", "bit2")
    VALID_FORWARD_MODES = ("auto", "standard", "fused", "fused_epilogue")
    VALID_DEPTH_FORWARD_MODES = ("sequential", "picard")
    VALID_WMAX_SCHEDULES = ("none", "linear", "cosine", "geom")
    VALID_W_RMS_SCALINGS = ("fan_in", "legacy_fixed")
    VALID_CHANNEL_ADAPT_MODES = (
        "none",
        "col_rms_zero",
        "row_rms_ema",
        "apollo",
        "apollo_all2d",
        "sketch_trust",
        "sketch_apollo",
        "adamw",
    )
    VALID_QUANT_NOISE_MODES = ("none", "var_step", "var_precision")
    VALID_APOLLO_PROJ_DISTS = ("rademacher", "gaussian")
    VALID_APOLLO_MOMENT_DTYPES = ("float32", "bfloat16", "bfloat16_sr")
    VALID_APOLLO_CLAMP_MODES = ("trust_abs", "standard_10", "median_rel", "none")
    VALID_APOLLO_SCALE_TYPES = ("channel", "tensor")

    def __init__(
        self,
        model: nn.Module,
        float_dtype: torch.dtype | str = torch.float16,
        update_mode: str = "ordered_ulp",
        flip_prob: float | None = None,
        ulp_step: int | None = None,
        flip_rule: str = "io_majority",
        bit_rate_mode: str = "uniform",
        hidden_io: str = "routed",
        error_mode: str | None = None,
        feedback_mode: str | None = None,
        gate_mode: str | None = None,
        act_cache_mode: str = "float",
        recurrent_mode: str = "trace",
        trace_decay: float = 0.85,
        lr: float = 0.05,
        weight_decay: float = 1e-4,
        tau: float = 1.0,
        margin: float = 1.5,
        leaky_slope: float = 0.05,
        stateless_feedback: bool = False,
        use_metal_kernel: bool = False,
        kernel_backend: str | None = None,
        layer_parallel: bool = True,
        num_streams: int = 4,
        x_thresh: float = 0.0,
        scale_mult: float = 2.5,
        bias_w_max: float = 1.0,
        ortho_mode: bool | None = None,
        ns_steps: int = 4,
        ortho_interval: int = 1,
        ortho_max_dim: int | None = 2048,
        parallel_mode: str = "none",
        pipeline_chunks: int = 4,
        block_local_size: int = 2,
        ndfa_rank: int = 64,
        ndfa_lr_mult: float = 1.5,
        ndfa_act: str = "silu",
        ndfa_granularity: str = "module",
        ndfa_ortho_mode: bool | None = None,
        ndfa_ns_steps: int | None = None,
        ndfa_head_mode: str = "auto",
        ndfa_subspace_dim: int = 256,
        act_quant_mode: str = "rtn",
        act_scale_mode: str = "none",
        act_prescale: float = 64.0,
        weight_scale_mode: str | None = None,
        rescale_interval: int = 20,
        gate_pack_mode: str | None = None,
        forward_mode: str = "auto",
        dedup_act_cache: bool = False,
        depth_forward_mode: str = "sequential",
        picard_steps: int = 2,
        picard_damping: float = 1.0,
        wmax_schedule: str = "none",
        wmax_mult_init: float | None = None,
        wmax_mult_final: float | None = None,
        anneal_steps: int = 200,
        anneal_interval: int = 4,
        step_cap_init: float | None = None,
        step_cap_final: float | None = None,
        tau_init: float | None = None,
        tau_final: float | None = None,
        train_layernorm: bool = False,
        ln_lr_mult: float = 0.08,
        boundary_rms_div_init: float | None = None,
        boundary_rms_div_final: float | None = None,
        head_refine_steps: int = 1,
        head_refine_lr_scale: float = 0.35,
        head_refine_until: float = 0.65,
        dfa_skip_alpha: float = 0.0,
        sdfa_subspace_dim: int | None = None,
        ndfa_top_anchor: bool = False,
        w_rms_scaling: str = "fan_in",
        wmax_warmup_steps: int | None = None,
        channel_adapt_mode: str = "none",
        apollo_rank: int = 4,
        train_1d_adam: bool = False,
        apollo_norm_limiter: bool = True,
        apollo_norm_growth_bound: float = 1.8,
        apollo_mini: bool = False,
        apollo_proj_dist: str = "rademacher",
        apollo_moment_dtype: str = "float32",
        apollo_dim_scale: bool = True,
        apollo_eps: float | None = None,
        apollo_scale_clamp_mode: str = "trust_abs",
        apollo_mom_trust_ratio: float = 2.5,
        apollo_layer_trust_cap: float | None = 0.08,
        apollo_mom_align: bool = True,
        apollo_row_step_cap: bool = True,
        apollo_vocab_rmsprop: bool = True,
        apollo_scale: float | None = None,
        apollo_scale_type: str | None = None,
        apollo_update_proj_gap: int = 200,
        apollo_nl_gamma: float = 1.01,
        apollo_scale_front: bool = False,
        apollo_disable_nl: bool = False,
        apollo_force_row_step_cap: bool = False,
        quant_noise_mode: str = "none",
        head_fp16: bool = False,
        td_lr: float = 2e-3,
        td_gamma: float = 0.80,
        td_rho: float = 0.85,
        td_tau_r: float = 0.45,
        td_alpha_max: float = 0.65,
        skip_hop_blocks: int = 1,
        skip_recompute: bool = False,
        seed: int = 0,
        freeze_autograd: bool = True,
    ) -> None:
        if update_mode not in self.VALID_UPDATE_MODES:
            raise ValueError(
                f"update_mode must be one of {self.VALID_UPDATE_MODES}, got {update_mode!r}"
            )
        if parallel_mode not in self.VALID_PARALLEL_MODES:
            raise ValueError(
                f"parallel_mode must be one of {self.VALID_PARALLEL_MODES}, got {parallel_mode!r}"
            )
        if int(pipeline_chunks) < 1:
            raise ValueError(f"pipeline_chunks must be >= 1, got {pipeline_chunks}")
        if int(block_local_size) < 1:
            raise ValueError(f"block_local_size must be >= 1, got {block_local_size}")
        if flip_rule not in self.VALID_FLIP_RULES:
            raise ValueError(
                f"flip_rule must be one of {self.VALID_FLIP_RULES}, got {flip_rule!r}"
            )
        if bit_rate_mode not in self.VALID_BIT_RATE_MODES:
            raise ValueError(
                f"bit_rate_mode must be one of {self.VALID_BIT_RATE_MODES}, got {bit_rate_mode!r}"
            )
        if hidden_io not in self.VALID_HIDDEN_IO:
            raise ValueError(
                f"hidden_io must be one of {self.VALID_HIDDEN_IO}, got {hidden_io!r}"
            )

        # Smart defaults that keep legacy modes 100% unchanged and give stochastic_ulp Route A defaults
        is_route_a = update_mode == "stochastic_ulp"
        resolved_error_mode = (
            ("softmax" if is_route_a else "argmax") if error_mode is None else error_mode
        )
        resolved_feedback_mode = (
            ("local_jacobian" if is_route_a else "routed")
            if feedback_mode is None
            else feedback_mode
        )
        resolved_gate_mode = (
            ("leaky_relu" if is_route_a else "none") if gate_mode is None else gate_mode
        )

        if resolved_error_mode not in self.VALID_ERROR_MODES:
            raise ValueError(
                f"error_mode must be one of {self.VALID_ERROR_MODES}, got {resolved_error_mode!r}"
            )
        if resolved_feedback_mode not in self.VALID_FEEDBACK_MODES:
            raise ValueError(
                f"feedback_mode must be one of {self.VALID_FEEDBACK_MODES}, got {resolved_feedback_mode!r}"
            )
        if resolved_feedback_mode == "stateless_sign_dfa":
            resolved_feedback_mode = "dfa_sign"
            stateless_feedback = True
        if resolved_gate_mode not in self.VALID_GATE_MODES:
            raise ValueError(
                f"gate_mode must be one of {self.VALID_GATE_MODES}, got {resolved_gate_mode!r}"
            )
        if resolved_gate_mode == "auto":
            if _is_gpt_neox_causal_lm(model):
                h_act = str(getattr(model.gpt_neox.config, "hidden_act", "gelu")).lower()  # type: ignore[attr-defined]
                if "silu" in h_act or "swish" in h_act:
                    resolved_gate_mode = "silu"
                elif h_act == "relu":
                    resolved_gate_mode = "relu"
                else:
                    resolved_gate_mode = "gelu"
            elif any(isinstance(m_sub, nn.GELU) for m_sub in model.modules()):
                resolved_gate_mode = "gelu"
            elif any(isinstance(m_sub, nn.SiLU) for m_sub in model.modules()):
                resolved_gate_mode = "silu"
            elif any(isinstance(m_sub, nn.ReLU) for m_sub in model.modules()):
                resolved_gate_mode = "relu"
            else:
                resolved_gate_mode = "leaky_relu" if is_route_a else "none"
        if w_rms_scaling not in self.VALID_W_RMS_SCALINGS:
            raise ValueError(
                f"w_rms_scaling must be one of {self.VALID_W_RMS_SCALINGS}, got {w_rms_scaling!r}"
            )
        if channel_adapt_mode not in self.VALID_CHANNEL_ADAPT_MODES:
            raise ValueError(
                f"channel_adapt_mode must be one of {self.VALID_CHANNEL_ADAPT_MODES}, got {channel_adapt_mode!r}"
            )
        if quant_noise_mode not in self.VALID_QUANT_NOISE_MODES:
            raise ValueError(
                f"quant_noise_mode must be one of {self.VALID_QUANT_NOISE_MODES}, got {quant_noise_mode!r}"
            )
        if int(apollo_rank) < 1:
            raise ValueError(f"apollo_rank must be >= 1, got {apollo_rank}")
        if int(skip_hop_blocks) < 1:
            raise ValueError(f"skip_hop_blocks must be >= 1, got {skip_hop_blocks}")
        if apollo_proj_dist not in self.VALID_APOLLO_PROJ_DISTS:
            raise ValueError(
                f"apollo_proj_dist must be one of {self.VALID_APOLLO_PROJ_DISTS}, got {apollo_proj_dist!r}"
            )
        if apollo_moment_dtype not in self.VALID_APOLLO_MOMENT_DTYPES:
            raise ValueError(
                f"apollo_moment_dtype must be one of {self.VALID_APOLLO_MOMENT_DTYPES}, got {apollo_moment_dtype!r}"
            )
        if apollo_scale_clamp_mode not in self.VALID_APOLLO_CLAMP_MODES:
            raise ValueError(
                f"apollo_scale_clamp_mode must be one of {self.VALID_APOLLO_CLAMP_MODES}, got {apollo_scale_clamp_mode!r}"
            )
        if apollo_scale_type is not None and apollo_scale_type not in self.VALID_APOLLO_SCALE_TYPES:
            raise ValueError(
                f"apollo_scale_type must be one of {self.VALID_APOLLO_SCALE_TYPES}, got {apollo_scale_type!r}"
            )
        if apollo_eps is not None and float(apollo_eps) <= 0.0:
            raise ValueError(f"apollo_eps must be > 0, got {apollo_eps}")
        if int(apollo_update_proj_gap) < 1:
            raise ValueError(f"apollo_update_proj_gap must be >= 1, got {apollo_update_proj_gap}")
        if float(apollo_nl_gamma) < 1.0:
            raise ValueError(f"apollo_nl_gamma must be >= 1.0, got {apollo_nl_gamma}")
        if apollo_scale is not None and float(apollo_scale) <= 0.0:
            raise ValueError(f"apollo_scale must be > 0, got {apollo_scale}")
        if float(apollo_mom_trust_ratio) <= 0.0:
            raise ValueError(f"apollo_mom_trust_ratio must be > 0, got {apollo_mom_trust_ratio}")
        if apollo_layer_trust_cap is not None and float(apollo_layer_trust_cap) <= 0.0:
            raise ValueError(f"apollo_layer_trust_cap must be > 0 or None, got {apollo_layer_trust_cap}")
        if wmax_warmup_steps is not None and int(wmax_warmup_steps) < 1:
            raise ValueError(f"wmax_warmup_steps must be >= 1 or None, got {wmax_warmup_steps}")
        if int(head_refine_steps) < 1:
            raise ValueError(f"head_refine_steps must be >= 1, got {head_refine_steps}")
        if sdfa_subspace_dim is not None and int(sdfa_subspace_dim) < 1:
            raise ValueError(f"sdfa_subspace_dim must be >= 1 or None, got {sdfa_subspace_dim}")
        if not (0.0 <= float(dfa_skip_alpha) <= 1.0):
            raise ValueError(f"dfa_skip_alpha must be in [0, 1], got {dfa_skip_alpha}")
        if act_cache_mode not in self.VALID_ACT_CACHE_MODES:
            raise ValueError(
                f"act_cache_mode must be one of {self.VALID_ACT_CACHE_MODES}, got {act_cache_mode!r}"
            )
        if recurrent_mode not in self.VALID_RECURRENT_MODES:
            raise ValueError(
                f"recurrent_mode must be one of {self.VALID_RECURRENT_MODES}, got {recurrent_mode!r}"
            )
        if ndfa_act not in VALID_NDFA_ACTS:
            raise ValueError(
                f"ndfa_act must be one of {VALID_NDFA_ACTS}, got {ndfa_act!r}"
            )
        if ndfa_granularity not in VALID_NDFA_GRANULARITIES:
            raise ValueError(
                f"ndfa_granularity must be one of {VALID_NDFA_GRANULARITIES}, got {ndfa_granularity!r}"
            )
        if int(ndfa_rank) < 1:
            raise ValueError(f"ndfa_rank must be >= 1, got {ndfa_rank}")
        if ndfa_head_mode not in VALID_NDFA_HEAD_MODES:
            raise ValueError(
                f"ndfa_head_mode must be one of {VALID_NDFA_HEAD_MODES}, got {ndfa_head_mode!r}"
            )
        if int(ndfa_subspace_dim) < 1:
            raise ValueError(f"ndfa_subspace_dim must be >= 1, got {ndfa_subspace_dim}")
        if int(ortho_interval) < 1:
            raise ValueError(f"ortho_interval must be >= 1, got {ortho_interval}")
        if ortho_max_dim is not None and int(ortho_max_dim) < 1:
            raise ValueError(f"ortho_max_dim must be >= 1 or None, got {ortho_max_dim}")
        if ndfa_ns_steps is not None and int(ndfa_ns_steps) < 1:
            raise ValueError(f"ndfa_ns_steps must be >= 1 or None, got {ndfa_ns_steps}")
        if act_quant_mode not in self.VALID_ACT_QUANT_MODES:
            raise ValueError(
                f"act_quant_mode must be one of {self.VALID_ACT_QUANT_MODES}, got {act_quant_mode!r}"
            )
        if act_scale_mode not in self.VALID_ACT_SCALE_MODES:
            raise ValueError(
                f"act_scale_mode must be one of {self.VALID_ACT_SCALE_MODES}, got {act_scale_mode!r}"
            )
        if float(act_prescale) <= 0.0:
            raise ValueError(f"act_prescale must be > 0, got {act_prescale}")
        resolved_w_scale_mode = (
            "static_tensor" if weight_scale_mode is None else str(weight_scale_mode)
        )
        if resolved_w_scale_mode not in self.VALID_WEIGHT_SCALE_MODES:
            raise ValueError(
                f"weight_scale_mode must be one of {self.VALID_WEIGHT_SCALE_MODES}, got {resolved_w_scale_mode!r}"
            )
        if int(rescale_interval) < 1:
            raise ValueError(f"rescale_interval must be >= 1, got {rescale_interval}")
        resolved_gate_pack_mode = "bool" if gate_pack_mode is None else str(gate_pack_mode)
        if resolved_gate_pack_mode not in self.VALID_GATE_PACK_MODES:
            raise ValueError(
                f"gate_pack_mode must be one of {self.VALID_GATE_PACK_MODES}, got {resolved_gate_pack_mode!r}"
            )
        if forward_mode not in self.VALID_FORWARD_MODES:
            raise ValueError(
                f"forward_mode must be one of {self.VALID_FORWARD_MODES}, got {forward_mode!r}"
            )
        if depth_forward_mode not in self.VALID_DEPTH_FORWARD_MODES:
            raise ValueError(
                f"depth_forward_mode must be one of {self.VALID_DEPTH_FORWARD_MODES}, got {depth_forward_mode!r}"
            )
        if int(picard_steps) < 1:
            raise ValueError(f"picard_steps must be >= 1, got {picard_steps}")
        if not (0.0 < float(picard_damping) <= 1.0):
            raise ValueError(f"picard_damping must be in (0, 1], got {picard_damping}")
        resolved_wmax_sched = str(wmax_schedule).strip().lower()
        if resolved_wmax_sched not in self.VALID_WMAX_SCHEDULES:
            raise ValueError(
                f"wmax_schedule must be one of {self.VALID_WMAX_SCHEDULES}, got {wmax_schedule!r}"
            )
        if int(anneal_steps) < 1:
            raise ValueError(f"anneal_steps must be >= 1, got {anneal_steps}")
        if int(anneal_interval) < 1:
            raise ValueError(f"anneal_interval must be >= 1, got {anneal_interval}")
        resolved_wmax_m0 = float(1.3 if wmax_mult_init is None else wmax_mult_init)
        resolved_wmax_m1 = float(scale_mult if wmax_mult_final is None else wmax_mult_final)
        if resolved_wmax_m0 <= 0.0 or resolved_wmax_m1 <= 0.0:
            raise ValueError(
                f"wmax_mult_init and wmax_mult_final must be > 0, got {resolved_wmax_m0}, {resolved_wmax_m1}"
            )
        if step_cap_init is not None and float(step_cap_init) <= 0.0:
            raise ValueError(f"step_cap_init must be > 0 or None, got {step_cap_init}")
        if step_cap_final is not None and float(step_cap_final) <= 0.0:
            raise ValueError(f"step_cap_final must be > 0 or None, got {step_cap_final}")
        if tau_init is not None and float(tau_init) <= 0.0:
            raise ValueError(f"tau_init must be > 0 or None, got {tau_init}")
        if tau_final is not None and float(tau_final) <= 0.0:
            raise ValueError(f"tau_final must be > 0 or None, got {tau_final}")

        # Explicit conflict checks between mutually exclusive forward mechanisms
        if act_quant_mode == "sr_ulp" and act_cache_mode != "fp8":
            raise ValueError(
                f"act_quant_mode='sr_ulp' requires act_cache_mode='fp8', got {act_cache_mode!r}"
            )
        if depth_forward_mode == "picard" and parallel_mode != "none":
            raise ValueError(
                f"depth_forward_mode='picard' conflicts with parallel_mode={parallel_mode!r}; "
                "use parallel_mode='none'"
            )
        if depth_forward_mode == "picard" and not (
            hasattr(model, "blocks") or _is_gpt_neox_causal_lm(model)
        ):
            raise ValueError(
                "depth_forward_mode='picard' requires a residual-block model with `.blocks` "
                "(ResMLP, MLPMixer, CausalTransformer, SequenceTransformer, VisionTransformer) "
                f"or GPTNeoXForCausalLM, got {type(model).__name__}"
            )

        dt = resolve_float_dtype(float_dtype)
        info = FLOAT_DTYPE_INFO[dt]
        self.float_dtype: torch.dtype = dt
        self.signed_dtype: torch.dtype = info["signed_dtype"]  # type: ignore[assignment]
        self.word_bits: int = int(info["word_bits"])
        self.bytes_per_word: int = int(info["bytes_per_word"])
        self._mag_mask: int = int(info["mag_mask"])
        self._sign_mask: int = int(info["sign_mask"])
        self._max_finite: float = float(info["max_finite"])
        self._signed_min: int = int(info["signed_min"])
        self._signed_max: int = int(info["signed_max"])

        resolved_ulp = int(info["default_ulp_step"]) if ulp_step is None else int(ulp_step)
        if resolved_ulp < 1:
            raise ValueError(f"ulp_step must be >= 1, got {resolved_ulp}")
        if flip_prob is None:
            if update_mode in ("ordered_ulp", "stochastic_ulp"):
                resolved_fp = 2.0
            elif bit_rate_mode == "uniform":
                resolved_fp = 1.0 / float(self.word_bits)
            else:
                resolved_fp = 1.5
        else:
            resolved_fp = float(flip_prob)
        if resolved_fp <= 0.0:
            raise ValueError(f"flip_prob must be > 0, got {resolved_fp}")
        if lr <= 0.0:
            raise ValueError(f"lr must be > 0, got {lr}")

        if kernel_backend is None:
            resolved_kb = "auto" if use_metal_kernel else "torch"
        else:
            resolved_kb = kernel_backend.strip().lower()
            if resolved_kb not in VALID_KERNEL_BACKENDS:
                raise ValueError(
                    f"kernel_backend must be one of {VALID_KERNEL_BACKENDS}, got {kernel_backend!r}"
                )

        self.model = model
        self.update_mode = update_mode
        self.flip_prob = resolved_fp
        self.ulp_step = resolved_ulp
        self.flip_rule = flip_rule
        self.bit_rate_mode = bit_rate_mode
        self.hidden_io = hidden_io
        self.error_mode = resolved_error_mode
        self.feedback_mode = resolved_feedback_mode
        self.gate_mode = resolved_gate_mode
        self.act_cache_mode = act_cache_mode
        self.recurrent_mode = recurrent_mode
        self.trace_decay = float(trace_decay)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.tau = float(tau)
        self.margin = float(margin)
        self.leaky_slope = float(leaky_slope)
        self.stateless_feedback = bool(stateless_feedback)
        self.kernel_backend = resolved_kb
        self.use_metal_kernel = bool(use_metal_kernel or resolved_kb != "torch")
        self.layer_parallel = bool(layer_parallel)
        self.num_streams = int(num_streams)
        self.x_thresh = float(x_thresh)
        self.scale_mult = float(scale_mult)
        self.bias_w_max = float(bias_w_max)
        self.ortho_mode = (
            (
                self.update_mode == "stochastic_ulp"
                and resolved_feedback_mode in ("local_jacobian", "skip_sdfa", "td_ndfa", *VALID_NDFA_MODES)
            )
            if ortho_mode is None
            else bool(ortho_mode)
        )
        self.ns_steps = int(ns_steps)
        self.ortho_interval = int(ortho_interval)
        self.ortho_max_dim = int(ortho_max_dim) if ortho_max_dim is not None else None
        self.parallel_mode = str(parallel_mode)
        self.pipeline_chunks = int(pipeline_chunks)
        self.block_local_size = int(block_local_size)
        self.ndfa_rank = int(ndfa_rank)
        self.ndfa_lr_mult = float(ndfa_lr_mult)
        self.ndfa_act = str(ndfa_act)
        self.ndfa_granularity = str(ndfa_granularity)
        self.ndfa_ortho_mode = self.ortho_mode if ndfa_ortho_mode is None else bool(ndfa_ortho_mode)
        self.ndfa_ns_steps = (
            min(self.ns_steps, 2) if ndfa_ns_steps is None else int(ndfa_ns_steps)
        )
        self.ndfa_head_mode = str(ndfa_head_mode)
        self.ndfa_subspace_dim = int(ndfa_subspace_dim)
        self.act_quant_mode = str(act_quant_mode)
        self.act_scale_mode = str(act_scale_mode)
        self.act_prescale = float(act_prescale)
        self.weight_scale_mode = resolved_w_scale_mode
        self._weight_scale_mode_explicit = weight_scale_mode is not None
        self.rescale_interval = int(rescale_interval)
        self.gate_pack_mode = resolved_gate_pack_mode
        self.forward_mode = str(forward_mode)
        self.dedup_act_cache = bool(dedup_act_cache)
        self.depth_forward_mode = str(depth_forward_mode)
        self.picard_steps = int(picard_steps)
        self.picard_damping = float(picard_damping)
        self.wmax_schedule = resolved_wmax_sched
        self.wmax_mult_init = resolved_wmax_m0
        self.wmax_mult_final = resolved_wmax_m1
        self.anneal_steps = int(anneal_steps)
        self.anneal_interval = int(anneal_interval)
        self.step_cap_init: float | None = float(step_cap_init) if step_cap_init is not None else None
        self.step_cap_final: float | None = float(step_cap_final) if step_cap_final is not None else None
        self.tau_init: float | None = float(tau_init) if tau_init is not None else None
        self.tau_final: float | None = (
            float(tau_final)
            if tau_final is not None
            else (float(tau) if tau_init is not None else None)
        )
        if self.tau_init is not None:
            self.tau = float(self.tau_init)
        self.train_layernorm = bool(train_layernorm)
        self.ln_lr_mult = float(ln_lr_mult)
        self.boundary_rms_div_init: float | None = (
            float(boundary_rms_div_init) if boundary_rms_div_init is not None else None
        )
        self.boundary_rms_div_final: float | None = (
            float(boundary_rms_div_final) if boundary_rms_div_final is not None else None
        )
        self.head_refine_steps = int(head_refine_steps)
        self.head_refine_lr_scale = float(head_refine_lr_scale)
        self.head_refine_until = float(head_refine_until)
        self.dfa_skip_alpha = float(dfa_skip_alpha)
        self.sdfa_subspace_dim: int | None = (
            int(sdfa_subspace_dim) if sdfa_subspace_dim is not None else None
        )
        self.ndfa_top_anchor = bool(ndfa_top_anchor)
        self.w_rms_scaling = str(w_rms_scaling)
        self.wmax_warmup_steps: int | None = (
            int(wmax_warmup_steps) if wmax_warmup_steps is not None else None
        )
        raw_cam = str(channel_adapt_mode)
        self.channel_adapt_mode = "sketch_trust" if raw_cam == "sketch_apollo" else raw_cam
        self.apollo_rank = int(apollo_rank)
        is_canon_ap = self.channel_adapt_mode in ("apollo", "apollo_all2d")
        self.train_1d_adam = bool(train_1d_adam or is_canon_ap)
        self.apollo_norm_limiter = bool(apollo_norm_limiter)
        self.apollo_norm_growth_bound = float(apollo_norm_growth_bound)
        self.apollo_mini = bool(apollo_mini)
        self.apollo_proj_dist = str(apollo_proj_dist)
        self.apollo_moment_dtype = str(apollo_moment_dtype)
        self.apollo_dim_scale = bool(apollo_dim_scale)
        self.apollo_eps = float(apollo_eps) if apollo_eps is not None else (1e-6 if is_canon_ap else 1e-5)
        self.apollo_scale_clamp_mode = str(apollo_scale_clamp_mode)
        self.apollo_mom_trust_ratio = float(apollo_mom_trust_ratio)
        self.apollo_layer_trust_cap: float | None = (
            float(apollo_layer_trust_cap) if apollo_layer_trust_cap is not None else None
        )
        self.apollo_mom_align = bool(apollo_mom_align)
        self.apollo_row_step_cap = bool(apollo_row_step_cap)
        self.apollo_vocab_rmsprop = bool(apollo_vocab_rmsprop)
        resolved_scale_type = (
            ("tensor" if self.apollo_mini else "channel")
            if apollo_scale_type is None
            else str(apollo_scale_type)
        )
        self.apollo_scale_type = resolved_scale_type
        self.apollo_scale = (
            (128.0 if (self.apollo_mini or resolved_scale_type == "tensor") else 1.0)
            if apollo_scale is None
            else float(apollo_scale)
        )
        self.apollo_update_proj_gap = int(apollo_update_proj_gap)
        self.apollo_nl_gamma = float(apollo_nl_gamma)
        self.apollo_scale_front = bool(apollo_scale_front)
        self.apollo_disable_nl = bool(apollo_disable_nl)
        self.apollo_force_row_step_cap = bool(apollo_force_row_step_cap)
        self.quant_noise_mode = str(quant_noise_mode)
        self.head_fp16 = bool(head_fp16 or self.quant_noise_mode == "var_precision")
        self.td_lr = float(td_lr)
        self.td_gamma = float(td_gamma)
        self.td_rho = float(td_rho)
        self.td_tau_r = float(td_tau_r)
        self.td_alpha_max = float(td_alpha_max)
        self.skip_hop_blocks = int(skip_hop_blocks)
        self.skip_recompute = bool(skip_recompute)
        self._base_rescale_interval = int(rescale_interval)
        self.last_rounding_variance: float = 0.0
        self.last_update_sq_norm: float = 0.0
        self.last_noise_to_step_ratio: float = 0.0
        self.last_step_to_ulp_ratio: float = 0.0
        self._ulp_sq_accum: float = 0.0
        self._round_var_acc_t: Tensor | None = None
        self._upd_sq_acc_t: Tensor | None = None
        self._nsr_ema: float = 0.0
        self._ln_adam_state: dict[nn.Parameter, dict[str, Any]] = {}
        self._anneal_progress: float = 0.0
        self._manual_anneal_progress: float | None = None
        self.seed = int(seed)
        self._sr_round_seed_offset: int = 0
        self._step_counter = 0
        self._sdfa_seed_cache: dict[tuple[int, ...], Tensor] = {}
        self._step_sdfa_sub_cache: Tensor | None = None

        self.layers: list[nn.Linear] = []
        self._layer_names: list[str] = []
        self._untied_embeddings: list[nn.Embedding] = []
        self._untied_embedding_names: list[str] = []
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                self.layers.append(module)
                self._layer_names.append(name or f"linear_{len(self.layers) - 1}")
        self._layer_to_idx: dict[nn.Linear, int] = {l: i for i, l in enumerate(self.layers)}

        if not self.layers:
            raise ValueError("Model must contain at least one nn.Linear layer")

        if _FLOAT8_E5M2 is not None and self.float_dtype == _FLOAT8_E5M2:
            if any(p.device.type == "mps" for p in model.parameters()):
                raise RuntimeError(
                    "torch.float8_e5m2 is not supported on MPS; use torch.float8_e4m3fn or CPU"
                )

        if self.bit_rate_mode == "exp":
            self._rate_sum: float = sum(2.0 ** (-j) for j in range(self.word_bits))
        else:
            self._rate_sum = float(self.word_bits)

        params: list[nn.Parameter] = []
        seen_pids: set[int] = set()
        for layer in self.layers:
            if id(layer.weight) not in seen_pids:
                params.append(layer.weight)
                seen_pids.add(id(layer.weight))
            if layer.bias is not None and id(layer.bias) not in seen_pids:
                params.append(layer.bias)
                seen_pids.add(id(layer.bias))
        for _emb_name, module in model.named_modules():
            if isinstance(module, nn.Embedding) and id(module.weight) not in seen_pids:
                self._untied_embeddings.append(module)
                self._untied_embedding_names.append(_emb_name or f"embedding_{len(self._untied_embeddings) - 1}")
                params.append(module.weight)
                seen_pids.add(id(module.weight))
        self._emb_to_slot: dict[nn.Embedding, int] = {
            emb: len(self.layers) + ei for ei, emb in enumerate(self._untied_embeddings)
        }

        super().__init__(
            params,
            {
                "flip_prob": self.flip_prob,
                "ulp_step": self.ulp_step,
                "lr": self.lr,
                "weight_decay": self.weight_decay,
            },
        )

        if freeze_autograd:
            for p in params:
                p.requires_grad_(False)

        is_gpt_neox = _is_gpt_neox_causal_lm(model)
        self._layernorms: list[nn.LayerNorm] = []
        self._layernorm_names: list[str] = []
        if is_gpt_neox:
            gnx = model.gpt_neox  # type: ignore[attr-defined]
            for blk in gnx.layers:  # type: ignore[attr-defined]
                for no_gate_lyr in (
                    blk.attention.query_key_value,
                    blk.attention.dense,
                    blk.mlp.dense_4h_to_h,
                ):
                    if not hasattr(no_gate_lyr, "_ap_no_gate"):
                        no_gate_lyr._ap_no_gate = True  # type: ignore[attr-defined]
            gnx_head = _get_gpt_neox_head(model)
            if gnx_head is not None and not hasattr(gnx_head, "_ap_no_gate"):
                gnx_head._ap_no_gate = True  # type: ignore[attr-defined]
        for ln_name, mod in model.named_modules():
            if isinstance(mod, nn.LayerNorm):
                self._layernorms.append(mod)
                self._layernorm_names.append(ln_name or f"layernorm_{len(self._layernorms) - 1}")
                if freeze_autograd:
                    for p_ln in mod.parameters():
                        p_ln.requires_grad_(False)
        self._pending_ln_grads: dict[nn.LayerNorm, tuple[Tensor, Tensor | None]] = {}
        self._ln_rngs: dict[nn.Parameter, torch.Generator] = {}
        self._ln_rng_base_seeds: dict[nn.Parameter, int] = {}

        from .models import (
            CausalTransformer,
            LeakyRNN,
            MLPMixer,
            MinGRU,
            ResMLP,
            SequenceTransformer,
        )

        is_known_builtin = (
            is_gpt_neox
            or isinstance(
                model,
                (CausalTransformer, LeakyRNN, MLPMixer, MinGRU, ResMLP, SequenceTransformer),
            )
            or (
                isinstance(model, nn.Sequential)
                and len(self.layers) >= 2
                and all(
                    self.layers[k + 1].in_features == self.layers[k].out_features
                    for k in range(len(self.layers) - 1)
                )
            )
        )
        self._effective_ndfa_granularity: str = (
            "layer"
            if (self.ndfa_granularity == "module" and not is_known_builtin)
            else self.ndfa_granularity
        )

        # Forward cache: stores (cached_x_in, cached_gate_or_z_out)
        self._cache: dict[nn.Linear, tuple[Tensor, Tensor]] = {}
        self._emb_cache: dict[nn.Embedding, tuple[Tensor, Tensor | None]] = {}
        self._ln_rstd_cache: dict[nn.LayerNorm, Tensor] = {}
        self._skip_boundary_cache: dict[int, Tensor] = {}
        self._recompute_capture_active: bool = False
        self._intra_block_layers: set[nn.Linear] = set()
        self._intra_block_lns: set[nn.LayerNorm] = set()
        self._ln_block_meta: dict[nn.LayerNorm, tuple[int, int, bool, bool]] = {}
        self._final_ln_mod: nn.LayerNorm | None = None
        self._skip_blocks_list: list[nn.Module] = []
        self._can_skip_recompute: bool = False
        if is_gpt_neox:
            gnx = model.gpt_neox  # type: ignore[attr-defined]
            self._final_ln_mod = gnx.final_layer_norm  # type: ignore[assignment]
            self._skip_blocks_list = list(gnx.layers)  # type: ignore[arg-type]
            n_b = len(self._skip_blocks_list)
            for bi_b, blk_b in enumerate(self._skip_blocks_list):
                self._intra_block_layers.update(
                    (
                        blk_b.attention.query_key_value,  # type: ignore[union-attr]
                        blk_b.attention.dense,  # type: ignore[union-attr]
                        blk_b.mlp.dense_h_to_4h,  # type: ignore[union-attr]
                        blk_b.mlp.dense_4h_to_h,  # type: ignore[union-attr]
                    )
                )
                use_par_b = bool(getattr(blk_b, "use_parallel_residual", True))
                self._intra_block_lns.add(blk_b.input_layernorm)  # type: ignore[arg-type]
                self._intra_block_lns.add(blk_b.post_attention_layernorm)  # type: ignore[arg-type]
                self._ln_block_meta[blk_b.input_layernorm] = (bi_b, n_b, False, use_par_b)  # type: ignore[index]
                self._ln_block_meta[blk_b.post_attention_layernorm] = (bi_b, n_b, True, use_par_b)  # type: ignore[index]
            self._can_skip_recompute = bool(
                self.feedback_mode == "skip_sdfa" and self.parallel_mode == "none" and n_b >= 1
            )
        elif isinstance(model, CausalTransformer):
            self._skip_blocks_list = list(model.blocks)
            for blk_b in self._skip_blocks_list:
                self._intra_block_layers.update(
                    m_sub for m_sub in blk_b.modules() if isinstance(m_sub, nn.Linear)
                )
            self._can_skip_recompute = bool(
                self.feedback_mode == "skip_sdfa"
                and self.parallel_mode == "none"
                and len(self._skip_blocks_list) >= 1
            )
        self._precomputed_emb_errors: dict[nn.Embedding, Tensor] = {}
        self._last_input_seq_shape: tuple[int, int] | None = None
        self._dedup_entries: dict[
            tuple[int, tuple[int, ...], torch.dtype],
            tuple[int, weakref.ref[Tensor], Tensor],
        ] = {}
        self._ndfa_post_acts: dict[nn.Linear, Tensor] = {}
        self._recurrent_seq_cache: dict[nn.Linear, list[tuple[Tensor, Tensor]]] = {}
        self._recurrent_gate_traces: dict[nn.Linear, tuple[Tensor, object]] = {}
        self._layer_bias_grads: dict[int, Tensor] = {}
        self._trace_fp16_buf: dict[nn.Linear, tuple[Tensor, Tensor]] = {}
        self._pipeline_fifo: dict[int, deque[dict[str, object]]] = {}
        self._pipeline_boundary: dict[int, Tensor | None] = {}
        self._pending_fused_out: dict[int, tuple[Tensor, Tensor | None, bool]] = {}
        self._skip_act_id: dict[int, int] = {}
        self._orig_fp8_flags: list[tuple[FP8Linear, bool, bool, str]] = []
        self._orig_module_forwards: list[tuple[nn.Module, object]] = []
        self._orig_model_forward: object | None = None
        self._streaming_executor: ThreadPoolExecutor | None = None
        self._last_logits: Tensor | None = None
        self._last_target_idx: Tensor | None = None
        self._capture_enabled = True
        self._hooks = (
            [
                layer.register_forward_hook(self._make_hook(idx, layer))
                for idx, layer in enumerate(self.layers)
            ]
            + [
                emb.register_forward_hook(self._make_embedding_hook(emb))
                for emb in self._untied_embeddings
            ]
            + [
                ln.register_forward_hook(self._make_layernorm_hook(ln))
                for ln in self._layernorms
            ]
            + (
                [
                    blk.register_forward_pre_hook(self._make_skip_block_prehook(bi, len(self._skip_blocks_list)))
                    for bi, blk in enumerate(self._skip_blocks_list)
                ]
                if self._can_skip_recompute
                else []
            )
        )
        if self.update_mode == "stochastic_ulp" and self.act_cache_mode != "bit1":
            for idx, layer in enumerate(self.layers):
                layer._ap_token_record = self._make_token_recorder(idx, layer)  # type: ignore[attr-defined]
                if self.feedback_mode in ("local_jacobian", *VALID_NDFA_MODES):
                    layer._ap_recurrent_record = self._make_recurrent_recorder(layer)  # type: ignore[attr-defined]

        self._routing_tables: list[Tensor | None] = []
        self._routing_dev_cache: dict[tuple[int, torch.device, torch.dtype], Tensor] = {}
        self._dev_tables_cache: dict[torch.device, dict[str, object]] = {}
        self._param_rngs: dict[nn.Parameter, torch.Generator] = {}
        self._ndfa_bank: NDFASurrogateBank | None = None
        if self.feedback_mode in VALID_NDFA_MODES:
            self._ndfa_bank = NDFASurrogateBank(
                mode=self.feedback_mode,
                rank=self.ndfa_rank,
                out_dim=int(self.layers[-1].out_features),
                float_dtype=self.float_dtype,
                signed_dtype=self.signed_dtype,
                mag_mask=self._mag_mask,
                max_finite=self._max_finite,
                word_bits=self.word_bits,
                act=self.ndfa_act,
                leaky_slope=self.leaky_slope,
                lr_mult=self.ndfa_lr_mult,
                ortho_mode=self.ndfa_ortho_mode,
                ns_steps=self.ndfa_ns_steps,
                ortho_interval=self.ortho_interval,
                ortho_max_dim=self.ortho_max_dim,
                head_mode=self.ndfa_head_mode,
                subspace_dim=self.ndfa_subspace_dim,
                scale_mult=(4.0 if self.word_bits == 8 else self.scale_mult),
                bias_w_max=(2.0 if self.word_bits == 8 else self.bias_w_max),
                kernel_backend=self.kernel_backend,
                seed=self.seed,
            )
        self._td_ndfa_bank: TDNDFASurrogateBank | None = None
        if self.feedback_mode == "td_ndfa":
            td_n_blk = 0
            td_d_hid = 0
            if _is_gpt_neox_causal_lm(self.model):
                td_n_blk = len(self.model.gpt_neox.layers)  # type: ignore[arg-type]
                td_d_hid = int(self.model.gpt_neox.embed_in.embedding_dim)  # type: ignore[union-attr]
            elif hasattr(self.model, "blocks") and hasattr(self.model, "embed_dim"):
                td_n_blk = len(self.model.blocks)  # type: ignore[arg-type]
                td_d_hid = int(self.model.embed_dim)  # type: ignore[arg-type]
            if td_n_blk >= 1 and td_d_hid >= 1:
                dev0 = self.layers[0].weight.device if self.layers else torch.device("cpu")
                self._td_ndfa_bank = TDNDFASurrogateBank(
                    n_blocks=td_n_blk,
                    hidden_dim=td_d_hid,
                    rank=self.ndfa_rank,
                    lr_td=self.td_lr,
                    gamma=self.td_gamma,
                    rho=self.td_rho,
                    tau_r=self.td_tau_r,
                    alpha_max=self.td_alpha_max,
                    device=dev0,
                    seed=self.seed,
                )

        self._last_step_flips_t: Tensor = torch.zeros((), dtype=torch.int64)
        self._last_step_loss_t: Tensor | None = None
        self.last_step_total_bits: int = 0
        self.last_cache_bytes: int = 0
        self.last_physical_cache_bytes: int = 0

        self._init_float_states()
        self._build_routing_tables()
        self._setup_forward_mode_wrappers()

    def _get_device_tables(self, device: torch.device) -> dict[str, object]:
        cached = self._dev_tables_cache.get(device)
        if cached is not None:
            return cached

        tables: dict[str, object] = {
            "mag_mask_t": torch.tensor(self._mag_mask, device=device, dtype=self.signed_dtype),
            "sign_mask_t": torch.tensor(self._sign_mask, device=device, dtype=self.signed_dtype),
            "fp16_mag_mask_t": torch.tensor(
                int(FLOAT_DTYPE_INFO[torch.float16]["mag_mask"]),
                device=device,
                dtype=torch.int16,
            ),
            "mag_mask_i8": torch.tensor(0x7F, device=device, dtype=torch.int8),
            "mag_mask_i16": torch.tensor(0x7FFF, device=device, dtype=torch.int16),
            "mag_mask_i32": torch.tensor(0x7FFFFFFF, device=device, dtype=torch.int32),
            "zero_i64": torch.zeros((), device=device, dtype=torch.int64),
        }
        if self.update_mode == "bitflip" and self.bit_rate_mode == "exp":
            if self.word_bits <= 16:
                slots: list[int] = []
                for j in range(self.word_bits):
                    slots.extend([j] * (1 << (self.word_bits - 1 - j)))
                tables["slot_shifts"] = torch.tensor(
                    slots, device=device, dtype=self.signed_dtype
                )
            else:
                rates = torch.tensor(
                    [2.0 ** (-j) for j in range(self.word_bits)],
                    device=device,
                    dtype=torch.float32,
                )
                cdf = torch.cumsum(rates / rates.sum(), dim=0)
                cdf[-1] = 1.0
                tables["exp_cdf"] = cdf

        self._dev_tables_cache[device] = tables
        return tables

    def _compress_activation(self, x: Tensor, *, layer_idx: int = 0) -> Tensor:
        x_d = x.detach()
        if self.update_mode != "stochastic_ulp" or self.act_cache_mode == "float":
            return x_d
        if self.act_cache_mode == "fp16":
            return (
                x_d
                if x_d.dtype == torch.float16
                else x_d.clamp(-65504.0, 65504.0).to(torch.float16)
            )
        if self.act_cache_mode == "fp8":
            if _FLOAT8_E4M3FN is None:
                return x_d
            act_sr_off = self._sr_round_seed_offset * 7919 if self.act_quant_mode == "sr_ulp" else 0
            seed_step = (
                self.seed + act_sr_off + 1009 * int(layer_idx) + int(self._step_counter) * 131 + 17
            ) & 0x7FFFFFFF
            if self.act_scale_mode == "token_e8m0" and x_d.ndim == 2 and x_d.numel() > 0:
                amax = float(x_d.abs().max().item())
                if amax > 1e-8:
                    exp = math.ceil(math.log2(amax / 224.0))
                    base_scale = float(2.0 ** exp)
                else:
                    base_scale = 1.0
                act_rs = _compute_row_e8m0_shifts(x_d.float(), base_scale).to(
                    device=x_d.device, dtype=torch.int8
                )
                inv_row_sc = (1.0 / base_scale) * torch.exp2(-act_rs.float()).unsqueeze(1)
                x_pre_q = (x_d.float() * inv_row_sc).clamp(-448.0, 448.0).to(torch.float16)
                q = quantize_fp8_activation(
                    x_pre_q,
                    x_scale=1.0,
                    quant_mode=self.act_quant_mode,
                    seed_step=seed_step,
                    backend=self.kernel_backend,
                )
                q._ap_scale = base_scale  # type: ignore[attr-defined]
                q._ap_row_shift = act_rs  # type: ignore[attr-defined]
                return q
            if self.act_scale_mode == "none":
                x_scale = 1.0
            elif self.act_scale_mode == "rms_fixed":
                x_scale = 1.0 / max(self.act_prescale, 1e-6)
            else:
                q, sc_t = quantize_fp8_activation_dynamic(
                    x_d,
                    quant_mode=self.act_quant_mode,
                    seed_step=seed_step,
                    backend=self.kernel_backend,
                )
                q._ap_scale_t = sc_t  # type: ignore[attr-defined]
                return q
            if self.act_quant_mode == "rtn" and x_scale == 1.0:
                if (
                    x_d.device.type == "mps"
                    and x_d.dtype == torch.float16
                    and x_d.numel() >= 256
                    and self.kernel_backend != "torch"
                    and is_metal_available()
                ):
                    q = quantize_fp8_activation(
                        x_d,
                        x_scale=1.0,
                        quant_mode="rtn",
                        seed_step=0,
                        backend=self.kernel_backend,
                    )
                else:
                    q = x_d.clamp(-448.0, 448.0).to(_FLOAT8_E4M3FN)
            else:
                q = quantize_fp8_activation(
                    x_d,
                    x_scale=x_scale,
                    quant_mode=self.act_quant_mode,
                    seed_step=seed_step,
                    backend=self.kernel_backend,
                )
            if x_scale != 1.0:
                q._ap_scale = x_scale  # type: ignore[attr-defined]
            return q
        # act_cache_mode == "bit1": pack (x > x_thresh) into uint32 words (32 bits/word)
        return metal_pack_activations_bit1(x_d, thresh=self.x_thresh)

    def _compress_activation_dedup(
        self, orig_tensor: Tensor, x_flat: Tensor, *, layer_idx: int = 0
    ) -> Tensor:
        if not self.dedup_act_cache:
            return self._compress_activation(x_flat, layer_idx=layer_idx)
        owner = orig_tensor._base if orig_tensor._base is not None else orig_tensor
        ver = int(owner._version)
        key = (int(orig_tensor.data_ptr()), tuple(x_flat.shape), x_flat.dtype)
        hit = self._dedup_entries.get(key)
        if hit is not None:
            hit_ver, hit_ref, hit_cached = hit
            ref_obj = hit_ref()
            if ref_obj is not None and hit_ver == ver and int(ref_obj._version) == ver:
                return hit_cached
        cached = self._compress_activation(x_flat, layer_idx=layer_idx)
        self._dedup_entries[key] = (ver, weakref.ref(owner), cached)
        return cached

    def _pack_gate_if_needed(self, gate_bool: Tensor) -> Tensor:
        if self.gate_pack_mode not in ("bit1", "bit2") or gate_bool.numel() == 0 or self.gate_mode == "none":
            return gate_bool
        if gate_bool.dtype == torch.uint32:
            return gate_bool
        if self.gate_pack_mode == "bit2" or self.gate_mode in ("gelu", "silu"):
            return metal_pack_activations_bit2(
                gate_bool.to(torch.float16), gate_mode=self.gate_mode, leaky_slope=self.leaky_slope
            )
        return metal_pack_activations_bit1(gate_bool.to(torch.float16), thresh=0.5)

    def _make_recurrent_recorder(self, layer: nn.Linear):
        layer_idx = self._layer_to_idx.get(layer, 0)

        def _record(
            x_summary: Tensor,
            gate_bool: Tensor,
            g_mean: Tensor | None,
            g_ema: object | None,
        ) -> None:
            if not (self._capture_enabled and layer.training):
                return
            x_cached = self._compress_activation(x_summary.detach(), layer_idx=layer_idx)
            gate_c = self._pack_gate_if_needed(gate_bool.detach())
            self._cache[layer] = (x_cached, gate_c)
            if g_mean is not None and g_ema is not None:
                if isinstance(g_ema, tuple):
                    self._recurrent_gate_traces[layer] = (
                        g_mean.detach(),
                        tuple(
                            t.detach() if isinstance(t, Tensor) else t
                            for t in g_ema
                        ),
                    )
                elif isinstance(g_ema, Tensor):
                    self._recurrent_gate_traces[layer] = (g_mean.detach(), g_ema.detach())

        return _record

    def _make_token_recorder(self, idx: int, layer: nn.Linear):
        no_gate = bool(getattr(layer, "_ap_no_gate", False))

        def _record(tok_ids: Tensor, z_out: Tensor, token_scale: float) -> None:
            if not (self._capture_enabled and layer.training):
                return
            tok_i32 = tok_ids.detach().reshape(-1).to(torch.int32)
            tok_i32._ap_is_token_ids = True  # type: ignore[attr-defined]
            tok_i32._ap_token_scale = float(token_scale)  # type: ignore[attr-defined]
            z_flat = z_out.detach().reshape(-1, z_out.shape[-1])
            if no_gate or self.gate_mode == "none":
                gate_cached = torch.empty(0, device=z_flat.device, dtype=torch.bool)
            elif self.gate_mode in ("relu", "leaky_relu", "gelu", "silu"):
                if self.gate_mode in ("gelu", "silu") and self.gate_pack_mode != "bit1":
                    gate_cached = metal_pack_activations_bit2(
                        z_flat, gate_mode=self.gate_mode, leaky_slope=self.leaky_slope
                    )
                elif self.gate_pack_mode == "bit2":
                    gate_cached = metal_pack_activations_bit2(
                        z_flat, gate_mode=self.gate_mode, leaky_slope=self.leaky_slope
                    )
                elif self.gate_pack_mode == "bit1":
                    gate_cached = metal_pack_activations_bit1(z_flat, thresh=0.0)
                else:
                    gate_cached = z_flat > 0.0
            else:
                gate_cached = torch.empty(0, device=z_flat.device, dtype=torch.bool)
            self._cache[layer] = (tok_i32, gate_cached)
            if (
                self.feedback_mode in VALID_NDFA_MODES
                and self._effective_ndfa_granularity == "layer"
            ):
                if no_gate or self.gate_mode == "none":
                    h_post = z_flat
                elif self.gate_mode == "gelu":
                    h_post = F.gelu(z_flat)
                elif self.gate_mode == "silu":
                    h_post = F.silu(z_flat)
                elif self.gate_mode == "leaky_relu":
                    h_post = F.leaky_relu(z_flat, negative_slope=self.leaky_slope)
                else:
                    h_post = F.relu(z_flat)
                self._ndfa_post_acts[layer] = self._compress_activation(h_post, layer_idx=idx)

        return _record

    @staticmethod
    def _skip_chunk_ranges(n_blk: int, hop_k: int) -> list[tuple[int, int]]:
        """Partition ``n_blk`` blocks into contiguous chunks of up to ``hop_k`` aligned from top."""
        k = max(1, int(hop_k))
        ranges: list[tuple[int, int]] = []
        c1 = n_blk
        while c1 > 0:
            c0 = max(0, c1 - k)
            ranges.append((c0, c1))
            c1 = c0
        ranges.reverse()
        return ranges

    @staticmethod
    def _skip_block_chunk_start(bi: int, n_blk: int, hop_k: int) -> int:
        """Return the start block index ``c0`` of the chunk containing block ``bi``."""
        k = max(1, int(hop_k))
        if k <= 1:
            return bi
        rem = n_blk % k
        if rem > 0 and bi < rem:
            return 0
        return rem + ((bi - rem) // k) * k

    def _is_ln_rstd_needed(self, ln: nn.LayerNorm) -> bool:
        fb = self.feedback_mode
        if fb in ("dfa_sign", "drtp_sign", "dfa_gauss", "routed"):
            return False
        if fb in VALID_NDFA_MODES:
            return self.ndfa_top_anchor and (ln is self._final_ln_mod)
        if fb == "skip_sdfa" and ln in self._ln_block_meta:
            bi, n_blk, is_post, use_par = self._ln_block_meta[ln]
            c0 = self._skip_block_chunk_start(bi, n_blk, self.skip_hop_blocks)
            need_ig = (bi > c0) or (bi == 0 and bool(self._untied_embeddings))
            if is_post and not use_par:
                return True
            return need_ig
        return True

    def _make_skip_block_prehook(self, bi: int, n_blk: int):
        def _prehook(module: nn.Module, inputs: tuple[Tensor, ...]) -> None:
            if not (
                self.skip_recompute
                and self._can_skip_recompute
                and self._capture_enabled
                and module.training
                and not self._recompute_capture_active
                and self.update_mode == "stochastic_ulp"
            ):
                return
            if not inputs:
                return
            if bi != self._skip_block_chunk_start(bi, n_blk, self.skip_hop_blocks):
                return
            h_in = inputs[0].detach()
            if h_in.ndim == 3:
                self._last_input_seq_shape = (int(h_in.shape[0]), int(h_in.shape[1]))
            h_flat = h_in.reshape(-1, h_in.shape[-1]) if h_in.ndim > 2 else h_in
            self._skip_boundary_cache[bi] = self._compress_activation(h_flat, layer_idx=10000 + bi)

        return _prehook

    def _make_layernorm_hook(self, ln: nn.LayerNorm):
        def _hook(module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor) -> None:
            if not (
                self._capture_enabled
                and module.training
                and self.update_mode == "stochastic_ulp"
                and self.act_cache_mode != "bit1"
            ):
                return
            if (
                self.skip_recompute
                and self._can_skip_recompute
                and not self._recompute_capture_active
                and ln in self._intra_block_lns
            ):
                return
            if not self._is_ln_rstd_needed(ln):
                return
            x0 = inputs[0].detach()
            if x0.ndim > 2:
                x0 = x0.reshape(-1, x0.shape[-1])
            var, _ = torch.var_mean(x0.float(), dim=-1, correction=0, keepdim=True)
            self._ln_rstd_cache[ln] = torch.rsqrt(var + float(ln.eps)).to(torch.float16)

        return _hook

    def _make_embedding_hook(self, emb: nn.Embedding):
        def _hook(module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor) -> None:
            if not (self._capture_enabled and module.training):
                return
            inp = inputs[0]
            if inp.ndim >= 2:
                self._last_input_seq_shape = (int(inp.shape[0]), int(inp.shape[1]))
            tok_ids = inp.detach().reshape(-1).to(torch.int32)
            pa: Tensor | None = None
            if self.feedback_mode in VALID_NDFA_MODES and self.act_cache_mode != "bit1":
                pa = self._compress_activation(
                    output.detach().reshape(-1, emb.embedding_dim),
                    layer_idx=self._emb_to_slot[emb],
                )
            self._emb_cache[emb] = (tok_ids, pa)

        return _hook

    def _make_hook(self, idx: int, layer: nn.Linear):
        is_last = idx == len(self.layers) - 1
        no_gate = bool(getattr(layer, "_ap_no_gate", False))

        def _hook(module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor) -> None:
            if not (self._capture_enabled and module.training):
                self._pending_fused_out.pop(id(layer), None)
                return
            if (
                self.skip_recompute
                and self._can_skip_recompute
                and not self._recompute_capture_active
                and layer in self._intra_block_layers
            ):
                self._pending_fused_out.pop(id(layer), None)
                return
            orig_in = inputs[0]
            if orig_in.ndim == 3:
                self._last_input_seq_shape = (int(orig_in.shape[0]), int(orig_in.shape[1]))
            x_in_raw = orig_in.detach()
            z_out_raw = output.detach()
            if x_in_raw.ndim > 2:
                x_in_raw = x_in_raw.reshape(-1, x_in_raw.shape[-1])
            if z_out_raw.ndim > 2:
                z_out_raw = z_out_raw.reshape(-1, z_out_raw.shape[-1])
            pending = self._pending_fused_out.pop(id(layer), None)
            if self.update_mode == "stochastic_ulp":
                act_already_applied = False
                if pending is not None:
                    _, gate_u32_pre, act_already_applied = pending
                else:
                    gate_u32_pre = None

                if is_last:
                    self._last_logits = z_out_raw
                    gate_cached = torch.empty(0, device=z_out_raw.device, dtype=torch.bool)
                elif no_gate or self.gate_mode == "none":
                    gate_cached = torch.empty(0, device=z_out_raw.device, dtype=torch.bool)
                elif gate_u32_pre is not None and self.gate_pack_mode == "bit1":
                    gate_cached = gate_u32_pre
                elif gate_u32_pre is not None:
                    gate_cached = (
                        metal_unpack_activations_bit1(gate_u32_pre, z_out_raw.shape[-1], torch.float16)
                        > 0.5
                    )
                elif self.gate_mode in ("relu", "leaky_relu", "gelu", "silu"):
                    if self.gate_pack_mode == "bit2" or (
                        self.gate_mode in ("gelu", "silu") and self.gate_pack_mode != "bit1"
                    ):
                        gate_cached = metal_pack_activations_bit2(
                            z_out_raw, gate_mode=self.gate_mode, leaky_slope=self.leaky_slope
                        )
                    elif self.gate_pack_mode == "bit1":
                        gate_cached = metal_pack_activations_bit1(z_out_raw, thresh=0.0)
                    else:
                        gate_cached = z_out_raw > 0.0
                else:
                    gate_cached = torch.empty(0, device=z_out_raw.device, dtype=torch.bool)

                if layer in self._cache and self.recurrent_mode != "last":
                    prev_x, prev_g = self._cache[layer]
                    if (
                        self.recurrent_mode == "trace"
                        and prev_x.shape[0] == x_in_raw.shape[0]
                        and self.act_cache_mode != "bit1"
                    ):
                        # O(1) constant temporal memory eligibility trace across time T (kept in fp16 until step)
                        prev_gf_init = (
                            (
                                metal_unpack_activations_bit1(prev_g, z_out_raw.shape[-1], torch.float16)
                                > 0.5
                            ).to(torch.float16)
                            if prev_g.dtype == torch.uint32
                            else prev_g.to(torch.float16)
                        )
                        prev_sc_f, prev_sc_t = self._x_scale_arg(prev_x)
                        prev_x_f16 = (
                            prev_x.float() * prev_sc_t.to(device=prev_x.device, dtype=torch.float32)
                        ).to(torch.float16) if prev_sc_t is not None else (prev_x.to(torch.float16) * prev_sc_f)
                        prev_xf, prev_gf = self._trace_fp16_buf.get(
                            layer, (prev_x_f16, prev_gf_init)
                        )
                        blended = (
                            self.trace_decay * prev_xf
                            + (1.0 - self.trace_decay) * x_in_raw.to(torch.float16)
                        )
                        cur_gf = (
                            (
                                metal_unpack_activations_bit1(gate_cached, z_out_raw.shape[-1], torch.float16)
                                > 0.5
                            ).to(torch.float16)
                            if gate_cached.dtype == torch.uint32
                            else gate_cached.to(torch.float16)
                        )
                        if cur_gf.numel() > 0 and prev_gf.numel() == cur_gf.numel():
                            g_blend = (
                                self.trace_decay * prev_gf
                                + (1.0 - self.trace_decay) * cur_gf
                            )
                            self._trace_fp16_buf[layer] = (blended, g_blend)
                            gate_out = self._pack_gate_if_needed(g_blend >= 0.5)
                        else:
                            self._trace_fp16_buf[layer] = (blended, prev_gf)
                            gate_out = gate_cached
                        x_cached = self._compress_activation(blended, layer_idx=idx)
                        self._cache[layer] = (x_cached, gate_out)
                    elif self.recurrent_mode == "concat":
                        x_cached = self._compress_activation_dedup(orig_in, x_in_raw, layer_idx=idx)
                        if layer not in self._recurrent_seq_cache:
                            self._recurrent_seq_cache[layer] = [(prev_x, prev_g)]
                        self._recurrent_seq_cache[layer].append((x_cached, gate_cached))
                        self._cache[layer] = (x_cached, gate_cached)
                    else:
                        x_cached = self._compress_activation_dedup(orig_in, x_in_raw, layer_idx=idx)
                        self._cache[layer] = (x_cached, gate_cached)
                else:
                    x_cached = self._compress_activation_dedup(orig_in, x_in_raw, layer_idx=idx)
                    if self.recurrent_mode == "trace" and not _is_gpt_neox_causal_lm(self.model):
                        from .models import CausalTransformer, MLPMixer, ResMLP, SequenceTransformer

                        if not isinstance(
                            self.model,
                            (CausalTransformer, MLPMixer, ResMLP, SequenceTransformer, nn.Sequential),
                        ):
                            g_init = (
                                (
                                    metal_unpack_activations_bit1(gate_cached, z_out_raw.shape[-1], torch.float16)
                                    > 0.5
                                ).to(torch.float16)
                                if gate_cached.dtype == torch.uint32
                                else gate_cached.to(torch.float16)
                            )
                            self._trace_fp16_buf[layer] = (
                                x_in_raw.to(torch.float16),
                                g_init,
                            )
                    self._cache[layer] = (x_cached, gate_cached)
                if (
                    self.feedback_mode in VALID_NDFA_MODES
                    and self._effective_ndfa_granularity == "layer"
                    and (not is_last)
                    and not isinstance(self.model, nn.Sequential)
                ):
                    if act_already_applied or no_gate or self.gate_mode == "none":
                        h_post = z_out_raw
                    elif self.gate_mode == "gelu":
                        h_post = F.gelu(z_out_raw)
                    elif self.gate_mode == "silu":
                        h_post = F.silu(z_out_raw)
                    elif self.gate_mode == "leaky_relu":
                        h_post = F.leaky_relu(z_out_raw, negative_slope=self.leaky_slope)
                    else:
                        h_post = F.relu(z_out_raw)
                    self._ndfa_post_acts[layer] = self._compress_activation(h_post, layer_idx=idx)
            else:
                self._cache[layer] = (x_in_raw, z_out_raw)

        return _hook

    def _setup_forward_mode_wrappers(self) -> None:
        self._restore_forward_mode_wrappers()
        if self.forward_mode in ("standard", "fused", "fused_epilogue"):
            enable_fused = self.forward_mode in ("fused", "fused_epilogue")
            for layer in self.layers:
                if isinstance(layer, FP8Linear):
                    self._orig_fp8_flags.append(
                        (
                            layer,
                            layer.use_metal_forward,
                            layer.use_fused_forward,
                            layer.kernel_backend,
                        )
                    )
                    layer.use_metal_forward = enable_fused
                    layer.use_fused_forward = enable_fused
                    if enable_fused:
                        layer.kernel_backend = self.kernel_backend

        if self.forward_mode == "fused_epilogue" and self.update_mode == "stochastic_ulp":
            # Map Sequential Linear -> ReLU/LeakyReLU pairs when present
            seq_pair: dict[nn.Linear, tuple[nn.Module, str, float]] = {}
            if isinstance(self.model, nn.Sequential):
                mods = list(self.model)
                for i in range(len(mods) - 1):
                    m0, m1 = mods[i], mods[i + 1]
                    if isinstance(m0, nn.Linear) and m0 in self._layer_to_idx:
                        if isinstance(m1, nn.ReLU):
                            seq_pair[m0] = (m1, "relu", 0.0)
                        elif isinstance(m1, nn.LeakyReLU):
                            seq_pair[m0] = (m1, "leaky_relu", float(m1.negative_slope))

            for idx, layer in enumerate(self.layers):
                is_last = idx == len(self.layers) - 1
                no_gate = bool(getattr(layer, "_ap_no_gate", False))
                pair = seq_pair.get(layer)
                act_mod: nn.Module | None = pair[0] if pair is not None else None
                act_mode = pair[1] if pair is not None else "none"
                slope = pair[2] if pair is not None else float(self.leaky_slope)
                if act_mod is None and not isinstance(layer, FP8Linear) and (is_last or no_gate or self.gate_pack_mode != "bit1"):
                    continue

                orig_layer_fwd = layer.forward
                self._orig_module_forwards.append((layer, orig_layer_fwd))

                def _make_fused_layer_fwd(
                    _orig=orig_layer_fwd,
                    _layer=layer,
                    _act_mode=act_mode,
                    _slope=slope,
                    _act_mod=act_mod,
                    _is_last=is_last,
                    _no_gate=no_gate,
                ):
                    def _fwd(x: Tensor) -> Tensor:
                        if not (_layer.training and self._capture_enabled):
                            return _orig(x)
                        if x.device.type != "mps" or not is_metal_available():
                            return _orig(x)
                        need_bit1 = (
                            (not _is_last)
                            and (not _no_gate)
                            and self.gate_mode != "none"
                            and self.gate_pack_mode == "bit1"
                        )
                        if isinstance(_layer, FP8Linear):
                            w_arg = _layer.weight.data
                            b_arg = _layer.bias.data if _layer.bias is not None else None
                            ws = float(_layer.w_scale)
                            bs = float(_layer.b_scale)
                            rs = _layer.w_row_shift
                        else:
                            st_w = self.state[_layer.weight]
                            w_arg = st_w["storage"]
                            b_arg = self.state[_layer.bias]["storage"] if _layer.bias is not None else None
                            ws = float(st_w["scale"])
                            bs = float(self.state[_layer.bias]["scale"]) if _layer.bias is not None else 1.0
                            rs = st_w.get("row_shift")
                        y, gate_u32 = metal_fused_linear_epilogue_forward(
                            x,
                            w_arg,
                            b_arg,
                            w_scale=ws,
                            b_scale=bs,
                            w_row_shift=rs,
                            act_mode=_act_mode,
                            leaky_slope=_slope,
                            need_gate_bit1=need_bit1,
                        )
                        self._pending_fused_out[id(_layer)] = (y, gate_u32, _act_mode != "none")
                        if _act_mod is not None and _act_mode != "none":
                            self._skip_act_id[id(_act_mod)] = id(y)
                        return y

                    return _fwd

                layer.forward = _make_fused_layer_fwd()  # type: ignore[method-assign]
                if act_mod is not None and act_mode != "none":
                    orig_act_fwd = act_mod.forward
                    self._orig_module_forwards.append((act_mod, orig_act_fwd))

                    def _make_fused_act_fwd(_orig=orig_act_fwd, _act_mod=act_mod):
                        def _afwd(inp: Tensor) -> Tensor:
                            expected_id = self._skip_act_id.pop(id(_act_mod), None)
                            if expected_id is not None and id(inp) == expected_id:
                                return inp
                            return _orig(inp)

                        return _afwd

                    act_mod.forward = _make_fused_act_fwd()  # type: ignore[method-assign]

        if self.depth_forward_mode == "picard":
            self._orig_model_forward = self.model.forward
            is_gnx_picard = _is_gpt_neox_causal_lm(self.model)

            def _picard_fwd(x: Tensor, *args, **kwargs):
                extra_kw = set(kwargs.keys()) - ({"use_cache"} if is_gnx_picard else set())
                if args or extra_kw:
                    return self._orig_model_forward(x, *args, **kwargs)  # type: ignore[misc]
                out = self._forward_picard(x)
                if is_gnx_picard:
                    from types import SimpleNamespace

                    return SimpleNamespace(logits=out)
                return out

            self.model.forward = _picard_fwd  # type: ignore[method-assign]

    def _restore_forward_mode_wrappers(self) -> None:
        for layer, umf, uff, kb in self._orig_fp8_flags:
            layer.use_metal_forward = umf
            layer.use_fused_forward = uff
            layer.kernel_backend = kb
        self._orig_fp8_flags.clear()
        for mod, orig_fwd in self._orig_module_forwards:
            mod.forward = orig_fwd  # type: ignore[method-assign]
        self._orig_module_forwards.clear()
        if self._orig_model_forward is not None:
            self.model.forward = self._orig_model_forward  # type: ignore[method-assign]
            self._orig_model_forward = None
        self._pending_fused_out.clear()
        self._skip_act_id.clear()

    def _init_float_states(self) -> None:
        from .models import CausalTransformer, LeakyRNN, MLPMixer, MinGRU, ResMLP, SequenceTransformer

        relax_structured_wmax = (
            self.update_mode == "stochastic_ulp"
            and self.word_bits >= 16
            and self.wmax_schedule == "none"
        )
        seen_init: set[int] = set()
        with torch.no_grad():
            for idx, layer in enumerate(self.layers):
                if id(layer.weight) in seen_init:
                    continue
                seen_init.add(id(layer.weight))
                in_dim = layer.in_features
                w = layer.weight
                use_fp16_head = (
                    self.head_fp16
                    and (self.word_bits == 8)
                    and (idx == len(self.layers) - 1)
                    and ((not isinstance(layer, FP8Linear)) or w.dtype == torch.float16)
                )
                row_shift: Tensor | None = None
                if use_fp16_head:
                    w_f = w.data.to(torch.float32)
                    init_amax = float(w_f.abs().max().item()) if w_f.numel() > 0 else 0.0
                    w_max = max(4.0, 2.5 * init_amax)
                    w_scale_override = None
                    row_shift = None
                elif isinstance(layer, FP8Linear) and w.dtype == self.float_dtype:
                    w_max = layer.w_max
                    w_scale_override: float | None = layer.w_scale
                    if (
                        self._weight_scale_mode_explicit
                        and self.weight_scale_mode == "row_e8m0"
                        and layer.w_row_shift is None
                    ):
                        w_f = w.data.to(torch.float32) * float(w_scale_override)
                        row_shift = _compute_row_e8m0_shifts(w_f, float(w_scale_override))
                        layer.w_row_shift = row_shift
                        layer.weight_scale_mode = "row_e8m0"
                        row_scales = (float(w_scale_override) * torch.exp2(row_shift.float())).unsqueeze(1)
                        w.data.copy_((w_f / row_scales).clamp(-448.0, 448.0).to(self.float_dtype))
                    else:
                        row_shift = getattr(layer, "w_row_shift", None)
                        w_f = w.data.to(torch.float32) * float(w_scale_override)
                        if row_shift is not None:
                            w_f = w_f * torch.exp2(row_shift.float()).unsqueeze(1)
                    init_amax = float(w_f.abs().max().item()) if w_f.numel() > 0 else 0.0
                    keep_fp16_unclamped = (self.word_bits >= 16 or use_fp16_head) and (
                        self._is_adaptive_moment_mode
                    )
                    if keep_fp16_unclamped:
                        w_max = max(4.0, 4.0 * init_amax)
                    elif self.wmax_schedule != "none":
                        c_ceil = max(self.wmax_mult_init, self.wmax_mult_final)
                        wmax_init = max(self.wmax_mult_init / math.sqrt(in_dim), 1.5 * init_amax)
                        wmax_ceil = max(c_ceil / math.sqrt(in_dim), 2.5 * init_amax)
                        if self.word_bits == 8 and row_shift is None:
                            target_scale = wmax_ceil / self._max_finite
                            if abs(target_scale - float(layer.w_scale)) > 1e-12:
                                w.data.copy_(
                                    (w_f / target_scale)
                                    .clamp(-self._max_finite, self._max_finite)
                                    .to(self.float_dtype)
                                )
                                layer.w_scale = target_scale
                                layer.w_max = wmax_ceil
                                w_scale_override = target_scale
                            w_max = wmax_ceil
                        else:
                            w_max = wmax_init
                else:
                    w_f = w.data.to(torch.float32)
                    init_amax = float(w_f.abs().max().item()) if w_f.numel() > 0 else 0.0
                    keep_fp16_unclamped = (self.word_bits >= 16 or use_fp16_head) and (
                        self._is_adaptive_moment_mode
                    )
                    if keep_fp16_unclamped:
                        w_max = max(4.0, 4.0 * init_amax)
                        w_scale_override = None
                    else:
                        w_max = max(
                            self.scale_mult / math.sqrt(in_dim),
                            2.0 * init_amax,
                        )
                        if relax_structured_wmax:
                            w_max = max(w_max, 4.0)
                        w_scale_override = None
                        if self.wmax_schedule != "none":
                            c_ceil = max(self.wmax_mult_init, self.wmax_mult_final)
                            wmax_init = max(self.wmax_mult_init / math.sqrt(in_dim), 1.5 * init_amax)
                            wmax_ceil = max(c_ceil / math.sqrt(in_dim), 2.5 * init_amax)
                            if self.word_bits == 8:
                                if self.weight_scale_mode == "row_e8m0":
                                    sc = float(wmax_ceil) / self._max_finite
                                    row_shift = _compute_row_e8m0_shifts(w_f, sc)
                                    w_scale_override = sc
                                    w_max = wmax_init
                                else:
                                    w_max = wmax_ceil
                            else:
                                w_max = wmax_init
                        elif self.word_bits == 8 and self.weight_scale_mode == "row_e8m0":
                            sc = float(w_max) / self._max_finite
                            row_shift = _compute_row_e8m0_shifts(w_f, sc)
                self._init_param_state(
                    w,
                    w_max,
                    self.seed + 1009 * idx,
                    scale_override=w_scale_override,
                    row_shift=row_shift,
                    dtype_override=(torch.float16 if use_fp16_head else None),
                )
                w_st = self.state[w]
                w_st["init_amax"] = init_amax
                w_st["init_w_rms"] = (
                    max(float(w_f.square().mean().sqrt().item()), 1e-4)
                    if w_f.numel() > 0
                    else 0.02
                )
                w_st["in_dim"] = in_dim
                if self.channel_adapt_mode == "row_rms_ema":
                    w_st["ema_v"] = torch.zeros(
                        (int(layer.out_features), 1), device=w.device, dtype=torch.float32
                    )
                    w_st["ema_step"] = 0
                elif self._is_canonical_apollo_mode:
                    o_d, i_d = int(layer.out_features), int(layer.in_features)
                    lname = self._layer_names[idx]
                    rk_ap = int(self.apollo_rank)
                    mom_dt = self._apollo_moment_torch_dtype
                    use_lr = is_apollo_lowrank_2d(
                        lname,
                        (o_d, i_d),
                        rk_ap,
                        include_vocab=(self.channel_adapt_mode == "apollo_all2d"),
                    )
                    if use_lr:
                        ap_right, lr_shape, norm_dim, ch_ax = apollo_proj_spec((o_d, i_d), rk_ap)
                        w_st["ap_canonical"] = True
                        w_st["ap_right"] = ap_right
                        w_st["ap_norm_dim"] = norm_dim
                        w_st["ap_ch_axis"] = ch_ax
                        w_st["ap_seed"] = (self.seed + 1009 * idx + 7) & 0x7FFFFFFF
                        w_st["ap_m"] = torch.zeros(lr_shape, device=w.device, dtype=mom_dt)
                        w_st["ap_v"] = torch.zeros(lr_shape, device=w.device, dtype=mom_dt)
                        w_st["ap_nl_prev"] = torch.full(
                            (1,), -1.0, device=w.device, dtype=torch.float32
                        )
                        w_st["ap_step"] = 0
                    else:
                        w_st["adam_canonical"] = True
                        w_st["adam_m"] = torch.zeros_like(w, dtype=mom_dt)
                        w_st["adam_v"] = torch.zeros_like(w, dtype=mom_dt)
                        w_st["adam_step"] = 0
                elif self._is_sketch_trust_mode:
                    o_d, i_d = int(layer.out_features), int(layer.in_features)
                    is_vocab_head = (idx == len(self.layers) - 1) and (o_d > 8192)
                    use_vocab_rms = is_vocab_head and self.apollo_vocab_rmsprop
                    left_ap = (o_d >= i_d) and (not is_vocab_head)
                    ch_ap = i_d if left_ap else o_d
                    d_proj_ap = o_d if left_ap else i_d
                    rk_ap = int(self.apollo_rank)
                    mom_dt = self._apollo_moment_torch_dtype
                    w_st["ap_left"] = left_ap
                    w_st["ap_is_vocab"] = is_vocab_head
                    w_st["ap_vocab_rms"] = use_vocab_rms
                    w_st["ap_d_proj"] = d_proj_ap
                    w_st["ap_seed"] = (self.seed + 1009 * idx + 777) & 0x7FFFFFFF
                    w_st["ap_mini"] = bool(self.apollo_mini)
                    if self.apollo_mini:
                        w_st["ap_v"] = torch.zeros(
                            (1, o_d if is_vocab_head else 1),
                            device=w.device,
                            dtype=torch.float32,
                        )
                    elif use_vocab_rms:
                        w_st["ap_v"] = torch.zeros((rk_ap, ch_ap), device=w.device, dtype=mom_dt)
                        w_st["ap_t_row"] = torch.zeros((ch_ap,), device=w.device, dtype=torch.int32)
                    else:
                        w_st["ap_m"] = torch.zeros((rk_ap, ch_ap), device=w.device, dtype=mom_dt)
                        w_st["ap_v"] = torch.zeros((rk_ap, ch_ap), device=w.device, dtype=mom_dt)
                    w_st["ap_step"] = 0
                elif self.channel_adapt_mode == "adamw":
                    w_st["adam_m"] = torch.zeros_like(w, dtype=torch.bfloat16)
                    w_st["adam_v"] = torch.zeros_like(w, dtype=torch.bfloat16)
                    w_st["adam_step"] = 0
                if self.wmax_schedule != "none" and self.word_bits == 8 and (not use_fp16_head) and row_shift is None:
                    wmax_init = max(self.wmax_mult_init / math.sqrt(in_dim), 1.5 * init_amax)
                    new_lim = min(self._max_finite, wmax_init / max(float(w_st["scale"]), 1e-12))
                    o_lo, o_hi = self._compute_ord_bounds_cpu(new_lim)
                    w_st["w_max"] = wmax_init
                    w_st["lim"] = new_lim
                    w_st["ord_min"] = o_lo
                    w_st["ord_max"] = o_hi
                    w_st["safe_native"] = (
                        (o_hi + self.ulp_step <= self._signed_max)
                        and (o_lo - self.ulp_step >= self._signed_min)
                    )

                if layer.bias is not None and id(layer.bias) not in seen_init:
                    seen_init.add(id(layer.bias))
                    b = layer.bias
                    if isinstance(layer, FP8Linear) and b.dtype == self.float_dtype:
                        b_max = layer.b_max
                        b_scale_override: float | None = layer.b_scale
                    else:
                        b_f = b.data.to(torch.float32)
                        b_max = max(self.bias_w_max, 2.0 * float(b_f.abs().max().item()))
                        b_scale_override = None
                    self._init_param_state(
                        b,
                        b_max,
                        self.seed + 1009 * idx + 503,
                        scale_override=b_scale_override,
                        dtype_override=(torch.float16 if use_fp16_head else None),
                    )
                    if self.train_1d_adam:
                        b_st_init = self.state[b]
                        b_mom_dt = (
                            self._apollo_moment_torch_dtype
                            if self._is_canonical_apollo_mode
                            else torch.bfloat16
                        )
                        b_st_init["b_adam_m"] = torch.zeros_like(b, dtype=b_mom_dt)
                        b_st_init["b_adam_v"] = torch.zeros_like(b, dtype=b_mom_dt)
                        b_st_init["b_adam_step"] = 0
            for ei, emb in enumerate(self._untied_embeddings):
                if id(emb.weight) in seen_init:
                    continue
                seen_init.add(id(emb.weight))
                ew = emb.weight
                row_shift_e: Tensor | None = None
                if isinstance(emb, FP8Embedding) and ew.dtype == self.float_dtype:
                    ew_max = emb.w_max
                    ew_scale_override: float | None = emb.w_scale
                    if (
                        self._weight_scale_mode_explicit
                        and self.weight_scale_mode == "row_e8m0"
                        and emb.w_row_shift is None
                    ):
                        ew_f = ew.data.to(torch.float32) * float(ew_scale_override)
                        row_shift_e = _compute_row_e8m0_shifts(ew_f, float(ew_scale_override))
                        emb.w_row_shift = row_shift_e
                        emb.weight_scale_mode = "row_e8m0"
                        row_scales = (float(ew_scale_override) * torch.exp2(row_shift_e.float())).unsqueeze(1)
                        ew.data.copy_((ew_f / row_scales).clamp(-448.0, 448.0).to(self.float_dtype))
                    else:
                        row_shift_e = getattr(emb, "w_row_shift", None)
                        ew_f = ew.data.to(torch.float32) * float(ew_scale_override)
                        if row_shift_e is not None:
                            ew_f = ew_f * torch.exp2(row_shift_e.float()).unsqueeze(1)
                else:
                    ew_f = ew.data.to(torch.float32)
                    ew_max = max(
                        4.0 if self.word_bits >= 16 else self.scale_mult,
                        2.0 * float(ew_f.abs().max().item()),
                    )
                    ew_scale_override = None
                    if self.word_bits == 8 and self.weight_scale_mode == "row_e8m0":
                        sc_e = float(ew_max) / self._max_finite
                        row_shift_e = _compute_row_e8m0_shifts(ew_f, sc_e)
                self._init_param_state(
                    ew,
                    ew_max,
                    self.seed + 1009 * (len(self.layers) + ei),
                    scale_override=ew_scale_override,
                    row_shift=row_shift_e,
                )
                ew_st = self.state[ew]
                ew_st["init_w_rms"] = (
                    max(float(ew_f.square().mean().sqrt().item()), 1e-4)
                    if ew_f.numel() > 0
                    else 0.02
                )
                if self._is_canonical_apollo_mode:
                    rk_e = int(self.apollo_rank)
                    v_e = int(emb.num_embeddings)
                    d_e = int(emb.embedding_dim)
                    mom_dt = self._apollo_moment_torch_dtype
                    if self.channel_adapt_mode == "apollo_all2d" and min(v_e, d_e) > rk_e:
                        ap_right_e, lr_shape_e, norm_dim_e, ch_ax_e = apollo_proj_spec((v_e, d_e), rk_e)
                        ew_st["ap_canonical"] = True
                        ew_st["ap_right"] = ap_right_e
                        ew_st["ap_norm_dim"] = norm_dim_e
                        ew_st["ap_ch_axis"] = ch_ax_e
                        ew_st["ap_seed"] = (self.seed + 99991 + 1009 * ei) & 0x7FFFFFFF
                        ew_st["ap_m"] = torch.zeros(lr_shape_e, device=ew.device, dtype=mom_dt)
                        ew_st["ap_v"] = torch.zeros(lr_shape_e, device=ew.device, dtype=mom_dt)
                        ew_st["ap_nl_prev"] = torch.full(
                            (1,), -1.0, device=ew.device, dtype=torch.float32
                        )
                        ew_st["ap_step"] = 0
                    else:
                        ew_st["adam_canonical"] = True
                        ew_st["adam_dense"] = True
                        ew_st["adam_m"] = torch.zeros_like(ew, dtype=mom_dt)
                        ew_st["adam_v"] = torch.zeros_like(ew, dtype=mom_dt)
                        ew_st["adam_step"] = 0
                elif self._is_sketch_trust_mode:
                    rk_e = int(self.apollo_rank)
                    v_e = int(emb.num_embeddings)
                    d_e = int(emb.embedding_dim)
                    is_vocab_e = (v_e > d_e) and self.apollo_vocab_rmsprop
                    mom_dt = self._apollo_moment_torch_dtype
                    ew_st["ap_seed"] = (self.seed + 99991 + 1009 * ei) & 0x7FFFFFFF
                    ew_st["ap_mini"] = bool(self.apollo_mini)
                    ew_st["ap_is_vocab"] = is_vocab_e
                    ew_st["ap_d_proj"] = d_e if is_vocab_e else v_e
                    if self.apollo_mini:
                        ew_st["ap_v"] = torch.zeros(
                            (1, v_e if is_vocab_e else 1), device=ew.device, dtype=torch.float32
                        )
                    elif is_vocab_e:
                        ew_st["ap_v"] = torch.zeros((rk_e, v_e), device=ew.device, dtype=mom_dt)
                        ew_st["ap_t_row"] = torch.zeros((v_e,), device=ew.device, dtype=torch.int32)
                    else:
                        ew_st["ap_m"] = torch.zeros((rk_e, d_e), device=ew.device, dtype=mom_dt)
                        ew_st["ap_v"] = torch.zeros((rk_e, d_e), device=ew.device, dtype=mom_dt)
                    ew_st["ap_step"] = 0
                elif self.channel_adapt_mode == "adamw":
                    ew_st = self.state[ew]
                    ew_st["adam_m"] = torch.zeros_like(ew, dtype=torch.bfloat16)
                    ew_st["adam_v"] = torch.zeros_like(ew, dtype=torch.bfloat16)
                    ew_st["adam_t_row"] = torch.zeros(
                        (int(emb.num_embeddings),), device=ew.device, dtype=torch.int32
                    )
            if self.train_layernorm and self.train_1d_adam:
                ln_mom_dt = (
                    self._apollo_moment_torch_dtype
                    if self._is_canonical_apollo_mode
                    else torch.bfloat16
                )
                for ln in self._layernorms:
                    for p_ln in (ln.weight, ln.bias):
                        if p_ln is not None and p_ln not in self._ln_adam_state:
                            self._ln_adam_state[p_ln] = {
                                "m": torch.zeros_like(p_ln, dtype=ln_mom_dt),
                                "v": torch.zeros_like(p_ln, dtype=ln_mom_dt),
                                "step": 0,
                            }

    def _init_param_state(
        self,
        param: nn.Parameter,
        w_max: float,
        rng_seed: int,
        scale_override: float | None = None,
        row_shift: Tensor | None = None,
        dtype_override: torch.dtype | None = None,
    ) -> None:
        dev = param.device
        tables = self._get_device_tables(dev)
        eff_dt = self.float_dtype if dtype_override is None else dtype_override
        eff_info = FLOAT_DTYPE_INFO[eff_dt]
        eff_sdt: torch.dtype = eff_info["signed_dtype"]  # type: ignore[assignment]
        eff_wb = int(eff_info["word_bits"])
        eff_max_fin = float(eff_info["max_finite"])
        eff_mag_mask = int(eff_info["mag_mask"])
        eff_s_min = int(eff_info["signed_min"])
        eff_s_max = int(eff_info["signed_max"])
        mag_mask_t = (
            tables["fp16_mag_mask_t"]  # type: ignore[assignment]
            if (eff_dt == torch.float16 and self.word_bits != 16)
            else tables["mag_mask_t"]  # type: ignore[assignment]
        )
        if not isinstance(mag_mask_t, Tensor) or mag_mask_t.dtype != eff_sdt:
            mag_mask_t = torch.tensor(eff_mag_mask, device=dev, dtype=eff_sdt)
        in_place = param.dtype == eff_dt

        is_fp8 = eff_wb == 8
        row_shift_dev = row_shift.to(device=dev, dtype=torch.int8) if row_shift is not None else None
        if in_place:
            if is_fp8:
                scale = (
                    float(scale_override)
                    if scale_override is not None
                    else float(w_max) / eff_max_fin
                )
                lim = eff_max_fin
            else:
                scale = 1.0
                lim = min(float(w_max), eff_max_fin)
            storage = param.data
        elif is_fp8:
            scale = float(w_max) / eff_max_fin
            lim = eff_max_fin
            if row_shift_dev is not None and param.ndim == 2:
                r_sc = (scale * torch.exp2(row_shift_dev.float())).unsqueeze(1)
                storage = (
                    (param.data.to(torch.float32) / r_sc)
                    .clamp(-eff_max_fin, eff_max_fin)
                    .to(eff_dt)
                )
            else:
                storage = (
                    (param.data.to(torch.float32) / scale)
                    .clamp(-eff_max_fin, eff_max_fin)
                    .to(eff_dt)
                )
        else:
            scale = 1.0
            lim = min(float(w_max), eff_max_fin)
            storage = param.data.to(torch.float32).clamp(-lim, lim).to(eff_dt)

        lim_lo = torch.tensor([-lim], device=dev, dtype=torch.float32).to(eff_dt)
        lim_hi = torch.tensor([lim], device=dev, dtype=torch.float32).to(eff_dt)
        s_lo = lim_lo.view(eff_sdt)
        s_hi = lim_hi.view(eff_sdt)
        ord_min = int(torch.where(s_lo < 0, s_lo ^ mag_mask_t, s_lo).item())
        ord_max = int(torch.where(s_hi < 0, s_hi ^ mag_mask_t, s_hi).item())

        # Ensure initial storage lies strictly within finite [ord_min, ord_max]
        s = storage.view(eff_sdt)
        ord_init = torch.where(s < 0, s ^ mag_mask_t, s).clamp(ord_min, ord_max)
        s.copy_(torch.where(ord_init < 0, ord_init ^ mag_mask_t, ord_init))
        if not in_place:
            decoded = storage.to(param.dtype) * scale if scale != 1.0 else storage.to(param.dtype)
            if row_shift_dev is not None and param.ndim == 2:
                decoded = decoded * torch.exp2(row_shift_dev.float()).to(param.dtype).unsqueeze(1)
            param.data.copy_(decoded)

        safe_native = (
            (ord_max + self.ulp_step <= eff_s_max)
            and (ord_min - self.ulp_step >= eff_s_min)
        )

        self.state[param] = {
            "storage": storage,
            "in_place": in_place,
            "scale": scale,
            "row_shift": row_shift_dev,
            "w_max": float(w_max),
            "lim": float(lim),
            "ord_min": ord_min,
            "ord_max": ord_max,
            "safe_native": safe_native,
            "float_dtype": eff_dt,
            "signed_dtype": eff_sdt,
            "word_bits": eff_wb,
            "mag_mask": eff_mag_mask,
            "max_finite": eff_max_fin,
            "fp16_override": bool(eff_dt == torch.float16 and self.word_bits == 8),
            "rng_base_seed": int(rng_seed),
        }
        self._param_rngs[param] = _make_device_generator(rng_seed, dev)

    def _make_feedback_matrix(
        self, idx: int, num_classes: int, out_dim: int
    ) -> Tensor:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.seed + 1009 * idx + 17)
        if self.feedback_mode in ("local_jacobian", "dfa_sign", "drtp_sign"):
            bits = torch.randint(0, 2, (num_classes, out_dim), generator=gen, dtype=torch.int8)
            mat = (bits.to(torch.float32) * 2.0 - 1.0) / math.sqrt(float(out_dim))
            return mat
        if self.feedback_mode == "dfa_gauss":
            return torch.randn(
                num_classes, out_dim, generator=gen, dtype=torch.float32
            ) / math.sqrt(float(out_dim))
        return torch.arange(out_dim, dtype=torch.long) % num_classes

    def _build_routing_tables(self) -> None:
        num_classes = self.layers[-1].out_features
        self._routing_tables = []
        for idx, layer in enumerate(self.layers):
            if idx == len(self.layers) - 1:
                self._routing_tables.append(None)
                continue
            if self.feedback_mode in ("local_jacobian", "skip_sdfa", "td_ndfa", *VALID_NDFA_MODES) or (
                self.stateless_feedback
                and self.feedback_mode in ("dfa_sign", "dfa_gauss", "drtp_sign")
            ):
                self._routing_tables.append(None)
            else:
                self._routing_tables.append(
                    self._make_feedback_matrix(idx, num_classes, layer.out_features)
                )

    def _get_routing_table(
        self, idx: int, device: torch.device, dtype: torch.dtype = torch.long
    ) -> Tensor:
        if self.feedback_mode == "local_jacobian" or (
            self.stateless_feedback
            and self.feedback_mode in ("dfa_sign", "dfa_gauss", "drtp_sign")
        ):
            num_classes = self.layers[-1].out_features
            out_dim = self.layers[idx].out_features
            return self._make_feedback_matrix(idx, num_classes, out_dim).to(
                device=device, dtype=dtype
            )
        key = (idx, device, dtype)
        cached = self._routing_dev_cache.get(key)
        if cached is None:
            table = self._routing_tables[idx]
            assert table is not None
            cached = (
                table.to(device=device)
                if table.dtype == torch.long
                else table.to(device=device, dtype=dtype)
            )
            self._routing_dev_cache[key] = cached
        return cached

    def sync_weights(self) -> None:
        """Synchronize stored float/FP8 weights into ``param.data`` (no-op when in-place)."""
        with torch.no_grad():
            for group in self.param_groups:
                for p in group["params"]:
                    st = self.state[p]
                    if st["in_place"]:
                        continue
                    storage: Tensor = st["storage"]
                    scale: float = st["scale"]
                    decoded = storage.to(p.dtype) * scale if scale != 1.0 else storage.to(p.dtype)
                    rs = st.get("row_shift")
                    if rs is not None and p.ndim == 2:
                        decoded = decoded * torch.exp2(rs.float()).to(p.dtype).unsqueeze(1)
                    p.data.copy_(decoded)

    def scale_memory_bytes(self) -> int:
        """Return auxiliary per-row E8M0 scale metadata bytes held across optimized weights."""
        total = 0
        for group in self.param_groups:
            for p in group["params"]:
                rs = self.state[p].get("row_shift")
                if isinstance(rs, Tensor):
                    total += int(rs.numel()) * int(rs.element_size())
        return total

    def state_memory_bytes(self) -> int:
        """Return total memory bytes of the float/FP8 bit storage tensors."""
        total = 0
        for group in self.param_groups:
            for p in group["params"]:
                t: Tensor = self.state[p]["storage"]
                total += int(t.numel()) * int(t.element_size())
        return total

    def extra_state_memory_bytes(self) -> int:
        """Return optimizer state bytes allocated outside ``param.data`` (``0`` when in-place)."""
        total = 0
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state[p]
                if not st["in_place"]:
                    t: Tensor = st["storage"]
                    total += int(t.numel()) * int(t.element_size())
                for k_ex in (
                    "ema_v",
                    "ap_m",
                    "ap_v",
                    "ap_nl_prev",
                    "ap_prev_s",
                    "ap_t_row",
                    "adam_m",
                    "adam_v",
                    "adam_t_row",
                    "b_adam_m",
                    "b_adam_v",
                ):
                    t_ex = st.get(k_ex)
                    if isinstance(t_ex, Tensor):
                        total += int(t_ex.numel()) * int(t_ex.element_size())
        for ln_st in self._ln_adam_state.values():
            for k_ln in ("m", "v"):
                t_ln = ln_st.get(k_ln)
                if isinstance(t_ln, Tensor):
                    total += int(t_ln.numel()) * int(t_ln.element_size())
        return total

    def feedback_memory_bytes(self) -> int:
        """Return persistent feedback routing table or NDFA surrogate memory bytes (``0`` when stateless)."""
        if self._ndfa_bank is not None:
            return self._ndfa_bank.memory_bytes()
        if self._td_ndfa_bank is not None:
            return self._td_ndfa_bank.memory_bytes()
        if self.stateless_feedback or self.feedback_mode in ("local_jacobian", "skip_sdfa", "td_ndfa"):
            return 0
        total = 0
        for t in self._routing_tables:
            if t is not None:
                total += int(t.numel()) * int(t.element_size())
        return total

    def feedback_param_count(self) -> int:
        """Return number of persistent feedback parameters (NDFA surrogates or static tables)."""
        if self._ndfa_bank is not None:
            return self._ndfa_bank.param_count()
        if self._td_ndfa_bank is not None:
            return self._td_ndfa_bank.param_count()
        if self.stateless_feedback or self.feedback_mode in ("local_jacobian", "skip_sdfa", "td_ndfa"):
            return 0
        total = 0
        for t in self._routing_tables:
            if t is not None:
                total += int(t.numel())
        return total

    @property
    def last_step_flips(self) -> int:
        """Number of weights updated (ordered_ulp/stochastic_ulp) or bits flipped (bitflip) in last ``step()``."""
        return int(self._last_step_flips_t.item())

    @property
    def last_flip_rate(self) -> float:
        """Fraction of parameters stepped (ordered_ulp/stochastic_ulp) or bits flipped (bitflip) in last step."""
        return float(self._last_step_flips_t.item()) / max(self.last_step_total_bits, 1)

    def _rand_f32(
        self, shape: tuple[int, ...], gen: torch.Generator, device: torch.device
    ) -> Tensor:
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

    def _sample_bitflip_mask(
        self,
        p_base: Tensor,
        shape: tuple[int, ...],
        device: torch.device,
        gen: torch.Generator,
        tables: dict[str, object],
    ) -> Tensor:
        p_tot = (p_base * self._rate_sum).clamp_(0.0, 1.0)
        act = (self._rand_f32(shape, gen, device) < p_tot).to(self.signed_dtype)
        if self.bit_rate_mode == "uniform":
            k = self._randint(0, self.word_bits, shape, gen, device, self.signed_dtype)
        elif "slot_shifts" in tables:
            slot_shifts: Tensor = tables["slot_shifts"]  # type: ignore[assignment]
            idx = self._randint(0, int(slot_shifts.numel()), shape, gen, device, torch.int64)
            k = slot_shifts[idx]
        else:
            cdf: Tensor = tables["exp_cdf"]  # type: ignore[assignment]
            u2 = self._rand_f32(shape, gen, device)
            k = torch.searchsorted(cdf, u2).clamp_max(self.word_bits - 1).to(self.signed_dtype)
        return act << k

    @property
    def _is_canonical_apollo_mode(self) -> bool:
        return self.channel_adapt_mode in ("apollo", "apollo_all2d")

    @property
    def _is_sketch_trust_mode(self) -> bool:
        return self.channel_adapt_mode in ("sketch_trust", "sketch_apollo")

    @property
    def _apollo_moment_torch_dtype(self) -> torch.dtype:
        return torch.float32 if self.apollo_moment_dtype == "float32" else torch.bfloat16

    @property
    def _apollo_moment_sr(self) -> bool:
        return self.apollo_moment_dtype == "bfloat16_sr"

    def _sr_step_seed(self, slot_id: int) -> int:
        base = (int(self.seed) + int(self._sr_round_seed_offset) * 7919) & 0x7FFFFFFF
        return (
            base * 1315423911
            + int(self._step_counter) * 2654435761
            + int(slot_id) * 97531
        ) & 0x7FFFFFFF

    def set_sr_round_seed_offset(self, offset: int) -> None:
        """Set stochastic-rounding seed offset without altering feedback/projection ``self.seed``."""
        off = int(offset)
        self._sr_round_seed_offset = off
        for p, gen in self._param_rngs.items():
            st = self.state.get(p)
            if st is not None and "rng_base_seed" in st:
                base_s = int(st["rng_base_seed"])
                gen.manual_seed((base_s + off * 7919) & 0x7FFFFFFF)
        for p_ln, gen_ln in self._ln_rngs.items():
            base_ln = self._ln_rng_base_seeds.get(p_ln)
            if base_ln is not None:
                gen_ln.manual_seed((int(base_ln) + off * 7919) & 0x7FFFFFFF)

    @property
    def _is_adaptive_moment_mode(self) -> bool:
        return self.channel_adapt_mode in (
            "apollo",
            "apollo_all2d",
            "sketch_trust",
            "sketch_apollo",
            "adamw",
        )

    def _should_apply_row_step_cap(self) -> bool:
        if self._is_canonical_apollo_mode:
            return bool(self.apollo_force_row_step_cap)
        if self._is_sketch_trust_mode or self.channel_adapt_mode == "adamw":
            return bool(self.apollo_row_step_cap)
        return True

    def _w_rms_bounds(self, in_dim: int) -> tuple[float, float]:
        inv_i = 1.0 / max(float(in_dim), 1.0)
        s_i = math.sqrt(inv_i)
        if self.w_rms_scaling == "fan_in" and int(in_dim) > 1024:
            return 0.35 * s_i, 2.5 * s_i
        return 0.03, max(2.5 * s_i, 0.05)

    def _update_param_stochastic_ulp(
        self,
        param: nn.Parameter,
        grad: Tensor,
        lr: float,
        weight_decay: float,
        generator: torch.Generator | None = None,
        *,
        row_rms_norm: bool = False,
        rms_div: float = 3.0,
        ortho_mode: bool = False,
        ns_steps: int = 4,
        ortho_step_scale: float = 1.0,
    ) -> tuple[Tensor, int]:
        st = self.state[param]
        storage: Tensor = st["storage"]
        in_place: bool = st["in_place"]
        scale: float = st["scale"]
        lim: float = st["lim"]
        ord_min: int = st["ord_min"]
        ord_max: int = st["ord_max"]
        device = storage.device
        shape = tuple(storage.shape)
        gen = generator if generator is not None else self._param_rngs[param]
        tables = self._get_device_tables(device)
        eff_dt: torch.dtype = st.get("float_dtype", self.float_dtype)
        eff_sdt: torch.dtype = st.get("signed_dtype", self.signed_dtype)
        eff_wb: int = int(st.get("word_bits", self.word_bits))
        eff_mm: int = int(st.get("mag_mask", self._mag_mask))
        mag_mask_t = (
            tables["fp16_mag_mask_t"]  # type: ignore[assignment]
            if (eff_dt == torch.float16 and self.word_bits != 16)
            else tables["mag_mask_t"]  # type: ignore[assignment]
        )
        if not isinstance(mag_mask_t, Tensor) or mag_mask_t.dtype != eff_sdt:
            mag_mask_t = torch.tensor(eff_mm, device=device, dtype=eff_sdt)

        s = storage.view(eff_sdt)
        ord_cur = torch.where(s < 0, s ^ mag_mask_t, s)

        rs = st.get("row_shift") if param.ndim == 2 else None
        scale_t: Tensor | None = (
            (float(scale) * torch.exp2(rs.float())).unsqueeze(1)
            if rs is not None
            else None
        )
        if scale_t is not None:
            w_cur = storage.to(torch.float32) * scale_t
        elif scale != 1.0:
            w_cur = storage.to(torch.float32) * scale
        else:
            w_cur = storage.to(torch.float32)

        g32 = grad.to(torch.float32)
        lr_use = lr
        if ortho_mode:
            if param.ndim == 2:
                g32 = metal_newton_schulz_ortho(g32, ns_steps=ns_steps)
                aspect = math.sqrt(
                    max(1.0, float(param.shape[0]) / max(float(param.shape[1]), 1.0))
                )
                lr_use = float(lr) * 0.22 * aspect * float(ortho_step_scale)
                sc_cap = self._current_step_cap()
                if sc_cap is not None and "w_max" in st:
                    eff_max = float(sc_cap) * float(st["w_max"]) * math.sqrt(float(max(param.shape)))
                    lr_use = min(lr_use, eff_max)
                elif eff_wb == 8 and rs is None:
                    eff_max = 0.12 * scale * 448.0 * math.sqrt(float(max(param.shape)))
                    lr_use = min(lr_use, eff_max)
            else:
                g32 = g32 * torch.rsqrt(g32.square().mean() + 1e-4) * 0.15
                lr_use = float(lr) * float(ortho_step_scale)
        elif row_rms_norm:
            if param.ndim == 2:
                row_rms = g32.square().mean(dim=1, keepdim=True).sqrt()
                w_rms_lo, w_rms_hi = self._w_rms_bounds(int(param.shape[1]))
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
                lr_use = lr * 0.5
        apply_row_step_cap = self._should_apply_row_step_cap()
        if (not ortho_mode) and apply_row_step_cap and param.ndim == 2:
            sc_cap = self._current_step_cap()
            if sc_cap is not None and float(sc_cap) > 0.0:
                w_rms_lo, w_rms_hi = self._w_rms_bounds(int(param.shape[1]))
                w_rms = (
                    w_cur.square()
                    .mean(dim=1, keepdim=True)
                    .sqrt()
                    .clamp(w_rms_lo, w_rms_hi)
                )
                cur_step_rms = float(lr_use) * g32.square().mean(dim=1, keepdim=True).sqrt()
                max_step_rms = float(sc_cap) * w_rms
                cap_gain = torch.where(
                    cur_step_rms > max_step_rms,
                    max_step_rms / cur_step_rms.clamp_min(1e-12),
                    torch.ones_like(cur_step_rms),
                )
                g32 = g32 * cap_gain
        if weight_decay > 0.0 and param.ndim == 2:
            w_tgt = w_cur + lr_use * g32 - (float(lr) * weight_decay) * w_cur
        else:
            w_tgt = w_cur + lr_use * g32
        if scale_t is not None:
            st_tgt = (w_tgt / scale_t).clamp(-lim, lim)
        else:
            st_tgt = (w_tgt / scale if scale != 1.0 else w_tgt).clamp(-lim, lim)

        work_int = torch.int32 if eff_wb <= 16 else torch.int64
        q0 = st_tgt.to(eff_dt)
        s0 = q0.view(eff_sdt)
        o0 = torch.where(s0 < 0, s0 ^ mag_mask_t, s0).to(work_int)
        if scale_t is not None:
            v0 = q0.to(torch.float32) * scale_t
            diff = (st_tgt * scale_t) - v0
        else:
            v0 = q0.to(torch.float32) * scale if scale != 1.0 else q0.to(torch.float32)
            diff = (st_tgt * scale if scale != 1.0 else st_tgt) - v0

        dir_s = torch.where(diff > 0.0, 1, torch.where(diff < 0.0, -1, 0)).to(work_int)
        o1 = (o0 + dir_s).clamp(ord_min, ord_max)
        o1_sdt = o1.to(eff_sdt)
        s1 = torch.where(o1_sdt < 0, o1_sdt ^ mag_mask_t, o1_sdt)
        q1 = s1.view(eff_dt)
        if scale_t is not None:
            v1 = q1.to(torch.float32) * scale_t
        else:
            v1 = q1.to(torch.float32) * scale if scale != 1.0 else q1.to(torch.float32)

        denom = (v1 - v0).abs().clamp_min(1e-30)
        prob = (diff.abs() / denom).clamp(0.0, 1.0)
        u = self._rand_f32(shape, gen, device)
        o_new = torch.where(u < prob, o1_sdt, o0.to(eff_sdt)).clamp(ord_min, ord_max)

        changed_t = (o_new != ord_cur).sum()
        s.copy_(torch.where(o_new < 0, o_new ^ mag_mask_t, o_new))
        if not in_place:
            decoded = storage.to(param.dtype) * scale if scale != 1.0 else storage.to(param.dtype)
            if scale_t is not None:
                decoded = storage.to(torch.float32) * scale_t
                decoded = decoded.to(param.dtype)
            param.data.copy_(decoded)
        return changed_t, int(storage.numel())

    def _effective_weight(self, layer: nn.Linear, dtype: torch.dtype) -> Tensor:
        st = self.state[layer.weight]
        storage: Tensor = st["storage"]
        scale = float(st["scale"])
        rs = st.get("row_shift")
        if (
            dtype == torch.float16
            and storage.element_size() == 1
            and self.use_metal_kernel
            and (
                (storage.device.type == "mps" and is_metal_available())
                or (storage.device.type == "cuda" and is_cuda_available())
            )
        ):
            if storage.device.type == "mps":
                return metal_dequant_fp8_to_fp16(storage, scale, rs)
            return cuda_dequant_fp8_to_fp16(storage, scale, rs)
        w = storage.to(dtype)
        if scale != 1.0:
            w.mul_(scale)
        if rs is not None:
            w.mul_(torch.exp2(rs.float()).to(dtype).unsqueeze(1))
        return w

    def _layer_use_ortho(self, layer: nn.Linear) -> bool:
        """Whether ``layer`` uses Newton-Schulz orthogonalization on the current step."""
        if not self.ortho_mode or self.act_cache_mode == "bit1" or self.channel_adapt_mode != "none":
            return False
        o_dim, i_dim = int(layer.out_features), int(layer.in_features)
        if self.ortho_max_dim is not None and min(o_dim, i_dim) > self.ortho_max_dim:
            return False
        if max(o_dim, i_dim) > 4096 and max(o_dim, i_dim) > 8 * min(o_dim, i_dim):
            return False
        if self.ortho_interval > 1 and (self._step_counter % self.ortho_interval) != 0:
            return False
        return True

    def _effective_bias(self, layer: nn.Linear, dtype: torch.dtype) -> Tensor | None:
        if layer.bias is None:
            return None
        st = self.state[layer.bias]
        storage: Tensor = st["storage"]
        scale = float(st["scale"])
        b = storage.to(dtype)
        return b * scale if scale != 1.0 else b

    def _dfa_proj(
        self, idx: int, e_src: Tensor, out_features: int, dtype: torch.dtype
    ) -> Tensor:
        if (
            (self.stateless_feedback or self.feedback_mode == "local_jacobian")
            and self.use_metal_kernel
            and self.feedback_mode in ("local_jacobian", "dfa_sign", "drtp_sign")
            and e_src.device.type == "mps"
            and is_metal_available()
        ):
            return metal_stateless_dfa_gate(
                e_src,
                None,
                out_features=out_features,
                seed_layer=self.seed + 1009 * idx + 17,
                gate_mode="none",
                leaky_slope=self.leaky_slope,
            ).to(dtype)
        b_mat = self._get_routing_table(idx, e_src.device, dtype)
        return e_src.to(dtype) @ b_mat

    def _project_sdfa_subspace(self, e_src: Tensor, dt: torch.dtype) -> Tensor:
        """Project wide ``(B, V)`` error tensor into ``(B, S)`` once via stateless Rademacher."""
        s_seed = (self.seed * 2654435761 + 17) & 0x7FFFFFFF
        sub_dim = int(self.sdfa_subspace_dim) if self.sdfa_subspace_dim is not None else 512
        s_dim = min(sub_dim, max(int(e_src.shape[1]), 1))
        if (
            self.use_metal_kernel
            and e_src.device.type == "mps"
            and is_metal_available()
        ):
            return metal_stateless_dfa_gate(
                e_src,
                None,
                out_features=s_dim,
                seed_layer=s_seed,
                gate_mode="none",
                leaky_slope=self.leaky_slope,
            ).to(dt)
        return _project_vocab_to_subspace(e_src, s_dim, s_seed, dt)

    def _subspace_dfa_hidden_errors(
        self,
        e_sub: Tensor,
        layer_indices: list[int],
        dt: torch.dtype,
    ) -> dict[int, Tensor]:
        """Map subspace error ``(B, S)`` to per-layer hidden errors via batched Rademacher."""
        out: dict[int, Tensor] = {}
        s_dim = int(e_sub.shape[1])
        dev = e_sub.device
        h_groups: dict[int, list[int]] = {}
        for idx in layer_indices:
            h_groups.setdefault(int(self.layers[idx].out_features), []).append(idx)
        for h_dim, idxs in h_groups.items():
            seeds_t = torch.tensor(
                [(self.seed + 1009 * i + 17) & 0x7FFFFFFF for i in idxs],
                device=dev,
                dtype=torch.int32,
            )
            p_b = _stateless_rademacher_batched(
                seeds_t, s_dim, h_dim, dev, dt, 1.0 / math.sqrt(max(float(h_dim), 1.0))
            )
            eb = torch.matmul(e_sub.unsqueeze(0), p_b)
            for k_i, idx in enumerate(idxs):
                lyr = self.layers[idx]
                out[idx] = self._apply_gate(
                    eb[k_i], self._gate_from_cache(self._cache, lyr, dev), dt
                )
        return out

    def _current_rms_div(self, base_div: float) -> float:
        """Cosine-schedule boundary RMS divisor (or return ``base_div`` when unscheduled)."""
        if self.boundary_rms_div_init is None and self.boundary_rms_div_final is None:
            return float(base_div)
        d0 = float(base_div if self.boundary_rms_div_init is None else self.boundary_rms_div_init)
        d1 = float(d0 if self.boundary_rms_div_final is None else self.boundary_rms_div_final)
        p = min(1.0, max(0.0, float(self._anneal_progress)))
        cp = 0.5 * (1.0 - math.cos(math.pi * p))
        return d0 + (d1 - d0) * cp

    def _record_ln_grad_from_downstream(
        self,
        ln: nn.LayerNorm,
        next_linear: nn.Linear,
        e_next: Tensor,
        *,
        cache_map: dict[nn.Linear, tuple[Tensor, Tensor]] | None = None,
        precomputed_dy: Tensor | None = None,
    ) -> None:
        """Compute exact pre-step LayerNorm ``(grad_gamma, grad_beta)`` using already-cached ``y_post``."""
        if not (
            self.train_layernorm
            and ln.elementwise_affine
            and self.update_mode == "stochastic_ulp"
            and self.act_cache_mode != "bit1"
        ):
            return
        cmap = self._cache if cache_map is None else cache_map
        y_post = self._unpack_x_from_cache(cmap, next_linear, torch.float32)
        if y_post is None or int(y_post.shape[0]) != int(e_next.shape[0]):
            return
        if precomputed_dy is not None:
            dy = precomputed_dy if precomputed_dy.dtype == torch.float32 else precomputed_dy.float()
        else:
            dt = self._model_compute_dtype()
            w_next = self._effective_weight(next_linear, dt)
            dy = (e_next.to(dt) @ w_next).float()
        if dy.shape != y_post.shape:
            return
        w_ln = ln.weight.detach().float()
        yc = y_post
        if ln.bias is not None:
            yc = yc - ln.bias.detach().float()
        w_safe = torch.where(
            w_ln.abs() > 1e-3,
            w_ln,
            torch.where(w_ln >= 0.0, torch.full_like(w_ln, 1e-3), torch.full_like(w_ln, -1e-3)),
        )
        x_hat = yc / w_safe
        grad_w = (dy * x_hat).mean(dim=0)
        grad_b = dy.mean(dim=0) if ln.bias is not None else None
        self._pending_ln_grads[ln] = (grad_w, grad_b)

    def _sr_ulp_inplace_native(
        self,
        param: nn.Parameter,
        grad_f32: Tensor,
        lr_step: float,
        *,
        target_center: float = 0.0,
        wd_ln: float = 0.01,
        raw_update: bool = False,
    ) -> tuple[Tensor, int]:
        """Apply strict 0-byte in-place native-dtype Ordered-ULP SR update on affine LN params."""
        dt = param.dtype
        info = FLOAT_DTYPE_INFO.get(dt)
        if info is None:
            dt = torch.float32
            info = FLOAT_DTYPE_INFO[dt]
        sdt: torch.dtype = info["signed_dtype"]  # type: ignore[assignment]
        mag_mask = int(info["mag_mask"])
        word_bits = int(info["word_bits"])
        dev = param.device
        gen = self._ln_rngs.get(param)
        if gen is None:
            ln_seed = (self.seed + 30011 * (len(self._ln_rngs) + 1)) & 0x7FFFFFFF
            self._ln_rng_base_seeds[param] = ln_seed
            gen = _make_device_generator((ln_seed + self._sr_round_seed_offset * 7919) & 0x7FFFFFFF, dev)
            self._ln_rngs[param] = gen

        g32 = grad_f32.to(device=dev, dtype=torch.float32)
        w_cur = param.data.to(torch.float32)
        g_norm = g32 if raw_update else (g32 * torch.rsqrt(g32.square().mean() + 1e-4) * 0.15)
        if wd_ln > 0.0:
            g_norm = g_norm - wd_ln * (w_cur - float(target_center))
        w_tgt = (w_cur + float(lr_step) * g_norm).clamp(-16.0, 16.0)

        work_int = torch.int32 if word_bits <= 16 else torch.int64
        tables = self._get_device_tables(dev)
        mm_key = "mag_mask_i8" if word_bits == 8 else ("mag_mask_i16" if word_bits == 16 else "mag_mask_i32")
        mm_t: Tensor = tables[mm_key]  # type: ignore[assignment]
        s_cur = param.data.view(sdt)
        ord_cur = torch.where(s_cur < 0, s_cur ^ mm_t, s_cur)

        q0 = w_tgt.to(dt)
        s0 = q0.view(sdt)
        o0 = torch.where(s0 < 0, s0 ^ mm_t, s0).to(work_int)
        v0 = q0.to(torch.float32)
        diff = w_tgt - v0
        dir_s = torch.where(diff > 0.0, 1, torch.where(diff < 0.0, -1, 0)).to(work_int)
        o_lo = int(info["signed_min"]) + 1
        o_hi = int(info["signed_max"]) - 1
        o1 = (o0 + dir_s).clamp(o_lo, o_hi)
        o1_sdt = o1.to(sdt)
        q1 = torch.where(o1_sdt < 0, o1_sdt ^ mm_t, o1_sdt).view(dt)
        prob = (diff.abs() / (q1.to(torch.float32) - v0).abs().clamp_min(1e-30)).clamp(0.0, 1.0)
        u = self._rand_f32(tuple(param.shape), gen, dev)
        o_new = torch.where(u < prob, o1_sdt, o0.to(sdt)).clamp(o_lo, o_hi)
        changed_t = (o_new != ord_cur).sum()
        s_cur.copy_(torch.where(o_new < 0, o_new ^ mm_t, o_new))
        return changed_t, int(param.numel())

    def _update_1d_adam_step(
        self,
        st_adam: dict[str, Any],
        grad_f32: Tensor,
        *,
        b1: float = 0.9,
        b2: float = 0.999,
        eps: float = 1e-6,
        sr_slot: int = 0,
    ) -> Tensor:
        st_adam["step"] = int(st_adam.get("step", 0)) + 1
        t_cur = int(st_adam["step"])
        m_t: Tensor = st_adam["m"]
        v_t: Tensor = st_adam["v"]
        mf = m_t.float().mul_(b1).add_(grad_f32, alpha=1.0 - b1)
        vf = v_t.float().mul_(b2).addcmul_(grad_f32, grad_f32, value=1.0 - b2)
        if m_t.dtype != torch.float32:
            if self._apollo_moment_sr and m_t.dtype == torch.bfloat16:
                sr_s = self._sr_step_seed(700001 + int(sr_slot))
                m_q = round_f32_to_bf16_sr(mf, sr_s ^ 0x9E3779B9)
                v_q = round_f32_to_bf16_sr(vf.clamp_min(0.0), sr_s ^ 0x5BD1E995)
            else:
                m_q = mf.to(m_t.dtype)
                v_q = vf.to(v_t.dtype)
            m_t.copy_(m_q)
            v_t.copy_(v_q)
            mf = m_q.float()
            vf = v_q.float()
        else:
            m_t.copy_(mf)
            v_t.copy_(vf)
        if self._is_canonical_apollo_mode:
            step_mult = math.sqrt(1.0 - b2 ** t_cur) / (1.0 - b1 ** t_cur)
            return step_mult * (mf / (vf.sqrt() + float(self.apollo_eps)))
        mh = mf / (1.0 - b1 ** t_cur)
        vh = vf / (1.0 - b2 ** t_cur)
        return mh / (vh.sqrt() + eps)

    def _update_bias_1d_adam(
        self,
        param: nn.Parameter,
        grad_b: Tensor,
        *,
        lr: float,
        sr_slot: int = 0,
    ) -> tuple[Tensor, int]:
        b_st = self.state[param]
        b_st["b_adam_step"] = int(b_st.get("b_adam_step", 0)) + 1
        t_cur = int(b_st["b_adam_step"])
        m_t: Tensor = b_st["b_adam_m"]
        v_t: Tensor = b_st["b_adam_v"]
        gf = grad_b.to(device=m_t.device, dtype=torch.float32)
        b1, b2 = 0.9, 0.999
        mf = m_t.float().mul_(b1).add_(gf, alpha=1.0 - b1)
        vf = v_t.float().mul_(b2).addcmul_(gf, gf, value=1.0 - b2)
        if m_t.dtype != torch.float32:
            if self._apollo_moment_sr and m_t.dtype == torch.bfloat16:
                sr_s = self._sr_step_seed(800001 + int(sr_slot))
                m_q = round_f32_to_bf16_sr(mf, sr_s ^ 0x9E3779B9)
                v_q = round_f32_to_bf16_sr(vf.clamp_min(0.0), sr_s ^ 0x5BD1E995)
            else:
                m_q = mf.to(m_t.dtype)
                v_q = vf.to(v_t.dtype)
            m_t.copy_(m_q)
            v_t.copy_(v_q)
            mf = m_q.float()
            vf = v_q.float()
        else:
            m_t.copy_(mf)
            v_t.copy_(vf)
        if self._is_canonical_apollo_mode:
            step_mult = math.sqrt(1.0 - b2 ** t_cur) / (1.0 - b1 ** t_cur)
            u_b = step_mult * (mf / (vf.sqrt() + float(self.apollo_eps)))
        else:
            mh = mf / (1.0 - b1 ** t_cur)
            vh = vf / (1.0 - b2 ** t_cur)
            u_b = mh / (vh.sqrt() + 1e-6)
        return self._update_param_stochastic_ulp(
            param,
            u_b,
            lr=float(lr),
            weight_decay=0.0,
            row_rms_norm=False,
            ortho_mode=False,
        )

    def _ensure_ln_rng(self, param: nn.Parameter, dev: torch.device) -> torch.Generator:
        gen = self._ln_rngs.get(param)
        if gen is None:
            ln_seed = (self.seed + 30011 * (len(self._ln_rngs) + 1)) & 0x7FFFFFFF
            self._ln_rng_base_seeds[param] = ln_seed
            gen = _make_device_generator((ln_seed + self._sr_round_seed_offset * 7919) & 0x7FFFFFFF, dev)
            self._ln_rngs[param] = gen
        return gen

    def _apply_pending_ln_updates(self, lr: float) -> tuple[Tensor, int]:
        """Apply all recorded pre-step LayerNorm SR-ULP updates in-place after main weights update."""
        zero_t: Tensor = self._get_device_tables(self.layers[0].weight.device)["zero_i64"]  # type: ignore[assignment]
        if not self._pending_ln_grads:
            return zero_t, 0
        ln_lr = float(lr) * float(self.ln_lr_mult)
        pending_list = list(self._pending_ln_grads.items())

        # Fast batched multi-tensor path when all 1D LN params share (device, dtype, 1D shape, adam config)
        flat_params: list[nn.Parameter] = []
        flat_grads: list[Tensor] = []
        flat_centers: list[float] = []
        flat_sts: list[dict[str, Any] | None] = []
        flat_slots: list[int] = []
        for ln_i, (ln, (gw, gb)) in enumerate(pending_list):
            flat_params.append(ln.weight)
            flat_grads.append(gw)
            flat_centers.append(1.0)
            flat_sts.append(self._ln_adam_state.get(ln.weight))
            flat_slots.append(2 * ln_i)
            if ln.bias is not None and gb is not None:
                flat_params.append(ln.bias)
                flat_grads.append(gb)
                flat_centers.append(0.0)
                flat_sts.append(self._ln_adam_state.get(ln.bias))
                flat_slots.append(2 * ln_i + 1)

        if len(flat_params) >= 2:
            p0 = flat_params[0]
            dev0 = p0.device
            dt0 = p0.dtype
            sh0 = tuple(p0.shape)
            has_ad0 = flat_sts[0] is not None
            can_batch = (
                len(sh0) == 1
                and sh0[0] > 0
                and sh0[0] <= 65536
                and dt0 in FLOAT_DTYPE_INFO
                and all(
                    p.device == dev0 and p.dtype == dt0 and tuple(p.shape) == sh0 and ((st is not None) == has_ad0)
                    for p, st in zip(flat_params, flat_sts, strict=True)
                )
            )
            if can_batch and has_ad0:
                assert flat_sts[0] is not None
                mdt0 = flat_sts[0]["m"].dtype
                st0_step = int(flat_sts[0].get("step", 0))
                can_batch = mdt0 in (torch.bfloat16, torch.float32) and all(
                    st is not None
                    and st["m"].dtype == mdt0
                    and st["v"].dtype == mdt0
                    and int(st.get("step", 0)) == st0_step
                    for st in flat_sts
                )
            if can_batch:
                u_draws = [self._rand_f32(sh0, self._ensure_ln_rng(p, dev0), dev0) for p in flat_params]
                g_2d = torch.stack([g.to(device=dev0, dtype=torch.float32) for g in flat_grads], dim=0)
                if has_ad0:
                    t_cur = int(flat_sts[0].get("step", 0)) + 1  # type: ignore[union-attr]
                    m_list: list[Tensor] = []
                    v_list: list[Tensor] = []
                    for st in flat_sts:
                        assert st is not None
                        st["step"] = t_cur
                        m_list.append(st["m"])
                        v_list.append(st["v"])
                    b1, b2 = 0.9, 0.999
                    mf = torch.stack(m_list, dim=0).float().mul_(b1).add_(g_2d, alpha=1.0 - b1)
                    vf = torch.stack(v_list, dim=0).float().mul_(b2).addcmul_(g_2d, g_2d, value=1.0 - b2)
                    mdt = m_list[0].dtype
                    if mdt != torch.float32:
                        if self._apollo_moment_sr and mdt == torch.bfloat16:
                            seeds_m = torch.tensor(
                                [(self._sr_step_seed(700001 + sl) ^ 0x9E3779B9) & 0x7FFFFFFF for sl in flat_slots],
                                device=dev0,
                                dtype=torch.int32,
                            )
                            seeds_v = torch.tensor(
                                [(self._sr_step_seed(700001 + sl) ^ 0x5BD1E995) & 0x7FFFFFFF for sl in flat_slots],
                                device=dev0,
                                dtype=torch.int32,
                            )
                            m_q = round_f32_to_bf16_sr_rows(mf, seeds_m)
                            v_q = round_f32_to_bf16_sr_rows(vf.clamp_min(0.0), seeds_v)
                        else:
                            m_q = mf.to(mdt)
                            v_q = vf.to(mdt)
                        torch._foreach_copy_(m_list, list(m_q.unbind(0)))
                        torch._foreach_copy_(v_list, list(v_q.unbind(0)))
                        mf = m_q.float()
                        vf = v_q.float()
                    else:
                        torch._foreach_copy_(m_list, list(mf.unbind(0)))
                        torch._foreach_copy_(v_list, list(vf.unbind(0)))
                    if self._is_canonical_apollo_mode:
                        step_mult = math.sqrt(1.0 - b2 ** t_cur) / (1.0 - b1 ** t_cur)
                        g_norm = step_mult * (mf / (vf.sqrt() + float(self.apollo_eps)))
                    else:
                        mh = mf / (1.0 - b1 ** t_cur)
                        vh = vf / (1.0 - b2 ** t_cur)
                        g_norm = mh / (vh.sqrt() + 1e-6)
                    w_cur = torch.stack([p.data for p in flat_params], dim=0).to(torch.float32)
                    lr_step = float(lr)
                else:
                    w_cur = torch.stack([p.data for p in flat_params], dim=0).to(torch.float32)
                    tc_t = torch.tensor(flat_centers, device=dev0, dtype=torch.float32).unsqueeze(1)
                    g_norm = g_2d * torch.rsqrt(g_2d.square().mean(dim=1, keepdim=True) + 1e-4) * 0.15
                    g_norm = g_norm - 0.01 * (w_cur - tc_t)
                    lr_step = ln_lr

                info = FLOAT_DTYPE_INFO[dt0]
                sdt: torch.dtype = info["signed_dtype"]  # type: ignore[assignment]
                word_bits = int(info["word_bits"])
                work_int = torch.int32 if word_bits <= 16 else torch.int64
                tables = self._get_device_tables(dev0)
                mm_key = (
                    "mag_mask_i8"
                    if word_bits == 8
                    else ("mag_mask_i16" if word_bits == 16 else "mag_mask_i32")
                )
                mm_t: Tensor = tables[mm_key]  # type: ignore[assignment]
                w_tgt = (w_cur + lr_step * g_norm).clamp(-16.0, 16.0)
                s_cur = torch.stack([p.data.view(sdt) for p in flat_params], dim=0)
                ord_cur = torch.where(s_cur < 0, s_cur ^ mm_t, s_cur)
                q0 = w_tgt.to(dt0)
                s0 = q0.view(sdt)
                o0 = torch.where(s0 < 0, s0 ^ mm_t, s0).to(work_int)
                v0 = q0.to(torch.float32)
                diff = w_tgt - v0
                dir_s = torch.where(diff > 0.0, 1, torch.where(diff < 0.0, -1, 0)).to(work_int)
                o_lo = int(info["signed_min"]) + 1
                o_hi = int(info["signed_max"]) - 1
                o1 = (o0 + dir_s).clamp(o_lo, o_hi)
                o1_sdt = o1.to(sdt)
                q1 = torch.where(o1_sdt < 0, o1_sdt ^ mm_t, o1_sdt).view(dt0)
                prob = (diff.abs() / (q1.to(torch.float32) - v0).abs().clamp_min(1e-30)).clamp(0.0, 1.0)
                u_2d = torch.stack(u_draws, dim=0)
                o_new = torch.where(u_2d < prob, o1_sdt, o0.to(sdt)).clamp(o_lo, o_hi)
                total_f = (o_new != ord_cur).sum()
                q_new = torch.where(o_new < 0, o_new ^ mm_t, o_new).view(dt0)
                torch._foreach_copy_([p.data for p in flat_params], list(q_new.unbind(0)))
                self._pending_ln_grads.clear()
                return total_f, len(flat_params) * sh0[0]

        total_f = zero_t
        total_u = 0
        for ln_i, (ln, (gw, gb)) in enumerate(pending_list):
            w_adam_st = self._ln_adam_state.get(ln.weight)
            if w_adam_st is not None:
                u_w_adam = self._update_1d_adam_step(
                    w_adam_st,
                    gw.to(device=ln.weight.device, dtype=torch.float32),
                    sr_slot=(2 * ln_i),
                )
                f_w, u_w = self._sr_ulp_inplace_native(
                    ln.weight,
                    u_w_adam,
                    float(lr),
                    target_center=1.0,
                    wd_ln=0.0,
                    raw_update=True,
                )
            else:
                f_w, u_w = self._sr_ulp_inplace_native(
                    ln.weight, gw, ln_lr, target_center=1.0, wd_ln=0.01
                )
            total_f = total_f + f_w
            total_u += u_w
            if ln.bias is not None and gb is not None:
                b_adam_st = self._ln_adam_state.get(ln.bias)
                if b_adam_st is not None:
                    u_b_adam = self._update_1d_adam_step(
                        b_adam_st,
                        gb.to(device=ln.bias.device, dtype=torch.float32),
                        sr_slot=(2 * ln_i + 1),
                    )
                    f_b, u_b = self._sr_ulp_inplace_native(
                        ln.bias,
                        u_b_adam,
                        float(lr),
                        target_center=0.0,
                        wd_ln=0.0,
                        raw_update=True,
                    )
                else:
                    f_b, u_b = self._sr_ulp_inplace_native(
                        ln.bias, gb, ln_lr, target_center=0.0, wd_ln=0.01
                    )
                total_f = total_f + f_b
                total_u += u_b
        self._pending_ln_grads.clear()
        return total_f, total_u

    def _maybe_refine_output_head(
        self,
        target: Tensor,
        *,
        lr: float,
        weight_decay: float,
        rms_div: float,
        cache_map: dict[nn.Linear, tuple[Tensor, Tensor]] | None = None,
    ) -> None:
        """Run extra zero-state head-only micro-steps on already-cached final hidden features."""
        if self.head_refine_steps <= 1 or self.error_mode == "argmax":
            return
        if self.wmax_schedule != "none" and float(self._anneal_progress) >= float(self.head_refine_until):
            return
        cmap = self._cache if cache_map is None else cache_map
        last_idx = len(self.layers) - 1
        head_layer = self.layers[last_idx]
        if head_layer not in cmap:
            return
        x_cached, _ = cmap[head_layer]
        dt = self._model_compute_dtype()
        x_head = self._unpack_x_from_cache(cmap, head_layer, dt)
        if x_head is None:
            return
        empty_gate = torch.empty(0, device=x_head.device, dtype=torch.bool)
        lr_ref = float(lr) * float(self.head_refine_lr_scale)
        for _ in range(self.head_refine_steps - 1):
            lg_h = F.linear(
                x_head,
                self._effective_weight(head_layer, dt),
                self._effective_bias(head_layer, dt),
            )
            e_out_2, t_oh_2 = self._prepare_targets_and_e_out(
                lg_h, target, record_step_loss=False
            )
            self._update_layer_stochastic_ulp(
                last_idx,
                e_out_2,
                t_oh_2,
                lr=lr_ref,
                weight_decay=weight_decay,
                precomputed_e_l=e_out_2.to(dt),
                row_rms_norm=True,
                rms_div=float(rms_div) * 1.15,
                ortho_step_scale=1.0,
                cache_entry=(x_cached, empty_gate),
            )

    def _apply_gate(self, err: Tensor, gate_cached: Tensor, dtype: torch.dtype) -> Tensor:
        if gate_cached.numel() == 0 or self.gate_mode == "none":
            return err
        if gate_cached.dtype == torch.uint32:
            g_bits = int(getattr(gate_cached, "_ap_gate_bits", 0)) or (
                2 if (self.gate_pack_mode == "bit2" or self.gate_mode in ("gelu", "silu")) else 1
            )
            return apply_packed_gate(
                err,
                gate_cached,
                gate_mode=self.gate_mode,
                leaky_slope=self.leaky_slope,
                gate_bits=g_bits,
            ).to(dtype)
        if self.gate_mode == "leaky_relu":
            slp = self.leaky_slope
            return err * (gate_cached.to(dtype) * (1.0 - slp) + slp)
        return err * gate_cached.to(dtype)

    def _model_compute_dtype(self) -> torch.dtype:
        first_w = self.layers[0].weight
        return (
            first_w.dtype
            if first_w.dtype in (torch.float16, torch.bfloat16, torch.float32)
            else torch.float16
        )

    @staticmethod
    def _rms_tangent(g: Tensor, y: Tensor | None, dt: torch.dtype) -> Tensor:
        if y is None or y.shape != g.shape:
            return g
        gf = g.float()
        yf = y.float()
        return (gf - yf * (gf * yf).mean(dim=-1, keepdim=True)).to(dt)

    @staticmethod
    def _gate_from_cache(
        cache_map: dict[nn.Linear, tuple[Tensor, Tensor]],
        layer: nn.Linear,
        device: torch.device,
    ) -> Tensor:
        cached = cache_map.get(layer)
        if cached is None:
            return torch.empty(0, device=device, dtype=torch.bool)
        return cached[1]

    @staticmethod
    def _x_scale_arg(x_c: Tensor) -> tuple[float, Tensor | None]:
        sc_t = getattr(x_c, "_ap_scale_t", None)
        if isinstance(sc_t, Tensor):
            return 1.0, sc_t
        return float(getattr(x_c, "_ap_scale", 1.0)), None

    @staticmethod
    def _decode_x_cached(x_c: Tensor, dt: torch.dtype) -> Tensor:
        x_sc_t = getattr(x_c, "_ap_scale_t", None)
        act_rs: Tensor | None = getattr(x_c, "_ap_row_shift", None)
        if isinstance(x_sc_t, Tensor):
            sc_f = x_sc_t.to(device=x_c.device, dtype=torch.float32)
            if act_rs is not None:
                sc_row = (sc_f * torch.exp2(act_rs.float())).unsqueeze(1)
                return (x_c.float() * sc_row).to(dt)
            return (x_c.float() * sc_f).to(dt)
        x_scale = float(getattr(x_c, "_ap_scale", 1.0))
        if act_rs is not None:
            sc_row = (x_scale * torch.exp2(act_rs.float())).unsqueeze(1)
            return (x_c.float() * sc_row).to(dt)
        out = x_c.to(dt)
        return out * x_scale if x_scale != 1.0 else out

    def _unpack_x_from_cache(
        self,
        cache_map: dict[nn.Linear, tuple[Tensor, Tensor]],
        layer: nn.Linear,
        dt: torch.dtype,
    ) -> Tensor | None:
        cached = cache_map.get(layer)
        if cached is None:
            return None
        x_c = cached[0]
        if self.act_cache_mode == "bit1":
            return metal_unpack_activations_bit1(x_c, layer.in_features, dt)
        return self._decode_x_cached(x_c, dt)

    def _roundtrip_cache_x(self, x: Tensor, dt: torch.dtype) -> Tensor:
        x_c = self._compress_activation(x)
        if self.act_cache_mode == "bit1":
            return metal_unpack_activations_bit1(x_c, int(x.shape[-1]), dt)
        return self._decode_x_cached(x_c, dt)

    def _stateless_rademacher(
        self,
        rows: int,
        cols: int,
        seed_val: int,
        device: torch.device,
        dtype: torch.dtype,
        scale: float,
    ) -> Tensor:
        if device.type == "cuda":
            out_cuda = cuda_apollo_rademacher_proj(rows, cols, seed_val, device, dtype, scale)
            if out_cuda is not None:
                return out_cuda
        r_idx = torch.arange(rows, device=device, dtype=torch.int32).unsqueeze(1) + 1
        c_idx = torch.arange(cols, device=device, dtype=torch.int32).unsqueeze(0) + 1
        s = int(seed_val) & 0x7FFFFFFF
        h = ((r_idx * 29943) ^ (c_idx * 17371) ^ s) & 0x7FFFFFFF
        h = ((h ^ (h >> 11)) * 21013 + 12345) & 0x7FFFFFFF
        h = (h ^ (h >> 13)) * 15973 + 98765
        bits = ((h ^ (h >> 15)) & 1).to(dtype) * 2.0 - 1.0
        return bits * scale

    def _stateless_apollo_proj(
        self,
        rows: int,
        cols: int,
        seed_val: int,
        device: torch.device,
        dtype: torch.dtype,
        scale: float,
    ) -> Tensor:
        """Generate stateless Rademacher or Box-Muller Gaussian projection matrix."""
        if self.apollo_proj_dist != "gaussian":
            return self._stateless_rademacher(rows, cols, seed_val, device, dtype, scale)
        if device.type == "cuda":
            out_cuda = cuda_apollo_gaussian_proj(
                rows, cols, seed_val, device, dtype, 1, scale_override=float(scale)
            )
            if out_cuda is not None:
                return out_cuda
        r_idx = torch.arange(rows, device=device, dtype=torch.int32).unsqueeze(1) + 1
        c_idx = torch.arange(cols, device=device, dtype=torch.int32).unsqueeze(0) + 1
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
        return (z * scale).to(dtype)

    def _apply_apollo_scale_rules(
        self,
        g_sub: Tensor,
        ap_st: dict[str, Any],
        *,
        rk: int,
        d_proj: int,
        total_elems: int,
        lr: float,
        is_vocab: bool,
        is_mini: bool,
        vocab_active_slice: Tensor | None = None,
        dry_run: bool = False,
    ) -> Tensor:
        """Compute reconciled APOLLO channel scaling factors with consistent epsilon and trust bounds."""
        b1_ap, b2_ap = 0.9, 0.999
        t_ap = max(int(ap_st.get("ap_step", 0)) + (1 if dry_run else 0), 1)
        rk_scale = math.sqrt(float(d_proj) / float(rk)) if self.apollo_dim_scale else 1.0
        eps_sub = (rk_scale if self.apollo_dim_scale else 1.0) * float(self.apollo_eps)
        gn_ap = g_sub.norm(dim=0)
        ap_v: Tensor = ap_st["ap_v"]

        if is_mini:
            if vocab_active_slice is not None and ap_v.shape[1] > 1:
                sq_ap = g_sub.square().mean(dim=0, keepdim=True)
                v_sel = ap_v[:, vocab_active_slice].float().mul_(b2_ap).add_(sq_ap, alpha=1.0 - b2_ap)
                if not dry_run:
                    ap_v[:, vocab_active_slice] = v_sel.to(ap_v.dtype)
                vh_ap = v_sel / (1.0 - b2_ap ** t_ap)
            else:
                sq_ap = (
                    g_sub.square().mean(dim=0, keepdim=True)
                    if ap_v.shape[1] > 1
                    else g_sub.square().mean().view(1, 1)
                )
                vf_ap = ap_v.float().mul_(b2_ap).add_(sq_ap, alpha=1.0 - b2_ap)
                if not dry_run:
                    ap_v.copy_(vf_ap.to(ap_v.dtype))
                vh_ap = vf_ap / (1.0 - b2_ap ** t_ap)
            u_sub = g_sub / (vh_ap.sqrt() + eps_sub)
        elif is_vocab:
            ap_t_row: Tensor = ap_st["ap_t_row"]
            active = gn_ap > 1e-12
            active_m = active.unsqueeze(0)
            if vocab_active_slice is not None:
                v_sel = ap_v[:, vocab_active_slice].float()
                tr_sel = ap_t_row[vocab_active_slice] + active.to(ap_t_row.dtype)
                v_upd = v_sel.mul(b2_ap).addcmul(g_sub, g_sub, value=1.0 - b2_ap)
                v_sel = torch.where(active_m, v_upd, v_sel)
                if not dry_run:
                    ap_t_row[vocab_active_slice] = tr_sel
                    ap_v[:, vocab_active_slice] = v_sel.to(ap_v.dtype)
                denom_bc = (1.0 - torch.pow(b2_ap, tr_sel.clamp_min(1).float())).unsqueeze(0)
                vh_ap = v_sel / denom_bc
            else:
                tr_full = ap_t_row + active.to(ap_t_row.dtype)
                vf_full = ap_v.float()
                v_upd = vf_full.mul(b2_ap).addcmul(g_sub, g_sub, value=1.0 - b2_ap)
                v_new = torch.where(active_m, v_upd, vf_full)
                if not dry_run:
                    ap_t_row.copy_(tr_full)
                    ap_v.copy_(v_new.to(ap_v.dtype))
                denom_bc = (1.0 - torch.pow(b2_ap, tr_full.clamp_min(1).float())).unsqueeze(0)
                vh_ap = v_new / denom_bc
            u_sub = g_sub / (vh_ap.sqrt() + eps_sub)
        else:
            ap_m: Tensor = ap_st["ap_m"]
            mf_ap = ap_m.float().mul_(b1_ap).add_(g_sub, alpha=1.0 - b1_ap)
            vf_ap = ap_v.float().mul_(b2_ap).addcmul_(g_sub, g_sub, value=1.0 - b2_ap)
            if not dry_run:
                if self._apollo_moment_sr and ap_m.dtype == torch.bfloat16:
                    sr_s_ap = self._sr_step_seed(int(ap_st.get("ap_seed", 0)))
                    ap_m.copy_(round_f32_to_bf16_sr(mf_ap, sr_s_ap ^ 0x9E3779B9))
                    ap_v.copy_(round_f32_to_bf16_sr(vf_ap.clamp_min(0.0), sr_s_ap ^ 0x5BD1E995))
                    mf_ap = ap_m.float()
                    vf_ap = ap_v.float()
                else:
                    ap_m.copy_(mf_ap.to(ap_m.dtype))
                    ap_v.copy_(vf_ap.to(ap_v.dtype))
            mh_ap = mf_ap / (1.0 - b1_ap ** t_ap)
            vh_ap = vf_ap / (1.0 - b2_ap ** t_ap)
            mh_eff = (
                torch.where((mh_ap * g_sub).sum(dim=0, keepdim=True) >= 0.0, mh_ap, g_sub)
                if self.apollo_mom_align
                else mh_ap
            )
            if self.apollo_scale_clamp_mode == "trust_abs":
                m_n = mh_eff.norm(dim=0, keepdim=True)
                g_n_k = gn_ap.unsqueeze(0)
                mh_use = mh_eff * torch.minimum(
                    torch.ones_like(m_n),
                    (float(self.apollo_mom_trust_ratio) * g_n_k) / m_n.clamp_min(1e-12),
                )
            else:
                mh_use = mh_eff
            u_sub = mh_use / (vh_ap.sqrt() + eps_sub)

        gn_min = 1e-8 if self.apollo_scale_clamp_mode == "standard_10" else 1e-12
        s_raw = torch.where(
            gn_ap > gn_min,
            rk_scale * (u_sub.norm(dim=0) / gn_ap.clamp_min(gn_min)),
            torch.zeros_like(gn_ap),
        )
        if self.apollo_scale_clamp_mode == "trust_abs":
            s_ceil = float(self.apollo_mom_trust_ratio) / max(float(self.apollo_eps), 1e-12)
            s_raw = s_raw.clamp_max(s_ceil)
            if is_vocab:
                s_raw = torch.where(gn_ap > 1e-12, s_raw, torch.zeros_like(s_raw))
        elif self.apollo_scale_clamp_mode == "standard_10":
            s_raw = torch.where(gn_ap > 1e-8, s_raw.clamp(0.05, 10.0), torch.zeros_like(s_raw))
        elif self.apollo_scale_clamp_mode == "median_rel":
            pos_ap = s_raw > 0.0
            if bool(pos_ap.any().item()):
                s_med = s_raw[pos_ap].median()
                s_raw = torch.where(pos_ap, s_raw.clamp_max(8.0 * s_med), s_raw)

        if self.apollo_norm_limiter:
            if vocab_active_slice is not None and is_vocab:
                prev_se = ap_st.get("ap_prev_s")
                if prev_se is None or int(prev_se.shape[0]) != int(ap_v.shape[1]):
                    prev_se = torch.zeros((int(ap_v.shape[1]),), device=s_raw.device, dtype=torch.bfloat16)
                    if not dry_run:
                        ap_st["ap_prev_s"] = prev_se
                p_f32 = prev_se[vocab_active_slice].float()
                s_raw = torch.where(
                    p_f32 > 0.0,
                    torch.minimum(s_raw, float(self.apollo_norm_growth_bound) * p_f32),
                    s_raw,
                )
                if not dry_run:
                    prev_se[vocab_active_slice] = s_raw.detach().to(torch.bfloat16)
            else:
                prev_s: Tensor | None = ap_st.get("ap_prev_s")
                if prev_s is not None and prev_s.shape == s_raw.shape:
                    p_f32 = prev_s.float()
                    s_raw = torch.where(
                        p_f32 > 0.0,
                        torch.minimum(s_raw, float(self.apollo_norm_growth_bound) * p_f32),
                        s_raw,
                    )
                if not dry_run:
                    ap_st["ap_prev_s"] = s_raw.detach().to(torch.bfloat16)

        if (
            self.apollo_scale_clamp_mode == "trust_abs"
            and self.apollo_layer_trust_cap is not None
            and float(self.apollo_layer_trust_cap) > 0.0
        ):
            est_u_rms_t = float(lr) * torch.sqrt(
                (s_raw.square() * gn_ap.square()).sum() / max(float(total_elems), 1.0)
            )
            max_u_rms = float(self.apollo_layer_trust_cap) * float(ap_st.get("init_w_rms", 0.02))
            s_raw = torch.where(
                (est_u_rms_t > max_u_rms) & (est_u_rms_t > 1e-12),
                s_raw * (max_u_rms / est_u_rms_t.clamp_min(1e-12)),
                s_raw,
            )

        return s_raw

    def _prepare_target_oh(
        self,
        target: Tensor,
        num_classes: int,
        n_rows: int,
        device: torch.device,
    ) -> Tensor:
        if self.error_mode == "mse":
            target_f = target.to(device=device, dtype=torch.float32)
            if target_f.numel() == n_rows * num_classes:
                return target_f.reshape(n_rows, num_classes)
            if target_f.ndim >= 2 and target_f.shape[0] == n_rows:
                return target_f.reshape(n_rows, -1)
            if target_f.ndim == 1 and n_rows % max(int(target_f.shape[0]), 1) == 0:
                seq_len = n_rows // int(target_f.shape[0])
                return (
                    target_f.repeat_interleave(seq_len)
                    .unsqueeze(-1)
                    .expand(n_rows, num_classes)
                )
            return target_f.reshape(-1, num_classes)

        target_dev = target.to(device).reshape(-1)
        if target_dev.shape[0] != n_rows and n_rows % max(int(target_dev.shape[0]), 1) == 0:
            seq_len = n_rows // int(target_dev.shape[0])
            target_dev = target_dev.repeat_interleave(seq_len)
        return F.one_hot(target_dev, num_classes=num_classes).to(torch.float32)

    def _class_residual_from_logits(
        self, logits_f: Tensor, target_oh_f: Tensor
    ) -> Tensor:
        if self.error_mode == "softmax":
            probs = F.softmax(logits_f / self.tau, dim=-1)
            return (target_oh_f - probs) / self.tau
        if self.error_mode == "margin":
            m = self.margin
            e_pos = target_oh_f * (logits_f < m).to(torch.float32)
            e_neg = (1.0 - target_oh_f) * (logits_f > -m).to(torch.float32)
            return (e_pos - e_neg) * 0.25
        if self.error_mode == "argmax":
            num_classes = int(logits_f.shape[-1])
            pred_oh = F.one_hot(
                logits_f.argmax(dim=-1), num_classes=num_classes
            ).to(torch.float32)
            return (target_oh_f - pred_oh) * 0.5
        pred_b = (logits_f > 0.0).to(torch.float32)
        return (target_oh_f - pred_b) * 0.5

    def _prepare_block_target(
        self,
        target: Tensor,
        num_classes: int,
        n_rows: int,
        device: torch.device,
    ) -> Tensor:
        """Prepare target representation without materializing huge one-hot tensors."""
        if self.error_mode != "mse" and num_classes > 1024:
            target_idx = target.to(device).reshape(-1)
            if (
                target_idx.shape[0] != n_rows
                and n_rows % max(int(target_idx.shape[0]), 1) == 0
            ):
                target_idx = target_idx.repeat_interleave(
                    n_rows // int(target_idx.shape[0])
                )
            self._last_target_idx = target_idx.long()
            return torch.empty((0, num_classes), device=device, dtype=torch.float32)
        self._last_target_idx = None
        return self._prepare_target_oh(target, num_classes, n_rows, device)

    def _prepare_targets_and_e_out(
        self, logits: Tensor, target: Tensor, *, record_step_loss: bool = True
    ) -> tuple[Tensor, Tensor]:
        if record_step_loss:
            self._last_step_loss_t = None
        logits_2d = logits.reshape(-1, logits.shape[-1]) if logits.ndim > 2 else logits
        num_classes = int(logits_2d.shape[-1])
        n_rows = int(logits_2d.shape[0])
        if self.error_mode != "mse" and num_classes > 1024:
            target_idx = target.to(logits_2d.device).reshape(-1)
            if (
                target_idx.shape[0] != n_rows
                and n_rows % max(int(target_idx.shape[0]), 1) == 0
            ):
                target_idx = target_idx.repeat_interleave(
                    n_rows // int(target_idx.shape[0])
                )
            target_idx = target_idx.long()
            self._last_target_idx = target_idx
            out_dt = (
                torch.float32
                if (n_rows * num_classes <= 67_108_864 or logits_2d.dtype != torch.float16)
                else torch.float16
            )
            if self.error_mode == "softmax" and logits_2d.device.type == "cuda":
                res_ce = cuda_softmax_ce_residual(
                    logits_2d, target_idx, tau=float(self.tau), out_dtype=out_dt
                )
                if res_ce is not None:
                    e_out_tr, loss_mean_t = res_ce
                    if record_step_loss:
                        self._last_step_loss_t = loss_mean_t
                    return e_out_tr, torch.empty(
                        (0, num_classes), device=logits_2d.device, dtype=torch.float32
                    )
            e_out = torch.empty(
                (n_rows, num_classes), device=logits_2d.device, dtype=out_dt
            )
            loss_sum_t: Tensor | None = (
                torch.zeros((), device=logits_2d.device, dtype=torch.float32)
                if (record_step_loss and self.error_mode == "softmax" and n_rows > 0)
                else None
            )
            chunk_rows = 256
            for s in range(0, n_rows, chunk_rows):
                e = min(s + chunk_rows, n_rows)
                lc = logits_2d[s:e].to(torch.float32)
                yc = target_idx[s:e].unsqueeze(1)
                if self.error_mode == "softmax":
                    if loss_sum_t is not None:
                        loss_sum_t = loss_sum_t + (
                            torch.logsumexp(lc, dim=-1, keepdim=True) - lc.gather(1, yc)
                        ).sum()
                    p = F.softmax(lc / self.tau, dim=-1)
                    p.neg_()
                    p.scatter_add_(
                        1,
                        yc,
                        torch.ones(
                            (e - s, 1), device=logits_2d.device, dtype=torch.float32
                        ),
                    )
                    p.div_(self.tau)
                    e_out[s:e] = p.to(out_dt)
                elif self.error_mode == "margin":
                    m = self.margin
                    out_c = torch.where(lc > -m, -0.25, 0.0)
                    tv = torch.where(lc.gather(1, yc) < m, 0.25, 0.0)
                    out_c.scatter_(1, yc, tv)
                    e_out[s:e] = out_c.to(out_dt)
                elif self.error_mode == "argmax":
                    pred_c = lc.argmax(dim=-1, keepdim=True)
                    out_c = torch.zeros_like(lc)
                    out_c.scatter_add_(
                        1,
                        yc,
                        torch.full(
                            (e - s, 1),
                            0.5,
                            device=logits_2d.device,
                            dtype=torch.float32,
                        ),
                    )
                    out_c.scatter_add_(
                        1,
                        pred_c,
                        torch.full(
                            (e - s, 1),
                            -0.5,
                            device=logits_2d.device,
                            dtype=torch.float32,
                        ),
                    )
                    e_out[s:e] = out_c.to(out_dt)
                else:
                    out_c = torch.where(lc > 0.0, -0.5, 0.0)
                    tv = torch.where(lc.gather(1, yc) > 0.0, 0.0, 0.5)
                    out_c.scatter_(1, yc, tv)
                    e_out[s:e] = out_c.to(out_dt)
            if loss_sum_t is not None and n_rows > 0:
                self._last_step_loss_t = loss_sum_t / float(n_rows)
            return e_out, torch.empty(
                (0, num_classes), device=logits_2d.device, dtype=torch.float32
            )

        self._last_target_idx = None
        logits_f = logits_2d.to(torch.float32)
        target_oh_f = self._prepare_target_oh(
            target, num_classes, n_rows, logits_2d.device
        )
        if self.error_mode == "mse":
            e_out = ((target_oh_f - logits_f) / self.tau).clamp(-2.5, 2.5)
        else:
            e_out = self._class_residual_from_logits(logits_f, target_oh_f)
        return e_out, target_oh_f

    def _compute_block_local_error(
        self,
        h_repr: Tensor,
        target_oh_f: Tensor,
        *,
        block_idx: int,
        dt: torch.dtype,
    ) -> Tensor:
        n_rows, d_b = int(h_repr.shape[0]), int(h_repr.shape[1])
        t_rows = int(target_oh_f.shape[0])
        c_dim = int(target_oh_f.shape[-1])
        t_idx_raw = self._last_target_idx if t_rows == 0 else None
        t_idx_for_ndfa: Tensor | None = None
        t_idx_for_rows: Tensor | None = None
        if t_rows == 0 and t_idx_raw is not None:
            t_idx_flat = t_idx_raw.reshape(-1)
            idx_rows = int(t_idx_flat.shape[0])
            if idx_rows == n_rows:
                t_idx_for_ndfa = t_idx_flat
                t_idx_for_rows = t_idx_flat
            elif n_rows > idx_rows and n_rows % max(idx_rows, 1) == 0:
                t_idx_for_ndfa = t_idx_flat
                t_idx_for_rows = t_idx_flat.repeat_interleave(n_rows // idx_rows)
            elif idx_rows > n_rows and idx_rows % max(n_rows, 1) == 0:
                t_idx_for_rows = t_idx_flat.view(n_rows, idx_rows // n_rows)[:, 0]
                t_idx_for_ndfa = t_idx_for_rows
            else:
                t_idx_for_ndfa = t_idx_flat[:n_rows]
                t_idx_for_rows = t_idx_for_ndfa
            t_use = target_oh_f
            eff_t_rows = idx_rows
        else:
            eff_t_rows = t_rows
            if t_rows == n_rows:
                t_use = target_oh_f
            elif n_rows > t_rows and n_rows % max(t_rows, 1) == 0:
                t_use = target_oh_f.repeat_interleave(n_rows // t_rows, dim=0)
            elif t_rows > n_rows and t_rows % max(n_rows, 1) == 0:
                t_use = target_oh_f.view(n_rows, t_rows // n_rows, c_dim).mean(dim=1)
            else:
                t_use = target_oh_f[:n_rows]

        if self._ndfa_bank is not None:
            lr = float(self.param_groups[0]["lr"])
            wd = float(self.param_groups[0]["weight_decay"])
            res_fn = (
                (lambda lf, tf: ((tf - lf) / self.tau).clamp(-2.5, 2.5))
                if self.error_mode == "mse"
                else self._class_residual_from_logits
            )
            h_in = (
                h_repr.view(eff_t_rows, n_rows // eff_t_rows, d_b)
                if (n_rows > eff_t_rows and n_rows % max(eff_t_rows, 1) == 0)
                else h_repr
            )
            g_ndfa = self._ndfa_bank.project_and_update(
                block_idx,
                h_in.to(dt),
                None,
                t_use,
                residual_fn=res_fn,
                error_mode=self.error_mode,
                lr=lr,
                weight_decay=wd,
                step_counter=self._step_counter,
                dt=dt,
                target_idx=t_idx_for_ndfa,
            )
            self._ndfa_bank.flush_shared_updates(
                lr=lr, weight_decay=wd, step_counter=self._step_counter
            )
            return g_ndfa.reshape(n_rows, d_b).to(dt)

        h_f = h_repr.float()
        r_inv = torch.rsqrt(h_f.square().mean(dim=-1, keepdim=True) + 1e-5)
        h_norm = (h_f * r_inv).to(dt)
        seed_b = (self.seed * 2654435761 + int(block_idx) * 97531 + 31337) & 0x7FFFFFFF

        if self.error_mode == "mse":
            if c_dim > d_b:
                p_mat = self._stateless_rademacher(
                    c_dim, d_b, seed_b, h_repr.device, torch.float32, 1.0 / math.sqrt(float(c_dim))
                )
                t_proj = t_use.float() @ p_mat
                g_norm = ((t_proj - h_norm.float()) / self.tau).clamp(-2.5, 2.5)
            else:
                k_views = max(1, min(4, 256 // max(c_dim, 1), max(1, d_b // max(c_dim, 1))))
                tot_c = k_views * c_dim
                p_mat = self._stateless_rademacher(
                    d_b, tot_c, seed_b, h_repr.device, dt, 1.0 / math.sqrt(float(d_b))
                )
                pred = (h_norm @ p_mat).float().view(n_rows, k_views, c_dim)
                delta = ((t_use.float().unsqueeze(1) - pred) / (self.tau * float(k_views))).clamp(
                    -2.5, 2.5
                )
                g_norm = (delta.reshape(n_rows, tot_c).to(dt) @ p_mat.T).float() * (
                    1.0 / math.sqrt(max(float(c_dim), 1.0))
                )
        elif t_idx_for_rows is not None or c_dim > 1024:
            sub_dim = min(256, max(128, 2 * d_b) if d_b >= 64 else max(16, d_b))
            p_mat = self._stateless_rademacher(
                d_b, sub_dim, seed_b, h_repr.device, dt, 1.0 / math.sqrt(float(d_b))
            )
            z_loc = (h_norm @ p_mat).float()
            cw_seed = (seed_b * 2654435761 + 40503) & 0x7FFFFFFF
            if t_idx_for_rows is not None:
                t_code = _stateless_rademacher_codewords(
                    t_idx_for_rows, sub_dim, cw_seed, torch.float32, 1.0
                )
            else:
                # Rare path if caller passed dense (n_rows, >1024) target_oh directly
                t_idx_fb = t_use.argmax(dim=-1)
                t_code = _stateless_rademacher_codewords(
                    t_idx_fb, sub_dim, cw_seed, torch.float32, 1.0
                )
            delta = (t_code - torch.tanh(z_loc)) * (1.0 / math.sqrt(float(sub_dim)))
            g_norm = (delta.to(dt) @ p_mat.T).float() * 3.0
        else:
            k_views = max(1, min(6, 256 // max(c_dim, 1), max(1, d_b // max(c_dim, 1))))
            tot_c = k_views * c_dim
            p_mat = self._stateless_rademacher(
                d_b, tot_c, seed_b, h_repr.device, dt, 1.0 / math.sqrt(float(d_b))
            )
            z_loc = (h_norm @ p_mat).float().view(n_rows, k_views, c_dim) * 3.0
            delta = self._class_residual_from_logits(
                z_loc.reshape(n_rows * k_views, c_dim),
                t_use.unsqueeze(1).expand(n_rows, k_views, c_dim).reshape(n_rows * k_views, c_dim),
            )
            delta = delta / float(k_views)
            g_norm = (delta.reshape(n_rows, tot_c).to(dt) @ p_mat.T).float() * 3.0

        hn_f = h_norm.float()
        rel_r = (r_inv / r_inv.mean().clamp_min(1e-5)).clamp(0.25, 2.5)
        return ((g_norm - hn_f * (g_norm * hn_f).mean(dim=-1, keepdim=True)) * rel_r).to(dt)

    def _backward_transformer_block(
        self,
        blk,
        e_tok: Tensor,
        b_sz: int,
        t_len: int,
        b_t: int,
        d: int,
        dt: torch.dtype,
        cache_map: dict[nn.Linear, tuple[Tensor, Tensor]],
        layer_errors: dict[int, Tensor],
        layer_to_idx: dict[nn.Linear, int],
        *,
        need_input_grad: bool = True,
    ) -> Tensor:
        e_flat = e_tok.reshape(b_t, d)
        ef2 = 0.5 * e_flat
        layer_errors[layer_to_idx[blk.ffn_fc2]] = ef2
        w_ffn2 = self._effective_weight(blk.ffn_fc2, dt)
        e_ffn1 = self._apply_gate(
            ef2 @ w_ffn2, self._gate_from_cache(cache_map, blk.ffn_fc1, e_tok.device), dt
        )
        layer_errors[layer_to_idx[blk.ffn_fc1]] = e_ffn1
        if need_input_grad:
            w_ffn1 = self._effective_weight(blk.ffn_fc1, dt)
            e_hn2 = self._rms_tangent(
                e_ffn1 @ w_ffn1, self._unpack_x_from_cache(cache_map, blk.ffn_fc1, dt), dt
            )
            e_mid = e_tok + e_hn2.view(b_sz, t_len, d)
        else:
            e_mid = e_tok

        eo = 0.5 * e_mid.reshape(b_t, d)
        layer_errors[layer_to_idx[blk.out_proj]] = eo
        w_out = self._effective_weight(blk.out_proj, dt)
        e_ctx_h = (
            (eo @ w_out)
            .view(b_sz, t_len, blk.num_heads, blk.head_dim)
            .transpose(1, 2)
        )
        hn1 = self._unpack_x_from_cache(cache_map, blk.v_proj, dt)
        nh, hd = blk.num_heads, blk.head_dim
        if hn1 is not None and hn1.shape[0] == b_t and self.act_cache_mode != "bit1":
            if blk.trainable_qk:
                qw = self._effective_weight(blk.q_proj, dt).T
                kw = self._effective_weight(blk.k_proj, dt).T
            else:
                qw, kw = blk.get_qk_weights(e_tok.device, dt)
            q = (hn1 @ qw).view(b_sz, t_len, nh, hd).transpose(1, 2)
            k = (hn1 @ kw).view(b_sz, t_len, nh, hd).transpose(1, 2)

            if blk.attn_forward_mode == "chunked":
                cs = int(blk.attn_chunk_size)
                qf = q.float()
                kf = k.float()
                ef = e_ctx_h.float()
                ab = blk.attn_bias[:, :, :t_len, :t_len].to(
                    device=e_tok.device, dtype=torch.float32
                )
                e_v_f = torch.zeros_like(ef)
                e_q_f = torch.zeros_like(ef) if blk.trainable_qk else None
                e_k_f = torch.zeros_like(ef) if blk.trainable_qk else None
                if blk.trainable_qk:
                    wv = self._effective_weight(blk.v_proj, dt)
                    bv = self._effective_bias(blk.v_proj, dt)
                    vf = blk.v_act(F.linear(hn1, wv, bv)).view(b_sz, t_len, nh, hd).transpose(1, 2).float()
                else:
                    vf = None

                for t0 in range(0, t_len, cs):
                    t1 = min(t_len, t0 + cs)
                    qc = qf[:, :, t0:t1, :]
                    ec = ef[:, :, t0:t1, :]
                    m_i = torch.full(
                        (b_sz, nh, t1 - t0, 1), -1e9, device=e_tok.device, dtype=torch.float32
                    )
                    l_i = torch.zeros(
                        (b_sz, nh, t1 - t0, 1), device=e_tok.device, dtype=torch.float32
                    )
                    o_i = (
                        torch.zeros(
                            (b_sz, nh, t1 - t0, hd), device=e_tok.device, dtype=torch.float32
                        )
                        if vf is not None
                        else None
                    )
                    k_limit = t1 if blk.causal else t_len
                    for s0 in range(0, k_limit, cs):
                        s1 = min(k_limit, s0 + cs)
                        sc = torch.matmul(qc, kf[:, :, s0:s1, :].transpose(-2, -1)) + ab[:, :, t0:t1, s0:s1]
                        m_blk = sc.amax(dim=-1, keepdim=True)
                        m_new = torch.maximum(m_i, m_blk)
                        alpha = torch.exp(m_i - m_new)
                        p_blk = torch.exp(sc - m_new)
                        l_i = l_i * alpha + p_blk.sum(dim=-1, keepdim=True)
                        if o_i is not None and vf is not None:
                            o_i = o_i * alpha + torch.matmul(p_blk, vf[:, :, s0:s1, :])
                        m_i = m_new

                    inv_l = 1.0 / l_i.clamp_min(1e-12)
                    delta_c = (
                        (ec * (o_i * inv_l)).sum(dim=-1, keepdim=True)
                        if (o_i is not None)
                        else None
                    )
                    for s0 in range(0, k_limit, cs):
                        s1 = min(k_limit, s0 + cs)
                        kc = kf[:, :, s0:s1, :]
                        sc = torch.matmul(qc, kc.transpose(-2, -1)) + ab[:, :, t0:t1, s0:s1]
                        p_blk = torch.exp(sc - m_i) * inv_l
                        e_v_f[:, :, s0:s1, :] += torch.matmul(p_blk.transpose(-2, -1), ec)
                        if (
                            e_q_f is not None
                            and e_k_f is not None
                            and vf is not None
                            and delta_c is not None
                        ):
                            dp = torch.matmul(ec, vf[:, :, s0:s1, :].transpose(-2, -1))
                            ds = p_blk * (dp - delta_c)
                            e_q_f[:, :, t0:t1, :] += torch.matmul(ds, kc)
                            e_k_f[:, :, s0:s1, :] += torch.matmul(ds.transpose(-2, -1), qc)

                e_v_raw = e_v_f.to(dt).transpose(1, 2).reshape(b_t, d)
                e_q_raw = e_q_f.to(dt).transpose(1, 2).reshape(b_t, d) if e_q_f is not None else None
                e_k_raw = e_k_f.to(dt).transpose(1, 2).reshape(b_t, d) if e_k_f is not None else None
            else:
                scores = (
                    torch.matmul(q, k.transpose(-2, -1)).float()
                    + blk.attn_bias[:, :, :t_len, :t_len].to(
                        device=e_tok.device, dtype=torch.float32
                    )
                )
                p_f = F.softmax(scores, dim=-1)
                e_v_raw = (
                    torch.matmul(p_f.to(dt).transpose(-2, -1), e_ctx_h)
                    .transpose(1, 2)
                    .reshape(b_t, d)
                )
                if blk.trainable_qk:
                    wv = self._effective_weight(blk.v_proj, dt)
                    bv = self._effective_bias(blk.v_proj, dt)
                    vf = (
                        blk.v_act(F.linear(hn1, wv, bv))
                        .view(b_sz, t_len, nh, hd)
                        .transpose(1, 2)
                        .float()
                    )
                    ef = e_ctx_h.float()
                    dp = torch.matmul(ef, vf.transpose(-2, -1))
                    ds = p_f * (dp - (p_f * dp).sum(dim=-1, keepdim=True))
                    e_q_raw = torch.matmul(ds, k.float()).to(dt).transpose(1, 2).reshape(b_t, d)
                    e_k_raw = torch.matmul(ds.transpose(-2, -1), q.float()).to(dt).transpose(1, 2).reshape(b_t, d)
                else:
                    e_q_raw = None
                    e_k_raw = None
        else:
            sa_t = blk.get_static_attn_t(t_len, e_tok.device, dt)
            e_v_raw = torch.matmul(sa_t, e_ctx_h).transpose(1, 2).reshape(b_t, d)
            if blk.trainable_qk:
                e_q_raw = e_ctx_h.transpose(1, 2).reshape(b_t, d)
                e_k_raw = e_q_raw
            else:
                e_q_raw = None
                e_k_raw = None

        e_v = self._apply_gate(
            e_v_raw, self._gate_from_cache(cache_map, blk.v_proj, e_tok.device), dt
        )
        layer_errors[layer_to_idx[blk.v_proj]] = e_v
        if blk.trainable_qk and e_q_raw is not None and e_k_raw is not None:
            layer_errors[layer_to_idx[blk.q_proj]] = e_q_raw
            layer_errors[layer_to_idx[blk.k_proj]] = e_k_raw
        if not need_input_grad:
            return e_tok
        w_v = self._effective_weight(blk.v_proj, dt)
        grad_hn1 = e_v @ w_v
        if blk.trainable_qk and e_q_raw is not None and e_k_raw is not None:
            w_q = self._effective_weight(blk.q_proj, dt)
            w_k = self._effective_weight(blk.k_proj, dt)
            grad_hn1 = grad_hn1 + (e_q_raw @ w_q) + (e_k_raw @ w_k)
        e_hn1 = self._rms_tangent(grad_hn1, hn1, dt)
        return e_mid + e_hn1.view(b_sz, t_len, d)

    def _gpt_neox_causal_mask_and_rope(
        self, gnx: nn.Module, h: Tensor
    ) -> tuple[Tensor | None, Tensor, tuple[Tensor, Tensor]]:
        b_sz, t_len = int(h.shape[0]), int(h.shape[1])
        dev = h.device
        position_ids = torch.arange(t_len, device=dev).unsqueeze(0)
        position_embeddings = gnx.rotary_emb(h, position_ids=position_ids)  # type: ignore[operator]
        causal_mask: Tensor | None = None
        used_mask_helper = False
        try:
            from transformers.masking_utils import create_causal_mask

            causal_mask = create_causal_mask(
                config=gnx.config,  # type: ignore[attr-defined]
                inputs_embeds=h,
                attention_mask=None,
                cache=None,
                position_ids=position_ids,
            )
            used_mask_helper = True
        except Exception:
            causal_mask = None
        if not used_mask_helper and getattr(gnx.config, "_attn_implementation", "eager") == "eager":
            min_v = torch.finfo(h.dtype).min
            causal_mask = torch.triu(
                torch.full((1, 1, t_len, t_len), min_v, device=dev, dtype=h.dtype),
                diagonal=1,
            )
        return causal_mask, position_ids, position_embeddings

    def _backward_gpt_neox_layer(
        self,
        blk: nn.Module,
        e_tok: Tensor,
        b_sz: int,
        t_len: int,
        b_t: int,
        d: int,
        dt: torch.dtype,
        cache_map: dict[nn.Linear, tuple[Tensor, Tensor]],
        ln_rstd_map: dict[nn.LayerNorm, Tensor],
        pos_emb: tuple[Tensor, Tensor] | None,
        layer_errors: dict[int, Tensor],
        layer_to_idx: dict[nn.Linear, int],
        *,
        need_input_grad: bool = True,
        precomputed_e_ctx: Tensor | None = None,
        cached_causal_mask: Tensor | None = None,
    ) -> Tensor:
        e_flat = e_tok.reshape(b_t, d)

        # 1. MLP branch: dense_4h_to_h <- GELU (1-bit gated) <- dense_h_to_4h <- post_attention_layernorm
        fc2 = blk.mlp.dense_4h_to_h  # type: ignore[union-attr]
        fc1 = blk.mlp.dense_h_to_4h  # type: ignore[union-attr]
        layer_errors[layer_to_idx[fc2]] = e_flat
        w_fc2 = self._effective_weight(fc2, dt)
        e_fc1 = self._apply_gate(
            e_flat @ w_fc2, self._gate_from_cache(cache_map, fc1, e_tok.device), dt
        )
        layer_errors[layer_to_idx[fc1]] = e_fc1
        use_parallel = bool(getattr(blk, "use_parallel_residual", True))
        need_e_hn_mlp = need_input_grad or (not use_parallel)
        post_ln: nn.LayerNorm = blk.post_attention_layernorm  # type: ignore[assignment]
        need_dy_fc1 = need_e_hn_mlp or (
            self.train_layernorm
            and post_ln.elementwise_affine
            and self.update_mode == "stochastic_ulp"
            and self.act_cache_mode != "bit1"
        )
        if need_dy_fc1:
            w_fc1 = self._effective_weight(fc1, dt)
            dy_fc1 = e_fc1 @ w_fc1
            self._record_ln_grad_from_downstream(
                post_ln, fc1, e_fc1, cache_map=cache_map, precomputed_dy=dy_fc1
            )
            if need_e_hn_mlp:
                hn_mlp = self._unpack_x_from_cache(cache_map, fc1, dt)
                e_hn_mlp = _layernorm_vjp(
                    dy_fc1, hn_mlp, post_ln, ln_rstd_map.get(post_ln), dt
                ).view(b_sz, t_len, d)
            else:
                e_hn_mlp = e_tok
        else:
            e_hn_mlp = e_tok

        e_attn_out = e_tok if use_parallel else (e_tok + e_hn_mlp)
        e_attn_flat = e_attn_out.reshape(b_t, d)

        # 2. Attention branch: dense <- causal RoPE attention <- query_key_value <- input_layernorm
        attn = blk.attention
        dense_lyr: nn.Linear = attn.dense  # type: ignore[assignment]
        qkv_lyr: nn.Linear = attn.query_key_value  # type: ignore[assignment]
        layer_errors[layer_to_idx[dense_lyr]] = e_attn_flat

        hd = int(attn.head_size)  # type: ignore[arg-type]
        nh = d // hd
        if precomputed_e_ctx is not None:
            e_ctx_h = precomputed_e_ctx.reshape(b_sz, t_len, nh, hd).transpose(1, 2)
        else:
            w_dense = self._effective_weight(dense_lyr, dt)
            e_ctx_h = (e_attn_flat @ w_dense).view(b_sz, t_len, nh, hd).transpose(1, 2)

        hn1 = self._unpack_x_from_cache(cache_map, qkv_lyr, dt)
        w_qkv: Tensor | None = None
        if hn1 is not None and hn1.shape[0] == b_t and self.act_cache_mode != "bit1":
            w_qkv = self._effective_weight(qkv_lyr, dt)
            b_qkv = self._effective_bias(qkv_lyr, dt)
            qkv = F.linear(hn1, w_qkv, b_qkv).view(b_sz, t_len, nh, 3 * hd).transpose(1, 2)
            q_raw, k_raw, v_raw = qkv.chunk(3, dim=-1)
            if pos_emb is not None:
                cos, sin = pos_emb
                q_rope, k_rope = _gpt_neox_apply_rope(q_raw, k_raw, cos, sin)
            else:
                cos = sin = None
                q_rope, k_rope = q_raw, k_raw

            scale = float(getattr(attn, "scaling", hd**-0.5))
            if e_tok.device.type == "cuda" and dt in (torch.float16, torch.bfloat16):
                dq_rope, dk_rope, dv = _sdpa_causal_vjp(q_rope, k_rope, v_raw, e_ctx_h, scale, dt)
            elif t_len <= 512 and (b_sz * nh * t_len * t_len <= 8_388_608):
                scores = torch.matmul(q_rope.float(), k_rope.float().transpose(-2, -1)) * scale
                c_mask = (
                    cached_causal_mask
                    if cached_causal_mask is not None
                    else torch.triu(
                        torch.full((1, 1, t_len, t_len), -1e9, device=e_tok.device, dtype=torch.float32),
                        diagonal=1,
                    )
                )
                p_f = F.softmax(scores + c_mask, dim=-1)
                dv = torch.matmul(p_f.to(dt).transpose(-2, -1), e_ctx_h)
                ef = e_ctx_h.float()
                dp = torch.matmul(ef, v_raw.float().transpose(-2, -1))
                ds = p_f * (dp - (p_f * dp).sum(dim=-1, keepdim=True))
                dq_rope = (torch.matmul(ds, k_rope.float()) * scale).to(dt)
                dk_rope = (torch.matmul(ds.transpose(-2, -1), q_rope.float()) * scale).to(dt)
            else:
                cs = 128
                qf = q_rope.float()
                kf = k_rope.float()
                vf = v_raw.float()
                ef = e_ctx_h.float()
                e_v_f = torch.zeros_like(ef)
                e_q_f = torch.zeros_like(ef)
                e_k_f = torch.zeros_like(ef)
                for t0 in range(0, t_len, cs):
                    t1 = min(t_len, t0 + cs)
                    qc = qf[:, :, t0:t1, :]
                    ec = ef[:, :, t0:t1, :]
                    m_i = torch.full((b_sz, nh, t1 - t0, 1), -1e9, device=e_tok.device, dtype=torch.float32)
                    l_i = torch.zeros((b_sz, nh, t1 - t0, 1), device=e_tok.device, dtype=torch.float32)
                    o_i = torch.zeros((b_sz, nh, t1 - t0, hd), device=e_tok.device, dtype=torch.float32)
                    for s0 in range(0, t1, cs):
                        s1 = min(t1, s0 + cs)
                        sc = torch.matmul(qc, kf[:, :, s0:s1, :].transpose(-2, -1)) * scale
                        if s1 > t0:
                            q_pos = torch.arange(t0, t1, device=e_tok.device).unsqueeze(1)
                            k_pos = torch.arange(s0, s1, device=e_tok.device).unsqueeze(0)
                            sc = sc.masked_fill((k_pos > q_pos).view(1, 1, t1 - t0, s1 - s0), -1e9)
                        m_blk = sc.amax(dim=-1, keepdim=True)
                        m_new = torch.maximum(m_i, m_blk)
                        alpha = torch.exp(m_i - m_new)
                        p_blk = torch.exp(sc - m_new)
                        l_i = l_i * alpha + p_blk.sum(dim=-1, keepdim=True)
                        o_i = o_i * alpha + torch.matmul(p_blk, vf[:, :, s0:s1, :])
                        m_i = m_new
                    inv_l = 1.0 / l_i.clamp_min(1e-12)
                    delta_c = (ec * (o_i * inv_l)).sum(dim=-1, keepdim=True)
                    for s0 in range(0, t1, cs):
                        s1 = min(t1, s0 + cs)
                        kc = kf[:, :, s0:s1, :]
                        sc = torch.matmul(qc, kc.transpose(-2, -1)) * scale
                        if s1 > t0:
                            q_pos = torch.arange(t0, t1, device=e_tok.device).unsqueeze(1)
                            k_pos = torch.arange(s0, s1, device=e_tok.device).unsqueeze(0)
                            sc = sc.masked_fill((k_pos > q_pos).view(1, 1, t1 - t0, s1 - s0), -1e9)
                        p_blk = torch.exp(sc - m_i) * inv_l
                        e_v_f[:, :, s0:s1, :] += torch.matmul(p_blk.transpose(-2, -1), ec)
                        dp = torch.matmul(ec, vf[:, :, s0:s1, :].transpose(-2, -1))
                        ds = p_blk * (dp - delta_c)
                        e_q_f[:, :, t0:t1, :] += torch.matmul(ds, kc) * scale
                        e_k_f[:, :, s0:s1, :] += torch.matmul(ds.transpose(-2, -1), qc) * scale
                dv = e_v_f.to(dt)
                dq_rope = e_q_f.to(dt)
                dk_rope = e_k_f.to(dt)

            if cos is not None and sin is not None:
                dq_raw, dk_raw = _gpt_neox_apply_rope(dq_rope, dk_rope, cos, -sin)
            else:
                dq_raw, dk_raw = dq_rope, dk_rope
            e_qkv = torch.cat([dq_raw, dk_raw, dv], dim=-1).transpose(1, 2).reshape(b_t, 3 * d).to(dt)
        else:
            e_q_fb = e_ctx_h
            e_k_fb = e_ctx_h
            e_v_fb = e_ctx_h
            e_qkv = torch.cat([e_q_fb, e_k_fb, e_v_fb], dim=-1).transpose(1, 2).reshape(b_t, 3 * d).to(dt)

        layer_errors[layer_to_idx[qkv_lyr]] = e_qkv
        in_ln: nn.LayerNorm = blk.input_layernorm  # type: ignore[assignment]
        need_dy_qkv = need_input_grad or (
            self.train_layernorm
            and in_ln.elementwise_affine
            and self.update_mode == "stochastic_ulp"
            and self.act_cache_mode != "bit1"
        )
        if not need_dy_qkv:
            return e_tok
        if w_qkv is None:
            w_qkv = self._effective_weight(qkv_lyr, dt)
        dy_qkv = e_qkv @ w_qkv
        self._record_ln_grad_from_downstream(
            in_ln, qkv_lyr, e_qkv, cache_map=cache_map, precomputed_dy=dy_qkv
        )
        if not need_input_grad:
            return e_tok
        e_hn_attn = _layernorm_vjp(
            dy_qkv, hn1, in_ln, ln_rstd_map.get(in_ln), dt
        ).view(b_sz, t_len, d)

        if use_parallel:
            return e_tok + e_hn_mlp + e_hn_attn
        return e_attn_out + e_hn_attn

    def _backward_mixer_block(
        self,
        blk,
        e_tok: Tensor,
        b_sz: int,
        t_len: int,
        b_t: int,
        d: int,
        dt: torch.dtype,
        cache_map: dict[nn.Linear, tuple[Tensor, Tensor]],
        layer_errors: dict[int, Tensor],
        layer_to_idx: dict[nn.Linear, int],
    ) -> Tensor:
        ec2 = 0.5 * e_tok.reshape(b_t, d)
        layer_errors[layer_to_idx[blk.channel_fc2]] = ec2
        w_cfc2 = self._effective_weight(blk.channel_fc2, dt)
        ec1 = self._apply_gate(
            ec2 @ w_cfc2,
            self._gate_from_cache(cache_map, blk.channel_fc1, e_tok.device),
            dt,
        )
        layer_errors[layer_to_idx[blk.channel_fc1]] = ec1
        w_cfc1 = self._effective_weight(blk.channel_fc1, dt)
        e_hn2 = self._rms_tangent(
            ec1 @ w_cfc1, self._unpack_x_from_cache(cache_map, blk.channel_fc1, dt), dt
        )
        e_mid = e_tok + e_hn2.view(b_sz, t_len, d)

        et2 = 0.5 * e_mid.transpose(1, 2).contiguous().reshape(b_sz * d, t_len)
        layer_errors[layer_to_idx[blk.token_fc2]] = et2
        w_tfc2 = self._effective_weight(blk.token_fc2, dt)
        et1 = self._apply_gate(
            et2 @ w_tfc2,
            self._gate_from_cache(cache_map, blk.token_fc1, e_tok.device),
            dt,
        )
        layer_errors[layer_to_idx[blk.token_fc1]] = et1
        w_tfc1 = self._effective_weight(blk.token_fc1, dt)
        e_tok_in = (et1 @ w_tfc1).view(b_sz, d, t_len).transpose(1, 2).contiguous()
        hn1_tok = self._unpack_x_from_cache(cache_map, blk.token_fc1, dt)
        hn1_seq = (
            hn1_tok.view(b_sz, d, t_len).transpose(1, 2).contiguous()
            if (hn1_tok is not None and hn1_tok.numel() == b_t * d)
            else None
        )
        return e_mid + self._rms_tangent(e_tok_in, hn1_seq, dt)

    def _backward_resmlp_block(
        self,
        blk,
        e_out_blk: Tensor,
        dt: torch.dtype,
        cache_map: dict[nn.Linear, tuple[Tensor, Tensor]],
        layer_errors: dict[int, Tensor],
        layer_to_idx: dict[nn.Linear, int],
    ) -> Tensor:
        ef2 = 0.5 * e_out_blk
        layer_errors[layer_to_idx[blk.fc2]] = ef2
        w_fc2 = self._effective_weight(blk.fc2, dt)
        ef1 = self._apply_gate(
            ef2 @ w_fc2,
            self._gate_from_cache(cache_map, blk.fc1, e_out_blk.device),
            dt,
        )
        layer_errors[layer_to_idx[blk.fc1]] = ef1
        w_fc1 = self._effective_weight(blk.fc1, dt)
        hn = self._unpack_x_from_cache(cache_map, blk.fc1, dt)
        return e_out_blk + self._rms_tangent(ef1 @ w_fc1, hn, dt)

    def _backward_recurrent_cell(
        self,
        ef: Tensor,
        b_t_ref: int,
        dt: torch.dtype,
        cache_map: dict[nn.Linear, tuple[Tensor, Tensor]],
        gate_traces_map: dict[nn.Linear, tuple[Tensor, object]],
        seq_shape: tuple[int, int] | None,
        layer_errors: dict[int, Tensor],
        bias_grads: dict[int, Tensor],
        layer_to_idx: dict[nn.Linear, int],
    ) -> None:
        from .models import LeakyRNN, MinGRU, _get_haar_dct_basis

        cell_layer = (
            self.model.cell
            if isinstance(self.model, LeakyRNN)
            else self.model.cell_candidate
        )
        h_dim = self.model.hidden_dim
        idx_cell = layer_to_idx[cell_layer]

        if isinstance(self.model, LeakyRNN) and self.model.return_sequences:
            if seq_shape is not None and seq_shape[0] * seq_shape[1] == b_t_ref:
                b_sz, t_len = seq_shape
            else:
                b_sz, t_len = 1, b_t_ref
            ef_seq = ef.view(b_sz, t_len, 2 * h_dim)
            ecand_dir = ef_seq[:, :, :h_dim]
            ehprev = ef_seq[:, :, h_dim:]
            al = self.model.alphas.to(device=ef.device, dtype=dt).view(1, h_dim)
            om_al = 1.0 - al
            w_hh = self._effective_weight(cell_layer, dt)[:, self.model.in_dim :]
            gate_all = self._gate_from_cache(cache_map, cell_layer, ef.device)
            has_gate = gate_all.numel() == b_t_ref * h_dim and self.gate_mode != "none"
            if has_gate:
                slp = self.leaky_slope if self.gate_mode == "leaky_relu" else 0.0
                g_seq = gate_all.to(dt).view(b_sz, t_len, h_dim) * (1.0 - slp) + slp
            x_cell = self._unpack_x_from_cache(cache_map, cell_layer, dt)
            hn_seq = (
                x_cell[:, self.model.in_dim :].view(b_sz, t_len, h_dim)
                if (x_cell is not None and x_cell.shape[0] == b_t_ref)
                else None
            )
            ec_seq = torch.empty(b_sz, t_len, h_dim, device=ef.device, dtype=dt)
            rev = torch.zeros(b_sz, h_dim, device=ef.device, dtype=dt)
            for t in range(t_len - 1, -1, -1):
                d_cand = ecand_dir[:, t, :] + om_al * rev
                ec_t = d_cand * g_seq[:, t, :] if has_gate else d_cand
                ec_seq[:, t, :] = ec_t
                if t > 0:
                    e_hn = ehprev[:, t, :] + ec_t @ w_hh
                    hn_t = hn_seq[:, t, :] if hn_seq is not None else None
                    rev = al * rev + self._rms_tangent(e_hn, hn_t, dt)
            layer_errors[idx_cell] = ec_seq.reshape(b_t_ref, h_dim)
            return

        d_hm = ef[:, :h_dim]
        d_hl = ef[:, h_dim:] - 0.35 * d_hm
        traces = gate_traces_map.get(cell_layer)

        if (
            isinstance(self.model, LeakyRNN)
            and traces is not None
            and isinstance(traces[1], tuple)
        ):
            g_proj, state_tuple = traces
            h_proj, ir_proj, t_len = state_tuple  # type: ignore[misc]
            b_sz = int(d_hm.shape[0])
            k_modes = int(g_proj.shape[1])
            phi = _get_haar_dct_basis(k_modes, int(t_len), ef.device, dt)
            g_proj_d = g_proj.to(device=ef.device, dtype=dt)
            h_proj_d = h_proj.to(device=ef.device, dtype=dt)
            ir_proj_d = ir_proj.to(device=ef.device, dtype=dt)
            al = self.model.alphas.to(device=ef.device, dtype=dt).view(1, h_dim)
            om_al = 1.0 - al
            w_hh = self._effective_weight(cell_layer, dt)[:, self.model.in_dim :]
            dm = d_hm * (1.0 / max(float(t_len), 1.0))
            e_proj = torch.zeros(b_sz, k_modes, h_dim, device=ef.device, dtype=dt)
            rev = d_hl.clone()
            g_tr = g_proj_d.transpose(1, 2).contiguous()
            h_tr = h_proj_d.transpose(1, 2).contiguous()
            ir_tr = ir_proj_d.transpose(1, 2).contiguous()
            for c1 in range(int(t_len), 0, -16):
                c0 = max(0, c1 - 16)
                p_sub = phi[:, c0:c1]
                gt_blk = torch.matmul(g_tr, p_sub)
                hn_blk = torch.matmul(h_tr, p_sub)
                ir_blk = torch.matmul(ir_tr, p_sub)
                ec_list: list[Tensor] = []
                for j in range(c1 - c0 - 1, -1, -1):
                    rev = rev + dm
                    ec_t = (om_al * rev) * gt_blk[:, :, j]
                    ec_list.append(ec_t)
                    if c0 + j > 0:
                        eh = ec_t @ w_hh
                        hn_j = hn_blk[:, :, j]
                        e_hn = eh - hn_j * (eh * hn_j).mean(dim=-1, keepdim=True)
                        rev = al * rev + ir_blk[:, :, j] * e_hn
                e_proj = e_proj + torch.matmul(p_sub, torch.stack(ec_list[::-1], dim=1))
            layer_errors[idx_cell] = e_proj.reshape(b_sz * k_modes, h_dim)
            bias_grads[idx_cell] = e_proj[:, 0, :].mean(dim=0)
            return

        if traces is not None and isinstance(traces[1], Tensor):
            cm_p, cl_p = traces
            b_sz = int(d_hm.shape[0])
            n_rows = int(cm_p.shape[0])
            is_proj_modes = n_rows > b_sz and n_rows % b_sz == 0
            if is_proj_modes:
                k_modes = n_rows // b_sz
                d_hm_use = d_hm.unsqueeze(1).expand(b_sz, k_modes, h_dim).reshape(n_rows, h_dim)
                d_hl_use = d_hl.unsqueeze(1).expand(b_sz, k_modes, h_dim).reshape(n_rows, h_dim)
            else:
                k_modes = 1
                d_hm_use, d_hl_use = d_hm, d_hl
            if self.gate_mode == "none" and not isinstance(self.model, MinGRU):
                layer_errors[idx_cell] = d_hm_use + d_hl_use
            else:
                layer_errors[idx_cell] = (
                    d_hm_use * cm_p.to(device=ef.device, dtype=dt)
                    + d_hl_use * cl_p.to(device=ef.device, dtype=dt)
                )
            if is_proj_modes:
                bias_grads[idx_cell] = (
                    layer_errors[idx_cell].view(b_sz, k_modes, h_dim)[:, 0, :].mean(dim=0)
                )
            if isinstance(self.model, MinGRU) and hasattr(self.model, "gate_proj"):
                g_tr = gate_traces_map.get(self.model.gate_proj)
                if g_tr is not None and isinstance(g_tr[1], Tensor):
                    gm_p, gl_p = g_tr
                    idx_gate = layer_to_idx[self.model.gate_proj]
                    layer_errors[idx_gate] = (
                        d_hm_use * gm_p.to(device=ef.device, dtype=dt)
                        + d_hl_use * gl_p.to(device=ef.device, dtype=dt)
                    )
                    if is_proj_modes:
                        bias_grads[idx_gate] = (
                            layer_errors[idx_gate].view(b_sz, k_modes, h_dim)[:, 0, :].mean(dim=0)
                        )
        else:
            layer_errors[idx_cell] = self._apply_gate(
                d_hm + d_hl, self._gate_from_cache(cache_map, cell_layer, ef.device), dt
            )

    def _compute_ndfa_errors(
        self,
        e_out: Tensor,
        target_oh_f: Tensor,
    ) -> tuple[dict[int, Tensor], set[int], float]:
        assert self._ndfa_bank is not None
        from .models import (
            CausalTransformer,
            LeakyRNN,
            MLPMixer,
            MinGRU,
            ResMLP,
            SequenceTransformer,
        )

        dt = self._model_compute_dtype()
        lr = float(self.param_groups[0]["lr"])
        wd = float(self.param_groups[0]["weight_decay"])
        layer_to_idx = {layer: i for i, layer in enumerate(self.layers)}
        layer_errors: dict[int, Tensor] = {}
        self._layer_bias_grads.clear()

        e_out_hid = (
            e_out * (1.0 / math.sqrt(max(float(e_out.shape[-1]), 1.0)))
            if self.error_mode == "mse"
            else e_out
        )
        res_fn = (
            (lambda lf, tf: ((tf - lf) / self.tau).clamp(-2.5, 2.5))
            if self.error_mode == "mse"
            else self._class_residual_from_logits
        )

        def _proj(slot_idx: int, h_in: Tensor, e_glob: Tensor, tgt_oh: Tensor) -> Tensor:
            return self._ndfa_bank.project_and_update(  # type: ignore[union-attr]
                slot_idx,
                h_in,
                e_glob,
                tgt_oh,
                residual_fn=res_fn,
                error_mode=self.error_mode,
                lr=lr,
                weight_decay=wd,
                step_counter=self._step_counter,
                dt=dt,
                target_idx=self._last_target_idx if tgt_oh.shape[0] == 0 else None,
            )

        def _proj_many(
            slot_indices: list[int], h_list: list[Tensor], e_glob: Tensor, tgt_oh: Tensor
        ) -> list[Tensor]:
            return self._ndfa_bank.project_and_update_batched(  # type: ignore[union-attr]
                slot_indices,
                h_list,
                e_glob,
                tgt_oh,
                residual_fn=res_fn,
                error_mode=self.error_mode,
                lr=lr,
                weight_decay=wd,
                step_counter=self._step_counter,
                dt=dt,
                layer_parallel=self.layer_parallel,
                num_streams=self.num_streams,
                target_idx=self._last_target_idx if tgt_oh.shape[0] == 0 else None,
            )

        zero_t: Tensor = self._get_device_tables(e_out.device)["zero_i64"]  # type: ignore[assignment]

        if self._effective_ndfa_granularity == "layer":
            last_idx = len(self.layers) - 1
            layer_errors[last_idx] = e_out.to(dt)
            b_tgt = (
                int(self._last_target_idx.shape[0])
                if (target_oh_f.shape[0] == 0 and self._last_target_idx is not None)
                else int(target_oh_f.shape[0])
            )
            slot_idxs: list[int] = []
            h_inputs: list[Tensor] = []
            flat_shapes: list[tuple[int, int] | None] = []
            for k in range(last_idx):
                lyr = self.layers[k]
                if (
                    isinstance(self.model, nn.Sequential)
                    and self.layers[k + 1] in self._cache
                    and self.layers[k + 1].in_features == lyr.out_features
                ):
                    h_k = self._unpack_x_from_cache(self._cache, self.layers[k + 1], dt)
                elif lyr in self._ndfa_post_acts:
                    pa = self._ndfa_post_acts[lyr]
                    if self.act_cache_mode == "bit1":
                        h_k = metal_unpack_activations_bit1(pa, lyr.out_features, dt)
                    else:
                        _, sc_pa_t = self._x_scale_arg(pa)
                        if sc_pa_t is not None:
                            h_k = (pa.float() * sc_pa_t.to(device=pa.device, dtype=torch.float32)).to(dt)
                        else:
                            sc_pa = float(getattr(pa, "_ap_scale", 1.0))
                            h_k = pa.to(dt) * sc_pa if sc_pa != 1.0 else pa.to(dt)
                else:
                    h_k = None
                if h_k is None:
                    continue
                n_h = int(h_k.shape[0])
                if n_h != b_tgt and b_tgt > 0 and n_h % b_tgt == 0:
                    slot_idxs.append(k)
                    h_inputs.append(h_k.view(b_tgt, n_h // b_tgt, int(h_k.shape[1])))
                    flat_shapes.append((n_h, int(h_k.shape[1])))
                elif n_h == b_tgt:
                    slot_idxs.append(k)
                    h_inputs.append(h_k)
                    flat_shapes.append(None)

            e_hs = _proj_many(slot_idxs, h_inputs, e_out_hid, target_oh_f)
            for k, e_h, fsh in zip(slot_idxs, e_hs, flat_shapes):
                if fsh is not None:
                    e_h = e_h.reshape(fsh[0], fsh[1])
                layer_errors[k] = self._apply_gate(
                    e_h,
                    self._gate_from_cache(self._cache, self.layers[k], e_out.device),
                    dt,
                )
            self._ndfa_bank.flush_shared_updates(
                lr=lr, weight_decay=wd, step_counter=self._step_counter
            )
            if self._effective_ndfa_granularity == "layer":
                return layer_errors, set(range(len(self.layers))), self._current_rms_div(3.5)

        if isinstance(self.model, ResMLP):
            layer_errors[layer_to_idx[self.model.head]] = e_out.to(dt)
            depth = len(self.model.blocks)
            slot_idxs = []
            h_inputs = []
            for bi in range(depth):
                next_lyr = (
                    self.model.head if bi == depth - 1 else self.model.blocks[bi + 1].fc1
                )
                h_bnd = self._unpack_x_from_cache(self._cache, next_lyr, dt)
                assert h_bnd is not None
                slot_idxs.append(bi + 1)
                h_inputs.append(h_bnd)
            first_lyr = self.model.blocks[0].fc1 if depth > 0 else self.model.head
            h_stem = self._unpack_x_from_cache(self._cache, first_lyr, dt)
            assert h_stem is not None
            slot_idxs.append(0)
            h_inputs.append(h_stem)

            e_all = _proj_many(slot_idxs, h_inputs, e_out_hid, target_oh_f)
            e_blocks = e_all[:depth]
            e_stem = e_all[depth]

            if self.layer_parallel and depth >= 2:
                blk_tasks = [
                    (
                        lambda blk=blk, eb=eb: (
                            self._backward_resmlp_block(
                                blk, eb, dt, self._cache, layer_errors, layer_to_idx
                            ),
                            (zero_t, 0),
                        )[1]
                    )
                    for blk, eb in zip(self.model.blocks, e_blocks)
                ]
                parallel_dispatch_tasks(
                    blk_tasks,
                    device=e_out.device,
                    layer_parallel=True,
                    num_streams=self.num_streams,
                )
            else:
                for blk, eb in zip(self.model.blocks, e_blocks):
                    self._backward_resmlp_block(
                        blk, eb, dt, self._cache, layer_errors, layer_to_idx
                    )

            layer_errors[layer_to_idx[self.model.stem]] = self._apply_gate(
                e_stem,
                self._gate_from_cache(self._cache, self.model.stem, e_out.device),
                dt,
            )
            self._ndfa_bank.flush_shared_updates(
                lr=lr, weight_decay=wd, step_counter=self._step_counter
            )
            return layer_errors, set(range(len(self.layers))), 3.0

        if _is_gpt_neox_causal_lm(self.model):
            gnx = self.model.gpt_neox  # type: ignore[attr-defined]
            gnx_head = _get_gpt_neox_head(self.model)
            assert gnx_head is not None
            b_t = int(e_out.shape[0])
            seq_shape = getattr(self.model, "_last_seq_shape", None) or self._last_input_seq_shape
            if seq_shape is not None and seq_shape[0] * seq_shape[1] == b_t:
                b_sz, t_len = seq_shape
            else:
                b_sz, t_len = 1, b_t
            d = int(gnx.embed_in.embedding_dim)  # type: ignore[attr-defined]
            layer_errors[layer_to_idx[gnx_head]] = e_out.to(dt)
            layers_list = list(gnx.layers)  # type: ignore[arg-type]
            n_blk = len(layers_list)
            slot_idxs = []
            h_inputs = []
            for bi in range(n_blk):
                next_lyr = (
                    gnx_head
                    if bi == n_blk - 1
                    else layers_list[bi + 1].attention.query_key_value
                )
                h_bnd = self._unpack_x_from_cache(self._cache, next_lyr, dt)
                assert h_bnd is not None
                slot_idxs.append(bi + 1)
                h_inputs.append(h_bnd)
            first_lyr = (
                layers_list[0].attention.query_key_value if n_blk > 0 else gnx_head
            )
            h_stem = self._unpack_x_from_cache(self._cache, first_lyr, dt)
            assert h_stem is not None
            slot_idxs.append(0)
            h_inputs.append(h_stem)

            e_all = _proj_many(slot_idxs, h_inputs, e_out_hid, target_oh_f)
            e_blocks = e_all[:n_blk]
            e_stem = e_all[n_blk].reshape(b_t, d)

            pos_ids = torch.arange(t_len, device=e_out.device).unsqueeze(0)
            pos_emb = gnx.rotary_emb(  # type: ignore[operator]
                torch.empty((b_sz, t_len, d), device=e_out.device, dtype=dt),
                position_ids=pos_ids,
            )
            final_ln: nn.LayerNorm = gnx.final_layer_norm  # type: ignore[assignment]
            need_top_anchor_ndfa = (
                self.ndfa_top_anchor
                and self._ndfa_bank.effective_head_mode == "subspace"
                and n_blk >= 1
            )
            if need_top_anchor_ndfa or (
                self.train_layernorm
                and final_ln.elementwise_affine
                and self.update_mode == "stochastic_ulp"
                and self.act_cache_mode != "bit1"
            ):
                e_head = e_out.to(dt)
                w_head = self._effective_weight(gnx_head, dt)
                dy_head = e_head @ w_head
                self._record_ln_grad_from_downstream(
                    final_ln, gnx_head, e_head, precomputed_dy=dy_head
                )
            else:
                dy_head = None

            if need_top_anchor_ndfa:
                assert dy_head is not None
                e_blocks[-1] = _layernorm_vjp(
                    dy_head,
                    self._unpack_x_from_cache(self._cache, gnx_head, dt),
                    final_ln,
                    self._ln_rstd_cache.get(final_ln),
                    dt,
                ).reshape(b_t, d)
                if n_blk >= 2 and int(e_out_hid.shape[-1]) > 512:
                    e_sub_ndfa = self._project_sdfa_subspace(e_out_hid, dt)
                    w_ndfa = min(0.55, float(self._step_counter) / 80.0)
                    for bi in range(n_blk - 1):
                        s_bi = (self.seed + 1009 * (bi + 1) + 911) & 0x7FFFFFFF
                        p_bi = _stateless_rademacher_batched(
                            torch.tensor([s_bi], device=e_out.device, dtype=torch.int32),
                            int(e_sub_ndfa.shape[1]),
                            d,
                            e_out.device,
                            dt,
                            1.0 / math.sqrt(max(float(d), 1.0)),
                        )[0]
                        e_anchor = e_sub_ndfa @ p_bi
                        e_blocks[bi] = (
                            w_ndfa * e_blocks[bi].reshape(b_t, d) + (1.0 - w_ndfa) * e_anchor
                        )

            if self.layer_parallel and n_blk >= 2:
                blk_tasks = [
                    (
                        lambda blk=blk, et=et.view(b_sz, t_len, d): (
                            self._backward_gpt_neox_layer(
                                blk,
                                et,
                                b_sz,
                                t_len,
                                b_t,
                                d,
                                dt,
                                self._cache,
                                self._ln_rstd_cache,
                                pos_emb,
                                layer_errors,
                                layer_to_idx,
                            ),
                            (zero_t, 0),
                        )[1]
                    )
                    for blk, et in zip(layers_list, e_blocks)
                ]
                parallel_dispatch_tasks(
                    blk_tasks,
                    device=e_out.device,
                    layer_parallel=True,
                    num_streams=self.num_streams,
                )
            else:
                for blk, et in zip(layers_list, e_blocks):
                    self._backward_gpt_neox_layer(
                        blk,
                        et.view(b_sz, t_len, d),
                        b_sz,
                        t_len,
                        b_t,
                        d,
                        dt,
                        self._cache,
                        self._ln_rstd_cache,
                        pos_emb,
                        layer_errors,
                        layer_to_idx,
                    )

            self._precomputed_emb_errors[gnx.embed_in] = e_stem  # type: ignore[index]
            self._ndfa_bank.flush_shared_updates(
                lr=lr, weight_decay=wd, step_counter=self._step_counter
            )
            return layer_errors, set(range(len(self.layers))), self._current_rms_div(3.0)

        if isinstance(self.model, CausalTransformer):
            b_t = int(e_out.shape[0])
            seq_shape = getattr(self.model, "_last_seq_shape", None)
            if seq_shape is not None and seq_shape[0] * seq_shape[1] == b_t:
                b_sz, t_len = seq_shape
            else:
                b_sz, t_len = 1, b_t
            d = self.model.embed_dim
            layer_errors[layer_to_idx[self.model.head]] = e_out.to(dt)
            n_blk = len(self.model.blocks)
            slot_idxs = []
            h_inputs = []
            for bi in range(n_blk):
                next_lyr = (
                    self.model.head if bi == n_blk - 1 else self.model.blocks[bi + 1].v_proj
                )
                h_bnd = self._unpack_x_from_cache(self._cache, next_lyr, dt)
                assert h_bnd is not None
                slot_idxs.append(bi + 1)
                h_inputs.append(h_bnd)
            first_lyr = self.model.blocks[0].v_proj if n_blk > 0 else self.model.head
            h_stem = self._unpack_x_from_cache(self._cache, first_lyr, dt)
            assert h_stem is not None
            slot_idxs.append(0)
            h_inputs.append(h_stem)

            e_all = _proj_many(slot_idxs, h_inputs, e_out_hid, target_oh_f)
            e_blocks = e_all[:n_blk]
            e_stem = e_all[n_blk].reshape(b_t, d)

            if self.layer_parallel and n_blk >= 2:
                blk_tasks = [
                    (
                        lambda blk=blk, et=et.view(b_sz, t_len, d): (
                            self._backward_transformer_block(
                                blk, et, b_sz, t_len, b_t, d, dt, self._cache, layer_errors, layer_to_idx
                            ),
                            (zero_t, 0),
                        )[1]
                    )
                    for blk, et in zip(self.model.blocks, e_blocks)
                ]
                parallel_dispatch_tasks(
                    blk_tasks,
                    device=e_out.device,
                    layer_parallel=True,
                    num_streams=self.num_streams,
                )
            else:
                for blk, et in zip(self.model.blocks, e_blocks):
                    self._backward_transformer_block(
                        blk,
                        et.view(b_sz, t_len, d),
                        b_sz,
                        t_len,
                        b_t,
                        d,
                        dt,
                        self._cache,
                        layer_errors,
                        layer_to_idx,
                    )

            layer_errors[layer_to_idx[self.model.token_embed]] = self._apply_gate(
                e_stem,
                self._gate_from_cache(self._cache, self.model.token_embed, e_out.device),
                dt,
            )
            self._ndfa_bank.flush_shared_updates(
                lr=lr, weight_decay=wd, step_counter=self._step_counter
            )
            return layer_errors, set(range(len(self.layers))), 3.0

        if isinstance(self.model, (SequenceTransformer, MLPMixer)):
            is_mixer = isinstance(self.model, MLPMixer)
            b_sz = int(e_out.shape[0])
            d = self.model.embed_dim
            if is_mixer:
                t_len = self.model.num_patches
                stem_layer = self.model.patch_embed
            else:
                seq_shape = getattr(self.model, "_last_seq_shape", None)
                t_len = (
                    seq_shape[1]
                    if (seq_shape is not None and seq_shape[0] == b_sz)
                    else self.model.seq_len
                )
                stem_layer = self.model.input_proj
            b_t = b_sz * t_len
            e_head = e_out.to(dt)
            layer_errors[layer_to_idx[self.model.head]] = e_head
            w_head = self._effective_weight(self.model.head, dt)
            e_hfc1 = self._apply_gate(
                e_head @ w_head,
                self._gate_from_cache(self._cache, self.model.head_fc1, e_out.device),
                dt,
            )
            layer_errors[layer_to_idx[self.model.head_fc1]] = e_hfc1

            def _get_block_input_3d(bi_idx: int) -> Tensor:
                if bi_idx >= len(self.model.blocks):
                    flat_y = self._unpack_x_from_cache(self._cache, self.model.head_fc1, dt)
                    assert flat_y is not None
                    return flat_y.view(b_sz, t_len, d)
                blk_n = self.model.blocks[bi_idx]
                if is_mixer:
                    tok_t = self._unpack_x_from_cache(self._cache, blk_n.token_fc1, dt)
                    assert tok_t is not None
                    return tok_t.view(b_sz, d, t_len).transpose(1, 2).contiguous()
                flat_v = self._unpack_x_from_cache(self._cache, blk_n.v_proj, dt)
                assert flat_v is not None
                return flat_v.view(b_sz, t_len, d)

            n_blk = len(self.model.blocks)
            slot_idxs = [bi + 1 for bi in range(n_blk)] + [0]
            h_inputs = [_get_block_input_3d(bi + 1) for bi in range(n_blk)] + [
                _get_block_input_3d(0)
            ]
            e_all = _proj_many(slot_idxs, h_inputs, e_out_hid, target_oh_f)
            e_blocks = e_all[:n_blk]
            e_stem = e_all[n_blk].reshape(b_t, d)

            if self.layer_parallel and n_blk >= 2:
                if is_mixer:
                    blk_tasks = [
                        (
                            lambda blk=blk, et=et: (
                                self._backward_mixer_block(
                                    blk, et, b_sz, t_len, b_t, d, dt, self._cache, layer_errors, layer_to_idx
                                ),
                                (zero_t, 0),
                            )[1]
                        )
                        for blk, et in zip(self.model.blocks, e_blocks)
                    ]
                else:
                    blk_tasks = [
                        (
                            lambda blk=blk, et=et: (
                                self._backward_transformer_block(
                                    blk, et, b_sz, t_len, b_t, d, dt, self._cache, layer_errors, layer_to_idx
                                ),
                                (zero_t, 0),
                            )[1]
                        )
                        for blk, et in zip(self.model.blocks, e_blocks)
                    ]
                parallel_dispatch_tasks(
                    blk_tasks,
                    device=e_out.device,
                    layer_parallel=True,
                    num_streams=self.num_streams,
                )
            else:
                for blk, et in zip(self.model.blocks, e_blocks):
                    if is_mixer:
                        self._backward_mixer_block(
                            blk, et, b_sz, t_len, b_t, d, dt, self._cache, layer_errors, layer_to_idx
                        )
                    else:
                        self._backward_transformer_block(
                            blk, et, b_sz, t_len, b_t, d, dt, self._cache, layer_errors, layer_to_idx
                        )

            layer_errors[layer_to_idx[stem_layer]] = self._apply_gate(
                e_stem,
                self._gate_from_cache(self._cache, stem_layer, e_out.device),
                dt,
            )
            self._ndfa_bank.flush_shared_updates(
                lr=lr, weight_decay=wd, step_counter=self._step_counter
            )
            return layer_errors, set(range(len(self.layers))), 3.0

        if isinstance(self.model, (LeakyRNN, MinGRU)):
            e_head = e_out.to(dt)
            e_head_proj = (
                e_head * (1.0 / math.sqrt(max(float(e_head.shape[-1]), 1.0)))
                if self.error_mode == "mse"
                else e_head
            )
            layer_errors[layer_to_idx[self.model.head]] = e_head
            w_head = self._effective_weight(self.model.head, dt)
            e_ro = self._apply_gate(
                e_head_proj @ w_head,
                self._gate_from_cache(self._cache, self.model.readout_fc, e_out.device),
                dt,
            )
            layer_errors[layer_to_idx[self.model.readout_fc]] = e_ro
            ro_x = self._unpack_x_from_cache(self._cache, self.model.readout_fc, dt)
            assert ro_x is not None
            ef = _proj(0, ro_x, e_out_hid, target_oh_f)
            self._backward_recurrent_cell(
                ef,
                int(e_head.shape[0]),
                dt,
                self._cache,
                self._recurrent_gate_traces,
                getattr(self.model, "_last_seq_shape", None),
                layer_errors,
                self._layer_bias_grads,
                layer_to_idx,
            )
            self._ndfa_bank.flush_shared_updates(
                lr=lr, weight_decay=wd, step_counter=self._step_counter
            )
            return layer_errors, set(range(len(self.layers))), 3.0

        if (
            len(self.layers) >= 2
            and all(layer in self._cache for layer in self.layers)
            and all(
                self.layers[k + 1].in_features == self.layers[k].out_features
                for k in range(len(self.layers) - 1)
            )
        ):
            last_idx = len(self.layers) - 1
            layer_errors[last_idx] = e_out.to(dt)
            h_list_mlp: list[Tensor] = []
            for k in range(last_idx):
                h_k = self._unpack_x_from_cache(self._cache, self.layers[k + 1], dt)
                if h_k is None:
                    return {}, set(), 3.0
                if int(h_k.shape[0]) != int(e_out_hid.shape[0]):
                    return {}, set(), 3.0
                h_list_mlp.append(h_k)
            e_hs = _proj_many(list(range(last_idx)), h_list_mlp, e_out_hid, target_oh_f)
            for k, e_h in enumerate(e_hs):
                layer_errors[k] = self._apply_gate(
                    e_h,
                    self._gate_from_cache(self._cache, self.layers[k], e_out.device),
                    dt,
                )
            self._ndfa_bank.flush_shared_updates(
                lr=lr, weight_decay=wd, step_counter=self._step_counter
            )
            return layer_errors, set(range(len(self.layers))), self._current_rms_div(3.5)

        return {}, set(), 3.0

    def _compute_structured_errors(
        self,
        e_out: Tensor,
        logits_f: Tensor | None = None,
        target_oh_f: Tensor | None = None,
        *,
        update_surrogates: bool = True,
    ) -> tuple[dict[int, Tensor], set[int], float]:
        if (
            self.update_mode == "stochastic_ulp"
            and self.feedback_mode in VALID_NDFA_MODES
            and self.act_cache_mode != "bit1"
        ):
            assert target_oh_f is not None
            return self._compute_ndfa_errors(e_out, target_oh_f)

        if (
            self.update_mode != "stochastic_ulp"
            or self.feedback_mode not in ("local_jacobian", "skip_sdfa", "td_ndfa")
            or self.act_cache_mode == "bit1"
        ):
            return {}, set(), 3.0

        from .models import (
            CausalTransformer,
            LeakyRNN,
            MLPMixer,
            MinGRU,
            ResMLP,
            SequenceTransformer,
        )

        dt = self._model_compute_dtype()
        layer_to_idx = {layer: i for i, layer in enumerate(self.layers)}
        layer_errors: dict[int, Tensor] = {}
        self._layer_bias_grads.clear()
        is_block_local = self.parallel_mode in ("block_local", "streaming_block_local")
        if is_block_local and target_oh_f is None:
            raise ValueError(
                f"target_oh_f must be provided when parallel_mode={self.parallel_mode!r}"
            )

        if _is_gpt_neox_causal_lm(self.model):
            gnx = self.model.gpt_neox  # type: ignore[attr-defined]
            gnx_head = _get_gpt_neox_head(self.model)
            assert gnx_head is not None
            b_t = int(e_out.shape[0])
            seq_shape = getattr(self.model, "_last_seq_shape", None) or self._last_input_seq_shape
            if seq_shape is not None and seq_shape[0] * seq_shape[1] == b_t:
                b_sz, t_len = seq_shape
            else:
                b_sz, t_len = 1, b_t
            d = int(gnx.embed_in.embedding_dim)  # type: ignore[attr-defined]
            e_head = e_out.to(dt)
            layer_errors[layer_to_idx[gnx_head]] = e_head
            w_head = self._effective_weight(gnx_head, dt)
            dy_head = e_head @ w_head
            final_ln: nn.LayerNorm = gnx.final_layer_norm  # type: ignore[assignment]
            self._record_ln_grad_from_downstream(
                final_ln, gnx_head, e_head, precomputed_dy=dy_head
            )
            e_tok = _layernorm_vjp(
                dy_head,
                self._unpack_x_from_cache(self._cache, gnx_head, dt),
                final_ln,
                self._ln_rstd_cache.get(final_ln),
                dt,
            ).view(b_sz, t_len, d)

            pos_ids = torch.arange(t_len, device=e_out.device).unsqueeze(0)
            pos_emb = gnx.rotary_emb(  # type: ignore[operator]
                torch.empty((b_sz, t_len, d), device=e_out.device, dtype=dt),
                position_ids=pos_ids,
            )
            layers_list = list(gnx.layers)  # type: ignore[arg-type]
            n_blk = len(layers_list)
            c_mask_shared = (
                torch.triu(
                    torch.full((1, 1, t_len, t_len), -1e9, device=e_out.device, dtype=torch.float32),
                    diagonal=1,
                )
                if t_len <= 512
                else None
            )
            if self.feedback_mode == "skip_sdfa":
                e_in_first = e_tok
                has_emb_err = bool(self._untied_embeddings)
                hop_k = max(1, int(self.skip_hop_blocks))
                if (
                    hop_k == 1
                    and n_blk >= 1
                    and all(bool(getattr(b, "use_parallel_residual", True)) for b in layers_list)
                ):
                    e_top_flat_s = e_tok.reshape(b_t, d)
                    for g0 in range(0, n_blk, 4):
                        g1 = min(n_blk, g0 + 4)
                        w_cat = torch.cat(
                            [self._effective_weight(layers_list[j].attention.dense, dt) for j in range(g0, g1)],
                            dim=1,
                        )
                        e_ctx_grp = (e_top_flat_s @ w_cat).chunk(g1 - g0, dim=1)
                        for j_off, bi in enumerate(range(g0, g1)):
                            blk = layers_list[bi]
                            need_ig = (bi == 0 and has_emb_err)
                            e_in_bi = self._backward_gpt_neox_layer(
                                blk,
                                e_tok,
                                b_sz,
                                t_len,
                                b_t,
                                d,
                                dt,
                                self._cache,
                                self._ln_rstd_cache,
                                pos_emb,
                                layer_errors,
                                layer_to_idx,
                                need_input_grad=need_ig,
                                precomputed_e_ctx=e_ctx_grp[j_off],
                                cached_causal_mask=c_mask_shared,
                            )
                            if bi == 0:
                                e_in_first = e_in_bi
                else:
                    for c0, c1 in self._skip_chunk_ranges(n_blk, hop_k):
                        e_cur = e_tok
                        for bi in range(c1 - 1, c0 - 1, -1):
                            blk = layers_list[bi]
                            need_ig = (bi > c0) or (bi == 0 and has_emb_err)
                            e_cur = self._backward_gpt_neox_layer(
                                blk,
                                e_cur,
                                b_sz,
                                t_len,
                                b_t,
                                d,
                                dt,
                                self._cache,
                                self._ln_rstd_cache,
                                pos_emb,
                                layer_errors,
                                layer_to_idx,
                                need_input_grad=need_ig,
                                cached_causal_mask=c_mask_shared,
                            )
                            if bi == 0:
                                e_in_first = e_cur
                self._precomputed_emb_errors[gnx.embed_in] = e_in_first.reshape(b_t, d)  # type: ignore[index]
                return layer_errors, set(range(len(self.layers))), self._current_rms_div(3.0)

            if self.feedback_mode == "td_ndfa" and self._td_ndfa_bank is not None:
                h_list = [
                    self._unpack_x_from_cache(self._cache, blk.attention.query_key_value, dt)  # type: ignore[union-attr]
                    for blk in layers_list[:-1]
                ]
                e_top_flat = e_tok.reshape(b_t, d)
                td_cache: dict[str, Tensor] = {}
                e_preds: Tensor | None = None
                if n_blk >= 2 and all(h_i is not None for h_i in h_list):
                    h_stack = torch.stack([h_i.reshape(b_t, d) for h_i in h_list], dim=0)  # type: ignore[union-attr]
                    e_preds, td_cache = self._td_ndfa_bank.predict_all(h_stack, e_top_flat, dt)
                e_in_list: list[Tensor] = []
                for bi, blk in enumerate(layers_list):
                    e_blk = (
                        e_tok
                        if (bi == n_blk - 1 or e_preds is None)
                        else e_preds[bi].view(b_sz, t_len, d)
                    )
                    e_in_bi = self._backward_gpt_neox_layer(
                        blk,
                        e_blk,
                        b_sz,
                        t_len,
                        b_t,
                        d,
                        dt,
                        self._cache,
                        self._ln_rstd_cache,
                        pos_emb,
                        layer_errors,
                        layer_to_idx,
                    )
                    e_in_list.append(e_in_bi)
                if update_surrogates and n_blk >= 2 and td_cache:
                    e_ins_upper = torch.stack(
                        [e_in_list[bi + 1].reshape(b_t, d).detach() for bi in range(n_blk - 1)],
                        dim=0,
                    )
                    e_preds_upper = (
                        torch.cat([e_preds[1:].float(), e_top_flat.float().unsqueeze(0)], dim=0)
                        if (e_preds is not None and n_blk > 2)
                        else e_top_flat.float().unsqueeze(0)
                    )
                    self._td_ndfa_bank.update_bellman(
                        td_cache,
                        e_ins_upper,
                        e_preds_upper=e_preds_upper.detach(),
                        lr=float(self.td_lr),
                        weight_decay=0.02,
                    )
                if e_in_list:
                    self._precomputed_emb_errors[gnx.embed_in] = e_in_list[0].reshape(b_t, d)  # type: ignore[index]
                return layer_errors, set(range(len(self.layers))), self._current_rms_div(3.0)

            for rev_i, blk in enumerate(reversed(layers_list)):
                bi = n_blk - 1 - rev_i
                e_tok = self._backward_gpt_neox_layer(
                    blk,
                    e_tok,
                    b_sz,
                    t_len,
                    b_t,
                    d,
                    dt,
                    self._cache,
                    self._ln_rstd_cache,
                    pos_emb,
                    layer_errors,
                    layer_to_idx,
                )
                if is_block_local and bi > 0:
                    h_bnd = self._unpack_x_from_cache(
                        self._cache, blk.attention.query_key_value, dt
                    )
                    assert h_bnd is not None and target_oh_f is not None
                    e_tok = self._compute_block_local_error(
                        h_bnd, target_oh_f, block_idx=bi - 1, dt=dt
                    ).view(b_sz, t_len, d)

            if self.dfa_skip_alpha > 0.0 and (not is_block_local) and n_blk >= 2:
                lower_idxs = [
                    layer_to_idx[l]
                    for blk in layers_list[:-1]
                    for l in (
                        blk.attention.query_key_value,
                        blk.attention.dense,
                        blk.mlp.dense_h_to_4h,
                        blk.mlp.dense_4h_to_h,
                    )
                    if l in layer_to_idx
                ]
                if lower_idxs:
                    e_sub_skip = self._project_sdfa_subspace(e_out, dt)
                    skip_errs = self._subspace_dfa_hidden_errors(e_sub_skip, lower_idxs, dt)
                    a_sk = float(self.dfa_skip_alpha)
                    for idx_s, el_sk in skip_errs.items():
                        if idx_s in layer_errors and layer_errors[idx_s].shape == el_sk.shape:
                            layer_errors[idx_s] = (
                                (1.0 - a_sk) * layer_errors[idx_s].float() + a_sk * el_sk.float()
                            ).to(dt)

            self._precomputed_emb_errors[gnx.embed_in] = e_tok.reshape(b_t, d)  # type: ignore[index]
            return layer_errors, set(range(len(self.layers))), self._current_rms_div(3.0)

        if isinstance(self.model, CausalTransformer):
            b_t = int(e_out.shape[0])
            seq_shape = getattr(self.model, "_last_seq_shape", None)
            if seq_shape is not None and seq_shape[0] * seq_shape[1] == b_t:
                b_sz, t_len = seq_shape
            else:
                b_sz, t_len = 1, b_t
            d = self.model.embed_dim
            e_head = e_out.to(dt)
            layer_errors[layer_to_idx[self.model.head]] = e_head
            w_head = self._effective_weight(self.model.head, dt)
            e_tok = self._rms_tangent(
                e_head @ w_head, self._unpack_x_from_cache(self._cache, self.model.head, dt), dt
            ).view(b_sz, t_len, d)

            n_blk = len(self.model.blocks)
            if self.feedback_mode == "skip_sdfa":
                e_in_first = e_tok
                hop_k = max(1, int(self.skip_hop_blocks))
                for c0, c1 in self._skip_chunk_ranges(n_blk, hop_k):
                    e_cur = e_tok
                    for bi in range(c1 - 1, c0 - 1, -1):
                        blk = self.model.blocks[bi]
                        need_ig = (bi > c0) or (bi == 0)
                        e_cur = self._backward_transformer_block(
                            blk,
                            e_cur,
                            b_sz,
                            t_len,
                            b_t,
                            d,
                            dt,
                            self._cache,
                            layer_errors,
                            layer_to_idx,
                            need_input_grad=need_ig,
                        )
                        if bi == 0:
                            e_in_first = e_cur
                layer_errors[layer_to_idx[self.model.token_embed]] = self._apply_gate(
                    e_in_first.reshape(b_t, d),
                    self._gate_from_cache(self._cache, self.model.token_embed, e_out.device),
                    dt,
                )
                return layer_errors, set(range(len(self.layers))), 3.0

            if self.feedback_mode == "td_ndfa" and self._td_ndfa_bank is not None:
                h_list = [
                    self._unpack_x_from_cache(self._cache, blk.v_proj, dt)
                    for blk in self.model.blocks[:-1]
                ]
                e_top_flat = e_tok.reshape(b_t, d)
                td_cache_ct: dict[str, Tensor] = {}
                e_preds_ct: Tensor | None = None
                if n_blk >= 2 and all(h_i is not None for h_i in h_list):
                    h_stack_ct = torch.stack([h_i.reshape(b_t, d) for h_i in h_list], dim=0)  # type: ignore[union-attr]
                    e_preds_ct, td_cache_ct = self._td_ndfa_bank.predict_all(h_stack_ct, e_top_flat, dt)
                e_in_list_ct: list[Tensor] = []
                for bi, blk in enumerate(self.model.blocks):
                    e_blk = (
                        e_tok
                        if (bi == n_blk - 1 or e_preds_ct is None)
                        else e_preds_ct[bi].view(b_sz, t_len, d)
                    )
                    e_in_bi = self._backward_transformer_block(
                        blk, e_blk, b_sz, t_len, b_t, d, dt, self._cache, layer_errors, layer_to_idx
                    )
                    e_in_list_ct.append(e_in_bi)
                if update_surrogates and n_blk >= 2 and td_cache_ct:
                    e_ins_upper_ct = torch.stack(
                        [e_in_list_ct[bi + 1].reshape(b_t, d).detach() for bi in range(n_blk - 1)],
                        dim=0,
                    )
                    e_preds_upper_ct = (
                        torch.cat([e_preds_ct[1:].float(), e_top_flat.float().unsqueeze(0)], dim=0)
                        if (e_preds_ct is not None and n_blk > 2)
                        else e_top_flat.float().unsqueeze(0)
                    )
                    self._td_ndfa_bank.update_bellman(
                        td_cache_ct,
                        e_ins_upper_ct,
                        e_preds_upper=e_preds_upper_ct.detach(),
                        lr=float(self.td_lr),
                        weight_decay=0.02,
                    )
                e_emb_src = e_in_list_ct[0] if e_in_list_ct else e_tok
                layer_errors[layer_to_idx[self.model.token_embed]] = self._apply_gate(
                    e_emb_src.reshape(b_t, d),
                    self._gate_from_cache(self._cache, self.model.token_embed, e_out.device),
                    dt,
                )
                return layer_errors, set(range(len(self.layers))), 3.0

            for rev_i, blk in enumerate(reversed(self.model.blocks)):
                bi = n_blk - 1 - rev_i
                e_tok = self._backward_transformer_block(
                    blk, e_tok, b_sz, t_len, b_t, d, dt, self._cache, layer_errors, layer_to_idx
                )
                if is_block_local and bi > 0:
                    h_bnd = self._unpack_x_from_cache(self._cache, blk.v_proj, dt)
                    assert h_bnd is not None and target_oh_f is not None
                    e_tok = self._compute_block_local_error(
                        h_bnd, target_oh_f, block_idx=bi - 1, dt=dt
                    ).view(b_sz, t_len, d)

            layer_errors[layer_to_idx[self.model.token_embed]] = self._apply_gate(
                e_tok.reshape(b_t, d),
                self._gate_from_cache(self._cache, self.model.token_embed, e_out.device),
                dt,
            )
            return layer_errors, set(range(len(self.layers))), 3.0

        if isinstance(self.model, (SequenceTransformer, MLPMixer)):
            is_mixer = isinstance(self.model, MLPMixer)
            b_sz = int(e_out.shape[0])
            d = self.model.embed_dim
            if is_mixer:
                t_len = self.model.num_patches
                stem_layer = self.model.patch_embed
            else:
                seq_shape = getattr(self.model, "_last_seq_shape", None)
                t_len = (
                    seq_shape[1]
                    if (seq_shape is not None and seq_shape[0] == b_sz)
                    else self.model.seq_len
                )
                stem_layer = self.model.input_proj
            b_t = b_sz * t_len
            e_head = e_out.to(dt)
            layer_errors[layer_to_idx[self.model.head]] = e_head
            w_head = self._effective_weight(self.model.head, dt)
            e_hfc1 = self._apply_gate(
                e_head @ w_head,
                self._gate_from_cache(self._cache, self.model.head_fc1, e_out.device),
                dt,
            )
            layer_errors[layer_to_idx[self.model.head_fc1]] = e_hfc1
            w_hfc1 = self._effective_weight(self.model.head_fc1, dt)
            flat_y = self._unpack_x_from_cache(self._cache, self.model.head_fc1, dt)
            e_flat_tok = (e_hfc1 @ w_hfc1).view(b_sz, t_len, d)
            e_tok = self._rms_tangent(
                e_flat_tok,
                flat_y.view(b_sz, t_len, d)
                if (flat_y is not None and flat_y.numel() == e_flat_tok.numel())
                else None,
                dt,
            )
            if is_block_local and len(self.model.blocks) > 0:
                assert target_oh_f is not None
                if flat_y is not None and flat_y.numel() == b_sz * t_len * d:
                    e_tok = self._compute_block_local_error(
                        flat_y.reshape(b_sz, t_len * d),
                        target_oh_f,
                        block_idx=len(self.model.blocks) - 1,
                        dt=dt,
                    ).view(b_sz, t_len, d)

            n_blk = len(self.model.blocks)
            for rev_i, blk in enumerate(reversed(self.model.blocks)):
                bi = n_blk - 1 - rev_i
                if is_mixer:
                    e_tok = self._backward_mixer_block(
                        blk, e_tok, b_sz, t_len, b_t, d, dt, self._cache, layer_errors, layer_to_idx
                    )
                    first_blk_lyr = blk.token_fc1
                else:
                    e_tok = self._backward_transformer_block(
                        blk, e_tok, b_sz, t_len, b_t, d, dt, self._cache, layer_errors, layer_to_idx
                    )
                    first_blk_lyr = blk.v_proj
                if is_block_local and bi > 0:
                    h_bnd = self._unpack_x_from_cache(self._cache, first_blk_lyr, dt)
                    assert h_bnd is not None and target_oh_f is not None
                    if is_mixer and h_bnd.shape[0] == b_sz * d:
                        h_tok = h_bnd.view(b_sz, d, t_len).transpose(1, 2).contiguous().reshape(b_t, d)
                    else:
                        h_tok = h_bnd
                    e_tok = self._compute_block_local_error(
                        h_tok, target_oh_f, block_idx=bi - 1, dt=dt
                    ).view(b_sz, t_len, d)

            layer_errors[layer_to_idx[stem_layer]] = self._apply_gate(
                e_tok.reshape(b_t, d),
                self._gate_from_cache(self._cache, stem_layer, e_out.device),
                dt,
            )
            return layer_errors, set(range(len(self.layers))), 3.0

        if isinstance(self.model, (LeakyRNN, MinGRU)):
            e_head = e_out.to(dt)
            e_head_proj = (
                e_head * (1.0 / math.sqrt(max(float(e_head.shape[-1]), 1.0)))
                if self.error_mode == "mse"
                else e_head
            )
            layer_errors[layer_to_idx[self.model.head]] = e_head
            w_head = self._effective_weight(self.model.head, dt)
            w_ro = self._effective_weight(self.model.readout_fc, dt)
            e_ro = self._apply_gate(
                e_head_proj @ w_head,
                self._gate_from_cache(self._cache, self.model.readout_fc, e_out.device),
                dt,
            )
            layer_errors[layer_to_idx[self.model.readout_fc]] = e_ro
            ro_x = self._unpack_x_from_cache(self._cache, self.model.readout_fc, dt)
            if is_block_local:
                assert ro_x is not None and target_oh_f is not None
                ef = self._compute_block_local_error(ro_x, target_oh_f, block_idx=0, dt=dt)
            else:
                ef = self._rms_tangent(e_ro @ w_ro, ro_x, dt)
            self._backward_recurrent_cell(
                ef,
                int(e_head.shape[0]),
                dt,
                self._cache,
                self._recurrent_gate_traces,
                getattr(self.model, "_last_seq_shape", None),
                layer_errors,
                self._layer_bias_grads,
                layer_to_idx,
            )
            return layer_errors, set(range(len(self.layers))), 3.0

        if isinstance(self.model, ResMLP):
            e_head = e_out.to(dt)
            layer_errors[layer_to_idx[self.model.head]] = e_head
            w_head = self._effective_weight(self.model.head, dt)
            e_h = self._rms_tangent(
                e_head @ w_head,
                self._unpack_x_from_cache(self._cache, self.model.head, dt),
                dt,
            )
            n_blk = len(self.model.blocks)
            for rev_i, blk in enumerate(reversed(self.model.blocks)):
                bi = n_blk - 1 - rev_i
                e_h = self._backward_resmlp_block(
                    blk, e_h, dt, self._cache, layer_errors, layer_to_idx
                )
                if is_block_local and bi > 0:
                    h_bnd = self._unpack_x_from_cache(self._cache, blk.fc1, dt)
                    assert h_bnd is not None and target_oh_f is not None
                    e_h = self._compute_block_local_error(
                        h_bnd, target_oh_f, block_idx=bi - 1, dt=dt
                    )
            layer_errors[layer_to_idx[self.model.stem]] = self._apply_gate(
                e_h,
                self._gate_from_cache(self._cache, self.model.stem, e_out.device),
                dt,
            )
            return layer_errors, set(range(len(self.layers))), 3.0

        if (
            len(self.layers) >= 2
            and all(layer in self._cache for layer in self.layers)
            and all(
                self.layers[k + 1].in_features == self.layers[k].out_features
                for k in range(len(self.layers) - 1)
            )
        ):
            last_idx = len(self.layers) - 1
            if is_block_local:
                assert target_oh_f is not None
                b_size = self.block_local_size
                blocks = [
                    list(range(s, min(s + b_size, len(self.layers))))
                    for s in range(0, len(self.layers), b_size)
                ]
                for bi, b_layers in enumerate(blocks):
                    b_end = b_layers[-1]
                    if b_end == last_idx:
                        e_cur = e_out.to(dt)
                    else:
                        h_bnd = self._unpack_x_from_cache(
                            self._cache, self.layers[b_end + 1], dt
                        )
                        assert h_bnd is not None
                        e_bnd = self._compute_block_local_error(
                            h_bnd, target_oh_f, block_idx=bi, dt=dt
                        )
                        e_cur = self._apply_gate(
                            e_bnd,
                            self._gate_from_cache(self._cache, self.layers[b_end], e_out.device),
                            dt,
                        )
                    layer_errors[b_end] = e_cur
                    for k in range(b_end - 1, b_layers[0] - 1, -1):
                        w_next = self._effective_weight(self.layers[k + 1], dt)
                        e_proj = e_cur @ w_next
                        n_k = int(self._cache[self.layers[k]][0].shape[0])
                        if e_proj.shape[0] != n_k:
                            if n_k > e_proj.shape[0] and n_k % e_proj.shape[0] == 0:
                                rep = n_k // e_proj.shape[0]
                                e_proj = (
                                    e_proj.unsqueeze(1)
                                    .expand(e_proj.shape[0], rep, e_proj.shape[1])
                                    .reshape(n_k, e_proj.shape[1])
                                    * (1.0 / float(rep))
                                )
                            elif e_proj.shape[0] > n_k and e_proj.shape[0] % n_k == 0:
                                rep = e_proj.shape[0] // n_k
                                e_proj = e_proj.view(n_k, rep, e_proj.shape[1]).sum(dim=1)
                            else:
                                return {}, set(), 3.0
                        e_cur = self._apply_gate(
                            e_proj,
                            self._gate_from_cache(self._cache, self.layers[k], e_out.device),
                            dt,
                        )
                        layer_errors[k] = e_cur
                return layer_errors, set(range(len(self.layers))), self._current_rms_div(3.5)

            e_cur = e_out.to(dt)
            layer_errors[last_idx] = e_cur
            for k in range(last_idx - 1, -1, -1):
                w_next = self._effective_weight(self.layers[k + 1], dt)
                e_proj = e_cur @ w_next
                n_k = int(self._cache[self.layers[k]][0].shape[0])
                if e_proj.shape[0] != n_k:
                    if n_k > e_proj.shape[0] and n_k % e_proj.shape[0] == 0:
                        rep = n_k // e_proj.shape[0]
                        e_proj = (
                            e_proj.unsqueeze(1)
                            .expand(e_proj.shape[0], rep, e_proj.shape[1])
                            .reshape(n_k, e_proj.shape[1])
                            * (1.0 / float(rep))
                        )
                    elif e_proj.shape[0] > n_k and e_proj.shape[0] % n_k == 0:
                        rep = e_proj.shape[0] // n_k
                        e_proj = e_proj.view(n_k, rep, e_proj.shape[1]).sum(dim=1)
                    else:
                        return {}, set(), 3.0
                e_cur = self._apply_gate(
                    e_proj,
                    self._gate_from_cache(self._cache, self.layers[k], e_out.device),
                    dt,
                )
                layer_errors[k] = e_cur
            return layer_errors, set(range(len(self.layers))), self._current_rms_div(3.5)

        return {}, set(), 3.0

    def _compute_cache_bytes_for(
        self,
        cache_map: dict[nn.Linear, tuple[Tensor, Tensor]],
        seq_cache_map: dict[nn.Linear, list[tuple[Tensor, Tensor]]] | None = None,
        gate_traces_map: dict[nn.Linear, tuple[Tensor, object]] | None = None,
        ln_rstd_map: dict[nn.LayerNorm, Tensor] | None = None,
        *,
        include_skip_boundary: bool = True,
    ) -> int:
        cache_bytes = 0
        for layer_k, (x_c, g_c) in cache_map.items():
            if (
                self.recurrent_mode == "concat"
                and seq_cache_map is not None
                and layer_k in seq_cache_map
                and len(seq_cache_map[layer_k]) > 1
            ):
                for xs_t, gs_t in seq_cache_map[layer_k]:
                    cache_bytes += int(xs_t.numel()) * int(xs_t.element_size())
                    rs_xs = getattr(xs_t, "_ap_row_shift", None)
                    if isinstance(rs_xs, Tensor):
                        cache_bytes += int(rs_xs.numel()) * int(rs_xs.element_size())
                    cache_bytes += (int(gs_t.numel()) + 7) // 8
            else:
                cache_bytes += int(x_c.numel()) * int(x_c.element_size())
                rs_xc = getattr(x_c, "_ap_row_shift", None)
                if isinstance(rs_xc, Tensor):
                    cache_bytes += int(rs_xc.numel()) * int(rs_xc.element_size())
                cache_bytes += (int(g_c.numel()) + 7) // 8
        if gate_traces_map is not None:
            for g_a, g_b in gate_traces_map.values():
                cache_bytes += int(g_a.numel()) * int(g_a.element_size())
                if isinstance(g_b, tuple):
                    for t in g_b:
                        if isinstance(t, Tensor):
                            cache_bytes += int(t.numel()) * int(t.element_size())
                elif isinstance(g_b, Tensor):
                    cache_bytes += int(g_b.numel()) * int(g_b.element_size())
        for pa in self._ndfa_post_acts.values():
            cache_bytes += int(pa.numel()) * int(pa.element_size())
        for tok_t, pa_e in self._emb_cache.values():
            cache_bytes += int(tok_t.numel()) * int(tok_t.element_size())
            if pa_e is not None:
                cache_bytes += int(pa_e.numel()) * int(pa_e.element_size())
        r_map = self._ln_rstd_cache if ln_rstd_map is None else ln_rstd_map
        for r_t in r_map.values():
            cache_bytes += int(r_t.numel()) * int(r_t.element_size())
        if include_skip_boundary and self._skip_boundary_cache:
            for b_t in self._skip_boundary_cache.values():
                cache_bytes += int(b_t.numel()) * int(b_t.element_size())
                rs_b = getattr(b_t, "_ap_row_shift", None)
                if isinstance(rs_b, Tensor):
                    cache_bytes += int(rs_b.numel()) * int(rs_b.element_size())
        return cache_bytes

    def _compute_physical_cache_bytes_for(
        self,
        cache_map: dict[nn.Linear, tuple[Tensor, Tensor]],
        seq_cache_map: dict[nn.Linear, list[tuple[Tensor, Tensor]]] | None = None,
        gate_traces_map: dict[nn.Linear, tuple[Tensor, object]] | None = None,
        ln_rstd_map: dict[nn.LayerNorm, Tensor] | None = None,
        *,
        include_skip_boundary: bool = True,
    ) -> int:
        seen_ptrs: set[int] = set()
        phys_bytes = 0

        def _add(t: Tensor) -> None:
            nonlocal phys_bytes
            if t.numel() == 0:
                return
            ptr = int(t.data_ptr())
            if ptr not in seen_ptrs:
                seen_ptrs.add(ptr)
                phys_bytes += int(t.numel()) * int(t.element_size())

        for layer_k, (x_c, g_c) in cache_map.items():
            if (
                self.recurrent_mode == "concat"
                and seq_cache_map is not None
                and layer_k in seq_cache_map
                and len(seq_cache_map[layer_k]) > 1
            ):
                for xs_t, gs_t in seq_cache_map[layer_k]:
                    _add(xs_t)
                    rs_xs = getattr(xs_t, "_ap_row_shift", None)
                    if isinstance(rs_xs, Tensor):
                        _add(rs_xs)
                    _add(gs_t)
            else:
                _add(x_c)
                rs_xc = getattr(x_c, "_ap_row_shift", None)
                if isinstance(rs_xc, Tensor):
                    _add(rs_xc)
                _add(g_c)
        if gate_traces_map is not None:
            for g_a, g_b in gate_traces_map.values():
                _add(g_a)
                if isinstance(g_b, tuple):
                    for t in g_b:
                        if isinstance(t, Tensor):
                            _add(t)
                elif isinstance(g_b, Tensor):
                    _add(g_b)
        for pa in self._ndfa_post_acts.values():
            _add(pa)
        for tok_t, pa_e in self._emb_cache.values():
            _add(tok_t)
            if pa_e is not None:
                _add(pa_e)
        r_map = self._ln_rstd_cache if ln_rstd_map is None else ln_rstd_map
        for r_t in r_map.values():
            _add(r_t)
        if include_skip_boundary and self._skip_boundary_cache:
            for b_t in self._skip_boundary_cache.values():
                _add(b_t)
                rs_b = getattr(b_t, "_ap_row_shift", None)
                if isinstance(rs_b, Tensor):
                    _add(rs_b)
        return phys_bytes

    def _pipeline_state_bytes(self) -> int:
        total = 0
        for q in self._pipeline_fifo.values():
            for entry in q:
                total += self._compute_cache_bytes_for(
                    entry["caches"],  # type: ignore[arg-type]
                    entry["seq_caches"],  # type: ignore[arg-type]
                    entry["traces"],  # type: ignore[arg-type]
                )
        for b_t in self._pipeline_boundary.values():
            if b_t is not None:
                total += int(b_t.numel()) * int(b_t.element_size())
        return total

    def _get_pipeline_stages(self) -> list[tuple[str, list[nn.Linear], object]]:
        from .models import CausalTransformer, LeakyRNN, MLPMixer, MinGRU, ResMLP, SequenceTransformer

        if isinstance(self.model, ResMLP):
            stages: list[tuple[str, list[nn.Linear], object]] = [
                ("res_stem", [self.model.stem], self.model.stem)
            ]
            for blk in self.model.blocks:
                stages.append(("rblock", [blk.fc1, blk.fc2], blk))
            stages.append(("res_head", [self.model.head], self.model.head))
            return stages

        if _is_gpt_neox_causal_lm(self.model):
            gnx = self.model.gpt_neox  # type: ignore[attr-defined]
            gnx_head = _get_gpt_neox_head(self.model)
            assert gnx_head is not None
            stages = []
            for blk in gnx.layers:  # type: ignore[attr-defined]
                stages.append(
                    (
                        "gnx_block",
                        [
                            blk.attention.query_key_value,
                            blk.attention.dense,
                            blk.mlp.dense_h_to_4h,
                            blk.mlp.dense_4h_to_h,
                        ],
                        blk,
                    )
                )
            stages.append(("gnx_head", [gnx_head], gnx_head))
            return stages

        if isinstance(self.model, CausalTransformer):
            stages: list[tuple[str, list[nn.Linear], object]] = [
                ("ct_stem", [self.model.token_embed], self.model.token_embed)
            ]
            for blk in self.model.blocks:
                stages.append(("tblock", blk.trainable_linears(), blk))
            stages.append(("ct_head", [self.model.head], self.model.head))
            return stages

        if isinstance(self.model, SequenceTransformer):
            stages = [("st_stem", [self.model.input_proj], self.model.input_proj)]
            for blk in self.model.blocks:
                stages.append(("tblock", blk.trainable_linears(), blk))
            stages.append(("st_hfc1", [self.model.head_fc1], self.model.head_fc1))
            stages.append(("st_head", [self.model.head], self.model.head))
            return stages

        if isinstance(self.model, MLPMixer):
            stages = [("mx_stem", [self.model.patch_embed], self.model.patch_embed)]
            for blk in self.model.blocks:
                stages.append(
                    (
                        "mblock",
                        [blk.token_fc1, blk.token_fc2, blk.channel_fc1, blk.channel_fc2],
                        blk,
                    )
                )
            stages.append(("st_hfc1", [self.model.head_fc1], self.model.head_fc1))
            stages.append(("st_head", [self.model.head], self.model.head))
            return stages

        if isinstance(self.model, (LeakyRNN, MinGRU)):
            cell_lyrs = (
                [self.model.cell]
                if isinstance(self.model, LeakyRNN)
                else [self.model.cell_candidate, self.model.gate_proj]
            )
            return [
                ("rec_cell", cell_lyrs, cell_lyrs[0]),
                ("rec_ro", [self.model.readout_fc], self.model.readout_fc),
                ("rec_head", [self.model.head], self.model.head),
            ]

        return [("lin", [lyr], k) for k, lyr in enumerate(self.layers)]

    def _run_pipeline_stage_backward(
        self,
        kind: str,
        payload: object,
        b_err: Tensor,
        has_prev_stage: bool,
        dt: torch.dtype,
        cache_map: dict[nn.Linear, tuple[Tensor, Tensor]],
        gate_traces_map: dict[nn.Linear, tuple[Tensor, object]],
        seq_shape: tuple[int, int] | None,
        layer_errors: dict[int, Tensor],
        bias_grads: dict[int, Tensor],
        layer_to_idx: dict[nn.Linear, int],
    ) -> Tensor | None:
        if kind == "lin":
            k = int(payload)  # type: ignore[arg-type]
            lyr = self.layers[k]
            if k == len(self.layers) - 1:
                e_cur = b_err.to(dt)
            else:
                e_proj = b_err.to(dt)
                n_k = int(cache_map[lyr][0].shape[0])
                if e_proj.shape[0] != n_k:
                    if n_k > e_proj.shape[0] and n_k % e_proj.shape[0] == 0:
                        rep = n_k // e_proj.shape[0]
                        e_proj = (
                            e_proj.unsqueeze(1)
                            .expand(e_proj.shape[0], rep, e_proj.shape[1])
                            .reshape(n_k, e_proj.shape[1])
                            * (1.0 / float(rep))
                        )
                    elif e_proj.shape[0] > n_k and e_proj.shape[0] % n_k == 0:
                        rep = e_proj.shape[0] // n_k
                        e_proj = e_proj.view(n_k, rep, e_proj.shape[1]).sum(dim=1)
                e_cur = self._apply_gate(
                    e_proj, self._gate_from_cache(cache_map, lyr, b_err.device), dt
                )
            layer_errors[k] = e_cur
            if has_prev_stage:
                return e_cur @ self._effective_weight(lyr, dt)
            return None

        if kind in ("ct_stem", "st_stem", "mx_stem", "res_stem"):
            lyr = payload  # type: ignore[assignment]
            e_flat = b_err.reshape(-1, lyr.out_features).to(dt)  # type: ignore[attr-defined]
            layer_errors[layer_to_idx[lyr]] = self._apply_gate(  # type: ignore[index]
                e_flat, self._gate_from_cache(cache_map, lyr, b_err.device), dt  # type: ignore[arg-type]
            )
            return None

        if kind == "res_head":
            e_head = b_err.to(dt)
            layer_errors[layer_to_idx[self.model.head]] = e_head
            if not has_prev_stage:
                return None
            return self._rms_tangent(
                e_head @ self._effective_weight(self.model.head, dt),
                self._unpack_x_from_cache(cache_map, self.model.head, dt),
                dt,
            )

        if kind == "rblock":
            return self._backward_resmlp_block(
                payload, b_err.to(dt), dt, cache_map, layer_errors, layer_to_idx
            )

        if kind == "gnx_head":
            gnx = self.model.gpt_neox  # type: ignore[attr-defined]
            gnx_head = payload  # type: ignore[assignment]
            e_head = b_err.to(dt)
            layer_errors[layer_to_idx[gnx_head]] = e_head
            if not has_prev_stage:
                return None
            b_t = int(e_head.shape[0])
            d = int(gnx.embed_in.embedding_dim)  # type: ignore[attr-defined]
            if seq_shape is not None and seq_shape[0] * seq_shape[1] == b_t:
                b_sz, t_len = seq_shape
            else:
                b_sz, t_len = 1, b_t
            w_head = self._effective_weight(gnx_head, dt)
            final_ln: nn.LayerNorm = gnx.final_layer_norm  # type: ignore[assignment]
            ln_map = gate_traces_map if isinstance(gate_traces_map, dict) else {}
            rstd_f = ln_map.get(final_ln)  # type: ignore[arg-type]
            return _layernorm_vjp(
                e_head @ w_head,
                self._unpack_x_from_cache(cache_map, gnx_head, dt),
                final_ln,
                rstd_f,  # type: ignore[arg-type]
                dt,
            ).view(b_sz, t_len, d)

        if kind == "gnx_block":
            gnx = self.model.gpt_neox  # type: ignore[attr-defined]
            b_sz, t_len, d = int(b_err.shape[0]), int(b_err.shape[1]), int(b_err.shape[2])
            b_t = b_sz * t_len
            pos_ids = torch.arange(t_len, device=b_err.device).unsqueeze(0)
            pos_emb = gnx.rotary_emb(  # type: ignore[operator]
                torch.empty((b_sz, t_len, d), device=b_err.device, dtype=dt),
                position_ids=pos_ids,
            )
            ln_map = gate_traces_map if isinstance(gate_traces_map, dict) else {}
            return self._backward_gpt_neox_layer(
                payload,  # type: ignore[arg-type]
                b_err.to(dt),
                b_sz,
                t_len,
                b_t,
                d,
                dt,
                cache_map,
                ln_map,  # type: ignore[arg-type]
                pos_emb,
                layer_errors,
                layer_to_idx,
            )

        if kind == "ct_head":
            e_head = b_err.to(dt)
            layer_errors[layer_to_idx[self.model.head]] = e_head
            if not has_prev_stage:
                return None
            b_t = int(e_head.shape[0])
            d = self.model.embed_dim
            if seq_shape is not None and seq_shape[0] * seq_shape[1] == b_t:
                b_sz, t_len = seq_shape
            else:
                b_sz, t_len = 1, b_t
            w_head = self._effective_weight(self.model.head, dt)
            return self._rms_tangent(
                e_head @ w_head, self._unpack_x_from_cache(cache_map, self.model.head, dt), dt
            ).view(b_sz, t_len, d)

        if kind in ("tblock", "mblock"):
            b_sz, t_len, d = int(b_err.shape[0]), int(b_err.shape[1]), int(b_err.shape[2])
            b_t = b_sz * t_len
            if kind == "tblock":
                return self._backward_transformer_block(
                    payload, b_err.to(dt), b_sz, t_len, b_t, d, dt, cache_map, layer_errors, layer_to_idx
                )
            return self._backward_mixer_block(
                payload, b_err.to(dt), b_sz, t_len, b_t, d, dt, cache_map, layer_errors, layer_to_idx
            )

        if kind == "st_head":
            e_head = b_err.to(dt)
            layer_errors[layer_to_idx[self.model.head]] = e_head
            return e_head @ self._effective_weight(self.model.head, dt)

        if kind == "st_hfc1":
            e_hfc1 = self._apply_gate(
                b_err.to(dt),
                self._gate_from_cache(cache_map, self.model.head_fc1, b_err.device),
                dt,
            )
            layer_errors[layer_to_idx[self.model.head_fc1]] = e_hfc1
            if not has_prev_stage:
                return None
            b_sz = int(e_hfc1.shape[0])
            d = self.model.embed_dim
            t_len = self.model.head_fc1.in_features // d
            w_hfc1 = self._effective_weight(self.model.head_fc1, dt)
            flat_y = self._unpack_x_from_cache(cache_map, self.model.head_fc1, dt)
            e_flat_tok = (e_hfc1 @ w_hfc1).view(b_sz, t_len, d)
            return self._rms_tangent(
                e_flat_tok,
                flat_y.view(b_sz, t_len, d)
                if (flat_y is not None and flat_y.numel() == e_flat_tok.numel())
                else None,
                dt,
            )

        if kind == "rec_head":
            e_head = b_err.to(dt)
            layer_errors[layer_to_idx[self.model.head]] = e_head
            e_proj = (
                e_head * (1.0 / math.sqrt(max(float(e_head.shape[-1]), 1.0)))
                if self.error_mode == "mse"
                else e_head
            )
            return e_proj @ self._effective_weight(self.model.head, dt)

        if kind == "rec_ro":
            e_ro = self._apply_gate(
                b_err.to(dt),
                self._gate_from_cache(cache_map, self.model.readout_fc, b_err.device),
                dt,
            )
            layer_errors[layer_to_idx[self.model.readout_fc]] = e_ro
            ro_x = self._unpack_x_from_cache(cache_map, self.model.readout_fc, dt)
            return self._rms_tangent(
                e_ro @ self._effective_weight(self.model.readout_fc, dt), ro_x, dt
            )

        if kind == "rec_cell":
            self._backward_recurrent_cell(
                b_err.to(dt),
                int(b_err.shape[0]),
                dt,
                cache_map,
                gate_traces_map,
                seq_shape,
                layer_errors,
                bias_grads,
                layer_to_idx,
            )
            return None

        return None

    def _step_delayed_pipeline_tick(
        self,
        logits_m: Tensor,
        target_m: Tensor,
        *,
        lr_scale: float,
        wd_scale: float,
        reverse_layer_order: bool = False,
    ) -> int:
        from .models import MLPMixer

        stages = self._get_pipeline_stages()
        n_stages = len(stages)
        is_gnx = _is_gpt_neox_causal_lm(self.model)
        seq_shape = getattr(self.model, "_last_seq_shape", None) or self._last_input_seq_shape

        def _stage_lns(kind_s: str, payload_s: object) -> dict[nn.LayerNorm, Tensor]:
            if not is_gnx:
                return {}
            if kind_s == "gnx_block":
                res_ln: dict[nn.LayerNorm, Tensor] = {}
                for ln_attr in ("input_layernorm", "post_attention_layernorm"):
                    ln_m = getattr(payload_s, ln_attr, None)
                    if isinstance(ln_m, nn.LayerNorm) and ln_m in self._ln_rstd_cache:
                        res_ln[ln_m] = self._ln_rstd_cache[ln_m]
                return res_ln
            if kind_s == "gnx_head":
                fln = self.model.gpt_neox.final_layer_norm  # type: ignore[attr-defined]
                return {fln: self._ln_rstd_cache[fln]} if fln in self._ln_rstd_cache else {}
            return {}

        for s in range(n_stages - 1):
            if s not in self._pipeline_fifo:
                self._pipeline_fifo[s] = deque()
            if s not in self._pipeline_boundary:
                self._pipeline_boundary[s] = None
            skind, st_layers, spayload = stages[s]
            self._pipeline_fifo[s].append(
                {
                    "caches": {lyr: self._cache[lyr] for lyr in st_layers if lyr in self._cache},
                    "seq_caches": {
                        lyr: list(self._recurrent_seq_cache[lyr])
                        for lyr in st_layers
                        if lyr in self._recurrent_seq_cache
                    },
                    "traces": {
                        lyr: self._recurrent_gate_traces[lyr]
                        for lyr in st_layers
                        if lyr in self._recurrent_gate_traces
                    },
                    "ln_rstds": _stage_lns(skind, spayload),
                    "emb_cache": dict(self._emb_cache) if (is_gnx and s == 0) else {},
                    "seq_shape": seq_shape,
                }
            )

        lkind, last_layers, lpayload = stages[-1]
        last_entry: dict[str, object] = {
            "caches": {lyr: self._cache[lyr] for lyr in last_layers if lyr in self._cache},
            "seq_caches": {
                lyr: list(self._recurrent_seq_cache[lyr])
                for lyr in last_layers
                if lyr in self._recurrent_seq_cache
            },
            "traces": {
                lyr: self._recurrent_gate_traces[lyr]
                for lyr in last_layers
                if lyr in self._recurrent_gate_traces
            },
            "ln_rstds": _stage_lns(lkind, lpayload),
            "emb_cache": dict(self._emb_cache) if (is_gnx and n_stages == 1) else {},
            "seq_shape": seq_shape,
        }
        tick_bytes = self._pipeline_state_bytes() + self._compute_cache_bytes_for(
            last_entry["caches"],  # type: ignore[arg-type]
            last_entry["seq_caches"],  # type: ignore[arg-type]
            last_entry["traces"],  # type: ignore[arg-type]
            last_entry["ln_rstds"],  # type: ignore[arg-type]
        )

        self._step_counter += 1
        self._maybe_update_anneal_schedule()
        e_out_m, target_oh_m = self._prepare_targets_and_e_out(logits_m, target_m)
        dt = self._model_compute_dtype()
        layer_to_idx = {lyr: i for i, lyr in enumerate(self.layers)}
        is_linear_chain = stages[0][0] == "lin"
        rms_div = 3.5 if is_linear_chain else 3.0

        next_boundary: dict[int, Tensor | None] = {s: None for s in range(n_stages - 1)}
        ready_jobs: list[tuple[int, dict[str, object], Tensor]] = []
        layer_errors: dict[int, Tensor] = {}
        bias_grads: dict[int, Tensor] = {}

        ready_emb_entry: tuple[dict[nn.Embedding, tuple[Tensor, Tensor | None]], Tensor] | None = None

        # Phase A: Stage-independent error calculation & previous-tick boundary forwarding
        for s in range(n_stages):
            kind, st_layers, payload = stages[s]
            if s == n_stages - 1:
                entry = last_entry
                b_err: Tensor | None = e_out_m
            else:
                b_err = self._pipeline_boundary.get(s)
                if b_err is None:
                    continue
                entry = self._pipeline_fifo[s].popleft()

            tr_or_ln = entry["ln_rstds"] if kind in ("gnx_block", "gnx_head") else entry["traces"]
            out_b = self._run_pipeline_stage_backward(
                kind,
                payload,
                b_err,
                s > 0 or (is_gnx and s == 0),
                dt,
                entry["caches"],  # type: ignore[arg-type]
                tr_or_ln,  # type: ignore[arg-type]
                entry["seq_shape"],  # type: ignore[assignment]
                layer_errors,
                bias_grads,
                layer_to_idx,
            )
            if s > 0:
                next_boundary[s - 1] = out_b
            elif is_gnx and s == 0 and out_b is not None:
                ec = entry.get("emb_cache")
                if isinstance(ec, dict) and ec:
                    ready_emb_entry = (ec, out_b.reshape(-1, out_b.shape[-1]))
            for lyr in st_layers:
                idx = layer_to_idx[lyr]
                if idx in layer_errors:
                    ready_jobs.append((idx, entry, layer_errors[idx]))

        if reverse_layer_order:
            ready_jobs.reverse()

        lr = float(self.param_groups[0]["lr"]) * float(lr_scale)
        wd = float(self.param_groups[0]["weight_decay"]) * float(wd_scale)

        # Phase B: Simultaneous layer-parallel updates across all ready stages
        def _upd(pos: int) -> tuple[Tensor, int]:
            idx, entry, e_l = ready_jobs[pos]
            lyr = self.layers[idx]
            caches: dict[nn.Linear, tuple[Tensor, Tensor]] = entry["caches"]  # type: ignore[assignment]
            seq_caches: dict[nn.Linear, list[tuple[Tensor, Tensor]]] = entry["seq_caches"]  # type: ignore[assignment]
            step_scale = (
                min(
                    1.0,
                    float((e_l.float().square().mean().sqrt() / 0.22).clamp_max(1.0).item()),
                )
                if (self.error_mode == "mse" and self.ortho_mode)
                else 1.0
            )
            return self._update_layer_stochastic_ulp(
                idx,
                e_out_m,
                target_oh_m,
                lr=lr,
                weight_decay=wd,
                precomputed_e_l=e_l,
                precomputed_b_grad=bias_grads.get(idx),
                row_rms_norm=True,
                rms_div=rms_div,
                ortho_step_scale=step_scale,
                cache_entry=caches[lyr],
                seq_cache_entries=seq_caches.get(lyr),
            )

        total_flips_t, total_units = parallel_dispatch_layer_updates(
            list(range(len(ready_jobs))),
            _upd,
            device=logits_m.device,
            layer_parallel=self.layer_parallel,
            num_streams=self.num_streams,
        )
        if ready_emb_entry is not None and self._untied_embeddings:
            ec_map, e_stem = ready_emb_entry
            self._emb_cache = dict(ec_map)
            self._precomputed_emb_errors[self.model.gpt_neox.embed_in] = e_stem  # type: ignore[attr-defined,index]
            flips_e, units_e = self._update_untied_embeddings(
                e_out_m,
                target_oh_m,
                lr=lr,
                weight_decay=wd,
                rms_div=rms_div,
            )
            total_flips_t = total_flips_t + flips_e
            total_units += units_e
        self._pipeline_boundary = next_boundary
        self._last_step_flips_t = total_flips_t
        self.last_step_total_bits = total_units
        self._cache.clear()
        self._emb_cache.clear()
        self._ln_rstd_cache.clear()
        self._skip_boundary_cache.clear()
        self._pending_ln_grads.clear()
        self._step_sdfa_sub_cache = None
        self._precomputed_emb_errors.clear()
        self._dedup_entries.clear()
        self._recurrent_seq_cache.clear()
        self._recurrent_gate_traces.clear()
        self._layer_bias_grads.clear()
        self._trace_fp16_buf.clear()
        self._last_logits = None
        return tick_bytes

    def _run_block_local_subset(
        self,
        block_layer_indices: list[int],
        layer_errors: dict[int, Tensor],
        target_oh_f: Tensor,
        e_out: Tensor,
        rms_div: float,
        *,
        cache_map: dict[nn.Linear, tuple[Tensor, Tensor]] | None = None,
        seq_cache_map: dict[nn.Linear, list[tuple[Tensor, Tensor]]] | None = None,
        gate_traces_map: dict[nn.Linear, tuple[Tensor, object]] | None = None,
        bias_grads_map: dict[int, Tensor] | None = None,
        ln_rstd_map: dict[nn.LayerNorm, Tensor] | None = None,
        clear_global_cache: bool = True,
    ) -> int:
        c_map = cache_map if cache_map is not None else self._cache
        sc_map = seq_cache_map if seq_cache_map is not None else self._recurrent_seq_cache
        gt_map = gate_traces_map if gate_traces_map is not None else self._recurrent_gate_traces
        bg_map = bias_grads_map if bias_grads_map is not None else self._layer_bias_grads
        block_bytes = self._compute_cache_bytes_for(c_map, sc_map, gt_map, ln_rstd_map)
        phys_bytes = self._compute_physical_cache_bytes_for(c_map, sc_map, gt_map, ln_rstd_map)
        self._last_block_phys_bytes = phys_bytes
        lr = float(self.param_groups[0]["lr"])
        wd = float(self.param_groups[0]["weight_decay"])
        ortho_step_scale = (
            min(
                1.0,
                float((e_out.float().square().mean().sqrt() / 0.22).clamp_max(1.0).item()),
            )
            if (self.error_mode == "mse" and self.ortho_mode)
            else 1.0
        )
        total_flips_t, total_units = parallel_dispatch_layer_updates(
            block_layer_indices,
            lambda idx: self._update_layer_stochastic_ulp(
                idx,
                e_out,
                target_oh_f,
                lr=lr,
                weight_decay=wd,
                precomputed_e_l=layer_errors.get(idx),
                precomputed_b_grad=bg_map.get(idx),
                row_rms_norm=True,
                rms_div=rms_div,
                ortho_step_scale=ortho_step_scale,
                cache_entry=c_map.get(self.layers[idx]),
                seq_cache_entries=sc_map.get(self.layers[idx]),
            ),
            device=target_oh_f.device,
            layer_parallel=self.layer_parallel,
            num_streams=self.num_streams,
        )
        self._last_step_flips_t = total_flips_t
        self.last_step_total_bits += total_units
        self._last_block_phys_bytes = phys_bytes
        if clear_global_cache:
            self._cache.clear()
            self._ln_rstd_cache.clear()
            self._precomputed_emb_errors.clear()
            self._dedup_entries.clear()
            self._recurrent_seq_cache.clear()
            self._recurrent_gate_traces.clear()
            self._layer_bias_grads.clear()
            self._trace_fp16_buf.clear()
        return block_bytes

    def _get_streaming_executor(self) -> ThreadPoolExecutor:
        if self._streaming_executor is None:
            self._streaming_executor = ThreadPoolExecutor(max_workers=1)
        return self._streaming_executor

    def _compute_ord_bounds_cpu(
        self, lim: float, *, float_dtype: torch.dtype | None = None
    ) -> tuple[int, int]:
        """Compute signed ordered-float ordinal bounds ``(ord_min, ord_max)`` on CPU without GPU sync."""
        eff_dt = self.float_dtype if float_dtype is None else float_dtype
        eff_info = FLOAT_DTYPE_INFO[eff_dt]
        eff_sdt: torch.dtype = eff_info["signed_dtype"]  # type: ignore[assignment]
        eff_mm = int(eff_info["mag_mask"])
        eff_max_fin = float(eff_info["max_finite"])
        lim_c = min(float(lim), eff_max_fin)
        s = torch.tensor([-lim_c, lim_c], dtype=torch.float32).to(eff_dt).view(eff_sdt)
        s_lo, s_hi = int(s[0].item()), int(s[1].item())
        o_lo = (s_lo ^ eff_mm) if s_lo < 0 else s_lo
        o_hi = (s_hi ^ eff_mm) if s_hi < 0 else s_hi
        return int(o_lo), int(o_hi)

    def _current_wmax_mult(self) -> float:
        """Evaluate scheduled fan-in multiplier ``c(p)`` at current anneal or early-warmup progress."""
        if self.wmax_schedule == "none":
            return float(self.scale_mult)
        if self.wmax_warmup_steps is not None:
            p = min(
                1.0,
                max(
                    0.0,
                    float(max(self._step_counter, 1) - 1)
                    / float(max(self.wmax_warmup_steps - 1, 1)),
                ),
            )
        else:
            p = min(1.0, max(0.0, float(self._anneal_progress)))
        c0 = float(self.wmax_mult_init)
        c1 = float(self.wmax_mult_final)
        if self.wmax_schedule == "linear":
            return c0 + (c1 - c0) * p
        if self.wmax_schedule == "cosine":
            return c0 + (c1 - c0) * 0.5 * (1.0 - math.cos(math.pi * p))
        return c0 * ((c1 / max(c0, 1e-12)) ** p)

    def _current_step_cap(self) -> float | None:
        """Evaluate geometric trust-region cap coefficient ``alpha(p)`` (or ``None`` if disabled)."""
        if self.step_cap_init is None:
            return None
        if self.step_cap_final is None:
            return float(self.step_cap_init)
        p = min(1.0, max(0.0, float(self._anneal_progress)))
        return float(self.step_cap_init) * (
            (float(self.step_cap_final) / max(float(self.step_cap_init), 1e-12)) ** p
        )

    def _current_tau(self) -> float:
        """Evaluate cosine-scheduled Softmax error temperature ``tau(p)`` (converging to ``tau_final``)."""
        if self.tau_init is None:
            return float(self.tau)
        p = min(1.0, max(0.0, float(self._anneal_progress)))
        t0 = float(self.tau_init)
        t1 = float(self.tau_final if self.tau_final is not None else 1.0)
        return t0 + (t1 - t0) * 0.5 * (1.0 - math.cos(math.pi * p))

    def set_anneal_progress(self, progress: float) -> None:
        """Explicitly set normalized annealing progress in ``[0, 1]`` and refresh layer ``w_max`` / ``tau``."""
        self._manual_anneal_progress = min(1.0, max(0.0, float(progress)))
        self._anneal_progress = self._manual_anneal_progress
        if self.tau_init is not None:
            self.tau = self._current_tau()
        self._apply_anneal_wmax()

    def _apply_anneal_wmax(self) -> None:
        """Update per-layer ``w_max`` / ``lim`` / ordinal bounds for the current anneal progress."""
        if self.wmax_schedule == "none":
            return
        c_cur = self._current_wmax_mult()
        with torch.no_grad():
            seen_w: set[int] = set()
            for layer in self.layers:
                w = layer.weight
                if id(w) in seen_w:
                    continue
                seen_w.add(id(w))
                st = self.state.get(w)
                if st is None or "in_dim" not in st:
                    continue
                wmax_new = max(
                    c_cur / math.sqrt(float(st["in_dim"])),
                    1.5 * float(st["init_amax"]),
                )
                eff_wb = int(st.get("word_bits", self.word_bits))
                eff_dt = st.get("float_dtype", self.float_dtype)
                eff_info = FLOAT_DTYPE_INFO[eff_dt]
                eff_max_fin = float(eff_info["max_finite"])
                eff_s_min = int(eff_info["signed_min"])
                eff_s_max = int(eff_info["signed_max"])
                if eff_wb == 8:
                    if st.get("row_shift") is not None:
                        st["w_max"] = wmax_new
                    else:
                        new_lim = min(eff_max_fin, wmax_new / max(float(st["scale"]), 1e-12))
                        o_lo, o_hi = self._compute_ord_bounds_cpu(new_lim, float_dtype=eff_dt)
                        old_lim = float(st["lim"])
                        if new_lim < old_lim - 1e-9 and self.weight_scale_mode == "static_tensor":
                            storage: Tensor = st["storage"]
                            mm: Tensor = self._get_device_tables(storage.device)["mag_mask_t"]  # type: ignore[assignment]
                            s = storage.view(self.signed_dtype)
                            o_cur = torch.where(s < 0, s ^ mm, s).clamp(o_lo, o_hi)
                            s.copy_(torch.where(o_cur < 0, o_cur ^ mm, o_cur))
                            if not st["in_place"]:
                                sc = float(st["scale"])
                                w.data.copy_((storage.to(torch.float32) * sc).to(w.dtype))
                        st["w_max"] = wmax_new
                        st["lim"] = float(new_lim)
                        st["ord_min"] = o_lo
                        st["ord_max"] = o_hi
                        st["safe_native"] = (
                            (o_hi + self.ulp_step <= eff_s_max)
                            and (o_lo - self.ulp_step >= eff_s_min)
                        )
                elif eff_wb >= 16 and self._is_adaptive_moment_mode:
                    continue
                else:
                    new_lim = min(wmax_new, eff_max_fin)
                    o_lo, o_hi = self._compute_ord_bounds_cpu(new_lim, float_dtype=eff_dt)
                    old_lim = float(st["lim"])
                    if new_lim < old_lim - 1e-9:
                        storage = st["storage"]
                        storage.clamp_(-new_lim, new_lim)
                        if not st["in_place"]:
                            w.data.copy_(storage.to(w.dtype))
                    st["w_max"] = wmax_new
                    st["lim"] = float(new_lim)
                    st["ord_min"] = o_lo
                    st["ord_max"] = o_hi
                    st["safe_native"] = (
                        (o_hi + self.ulp_step <= eff_s_max)
                        and (o_lo - self.ulp_step >= eff_s_min)
                    )

    def _maybe_update_anneal_schedule(self) -> None:
        if self.wmax_schedule == "none" and self.step_cap_init is None and self.tau_init is None:
            return
        if self._manual_anneal_progress is None:
            self._anneal_progress = min(
                1.0,
                max(
                    0.0,
                    float(self._step_counter - 1) / float(max(self.anneal_steps - 1, 1)),
                ),
            )
        if self.tau_init is not None:
            self.tau = self._current_tau()
        if self.wmax_schedule != "none" and (
            self._step_counter <= 1
            or (self._step_counter % self.anneal_interval == 0)
            or self._step_counter >= self.anneal_steps
            or (
                self.wmax_warmup_steps is not None
                and self._step_counter <= self.wmax_warmup_steps + self.anneal_interval
            )
        ):
            self._apply_anneal_wmax()

    def _maybe_rescale_fp8_weights(self) -> None:
        if (
            self.word_bits != 8
            or self.weight_scale_mode not in ("dynamic_pot", "row_e8m0")
            or self._step_counter <= 0
            or (self._step_counter % self.rescale_interval != 0)
        ):
            return

        def _compute_amax_gpu(param: nn.Parameter, allow_wmax_clip: bool) -> Tensor | None:
            st = self.state.get(param)
            if st is None or st.get("fp16_override"):
                return None
            storage: Tensor = st["storage"]
            if storage.numel() == 0 or storage.element_size() != 1:
                return None
            old_scale = float(st["scale"])
            old_rs: Tensor | None = st.get("row_shift")
            wmax_cap = (
                float(st["w_max"])
                if (allow_wmax_clip and self.wmax_schedule != "none" and "w_max" in st)
                else None
            )
            rows = int(storage.shape[0])
            cols = int(storage.shape[1]) if storage.ndim >= 2 else 1
            chunk_r = (
                rows
                if int(storage.numel()) <= 4_194_304 or storage.ndim < 2
                else max(256, 2_097_152 // max(cols, 1))
            )
            amax_t = torch.zeros((), device=storage.device, dtype=torch.float32)
            for r0 in range(0, rows, chunk_r):
                r1 = min(rows, r0 + chunk_r)
                wf_c = storage[r0:r1].to(torch.float32) * old_scale
                if old_rs is not None:
                    wf_c = wf_c * torch.exp2(old_rs[r0:r1].float()).unsqueeze(1)
                if wmax_cap is not None:
                    wf_c = wf_c.clamp(-wmax_cap, wmax_cap)
                amax_t = torch.maximum(amax_t, wf_c.abs().amax())
                del wf_c
            return amax_t

        def _rescale_one(
            mod: nn.Module, param: nn.Parameter, *, allow_wmax_clip: bool, amax_pre: float
        ) -> None:
            st = self.state.get(param)
            if st is None or st.get("fp16_override"):
                return
            storage: Tensor = st["storage"]
            if storage.numel() == 0 or storage.element_size() != 1:
                return
            old_scale = float(st["scale"])
            old_rs: Tensor | None = st.get("row_shift")
            wmax_cap = (
                float(st["w_max"])
                if (allow_wmax_clip and self.wmax_schedule != "none" and "w_max" in st)
                else None
            )
            rows = int(storage.shape[0])
            cols = int(storage.shape[1]) if storage.ndim >= 2 else 1
            chunk_r = (
                rows
                if int(storage.numel()) <= 4_194_304 or storage.ndim < 2
                else max(256, 2_097_152 // max(cols, 1))
            )

            def _decode_chunk(r0: int, r1: int) -> Tensor:
                wf_c = storage[r0:r1].to(torch.float32) * old_scale
                if old_rs is not None:
                    wf_c = wf_c * torch.exp2(old_rs[r0:r1].float()).unsqueeze(1)
                if wmax_cap is not None:
                    wf_c = wf_c.clamp(-wmax_cap, wmax_cap)
                return wf_c

            amax = float(amax_pre)

            new_rs: Tensor | None = None
            if self.weight_scale_mode == "dynamic_pot":
                if amax <= 1e-8:
                    return
                new_scale = float(2.0 ** math.ceil(math.log2(amax / 224.0)))
                if abs(new_scale - old_scale) <= 1e-12:
                    return
            else:
                use_hyst_tight = self.quant_noise_mode in ("var_step", "var_precision")
                if amax > 0.85 * old_scale * 448.0 or (
                    amax > 1e-8 and amax < 0.05 * old_scale * 448.0
                ):
                    new_scale = float(2.0 ** math.ceil(math.log2(max(amax, 1e-8) / 224.0)))
                else:
                    new_scale = old_scale
                new_rs = torch.empty((rows,), device=storage.device, dtype=torch.int8)
                for r0 in range(0, rows, chunk_r):
                    r1 = min(rows, r0 + chunk_r)
                    wf_c = _decode_chunk(r0, r1)
                    if use_hyst_tight:
                        old_rs_sl = old_rs[r0:r1] if old_rs is not None else None
                        new_rs[r0:r1] = _compute_hysteretic_tight_e8m0_shifts(
                            wf_c, new_scale, old_rs_sl
                        ).to(device=storage.device, dtype=torch.int8)
                    else:
                        new_rs[r0:r1] = _compute_row_e8m0_shifts(wf_c, new_scale).to(
                            device=storage.device, dtype=torch.int8
                        )
                    del wf_c

            # Save pre-reencode decoded chunks per iteration BEFORE updating st["scale"]/st["row_shift"]
            # Actually read storage[r0:r1] * old_scale * old_rs first per chunk using saved refs,
            # while st already carries the target scale/row_shift for _sr_ulp_quantize_slice.
            old_rs_ref = old_rs.clone() if (old_rs is not None and new_rs is not None and old_rs.data_ptr() == new_rs.data_ptr()) else old_rs
            same_scale = abs(new_scale - old_scale) <= 1e-12
            if (
                same_scale
                and old_rs_ref is not None
                and new_rs is not None
                and (wmax_cap is None or amax <= wmax_cap)
                and bool(torch.equal(new_rs, old_rs_ref))
            ):
                if isinstance(mod, FP8Linear) and allow_wmax_clip and self.wmax_schedule != "none":
                    mod.w_max = float(st["w_max"])
                return
            st["scale"] = new_scale
            if (not allow_wmax_clip) or self.wmax_schedule == "none" or new_rs is not None:
                if new_rs is None:
                    st["w_max"] = new_scale * self._max_finite
                new_lim = self._max_finite
            else:
                new_lim = min(self._max_finite, float(st["w_max"]) / max(new_scale, 1e-12))
            o_lo, o_hi = self._compute_ord_bounds_cpu(new_lim)
            st["lim"] = new_lim
            st["ord_min"] = o_lo
            st["ord_max"] = o_hi
            st["safe_native"] = (
                (o_hi + self.ulp_step <= self._signed_max)
                and (o_lo - self.ulp_step >= self._signed_min)
            )
            if new_rs is not None:
                st["row_shift"] = new_rs

            gen = self._param_rngs[param]
            partial_rs_only = (
                same_scale
                and old_rs_ref is not None
                and new_rs is not None
                and (wmax_cap is None or amax <= wmax_cap)
                and storage.ndim >= 2
            )
            if partial_rs_only:
                changed_mask = new_rs != old_rs_ref
                chg_idx_all = torch.nonzero(changed_mask, as_tuple=False).reshape(-1)
                n_chg = int(chg_idx_all.numel())
                for c0 in range(0, n_chg, chunk_r):
                    c1 = min(n_chg, c0 + chunk_r)
                    r_idx = chg_idx_all[c0:c1]
                    wf_c = (
                        storage[r_idx].to(torch.float32)
                        * old_scale
                        * torch.exp2(old_rs_ref[r_idx].float()).unsqueeze(1)
                    )
                    q_c, dec_c, _ = self._sr_ulp_quantize_slice(
                        param,
                        storage[r_idx],
                        wf_c,
                        col_slice=False,
                        gen=gen,
                        row_indices=r_idx,
                    )
                    storage[r_idx] = q_c
                    if not st["in_place"]:
                        assert dec_c is not None
                        param.data[r_idx] = dec_c.to(param.dtype)
                    del wf_c, q_c, dec_c, r_idx
            else:
                for r0 in range(0, rows, chunk_r):
                    r1 = min(rows, r0 + chunk_r)
                    wf_c = storage[r0:r1].to(torch.float32) * old_scale
                    if old_rs_ref is not None:
                        wf_c = wf_c * torch.exp2(old_rs_ref[r0:r1].float()).unsqueeze(1)
                    if wmax_cap is not None:
                        wf_c = wf_c.clamp(-wmax_cap, wmax_cap)
                    if r0 == 0 and r1 == rows:
                        q_c, dec_c, _ = self._sr_ulp_quantize_slice(
                            param, storage, wf_c, col_slice=True, gen=gen
                        )
                        storage.copy_(q_c)
                        if not st["in_place"]:
                            assert dec_c is not None
                            param.data.copy_(dec_c.to(param.dtype))
                    else:
                        r_idx = torch.arange(r0, r1, device=storage.device, dtype=torch.long)
                        q_c, dec_c, _ = self._sr_ulp_quantize_slice(
                            param,
                            storage[r0:r1],
                            wf_c,
                            col_slice=False,
                            gen=gen,
                            row_indices=r_idx,
                        )
                        storage[r0:r1].copy_(q_c)
                        if not st["in_place"]:
                            assert dec_c is not None
                            param.data[r0:r1].copy_(dec_c.to(param.dtype))
                        del r_idx
                    del wf_c, q_c, dec_c

            if isinstance(mod, FP8Linear):
                mod.w_scale = new_scale
                mod.w_max = (
                    float(st["w_max"])
                    if (allow_wmax_clip and self.wmax_schedule != "none")
                    else (new_scale * 448.0)
                )
                if new_rs is not None:
                    mod.w_row_shift = new_rs
            elif isinstance(mod, FP8Embedding):
                mod.w_scale = new_scale
                mod.w_max = new_scale * 448.0
                if new_rs is not None:
                    mod.w_row_shift = new_rs

        with torch.no_grad():
            targets: list[tuple[nn.Module, nn.Parameter, bool]] = [
                *((layer, layer.weight, True) for layer in self.layers),
                *((emb, emb.weight, False) for emb in self._untied_embeddings),
            ]
            active_targets: list[tuple[nn.Module, nn.Parameter, bool]] = []
            amax_ts: list[Tensor] = []
            for mod, param, allow_clip in targets:
                at = _compute_amax_gpu(param, allow_clip)
                if at is not None:
                    active_targets.append((mod, param, allow_clip))
                    amax_ts.append(at)
            if not active_targets:
                return
            if all(t.device == amax_ts[0].device for t in amax_ts):
                amax_vals = [float(v) for v in torch.stack(amax_ts).tolist()]
            else:
                amax_vals = [float(t.item()) for t in amax_ts]
            for (mod, param, allow_clip), amax_v in zip(active_targets, amax_vals, strict=True):
                _rescale_one(mod, param, allow_wmax_clip=allow_clip, amax_pre=amax_v)

    @torch.no_grad()
    def forward_step(
        self,
        x: Tensor,
        target: Tensor,
        *,
        reverse_layer_order: bool = False,
    ) -> Tensor:
        """Execute forward pass and update according to ``parallel_mode``."""
        self._last_step_loss_t = None
        is_gnx = _is_gpt_neox_causal_lm(self.model)

        def _call_model(inp: Tensor) -> Tensor:
            return _unwrap_logits(self.model(inp, use_cache=False) if is_gnx else self.model(inp))

        if self.update_mode != "stochastic_ulp" or self.parallel_mode == "none":
            logits = _call_model(x)
            self.step(logits=logits, target=target, reverse_layer_order=reverse_layer_order)
            return logits

        if self.parallel_mode == "delayed_pipeline":
            if self.feedback_mode != "local_jacobian" or self.act_cache_mode == "bit1":
                logits = _call_model(x)
                self.step(logits=logits, target=target, reverse_layer_order=reverse_layer_order)
                return logits
            b_n = int(x.shape[0])
            m_chunks = min(self.pipeline_chunks, max(b_n, 1))
            if m_chunks <= 1:
                logits = _call_model(x)
                self.last_cache_bytes = self._step_delayed_pipeline_tick(
                    logits, target, lr_scale=1.0, wd_scale=1.0, reverse_layer_order=reverse_layer_order
                )
                self.last_physical_cache_bytes = self.last_cache_bytes
                self._maybe_rescale_fp8_weights()
                return logits
            x_chunks = torch.chunk(x, m_chunks, dim=0)
            t_chunks = (
                torch.chunk(target, m_chunks, dim=0)
                if int(target.shape[0]) == b_n
                else [target] * len(x_chunks)
            )
            lr_scale = float(len(x_chunks)) ** -0.65
            wd_scale = 1.0 / float(len(x_chunks))
            max_bytes = 0
            logits_parts: list[Tensor] = []
            for xm, tm in zip(x_chunks, t_chunks, strict=True):
                lm = _call_model(xm)
                tb = self._step_delayed_pipeline_tick(
                    lm,
                    tm,
                    lr_scale=lr_scale,
                    wd_scale=wd_scale,
                    reverse_layer_order=reverse_layer_order,
                )
                max_bytes = max(max_bytes, tb)
                logits_parts.append(lm)
            self.last_cache_bytes = max_bytes
            self.last_physical_cache_bytes = max_bytes
            self._last_step_loss_t = None
            self._maybe_rescale_fp8_weights()
            return torch.cat(logits_parts, dim=0)

        # parallel_mode in ("block_local", "streaming_block_local"):
        # sequential or overlapped stream/thread block-by-block forward + local update + immediate cache flush
        if (
            self.feedback_mode not in ("local_jacobian", *VALID_NDFA_MODES)
            or self.act_cache_mode == "bit1"
        ):
            logits = _call_model(x)
            self.step(logits=logits, target=target, reverse_layer_order=reverse_layer_order)
            return logits

        from .models import (
            CausalTransformer,
            LeakyRNN,
            MLPMixer,
            MinGRU,
            ResMLP,
            SequenceTransformer,
            _rms_norm,
        )

        self._step_counter += 1
        self._maybe_update_anneal_schedule()
        self.last_step_total_bits = 0
        dt = self._model_compute_dtype()
        layer_to_idx = {lyr: i for i, lyr in enumerate(self.layers)}
        max_block_bytes = 0
        max_phys_bytes = 0
        is_streaming = self.parallel_mode == "streaming_block_local"
        pending_fut: Future[tuple[int, int]] | None = None

        def _flush_pending() -> None:
            nonlocal pending_fut, max_block_bytes, max_phys_bytes
            if pending_fut is not None:
                b_b, p_b = pending_fut.result()
                max_block_bytes = max(max_block_bytes, b_b)
                max_phys_bytes = max(max_phys_bytes, p_b)
                pending_fut = None

        def _dispatch_block(work_fn) -> None:
            nonlocal pending_fut, max_block_bytes, max_phys_bytes
            if is_streaming and x.device.type != "mps":
                _flush_pending()
                pending_fut = self._get_streaming_executor().submit(work_fn)
            else:
                b_b, p_b = work_fn()
                max_block_bytes = max(max_block_bytes, b_b)
                max_phys_bytes = max(max_phys_bytes, p_b)

        try:
            if is_gnx:
                gnx = self.model.gpt_neox  # type: ignore[attr-defined]
                gnx_head = _get_gpt_neox_head(self.model)
                assert gnx_head is not None
                layers_list = list(gnx.layers)  # type: ignore[arg-type]
                n_blk = len(layers_list)
                if n_blk == 0:
                    logits = _call_model(x)
                    self.step(logits=logits, target=target, reverse_layer_order=reverse_layer_order)
                    return logits
                h = gnx.emb_dropout(gnx.embed_in(x))  # type: ignore[operator]
                b_sz, t_len, d = int(h.shape[0]), int(h.shape[1]), int(h.shape[2])
                b_t = b_sz * t_len
                causal_mask, position_ids, position_embeddings = self._gpt_neox_causal_mask_and_rope(
                    gnx, h  # type: ignore[arg-type]
                )
                t_oh = self._prepare_block_target(
                    target, int(gnx_head.out_features), b_t, x.device
                )
                lr = float(self.param_groups[0]["lr"])
                wd = float(self.param_groups[0]["weight_decay"])
                for bi, blk in enumerate(layers_list):
                    h = blk(
                        h,
                        attention_mask=causal_mask,
                        position_ids=position_ids,
                        use_cache=False,
                        position_embeddings=position_embeddings,
                    )
                    if bi < n_blk - 1:
                        cache_snap = dict(self._cache)
                        ln_snap = dict(self._ln_rstd_cache)
                        emb_snap = dict(self._emb_cache) if bi == 0 else {}
                        self._cache.clear()
                        self._ln_rstd_cache.clear()
                        if bi == 0:
                            self._emb_cache.clear()
                        self._dedup_entries.clear()
                        h_bnd = self._roundtrip_cache_x(_rms_norm(h).reshape(b_t, d), dt)
                        e_blk = self._compute_block_local_error(
                            h_bnd, t_oh, block_idx=bi, dt=dt
                        ).view(b_sz, t_len, d)

                        def _work_gnx(
                            _blk=blk,
                            _bi=bi,
                            _e_blk=e_blk,
                            _cs=cache_snap,
                            _lns=ln_snap,
                            _embs=emb_snap,
                        ) -> tuple[int, int]:
                            with torch.no_grad():
                                lerrs: dict[int, Tensor] = {}
                                e_in = self._backward_gpt_neox_layer(
                                    _blk,
                                    _e_blk,
                                    b_sz,
                                    t_len,
                                    b_t,
                                    d,
                                    dt,
                                    _cs,
                                    _lns,
                                    position_embeddings,
                                    lerrs,
                                    layer_to_idx,
                                )
                                idxs = [
                                    layer_to_idx[_blk.attention.query_key_value],
                                    layer_to_idx[_blk.attention.dense],
                                    layer_to_idx[_blk.mlp.dense_h_to_4h],
                                    layer_to_idx[_blk.mlp.dense_4h_to_h],
                                ]
                                bb = self._run_block_local_subset(
                                    idxs,
                                    lerrs,
                                    t_oh,
                                    _e_blk.reshape(b_t, d),
                                    self._current_rms_div(3.0),
                                    cache_map=_cs,
                                    ln_rstd_map=_lns,
                                    clear_global_cache=False,
                                )
                                flips_ln_b, units_ln_b = self._apply_pending_ln_updates(lr)
                                self._last_step_flips_t = self._last_step_flips_t + flips_ln_b
                                self.last_step_total_bits += units_ln_b
                                pb = self._last_block_phys_bytes
                                if _bi == 0 and _embs and self._untied_embeddings:
                                    self._update_untied_embeddings(
                                        _e_blk.reshape(b_t, d),
                                        t_oh,
                                        lr=lr,
                                        weight_decay=wd,
                                        rms_div=3.0,
                                        emb_cache_map=_embs,
                                        precomputed_emb_errors={gnx.embed_in: e_in.reshape(b_t, d)},  # type: ignore[dict-item]
                                    )
                                return bb, pb

                        _dispatch_block(_work_gnx)
                        h = h.detach()
                _flush_pending()
                logits = gnx_head(gnx.final_layer_norm(h))  # type: ignore[operator]
                e_out, t_oh_f = self._prepare_targets_and_e_out(logits, target)
                lerrs_f: dict[int, Tensor] = {}
                e_head = e_out.to(dt)
                lerrs_f[layer_to_idx[gnx_head]] = e_head
                final_ln: nn.LayerNorm = gnx.final_layer_norm  # type: ignore[assignment]
                dy_head_f = e_head @ self._effective_weight(gnx_head, dt)
                self._record_ln_grad_from_downstream(
                    final_ln, gnx_head, e_head, precomputed_dy=dy_head_f
                )
                e_tok_f = _layernorm_vjp(
                    dy_head_f,
                    self._unpack_x_from_cache(self._cache, gnx_head, dt),
                    final_ln,
                    self._ln_rstd_cache.get(final_ln),
                    dt,
                ).view(b_sz, t_len, d)
                last_blk = layers_list[-1]
                e_in_f = self._backward_gpt_neox_layer(
                    last_blk,
                    e_tok_f,
                    b_sz,
                    t_len,
                    b_t,
                    d,
                    dt,
                    self._cache,
                    self._ln_rstd_cache,
                    position_embeddings,
                    lerrs_f,
                    layer_to_idx,
                )
                final_idxs = [
                    layer_to_idx[last_blk.attention.query_key_value],
                    layer_to_idx[last_blk.attention.dense],
                    layer_to_idx[last_blk.mlp.dense_h_to_4h],
                    layer_to_idx[last_blk.mlp.dense_4h_to_h],
                    layer_to_idx[gnx_head],
                ]
                emb_snap_last = dict(self._emb_cache) if n_blk == 1 else {}
                cache_snap_head = dict(self._cache) if self.head_refine_steps > 1 else None
                eff_rdiv_f = self._current_rms_div(3.0)
                max_block_bytes = max(
                    max_block_bytes,
                    self._run_block_local_subset(
                        final_idxs, lerrs_f, t_oh_f, e_out, eff_rdiv_f, ln_rstd_map=self._ln_rstd_cache
                    ),
                )
                flips_ln_f, units_ln_f = self._apply_pending_ln_updates(lr)
                self._last_step_flips_t = self._last_step_flips_t + flips_ln_f
                self.last_step_total_bits += units_ln_f
                if cache_snap_head is not None:
                    self._maybe_refine_output_head(
                        target,
                        lr=lr,
                        weight_decay=wd,
                        rms_div=eff_rdiv_f,
                        cache_map=cache_snap_head,
                    )
                max_phys_bytes = max(max_phys_bytes, self._last_block_phys_bytes)
                if n_blk == 1 and emb_snap_last and self._untied_embeddings:
                    self._update_untied_embeddings(
                        e_out,
                        t_oh_f,
                        lr=lr,
                        weight_decay=wd,
                        rms_div=3.0,
                        emb_cache_map=emb_snap_last,
                        precomputed_emb_errors={gnx.embed_in: e_in_f.reshape(b_t, d)},  # type: ignore[dict-item]
                    )
                    self._emb_cache.clear()
                self.last_cache_bytes = max_block_bytes
                self.last_physical_cache_bytes = max_phys_bytes
                self._pending_ln_grads.clear()
                self._step_sdfa_sub_cache = None
                self._maybe_rescale_fp8_weights()
                self._last_logits = None
                return logits

            if isinstance(self.model, ResMLP):
                n_blk = len(self.model.blocks)
                if n_blk == 0:
                    logits = self.model(x)
                    self.step(logits=logits, target=target, reverse_layer_order=reverse_layer_order)
                    return logits
                h = self.model.encode_stem(x)
                t_oh = self._prepare_block_target(
                    target, int(self.model.head.out_features), int(h.shape[0]), x.device
                )
                for bi, blk in enumerate(self.model.blocks):
                    h = blk(h)
                    if bi < n_blk - 1:
                        cache_snap = dict(self._cache)
                        self._cache.clear()
                        self._dedup_entries.clear()
                        h_bnd = self._roundtrip_cache_x(_rms_norm(h), dt)
                        e_blk = self._compute_block_local_error(h_bnd, t_oh, block_idx=bi, dt=dt)

                        def _work_r(
                            _blk=blk,
                            _bi=bi,
                            _e_blk=e_blk,
                            _cs=cache_snap,
                            _dev=x.device,
                        ) -> tuple[int, int]:
                            with torch.no_grad():
                                lerrs_r: dict[int, Tensor] = {}
                                e_in_r = self._backward_resmlp_block(
                                    _blk, _e_blk, dt, _cs, lerrs_r, layer_to_idx
                                )
                                idxs_r = [layer_to_idx[_blk.fc1], layer_to_idx[_blk.fc2]]
                                if _bi == 0:
                                    lerrs_r[layer_to_idx[self.model.stem]] = self._apply_gate(
                                        e_in_r,
                                        self._gate_from_cache(_cs, self.model.stem, _dev),
                                        dt,
                                    )
                                    idxs_r.insert(0, layer_to_idx[self.model.stem])
                                bb = self._run_block_local_subset(
                                    idxs_r,
                                    lerrs_r,
                                    t_oh,
                                    _e_blk,
                                    3.0,
                                    cache_map=_cs,
                                    clear_global_cache=False,
                                )
                                return bb, self._last_block_phys_bytes

                        _dispatch_block(_work_r)
                        h = h.detach()
                _flush_pending()
                logits = self.model.apply_head(h)
                e_out, t_oh_f = self._prepare_targets_and_e_out(logits, target)
                lerrs_rf: dict[int, Tensor] = {}
                e_head = e_out.to(dt)
                lerrs_rf[layer_to_idx[self.model.head]] = e_head
                e_h_f = self._rms_tangent(
                    e_head @ self._effective_weight(self.model.head, dt),
                    self._unpack_x_from_cache(self._cache, self.model.head, dt),
                    dt,
                )
                last_blk = self.model.blocks[-1]
                e_in_rf = self._backward_resmlp_block(
                    last_blk, e_h_f, dt, self._cache, lerrs_rf, layer_to_idx
                )
                final_idxs_r = [
                    layer_to_idx[last_blk.fc1],
                    layer_to_idx[last_blk.fc2],
                    layer_to_idx[self.model.head],
                ]
                if n_blk == 1:
                    lerrs_rf[layer_to_idx[self.model.stem]] = self._apply_gate(
                        e_in_rf,
                        self._gate_from_cache(self._cache, self.model.stem, x.device),
                        dt,
                    )
                    final_idxs_r.insert(0, layer_to_idx[self.model.stem])
                max_block_bytes = max(
                    max_block_bytes,
                    self._run_block_local_subset(final_idxs_r, lerrs_rf, t_oh_f, e_out, 3.0),
                )
                max_phys_bytes = max(max_phys_bytes, self._last_block_phys_bytes)
                self.last_cache_bytes = max_block_bytes
                self.last_physical_cache_bytes = max_phys_bytes
                self._pending_ln_grads.clear()
                self._step_sdfa_sub_cache = None
                self._maybe_rescale_fp8_weights()
                self._last_logits = None
                return logits

            if isinstance(self.model, CausalTransformer):
                n_blk = len(self.model.blocks)
                if n_blk == 0:
                    logits = self.model(x)
                    self.step(logits=logits, target=target, reverse_layer_order=reverse_layer_order)
                    return logits
                h = self.model.encode_stem(x)
                b_sz, t_len, d = int(h.shape[0]), int(h.shape[1]), int(h.shape[2])
                b_t = b_sz * t_len
                t_oh = self._prepare_block_target(
                    target, int(self.model.head.out_features), b_t, x.device
                )
                for bi, blk in enumerate(self.model.blocks):
                    h = blk(h)
                    if bi < n_blk - 1:
                        cache_snap = dict(self._cache)
                        self._cache.clear()
                        self._dedup_entries.clear()
                        h_bnd = self._roundtrip_cache_x(_rms_norm(h).reshape(b_t, d), dt)
                        e_blk = self._compute_block_local_error(
                            h_bnd, t_oh, block_idx=bi, dt=dt
                        ).view(b_sz, t_len, d)

                        def _work_ct(
                            _blk=blk,
                            _bi=bi,
                            _e_blk=e_blk,
                            _cs=cache_snap,
                            _dev=x.device,
                        ) -> tuple[int, int]:
                            with torch.no_grad():
                                lerrs: dict[int, Tensor] = {}
                                e_in = self._backward_transformer_block(
                                    _blk, _e_blk, b_sz, t_len, b_t, d, dt, _cs, lerrs, layer_to_idx
                                )
                                idxs = [layer_to_idx[l] for l in _blk.trainable_linears()]
                                if _bi == 0:
                                    lerrs[layer_to_idx[self.model.token_embed]] = self._apply_gate(
                                        e_in.reshape(b_t, d),
                                        self._gate_from_cache(_cs, self.model.token_embed, _dev),
                                        dt,
                                    )
                                    idxs.insert(0, layer_to_idx[self.model.token_embed])
                                bb = self._run_block_local_subset(
                                    idxs,
                                    lerrs,
                                    t_oh,
                                    _e_blk.reshape(b_t, d),
                                    3.0,
                                    cache_map=_cs,
                                    clear_global_cache=False,
                                )
                                return bb, self._last_block_phys_bytes

                        _dispatch_block(_work_ct)
                        h = h.detach()
                _flush_pending()
                logits = self.model.apply_head(h)
                e_out, t_oh_f = self._prepare_targets_and_e_out(logits, target)
                lerrs_f: dict[int, Tensor] = {}
                e_head = e_out.to(dt)
                lerrs_f[layer_to_idx[self.model.head]] = e_head
                e_tok_f = self._rms_tangent(
                    e_head @ self._effective_weight(self.model.head, dt),
                    self._unpack_x_from_cache(self._cache, self.model.head, dt),
                    dt,
                ).view(b_sz, t_len, d)
                last_blk = self.model.blocks[-1]
                e_in_f = self._backward_transformer_block(
                    last_blk, e_tok_f, b_sz, t_len, b_t, d, dt, self._cache, lerrs_f, layer_to_idx
                )
                final_idxs = [layer_to_idx[l] for l in last_blk.trainable_linears()] + [
                    layer_to_idx[self.model.head]
                ]
                if n_blk == 1:
                    lerrs_f[layer_to_idx[self.model.token_embed]] = self._apply_gate(
                        e_in_f.reshape(b_t, d),
                        self._gate_from_cache(self._cache, self.model.token_embed, x.device),
                        dt,
                    )
                    final_idxs.insert(0, layer_to_idx[self.model.token_embed])
                max_block_bytes = max(
                    max_block_bytes,
                    self._run_block_local_subset(final_idxs, lerrs_f, t_oh_f, e_out, 3.0),
                )
                max_phys_bytes = max(max_phys_bytes, self._last_block_phys_bytes)
                self.last_cache_bytes = max_block_bytes
                self.last_physical_cache_bytes = max_phys_bytes
                self._pending_ln_grads.clear()
                self._step_sdfa_sub_cache = None
                self._maybe_rescale_fp8_weights()
                self._last_logits = None
                return logits

            if isinstance(self.model, (SequenceTransformer, MLPMixer)):
                is_mixer = isinstance(self.model, MLPMixer)
                n_blk = len(self.model.blocks)
                if n_blk == 0:
                    logits = self.model(x)
                    self.step(logits=logits, target=target, reverse_layer_order=reverse_layer_order)
                    return logits
                stem_lyr = self.model.patch_embed if is_mixer else self.model.input_proj
                h = self.model.encode_stem(x)
                b_sz, t_len, d = int(h.shape[0]), int(h.shape[1]), int(h.shape[2])
                b_t = b_sz * t_len
                t_oh_cls = self._prepare_block_target(
                    target, int(self.model.head.out_features), b_sz, x.device
                )
                for bi, blk in enumerate(self.model.blocks):
                    h = blk(h)
                    cache_snap = dict(self._cache)
                    self._cache.clear()
                    self._dedup_entries.clear()
                    is_before_head = bi == n_blk - 1
                    if is_before_head:
                        h_bnd = self._roundtrip_cache_x(_rms_norm(h).reshape(b_sz, t_len * d), dt)
                    else:
                        h_bnd = self._roundtrip_cache_x(_rms_norm(h).reshape(b_t, d), dt)
                    e_blk = self._compute_block_local_error(
                        h_bnd, t_oh_cls, block_idx=bi, dt=dt
                    ).view(b_sz, t_len, d)

                    def _work_st(
                        _blk=blk,
                        _bi=bi,
                        _e_blk=e_blk,
                        _cs=cache_snap,
                        _dev=x.device,
                    ) -> tuple[int, int]:
                        with torch.no_grad():
                            lerrs: dict[int, Tensor] = {}
                            if is_mixer:
                                e_in = self._backward_mixer_block(
                                    _blk, _e_blk, b_sz, t_len, b_t, d, dt, _cs, lerrs, layer_to_idx
                                )
                                idxs = [
                                    layer_to_idx[_blk.token_fc1],
                                    layer_to_idx[_blk.token_fc2],
                                    layer_to_idx[_blk.channel_fc1],
                                    layer_to_idx[_blk.channel_fc2],
                                ]
                            else:
                                e_in = self._backward_transformer_block(
                                    _blk, _e_blk, b_sz, t_len, b_t, d, dt, _cs, lerrs, layer_to_idx
                                )
                                idxs = [layer_to_idx[l] for l in _blk.trainable_linears()]
                            if _bi == 0:
                                lerrs[layer_to_idx[stem_lyr]] = self._apply_gate(
                                    e_in.reshape(b_t, d),
                                    self._gate_from_cache(_cs, stem_lyr, _dev),
                                    dt,
                                )
                                idxs.insert(0, layer_to_idx[stem_lyr])
                            bb = self._run_block_local_subset(
                                idxs,
                                lerrs,
                                t_oh_cls,
                                _e_blk.reshape(-1, _e_blk.shape[-1]),
                                3.0,
                                cache_map=_cs,
                                clear_global_cache=False,
                            )
                            return bb, self._last_block_phys_bytes

                    _dispatch_block(_work_st)
                    h = h.detach()
                _flush_pending()
                logits = self.model.apply_head(h)
                e_out, t_oh_f = self._prepare_targets_and_e_out(logits, target)
                lerrs_f = {}
                e_head = e_out.to(dt)
                lerrs_f[layer_to_idx[self.model.head]] = e_head
                e_hfc1 = self._apply_gate(
                    e_head @ self._effective_weight(self.model.head, dt),
                    self._gate_from_cache(self._cache, self.model.head_fc1, x.device),
                    dt,
                )
                lerrs_f[layer_to_idx[self.model.head_fc1]] = e_hfc1
                max_block_bytes = max(
                    max_block_bytes,
                    self._run_block_local_subset(
                        [layer_to_idx[self.model.head_fc1], layer_to_idx[self.model.head]],
                        lerrs_f,
                        t_oh_f,
                        e_out,
                        3.0,
                    ),
                )
                max_phys_bytes = max(max_phys_bytes, self._last_block_phys_bytes)
                self.last_cache_bytes = max_block_bytes
                self.last_physical_cache_bytes = max_phys_bytes
                self._pending_ln_grads.clear()
                self._step_sdfa_sub_cache = None
                self._maybe_rescale_fp8_weights()
                self._last_logits = None
                return logits

            if isinstance(self.model, (LeakyRNN, MinGRU)):
                feat = self.model.encode_features(x)
                n_feat_rows = int(feat.reshape(-1, feat.shape[-1]).shape[0])
                t_oh = self._prepare_block_target(
                    target, int(self.model.head.out_features), n_feat_rows, x.device
                )
                feat_rt = self._roundtrip_cache_x(feat.reshape(-1, feat.shape[-1]), dt)
                ef = self._compute_block_local_error(feat_rt, t_oh, block_idx=0, dt=dt)
                cache_snap = dict(self._cache)
                seq_snap = dict(self._recurrent_seq_cache)
                tr_snap = dict(self._recurrent_gate_traces)
                seq_sh = getattr(self.model, "_last_seq_shape", None)
                self._cache.clear()
                self._dedup_entries.clear()
                self._recurrent_seq_cache.clear()
                self._recurrent_gate_traces.clear()
                self._trace_fp16_buf.clear()

                def _work_rec() -> tuple[int, int]:
                    with torch.no_grad():
                        lerrs_r: dict[int, Tensor] = {}
                        bgrads_r: dict[int, Tensor] = {}
                        self._backward_recurrent_cell(
                            ef,
                            n_feat_rows,
                            dt,
                            cache_snap,
                            tr_snap,
                            seq_sh,
                            lerrs_r,
                            bgrads_r,
                            layer_to_idx,
                        )
                        cell_idxs = (
                            [layer_to_idx[self.model.cell]]
                            if isinstance(self.model, LeakyRNN)
                            else [layer_to_idx[self.model.cell_candidate], layer_to_idx[self.model.gate_proj]]
                        )
                        bb = self._run_block_local_subset(
                            cell_idxs,
                            lerrs_r,
                            t_oh,
                            ef,
                            3.0,
                            cache_map=cache_snap,
                            seq_cache_map=seq_snap,
                            gate_traces_map=tr_snap,
                            bias_grads_map=bgrads_r,
                            clear_global_cache=False,
                        )
                        return bb, self._last_block_phys_bytes

                _dispatch_block(_work_rec)
                feat_det = feat.detach()
                logits = self.model.head(self.model.readout_act(self.model.readout_fc(feat_det)))
                _flush_pending()
                e_out, t_oh_f = self._prepare_targets_and_e_out(logits, target)
                lerrs_h: dict[int, Tensor] = {}
                e_head = e_out.to(dt)
                lerrs_h[layer_to_idx[self.model.head]] = e_head
                lerrs_h[layer_to_idx[self.model.readout_fc]] = self._apply_gate(
                    (
                        e_head * (1.0 / math.sqrt(max(float(e_head.shape[-1]), 1.0)))
                        if self.error_mode == "mse"
                        else e_head
                    )
                    @ self._effective_weight(self.model.head, dt),
                    self._gate_from_cache(self._cache, self.model.readout_fc, x.device),
                    dt,
                )
                max_block_bytes = max(
                    max_block_bytes,
                    self._run_block_local_subset(
                        [layer_to_idx[self.model.readout_fc], layer_to_idx[self.model.head]],
                        lerrs_h,
                        t_oh_f,
                        e_out,
                        3.0,
                    ),
                )
                max_phys_bytes = max(max_phys_bytes, self._last_block_phys_bytes)
                self.last_cache_bytes = max_block_bytes
                self.last_physical_cache_bytes = max_phys_bytes
                self._pending_ln_grads.clear()
                self._step_sdfa_sub_cache = None
                self._maybe_rescale_fp8_weights()
                self._last_logits = None
                return logits

            if isinstance(self.model, nn.Sequential) and len(self.layers) >= 2 and all(
                self.layers[k + 1].in_features == self.layers[k].out_features
                for k in range(len(self.layers) - 1)
            ):
                b_size = self.block_local_size
                children = list(self.model.children())
                block_segments: list[tuple[list[nn.Module], list[int]]] = []
                cur_mods: list[nn.Module] = []
                cur_idxs: list[int] = []
                for ch in children:
                    if ch in layer_to_idx and len(cur_idxs) >= b_size:
                        block_segments.append((cur_mods, cur_idxs))
                        cur_mods = []
                        cur_idxs = []
                    cur_mods.append(ch)
                    if ch in layer_to_idx:
                        cur_idxs.append(layer_to_idx[ch])
                if cur_mods:
                    block_segments.append((cur_mods, cur_idxs))

                h_cur = x
                t_oh = self._prepare_block_target(
                    target,
                    int(self.layers[-1].out_features),
                    int(x.shape[0]),
                    x.device,
                )
                n_segs = len(block_segments)
                for si, (seg_mods, seg_idxs) in enumerate(block_segments):
                    for m in seg_mods:
                        h_cur = m(h_cur)
                    if not seg_idxs:
                        continue
                    is_last_seg = si == n_segs - 1
                    cache_snap = dict(self._cache)
                    self._cache.clear()
                    self._dedup_entries.clear()
                    if is_last_seg:
                        _flush_pending()
                        e_out, t_oh_use = self._prepare_targets_and_e_out(h_cur, target)
                        e_cur = e_out.to(dt)
                    else:
                        t_oh_use = t_oh
                        h_bnd = self._roundtrip_cache_x(h_cur.reshape(-1, h_cur.shape[-1]), dt)
                        e_bnd = self._compute_block_local_error(
                            h_bnd, t_oh_use, block_idx=si, dt=dt
                        )
                        e_out = e_bnd
                        e_cur = self._apply_gate(
                            e_bnd,
                            self._gate_from_cache(cache_snap, self.layers[seg_idxs[-1]], x.device),
                            dt,
                        )

                    def _work_seq(
                        _seg_idxs=seg_idxs,
                        _e_cur=e_cur,
                        _e_out=e_out,
                        _t_oh_use=t_oh_use,
                        _cs=cache_snap,
                        _dev=x.device,
                    ) -> tuple[int, int]:
                        with torch.no_grad():
                            lerrs_s: dict[int, Tensor] = {_seg_idxs[-1]: _e_cur}
                            ec = _e_cur
                            for k in range(_seg_idxs[-1] - 1, _seg_idxs[0] - 1, -1):
                                w_next = self._effective_weight(self.layers[k + 1], dt)
                                e_proj = ec @ w_next
                                ec = self._apply_gate(
                                    e_proj,
                                    self._gate_from_cache(_cs, self.layers[k], _dev),
                                    dt,
                                )
                                lerrs_s[k] = ec
                            bb = self._run_block_local_subset(
                                _seg_idxs,
                                lerrs_s,
                                _t_oh_use,
                                _e_out,
                                3.5,
                                cache_map=_cs,
                                clear_global_cache=False,
                            )
                            return bb, self._last_block_phys_bytes

                    if is_last_seg:
                        b_b, p_b = _work_seq()
                        max_block_bytes = max(max_block_bytes, b_b)
                        max_phys_bytes = max(max_phys_bytes, p_b)
                    else:
                        _dispatch_block(_work_seq)
                        h_cur = h_cur.detach()
                _flush_pending()
                self.last_cache_bytes = max_block_bytes
                self.last_physical_cache_bytes = max_phys_bytes
                self._maybe_rescale_fp8_weights()
                self._last_logits = None
                return h_cur
        finally:
            _flush_pending()
            self._pending_ln_grads.clear()
            self._step_sdfa_sub_cache = None

        logits = _call_model(x)
        self.step(logits=logits, target=target, reverse_layer_order=reverse_layer_order)
        return logits

    def _forward_picard(self, x: Tensor) -> Tensor:
        """Parallel-in-depth Picard fixed-point iteration over residual blocks."""
        from .models import (
            CausalTransformer,
            MLPMixer,
            ResMLP,
            SequenceTransformer,
        )

        is_gnx = _is_gpt_neox_causal_lm(self.model)
        if not (is_gnx or isinstance(self.model, (ResMLP, CausalTransformer, SequenceTransformer, MLPMixer))):
            raise ValueError(
                "depth_forward_mode='picard' requires ResMLP, CausalTransformer, SequenceTransformer, "
                f"VisionTransformer, MLPMixer, or GPTNeoXForCausalLM; got {type(self.model).__name__}"
            )
        if is_gnx:
            gnx = self.model.gpt_neox  # type: ignore[attr-defined]
            gnx_head = _get_gpt_neox_head(self.model)
            assert gnx_head is not None
            blocks = list(gnx.layers)  # type: ignore[arg-type]
        else:
            blocks = list(self.model.blocks)  # type: ignore[arg-type]
        n_blk = len(blocks)
        orig_capture = self._capture_enabled
        try:
            with torch.no_grad():
                self._capture_enabled = orig_capture
                if is_gnx:
                    h0 = gnx.emb_dropout(gnx.embed_in(x))  # type: ignore[operator]
                    if n_blk == 0:
                        return gnx_head(gnx.final_layer_norm(h0))  # type: ignore[operator]
                    causal_mask, position_ids, position_embeddings = self._gpt_neox_causal_mask_and_rope(
                        gnx, h0  # type: ignore[arg-type]
                    )
                    stem_emb = dict(self._emb_cache)
                else:
                    h0 = self.model.encode_stem(x)  # type: ignore[operator]
                    if n_blk == 0:
                        return self.model.apply_head(h0)  # type: ignore[operator]
                    causal_mask = position_ids = position_embeddings = None
                    stem_emb = {}
                stem_cache = dict(self._cache)
                stem_ndfa = dict(self._ndfa_post_acts)
                stem_trace = dict(self._trace_fp16_buf)

                h_traj: list[Tensor] = [h0] + [h0.clone() for _ in range(n_blk)]
                alpha = float(self.picard_damping)
                steps = int(self.picard_steps)

                def _call_blk(k_idx: int, inp: Tensor) -> Tensor:
                    if is_gnx:
                        return blocks[k_idx](
                            inp,
                            attention_mask=causal_mask,
                            position_ids=position_ids,
                            use_cache=False,
                            position_embeddings=position_embeddings,
                        )
                    return blocks[k_idx](inp)

                for it in range(steps):
                    is_final = it == steps - 1
                    self._capture_enabled = orig_capture if is_final else False
                    if is_final and orig_capture:
                        self._cache.clear()
                        self._cache.update(stem_cache)
                        self._ln_rstd_cache.clear()
                        if is_gnx:
                            self._emb_cache.clear()
                            self._emb_cache.update(stem_emb)
                        self._ndfa_post_acts.clear()
                        self._ndfa_post_acts.update(stem_ndfa)
                        self._trace_fp16_buf.clear()
                        self._trace_fp16_buf.update(stem_trace)
                        self._dedup_entries.clear()

                    deltas: list[Tensor | None] = [None] * n_blk
                    if self.layer_parallel and n_blk >= 2 and not (is_final and orig_capture):
                        zero_t = torch.zeros((), dtype=torch.int64, device=h0.device)

                        def _eval_blk(k: int):
                            deltas[k] = _call_blk(k, h_traj[k]) - h_traj[k]
                            return zero_t, 0

                        parallel_dispatch_tasks(
                            [lambda k=k: _eval_blk(k) for k in range(n_blk)],
                            device=h0.device,
                            layer_parallel=True,
                            num_streams=min(self.num_streams, n_blk),
                        )
                    else:
                        for k in range(n_blk):
                            deltas[k] = _call_blk(k, h_traj[k]) - h_traj[k]

                    acc = h0
                    for k in range(n_blk):
                        dk = deltas[k]
                        assert dk is not None
                        acc = acc + dk
                        if alpha == 1.0:
                            h_traj[k + 1] = acc
                        else:
                            h_traj[k + 1] = (1.0 - alpha) * h_traj[k + 1] + alpha * acc

                if is_gnx:
                    return gnx_head(gnx.final_layer_norm(h_traj[-1]))  # type: ignore[operator]
                return self.model.apply_head(h_traj[-1])  # type: ignore[operator]
        finally:
            self._capture_enabled = orig_capture

    @torch.no_grad()
    def predict_early_exit(
        self,
        x: Tensor,
        *,
        confidence_threshold: float = 0.85,
        min_block: int = 0,
        return_stats: bool = False,
    ) -> Tensor | tuple[Tensor, dict[str, object]]:
        """Run inference and exit early after a residual block when the NDFA surrogate exceeds ``confidence_threshold``."""
        from .models import CausalTransformer, _rms_norm

        if self._ndfa_bank is None:
            raise ValueError(
                "predict_early_exit requires feedback_mode in ('ndfa', 'ndfa_shared', 'ndfa_rf')"
            )
        if not hasattr(self.model, "blocks"):
            raise ValueError(
                f"predict_early_exit requires a residual-block model with `.blocks`, got {type(self.model).__name__}"
            )
        if not self._ndfa_bank._slots:
            raise RuntimeError(
                "NDFA surrogate slots have not been initialized yet; run at least one training step first."
            )

        blocks = list(self.model.blocks)  # type: ignore[arg-type]
        n_blk = len(blocks)
        dt = self._model_compute_dtype()
        orig_capture = self._capture_enabled
        try:
            self._capture_enabled = False
            h = self.model.encode_stem(x)  # type: ignore[operator]
            for bi, blk in enumerate(blocks):
                h = blk(h)
                if bi >= int(min_block) and bi < n_blk - 1:
                    hn = _rms_norm(h)
                    cand_slots = (
                        (bi, bi + 1)
                        if self.parallel_mode in ("block_local", "streaming_block_local")
                        else (bi + 1, bi)
                    )
                    matched: tuple[int, Tensor] | None = None
                    for s_idx in cand_slots:
                        if hn.ndim == 3:
                            b_sz, t_len, d = int(hn.shape[0]), int(hn.shape[1]), int(hn.shape[2])
                            if (s_idx, 2 * d, t_len) in self._ndfa_bank._slots:
                                matched = (s_idx, hn)
                                break
                            if (s_idx, d, 1) in self._ndfa_bank._slots or (
                                s_idx,
                                d,
                                0,
                            ) in self._ndfa_bank._slots:
                                matched = (s_idx, hn.reshape(b_sz * t_len, d))
                                break
                            if (s_idx, t_len * d, 1) in self._ndfa_bank._slots or (
                                s_idx,
                                t_len * d,
                                0,
                            ) in self._ndfa_bank._slots:
                                matched = (s_idx, hn.reshape(b_sz, t_len * d))
                                break
                        else:
                            d = int(hn.shape[-1])
                            if (s_idx, d, 1) in self._ndfa_bank._slots or (
                                s_idx,
                                d,
                                0,
                            ) in self._ndfa_bank._slots:
                                matched = (s_idx, hn)
                                break
                    if matched is not None:
                        s_found, h_q = matched
                        z_surr = self._ndfa_bank.predict_slot(s_found, h_q, dt=dt)
                        if isinstance(self.model, CausalTransformer) and hn.ndim == 3 and z_surr.ndim == 2:
                            z_surr = z_surr.view(int(hn.shape[0]), int(hn.shape[1]), -1)
                        conf = float(F.softmax(z_surr.float(), dim=-1).amax(dim=-1).mean().item())
                        if conf >= float(confidence_threshold):
                            if return_stats:
                                return z_surr, {
                                    "early_exited": True,
                                    "exited_block": bi,
                                    "blocks_executed": bi + 1,
                                    "total_blocks": n_blk,
                                    "confidence": conf,
                                }
                            return z_surr

            logits = self.model.apply_head(h)  # type: ignore[operator]
            if return_stats:
                conf_full = float(F.softmax(logits.float(), dim=-1).amax(dim=-1).mean().item())
                return logits, {
                    "early_exited": False,
                    "exited_block": max(n_blk - 1, 0),
                    "blocks_executed": n_blk,
                    "total_blocks": n_blk,
                    "confidence": conf_full,
                }
            return logits
        finally:
            self._capture_enabled = orig_capture

    def _sr_ulp_quantize_slice(
        self,
        param: nn.Parameter,
        w_sub: Tensor,
        w_tgt: Tensor,
        *,
        col_slice: bool,
        gen: torch.Generator,
        row_indices: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None, Tensor]:
        """Vectorized Ordered-ULP stochastic rounding on a weight slice."""
        st = self.state[param]
        in_place: bool = st["in_place"]
        scale: float = float(st["scale"])
        lim: float = float(st["lim"])
        ord_min: int = int(st["ord_min"])
        ord_max: int = int(st["ord_max"])
        tables = self._get_device_tables(w_sub.device)
        eff_dt: torch.dtype = st.get("float_dtype", self.float_dtype)
        eff_sdt: torch.dtype = st.get("signed_dtype", self.signed_dtype)
        eff_wb: int = int(st.get("word_bits", self.word_bits))
        eff_mm: int = int(st.get("mag_mask", self._mag_mask))
        mag_mask_t = (
            tables["fp16_mag_mask_t"]  # type: ignore[assignment]
            if (eff_dt == torch.float16 and self.word_bits != 16)
            else tables["mag_mask_t"]  # type: ignore[assignment]
        )
        if not isinstance(mag_mask_t, Tensor) or mag_mask_t.dtype != eff_sdt:
            mag_mask_t = torch.tensor(eff_mm, device=w_sub.device, dtype=eff_sdt)

        s = w_sub.contiguous().view(eff_sdt)
        ord_cur = torch.where(s < 0, s ^ mag_mask_t, s)

        rs = st.get("row_shift") if param.ndim == 2 else None
        if rs is not None and col_slice:
            scale_t: Tensor | None = (scale * torch.exp2(rs.float())).unsqueeze(1)
        elif rs is not None and row_indices is not None:
            scale_t = (scale * torch.exp2(rs[row_indices].float())).unsqueeze(1)
        else:
            scale_t = None
        if scale_t is not None:
            st_tgt = (w_tgt / scale_t).clamp(-lim, lim)
        elif scale != 1.0:
            st_tgt = (w_tgt / scale).clamp(-lim, lim)
        else:
            st_tgt = w_tgt.clamp(-lim, lim)

        work_int = torch.int32 if eff_wb <= 16 else torch.int64
        q0 = st_tgt.to(eff_dt)
        s0 = q0.view(eff_sdt)
        o0 = torch.where(s0 < 0, s0 ^ mag_mask_t, s0).to(work_int)
        if scale_t is not None:
            v0 = q0.to(torch.float32) * scale_t
            diff = (st_tgt * scale_t) - v0
        else:
            v0 = q0.to(torch.float32) * scale if scale != 1.0 else q0.to(torch.float32)
            diff = (st_tgt * scale if scale != 1.0 else st_tgt) - v0

        dir_s = torch.where(diff > 0.0, 1, torch.where(diff < 0.0, -1, 0)).to(work_int)
        o1 = (o0 + dir_s).clamp(ord_min, ord_max)
        o1_sdt = o1.to(eff_sdt)
        s1 = torch.where(o1_sdt < 0, o1_sdt ^ mag_mask_t, o1_sdt)
        q1 = s1.view(eff_dt)
        if scale_t is not None:
            v1 = q1.to(torch.float32) * scale_t
        else:
            v1 = q1.to(torch.float32) * scale if scale != 1.0 else q1.to(torch.float32)

        denom = (v1 - v0).abs().clamp_min(1e-30)
        prob = (diff.abs() / denom).clamp(0.0, 1.0)
        u = self._rand_f32(tuple(w_sub.shape), gen, w_sub.device)
        o_new = torch.where(u < prob, o1_sdt, o0.to(eff_sdt)).clamp(ord_min, ord_max)
        changed_t = (o_new != ord_cur).sum()
        s_cur = torch.where(o_new < 0, o_new ^ mag_mask_t, o_new)
        new_sub = s_cur.view(eff_dt)

        decoded: Tensor | None = None
        if not in_place:
            if scale_t is not None:
                decoded = (new_sub.to(torch.float32) * scale_t).to(param.dtype)
            elif scale != 1.0:
                decoded = (new_sub.to(torch.float32) * scale).to(param.dtype)
            else:
                decoded = new_sub.to(param.dtype)
        return new_sub, decoded, changed_t

    def _update_sparse_token_cols(
        self,
        layer: nn.Linear,
        x_cached: Tensor,
        e_l: Tensor,
        *,
        lr: float,
        weight_decay: float,
        eff_row_rms: bool,
        rms_div: float,
        use_ortho: bool,
        ortho_step_scale: float,
        precomputed_b_grad: Tensor | None,
    ) -> tuple[Tensor, int]:
        """Update only active vocabulary columns of sparse ``token_embed`` without (B*T, V) one-hot."""
        tok_ids = x_cached.long().reshape(-1)
        n_rows = int(tok_ids.shape[0])
        o_dim, i_dim = int(layer.out_features), int(layer.in_features)
        u_toks, inv = torch.unique(tok_ids, return_inverse=True)
        g_u = torch.zeros((int(u_toks.numel()), o_dim), device=e_l.device, dtype=torch.float32)
        g_u.index_add_(0, inv, e_l.float())
        tok_scale = float(getattr(x_cached, "_ap_token_scale", 1.0))
        g_cols = (g_u.T * (tok_scale / max(float(n_rows), 1.0))).contiguous()

        if use_ortho:
            g_dense = torch.zeros((o_dim, i_dim), device=e_l.device, dtype=torch.float32)
            g_dense[:, u_toks] = g_cols
            flips_w, total_w = self._update_param_stochastic_ulp(
                layer.weight,
                g_dense,
                lr=lr,
                weight_decay=weight_decay,
                row_rms_norm=eff_row_rms,
                rms_div=rms_div,
                ortho_mode=True,
                ns_steps=self.ns_steps,
                ortho_step_scale=ortho_step_scale,
            )
        else:
            w_st = self.state[layer.weight]
            w_storage: Tensor = w_st["storage"]
            scale = float(w_st["scale"])
            rs = w_st.get("row_shift")
            if w_st.get("adam_canonical") or w_st.get("ap_canonical"):
                if w_st.get("adam_canonical"):
                    w_st["adam_step"] = int(w_st.get("adam_step", 0)) + 1
                    t_ad = int(w_st["adam_step"])
                    adam_m_w: Tensor = w_st["adam_m"]
                    adam_v_w: Tensor = w_st["adam_v"]
                    g_dense_asc = torch.zeros((o_dim, i_dim), device=e_l.device, dtype=torch.float32)
                    g_dense_asc[:, u_toks] = g_cols
                    w_cur_all = w_storage.to(torch.float32) * (
                        (scale * torch.exp2(rs.float())).unsqueeze(1) if rs is not None else scale
                    )
                    delta_w = apollo_regular_adamw_update(
                        -g_dense_asc,
                        adam_m_w,
                        adam_v_w,
                        step_one_idx=t_ad,
                        lr=float(lr),
                        weight_decay=float(weight_decay),
                        w_cur=w_cur_all,
                        eps=float(self.apollo_eps),
                        apply_wd=True,
                        m_sign=-1.0,
                        dry_run=False,
                        moment_sr=self._apollo_moment_sr,
                        sr_seed=self._sr_step_seed(self._layer_to_idx[layer]),
                    )
                    w_tgt_all = w_cur_all + delta_w
                else:
                    w_st["ap_step"] = int(w_st.get("ap_step", 0)) + 1
                    step_zero = int(w_st["ap_step"]) - 1
                    rk_ap = int(self.apollo_rank)
                    ap_right = bool(w_st["ap_right"])
                    norm_dim = int(w_st["ap_norm_dim"])
                    ch_axis = int(w_st["ap_ch_axis"])
                    seed_ep = apollo_epoch_seed(int(w_st["ap_seed"]), step_zero, self.apollo_update_proj_gap)
                    if ap_right:
                        p_mat = apollo_gaussian_proj(i_dim, rk_ap, seed_ep, e_l.device, torch.float32, rk_ap)
                        r_t = -(g_cols @ p_mat[u_toks])
                    else:
                        p_mat = apollo_gaussian_proj(o_dim, rk_ap, seed_ep, e_l.device, torch.float32, rk_ap)
                        r_t = torch.zeros((rk_ap, i_dim), device=e_l.device, dtype=torch.float32)
                        r_t[:, u_toks] = -(p_mat.T @ g_cols)
                    s_raw, bias_step_mult = apollo_lowrank_scale_from_projected(
                        r_t,
                        w_st["ap_m"],
                        w_st["ap_v"],
                        step_one_idx=step_zero + 1,
                        eps=float(self.apollo_eps),
                        scale_type=self.apollo_scale_type,
                        norm_dim=norm_dim,
                        correct_bias=True,
                        dry_run=False,
                        moment_sr=self._apollo_moment_sr,
                        sr_seed=self._sr_step_seed(self._layer_to_idx[layer]),
                    )
                    sqrt_sc = math.sqrt(max(float(self.apollo_scale), 0.0)) if float(self.apollo_scale) != 1.0 else 1.0
                    g_dense_desc = torch.zeros((o_dim, i_dim), device=e_l.device, dtype=torch.float32)
                    g_dense_desc[:, u_toks] = -g_cols
                    if s_raw.numel() == 1:
                        sg = g_dense_desc * s_raw.reshape(1, 1)
                    elif ch_axis == 0:
                        sg = g_dense_desc * s_raw.unsqueeze(1)
                    else:
                        sg = g_dense_desc * s_raw.unsqueeze(0)
                    if self.apollo_scale_front and sqrt_sc != 1.0:
                        sg = sg * sqrt_sc
                    if not self.apollo_disable_nl:
                        lim_t = apollo_apply_fira_nl(
                            torch.linalg.vector_norm(sg),
                            w_st["ap_nl_prev"],
                            nl_gamma=self.apollo_nl_gamma,
                            disable_nl=False,
                            dry_run=False,
                        )
                        sg = sg / lim_t
                    if (not self.apollo_scale_front) and sqrt_sc != 1.0:
                        sg = sg * sqrt_sc
                    w_cur_all = w_storage.to(torch.float32) * (
                        (scale * torch.exp2(rs.float())).unsqueeze(1) if rs is not None else scale
                    )
                    delta_w = -(float(lr) * bias_step_mult) * sg
                    if weight_decay > 0.0:
                        delta_w = delta_w - (float(lr) * float(weight_decay)) * w_cur_all
                    w_tgt_all = w_cur_all + delta_w
                col_all = torch.arange(i_dim, device=e_l.device, dtype=torch.long)
                new_all, decoded_all, flips_w = self._sr_ulp_quantize_slice(
                    layer.weight,
                    w_storage,
                    w_tgt_all,
                    col_slice=True,
                    gen=self._param_rngs[layer.weight],
                )
                w_storage.copy_(new_all)
                if decoded_all is not None:
                    layer.weight.data.copy_(decoded_all)
                total_w = int(w_storage.numel())
                del col_all
            else:
                w_sub = w_storage[:, u_toks]
                if rs is not None:
                    w_cur = w_sub.to(torch.float32) * (scale * torch.exp2(rs.float())).unsqueeze(1)
                elif scale != 1.0:
                    w_cur = w_sub.to(torch.float32) * scale
                else:
                    w_cur = w_sub.to(torch.float32)

                inv_i = 1.0 / max(float(i_dim), 1.0)
                w_rms_lo, w_rms_hi = self._w_rms_bounds(int(i_dim))
                w_rms = (
                    w_cur.square()
                    .mean(dim=1, keepdim=True)
                    .sqrt()
                    .clamp(w_rms_lo, w_rms_hi)
                )
                if eff_row_rms:
                    row_rms = (g_cols.square().sum(dim=1, keepdim=True) * inv_i).sqrt()
                    target_r = w_rms / float(rms_div)
                    floor_r = target_r * (1.0 / 5.5)
                    gain = target_r * torch.rsqrt(row_rms.square() + (floor_r * floor_r) + 1e-12)
                    g_cols = g_cols * gain
                sc_cap = self._current_step_cap()
                apply_row_step_cap_tok = self._should_apply_row_step_cap()
                if apply_row_step_cap_tok and sc_cap is not None and float(sc_cap) > 0.0:
                    eff_rms = (g_cols.square().sum(dim=1, keepdim=True) * inv_i).sqrt()
                    cur_step_rms = float(lr) * eff_rms
                    max_step_rms = float(sc_cap) * w_rms
                    cap_mult = torch.where(
                        cur_step_rms > max_step_rms,
                        max_step_rms / cur_step_rms.clamp_min(1e-12),
                        torch.ones_like(cur_step_rms),
                    )
                    g_cols = g_cols * cap_mult

                if weight_decay > 0.0:
                    w_tgt = w_cur + lr * g_cols - (float(lr) * float(weight_decay)) * w_cur
                else:
                    w_tgt = w_cur + lr * g_cols

                new_sub, decoded_sub, flips_w = self._sr_ulp_quantize_slice(
                    layer.weight,
                    w_sub,
                    w_tgt,
                    col_slice=True,
                    gen=self._param_rngs[layer.weight],
                )
                w_storage[:, u_toks] = new_sub
                if decoded_sub is not None:
                    layer.weight.data[:, u_toks] = decoded_sub
                total_w = int(w_storage.numel())

        if layer.bias is not None:
            grad_b = (
                precomputed_b_grad.float()
                if precomputed_b_grad is not None
                else e_l.float().mean(dim=0)
            )
            flips_b, total_b = self._update_param_stochastic_ulp(
                layer.bias,
                grad_b,
                lr=lr,
                weight_decay=0.0,
                row_rms_norm=eff_row_rms,
                rms_div=rms_div,
                ortho_mode=use_ortho,
                ns_steps=self.ns_steps,
                ortho_step_scale=ortho_step_scale,
            )
            return flips_w + flips_b, total_w + total_b
        return flips_w, total_w

    def _update_untied_embeddings(
        self,
        e_out: Tensor,
        target_oh_f: Tensor,
        *,
        lr: float,
        weight_decay: float,
        rms_div: float,
        emb_cache_map: dict[nn.Embedding, tuple[Tensor, Tensor | None]] | None = None,
        precomputed_emb_errors: dict[nn.Embedding, Tensor] | None = None,
    ) -> tuple[Tensor, int]:
        """Sparse O(U*D) Ordered-ULP updates for untied ``nn.Embedding`` layers."""
        dev = e_out.device
        total_flips: Tensor = self._get_device_tables(dev)["zero_i64"]  # type: ignore[assignment]
        total_units = 0
        ec_map = self._emb_cache if emb_cache_map is None else emb_cache_map
        pre_map = self._precomputed_emb_errors if precomputed_emb_errors is None else precomputed_emb_errors
        if not ec_map:
            return total_flips, total_units

        dt = self._model_compute_dtype()
        e_out_hid = (
            e_out * (1.0 / math.sqrt(max(float(e_out.shape[-1]), 1.0)))
            if self.error_mode == "mse"
            else e_out
        )
        res_fn = (
            (lambda lf, tf: ((tf - lf) / self.tau).clamp(-2.5, 2.5))
            if self.error_mode == "mse"
            else self._class_residual_from_logits
        )
        use_ndfa = self._ndfa_bank is not None and self.act_cache_mode != "bit1"
        b_tgt = (
            int(self._last_target_idx.shape[0])
            if (target_oh_f.shape[0] == 0 and self._last_target_idx is not None)
            else int(target_oh_f.shape[0])
        )

        for emb in self._untied_embeddings:
            cached_emb = ec_map.get(emb)
            if cached_emb is None:
                continue
            tok_ids, pa = cached_emb
            n_toks = int(tok_ids.shape[0])
            if n_toks == 0:
                continue
            d_emb = int(emb.embedding_dim)
            slot_idx = self._emb_to_slot[emb]

            e_emb: Tensor
            pre_e = pre_map.get(emb)
            if pre_e is not None and int(pre_e.shape[0]) == n_toks:
                e_emb = pre_e.to(dt)
            elif use_ndfa and pa is not None:
                assert self._ndfa_bank is not None
                _, sc_pa_t = self._x_scale_arg(pa)
                if sc_pa_t is not None:
                    h_k = (pa.float() * sc_pa_t.to(device=pa.device, dtype=torch.float32)).to(dt)
                else:
                    sc_pa = float(getattr(pa, "_ap_scale", 1.0))
                    h_k = pa.to(dt) * sc_pa if sc_pa != 1.0 else pa.to(dt)
                h_in = (
                    h_k.view(b_tgt, n_toks // b_tgt, d_emb)
                    if (n_toks != b_tgt and b_tgt > 0 and n_toks % b_tgt == 0)
                    else h_k
                )
                e_emb = self._ndfa_bank.project_and_update(
                    slot_idx,
                    h_in,
                    e_out_hid,
                    target_oh_f,
                    residual_fn=res_fn,
                    error_mode=self.error_mode,
                    lr=lr,
                    weight_decay=weight_decay,
                    step_counter=self._step_counter,
                    dt=dt,
                    target_idx=self._last_target_idx if target_oh_f.shape[0] == 0 else None,
                ).reshape(n_toks, d_emb)
                self._ndfa_bank.flush_shared_updates(
                    lr=lr, weight_decay=weight_decay, step_counter=self._step_counter
                )
            else:
                b_rows = int(e_out_hid.shape[0])
                if n_toks == b_rows:
                    src_e = e_out_hid
                elif n_toks > b_rows and b_rows > 0 and n_toks % b_rows == 0:
                    src_e = e_out_hid.repeat_interleave(n_toks // b_rows, dim=0)
                elif b_rows > n_toks and n_toks > 0 and b_rows % n_toks == 0:
                    src_e = e_out_hid.view(n_toks, b_rows // n_toks, -1).mean(dim=1)
                else:
                    src_e = e_out_hid[:n_toks]
                seed_e = (self.seed + 1009 * slot_idx + 17) & 0x7FFFFFFF
                v_out = int(src_e.shape[-1])
                if (
                    src_e.device.type == "mps"
                    and is_metal_available()
                    and self.use_metal_kernel
                    and self.feedback_mode in ("local_jacobian", "dfa_sign", "drtp_sign")
                ):
                    e_emb = metal_stateless_dfa_gate(
                        src_e,
                        torch.empty(0, device=src_e.device, dtype=torch.bool),
                        out_features=d_emb,
                        seed_layer=seed_e,
                        gate_mode="none",
                        leaky_slope=self.leaky_slope,
                    ).to(dt)
                elif v_out <= 4096:
                    p_mat = self._stateless_rademacher(
                        v_out,
                        d_emb,
                        seed_e,
                        src_e.device,
                        dt,
                        1.0 / math.sqrt(max(float(d_emb), 1.0)),
                    )
                    e_emb = src_e.to(dt) @ p_mat
                else:
                    e_emb = _project_vocab_to_subspace(src_e, d_emb, seed_e, dt)

            u_toks, inv = torch.unique(tok_ids.long(), return_inverse=True)
            g_u = torch.zeros((int(u_toks.numel()), d_emb), device=dev, dtype=torch.float32)
            g_u.index_add_(0, inv, e_emb.float())
            g_rows = g_u * (1.0 / max(float(n_toks), 1.0))

            emb_st = self.state[emb.weight]
            emb_storage: Tensor = emb_st["storage"]
            scale = float(emb_st["scale"])
            rs_e = emb_st.get("row_shift")
            sc_cap_e = self._current_step_cap()
            apply_row_step_cap = self._should_apply_row_step_cap()
            v_emb = int(emb.num_embeddings)

            if emb_st.get("adam_dense"):
                emb_st["adam_step"] = int(emb_st.get("adam_step", 0)) + 1
                t_emb_ad = int(emb_st["adam_step"])
                adam_m_e: Tensor = emb_st["adam_m"]
                adam_v_e: Tensor = emb_st["adam_v"]
                resolved_emb_kb = resolve_kernel_backend(self.kernel_backend, dev)
                used_fused_dense = False
                if (
                    resolved_emb_kb in ("metal", "triton", "cuda")
                    and emb_storage.element_size() in (1, 2)
                    and adam_m_e.dtype in (torch.bfloat16, torch.float32)
                ):
                    seed_emb = self._sr_step_seed(slot_idx)
                    used_fused_dense = fused_adamw_dense_rows(
                        emb_storage,
                        u_toks,
                        g_rows,
                        adam_m_e,
                        adam_v_e,
                        adam_step=t_emb_ad,
                        lr=float(lr),
                        weight_decay=float(weight_decay),
                        w_scale=scale,
                        w_lim=float(emb_st["lim"]),
                        w_ord_lims=(int(emb_st["ord_min"]), int(emb_st["ord_max"])),
                        seed_step=seed_emb,
                        adam_eps=float(self.apollo_eps),
                        w_row_shift=rs_e,
                        step_cap=(sc_cap_e if apply_row_step_cap else None),
                        w_rms_scaling=self.w_rms_scaling,
                        adam_moment_sr=self._apollo_moment_sr,
                        backend=self.kernel_backend,
                    )
                    if used_fused_dense and not emb_st["in_place"]:
                        decoded_e = emb_storage.to(torch.float32) * scale if scale != 1.0 else emb_storage.to(torch.float32)
                        if rs_e is not None:
                            decoded_e = decoded_e * torch.exp2(rs_e.float()).unsqueeze(1)
                        emb.weight.data.copy_(decoded_e.to(emb.weight.dtype))
                if not used_fused_dense:
                    chunk_v = min(8192, max(64, v_emb))
                    seed_emb_py = self._sr_step_seed(slot_idx)
                    for r0 in range(0, v_emb, chunk_v):
                        r1 = min(v_emb, r0 + chunk_v)
                        oc_v = r1 - r0
                        g_c_asc = torch.zeros((oc_v, d_emb), device=dev, dtype=torch.float32)
                        mask_v = (u_toks >= r0) & (u_toks < r1)
                        if bool(mask_v.any().item()):
                            g_c_asc[u_toks[mask_v] - r0] = g_rows[mask_v].float()
                        w_sub_c = emb_storage[r0:r1]
                        if rs_e is not None:
                            w_cur_c = w_sub_c.to(torch.float32) * (scale * torch.exp2(rs_e[r0:r1].float())).unsqueeze(1)
                        elif scale != 1.0:
                            w_cur_c = w_sub_c.to(torch.float32) * scale
                        else:
                            w_cur_c = w_sub_c.to(torch.float32)
                        delta_c = apollo_regular_adamw_update(
                            -g_c_asc,
                            adam_m_e[r0:r1],
                            adam_v_e[r0:r1],
                            step_one_idx=t_emb_ad,
                            lr=float(lr),
                            weight_decay=float(weight_decay),
                            w_cur=w_cur_c,
                            eps=float(self.apollo_eps),
                            apply_wd=True,
                            m_sign=-1.0,
                            dry_run=False,
                            moment_sr=self._apollo_moment_sr,
                            sr_seed=(seed_emb_py + r0 * 2654435761) & 0x7FFFFFFF,
                        )
                        row_idx_c = torch.arange(r0, r1, device=dev, dtype=torch.long)
                        new_c, dec_c, fl_c = self._sr_ulp_quantize_slice(
                            emb.weight,
                            w_sub_c,
                            w_cur_c + delta_c,
                            col_slice=False,
                            gen=self._param_rngs[emb.weight],
                            row_indices=row_idx_c,
                        )
                        emb_storage[r0:r1] = new_c
                        if dec_c is not None:
                            emb.weight.data[r0:r1] = dec_c
                        total_flips = total_flips + fl_c
                total_units += int(emb_storage.numel())
                continue

            if emb_st.get("ap_canonical"):
                emb_st["ap_step"] = int(emb_st.get("ap_step", 0)) + 1
                step_zero_e = int(emb_st["ap_step"]) - 1
                rk_e = int(self.apollo_rank)
                ap_right_e = bool(emb_st["ap_right"])
                norm_dim_e = int(emb_st["ap_norm_dim"])
                ch_ax_e = int(emb_st["ap_ch_axis"])
                seed_ep_e = apollo_epoch_seed(int(emb_st["ap_seed"]), step_zero_e, self.apollo_update_proj_gap)
                if ap_right_e:
                    p_d = apollo_gaussian_proj(d_emb, rk_e, seed_ep_e, dev, torch.float32, rk_e)
                    r_t_e = torch.zeros((v_emb, rk_e), device=dev, dtype=torch.float32)
                    r_t_e[u_toks] = -(g_rows.float() @ p_d)
                    del p_d
                else:
                    p_v = apollo_gaussian_proj(v_emb, rk_e, seed_ep_e, dev, torch.float32, rk_e)
                    r_t_e = -(p_v[u_toks].T @ g_rows.float())
                    del p_v
                s_raw_e, bias_mult_e = apollo_lowrank_scale_from_projected(
                    r_t_e,
                    emb_st["ap_m"],
                    emb_st["ap_v"],
                    step_one_idx=step_zero_e + 1,
                    eps=float(self.apollo_eps),
                    scale_type=self.apollo_scale_type,
                    norm_dim=norm_dim_e,
                    correct_bias=True,
                    dry_run=False,
                    moment_sr=self._apollo_moment_sr,
                    sr_seed=self._sr_step_seed(slot_idx),
                )
                sqrt_sc_e = math.sqrt(max(float(self.apollo_scale), 0.0)) if float(self.apollo_scale) != 1.0 else 1.0
                if s_raw_e.numel() == 1:
                    sg_act_e = (-g_rows.float()) * s_raw_e.reshape(1, 1)
                elif ch_ax_e == 0:
                    sg_act_e = (-g_rows.float()) * s_raw_e[u_toks].unsqueeze(1)
                else:
                    sg_act_e = (-g_rows.float()) * s_raw_e.unsqueeze(0)
                if self.apollo_scale_front and sqrt_sc_e != 1.0:
                    sg_act_e = sg_act_e * sqrt_sc_e
                if not self.apollo_disable_nl:
                    lim_e = apollo_apply_fira_nl(
                        torch.linalg.vector_norm(sg_act_e),
                        emb_st["ap_nl_prev"],
                        nl_gamma=self.apollo_nl_gamma,
                        disable_nl=False,
                        dry_run=False,
                    )
                    sg_act_e = sg_act_e / lim_e
                if (not self.apollo_scale_front) and sqrt_sc_e != 1.0:
                    sg_act_e = sg_act_e * sqrt_sc_e
                delta_act_e = -(float(lr) * bias_mult_e) * sg_act_e
                chunk_v = min(8192, max(64, v_emb))
                for r0 in range(0, v_emb, chunk_v):
                    r1 = min(v_emb, r0 + chunk_v)
                    w_sub_c = emb_storage[r0:r1]
                    if rs_e is not None:
                        w_cur_c = w_sub_c.to(torch.float32) * (scale * torch.exp2(rs_e[r0:r1].float())).unsqueeze(1)
                    elif scale != 1.0:
                        w_cur_c = w_sub_c.to(torch.float32) * scale
                    else:
                        w_cur_c = w_sub_c.to(torch.float32)
                    w_tgt_c = w_cur_c * (1.0 - float(lr) * float(weight_decay)) if weight_decay > 0.0 else w_cur_c.clone()
                    mask_v = (u_toks >= r0) & (u_toks < r1)
                    if bool(mask_v.any().item()):
                        w_tgt_c[u_toks[mask_v] - r0] += delta_act_e[mask_v]
                    row_idx_c = torch.arange(r0, r1, device=dev, dtype=torch.long)
                    new_c, dec_c, fl_c = self._sr_ulp_quantize_slice(
                        emb.weight,
                        w_sub_c,
                        w_tgt_c,
                        col_slice=False,
                        gen=self._param_rngs[emb.weight],
                        row_indices=row_idx_c,
                    )
                    emb_storage[r0:r1] = new_c
                    if dec_c is not None:
                        emb.weight.data[r0:r1] = dec_c
                    total_flips = total_flips + fl_c
                total_units += int(emb_storage.numel())
                continue

            w_sub = emb_storage[u_toks]
            if rs_e is not None:
                w_cur = w_sub.to(torch.float32) * (scale * torch.exp2(rs_e[u_toks].float())).unsqueeze(1)
            elif scale != 1.0:
                w_cur = w_sub.to(torch.float32) * scale
            else:
                w_cur = w_sub.to(torch.float32)

            w_rms_lo, w_rms_hi = self._w_rms_bounds(int(d_emb))
            w_rms = (
                w_cur.square()
                .mean(dim=1, keepdim=True)
                .sqrt()
                .clamp(w_rms_lo, w_rms_hi)
            )
            if self._is_sketch_trust_mode and "ap_v" in emb_st:
                emb_st["ap_step"] = int(emb_st.get("ap_step", 0)) + 1
                t_e = int(emb_st["ap_step"])
                rk_e = int(self.apollo_rank)
                is_mini_e = bool(emb_st.get("ap_mini", False))
                is_vocab_e = bool(emb_st.get("ap_is_vocab", False))
                seed_e_ap = (
                    (int(emb_st["ap_seed"]) + t_e * 1000003) & 0x7FFFFFFF
                    if is_mini_e
                    else int(emb_st["ap_seed"])
                )
                if is_vocab_e:
                    p_d = self._stateless_apollo_proj(
                        int(d_emb),
                        rk_e,
                        seed_e_ap,
                        dev,
                        torch.float32,
                        1.0 / math.sqrt(float(rk_e)),
                    )
                    g_sub_e = (g_rows.float() @ p_d).T
                    del p_d
                    s_tok_1d = self._apply_apollo_scale_rules(
                        g_sub_e,
                        emb_st,
                        rk=rk_e,
                        d_proj=int(emb_st.get("ap_d_proj", d_emb)),
                        total_elems=max(int(u_toks.numel()) * int(d_emb), 1),
                        lr=float(lr),
                        is_vocab=True,
                        is_mini=is_mini_e,
                        vocab_active_slice=u_toks,
                    )
                    u_rows_e = g_rows.float() * s_tok_1d.unsqueeze(1)
                else:
                    p_v = self._stateless_apollo_proj(
                        int(emb.num_embeddings),
                        rk_e,
                        seed_e_ap,
                        dev,
                        torch.float32,
                        1.0 / math.sqrt(float(rk_e)),
                    )
                    g_sub_e = p_v[u_toks].T @ g_rows.float()
                    del p_v
                    s_col_1d = self._apply_apollo_scale_rules(
                        g_sub_e,
                        emb_st,
                        rk=rk_e,
                        d_proj=max(int(u_toks.numel()), 1),
                        total_elems=max(int(u_toks.numel()) * int(d_emb), 1),
                        lr=float(lr),
                        is_vocab=False,
                        is_mini=is_mini_e,
                    )
                    u_rows_e = g_rows.float() * s_col_1d.unsqueeze(0)
            elif self.channel_adapt_mode == "adamw" and "adam_m" in emb_st:
                tr_u = emb_st["adam_t_row"][u_toks] + 1
                emb_st["adam_t_row"][u_toks] = tr_u
                b1_a, b2_a, eps_a = 0.9, 0.999, 1e-5
                m_sub_f = emb_st["adam_m"][u_toks].float().mul_(b1_a).add_(g_rows, alpha=1.0 - b1_a)
                v_sub_f = emb_st["adam_v"][u_toks].float().mul_(b2_a).addcmul_(g_rows, g_rows, value=1.0 - b2_a)
                emb_st["adam_m"][u_toks] = m_sub_f.to(torch.bfloat16)
                emb_st["adam_v"][u_toks] = v_sub_f.to(torch.bfloat16)
                tf_col = tr_u.float().unsqueeze(1)
                mh_a = m_sub_f / (1.0 - torch.pow(b1_a, tf_col))
                vh_a = v_sub_f / (1.0 - torch.pow(b2_a, tf_col))
                u_rows_e = mh_a / (vh_a.sqrt() + eps_a)
            else:
                row_rms = g_rows.square().mean(dim=1, keepdim=True).sqrt()
                target_r = w_rms / float(rms_div)
                floor_r = target_r * (1.0 / 5.5)
                gain = target_r * torch.rsqrt(row_rms.square() + (floor_r * floor_r) + 1e-12)
                u_rows_e = g_rows * gain

            if apply_row_step_cap and sc_cap_e is not None and float(sc_cap_e) > 0.0:
                u_rms_e = u_rows_e.square().mean(dim=1, keepdim=True).sqrt()
                cur_step_e = float(lr) * u_rms_e
                max_step_e = float(sc_cap_e) * w_rms
                cap_mult_e = torch.where(
                    cur_step_e > max_step_e,
                    max_step_e / cur_step_e.clamp_min(1e-12),
                    torch.ones_like(cur_step_e),
                )
                u_rows_e = u_rows_e * cap_mult_e

            w_tgt = w_cur + float(lr) * u_rows_e - (
                (float(lr) * float(weight_decay)) * w_cur if weight_decay > 0.0 else 0.0
            )

            new_sub, decoded_sub, flips_e = self._sr_ulp_quantize_slice(
                emb.weight,
                w_sub,
                w_tgt,
                col_slice=False,
                gen=self._param_rngs[emb.weight],
                row_indices=u_toks,
            )
            emb_storage[u_toks] = new_sub
            if decoded_sub is not None:
                emb.weight.data[u_toks] = decoded_sub
            total_flips = total_flips + flips_e
            total_units += int(emb_storage.numel())

        return total_flips, total_units

    def _update_layer_stochastic_ulp(
        self,
        idx: int,
        e_out: Tensor,
        target_oh_f: Tensor,
        lr: float,
        weight_decay: float,
        *,
        precomputed_e_l: Tensor | None = None,
        precomputed_b_grad: Tensor | None = None,
        row_rms_norm: bool = False,
        rms_div: float = 3.0,
        ortho_step_scale: float = 1.0,
        cache_entry: tuple[Tensor, Tensor] | None = None,
        seq_cache_entries: list[tuple[Tensor, Tensor]] | None = None,
    ) -> tuple[Tensor, int]:
        layer = self.layers[idx]
        if cache_entry is not None:
            x_cached, gate_cached = cache_entry
        else:
            if layer not in self._cache:
                raise RuntimeError(
                    f"Layer {self._layer_names[idx]} missing from forward cache; "
                    "ensure model.train() and run forward before optimizer.step()."
                )
            x_cached, gate_cached = self._cache[layer]
        seq_steps = (
            seq_cache_entries
            if seq_cache_entries is not None
            else self._recurrent_seq_cache.get(layer)
        )
        if (
            self.recurrent_mode == "concat"
            and seq_steps is not None
            and len(seq_steps) > 1
        ):
            # Stack in batch-major (B, T, D) -> (B*T, D) order to match (B, T, V) logits
            x_stack = torch.stack(
                [self._decode_x_cached(s[0], torch.float16) for s in seq_steps],
                dim=1,
            )
            x_flat = x_stack.reshape(-1, x_stack.shape[-1])
            x_cached = self._compress_activation(x_flat, layer_idx=idx)
            if seq_steps[0][1].numel() > 0:
                g_first = seq_steps[0][1]
                if g_first.dtype == torch.uint32:
                    g_unp = [
                        metal_unpack_activations_bit1(s[1], layer.out_features, torch.float16) > 0.5
                        for s in seq_steps
                    ]
                    g_stack = torch.stack(g_unp, dim=1)
                    gate_cached = self._pack_gate_if_needed(g_stack.reshape(-1, g_stack.shape[-1]))
                else:
                    g_stack = torch.stack([s[1] for s in seq_steps], dim=1)
                    gate_cached = g_stack.reshape(-1, g_stack.shape[-1])
        w_st = self.state[layer.weight]
        w_row_shift = w_st.get("row_shift")
        w_eff_dt = w_st.get("float_dtype", self.float_dtype)
        b_st = self.state[layer.bias] if layer.bias is not None else None
        resolved_backend = resolve_kernel_backend(self.kernel_backend, layer.weight.device)
        can_use_fused = (
            (resolved_backend == "metal" and w_eff_dt in (torch.float16, _FLOAT8_E4M3FN, torch.float32))
            or (resolved_backend in ("triton", "cuda") and w_eff_dt in (torch.float16, _FLOAT8_E4M3FN))
        )

        gemm_dtype = (
            layer.weight.dtype
            if layer.weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
            else torch.float16
        )
        is_token_sparse = bool(getattr(x_cached, "_ap_is_token_ids", False))
        x_scale, x_scale_t = self._x_scale_arg(x_cached)

        if precomputed_e_l is not None:
            e_l = precomputed_e_l if can_use_fused else precomputed_e_l.float()
        else:
            n_rows = int(x_cached.shape[0])
            b_rows = int(e_out.shape[0])
            if n_rows != b_rows:
                if n_rows > b_rows and n_rows % b_rows == 0:
                    rep = n_rows // b_rows
                    if is_token_sparse:
                        e_out = e_out.repeat_interleave(rep, dim=0)
                        if target_oh_f.shape[0] == b_rows:
                            target_oh_f = target_oh_f.repeat_interleave(rep, dim=0)
                    elif self.act_cache_mode == "bit1":
                        x_unpacked = metal_unpack_activations_bit1(
                            x_cached, layer.in_features, gemm_dtype
                        )
                        x_pooled = x_unpacked.view(b_rows, rep, -1).mean(dim=1)
                        x_cached = metal_pack_activations_bit1(
                            x_pooled, thresh=self.x_thresh
                        )
                    else:
                        x_pooled = (
                            self._decode_x_cached(x_cached, gemm_dtype)
                            .view(b_rows, rep, -1)
                            .mean(dim=1)
                        )
                        x_cached = self._compress_activation(x_pooled, layer_idx=idx)
                        x_scale, x_scale_t = self._x_scale_arg(x_cached)
                    if gate_cached.numel() > 0:
                        if gate_cached.dtype == torch.uint32:
                            is_b2_u = int(getattr(gate_cached, "_ap_gate_bits", 0)) == 2 or self.gate_mode in (
                                "gelu",
                                "silu",
                            )
                            g_raw_u = (
                                metal_unpack_activations_bit2(
                                    gate_cached,
                                    layer.out_features,
                                    gate_mode=self.gate_mode,
                                    dtype=torch.float32,
                                )
                                if is_b2_u
                                else metal_unpack_activations_bit1(
                                    gate_cached, layer.out_features, torch.float32
                                )
                            )
                            g_unp = g_raw_u.view(b_rows, rep, -1).mean(dim=1) >= 0.5
                            gate_cached = self._pack_gate_if_needed(g_unp)
                        else:
                            gate_cached = (
                                gate_cached.view(b_rows, rep, -1)
                                .to(torch.float32)
                                .mean(dim=1)
                                >= 0.5
                            )
                elif b_rows > n_rows and b_rows % n_rows == 0:
                    rep = b_rows // n_rows
                    e_out = e_out.view(n_rows, rep, -1).mean(dim=1)
                    if target_oh_f.shape[0] == b_rows:
                        target_oh_f = target_oh_f.view(n_rows, rep, -1).mean(dim=1)

            e_out_hidden = (
                e_out * (1.0 / math.sqrt(max(float(e_out.shape[-1]), 1.0)))
                if self.error_mode == "mse"
                else e_out
            )

            if idx == len(self.layers) - 1:
                e_l = e_out.float()
            elif (
                (self.stateless_feedback or self.feedback_mode == "dfa_sign")
                and self.stateless_feedback
                and self.feedback_mode == "dfa_sign"
                and self.sdfa_subspace_dim is not None
                and int(e_out_hidden.shape[1]) > max(2048, 2 * int(self.sdfa_subspace_dim))
            ):
                if self._step_sdfa_sub_cache is None or int(self._step_sdfa_sub_cache.shape[0]) != int(e_out_hidden.shape[0]):
                    e_sub = self._project_sdfa_subspace(e_out_hidden, gemm_dtype)
                else:
                    e_sub = self._step_sdfa_sub_cache.to(gemm_dtype)
                p_sub = _stateless_rademacher_batched(
                    torch.tensor(
                        [(self.seed + 1009 * idx + 17) & 0x7FFFFFFF],
                        device=e_out.device,
                        dtype=torch.int32,
                    ),
                    int(e_sub.shape[1]),
                    int(layer.out_features),
                    e_out.device,
                    gemm_dtype,
                    1.0 / math.sqrt(max(float(layer.out_features), 1.0)),
                )[0]
                e_l = self._apply_gate(e_sub @ p_sub, gate_cached, torch.float32)
            elif (
                (self.stateless_feedback or self.feedback_mode == "local_jacobian")
                and self.use_metal_kernel
                and self.feedback_mode in ("local_jacobian", "dfa_sign", "drtp_sign")
                and layer.weight.device.type == "mps"
                and is_metal_available()
            ):
                src_err = (
                    (target_oh_f - (1.0 / float(target_oh_f.shape[-1]))) * 0.15
                    if self.feedback_mode == "drtp_sign"
                    else e_out_hidden
                )
                e_l = metal_stateless_dfa_gate(
                    src_err,
                    gate_cached,
                    out_features=layer.out_features,
                    seed_layer=self.seed + 1009 * idx + 17,
                    gate_mode=self.gate_mode,
                    leaky_slope=self.leaky_slope,
                    gate_bits=int(getattr(gate_cached, "_ap_gate_bits", 0)) or None,
                ).float()
            else:
                if self.feedback_mode == "routed":
                    group_idx = self._get_routing_table(idx, e_out.device, torch.long)
                    e_l = e_out_hidden[:, group_idx].float()
                elif self.feedback_mode == "drtp_sign":
                    B_l = self._get_routing_table(idx, e_out.device, gemm_dtype)
                    num_classes = target_oh_f.shape[-1]
                    centered_y = (target_oh_f - (1.0 / float(num_classes))).to(gemm_dtype)
                    e_l = ((centered_y @ B_l) * 0.15).float()
                else:
                    B_l = self._get_routing_table(idx, e_out.device, gemm_dtype)
                    e_l = (e_out_hidden.to(gemm_dtype) @ B_l).float()

                e_l = self._apply_gate(e_l, gate_cached, torch.float32)

        use_ortho = self._layer_use_ortho(layer)
        eff_row_rms = row_rms_norm or (
            self.ortho_mode and self.act_cache_mode != "bit1" and not use_ortho
        )
        ch_scale_vec: Tensor | None = None
        ch_scale_axis = 0
        adam_m_t: Tensor | None = None
        adam_v_t: Tensor | None = None
        adam_step_cur = 0
        adam_is_canonical = False
        apollo_nl_prev_arg: Tensor | None = None
        apollo_post_mult = 1.0
        wd_fused = weight_decay
        wd_py = weight_decay
        preprepared_fp16_ap: tuple[Tensor, Tensor, Tensor] | None = None
        precomputed_g_sum_ap: Tensor | None = None

        if (
            self.channel_adapt_mode != "none"
            and (not is_token_sparse)
            and (not use_ortho)
            and self.act_cache_mode != "bit1"
        ):
            o_d, i_d = int(layer.out_features), int(layer.in_features)
            n_b = max(float(e_l.shape[0]), 1.0)
            if self.channel_adapt_mode == "col_rms_zero":
                x_tmp = self._decode_x_cached(x_cached, torch.float32)
                c_rms = x_tmp.square().mean(dim=0, keepdim=True).sqrt().clamp_min(1e-4)
                c_gain = (c_rms.mean() / c_rms).sqrt().clamp(0.33, 3.0)
                x_cached = (x_tmp * c_gain).to(gemm_dtype).contiguous()
                x_scale = 1.0
                x_scale_t = None
                del x_tmp
            elif self.channel_adapt_mode == "row_rms_ema":
                w_storage_cur: Tensor = w_st["storage"]
                sc_cur = float(w_st["scale"])
                e_h_s, x_h_s, inv_pre_sc_t = _prepare_fp16_gemm_inputs_dev(
                    e_l, x_cached, int(e_l.shape[0]), x_scale_t if x_scale_t is not None else x_scale
                )
                preprepared_fp16_ap = (e_h_s, x_h_s, inv_pre_sc_t)
                inv_b_pre_t = inv_pre_sc_t / n_b
                chunk_o = (
                    o_d
                    if o_d * i_d <= _FP16_GEMM_CHUNK_ELEMS
                    else max(64, ((_FP16_GEMM_CHUNK_ELEMS // max(i_d, 1)) // 64) * 64 or 64)
                )
                g_r2 = torch.empty((o_d, 1), device=w_storage_cur.device, dtype=torch.float32)
                w_rms_all = torch.empty((o_d, 1), device=w_storage_cur.device, dtype=torch.float32)
                lo_w, hi_w = self._w_rms_bounds(i_d)
                for r0 in range(0, o_d, chunk_o):
                    r1 = min(o_d, r0 + chunk_o)
                    gc = torch.matmul(e_h_s[:, r0:r1].T, x_h_s)
                    g_r2[r0:r1] = (gc.float() * inv_b_pre_t).square().mean(dim=1, keepdim=True)
                    if r0 == 0 and r1 == o_d:
                        precomputed_g_sum_ap = gc.contiguous()
                    wc = w_storage_cur[r0:r1].float() * sc_cur
                    if w_row_shift is not None:
                        wc = wc * torch.exp2(w_row_shift[r0:r1].float()).unsqueeze(1)
                    w_rms_all[r0:r1] = wc.square().mean(dim=1, keepdim=True).sqrt().clamp(lo_w, hi_w)
                    del gc, wc
                w_st["ema_step"] = int(w_st.get("ema_step", 0)) + 1
                t_ema = int(w_st["ema_step"])
                b2_ema = 0.95
                ema_v: Tensor = w_st["ema_v"]
                ema_v.mul_(b2_ema).add_(g_r2, alpha=1.0 - b2_ema)
                vh_ema = ema_v / (1.0 - b2_ema ** t_ema)
                tgt_r = w_rms_all / float(rms_div)
                fl_r = tgt_r * (1.0 / 5.5)
                ch_scale_vec = (tgt_r * torch.rsqrt(vh_ema + fl_r.square() + 1e-12)).reshape(-1)
                ch_scale_axis = 0
                eff_row_rms = False
                wd_fused = float(weight_decay)
                wd_py = float(weight_decay)
            elif self._is_canonical_apollo_mode:
                if w_st.get("ap_canonical"):
                    step_zero_idx = int(w_st.get("ap_step", 0))
                    w_st["ap_step"] = step_zero_idx + 1
                    rk_ap = int(self.apollo_rank)
                    ap_right = bool(w_st["ap_right"])
                    norm_dim = int(w_st["ap_norm_dim"])
                    ch_scale_axis = int(w_st["ap_ch_axis"])
                    seed_ep = apollo_epoch_seed(
                        int(w_st["ap_seed"]), step_zero_idx, self.apollo_update_proj_gap
                    )
                    if (
                        can_use_fused
                        and (w_eff_dt != torch.float32)
                        and getattr(x_cached, "_ap_row_shift", None) is None
                    ):
                        e_h_ap, x_h_ap, inv_b_ap_t = _prepare_fp16_gemm_inputs_dev(
                            e_l,
                            x_cached,
                            int(e_l.shape[0]),
                            x_scale_t if x_scale_t is not None else x_scale,
                        )
                        preprepared_fp16_ap = (e_h_ap, x_h_ap, inv_b_ap_t)
                        inv_b_val = inv_b_ap_t.reshape(())
                        p_f = apollo_gaussian_proj(
                            i_d if ap_right else o_d,
                            rk_ap,
                            seed_ep,
                            x_h_ap.device,
                            torch.float32,
                            rk_ap,
                        )
                        g_sub_cuda = (
                            cuda_apollo_lowrank_project(
                                e_h_ap, x_h_ap, p_f, inv_b_val, right_proj=ap_right
                            )
                            if x_h_ap.device.type == "cuda"
                            else None
                        )
                        if g_sub_cuda is not None:
                            g_sub_asc = g_sub_cuda
                        elif ap_right:
                            x_proj_f = torch.matmul(x_h_ap.float(), p_f)
                            if o_d <= 8192:
                                g_sub_asc = torch.matmul(e_h_ap.float().T, x_proj_f) * inv_b_val
                            else:
                                g_sub_asc = torch.empty((o_d, rk_ap), device=x_h_ap.device, dtype=torch.float32)
                                for r0_ap in range(0, o_d, 8192):
                                    r1_ap = min(o_d, r0_ap + 8192)
                                    g_sub_asc[r0_ap:r1_ap] = torch.matmul(
                                        e_h_ap[:, r0_ap:r1_ap].float().T, x_proj_f
                                    ) * inv_b_val
                            del x_proj_f
                        else:
                            if o_d <= 8192:
                                e_proj_f = torch.matmul(e_h_ap.float(), p_f)
                            else:
                                e_proj_f = torch.zeros(
                                    (int(e_h_ap.shape[0]), rk_ap), device=e_h_ap.device, dtype=torch.float32
                                )
                                for r0_ap in range(0, o_d, 8192):
                                    r1_ap = min(o_d, r0_ap + 8192)
                                    e_proj_f.add_(torch.matmul(e_h_ap[:, r0_ap:r1_ap].float(), p_f[r0_ap:r1_ap]))
                            g_sub_asc = torch.matmul(e_proj_f.T, x_h_ap.float()) * inv_b_val
                            del e_proj_f
                        del p_f
                    else:
                        e_f_ap = e_l.float()
                        x_f_ap = self._decode_x_cached(x_cached, torch.float32) * (1.0 / n_b)
                        if ap_right:
                            p_f = apollo_gaussian_proj(
                                i_d, rk_ap, seed_ep, x_f_ap.device, torch.float32, rk_ap
                            )
                            g_sub_asc = e_f_ap.T @ (x_f_ap @ p_f)
                        else:
                            p_f = apollo_gaussian_proj(
                                o_d, rk_ap, seed_ep, e_f_ap.device, torch.float32, rk_ap
                            )
                            g_sub_asc = (e_f_ap @ p_f).T @ x_f_ap
                        del e_f_ap, x_f_ap, p_f
                    s_raw, bias_step_mult = apollo_lowrank_scale_from_projected(
                        -g_sub_asc,
                        w_st["ap_m"],
                        w_st["ap_v"],
                        step_one_idx=step_zero_idx + 1,
                        eps=float(self.apollo_eps),
                        scale_type=self.apollo_scale_type,
                        norm_dim=norm_dim,
                        correct_bias=True,
                        dry_run=False,
                        moment_sr=self._apollo_moment_sr,
                        sr_seed=self._sr_step_seed(idx),
                    )
                    sqrt_sc = (
                        math.sqrt(max(float(self.apollo_scale), 0.0))
                        if float(self.apollo_scale) != 1.0
                        else 1.0
                    )
                    ch_scale_vec = s_raw * (sqrt_sc if self.apollo_scale_front else 1.0)
                    apollo_post_mult = (
                        sqrt_sc if not self.apollo_scale_front else 1.0
                    ) * bias_step_mult
                    apollo_nl_prev_arg = None if self.apollo_disable_nl else w_st.get("ap_nl_prev")
                    eff_row_rms = False
                    wd_fused = float(weight_decay)
                    wd_py = float(weight_decay)
                elif w_st.get("adam_canonical"):
                    w_st["adam_step"] = int(w_st.get("adam_step", 0)) + 1
                    adam_step_cur = int(w_st["adam_step"])
                    adam_m_t = w_st["adam_m"]
                    adam_v_t = w_st["adam_v"]
                    adam_is_canonical = True
                    eff_row_rms = False
                    wd_fused = float(weight_decay)
                    wd_py = float(weight_decay)
            elif self._is_sketch_trust_mode:
                w_st["ap_step"] = int(w_st.get("ap_step", 0)) + 1
                t_ap = int(w_st["ap_step"])
                rk_ap = int(self.apollo_rank)
                is_mini_ap = bool(w_st.get("ap_mini", False))
                is_vocab_ap = bool(w_st.get("ap_vocab_rms", w_st.get("ap_is_vocab", False)))
                ap_seed_use = (
                    (int(w_st["ap_seed"]) + t_ap * 1000003) & 0x7FFFFFFF
                    if is_mini_ap
                    else int(w_st["ap_seed"])
                )
                if (
                    can_use_fused
                    and (w_eff_dt != torch.float32)
                    and getattr(x_cached, "_ap_row_shift", None) is None
                ):
                    e_h_ap, x_h_ap, inv_b_ap_t = _prepare_fp16_gemm_inputs_dev(
                        e_l,
                        x_cached,
                        int(e_l.shape[0]),
                        x_scale_t if x_scale_t is not None else x_scale,
                    )
                    preprepared_fp16_ap = (e_h_ap, x_h_ap, inv_b_ap_t)
                    inv_b_st = inv_b_ap_t.reshape(())
                    ap_left = bool(w_st["ap_left"])
                    p_f = self._stateless_apollo_proj(
                        o_d if ap_left else i_d,
                        rk_ap,
                        ap_seed_use,
                        e_h_ap.device,
                        torch.float32,
                        1.0 / math.sqrt(float(rk_ap)),
                    )
                    g_sub_cuda_st = (
                        cuda_apollo_lowrank_project(
                            e_h_ap, x_h_ap, p_f, inv_b_st, right_proj=(not ap_left)
                        )
                        if x_h_ap.device.type == "cuda"
                        else None
                    )
                    if g_sub_cuda_st is not None:
                        if ap_left:
                            g_sub = g_sub_cuda_st
                            ch_scale_axis = 1
                        else:
                            g_sub = g_sub_cuda_st.T.contiguous()
                            ch_scale_axis = 0
                    elif ap_left:
                        if o_d <= 8192:
                            e_proj_f = torch.matmul(e_h_ap.float(), p_f)
                        else:
                            e_proj_f = torch.zeros(
                                (int(e_h_ap.shape[0]), rk_ap), device=e_h_ap.device, dtype=torch.float32
                            )
                            for r0_st in range(0, o_d, 8192):
                                r1_st = min(o_d, r0_st + 8192)
                                e_proj_f.add_(torch.matmul(e_h_ap[:, r0_st:r1_st].float(), p_f[r0_st:r1_st]))
                        g_sub = torch.matmul(e_proj_f.T, x_h_ap.float()) * inv_b_st
                        del e_proj_f
                        ch_scale_axis = 1
                    else:
                        x_proj_f = torch.matmul(x_h_ap.float(), p_f)
                        if o_d <= 8192:
                            g_sub = torch.matmul(x_proj_f.T, e_h_ap.float()) * inv_b_st
                        else:
                            g_sub = torch.empty((rk_ap, o_d), device=x_h_ap.device, dtype=torch.float32)
                            for r0_st in range(0, o_d, 8192):
                                r1_st = min(o_d, r0_st + 8192)
                                g_sub[:, r0_st:r1_st] = (
                                    torch.matmul(x_proj_f.T, e_h_ap[:, r0_st:r1_st].float()) * inv_b_st
                                )
                        del x_proj_f
                        ch_scale_axis = 0
                    del p_f
                else:
                    e_f_ap = e_l.float()
                    x_f_ap = self._decode_x_cached(x_cached, torch.float32) * (1.0 / n_b)
                    if bool(w_st["ap_left"]):
                        p_f = self._stateless_apollo_proj(
                            o_d, rk_ap, ap_seed_use, e_f_ap.device, torch.float32, 1.0 / math.sqrt(float(rk_ap))
                        )
                        g_sub = (e_f_ap @ p_f).T @ x_f_ap
                        ch_scale_axis = 1
                    else:
                        p_f = self._stateless_apollo_proj(
                            i_d, rk_ap, ap_seed_use, e_f_ap.device, torch.float32, 1.0 / math.sqrt(float(rk_ap))
                        )
                        g_sub = (x_f_ap @ p_f).T @ e_f_ap
                        ch_scale_axis = 0
                    del e_f_ap, x_f_ap, p_f
                ch_scale_vec = self._apply_apollo_scale_rules(
                    g_sub,
                    w_st,
                    rk=rk_ap,
                    d_proj=int(w_st["ap_d_proj"]),
                    total_elems=max(o_d * i_d, 1),
                    lr=float(lr),
                    is_vocab=is_vocab_ap,
                    is_mini=is_mini_ap,
                )
                eff_row_rms = False
                wd_fused = float(weight_decay)
                wd_py = float(weight_decay)
            elif self.channel_adapt_mode == "adamw":
                w_st["adam_step"] = int(w_st.get("adam_step", 0)) + 1
                adam_step_cur = int(w_st["adam_step"])
                adam_m_t = w_st["adam_m"]
                adam_v_t = w_st["adam_v"]
                eff_row_rms = False
                wd_fused = float(weight_decay)
                wd_py = float(weight_decay)

        lr_eff = float(lr)
        apply_row_step_cap_lyr = self._should_apply_row_step_cap()
        sc_cap_est = self._current_step_cap() if apply_row_step_cap_lyr else None
        w_storage_est: Tensor = w_st["storage"]
        if w_storage_est.numel() > 0:
            w_rms_est = max(float(w_st.get("init_amax", 0.02)) * 0.5, float(w_st["w_max"]) * 0.25)
            w_wb_est = int(w_st.get("word_bits", self.word_bits))
            mant_step = 0.125 if w_wb_est == 8 else ((2.0 ** -10) if w_wb_est == 16 else (2.0 ** -23))
            delta_ulp = max(mant_step * w_rms_est, 1e-12)
            n_w_el = float(w_storage_est.numel())
            need_var_step = (
                self._step_counter > 5 and self.quant_noise_mode == "var_step" and w_wb_est == 8
            )
            if ch_scale_vec is not None and (not need_var_step):
                ch_m_t = ch_scale_vec.float().abs().mean()
                e_rms_src = (
                    e_l[:: max(1, int(e_l.shape[0]) // 64)]
                    if (e_l.ndim == 2 and e_l.numel() > 4_194_304)
                    else e_l
                )
                e_rms_t = e_rms_src.float().square().mean().sqrt()
                step_rms_t = (float(lr) * 0.25) * ch_m_t * e_rms_t
                if sc_cap_est is not None and sc_cap_est > 0.0:
                    step_rms_t = step_rms_t.clamp_max(float(sc_cap_est) * w_rms_est)
                p_sr_t = (step_rms_t / delta_ulp).clamp_max(1.0)
                var_elem_t = torch.where(
                    p_sr_t < 1.0,
                    step_rms_t * delta_ulp * (1.0 - p_sr_t),
                    torch.full_like(p_sr_t, (delta_ulp * delta_ulp) / 6.0),
                )
                rvar_add = var_elem_t * n_w_el
                usq_add = (step_rms_t * step_rms_t) * n_w_el
                if self._round_var_acc_t is None:
                    self._round_var_acc_t = rvar_add
                    self._upd_sq_acc_t = usq_add
                else:
                    self._round_var_acc_t = self._round_var_acc_t + rvar_add
                    assert self._upd_sq_acc_t is not None
                    self._upd_sq_acc_t = self._upd_sq_acc_t + usq_add
                self._ulp_sq_accum += n_w_el * (delta_ulp * delta_ulp)
            else:
                if ch_scale_vec is not None:
                    ch_m = float(ch_scale_vec.float().abs().mean().item())
                    step_rms_base = float(lr) * ch_m * float(e_l.float().square().mean().sqrt().item()) * 0.25
                elif adam_m_t is not None:
                    step_rms_base = float(lr) * 0.6
                else:
                    step_rms_base = float(lr) * (w_rms_est / max(float(rms_div), 1.0)) * 0.5
                if sc_cap_est is not None and sc_cap_est > 0.0:
                    step_rms_base = min(step_rms_base, float(sc_cap_est) * w_rms_est)

                if need_var_step:
                    r_dq = step_rms_base / delta_ulp
                    if 0.0 < r_dq < 0.025:
                        lr_eff = float(lr) * min(1.15, (0.025 / max(r_dq, 1e-3)) ** 0.25)

                step_rms = step_rms_base * (lr_eff / max(float(lr), 1e-30))
                if sc_cap_est is not None and sc_cap_est > 0.0:
                    step_rms = min(step_rms, float(sc_cap_est) * w_rms_est)
                p_sr = min(1.0, step_rms / delta_ulp)
                var_elem = (
                    step_rms * delta_ulp * (1.0 - p_sr)
                    if p_sr < 1.0
                    else (delta_ulp * delta_ulp) / 6.0
                )
                self.last_rounding_variance += n_w_el * var_elem
                self.last_update_sq_norm += n_w_el * (step_rms * step_rms)
                self._ulp_sq_accum += n_w_el * (delta_ulp * delta_ulp)

        if is_token_sparse:
            return self._update_sparse_token_cols(
                layer,
                x_cached,
                e_l.to(gemm_dtype),
                lr=lr_eff,
                weight_decay=weight_decay,
                eff_row_rms=eff_row_rms,
                rms_div=rms_div,
                use_ortho=use_ortho,
                ortho_step_scale=ortho_step_scale,
                precomputed_b_grad=precomputed_b_grad,
            )
        has_b_1d_adam = (b_st is not None) and ("b_adam_m" in b_st)
        if can_use_fused:
            w_storage: Tensor = w_st["storage"]
            b_storage: Tensor | None = b_st["storage"] if b_st is not None else None
            b_storage_pass: Tensor | None = None if has_b_1d_adam else b_storage
            seed_step = self._sr_step_seed(idx)
            dispatched = fused_sr_ulp_update_layer(
                w_storage,
                b_storage_pass,
                e_l,
                x_cached,
                lr=lr_eff,
                weight_decay=wd_fused,
                w_scale=float(w_st["scale"]),
                b_scale=float(b_st["scale"]) if b_st is not None else 1.0,
                w_lim=float(w_st["lim"]),
                b_lim=float(b_st["lim"]) if b_st is not None else 1.0,
                w_ord_lims=(int(w_st["ord_min"]), int(w_st["ord_max"])),
                b_ord_lims=(
                    (int(b_st["ord_min"]), int(b_st["ord_max"]))
                    if b_st is not None
                    else (-127, 126)
                ),
                seed_step=seed_step,
                x_is_bit1_packed=(self.act_cache_mode == "bit1"),
                row_rms_norm=eff_row_rms,
                rms_div=rms_div,
                ortho_mode=use_ortho,
                ns_steps=self.ns_steps,
                ortho_step_scale=ortho_step_scale,
                b_grad_override=precomputed_b_grad,
                w_row_shift=w_row_shift,
                x_scale=x_scale,
                backend=resolved_backend,
                step_cap=sc_cap_est,
                w_max=float(w_st["w_max"]),
                w_rms_scaling=self.w_rms_scaling,
                ch_scale=ch_scale_vec,
                ch_scale_axis=ch_scale_axis,
                adam_m=adam_m_t,
                adam_v=adam_v_t,
                adam_step=adam_step_cur,
                adam_eps=(
                    (float(self.apollo_eps) / math.sqrt(1.0 - 0.999 ** max(adam_step_cur, 1)))
                    if adam_is_canonical
                    else 1e-5
                ),
                x_scale_t=x_scale_t,
                preprepared_fp16=preprepared_fp16_ap,
                apollo_nl_prev=apollo_nl_prev_arg,
                apollo_nl_gamma=self.apollo_nl_gamma,
                apollo_post_mult=apollo_post_mult,
                adam_moment_sr=self._apollo_moment_sr,
                precomputed_g_sum_h=precomputed_g_sum_ap,
            )
            if dispatched:
                if not w_st["in_place"]:
                    sc = float(w_st["scale"])
                    decoded_w = w_storage.to(torch.float32) * sc if sc != 1.0 else w_storage.to(torch.float32)
                    if w_row_shift is not None:
                        decoded_w = decoded_w * torch.exp2(w_row_shift.float()).unsqueeze(1)
                    layer.weight.data.copy_(decoded_w.to(layer.weight.dtype))
                if layer.bias is not None and b_st is not None and (not has_b_1d_adam) and (not b_st["in_place"]):
                    assert b_storage is not None
                    sc_b = float(b_st["scale"])
                    layer.bias.data.copy_(
                        b_storage.to(layer.bias.dtype) * sc_b
                        if sc_b != 1.0
                        else b_storage.to(layer.bias.dtype)
                    )
                total_u = int(w_storage.numel()) + (
                    int(b_storage.numel()) if (b_storage is not None and not has_b_1d_adam) else 0
                )
                zero_t: Tensor = self._get_device_tables(w_storage.device)["zero_i64"]  # type: ignore[assignment]
                if has_b_1d_adam and layer.bias is not None:
                    grad_b_fused = (
                        precomputed_b_grad.float()
                        if precomputed_b_grad is not None
                        else e_l.float().mean(dim=0)
                    )
                    flips_b, total_b = self._update_bias_1d_adam(
                        layer.bias, grad_b_fused, lr=lr, sr_slot=idx
                    )
                    return flips_b, total_u + total_b
                return zero_t, total_u

        # Unpack or cast x_cached for PyTorch GEMM
        if self.act_cache_mode == "bit1":
            x_f = metal_unpack_activations_bit1(
                x_cached, layer.in_features, gemm_dtype
            )
        else:
            x_f = self._decode_x_cached(x_cached, gemm_dtype)

        batch_size = float(e_l.shape[0])
        o_d_py, i_d_py = int(layer.out_features), int(layer.in_features)
        if adam_m_t is not None and adam_v_t is not None and o_d_py * i_d_py > 16_777_216:
            w_storage_py: Tensor = w_st["storage"]
            zero_t_py: Tensor = self._get_device_tables(w_storage_py.device)["zero_i64"]  # type: ignore[assignment]
            flips_w = zero_t_py
            scale_py = float(w_st["scale"])
            rs_py = w_st.get("row_shift")
            chunk_py = 8192
            sr_seed_py = self._sr_step_seed(idx)
            inv_b_py = 1.0 / max(batch_size, 1.0)
            for r0 in range(0, o_d_py, chunk_py):
                r1 = min(o_d_py, r0 + chunk_py)
                g_c_asc = (e_l[:, r0:r1].float().T @ x_f.float()) * inv_b_py
                w_sub_c = w_storage_py[r0:r1]
                if rs_py is not None:
                    w_cur_c = w_sub_c.to(torch.float32) * (scale_py * torch.exp2(rs_py[r0:r1].float())).unsqueeze(1)
                elif scale_py != 1.0:
                    w_cur_c = w_sub_c.to(torch.float32) * scale_py
                else:
                    w_cur_c = w_sub_c.to(torch.float32)
                delta_c = apollo_regular_adamw_update(
                    -g_c_asc,
                    adam_m_t[r0:r1],
                    adam_v_t[r0:r1],
                    step_one_idx=adam_step_cur,
                    lr=float(lr_eff),
                    weight_decay=float(wd_py),
                    w_cur=w_cur_c,
                    eps=(float(self.apollo_eps) if adam_is_canonical else 1e-5),
                    correct_bias=True,
                    apply_wd=(float(wd_py) > 0.0),
                    m_sign=-1.0,
                    dry_run=False,
                    moment_sr=self._apollo_moment_sr,
                    sr_seed=(sr_seed_py + r0 * 2654435761) & 0x7FFFFFFF,
                )
                row_idx_c = torch.arange(r0, r1, device=w_storage_py.device, dtype=torch.long)
                new_c, dec_c, fl_c = self._sr_ulp_quantize_slice(
                    layer.weight,
                    w_sub_c,
                    w_cur_c + delta_c,
                    col_slice=False,
                    gen=self._param_rngs[layer.weight],
                    row_indices=row_idx_c,
                )
                w_storage_py[r0:r1].copy_(new_c)
                if dec_c is not None:
                    layer.weight.data[r0:r1].copy_(dec_c)
                flips_w = flips_w + fl_c
                del g_c_asc, w_cur_c, delta_c, new_c, dec_c, row_idx_c
            total_w = int(w_storage_py.numel())
            if layer.bias is not None:
                grad_b = (
                    precomputed_b_grad.float()
                    if precomputed_b_grad is not None
                    else e_l.float().mean(dim=0)
                )
                if has_b_1d_adam:
                    flips_b, total_b = self._update_bias_1d_adam(layer.bias, grad_b, lr=lr, sr_slot=idx)
                else:
                    flips_b, total_b = self._update_param_stochastic_ulp(
                        layer.bias,
                        grad_b,
                        lr=lr_eff,
                        weight_decay=0.0,
                        row_rms_norm=eff_row_rms,
                        rms_div=rms_div,
                        ortho_mode=use_ortho,
                        ns_steps=self.ns_steps,
                        ortho_step_scale=ortho_step_scale,
                    )
                return flips_w + flips_b, total_w + total_b
            return flips_w, total_w

        if gemm_dtype == torch.float16 and e_l.shape[0] > 16384:
            grad_w = (e_l.half() * (1.0 / batch_size)).T @ x_f.half()
        else:
            grad_w = (e_l.float().T @ x_f.float()) / batch_size

        if ch_scale_vec is not None:
            grad_w = grad_w.float()
            if ch_scale_vec.numel() == 1:
                grad_w = grad_w * ch_scale_vec.reshape(1, 1)
            elif ch_scale_axis == 0:
                grad_w = grad_w * ch_scale_vec.unsqueeze(1)
            else:
                grad_w = grad_w * ch_scale_vec.unsqueeze(0)
            if apollo_nl_prev_arg is not None:
                lim_py = apollo_apply_fira_nl(
                    torch.linalg.vector_norm(grad_w),
                    apollo_nl_prev_arg,
                    nl_gamma=self.apollo_nl_gamma,
                    disable_nl=False,
                    dry_run=False,
                )
                grad_w = grad_w / lim_py
            if apollo_post_mult != 1.0:
                grad_w = grad_w * float(apollo_post_mult)
        elif adam_m_t is not None and adam_v_t is not None:
            gf_a = grad_w.float()
            mf_a = adam_m_t.float().mul_(0.9).add_(gf_a, alpha=0.1)
            vf_a = adam_v_t.float().mul_(0.999).addcmul_(gf_a, gf_a, value=0.001)
            if adam_m_t.dtype != torch.float32:
                if self._apollo_moment_sr and adam_m_t.dtype == torch.bfloat16:
                    sr_seed_a = self._sr_step_seed(idx)
                    m_q = round_f32_to_bf16_sr(mf_a, sr_seed_a ^ 0x9E3779B9)
                    v_q = round_f32_to_bf16_sr(vf_a.clamp_min(0.0), sr_seed_a ^ 0x5BD1E995)
                else:
                    m_q = mf_a.to(adam_m_t.dtype)
                    v_q = vf_a.to(adam_v_t.dtype)
                adam_m_t.copy_(m_q)
                adam_v_t.copy_(v_q)
                mf_a = m_q.float()
                vf_a = v_q.float()
            else:
                adam_m_t.copy_(mf_a)
                adam_v_t.copy_(vf_a)
            if adam_is_canonical:
                step_mult_a = math.sqrt(1.0 - 0.999 ** adam_step_cur) / (1.0 - 0.9 ** adam_step_cur)
                grad_w = step_mult_a * (mf_a / (vf_a.sqrt() + float(self.apollo_eps)))
            else:
                mh_a = mf_a / (1.0 - 0.9 ** adam_step_cur)
                vh_a = vf_a / (1.0 - 0.999 ** adam_step_cur)
                grad_w = mh_a / (vh_a.sqrt() + 1e-5)

        flips_w, total_w = self._update_param_stochastic_ulp(
            layer.weight,
            grad_w,
            lr=lr_eff,
            weight_decay=wd_py,
            row_rms_norm=eff_row_rms,
            rms_div=rms_div,
            ortho_mode=use_ortho,
            ns_steps=self.ns_steps,
            ortho_step_scale=ortho_step_scale,
        )
        if layer.bias is not None:
            grad_b = (
                precomputed_b_grad.float()
                if precomputed_b_grad is not None
                else e_l.float().mean(dim=0)
            )
            if has_b_1d_adam:
                flips_b, total_b = self._update_bias_1d_adam(layer.bias, grad_b, lr=lr, sr_slot=idx)
            else:
                flips_b, total_b = self._update_param_stochastic_ulp(
                    layer.bias,
                    grad_b,
                    lr=lr_eff,
                    weight_decay=0.0,
                    row_rms_norm=eff_row_rms,
                    rms_div=rms_div,
                    ortho_mode=use_ortho,
                    ns_steps=self.ns_steps,
                    ortho_step_scale=ortho_step_scale,
                )
            return flips_w + flips_b, total_w + total_b
        return flips_w, total_w

    def _update_param(
        self,
        param: nn.Parameter,
        err_l: Tensor,
        y_out_l: Tensor,
        x_active: Tensor | None,
        flip_prob: float,
        ulp_step: int,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, int]:
        st = self.state[param]
        storage: Tensor = st["storage"]
        in_place: bool = st["in_place"]
        scale: float = st["scale"]
        ord_min: int = st["ord_min"]
        ord_max: int = st["ord_max"]
        safe_native: bool = (
            st["safe_native"]
            if ulp_step == self.ulp_step
            else (
                (ord_max + ulp_step <= self._signed_max)
                and (ord_min - ulp_step >= self._signed_min)
            )
        )

        device = storage.device
        shape = tuple(storage.shape)
        batch_size = float(err_l.shape[0])
        gen = generator if generator is not None else self._param_rngs[param]
        tables = self._get_device_tables(device)
        mag_mask_t: Tensor = tables["mag_mask_t"]  # type: ignore[assignment]
        sign_mask_t: Tensor = tables["sign_mask_t"]  # type: ignore[assignment]

        gemm_dtype = (
            param.dtype
            if param.dtype in (torch.float16, torch.bfloat16, torch.float32)
            else torch.float32
        )

        s = storage.view(self.signed_dtype)
        ord_s = torch.where(s < 0, s ^ mag_mask_t, s)

        if self.flip_rule == "io_majority":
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
            if self.update_mode == "ordered_ulp":
                act = self._rand_f32(shape, gen, device) < p_base.clamp_(0.0, 1.0)
                if safe_native:
                    delta = act.to(self.signed_dtype) * ulp_step
                    ord_new = torch.where(
                        net > 0.0, ord_s + delta, ord_s - delta
                    ).clamp(ord_min, ord_max)
                else:
                    delta_64 = act.to(torch.int64) * ulp_step
                    o64 = ord_s.to(torch.int64)
                    ord_new = (
                        torch.where(net > 0.0, o64 + delta_64, o64 - delta_64)
                        .clamp(ord_min, ord_max)
                        .to(self.signed_dtype)
                    )
                changed_t = (ord_new != ord_s).sum()
            else:
                ord_u = ord_s ^ sign_mask_t
                m = self._sample_bitflip_mask(p_base, shape, device, gen, tables)
                flip = torch.where(net > 0.0, m & (~ord_u), m & ord_u)
                ord_new = ((ord_u ^ flip) ^ sign_mask_t).clamp(ord_min, ord_max)
                changed_t = (flip != 0).sum()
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

            p_up = r_up.to(torch.float32) * flip_prob
            p_dn = r_down.to(torch.float32) * flip_prob
            if self.update_mode == "ordered_ulp":
                act_up = self._rand_f32(shape, gen, device) < p_up.clamp_(0.0, 1.0)
                act_dn = self._rand_f32(shape, gen, device) < p_dn.clamp_(0.0, 1.0)
                if safe_native:
                    step_delta = (act_up.to(self.signed_dtype) - act_dn.to(self.signed_dtype)) * ulp_step
                    ord_new = (ord_s + step_delta).clamp(ord_min, ord_max)
                else:
                    step_delta64 = (act_up.to(torch.int64) - act_dn.to(torch.int64)) * ulp_step
                    ord_new = (
                        (ord_s.to(torch.int64) + step_delta64)
                        .clamp(ord_min, ord_max)
                        .to(self.signed_dtype)
                    )
                changed_t = (ord_new != ord_s).sum()
            else:
                ord_u = ord_s ^ sign_mask_t
                m_up = self._sample_bitflip_mask(p_up, shape, device, gen, tables)
                m_dn = self._sample_bitflip_mask(p_dn, shape, device, gen, tables)
                flip = (m_up & (~ord_u)) | (m_dn & ord_u)
                ord_new = ((ord_u ^ flip) ^ sign_mask_t).clamp(ord_min, ord_max)
                changed_t = (flip != 0).sum()

        s.copy_(torch.where(ord_new < 0, ord_new ^ mag_mask_t, ord_new))
        if not in_place:
            decoded = storage.to(param.dtype) * scale if scale != 1.0 else storage.to(param.dtype)
            param.data.copy_(decoded)

        total_units = int(storage.numel()) * (
            1 if self.update_mode == "ordered_ulp" else self.word_bits
        )
        return changed_t, total_units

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

        group_idx = self._get_routing_table(idx, err_out.device, torch.long)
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
        ulp_step: int,
    ) -> tuple[Tensor, int]:
        layer = self.layers[idx]
        err_l, y_out_l, x_active = self._layer_signals(idx, err_out, pred_out)
        flips_w, total_w = self._update_param(
            layer.weight, err_l, y_out_l, x_active, flip_prob=flip_prob, ulp_step=ulp_step
        )
        if layer.bias is not None:
            flips_b, total_b = self._update_param(
                layer.bias, err_l, y_out_l, None, flip_prob=flip_prob, ulp_step=ulp_step
            )
            return flips_w + flips_b, total_w + total_b
        return flips_w, total_w

    def _step_layer_parallel_sdfa(
        self,
        order: list[int],
        e_out: Tensor,
        target_oh_f: Tensor,
        *,
        lr: float,
        weight_decay: float,
        row_rms_layers: set[int],
        rms_div: float,
        ortho_step_scale: float,
    ) -> tuple[Tensor, int]:
        """True layer-parallel SR-ULP+SDFA execution on Apple Silicon Metal.

        Groups hidden layers sharing identical ``(B, O, I, has_gate, storage_dtype)`` into
        single-dispatch batched Metal/AMX kernels (``simd_stateless_dfa_gate_batched_fp16`` +
        batched ``bmm`` outer product + batched Newton-Schulz + in-place SR-ULP), and dispatches
        independent shape groups and singleton layers concurrently across ``torch.mps.Stream``s.
        """
        dev = e_out.device
        last_idx = len(self.layers) - 1
        b_rows = int(e_out.shape[0])
        c_dim = int(e_out.shape[1])
        e_out_hidden = (
            e_out * (1.0 / math.sqrt(max(float(c_dim), 1.0)))
            if self.error_mode == "mse"
            else e_out
        )
        if self.sdfa_subspace_dim is not None and c_dim > max(2048, 2 * int(self.sdfa_subspace_dim)):
            dt = self._model_compute_dtype()
            e_sub = self._project_sdfa_subspace(e_out_hidden, dt)
            s_dim = int(e_sub.shape[1])
            lerrs: dict[int, Tensor] = {last_idx: e_out.to(dt)}
            hidden_pool: dict[int, Tensor] = {}
            hidden_to_proj: list[int] = []
            for idx in order:
                if idx == last_idx:
                    continue
                layer = self.layers[idx]
                if layer not in self._cache:
                    raise RuntimeError(
                        f"Layer {self._layer_names[idx]} missing from forward cache; "
                        "ensure model.train() and run forward before optimizer.step()."
                    )
                x_c, gate_c = self._cache[layer]
                if getattr(x_c, "_ap_is_token_ids", False):
                    hidden_to_proj.append(idx)
                    continue
                n_rows = int(x_c.shape[0])
                if n_rows != b_rows and n_rows > b_rows and n_rows % b_rows == 0:
                    rep = n_rows // b_rows
                    xs_o, xs_t = self._x_scale_arg(x_c)
                    if xs_t is not None:
                        x_p = (x_c.float() * xs_t.to(device=x_c.device, dtype=torch.float32)).to(dt).view(b_rows, rep, -1).mean(dim=1)
                    else:
                        x_p = (x_c.to(dt) * xs_o).view(b_rows, rep, -1).mean(dim=1)
                    x_c = self._compress_activation(x_p, layer_idx=idx)
                    if gate_c.numel() > 0:
                        if gate_c.dtype == torch.uint32:
                            is_b2 = int(getattr(gate_c, "_ap_gate_bits", 0)) == 2 or self.gate_mode in (
                                "gelu",
                                "silu",
                            )
                            g_unp = (
                                metal_unpack_activations_bit2(
                                    gate_c, layer.out_features, gate_mode=self.gate_mode, dtype=torch.float32
                                )
                                if is_b2
                                else metal_unpack_activations_bit1(gate_c, layer.out_features, torch.float32)
                            )
                            gate_c = self._pack_gate_if_needed(g_unp.view(b_rows, rep, -1).mean(dim=1) >= 0.5)
                        else:
                            gate_c = gate_c.view(b_rows, rep, -1).to(torch.float32).mean(dim=1) >= 0.5
                    self._cache[layer] = (x_c, gate_c)
                elif n_rows != b_rows:
                    hidden_pool[idx] = e_sub
                    continue
                hidden_to_proj.append(idx)

            lerrs.update(self._subspace_dfa_hidden_errors(e_sub, hidden_to_proj, dt))
            for idx_hp in hidden_pool:
                lyr_hp = self.layers[idx_hp]
                p_hp = _stateless_rademacher_batched(
                    torch.tensor(
                        [(self.seed + 1009 * idx_hp + 17) & 0x7FFFFFFF],
                        device=dev,
                        dtype=torch.int32,
                    ),
                    s_dim,
                    int(lyr_hp.out_features),
                    dev,
                    dt,
                    1.0 / math.sqrt(max(float(lyr_hp.out_features), 1.0)),
                )[0]
                el_raw = e_sub @ p_hp
                n_r = int(self._cache[lyr_hp][0].shape[0])
                if b_rows > n_r and b_rows % max(n_r, 1) == 0:
                    el_raw = el_raw.view(n_r, b_rows // n_r, -1).mean(dim=1)
                lerrs[idx_hp] = self._apply_gate(
                    el_raw, self._gate_from_cache(self._cache, lyr_hp, dev), dt
                )

            for emb in self._untied_embeddings:
                if emb not in self._emb_cache or emb in self._precomputed_emb_errors:
                    continue
                tok_ids, _ = self._emb_cache[emb]
                n_toks = int(tok_ids.shape[0])
                d_emb = int(emb.embedding_dim)
                slot_idx = self._emb_to_slot[emb]
                if n_toks == b_rows:
                    src_sub = e_sub
                elif n_toks > b_rows and b_rows > 0 and n_toks % b_rows == 0:
                    src_sub = e_sub.repeat_interleave(n_toks // b_rows, dim=0)
                elif b_rows > n_toks and n_toks > 0 and b_rows % n_toks == 0:
                    src_sub = e_sub.view(n_toks, b_rows // n_toks, -1).mean(dim=1)
                else:
                    src_sub = e_sub[:n_toks]
                p_emb = _stateless_rademacher_batched(
                    torch.tensor(
                        [(self.seed + 1009 * slot_idx + 17) & 0x7FFFFFFF],
                        device=dev,
                        dtype=torch.int32,
                    ),
                    s_dim,
                    d_emb,
                    dev,
                    dt,
                    1.0 / math.sqrt(max(float(d_emb), 1.0)),
                )[0]
                self._precomputed_emb_errors[emb] = src_sub @ p_emb

            return self._step_layer_parallel_precomputed(
                order,
                e_out,
                target_oh_f,
                lr=lr,
                weight_decay=weight_decay,
                layer_errors=lerrs,
                row_rms_layers=row_rms_layers,
                rms_div=rms_div,
                ortho_step_scale=ortho_step_scale,
            )

        use_ortho = bool(self.ortho_mode and self.act_cache_mode != "bit1")
        zero_t: Tensor = self._get_device_tables(dev)["zero_i64"]  # type: ignore[assignment]

        # Partition hidden layers into same-shape batchable groups vs singletons
        groups: dict[tuple[int, int, int, bool, int, torch.dtype, bool], list[tuple[int, Tensor, Tensor]]] = {}
        singletons: list[int] = []

        for idx in order:
            layer = self.layers[idx]
            if idx == last_idx:
                singletons.append(idx)
                continue
            if layer not in self._cache:
                raise RuntimeError(
                    f"Layer {self._layer_names[idx]} missing from forward cache; "
                    "ensure model.train() and run forward before optimizer.step()."
                )
            seq_steps = self._recurrent_seq_cache.get(layer)
            if (
                self.recurrent_mode == "concat"
                and seq_steps is not None
                and len(seq_steps) > 1
            ):
                singletons.append(idx)
                continue

            x_cached, gate_cached = self._cache[layer]
            if getattr(x_cached, "_ap_is_token_ids", False):
                singletons.append(idx)
                continue
            n_rows = int(x_cached.shape[0])
            if n_rows != b_rows:
                if n_rows > b_rows and n_rows % b_rows == 0:
                    rep = n_rows // b_rows
                    gemm_dt = (
                        layer.weight.dtype
                        if layer.weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
                        else torch.float16
                    )
                    xs_orig, xs_t = self._x_scale_arg(x_cached)
                    if xs_t is not None:
                        x_pooled = (
                            (x_cached.float() * xs_t.to(device=x_cached.device, dtype=torch.float32))
                            .to(gemm_dt)
                            .view(b_rows, rep, -1)
                            .mean(dim=1)
                        )
                    else:
                        x_pooled = (
                            (x_cached.to(gemm_dt) * xs_orig)
                            .view(b_rows, rep, -1)
                            .mean(dim=1)
                        )
                    x_cached = self._compress_activation(x_pooled, layer_idx=idx)
                    if gate_cached.numel() > 0:
                        if gate_cached.dtype == torch.uint32:
                            g_unp = (
                                metal_unpack_activations_bit1(gate_cached, layer.out_features, torch.float32)
                                .view(b_rows, rep, -1)
                                .mean(dim=1)
                                >= 0.5
                            )
                            gate_cached = self._pack_gate_if_needed(g_unp)
                        else:
                            gate_cached = (
                                gate_cached.view(b_rows, rep, -1)
                                .to(torch.float32)
                                .mean(dim=1)
                                >= 0.5
                            )
                else:
                    singletons.append(idx)
                    continue

            has_gate = (
                self.gate_mode in ("relu", "leaky_relu", "gelu", "silu")
                and gate_cached.numel() > 0
            )
            w_st = self.state[layer.weight]
            w_storage: Tensor = w_st["storage"]
            use_ortho_lyr = self._layer_use_ortho(layer)
            g_key = (
                int(x_cached.shape[0]),
                int(layer.out_features),
                int(layer.in_features),
                has_gate,
                int(w_storage.element_size()),
                gate_cached.dtype if has_gate else torch.bool,
                use_ortho_lyr,
            )
            groups.setdefault(g_key, []).append((idx, x_cached, gate_cached))

        tasks: list[Callable[[], tuple[Tensor, int]]] = []
        total_params_all = 0

        for (b_g, o_g, i_g, has_gate_g, _elem_sz, _g_dt, use_ortho_g), items in groups.items():
            k_cnt = len(items)
            # Keep strict 0-B-gradient guarantee for huge layers when ortho_mode=False
            if k_cnt < 2 or ((not use_ortho_g) and (k_cnt * o_g * i_g > 4_194_304)):
                for idx_s, _, _ in items:
                    singletons.append(idx_s)
                continue

            total_params_all += k_cnt * o_g * i_g

            def _make_group_task(
                g_items: list[tuple[int, Tensor, Tensor]],
                o_dim: int,
                has_gate_flag: bool,
                use_ortho_flag: bool,
            ) -> Callable[[], tuple[Tensor, int]]:
                idxs = tuple(it[0] for it in g_items)
                seeds_t = self._sdfa_seed_cache.get(idxs)
                if seeds_t is None or seeds_t.device != dev:
                    seeds_t = torch.tensor(
                        [(self.seed + 1009 * i + 17) & 0x7FFFFFFF for i in idxs],
                        device=dev,
                        dtype=torch.int32,
                    )
                    self._sdfa_seed_cache[idxs] = seeds_t

                def _run() -> tuple[Tensor, int]:
                    gates_stacked = (
                        torch.stack([it[2] for it in g_items], dim=0)
                        if has_gate_flag
                        else None
                    )
                    e_batched = metal_stateless_dfa_gate_batched(
                        e_out_hidden,
                        gates_stacked,
                        out_features=o_dim,
                        seeds_i32=seeds_t,
                        gate_mode=self.gate_mode,
                        leaky_slope=self.leaky_slope,
                    )

                    w_storages: list[Tensor] = []
                    b_storages: list[Tensor | None] = []
                    w_scales: list[float] = []
                    b_scales: list[float] = []
                    w_lims: list[float] = []
                    b_lims: list[float] = []
                    w_ord_lims_list: list[tuple[int, int]] = []
                    b_ord_lims_list: list[tuple[int, int]] = []
                    seed_steps: list[int] = []
                    row_rms_flags: list[bool] = []
                    w_row_shifts: list[Tensor | None] = []
                    x_scales: list[float] = []
                    x_list: list[Tensor] = []
                    w_maxs: list[float] = []
                    u_cnt = 0

                    for idx_k, x_k, _ in g_items:
                        lyr_k = self.layers[idx_k]
                        w_st_k = self.state[lyr_k.weight]
                        b_st_k = self.state[lyr_k.bias] if lyr_k.bias is not None else None
                        ws_k: Tensor = w_st_k["storage"]
                        bs_k: Tensor | None = b_st_k["storage"] if b_st_k is not None else None
                        w_storages.append(ws_k)
                        b_storages.append(bs_k)
                        w_scales.append(float(w_st_k["scale"]))
                        b_scales.append(float(b_st_k["scale"]) if b_st_k is not None else 1.0)
                        w_lims.append(float(w_st_k["lim"]))
                        b_lims.append(float(b_st_k["lim"]) if b_st_k is not None else 1.0)
                        w_maxs.append(float(w_st_k["w_max"]))
                        w_ord_lims_list.append((int(w_st_k["ord_min"]), int(w_st_k["ord_max"])))
                        b_ord_lims_list.append(
                            (int(b_st_k["ord_min"]), int(b_st_k["ord_max"]))
                            if b_st_k is not None
                            else (-127, 126)
                        )
                        seed_steps.append(self._sr_step_seed(idx_k))
                        row_rms_flags.append(
                            (idx_k in row_rms_layers)
                            or (self.ortho_mode and self.act_cache_mode != "bit1" and not use_ortho_flag)
                        )
                        w_row_shifts.append(w_st_k.get("row_shift"))
                        x_scales.append(self._x_scale_arg(x_k)[0])
                        x_list.append(x_k)
                        u_cnt += int(ws_k.numel()) + (int(bs_k.numel()) if bs_k is not None else 0)

                    metal_fused_sr_ulp_update_group(
                        w_storages,
                        b_storages,
                        e_batched,
                        x_list,
                        lr=lr,
                        weight_decay=weight_decay,
                        w_scales=w_scales,
                        b_scales=b_scales,
                        w_lims=w_lims,
                        b_lims=b_lims,
                        w_ord_lims_list=w_ord_lims_list,
                        b_ord_lims_list=b_ord_lims_list,
                        seed_steps=seed_steps,
                        row_rms_flags=row_rms_flags,
                        rms_div=rms_div,
                        ortho_mode=use_ortho_flag,
                        ns_steps=self.ns_steps,
                        ortho_step_scale=ortho_step_scale,
                        w_row_shifts=w_row_shifts,
                        x_scales=x_scales,
                        step_cap=self._current_step_cap(),
                        w_maxs=w_maxs,
                        w_rms_scaling=self.w_rms_scaling,
                    )

                    for k_i, (idx_k, _, _) in enumerate(g_items):
                        lyr_k = self.layers[idx_k]
                        w_st_k = self.state[lyr_k.weight]
                        if not w_st_k["in_place"]:
                            sc = float(w_st_k["scale"])
                            ws_k = w_storages[k_i]
                            rs_k = w_st_k.get("row_shift")
                            dw = ws_k.to(torch.float32) * sc if sc != 1.0 else ws_k.to(torch.float32)
                            if rs_k is not None:
                                dw = dw * torch.exp2(rs_k.float()).unsqueeze(1)
                            lyr_k.weight.data.copy_(dw.to(lyr_k.weight.dtype))
                        if lyr_k.bias is not None:
                            b_st_k = self.state[lyr_k.bias]
                            if not b_st_k["in_place"]:
                                bs_k = b_storages[k_i]
                                assert bs_k is not None
                                sc_b = float(b_st_k["scale"])
                                lyr_k.bias.data.copy_(
                                    bs_k.to(lyr_k.bias.dtype) * sc_b
                                    if sc_b != 1.0
                                    else bs_k.to(lyr_k.bias.dtype)
                                )
                    return zero_t, u_cnt

                return _run

            tasks.append(_make_group_task(items, o_g, has_gate_g, use_ortho_g))

        for idx_s in singletons:
            lyr_s = self.layers[idx_s]
            total_params_all += int(lyr_s.out_features) * int(lyr_s.in_features)
            tasks.append(
                lambda idx=idx_s: self._update_layer_stochastic_ulp(
                    idx,
                    e_out,
                    target_oh_f,
                    lr=lr,
                    weight_decay=weight_decay,
                    precomputed_e_l=None,
                    precomputed_b_grad=self._layer_bias_grads.get(idx),
                    row_rms_norm=(idx in row_rms_layers),
                    rms_div=rms_div,
                    ortho_step_scale=ortho_step_scale,
                )
            )

        # Use multi-stream MPS dispatch when concurrent GPU work outweighs stream-sync overhead
        use_streams = len(tasks) >= 2 and (
            use_ortho or total_params_all >= 262_144 or b_rows >= 1024
        )
        return parallel_dispatch_tasks(
            tasks,
            device=dev,
            layer_parallel=use_streams,
            num_streams=self.num_streams,
        )

    def _step_layer_parallel_precomputed(
        self,
        order: list[int],
        e_out: Tensor,
        target_oh_f: Tensor,
        *,
        lr: float,
        weight_decay: float,
        layer_errors: dict[int, Tensor],
        row_rms_layers: set[int],
        rms_div: float,
        ortho_step_scale: float,
    ) -> tuple[Tensor, int]:
        """Layer-parallel main-network weight update for precomputed ``layer_errors`` (NDFA, etc.).

        Groups layers sharing identical ``(B_l, O, I, storage_dtype)`` into batched AMX ``bmm`` +
        batched Newton-Schulz + in-place SR-ULP kernels, and dispatches heterogeneous shape groups
        and singletons concurrently across ``torch.mps.Stream``s.
        """
        dev = e_out.device
        use_ortho = bool(self.ortho_mode and self.act_cache_mode != "bit1")
        zero_t: Tensor = self._get_device_tables(dev)["zero_i64"]  # type: ignore[assignment]

        groups: dict[tuple[int, int, int, int, bool], list[tuple[int, Tensor, Tensor]]] = {}
        singletons: list[int] = []
        max_b = 0

        for idx in order:
            layer = self.layers[idx]
            pre_e = layer_errors.get(idx)
            if (
                pre_e is None
                or idx in self._layer_bias_grads
                or layer not in self._cache
                or self.channel_adapt_mode != "none"
                or self.train_1d_adam
                or self.quant_noise_mode != "none"
                or bool(self.state[layer.weight].get("fp16_override", False))
            ):
                singletons.append(idx)
                continue
            seq_steps = self._recurrent_seq_cache.get(layer)
            if (
                self.recurrent_mode == "concat"
                and seq_steps is not None
                and len(seq_steps) > 1
            ):
                singletons.append(idx)
                continue

            x_cached, _ = self._cache[layer]
            if getattr(x_cached, "_ap_is_token_ids", False):
                singletons.append(idx)
                continue
            b_l = int(pre_e.shape[0])
            if int(x_cached.shape[0]) != b_l:
                singletons.append(idx)
                continue
            max_b = max(max_b, b_l)
            w_st = self.state[layer.weight]
            w_storage: Tensor = w_st["storage"]
            use_ortho_lyr = self._layer_use_ortho(layer)
            g_key = (
                b_l,
                int(layer.out_features),
                int(layer.in_features),
                int(w_storage.element_size()),
                use_ortho_lyr,
            )
            groups.setdefault(g_key, []).append((idx, pre_e, x_cached))

        tasks: list[Callable[[], tuple[Tensor, int]]] = []
        total_params_all = 0

        for (_b_g, o_g, i_g, _elem_sz, use_ortho_g), items in groups.items():
            k_cnt = len(items)
            if k_cnt < 2 or ((not use_ortho_g) and (k_cnt * o_g * i_g > 4_194_304)):
                for idx_s, _, _ in items:
                    singletons.append(idx_s)
                continue

            total_params_all += k_cnt * o_g * i_g

            def _make_group_task(
                g_items: list[tuple[int, Tensor, Tensor]],
                use_ortho_flag: bool,
            ) -> Callable[[], tuple[Tensor, int]]:
                def _run() -> tuple[Tensor, int]:
                    w_storages: list[Tensor] = []
                    b_storages: list[Tensor | None] = []
                    w_scales: list[float] = []
                    b_scales: list[float] = []
                    w_lims: list[float] = []
                    b_lims: list[float] = []
                    w_ord_lims_list: list[tuple[int, int]] = []
                    b_ord_lims_list: list[tuple[int, int]] = []
                    seed_steps: list[int] = []
                    row_rms_flags: list[bool] = []
                    w_row_shifts: list[Tensor | None] = []
                    x_scales: list[float] = []
                    e_list: list[Tensor] = []
                    x_list: list[Tensor] = []
                    w_maxs: list[float] = []
                    u_cnt = 0

                    for idx_k, e_k, x_k in g_items:
                        lyr_k = self.layers[idx_k]
                        w_st_k = self.state[lyr_k.weight]
                        b_st_k = self.state[lyr_k.bias] if lyr_k.bias is not None else None
                        ws_k: Tensor = w_st_k["storage"]
                        bs_k: Tensor | None = b_st_k["storage"] if b_st_k is not None else None
                        w_storages.append(ws_k)
                        b_storages.append(bs_k)
                        w_scales.append(float(w_st_k["scale"]))
                        b_scales.append(float(b_st_k["scale"]) if b_st_k is not None else 1.0)
                        w_lims.append(float(w_st_k["lim"]))
                        b_lims.append(float(b_st_k["lim"]) if b_st_k is not None else 1.0)
                        w_maxs.append(float(w_st_k["w_max"]))
                        w_ord_lims_list.append((int(w_st_k["ord_min"]), int(w_st_k["ord_max"])))
                        b_ord_lims_list.append(
                            (int(b_st_k["ord_min"]), int(b_st_k["ord_max"]))
                            if b_st_k is not None
                            else (-127, 126)
                        )
                        seed_steps.append(self._sr_step_seed(idx_k))
                        row_rms_flags.append(
                            (idx_k in row_rms_layers)
                            or (self.ortho_mode and self.act_cache_mode != "bit1" and not use_ortho_flag)
                        )
                        w_row_shifts.append(w_st_k.get("row_shift"))
                        x_scales.append(self._x_scale_arg(x_k)[0])
                        e_list.append(e_k)
                        x_list.append(x_k)
                        u_cnt += int(ws_k.numel()) + (int(bs_k.numel()) if bs_k is not None else 0)

                    e_batched = torch.stack(e_list, dim=0)
                    metal_fused_sr_ulp_update_group(
                        w_storages,
                        b_storages,
                        e_batched,
                        x_list,
                        lr=lr,
                        weight_decay=weight_decay,
                        w_scales=w_scales,
                        b_scales=b_scales,
                        w_lims=w_lims,
                        b_lims=b_lims,
                        w_ord_lims_list=w_ord_lims_list,
                        b_ord_lims_list=b_ord_lims_list,
                        seed_steps=seed_steps,
                        row_rms_flags=row_rms_flags,
                        rms_div=rms_div,
                        ortho_mode=use_ortho_flag,
                        ns_steps=self.ns_steps,
                        ortho_step_scale=ortho_step_scale,
                        w_row_shifts=w_row_shifts,
                        x_scales=x_scales,
                        step_cap=self._current_step_cap(),
                        w_maxs=w_maxs,
                        w_rms_scaling=self.w_rms_scaling,
                    )

                    for k_i, (idx_k, _, _) in enumerate(g_items):
                        lyr_k = self.layers[idx_k]
                        w_st_k = self.state[lyr_k.weight]
                        if not w_st_k["in_place"]:
                            sc = float(w_st_k["scale"])
                            ws_k = w_storages[k_i]
                            rs_k = w_st_k.get("row_shift")
                            dw = ws_k.to(torch.float32) * sc if sc != 1.0 else ws_k.to(torch.float32)
                            if rs_k is not None:
                                dw = dw * torch.exp2(rs_k.float()).unsqueeze(1)
                            lyr_k.weight.data.copy_(dw.to(lyr_k.weight.dtype))
                        if lyr_k.bias is not None:
                            b_st_k = self.state[lyr_k.bias]
                            if not b_st_k["in_place"]:
                                bs_k = b_storages[k_i]
                                assert bs_k is not None
                                sc_b = float(b_st_k["scale"])
                                lyr_k.bias.data.copy_(
                                    bs_k.to(lyr_k.bias.dtype) * sc_b
                                    if sc_b != 1.0
                                    else bs_k.to(lyr_k.bias.dtype)
                                )
                    return zero_t, u_cnt

                return _run

            tasks.append(_make_group_task(items, use_ortho_g))

        for idx_s in singletons:
            lyr_s = self.layers[idx_s]
            total_params_all += int(lyr_s.out_features) * int(lyr_s.in_features)
            tasks.append(
                lambda idx=idx_s: self._update_layer_stochastic_ulp(
                    idx,
                    e_out,
                    target_oh_f,
                    lr=lr,
                    weight_decay=weight_decay,
                    precomputed_e_l=layer_errors.get(idx),
                    precomputed_b_grad=self._layer_bias_grads.get(idx),
                    row_rms_norm=(idx in row_rms_layers),
                    rms_div=rms_div,
                    ortho_step_scale=ortho_step_scale,
                )
            )

        use_streams = len(tasks) >= 2 and (
            use_ortho or total_params_all >= 262_144 or max_b >= 1024
        )
        return parallel_dispatch_tasks(
            tasks,
            device=dev,
            layer_parallel=use_streams,
            num_streams=self.num_streams,
        )

    @torch.no_grad()
    def step(
        self,
        closure=None,
        *,
        logits: Tensor | None = None,
        target: Tensor | None = None,
        reverse_layer_order: bool = False,
    ) -> float | None:
        """Perform one BP-free IEEE-754/FP8 direct bit/ULP AP update step."""
        loss: float | None = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        if target is None:
            raise ValueError("target must be provided to FloatBitAPOptimizer.step(target=...)")

        if logits is None:
            if self.update_mode == "stochastic_ulp" and self._last_logits is not None:
                logits = self._last_logits
            else:
                last_layer = self.layers[-1]
                if last_layer not in self._cache:
                    raise RuntimeError("No cached forward pass found; run model(x) before step().")
                logits = self._cache[last_layer][1]
        else:
            logits = _unwrap_logits(logits)

        # Record cached activation, recurrent concat/projection traces, and 1-bit gate bytes
        self.last_cache_bytes = self._compute_cache_bytes_for(
            self._cache, self._recurrent_seq_cache, self._recurrent_gate_traces
        )
        self.last_physical_cache_bytes = self._compute_physical_cache_bytes_for(
            self._cache, self._recurrent_seq_cache, self._recurrent_gate_traces
        )

        if self.update_mode == "stochastic_ulp":
            if (
                self.parallel_mode == "delayed_pipeline"
                and self.feedback_mode == "local_jacobian"
                and self.act_cache_mode != "bit1"
            ):
                seq_shape = getattr(self.model, "_last_seq_shape", None) or self._last_input_seq_shape
                b_orig = (
                    int(seq_shape[0])
                    if seq_shape is not None
                    else int(target.shape[0])
                    if target.ndim >= 1 and int(target.shape[0]) > 0
                    else int(logits.shape[0])
                )
                m_chunks = min(self.pipeline_chunks, max(b_orig, 1))
                if m_chunks <= 1:
                    self.last_cache_bytes = self._step_delayed_pipeline_tick(
                        logits,
                        target,
                        lr_scale=1.0,
                        wd_scale=1.0,
                        reverse_layer_order=reverse_layer_order,
                    )
                    self.last_physical_cache_bytes = self.last_cache_bytes
                    self._maybe_rescale_fp8_weights()
                    return loss

                # Slice captured batch caches across m_chunks virtual microbatches
                orig_cache = dict(self._cache)
                orig_seq = dict(self._recurrent_seq_cache)
                orig_tr = dict(self._recurrent_gate_traces)
                orig_ln = dict(self._ln_rstd_cache)
                orig_emb = dict(self._emb_cache)
                bounds = [
                    (i * b_orig // m_chunks, (i + 1) * b_orig // m_chunks)
                    for i in range(m_chunks)
                ]
                bounds = [(s, e) for s, e in bounds if e > s]
                lr_scale = float(len(bounds)) ** -0.65
                wd_scale = 1.0 / float(len(bounds))

                def _sl(t: Tensor, s: int, e: int) -> Tensor:
                    if t.numel() == 0:
                        return t
                    n0 = int(t.shape[0])
                    if n0 == b_orig:
                        out_t = t[s:e]
                    elif b_orig > 0 and n0 % b_orig == 0:
                        mult = n0 // b_orig
                        out_t = (
                            t.view(b_orig, mult, *t.shape[1:])[s:e]
                            .reshape((e - s) * mult, *t.shape[1:])
                        )
                    else:
                        return t
                    if hasattr(t, "_ap_scale"):
                        out_t._ap_scale = t._ap_scale  # type: ignore[attr-defined]
                    if hasattr(t, "_ap_scale_t"):
                        out_t._ap_scale_t = t._ap_scale_t  # type: ignore[attr-defined]
                    if hasattr(t, "_ap_row_shift"):
                        out_t._ap_row_shift = _sl(t._ap_row_shift, s, e)  # type: ignore[attr-defined]
                    if hasattr(t, "_ap_is_token_ids"):
                        out_t._ap_is_token_ids = t._ap_is_token_ids  # type: ignore[attr-defined]
                    if hasattr(t, "_ap_token_scale"):
                        out_t._ap_token_scale = t._ap_token_scale  # type: ignore[attr-defined]
                    if hasattr(t, "_ap_gate_bits"):
                        out_t._ap_gate_bits = t._ap_gate_bits  # type: ignore[attr-defined]
                    return out_t

                max_tb = 0
                has_seq_attr = hasattr(self.model, "_last_seq_shape")
                orig_input_seq_shape = self._last_input_seq_shape
                for s_i, e_i in bounds:
                    self._cache = {
                        lyr: (_sl(xc, s_i, e_i), _sl(gc, s_i, e_i))
                        for lyr, (xc, gc) in orig_cache.items()
                    }
                    self._ln_rstd_cache = {
                        ln: _sl(rt, s_i, e_i) for ln, rt in orig_ln.items()
                    }
                    self._emb_cache = {
                        emb: (
                            _sl(tk, s_i, e_i),
                            _sl(pa_e, s_i, e_i) if pa_e is not None else None,
                        )
                        for emb, (tk, pa_e) in orig_emb.items()
                    }
                    self._recurrent_seq_cache = {
                        lyr: [(_sl(xs, s_i, e_i), _sl(gs, s_i, e_i)) for xs, gs in steps]
                        for lyr, steps in orig_seq.items()
                    }
                    new_tr: dict[nn.Linear, tuple[Tensor, object]] = {}
                    for lyr, (ga, gb) in orig_tr.items():
                        ga_s = _sl(ga, s_i, e_i)
                        if isinstance(gb, tuple):
                            gb_s: object = tuple(
                                _sl(v, s_i, e_i) if isinstance(v, Tensor) else v for v in gb
                            )
                        elif isinstance(gb, Tensor):
                            gb_s = _sl(gb, s_i, e_i)
                        else:
                            gb_s = gb
                        new_tr[lyr] = (ga_s, gb_s)
                    self._recurrent_gate_traces = new_tr
                    if has_seq_attr and seq_shape is not None:
                        self.model._last_seq_shape = (e_i - s_i, seq_shape[1])  # type: ignore[attr-defined]
                    elif seq_shape is not None:
                        self._last_input_seq_shape = (e_i - s_i, seq_shape[1])
                    lm = _sl(logits, s_i, e_i)
                    tm = _sl(target, s_i, e_i)
                    tb = self._step_delayed_pipeline_tick(
                        lm,
                        tm,
                        lr_scale=lr_scale,
                        wd_scale=wd_scale,
                        reverse_layer_order=reverse_layer_order,
                    )
                    max_tb = max(max_tb, tb)
                if has_seq_attr:
                    self.model._last_seq_shape = seq_shape  # type: ignore[attr-defined]
                self._last_input_seq_shape = orig_input_seq_shape
                self.last_cache_bytes = max_tb
                self.last_physical_cache_bytes = max_tb
                self._maybe_rescale_fp8_weights()
                return loss

            if logits.ndim > 2:
                logits = logits.reshape(-1, logits.shape[-1])
            order = (
                range(len(self.layers) - 1, -1, -1)
                if reverse_layer_order
                else range(len(self.layers))
            )
            self._step_counter += 1
            self.last_rounding_variance = 0.0
            self.last_update_sq_norm = 0.0
            self._ulp_sq_accum = 0.0
            self._round_var_acc_t = None
            self._upd_sq_acc_t = None
            self._maybe_update_anneal_schedule()

            if (
                self.skip_recompute
                and self._can_skip_recompute
                and self._skip_boundary_cache
            ):
                self._step_skip_recompute_sdfa(logits, target)
                return loss

            e_out, target_oh_f = self._prepare_targets_and_e_out(logits, target)

            lr = float(self.param_groups[0]["lr"])
            wd = float(self.param_groups[0]["weight_decay"])
            ortho_step_scale = (
                min(
                    1.0,
                    float((e_out.float().square().mean().sqrt() / 0.22).clamp_max(1.0).item()),
                )
                if (self.error_mode == "mse" and self.ortho_mode)
                else 1.0
            )
            layer_errors, row_rms_layers, rms_div = self._compute_structured_errors(
                e_out, logits_f=None, target_oh_f=target_oh_f
            )
            if (
                self.channel_adapt_mode == "none"
                and self.layer_parallel
                and self.feedback_mode == "dfa_sign"
                and self.stateless_feedback
                and not layer_errors
                and self.act_cache_mode != "bit1"
                and len(self.layers) >= 2
                and self.use_metal_kernel
                and logits.device.type == "mps"
                and is_metal_available()
                and resolve_kernel_backend(self.kernel_backend, logits.device) == "metal"
                and self.float_dtype in (torch.float16, _FLOAT8_E4M3FN, torch.float32)
            ):
                total_flips_t, total_units = self._step_layer_parallel_sdfa(
                    list(order),
                    e_out,
                    target_oh_f,
                    lr=lr,
                    weight_decay=wd,
                    row_rms_layers=row_rms_layers,
                    rms_div=rms_div,
                    ortho_step_scale=ortho_step_scale,
                )
            elif (
                self.channel_adapt_mode == "none"
                and (not self.train_1d_adam)
                and self.quant_noise_mode == "none"
                and self.layer_parallel
                and bool(layer_errors)
                and self.act_cache_mode != "bit1"
                and len(self.layers) >= 2
                and self.use_metal_kernel
                and logits.device.type == "mps"
                and is_metal_available()
                and resolve_kernel_backend(self.kernel_backend, logits.device) == "metal"
                and self.float_dtype in (torch.float16, _FLOAT8_E4M3FN, torch.float32)
            ):
                total_flips_t, total_units = self._step_layer_parallel_precomputed(
                    list(order),
                    e_out,
                    target_oh_f,
                    lr=lr,
                    weight_decay=wd,
                    layer_errors=layer_errors,
                    row_rms_layers=row_rms_layers,
                    rms_div=rms_div,
                    ortho_step_scale=ortho_step_scale,
                )
            else:
                total_flips_t, total_units = parallel_dispatch_layer_updates(
                    list(order),
                    lambda idx: self._update_layer_stochastic_ulp(
                        idx,
                        e_out,
                        target_oh_f,
                        lr=lr,
                        weight_decay=wd,
                        precomputed_e_l=layer_errors.get(idx),
                        precomputed_b_grad=self._layer_bias_grads.get(idx),
                        row_rms_norm=(idx in row_rms_layers),
                        rms_div=rms_div,
                        ortho_step_scale=ortho_step_scale,
                    ),
                    device=logits.device,
                    layer_parallel=self.layer_parallel,
                    num_streams=self.num_streams,
                )

            if self._untied_embeddings and self._emb_cache:
                flips_e, units_e = self._update_untied_embeddings(
                    e_out,
                    target_oh_f,
                    lr=lr,
                    weight_decay=wd,
                    rms_div=rms_div,
                )
                total_flips_t = total_flips_t + flips_e
                total_units += units_e

            flips_ln, units_ln = self._apply_pending_ln_updates(lr)
            total_flips_t = total_flips_t + flips_ln
            total_units += units_ln
            self._finalize_step_telemetry()
            self.rescale_interval = self._base_rescale_interval
            self._maybe_refine_output_head(
                target, lr=lr, weight_decay=wd, rms_div=rms_div
            )

            self._last_step_flips_t = total_flips_t
            self.last_step_total_bits = total_units
            self._maybe_rescale_fp8_weights()
            self._cache.clear()
            self._emb_cache.clear()
            self._ln_rstd_cache.clear()
            self._skip_boundary_cache.clear()
            self._precomputed_emb_errors.clear()
            self._pending_ln_grads.clear()
            self._step_sdfa_sub_cache = None
            self._dedup_entries.clear()
            self._ndfa_post_acts.clear()
            self._recurrent_seq_cache.clear()
            self._recurrent_gate_traces.clear()
            self._layer_bias_grads.clear()
            self._trace_fp16_buf.clear()
            self._last_logits = None
            return loss

        if logits.ndim > 2:
            logits = logits.reshape(-1, logits.shape[-1])
        num_classes = logits.shape[-1]
        order = (
            range(len(self.layers) - 1, -1, -1)
            if reverse_layer_order
            else range(len(self.layers))
        )

        target_dev = target.to(logits.device).reshape(-1)
        if (
            target_dev.shape[0] != logits.shape[0]
            and logits.shape[0] % target_dev.shape[0] == 0
        ):
            seq_len = logits.shape[0] // target_dev.shape[0]
            target_dev = target_dev.repeat_interleave(seq_len)

        target_oh = F.one_hot(target_dev, num_classes=num_classes).to(torch.bool)
        if self.error_mode == "argmax":
            pred_out = F.one_hot(logits.argmax(dim=-1), num_classes=num_classes).to(torch.bool)
        else:
            pred_out = logits > 0.0

        err_out = pred_out ^ target_oh
        flip_prob = float(self.param_groups[0]["flip_prob"])
        ulp_step = int(self.param_groups[0]["ulp_step"])

        total_flips_t = None
        total_units = 0
        for idx in order:
            f_cnt_t, u_cnt = self._update_layer(
                idx, err_out, pred_out, flip_prob=flip_prob, ulp_step=ulp_step
            )
            total_flips_t = f_cnt_t if total_flips_t is None else (total_flips_t + f_cnt_t)
            total_units += u_cnt

        self._last_step_flips_t = (
            total_flips_t
            if total_flips_t is not None
            else torch.zeros((), dtype=torch.int64, device=logits.device)
        )
        self.last_step_total_bits = total_units
        self._cache.clear()
        self._last_logits = None
        return loss

    def _finalize_step_telemetry(self) -> None:
        """Flush any GPU-accumulated rounding variance/step-norm scalars once at end of step."""
        if self._round_var_acc_t is not None and self._upd_sq_acc_t is not None:
            rv_u = torch.stack([self._round_var_acc_t, self._upd_sq_acc_t]).tolist()
            self.last_rounding_variance += float(rv_u[0])
            self.last_update_sq_norm += float(rv_u[1])
            self._round_var_acc_t = None
            self._upd_sq_acc_t = None
        self.last_noise_to_step_ratio = self.last_rounding_variance / max(
            self.last_update_sq_norm, 1e-12
        )
        self.last_step_to_ulp_ratio = math.sqrt(
            self.last_update_sq_norm / max(self._ulp_sq_accum, 1e-30)
        )
        self._nsr_ema = (
            0.9 * self._nsr_ema + 0.1 * self.last_noise_to_step_ratio
            if self._step_counter > 1
            else self.last_noise_to_step_ratio
        )

    def _step_skip_recompute_sdfa(self, logits: Tensor, target: Tensor) -> None:
        """Boundary-checkpointed chunk-parallel Skip-SDFA update step (0 B intra-block outer cache)."""
        from .models import CausalTransformer

        lr = float(self.param_groups[0]["lr"])
        wd = float(self.param_groups[0]["weight_decay"])
        dt = self._model_compute_dtype()
        dev = logits.device
        e_out, target_oh_f = self._prepare_targets_and_e_out(logits, target)

        outer_cache = dict(self._cache)
        emb_snap = dict(self._emb_cache)
        final_rstd_snap = dict(self._ln_rstd_cache)
        boundary_log_bytes = self._compute_cache_bytes_for(
            outer_cache, None, None, final_rstd_snap, include_skip_boundary=True
        )
        boundary_phys_bytes = self._compute_physical_cache_bytes_for(
            outer_cache, None, None, final_rstd_snap, include_skip_boundary=True
        )

        is_gnx = _is_gpt_neox_causal_lm(self.model)
        b_t = int(e_out.shape[0])
        seq_shape = getattr(self.model, "_last_seq_shape", None) or self._last_input_seq_shape
        if seq_shape is not None and seq_shape[0] * seq_shape[1] == b_t:
            b_sz, t_len = seq_shape
        else:
            b_sz, t_len = 1, b_t
        e_head = e_out.to(dt)

        if is_gnx:
            gnx = self.model.gpt_neox  # type: ignore[attr-defined]
            head_lyr = _get_gpt_neox_head(self.model)
            assert head_lyr is not None
            d = int(gnx.embed_in.embedding_dim)  # type: ignore[attr-defined]
            w_head = self._effective_weight(head_lyr, dt)
            dy_head = e_head @ w_head
            final_ln: nn.LayerNorm = gnx.final_layer_norm  # type: ignore[assignment]
            self._record_ln_grad_from_downstream(
                final_ln, head_lyr, e_head, cache_map=outer_cache, precomputed_dy=dy_head
            )
            e_tok = _layernorm_vjp(
                dy_head,
                self._unpack_x_from_cache(outer_cache, head_lyr, dt),
                final_ln,
                final_rstd_snap.get(final_ln),
                dt,
            ).view(b_sz, t_len, d)
            causal_mask, pos_ids, pos_emb = self._gpt_neox_causal_mask_and_rope(
                gnx, torch.empty((b_sz, t_len, d), device=dev, dtype=dt)
            )
            layers_list = list(gnx.layers)  # type: ignore[arg-type]
            eff_rms_div = self._current_rms_div(3.0)
            has_emb_err = bool(self._untied_embeddings)
            c_mask_shared = (
                torch.triu(
                    torch.full((1, 1, t_len, t_len), -1e9, device=dev, dtype=torch.float32),
                    diagonal=1,
                )
                if t_len <= 512
                else None
            )
        else:
            assert isinstance(self.model, CausalTransformer)
            head_lyr = self.model.head
            d = self.model.embed_dim
            w_head = self._effective_weight(head_lyr, dt)
            e_tok = self._rms_tangent(
                e_head @ w_head,
                self._unpack_x_from_cache(outer_cache, head_lyr, dt),
                dt,
            ).view(b_sz, t_len, d)
            causal_mask = None
            pos_ids = None
            pos_emb = None
            layers_list = list(self.model.blocks)
            eff_rms_div = 3.0
            has_emb_err = True
            c_mask_shared = None

        n_blk = len(layers_list)
        hop_k = max(1, int(self.skip_hop_blocks))
        head_idx = self._layer_to_idx[head_lyr]
        total_flips_t: Tensor = self._get_device_tables(dev)["zero_i64"]  # type: ignore[assignment]
        total_units = 0
        max_chunk_log = 0
        max_chunk_phys = 0
        e_in_first = e_tok

        can_lp_precomp = (
            self.channel_adapt_mode == "none"
            and (not self.train_1d_adam)
            and self.quant_noise_mode == "none"
            and self.layer_parallel
            and self.act_cache_mode != "bit1"
            and self.use_metal_kernel
            and dev.type == "mps"
            and is_metal_available()
            and resolve_kernel_backend(self.kernel_backend, dev) == "metal"
            and self.float_dtype in (torch.float16, _FLOAT8_E4M3FN, torch.float32)
        )

        for c0, c1 in self._skip_chunk_ranges(n_blk, hop_k):
            self._cache.clear()
            self._ln_rstd_cache.clear()
            self._dedup_entries.clear()
            h_bnd = self._skip_boundary_cache.get(c0)
            if h_bnd is None:
                raise RuntimeError(
                    f"Missing skip_recompute boundary activation for block {c0}; "
                    "ensure model.train() during forward."
                )
            h_cur = self._decode_x_cached(h_bnd, dt).view(b_sz, t_len, d)
            self._recompute_capture_active = True
            try:
                for bi in range(c0, c1):
                    blk = layers_list[bi]
                    if is_gnx:
                        out_b = blk(
                            h_cur,
                            attention_mask=causal_mask,
                            position_ids=pos_ids,
                            position_embeddings=pos_emb,
                            use_cache=False,
                        )
                        h_cur = out_b[0] if isinstance(out_b, tuple) else out_b
                    else:
                        h_cur = blk(h_cur)
            finally:
                self._recompute_capture_active = False
            del h_cur

            chunk_log = self._compute_cache_bytes_for(
                self._cache, None, None, self._ln_rstd_cache, include_skip_boundary=False
            )
            chunk_phys = self._compute_physical_cache_bytes_for(
                self._cache, None, None, self._ln_rstd_cache, include_skip_boundary=False
            )
            max_chunk_log = max(max_chunk_log, chunk_log)
            max_chunk_phys = max(max_chunk_phys, chunk_phys)

            chunk_errors: dict[int, Tensor] = {}
            e_cur = e_tok
            for bi in range(c1 - 1, c0 - 1, -1):
                blk = layers_list[bi]
                need_ig = (bi > c0) or (bi == 0 and has_emb_err)
                if is_gnx:
                    e_cur = self._backward_gpt_neox_layer(
                        blk,
                        e_cur,
                        b_sz,
                        t_len,
                        b_t,
                        d,
                        dt,
                        self._cache,
                        self._ln_rstd_cache,
                        pos_emb,
                        chunk_errors,
                        self._layer_to_idx,
                        need_input_grad=need_ig,
                        cached_causal_mask=c_mask_shared,
                    )
                else:
                    e_cur = self._backward_transformer_block(
                        blk,
                        e_cur,
                        b_sz,
                        t_len,
                        b_t,
                        d,
                        dt,
                        self._cache,
                        chunk_errors,
                        self._layer_to_idx,
                        need_input_grad=need_ig,
                    )
                if bi == 0:
                    e_in_first = e_cur

            chunk_idxs: list[int] = []
            for bi in range(c0, c1):
                blk = layers_list[bi]
                if is_gnx:
                    mods_b = (
                        blk.attention.query_key_value,  # type: ignore[union-attr]
                        blk.attention.dense,  # type: ignore[union-attr]
                        blk.mlp.dense_h_to_4h,  # type: ignore[union-attr]
                        blk.mlp.dense_4h_to_h,  # type: ignore[union-attr]
                    )
                else:
                    mods_b = (
                        blk.v_proj,
                        getattr(blk, "q_proj", None),
                        getattr(blk, "k_proj", None),
                        blk.out_proj,
                        blk.ffn_fc1,
                        blk.ffn_fc2,
                    )
                for m_b in mods_b:
                    if isinstance(m_b, nn.Linear) and m_b in self._layer_to_idx:
                        i_m = self._layer_to_idx[m_b]
                        if i_m in chunk_errors:
                            chunk_idxs.append(i_m)

            chunk_row_rms = set(chunk_idxs)
            if can_lp_precomp and len(chunk_idxs) >= 2:
                f_c, u_c = self._step_layer_parallel_precomputed(
                    chunk_idxs,
                    e_out,
                    target_oh_f,
                    lr=lr,
                    weight_decay=wd,
                    layer_errors=chunk_errors,
                    row_rms_layers=chunk_row_rms,
                    rms_div=eff_rms_div,
                    ortho_step_scale=1.0,
                )
            else:
                f_c, u_c = parallel_dispatch_layer_updates(
                    chunk_idxs,
                    lambda idx_c, _ce=chunk_errors: self._update_layer_stochastic_ulp(
                        idx_c,
                        e_out,
                        target_oh_f,
                        lr=lr,
                        weight_decay=wd,
                        precomputed_e_l=_ce.get(idx_c),
                        precomputed_b_grad=self._layer_bias_grads.get(idx_c),
                        row_rms_norm=True,
                        rms_div=eff_rms_div,
                        ortho_step_scale=1.0,
                    ),
                    device=dev,
                    layer_parallel=self.layer_parallel,
                    num_streams=self.num_streams,
                )
            total_flips_t = total_flips_t + f_c
            total_units += u_c
            chunk_errors.clear()
            self._cache.clear()
            self._ln_rstd_cache.clear()
            self._dedup_entries.clear()

        # Update output head and stem/embeddings using saved outer cache
        f_h, u_h = self._update_layer_stochastic_ulp(
            head_idx,
            e_out,
            target_oh_f,
            lr=lr,
            weight_decay=wd,
            precomputed_e_l=e_head,
            precomputed_b_grad=self._layer_bias_grads.get(head_idx),
            row_rms_norm=True,
            rms_div=eff_rms_div,
            ortho_step_scale=1.0,
            cache_entry=outer_cache.get(head_lyr),
        )
        total_flips_t = total_flips_t + f_h
        total_units += u_h

        if is_gnx and self._untied_embeddings and emb_snap:
            flips_e, units_e = self._update_untied_embeddings(
                e_out,
                target_oh_f,
                lr=lr,
                weight_decay=wd,
                rms_div=eff_rms_div,
                emb_cache_map=emb_snap,
                precomputed_emb_errors={self.model.gpt_neox.embed_in: e_in_first.reshape(b_t, d)},  # type: ignore[attr-defined,dict-item]
            )
            total_flips_t = total_flips_t + flips_e
            total_units += units_e
        elif (not is_gnx) and hasattr(self.model, "token_embed"):
            tok_lyr = self.model.token_embed
            if tok_lyr in outer_cache:
                tok_idx = self._layer_to_idx[tok_lyr]
                e_tok_emb = self._apply_gate(
                    e_in_first.reshape(b_t, d),
                    outer_cache[tok_lyr][1],
                    dt,
                )
                f_t, u_t = self._update_layer_stochastic_ulp(
                    tok_idx,
                    e_out,
                    target_oh_f,
                    lr=lr,
                    weight_decay=wd,
                    precomputed_e_l=e_tok_emb,
                    row_rms_norm=True,
                    rms_div=eff_rms_div,
                    ortho_step_scale=1.0,
                    cache_entry=outer_cache[tok_lyr],
                )
                total_flips_t = total_flips_t + f_t
                total_units += u_t

        flips_ln, units_ln = self._apply_pending_ln_updates(lr)
        total_flips_t = total_flips_t + flips_ln
        total_units += units_ln
        self._finalize_step_telemetry()
        self.rescale_interval = self._base_rescale_interval
        self._maybe_refine_output_head(
            target, lr=lr, weight_decay=wd, rms_div=eff_rms_div, cache_map=outer_cache
        )
        self._last_step_flips_t = total_flips_t
        self.last_step_total_bits = total_units
        self.last_cache_bytes = boundary_log_bytes + max_chunk_log
        self.last_physical_cache_bytes = boundary_phys_bytes + max_chunk_phys
        self._maybe_rescale_fp8_weights()
        self._cache.clear()
        self._emb_cache.clear()
        self._ln_rstd_cache.clear()
        self._skip_boundary_cache.clear()
        self._precomputed_emb_errors.clear()
        self._pending_ln_grads.clear()
        self._step_sdfa_sub_cache = None
        self._dedup_entries.clear()
        self._ndfa_post_acts.clear()
        self._recurrent_seq_cache.clear()
        self._recurrent_gate_traces.clear()
        self._layer_bias_grads.clear()
        self._trace_fp16_buf.clear()
        self._last_logits = None

    def reset_pipeline(self) -> None:
        """Clear delayed-pipeline microbatch FIFOs and stage boundary error buffers."""
        self._pipeline_fifo.clear()
        self._pipeline_boundary.clear()

    def remove_hooks(self) -> None:
        """Detach forward hooks, restore wrapped forward modes, and release workers."""
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
        self._restore_forward_mode_wrappers()
        self._ndfa_post_acts.clear()
        self._dedup_entries.clear()
        self.reset_pipeline()
        if self._streaming_executor is not None:
            self._streaming_executor.shutdown(wait=True)
            self._streaming_executor = None
        for layer in self.layers:
            if hasattr(layer, "_ap_recurrent_record"):
                delattr(layer, "_ap_recurrent_record")
            if hasattr(layer, "_ap_token_record"):
                delattr(layer, "_ap_token_record")
        self._emb_cache.clear()
        self._ln_rstd_cache.clear()
        self._skip_boundary_cache.clear()
        self._pending_ln_grads.clear()
        self._step_sdfa_sub_cache = None
        self._precomputed_emb_errors.clear()

    @staticmethod
    def _param_category(name: str, param: nn.Parameter, *, is_ln: bool = False) -> str:
        ln = str(name).lower()
        if is_ln or "layernorm" in ln or "layer_norm" in ln or ".ln" in ln:
            return "layernorm"
        if ln.endswith(".bias") or ln == "bias":
            return "bias"
        if "embed_in" in ln or "token_embed" in ln or ("embed" in ln and "embed_out" not in ln):
            return "embed_in"
        if "embed_out" in ln or "lm_head" in ln or ln.endswith(".head.weight") or ln == "head.weight":
            return "lm_head"
        if "attn" in ln or "attention" in ln or "q_proj" in ln or "k_proj" in ln or "v_proj" in ln or "out_proj" in ln:
            return "attn"
        if "mlp" in ln or "ffn" in ln:
            return "mlp"
        return "other"

    def _effective_param_f32(self, param: nn.Parameter) -> Tensor:
        st = self.state.get(param)
        if st is None or "storage" not in st:
            return param.detach().float()
        storage: Tensor = st["storage"]
        sc = float(st["scale"])
        rs = st.get("row_shift") if param.ndim == 2 else None
        if rs is not None:
            return storage.to(torch.float32) * (sc * torch.exp2(rs.float())).unsqueeze(1)
        if sc != 1.0:
            return storage.to(torch.float32) * sc
        return storage.to(torch.float32)

    def compute_expected_post_rounding_delta(
        self,
        param: nn.Parameter,
        w_cur: Tensor,
        delta_w: Tensor,
    ) -> tuple[Tensor, float]:
        """Compute exact analytical conditional expectation ``E[Delta W_post]`` and clip fraction.

        Evaluates ``((1 - prob) * v0 + prob * v1) - w_cur`` across the exact Ordered-ULP SR
        brackets (chunked by 8192 rows for large matrices so memory stays bounded).
        """
        st = self.state.get(param)
        if st is None:
            w_tgt_ln = (w_cur + delta_w).clamp(-16.0, 16.0)
            clip_frac = float(((w_cur + delta_w).abs() > 16.0).float().mean().item()) if w_cur.numel() > 0 else 0.0
            dt = param.dtype
            info = FLOAT_DTYPE_INFO.get(dt)
            if info is None:
                return w_tgt_ln - w_cur, clip_frac
            sdt: torch.dtype = info["signed_dtype"]  # type: ignore[assignment]
            mag_mask = int(info["mag_mask"])
            word_bits = int(info["word_bits"])
            work_int = torch.int32 if word_bits <= 16 else torch.int64
            mm_t = torch.tensor(mag_mask, device=w_cur.device, dtype=sdt)
            o_lo = int(info["signed_min"]) + 1
            o_hi = int(info["signed_max"]) - 1
            q0 = w_tgt_ln.to(dt)
            s0 = q0.view(sdt)
            o0 = torch.where(s0 < 0, s0 ^ mm_t, s0).to(work_int)
            v0 = q0.float()
            diff_sr = w_tgt_ln - v0
            dir_s = torch.where(diff_sr > 0.0, 1, torch.where(diff_sr < 0.0, -1, 0)).to(work_int)
            o1 = (o0 + dir_s).clamp(o_lo, o_hi).to(sdt)
            v1 = torch.where(o1 < 0, o1 ^ mm_t, o1).view(dt).float()
            denom = (v1 - v0).abs().clamp_min(1e-30)
            prob = (diff_sr.abs() / denom).clamp(0.0, 1.0)
            e_w_new = (1.0 - prob) * v0 + prob * v1
            return e_w_new - w_cur, clip_frac

        tables = self._get_device_tables(w_cur.device)
        w_eff_dt: torch.dtype = st.get("float_dtype", self.float_dtype)
        w_eff_sdt: torch.dtype = st.get("signed_dtype", self.signed_dtype)
        w_eff_wb: int = int(st.get("word_bits", self.word_bits))
        w_eff_mm: int = int(st.get("mag_mask", self._mag_mask))
        work_int = torch.int32 if w_eff_wb <= 16 else torch.int64
        mag_mask_t = (
            tables["fp16_mag_mask_t"]  # type: ignore[assignment]
            if (w_eff_dt == torch.float16 and self.word_bits != 16)
            else tables["mag_mask_t"]  # type: ignore[assignment]
        )
        if not isinstance(mag_mask_t, Tensor) or mag_mask_t.dtype != w_eff_sdt:
            mag_mask_t = torch.tensor(w_eff_mm, device=w_cur.device, dtype=w_eff_sdt)
        scale = float(st["scale"])
        lim = float(st["lim"])
        ord_min = int(st["ord_min"])
        ord_max = int(st["ord_max"])
        rs = st.get("row_shift") if param.ndim == 2 else None

        def _chunk_expected(wc_s: Tensor, dw_s: Tensor, rs_s: Tensor | None) -> tuple[Tensor, int]:
            sc_s = (scale * torch.exp2(rs_s.float())).unsqueeze(1) if rs_s is not None else None
            wt_s = wc_s + dw_s
            if sc_s is not None:
                raw_scaled = wt_s / sc_s
                st_t = raw_scaled.clamp(-lim, lim)
                wt_c = st_t * sc_s
            elif scale != 1.0:
                raw_scaled = wt_s / scale
                st_t = raw_scaled.clamp(-lim, lim)
                wt_c = st_t * scale
            else:
                raw_scaled = wt_s
                st_t = raw_scaled.clamp(-lim, lim)
                wt_c = st_t
            n_clip = int((raw_scaled.abs() > lim).sum().item())
            q0 = st_t.to(w_eff_dt)
            s0 = q0.view(w_eff_sdt)
            o0 = torch.where(s0 < 0, s0 ^ mag_mask_t, s0).to(work_int)
            v0 = q0.float() * sc_s if sc_s is not None else (q0.float() * scale if scale != 1.0 else q0.float())
            diff_sr = wt_c - v0
            dir_s = torch.where(diff_sr > 0.0, 1, torch.where(diff_sr < 0.0, -1, 0)).to(work_int)
            o1 = (o0 + dir_s).clamp(ord_min, ord_max).to(w_eff_sdt)
            v1 = torch.where(o1 < 0, o1 ^ mag_mask_t, o1).view(w_eff_dt).float()
            if sc_s is not None:
                v1 = v1 * sc_s
            elif scale != 1.0:
                v1 = v1 * scale
            prob = (diff_sr.abs() / (v1 - v0).abs().clamp_min(1e-30)).clamp(0.0, 1.0)
            e_w_new = (1.0 - prob) * v0 + prob * v1
            return e_w_new - wc_s, n_clip

        n_tot = max(int(w_cur.numel()), 1)
        if w_cur.ndim == 2 and int(w_cur.shape[0]) > 8192:
            n0 = int(w_cur.shape[0])
            out = torch.empty_like(w_cur, dtype=torch.float32)
            clip_tot = 0
            for r0 in range(0, n0, 8192):
                r1 = min(n0, r0 + 8192)
                e_c, nc = _chunk_expected(
                    w_cur[r0:r1],
                    delta_w[r0:r1],
                    rs[r0:r1] if rs is not None else None,
                )
                out[r0:r1] = e_c
                clip_tot += nc
            return out, float(clip_tot) / float(n_tot)
        e_out, nc_tot = _chunk_expected(w_cur, delta_w, rs)
        return e_out, float(nc_tot) / float(n_tot)

    def _expected_round_var_for_delta(self, param: nn.Parameter, w_cur: Tensor, delta_w: Tensor) -> float:
        st = self.state.get(param)
        if st is None or "storage" not in st:
            return 0.0
        dev = w_cur.device
        tables = self._get_device_tables(dev)
        w_eff_dt: torch.dtype = st.get("float_dtype", self.float_dtype)
        w_eff_sdt: torch.dtype = st.get("signed_dtype", self.signed_dtype)
        w_eff_wb: int = int(st.get("word_bits", self.word_bits))
        mag_mask_t: Tensor = (
            tables["fp16_mag_mask_t"]  # type: ignore[assignment]
            if (w_eff_dt == torch.float16 and self.word_bits != 16)
            else tables["mag_mask_t"]  # type: ignore[assignment]
        )
        if not isinstance(mag_mask_t, Tensor) or mag_mask_t.dtype != w_eff_sdt:
            mag_mask_t = torch.tensor(int(st.get("mag_mask", self._mag_mask)), device=dev, dtype=w_eff_sdt)
        work_int = torch.int32 if w_eff_wb <= 16 else torch.int64
        scale = float(st["scale"])
        lim = float(st["lim"])
        ord_min = int(st["ord_min"])
        ord_max = int(st["ord_max"])
        rs = st.get("row_shift") if param.ndim == 2 else None
        if w_cur.ndim == 2 and int(w_cur.shape[0]) > 8192:
            n0 = int(w_cur.shape[0])
            var_tot = 0.0
            for r0 in range(0, n0, 8192):
                r1 = min(n0, r0 + 8192)
                sc_s = (
                    (scale * torch.exp2(rs[r0:r1].float())).unsqueeze(1)
                    if rs is not None
                    else None
                )
                w_tgt_s = w_cur[r0:r1] + delta_w[r0:r1]
                if sc_s is not None:
                    st_t = (w_tgt_s / sc_s).clamp(-lim, lim)
                    wt_c = st_t * sc_s
                elif scale != 1.0:
                    st_t = (w_tgt_s / scale).clamp(-lim, lim)
                    wt_c = st_t * scale
                else:
                    st_t = w_tgt_s.clamp(-lim, lim)
                    wt_c = st_t
                q0 = st_t.to(w_eff_dt)
                s0 = q0.view(w_eff_sdt)
                o0 = torch.where(s0 < 0, s0 ^ mag_mask_t, s0).to(work_int)
                v0 = q0.float() * sc_s if sc_s is not None else (q0.float() * scale if scale != 1.0 else q0.float())
                diff_sr = wt_c - v0
                dir_s = torch.where(diff_sr > 0.0, 1, torch.where(diff_sr < 0.0, -1, 0)).to(work_int)
                o1 = (o0 + dir_s).clamp(ord_min, ord_max).to(w_eff_sdt)
                q1 = torch.where(o1 < 0, o1 ^ mag_mask_t, o1).view(w_eff_dt)
                v1 = q1.float() * sc_s if sc_s is not None else (q1.float() * scale if scale != 1.0 else q1.float())
                step_w = (v1 - v0).abs()
                d_abs = diff_sr.abs().clamp_max(step_w)
                var_tot += float((d_abs * (step_w - d_abs).clamp_min(0.0)).sum().item())
            return var_tot
        scale_t = (scale * torch.exp2(rs.float())).unsqueeze(1) if rs is not None else None

        w_tgt = w_cur + delta_w
        if scale_t is not None:
            st_tgt = (w_tgt / scale_t).clamp(-lim, lim)
            wt_clamped = st_tgt * scale_t
        elif scale != 1.0:
            st_tgt = (w_tgt / scale).clamp(-lim, lim)
            wt_clamped = st_tgt * scale
        else:
            st_tgt = w_tgt.clamp(-lim, lim)
            wt_clamped = st_tgt
        q0 = st_tgt.to(w_eff_dt)
        s0 = q0.view(w_eff_sdt)
        o0 = torch.where(s0 < 0, s0 ^ mag_mask_t, s0).to(work_int)
        v0 = q0.float() * scale_t if scale_t is not None else (q0.float() * scale if scale != 1.0 else q0.float())
        diff_sr = wt_clamped - v0
        dir_s = torch.where(diff_sr > 0.0, 1, torch.where(diff_sr < 0.0, -1, 0)).to(work_int)
        o1 = (o0 + dir_s).clamp(ord_min, ord_max).to(w_eff_sdt)
        q1 = torch.where(o1 < 0, o1 ^ mag_mask_t, o1).view(w_eff_dt)
        v1 = q1.float() * scale_t if scale_t is not None else (q1.float() * scale if scale != 1.0 else q1.float())
        step_w = (v1 - v0).abs()
        d_abs = diff_sr.abs().clamp_max(step_w)
        return float((d_abs * (step_w - d_abs).clamp_min(0.0)).sum().item())

    def _compute_linear_pre_delta(
        self,
        idx: int,
        layer: nn.Linear,
        w_cur: Tensor,
        g_ascent: Tensor,
        *,
        lr: float,
        weight_decay: float,
        row_rms_norm: bool,
        rms_div: float,
        use_ortho: bool,
        ortho_step_scale: float = 1.0,
    ) -> Tensor:
        """Non-destructively compute pre-rounding ``delta_w`` for ``layer.weight`` given ascent grad."""
        w_st = self.state[layer.weight]
        o_d, i_d = int(layer.out_features), int(layer.in_features)
        gf_asc = g_ascent.to(device=w_cur.device, dtype=torch.float32)

        if use_ortho:
            g_o = metal_newton_schulz_ortho(gf_asc, ns_steps=self.ns_steps)
            aspect = math.sqrt(max(1.0, float(o_d) / max(float(i_d), 1.0)))
            lr_use = float(lr) * 0.22 * aspect * float(ortho_step_scale)
            sc_cap = self._current_step_cap()
            if sc_cap is not None and "w_max" in w_st:
                eff_max = float(sc_cap) * float(w_st["w_max"]) * math.sqrt(float(max(o_d, i_d)))
                lr_use = min(lr_use, eff_max)
            elif int(w_st.get("word_bits", self.word_bits)) == 8 and w_st.get("row_shift") is None:
                eff_max = 0.12 * float(w_st["scale"]) * 448.0 * math.sqrt(float(max(o_d, i_d)))
                lr_use = min(lr_use, eff_max)
            delta_w = lr_use * g_o
            if weight_decay > 0.0:
                delta_w = delta_w - (float(lr) * float(weight_decay)) * w_cur
            return delta_w

        eff_row_rms = row_rms_norm or (self.ortho_mode and self.act_cache_mode != "bit1")
        if self._is_canonical_apollo_mode:
            if w_st.get("ap_canonical"):
                step_zero = int(w_st.get("ap_step", 0))
                rk_ap = int(self.apollo_rank)
                ap_right = bool(w_st["ap_right"])
                norm_dim = int(w_st["ap_norm_dim"])
                ch_ax = int(w_st["ap_ch_axis"])
                seed_ep = apollo_epoch_seed(int(w_st["ap_seed"]), step_zero, self.apollo_update_proj_gap)
                if ap_right:
                    p_f = apollo_gaussian_proj(i_d, rk_ap, seed_ep, gf_asc.device, torch.float32, rk_ap)
                    r_t = -(gf_asc @ p_f)
                else:
                    p_f = apollo_gaussian_proj(o_d, rk_ap, seed_ep, gf_asc.device, torch.float32, rk_ap)
                    r_t = -(p_f.T @ gf_asc)
                s_raw, bias_mult = apollo_lowrank_scale_from_projected(
                    r_t,
                    w_st["ap_m"],
                    w_st["ap_v"],
                    step_one_idx=step_zero + 1,
                    eps=float(self.apollo_eps),
                    scale_type=self.apollo_scale_type,
                    norm_dim=norm_dim,
                    correct_bias=True,
                    dry_run=True,
                    moment_sr=self._apollo_moment_sr,
                )
                sqrt_sc = math.sqrt(max(float(self.apollo_scale), 0.0)) if float(self.apollo_scale) != 1.0 else 1.0
                if s_raw.numel() == 1:
                    sg = (-gf_asc) * s_raw.reshape(1, 1)
                elif ch_ax == 0:
                    sg = (-gf_asc) * s_raw.unsqueeze(1)
                else:
                    sg = (-gf_asc) * s_raw.unsqueeze(0)
                if self.apollo_scale_front and sqrt_sc != 1.0:
                    sg = sg * sqrt_sc
                if not self.apollo_disable_nl:
                    lim_t = apollo_apply_fira_nl(
                        torch.linalg.vector_norm(sg),
                        w_st.get("ap_nl_prev"),
                        nl_gamma=self.apollo_nl_gamma,
                        disable_nl=False,
                        dry_run=True,
                    )
                    sg = sg / lim_t
                if (not self.apollo_scale_front) and sqrt_sc != 1.0:
                    sg = sg * sqrt_sc
                u_raw = -(bias_mult * sg)
                eff_row_rms = False
            elif w_st.get("adam_canonical"):
                t_ad = int(w_st.get("adam_step", 0)) + 1
                return apollo_regular_adamw_update(
                    -gf_asc,
                    w_st["adam_m"],
                    w_st["adam_v"],
                    step_one_idx=t_ad,
                    lr=float(lr),
                    weight_decay=float(weight_decay),
                    w_cur=w_cur,
                    eps=float(self.apollo_eps),
                    apply_wd=True,
                    m_sign=-1.0,
                    dry_run=True,
                    moment_sr=self._apollo_moment_sr,
                )
            else:
                u_raw = gf_asc
        elif self._is_sketch_trust_mode and "ap_v" in w_st:
            t_ap = int(w_st.get("ap_step", 0)) + 1
            rk_ap = int(self.apollo_rank)
            is_mini_ap = bool(w_st.get("ap_mini", False))
            is_vocab_ap = bool(w_st.get("ap_vocab_rms", w_st.get("ap_is_vocab", False)))
            ap_seed_use = (
                (int(w_st["ap_seed"]) + t_ap * 1000003) & 0x7FFFFFFF
                if is_mini_ap
                else int(w_st["ap_seed"])
            )
            if bool(w_st["ap_left"]):
                p_f = self._stateless_apollo_proj(
                    o_d, rk_ap, ap_seed_use, gf_asc.device, torch.float32, 1.0 / math.sqrt(float(rk_ap))
                )
                g_sub = (gf_asc.T @ p_f).T
                ch_ax = 1
            else:
                p_f = self._stateless_apollo_proj(
                    i_d, rk_ap, ap_seed_use, gf_asc.device, torch.float32, 1.0 / math.sqrt(float(rk_ap))
                )
                g_sub = (gf_asc @ p_f).T
                ch_ax = 0
            s_vec = self._apply_apollo_scale_rules(
                g_sub,
                w_st,
                rk=rk_ap,
                d_proj=int(w_st["ap_d_proj"]),
                total_elems=max(o_d * i_d, 1),
                lr=float(lr),
                is_vocab=is_vocab_ap,
                is_mini=is_mini_ap,
                dry_run=True,
            )
            u_raw = gf_asc * (s_vec.unsqueeze(1) if ch_ax == 0 else s_vec.unsqueeze(0))
            eff_row_rms = False
        elif self.channel_adapt_mode == "adamw" and "adam_m" in w_st:
            t_ad = int(w_st.get("adam_step", 0)) + 1
            bc1 = 1.0 - 0.9 ** t_ad
            bc2 = 1.0 - 0.999 ** t_ad
            if o_d > 8192:
                delta_w = torch.empty_like(w_cur)
                adam_m_t = w_st["adam_m"]
                adam_v_t = w_st["adam_v"]
                m_dt = adam_m_t.dtype
                v_dt = adam_v_t.dtype
                apply_cap = self._should_apply_row_step_cap()
                sc_cap = self._current_step_cap() if apply_cap else None
                use_cap = apply_cap and (sc_cap is not None) and (float(sc_cap) > 0.0)
                lo_w, hi_w = self._w_rms_bounds(i_d) if use_cap else (0.0, 0.0)
                wd_mult = float(lr) * float(weight_decay)
                for r0 in range(0, o_d, 8192):
                    r1 = min(r0 + 8192, o_d)
                    g_c = gf_asc[r0:r1]
                    mf_c = adam_m_t[r0:r1].float() * 0.9 + g_c * 0.1
                    vf_c = adam_v_t[r0:r1].float() * 0.999 + (g_c * g_c) * 0.001
                    if m_dt != torch.float32:
                        mf_c = mf_c.to(m_dt).float()
                        vf_c = vf_c.to(v_dt).float()
                    mh_c = mf_c / bc1
                    vh_c = vf_c / bc2
                    u_c = mh_c / (vh_c.sqrt() + 1e-5)
                    if use_cap:
                        assert sc_cap is not None
                        w_c = w_cur[r0:r1]
                        w_rms_c = w_c.square().mean(dim=1, keepdim=True).sqrt().clamp(lo_w, hi_w)
                        cur_rms_c = float(lr) * u_c.square().mean(dim=1, keepdim=True).sqrt()
                        max_rms_c = float(sc_cap) * w_rms_c
                        u_c = u_c * torch.where(
                            cur_rms_c > max_rms_c,
                            max_rms_c / cur_rms_c.clamp_min(1e-12),
                            torch.ones_like(cur_rms_c),
                        )
                    dw_c = float(lr) * u_c
                    if weight_decay > 0.0:
                        dw_c = dw_c - wd_mult * w_cur[r0:r1]
                    delta_w[r0:r1] = dw_c
                return delta_w
            mf = w_st["adam_m"].float() * 0.9 + gf_asc * 0.1
            vf = w_st["adam_v"].float() * 0.999 + (gf_asc * gf_asc) * 0.001
            if w_st["adam_m"].dtype != torch.float32:
                mf = mf.to(w_st["adam_m"].dtype).float()
                vf = vf.to(w_st["adam_v"].dtype).float()
            mh = mf / bc1
            vh = vf / bc2
            u_raw = mh / (vh.sqrt() + 1e-5)
            eff_row_rms = False
        elif self.channel_adapt_mode == "row_rms_ema" and "ema_v" in w_st:
            t_ema = int(w_st.get("ema_step", 0)) + 1
            b2_ema = 0.95
            ema_f = w_st["ema_v"].float() * b2_ema + gf_asc.square().mean(dim=1, keepdim=True) * (1.0 - b2_ema)
            vh_ema = ema_f / (1.0 - b2_ema ** t_ema)
            lo_w, hi_w = self._w_rms_bounds(i_d)
            w_rms = w_cur.square().mean(dim=1, keepdim=True).sqrt().clamp(lo_w, hi_w)
            tgt_r = w_rms / float(rms_div)
            fl_r = tgt_r * (1.0 / 5.5)
            u_raw = gf_asc * (tgt_r * torch.rsqrt(vh_ema + fl_r.square() + 1e-12))
            eff_row_rms = False
        else:
            u_raw = gf_asc

        if eff_row_rms:
            r_rms = u_raw.square().mean(dim=1, keepdim=True).sqrt()
            lo_w, hi_w = self._w_rms_bounds(i_d)
            w_rms = w_cur.square().mean(dim=1, keepdim=True).sqrt().clamp(lo_w, hi_w)
            tgt_r = w_rms / float(rms_div)
            fl_r = tgt_r * (1.0 / 5.5)
            u_raw = u_raw * (tgt_r * torch.rsqrt(r_rms.square() + fl_r.square() + 1e-12))

        if self._should_apply_row_step_cap():
            sc_cap = self._current_step_cap()
            if sc_cap is not None and float(sc_cap) > 0.0:
                lo_w, hi_w = self._w_rms_bounds(i_d)
                w_rms = w_cur.square().mean(dim=1, keepdim=True).sqrt().clamp(lo_w, hi_w)
                cur_rms = float(lr) * u_raw.square().mean(dim=1, keepdim=True).sqrt()
                max_rms = float(sc_cap) * w_rms
                u_raw = u_raw * torch.where(
                    cur_rms > max_rms,
                    max_rms / cur_rms.clamp_min(1e-12),
                    torch.ones_like(cur_rms),
                )

        delta_w = float(lr) * u_raw
        if weight_decay > 0.0:
            delta_w = delta_w - (float(lr) * float(weight_decay)) * w_cur
        return delta_w

    @torch.no_grad()
    def iter_pre_rounding_updates(
        self,
        xb: Tensor,
        yb: Tensor,
    ) -> Iterator[dict[str, Any]]:
        """Non-destructively yield per-parameter ``g_sr_descent`` and ``u_sr_pre`` across all params.

        Evaluates exact pre-rounding updates against live optimizer moments (``dry_run=True``)
        across ``Linear`` weights, ``Linear`` biases, untied ``Embedding`` weights, and
        ``LayerNorm`` affine parameters, cleaning all transient caches on completion.
        """
        was_tr = self.model.training
        was_cap = self._capture_enabled
        orig_pm = self.parallel_mode
        orig_sr = self.skip_recompute
        orig_can_sr = self._can_skip_recompute
        dev = xb.device
        lr = float(self.param_groups[0]["lr"])
        wd = float(self.param_groups[0]["weight_decay"])

        try:
            self.model.train()
            self._capture_enabled = True
            self.parallel_mode = "none"
            self.skip_recompute = False
            self._can_skip_recompute = False
            self._cache.clear()
            self._emb_cache.clear()
            self._ln_rstd_cache.clear()
            self._skip_boundary_cache.clear()
            self._precomputed_emb_errors.clear()
            self._pending_ln_grads.clear()
            self._layer_bias_grads.clear()
            self._step_sdfa_sub_cache = None

            lg_sr = (
                self.model(xb, use_cache=False).logits
                if _is_gpt_neox_causal_lm(self.model)
                else self.model(xb)
            )
            lg_2d = lg_sr.reshape(-1, lg_sr.shape[-1])
            e_out, target_oh_f = self._prepare_targets_and_e_out(lg_2d, yb)
            del lg_sr, lg_2d

            lerrs, row_rms_layers, rms_div = self._compute_structured_errors(
                e_out, logits_f=None, target_oh_f=target_oh_f, update_surrogates=False
            )
            sdfa_sub_lerrs: dict[int, Tensor] = {}
            if (
                not lerrs
                and self.stateless_feedback
                and self.feedback_mode == "dfa_sign"
                and self.sdfa_subspace_dim is not None
                and int(e_out.shape[1]) > max(2048, 2 * int(self.sdfa_subspace_dim))
            ):
                e_out_h = (
                    e_out * (1.0 / math.sqrt(max(float(e_out.shape[-1]), 1.0)))
                    if self.error_mode == "mse"
                    else e_out
                )
                e_sub_pre = self._project_sdfa_subspace(e_out_h, torch.float32)
                sdfa_sub_lerrs = self._subspace_dfa_hidden_errors(
                    e_sub_pre, list(range(len(self.layers) - 1)), torch.float32
                )
                del e_sub_pre

            for idx, layer in enumerate(self.layers):
                lname = self._layer_names[idx]
                w_name = f"{lname}.weight"
                if idx in lerrs:
                    e_l = lerrs.pop(idx).float()
                elif idx == len(self.layers) - 1:
                    e_l = e_out.float()
                elif idx in sdfa_sub_lerrs:
                    e_l = sdfa_sub_lerrs.pop(idx).float()
                else:
                    e_l = self._dfa_proj(idx, e_out, layer.out_features, torch.float32)
                    e_l = self._apply_gate(e_l, self._gate_from_cache(self._cache, layer, dev), torch.float32)

                x_c = self._cache[layer][0] if layer in self._cache else None
                is_tok_sp = x_c is not None and bool(getattr(x_c, "_ap_is_token_ids", False))
                o_d, i_d = int(layer.out_features), int(layer.in_features)
                use_ortho_l = self._layer_use_ortho(layer)
                is_rr = idx in row_rms_layers

                if x_c is None:
                    g_sr_asc = torch.zeros((o_d, i_d), device=dev, dtype=torch.float32)
                elif is_tok_sp:
                    tok_ids = x_c.long().reshape(-1)
                    n_rows_t = max(int(tok_ids.shape[0]), 1)
                    u_t, inv_t = torch.unique(tok_ids, return_inverse=True)
                    g_u = torch.zeros((int(u_t.numel()), o_d), device=dev, dtype=torch.float32)
                    g_u.index_add_(0, inv_t, e_l)
                    tok_sc = float(getattr(x_c, "_ap_token_scale", 1.0))
                    g_sr_asc = torch.zeros((o_d, i_d), device=dev, dtype=torch.float32)
                    g_sr_asc[:, u_t] = g_u.T * (tok_sc / float(n_rows_t))
                else:
                    if self.channel_adapt_mode == "col_rms_zero" and not use_ortho_l:
                        x_tmp = self._decode_x_cached(x_c, torch.float32)
                        c_rms = x_tmp.square().mean(dim=0, keepdim=True).sqrt().clamp_min(1e-4)
                        c_gain = (c_rms.mean() / c_rms).sqrt().clamp(0.33, 3.0)
                        x_f = x_tmp * c_gain
                    else:
                        x_f = self._unpack_x_from_cache(self._cache, layer, torch.float32)
                        assert x_f is not None
                    g_sr_asc = (e_l.T @ x_f) / max(float(e_l.shape[0]), 1.0)
                    del x_f
                self._cache.pop(layer, None)
                del x_c

                w_cur = self._effective_param_f32(layer.weight)
                delta_w = self._compute_linear_pre_delta(
                    idx,
                    layer,
                    w_cur,
                    g_sr_asc,
                    lr=lr,
                    weight_decay=wd,
                    row_rms_norm=is_rr,
                    rms_div=rms_div,
                    use_ortho=use_ortho_l,
                )
                rvar_w = self._expected_round_var_for_delta(layer.weight, w_cur, delta_w)

                def _oracle_lin(
                    g_bp_desc: Tensor,
                    _idx=idx,
                    _lyr=layer,
                    _w=w_cur,
                    _rr=is_rr,
                    _rd=rms_div,
                    _uo=use_ortho_l,
                ) -> Tensor:
                    return self._compute_linear_pre_delta(
                        _idx,
                        _lyr,
                        _w,
                        -g_bp_desc,
                        lr=lr,
                        weight_decay=wd,
                        row_rms_norm=_rr,
                        rms_div=_rd,
                        use_ortho=_uo,
                    )

                yield {
                    "name": w_name,
                    "category": self._param_category(w_name, layer.weight),
                    "param": layer.weight,
                    "w_cur": w_cur,
                    "g_sr_descent": -g_sr_asc,
                    "u_sr_pre": delta_w,
                    "expected_round_var": rvar_w,
                    "oracle_fn": _oracle_lin,
                }
                del w_cur, delta_w, g_sr_asc

                if layer.bias is not None:
                    b_name = f"{lname}.bias"
                    b_cur = self._effective_param_f32(layer.bias)
                    g_b_asc = (
                        self._layer_bias_grads[idx].float()
                        if idx in self._layer_bias_grads
                        else e_l.mean(dim=0)
                    )
                    b_st = self.state[layer.bias]

                    def _bias_pre(
                        g_asc: Tensor,
                        _b_cur=b_cur,
                        _b_st=b_st,
                        _rr=is_rr or (self.ortho_mode and self.act_cache_mode != "bit1" and not use_ortho_l),
                        _uo=use_ortho_l,
                    ) -> Tensor:
                        ga = g_asc.to(device=_b_cur.device, dtype=torch.float32)
                        if "b_adam_m" in _b_st:
                            t_b = int(_b_st.get("b_adam_step", 0)) + 1
                            mf_b = _b_st["b_adam_m"].float() * 0.9 + ga * 0.1
                            vf_b = _b_st["b_adam_v"].float() * 0.999 + (ga * ga) * 0.001
                            if _b_st["b_adam_m"].dtype != torch.float32 and not self._apollo_moment_sr:
                                mf_b = mf_b.to(_b_st["b_adam_m"].dtype).float()
                                vf_b = vf_b.to(_b_st["b_adam_v"].dtype).float()
                            if self._is_canonical_apollo_mode:
                                sm_b = math.sqrt(1.0 - 0.999 ** t_b) / (1.0 - 0.9 ** t_b)
                                return (lr * sm_b) * (mf_b / (vf_b.sqrt() + float(self.apollo_eps)))
                            mh_b = mf_b / (1.0 - 0.9 ** t_b)
                            vh_b = vf_b / (1.0 - 0.999 ** t_b)
                            return lr * (mh_b / (vh_b.sqrt() + 1e-6))
                        if _uo:
                            return lr * (ga * torch.rsqrt(ga.square().mean() + 1e-4) * 0.15)
                        if _rr:
                            return (lr * 0.5) * ga
                        return lr * ga

                    delta_b = _bias_pre(g_b_asc)
                    rvar_b = self._expected_round_var_for_delta(layer.bias, b_cur, delta_b)
                    yield {
                        "name": b_name,
                        "category": "bias",
                        "param": layer.bias,
                        "w_cur": b_cur,
                        "g_sr_descent": -g_b_asc,
                        "u_sr_pre": delta_b,
                        "expected_round_var": rvar_b,
                        "oracle_fn": lambda gb, _fn=_bias_pre: _fn(-gb),
                    }
                    del b_cur, delta_b, g_b_asc

            # Untied embeddings
            e_out_hid_emb = (
                e_out * (1.0 / math.sqrt(max(float(e_out.shape[-1]), 1.0)))
                if self.error_mode == "mse"
                else e_out
            )
            for ei, emb in enumerate(self._untied_embeddings):
                if emb not in self._emb_cache:
                    continue
                ename = f"{self._untied_embedding_names[ei]}.weight"
                tok_ids, _ = self._emb_cache[emb]
                n_toks = int(tok_ids.shape[0])
                v_e, d_e = int(emb.num_embeddings), int(emb.embedding_dim)
                pre_e = self._precomputed_emb_errors.get(emb)
                if pre_e is not None and int(pre_e.shape[0]) == n_toks:
                    e_emb = pre_e.float()
                else:
                    slot_idx = self._emb_to_slot[emb]
                    b_rows = int(e_out_hid_emb.shape[0])
                    if n_toks == b_rows:
                        src_e = e_out_hid_emb
                    elif n_toks > b_rows and b_rows > 0 and n_toks % b_rows == 0:
                        src_e = e_out_hid_emb.repeat_interleave(n_toks // b_rows, dim=0)
                    elif b_rows > n_toks and n_toks > 0 and b_rows % n_toks == 0:
                        src_e = e_out_hid_emb.view(n_toks, b_rows // n_toks, -1).mean(dim=1)
                    else:
                        src_e = e_out_hid_emb[:n_toks]
                    seed_e = (self.seed + 1009 * slot_idx + 17) & 0x7FFFFFFF
                    v_out = int(src_e.shape[-1])
                    if (
                        src_e.device.type == "mps"
                        and is_metal_available()
                        and self.use_metal_kernel
                        and self.feedback_mode in ("local_jacobian", "dfa_sign", "drtp_sign")
                    ):
                        e_emb = metal_stateless_dfa_gate(
                            src_e,
                            torch.empty(0, device=src_e.device, dtype=torch.bool),
                            out_features=d_e,
                            seed_layer=seed_e,
                            gate_mode="none",
                            leaky_slope=self.leaky_slope,
                        ).float()
                    elif v_out <= 4096:
                        p_mat = self._stateless_rademacher(
                            v_out,
                            d_e,
                            seed_e,
                            src_e.device,
                            torch.float32,
                            1.0 / math.sqrt(max(float(d_e), 1.0)),
                        )
                        e_emb = src_e.float() @ p_mat
                    else:
                        e_emb = _project_vocab_to_subspace(src_e, d_e, seed_e, torch.float32)
                u_toks, inv = torch.unique(tok_ids.long(), return_inverse=True)
                g_u = torch.zeros((int(u_toks.numel()), d_e), device=dev, dtype=torch.float32)
                g_u.index_add_(0, inv, e_emb)
                g_rows = g_u * (1.0 / max(float(n_toks), 1.0))
                g_emb_asc = torch.zeros((v_e, d_e), device=dev, dtype=torch.float32)
                g_emb_asc[u_toks] = g_rows

                ew_st = self.state[emb.weight]
                w_cur_e = self._effective_param_f32(emb.weight)

                def _emb_pre(
                    g_asc_full: Tensor,
                    _ew=emb.weight,
                    _ew_st=ew_st,
                    _w_cur=w_cur_e,
                    _u_toks=u_toks,
                    _v_e=v_e,
                    _d_e=d_e,
                    _rms_div=rms_div,
                ) -> Tensor:
                    ga = g_asc_full.to(device=dev, dtype=torch.float32)
                    if _ew_st.get("adam_dense"):
                        t_ad = int(_ew_st.get("adam_step", 0)) + 1
                        return apollo_regular_adamw_update(
                            -ga,
                            _ew_st["adam_m"],
                            _ew_st["adam_v"],
                            step_one_idx=t_ad,
                            lr=lr,
                            weight_decay=wd,
                            w_cur=_w_cur,
                            eps=float(self.apollo_eps),
                            apply_wd=True,
                            m_sign=-1.0,
                            dry_run=True,
                            moment_sr=self._apollo_moment_sr,
                        )
                    if _ew_st.get("ap_canonical"):
                        step_z = int(_ew_st.get("ap_step", 0))
                        rk_e = int(self.apollo_rank)
                        ap_right_e = bool(_ew_st["ap_right"])
                        seed_ep_e = apollo_epoch_seed(int(_ew_st["ap_seed"]), step_z, self.apollo_update_proj_gap)
                        if ap_right_e:
                            p_d = apollo_gaussian_proj(_d_e, rk_e, seed_ep_e, dev, torch.float32, rk_e)
                            r_t_e = -(ga @ p_d)
                            del p_d
                        else:
                            p_v = apollo_gaussian_proj(_v_e, rk_e, seed_ep_e, dev, torch.float32, rk_e)
                            r_t_e = -(p_v.T @ ga)
                            del p_v
                        s_raw_e, b_mult_e = apollo_lowrank_scale_from_projected(
                            r_t_e,
                            _ew_st["ap_m"],
                            _ew_st["ap_v"],
                            step_one_idx=step_z + 1,
                            eps=float(self.apollo_eps),
                            scale_type=self.apollo_scale_type,
                            norm_dim=int(_ew_st["ap_norm_dim"]),
                            correct_bias=True,
                            dry_run=True,
                            moment_sr=self._apollo_moment_sr,
                        )
                        sqrt_sc_e = math.sqrt(max(float(self.apollo_scale), 0.0)) if float(self.apollo_scale) != 1.0 else 1.0
                        if s_raw_e.numel() == 1:
                            sg_e = (-ga) * s_raw_e.reshape(1, 1)
                        elif int(_ew_st["ap_ch_axis"]) == 0:
                            sg_e = (-ga) * s_raw_e.unsqueeze(1)
                        else:
                            sg_e = (-ga) * s_raw_e.unsqueeze(0)
                        if self.apollo_scale_front and sqrt_sc_e != 1.0:
                            sg_e = sg_e * sqrt_sc_e
                        if not self.apollo_disable_nl:
                            lim_e = apollo_apply_fira_nl(
                                torch.linalg.vector_norm(sg_e),
                                _ew_st.get("ap_nl_prev"),
                                nl_gamma=self.apollo_nl_gamma,
                                disable_nl=False,
                                dry_run=True,
                            )
                            sg_e = sg_e / lim_e
                        if (not self.apollo_scale_front) and sqrt_sc_e != 1.0:
                            sg_e = sg_e * sqrt_sc_e
                        dw_e = -(lr * b_mult_e) * sg_e
                        if wd > 0.0:
                            dw_e = dw_e - (lr * wd) * _w_cur
                        return dw_e
                    # Legacy sparse-row modes (sketch_trust, adamw, row_rms)
                    g_act = ga[_u_toks]
                    w_act = _w_cur[_u_toks]
                    w_rms_lo, w_rms_hi = self._w_rms_bounds(_d_e)
                    w_rms = w_act.square().mean(dim=1, keepdim=True).sqrt().clamp(w_rms_lo, w_rms_hi)
                    if self._is_sketch_trust_mode and "ap_v" in _ew_st:
                        t_e = int(_ew_st.get("ap_step", 0)) + 1
                        rk_e = int(self.apollo_rank)
                        is_mini_e = bool(_ew_st.get("ap_mini", False))
                        is_vocab_e = bool(_ew_st.get("ap_is_vocab", False))
                        seed_e_ap = (int(_ew_st["ap_seed"]) + t_e * 1000003) & 0x7FFFFFFF if is_mini_e else int(_ew_st["ap_seed"])
                        if is_vocab_e:
                            p_d = self._stateless_apollo_proj(_d_e, rk_e, seed_e_ap, dev, torch.float32, 1.0 / math.sqrt(float(rk_e)))
                            g_sub_e = (g_act @ p_d).T
                            s_1d = self._apply_apollo_scale_rules(
                                g_sub_e, _ew_st, rk=rk_e, d_proj=int(_ew_st.get("ap_d_proj", _d_e)),
                                total_elems=max(int(_u_toks.numel()) * _d_e, 1), lr=lr, is_vocab=True, is_mini=is_mini_e, vocab_active_slice=_u_toks, dry_run=True
                            )
                            u_act = g_act * s_1d.unsqueeze(1)
                        else:
                            p_v = self._stateless_apollo_proj(_v_e, rk_e, seed_e_ap, dev, torch.float32, 1.0 / math.sqrt(float(rk_e)))
                            g_sub_e = p_v[_u_toks].T @ g_act
                            s_1d = self._apply_apollo_scale_rules(
                                g_sub_e, _ew_st, rk=rk_e, d_proj=max(int(_u_toks.numel()), 1),
                                total_elems=max(int(_u_toks.numel()) * _d_e, 1), lr=lr, is_vocab=False, is_mini=is_mini_e, dry_run=True
                            )
                            u_act = g_act * s_1d.unsqueeze(0)
                    elif self.channel_adapt_mode == "adamw" and "adam_m" in _ew_st:
                        tr_u = (_ew_st["adam_t_row"][_u_toks] + 1).float().unsqueeze(1)
                        m_f = (_ew_st["adam_m"][_u_toks].float() * 0.9 + g_act * 0.1).to(torch.bfloat16).float()
                        v_f = (_ew_st["adam_v"][_u_toks].float() * 0.999 + (g_act * g_act) * 0.001).to(torch.bfloat16).float()
                        u_act = (m_f / (1.0 - torch.pow(0.9, tr_u))) / ((v_f / (1.0 - torch.pow(0.999, tr_u))).sqrt() + 1e-5)
                    else:
                        row_rms = g_act.square().mean(dim=1, keepdim=True).sqrt()
                        target_r = w_rms / float(_rms_div)
                        floor_r = target_r * (1.0 / 5.5)
                        u_act = g_act * (target_r * torch.rsqrt(row_rms.square() + floor_r * floor_r + 1e-12))
                    if self._should_apply_row_step_cap():
                        sc_cap_e = self._current_step_cap()
                        if sc_cap_e is not None and float(sc_cap_e) > 0.0:
                            cur_step_e = lr * u_act.square().mean(dim=1, keepdim=True).sqrt()
                            max_step_e = float(sc_cap_e) * w_rms
                            u_act = u_act * torch.where(cur_step_e > max_step_e, max_step_e / cur_step_e.clamp_min(1e-12), torch.ones_like(cur_step_e))
                    dw_full = torch.zeros_like(_w_cur)
                    dw_full[_u_toks] = lr * u_act - ((lr * wd) * w_act if wd > 0.0 else 0.0)
                    return dw_full

                delta_e = _emb_pre(g_emb_asc)
                rvar_e = self._expected_round_var_for_delta(emb.weight, w_cur_e, delta_e)
                yield {
                    "name": ename,
                    "category": self._param_category(ename, emb.weight),
                    "param": emb.weight,
                    "w_cur": w_cur_e,
                    "g_sr_descent": -g_emb_asc,
                    "u_sr_pre": delta_e,
                    "expected_round_var": rvar_e,
                    "oracle_fn": lambda gb, _fn=_emb_pre: _fn(-gb),
                }
                del w_cur_e, delta_e, g_emb_asc

            # LayerNorm affine parameters
            ln_lr = lr * float(self.ln_lr_mult)
            for li, ln in enumerate(self._layernorms):
                ln_base = self._layernorm_names[li] if li < len(self._layernorm_names) else f"layernorm_{li}"
                gw, gb = self._pending_ln_grads.get(ln, (None, None))
                for p_ln, suffix, g_ln_asc, center in (
                    (ln.weight, "weight", gw, 1.0),
                    (ln.bias, "bias", gb, 0.0),
                ):
                    if p_ln is None or not ln.elementwise_affine:
                        continue
                    pname = f"{ln_base}.{suffix}"
                    w_cur_ln = p_ln.detach().float()
                    g_asc_eff = g_ln_asc.to(device=dev, dtype=torch.float32) if g_ln_asc is not None else torch.zeros_like(w_cur_ln)

                    def _ln_pre(
                        g_asc: Tensor,
                        _p_ln=p_ln,
                        _w_cur=w_cur_ln,
                        _center=center,
                    ) -> Tensor:
                        ga = g_asc.to(device=dev, dtype=torch.float32)
                        ln_st = self._ln_adam_state.get(_p_ln)
                        if ln_st is not None:
                            t_c = int(ln_st.get("step", 0)) + 1
                            mf = ln_st["m"].float() * 0.9 + ga * 0.1
                            vf = ln_st["v"].float() * 0.999 + (ga * ga) * 0.001
                            if ln_st["m"].dtype != torch.float32 and not self._apollo_moment_sr:
                                mf = mf.to(ln_st["m"].dtype).float()
                                vf = vf.to(ln_st["v"].dtype).float()
                            if self._is_canonical_apollo_mode:
                                sm = math.sqrt(1.0 - 0.999 ** t_c) / (1.0 - 0.9 ** t_c)
                                return (lr * sm) * (mf / (vf.sqrt() + float(self.apollo_eps)))
                            mh = mf / (1.0 - 0.9 ** t_c)
                            vh = vf / (1.0 - 0.999 ** t_c)
                            return lr * (mh / (vh.sqrt() + 1e-6))
                        if not self.train_layernorm:
                            return torch.zeros_like(_w_cur)
                        g_n = ga * torch.rsqrt(ga.square().mean() + 1e-4) * 0.15 - 0.01 * (_w_cur - float(_center))
                        return ln_lr * g_n

                    delta_ln = _ln_pre(g_asc_eff)
                    yield {
                        "name": pname,
                        "category": "layernorm",
                        "param": p_ln,
                        "w_cur": w_cur_ln,
                        "g_sr_descent": -g_asc_eff,
                        "u_sr_pre": delta_ln,
                        "expected_round_var": 0.0,
                        "oracle_fn": lambda gb_in, _fn=_ln_pre: _fn(-gb_in),
                    }
                    del w_cur_ln, delta_ln, g_asc_eff
        finally:
            self._cache.clear()
            self._emb_cache.clear()
            self._ln_rstd_cache.clear()
            self._skip_boundary_cache.clear()
            self._precomputed_emb_errors.clear()
            self._pending_ln_grads.clear()
            self._layer_bias_grads.clear()
            self._step_sdfa_sub_cache = None
            self.parallel_mode = orig_pm
            self.skip_recompute = orig_sr
            self._can_skip_recompute = orig_can_sr
            self._capture_enabled = was_cap
            if not was_tr:
                self.model.eval()


class SRULPOptimizer(FloatBitAPOptimizer):
    """Zero-State In-Place Stochastic-Rounded Ordered-ULP (SR-ULP) AP Optimizer.

    Pre-configured drop-in subclass of :class:`FloatBitAPOptimizer` with Route A defaults:
    - ``update_mode='stochastic_ulp'``
    - ``float_dtype='fp8'`` (or ``'fp16'`` / ``'bf16'`` / ``'fp32'``)
    - ``feedback_mode='local_jacobian'`` (uses zero-state Newton-Schulz Orthogonalized SR-ULP
      with structured local Jacobian error propagation, or automatically uses Stateless Sign-DFA
      when ``act_cache_mode='bit1'``; pass ``feedback_mode='dfa_sign'`` or
      ``'stateless_sign_dfa'`` for linear Stateless Sign-DFA, or ``'ndfa'`` / ``'ndfa_shared'``
      / ``'ndfa_rf'`` for Zero-State Nonlinear Direct Feedback Alignment)
    - ``parallel_mode='none'`` (or ``'delayed_pipeline'``, ``'block_local'``, or
      ``'streaming_block_local'`` for overlapped stream/thread block-local updates via ``forward_step``)
    - ``stateless_feedback=True`` (0 B feedback matrix)
    - ``kernel_backend='auto'`` (automatically uses fused Metal kernels on Apple Silicon MPS and
      fused Triton / CUDA C++ kernels on NVIDIA GPUs to eliminate ``(O, I)`` gradient matrices)
    - ``layer_parallel=True`` (multi-stream layer-parallel execution)
    """

    def __init__(
        self,
        model: nn.Module,
        float_dtype: torch.dtype | str = "fp8",
        lr: float = 0.08,
        weight_decay: float = 1e-4,
        error_mode: str = "softmax",
        feedback_mode: str = "local_jacobian",
        gate_mode: str = "leaky_relu",
        act_cache_mode: str = "float",
        recurrent_mode: str = "trace",
        trace_decay: float = 0.85,
        stateless_feedback: bool = True,
        kernel_backend: str = "auto",
        layer_parallel: bool = True,
        num_streams: int = 4,
        tau: float = 1.0,
        margin: float = 1.5,
        leaky_slope: float = 0.05,
        scale_mult: float = 4.0,
        bias_w_max: float = 2.0,
        ortho_mode: bool | None = None,
        ns_steps: int = 4,
        ortho_interval: int = 1,
        ortho_max_dim: int | None = 2048,
        parallel_mode: str = "none",
        pipeline_chunks: int = 4,
        block_local_size: int = 2,
        ndfa_rank: int = 64,
        ndfa_lr_mult: float = 1.5,
        ndfa_act: str = "silu",
        ndfa_granularity: str = "module",
        ndfa_ortho_mode: bool | None = None,
        ndfa_ns_steps: int | None = None,
        ndfa_head_mode: str = "auto",
        ndfa_subspace_dim: int = 256,
        act_quant_mode: str = "rtn",
        act_scale_mode: str = "none",
        act_prescale: float = 64.0,
        weight_scale_mode: str | None = None,
        rescale_interval: int = 20,
        gate_pack_mode: str | None = None,
        forward_mode: str = "auto",
        dedup_act_cache: bool = False,
        depth_forward_mode: str = "sequential",
        picard_steps: int = 2,
        picard_damping: float = 1.0,
        wmax_schedule: str = "none",
        wmax_mult_init: float | None = None,
        wmax_mult_final: float | None = None,
        anneal_steps: int = 200,
        anneal_interval: int = 4,
        step_cap_init: float | None = None,
        step_cap_final: float | None = None,
        tau_init: float | None = None,
        tau_final: float | None = None,
        train_layernorm: bool = False,
        ln_lr_mult: float = 0.08,
        boundary_rms_div_init: float | None = None,
        boundary_rms_div_final: float | None = None,
        head_refine_steps: int = 1,
        head_refine_lr_scale: float = 0.35,
        head_refine_until: float = 0.65,
        dfa_skip_alpha: float = 0.0,
        sdfa_subspace_dim: int | None = None,
        ndfa_top_anchor: bool = False,
        w_rms_scaling: str = "fan_in",
        wmax_warmup_steps: int | None = None,
        channel_adapt_mode: str = "none",
        apollo_rank: int = 4,
        train_1d_adam: bool = False,
        apollo_norm_limiter: bool = True,
        apollo_norm_growth_bound: float = 1.8,
        apollo_mini: bool = False,
        apollo_proj_dist: str = "rademacher",
        apollo_moment_dtype: str = "float32",
        apollo_dim_scale: bool = True,
        apollo_eps: float | None = None,
        apollo_scale_clamp_mode: str = "trust_abs",
        apollo_mom_trust_ratio: float = 2.5,
        apollo_layer_trust_cap: float | None = 0.08,
        apollo_mom_align: bool = True,
        apollo_row_step_cap: bool = True,
        apollo_vocab_rmsprop: bool = True,
        apollo_scale: float | None = None,
        apollo_scale_type: str | None = None,
        apollo_update_proj_gap: int = 200,
        apollo_nl_gamma: float = 1.01,
        apollo_scale_front: bool = False,
        apollo_disable_nl: bool = False,
        apollo_force_row_step_cap: bool = False,
        quant_noise_mode: str = "none",
        head_fp16: bool = False,
        td_lr: float = 2e-3,
        td_gamma: float = 0.80,
        td_rho: float = 0.85,
        td_tau_r: float = 0.45,
        td_alpha_max: float = 0.65,
        skip_hop_blocks: int = 1,
        skip_recompute: bool = False,
        seed: int = 0,
    ) -> None:
        super().__init__(
            model,
            float_dtype=float_dtype,
            update_mode="stochastic_ulp",
            error_mode=error_mode,
            feedback_mode=feedback_mode,
            gate_mode=gate_mode,
            act_cache_mode=act_cache_mode,
            recurrent_mode=recurrent_mode,
            trace_decay=trace_decay,
            lr=lr,
            weight_decay=weight_decay,
            tau=tau,
            margin=margin,
            leaky_slope=leaky_slope,
            stateless_feedback=stateless_feedback,
            use_metal_kernel=(kernel_backend != "torch"),
            kernel_backend=kernel_backend,
            layer_parallel=layer_parallel,
            num_streams=num_streams,
            scale_mult=scale_mult,
            bias_w_max=bias_w_max,
            ortho_mode=ortho_mode,
            ns_steps=ns_steps,
            ortho_interval=ortho_interval,
            ortho_max_dim=ortho_max_dim,
            parallel_mode=parallel_mode,
            pipeline_chunks=pipeline_chunks,
            block_local_size=block_local_size,
            ndfa_rank=ndfa_rank,
            ndfa_lr_mult=ndfa_lr_mult,
            ndfa_act=ndfa_act,
            ndfa_granularity=ndfa_granularity,
            ndfa_ortho_mode=ndfa_ortho_mode,
            ndfa_ns_steps=ndfa_ns_steps,
            ndfa_head_mode=ndfa_head_mode,
            ndfa_subspace_dim=ndfa_subspace_dim,
            act_quant_mode=act_quant_mode,
            act_scale_mode=act_scale_mode,
            act_prescale=act_prescale,
            weight_scale_mode=weight_scale_mode,
            rescale_interval=rescale_interval,
            gate_pack_mode=gate_pack_mode,
            forward_mode=forward_mode,
            dedup_act_cache=dedup_act_cache,
            depth_forward_mode=depth_forward_mode,
            picard_steps=picard_steps,
            picard_damping=picard_damping,
            wmax_schedule=wmax_schedule,
            wmax_mult_init=wmax_mult_init,
            wmax_mult_final=wmax_mult_final,
            anneal_steps=anneal_steps,
            anneal_interval=anneal_interval,
            step_cap_init=step_cap_init,
            step_cap_final=step_cap_final,
            tau_init=tau_init,
            tau_final=tau_final,
            train_layernorm=train_layernorm,
            ln_lr_mult=ln_lr_mult,
            boundary_rms_div_init=boundary_rms_div_init,
            boundary_rms_div_final=boundary_rms_div_final,
            head_refine_steps=head_refine_steps,
            head_refine_lr_scale=head_refine_lr_scale,
            head_refine_until=head_refine_until,
            dfa_skip_alpha=dfa_skip_alpha,
            sdfa_subspace_dim=sdfa_subspace_dim,
            ndfa_top_anchor=ndfa_top_anchor,
            w_rms_scaling=w_rms_scaling,
            wmax_warmup_steps=wmax_warmup_steps,
            channel_adapt_mode=channel_adapt_mode,
            apollo_rank=apollo_rank,
            train_1d_adam=train_1d_adam,
            apollo_norm_limiter=apollo_norm_limiter,
            apollo_norm_growth_bound=apollo_norm_growth_bound,
            apollo_mini=apollo_mini,
            apollo_proj_dist=apollo_proj_dist,
            apollo_moment_dtype=apollo_moment_dtype,
            apollo_dim_scale=apollo_dim_scale,
            apollo_eps=apollo_eps,
            apollo_scale_clamp_mode=apollo_scale_clamp_mode,
            apollo_mom_trust_ratio=apollo_mom_trust_ratio,
            apollo_layer_trust_cap=apollo_layer_trust_cap,
            apollo_mom_align=apollo_mom_align,
            apollo_row_step_cap=apollo_row_step_cap,
            apollo_vocab_rmsprop=apollo_vocab_rmsprop,
            apollo_scale=apollo_scale,
            apollo_scale_type=apollo_scale_type,
            apollo_update_proj_gap=apollo_update_proj_gap,
            apollo_nl_gamma=apollo_nl_gamma,
            apollo_scale_front=apollo_scale_front,
            apollo_disable_nl=apollo_disable_nl,
            apollo_force_row_step_cap=apollo_force_row_step_cap,
            quant_noise_mode=quant_noise_mode,
            head_fp16=head_fp16,
            td_lr=td_lr,
            td_gamma=td_gamma,
            td_rho=td_rho,
            td_tau_r=td_tau_r,
            td_alpha_max=td_alpha_max,
            skip_hop_blocks=skip_hop_blocks,
            skip_recompute=skip_recompute,
            seed=seed,
        )

