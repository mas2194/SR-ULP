"""Drop-in PyTorch layers and model conversion utilities for 1-byte FP8 & Bit-Packed AP training.

Includes:
- :class:`FP8Linear` (true 1-byte/param ``float8_e4m3fn`` linear layer with :meth:`FP8Linear.from_linear`
  and :meth:`FP8Linear.to_linear`, plus fused Metal/CUDA/Triton direct-FP8 forward GEMM)
- :class:`PackedBitLinear` (1-byte ``uint8`` / 2-byte ``uint16`` / 4-byte ``uint32`` bit-packed
  redundant thermometric popcount linear layer)
- :func:`convert_to_fp8` and :func:`convert_from_fp8` (recursively converts ``nn.Linear`` layers in
  any existing PyTorch model to/from :class:`FP8Linear`)
- :func:`convert_to_packed_bit` (recursively converts ``nn.Linear`` layers to :class:`PackedBitLinear`)
- :func:`build_fp8_mlp` and :func:`build_mlp`
"""

from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .float_ap import (
    FP8Embedding,
    FP8Linear,
    _apply_ln_bias_1ulp_compensation,
    _get_gpt_neox_head,
    _is_gpt_neox_causal_lm,
    build_fp8_mlp,
)
from .models import (
    CausalTransformer,
    LeakyRNN,
    MinGRU,
    MLPMixer,
    MixerBlock,
    ResMLP,
    ResMLPBlock,
    SequenceTransformer,
    TransformerBlock,
    VisionTransformer,
    build_causal_transformer,
    build_min_gru,
    build_mlp,
    build_mlp_mixer,
    build_res_mlp,
    build_rnn,
    build_sequence_transformer,
    build_vit,
)
from .packed_ap import (
    PACK_DTYPE_INFO,
    decode_packed_bits,
    encode_packed_bits,
    resolve_pack_dtype,
)


class PackedBitLinear(nn.Linear):
    """Bit-packed (``uint8`` / ``uint16`` / ``uint32``) redundant thermometric linear layer.

    Maintains compact bit-packed integer buffers ``packed_weight`` and ``packed_bias`` alongside
    decoded ``weight`` / ``bias`` parameters for seamless compatibility with
    :class:`PackedBoolAPOptimizer` and arbitrary PyTorch ``nn.Module`` pipelines.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        pack_dtype: torch.dtype | str = "uint8",
        encoding: str = "redundant",
        scale_mult: float = 2.5,
        bias_w_max: float = 1.0,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float16,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        dt, n_bits = resolve_pack_dtype(pack_dtype, None)
        self.pack_dtype = dt
        self.n_bits = n_bits
        self.encoding = encoding
        self.bytes_per_param = int(PACK_DTYPE_INFO[dt]["bytes_per_word"])

        with torch.no_grad():
            w_f = self.weight.data.to(torch.float32)
            self.w_max = max(
                float(scale_mult) / math.sqrt(in_features),
                2.0 * float(w_f.abs().max().item()),
            )
            denom = float(n_bits)
            self.w_scale = self.w_max / max(denom, 1.0)
            pw = encode_packed_bits(
                self.weight.data,
                self.w_scale,
                pack_dtype=dt,
                n_bits=n_bits,
                encoding=encoding,
            )
            self.register_buffer("packed_weight", pw)
            self.weight.data.copy_(
                decode_packed_bits(
                    pw,
                    self.w_scale,
                    n_bits=n_bits,
                    encoding=encoding,
                    out_dtype=dtype,
                )
            )
            self.weight.requires_grad_(False)

            if self.bias is not None:
                b_f = self.bias.data.to(torch.float32)
                self.b_max = max(float(bias_w_max), 2.0 * float(b_f.abs().max().item()))
                self.b_scale = self.b_max / max(denom, 1.0)
                pb = encode_packed_bits(
                    self.bias.data,
                    self.b_scale,
                    pack_dtype=dt,
                    n_bits=n_bits,
                    encoding=encoding,
                )
                self.register_buffer("packed_bias", pb)
                self.bias.data.copy_(
                    decode_packed_bits(
                        pb,
                        self.b_scale,
                        n_bits=n_bits,
                        encoding=encoding,
                        out_dtype=dtype,
                    )
                )
                self.bias.requires_grad_(False)
            else:
                self.b_max = float(bias_w_max)
                self.b_scale = 1.0
                self.register_buffer("packed_bias", None)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        pack_dtype: torch.dtype | str = "uint8",
        encoding: str = "redundant",
        scale_mult: float = 2.5,
        bias_w_max: float = 1.0,
    ) -> PackedBitLinear:
        """Convert an existing :class:`torch.nn.Linear` into a :class:`PackedBitLinear`."""
        if isinstance(linear, PackedBitLinear):
            return linear
        dev = linear.weight.device
        dt = (
            linear.weight.dtype
            if linear.weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
            else torch.float16
        )
        has_bias = linear.bias is not None
        out = cls(
            linear.in_features,
            linear.out_features,
            bias=has_bias,
            pack_dtype=pack_dtype,
            encoding=encoding,
            scale_mult=scale_mult,
            bias_w_max=bias_w_max,
            device=dev,
            dtype=dt,
        )
        with torch.no_grad():
            w_f = linear.weight.data.to(torch.float32)
            out.w_max = max(
                float(scale_mult) / math.sqrt(linear.in_features),
                2.0 * float(w_f.abs().max().item()),
            )
            denom = float(out.n_bits)
            out.w_scale = out.w_max / max(denom, 1.0)
            pw = encode_packed_bits(
                linear.weight.data,
                out.w_scale,
                pack_dtype=out.pack_dtype,
                n_bits=out.n_bits,
                encoding=encoding,
            )
            out.packed_weight.copy_(pw)
            out.weight.data.copy_(
                decode_packed_bits(
                    pw,
                    out.w_scale,
                    n_bits=out.n_bits,
                    encoding=encoding,
                    out_dtype=dt,
                )
            )
            if has_bias and linear.bias is not None and out.bias is not None:
                b_f = linear.bias.data.to(torch.float32)
                out.b_max = max(float(bias_w_max), 2.0 * float(b_f.abs().max().item()))
                out.b_scale = out.b_max / max(denom, 1.0)
                pb = encode_packed_bits(
                    linear.bias.data,
                    out.b_scale,
                    pack_dtype=out.pack_dtype,
                    n_bits=out.n_bits,
                    encoding=encoding,
                )
                out.packed_bias.copy_(pb)
                out.bias.data.copy_(
                    decode_packed_bits(
                        pb,
                        out.b_scale,
                        n_bits=out.n_bits,
                        encoding=encoding,
                        out_dtype=dt,
                    )
                )
        return out

    def forward(self, input: Tensor) -> Tensor:
        compute_dt = self.weight.dtype
        return F.linear(
            input.to(compute_dt),
            self.weight,
            self.bias,
        )

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, pack_dtype={self.pack_dtype}, "
            f"encoding={self.encoding!r}"
        )


def _collect_ln_bias_map(model: nn.Module) -> dict[int, Tensor]:
    """Identify ``nn.Linear`` modules immediately preceded by ``nn.LayerNorm`` with bias."""
    ln_map: dict[int, Tensor] = {}
    if _is_gpt_neox_causal_lm(model):
        gnx = model.gpt_neox  # type: ignore[attr-defined]
        head = _get_gpt_neox_head(model)
        fln = getattr(gnx, "final_layer_norm", None)
        if isinstance(fln, nn.LayerNorm) and fln.bias is not None and head is not None:
            ln_map[id(head)] = fln.bias.data
        for blk in gnx.layers:  # type: ignore[attr-defined]
            in_ln = getattr(getattr(blk, "attention", None), "__class__", None)
            _in_ln = getattr(blk, "input_layernorm", None)
            _qkv = getattr(getattr(blk, "attention", None), "query_key_value", None)
            if isinstance(_in_ln, nn.LayerNorm) and _in_ln.bias is not None and isinstance(_qkv, nn.Linear):
                ln_map[id(_qkv)] = _in_ln.bias.data
            _post_ln = getattr(blk, "post_attention_layernorm", None)
            _fc1 = getattr(getattr(blk, "mlp", None), "dense_h_to_4h", None)
            if isinstance(_post_ln, nn.LayerNorm) and _post_ln.bias is not None and isinstance(_fc1, nn.Linear):
                ln_map[id(_fc1)] = _post_ln.bias.data
            del in_ln
    for mod in model.modules():
        if isinstance(mod, nn.Sequential):
            children = list(mod.children())
            for i in range(len(children) - 1):
                c0, c1 = children[i], children[i + 1]
                if isinstance(c0, nn.LayerNorm) and c0.bias is not None and isinstance(c1, nn.Linear):
                    ln_map[id(c1)] = c0.bias.data
    return ln_map


def convert_to_fp8(
    model: nn.Module,
    *,
    scale_mult: float = 4.0,
    bias_w_max: float = 2.0,
    use_metal_forward: bool = False,
    use_fused_forward: bool | None = None,
    weight_scale_mode: str = "static_tensor",
    kernel_backend: str = "auto",
    inplace: bool = True,
    ln_bias_compensate: bool = False,
    _tied_linear_weight_ids: set[int] | None = None,
    _ln_bias_map: dict[int, Tensor] | None = None,
) -> nn.Module:
    """Recursively replace standard ``nn.Linear`` and untied ``nn.Embedding`` layers with 1-byte FP8 modules.

    Args:
        ln_bias_compensate: Opt-in 0-byte 1-ULP weight adjustment that cancels
            ``(Q_fp8 - W) @ ln.bias`` drift for models with large LayerNorm bias
            outliers (e.g., pretrained Pythia-70M). Defaults to ``False`` so models
            without large LayerNorm biases incur no variance trade-off.
    """
    fused_flag = bool(use_metal_forward) if use_fused_forward is None else bool(use_fused_forward)
    target = model if inplace else copy.deepcopy(model)
    if _tied_linear_weight_ids is None:
        _tied_linear_weight_ids = {
            id(m.weight) for m in target.modules() if isinstance(m, nn.Linear)
        }
    if _ln_bias_map is None:
        _ln_bias_map = _collect_ln_bias_map(target) if ln_bias_compensate else {}

    if isinstance(target, nn.Linear) and not isinstance(target, FP8Linear):
        orig_w_f32 = target.weight.data.to(torch.float32) if id(target) in _ln_bias_map else None
        fp8_lin = FP8Linear.from_linear(
            target,
            scale_mult=scale_mult,
            bias_w_max=bias_w_max,
            use_metal_forward=fused_flag,
            use_fused_forward=fused_flag,
            weight_scale_mode=weight_scale_mode,
            kernel_backend=kernel_backend,
        )
        if orig_w_f32 is not None:
            _apply_ln_bias_1ulp_compensation(fp8_lin, orig_w_f32, _ln_bias_map[id(target)])
        return fp8_lin
    if (
        isinstance(target, nn.Embedding)
        and not isinstance(target, FP8Embedding)
        and id(target.weight) not in _tied_linear_weight_ids
    ):
        return FP8Embedding.from_embedding(
            target,
            scale_mult=scale_mult,
            weight_scale_mode=weight_scale_mode,
        )

    for name, child in list(target.named_children()):
        if isinstance(child, nn.Linear) and not isinstance(child, FP8Linear):
            orig_w_f32 = child.weight.data.to(torch.float32) if id(child) in _ln_bias_map else None
            fp8_child = FP8Linear.from_linear(
                child,
                scale_mult=scale_mult,
                bias_w_max=bias_w_max,
                use_metal_forward=fused_flag,
                use_fused_forward=fused_flag,
                weight_scale_mode=weight_scale_mode,
                kernel_backend=kernel_backend,
            )
            if orig_w_f32 is not None:
                _apply_ln_bias_1ulp_compensation(fp8_child, orig_w_f32, _ln_bias_map[id(child)])
            setattr(target, name, fp8_child)
        elif (
            isinstance(child, nn.Embedding)
            and not isinstance(child, FP8Embedding)
            and id(child.weight) not in _tied_linear_weight_ids
        ):
            setattr(
                target,
                name,
                FP8Embedding.from_embedding(
                    child,
                    scale_mult=scale_mult,
                    weight_scale_mode=weight_scale_mode,
                ),
            )
        else:
            convert_to_fp8(
                child,
                scale_mult=scale_mult,
                bias_w_max=bias_w_max,
                use_metal_forward=fused_flag,
                use_fused_forward=fused_flag,
                weight_scale_mode=weight_scale_mode,
                kernel_backend=kernel_backend,
                inplace=True,
                ln_bias_compensate=ln_bias_compensate,
                _tied_linear_weight_ids=_tied_linear_weight_ids,
                _ln_bias_map=_ln_bias_map,
            )
    return target


def convert_from_fp8(
    model: nn.Module,
    *,
    dtype: torch.dtype = torch.float16,
    inplace: bool = True,
) -> nn.Module:
    """Recursively convert :class:`FP8Linear` and :class:`FP8Embedding` layers back to standard modules."""
    target = model if inplace else copy.deepcopy(model)
    if isinstance(target, FP8Linear):
        return target.to_linear(dtype=dtype)
    if isinstance(target, FP8Embedding):
        return target.to_embedding(dtype=dtype)

    for name, child in list(target.named_children()):
        if isinstance(child, FP8Linear):
            setattr(target, name, child.to_linear(dtype=dtype))
        elif isinstance(child, FP8Embedding):
            setattr(target, name, child.to_embedding(dtype=dtype))
        else:
            convert_from_fp8(child, dtype=dtype, inplace=True)
    return target


def _replace_packed_bit_with_linear(module: nn.Module, dtype: torch.dtype) -> nn.Module:
    if isinstance(module, PackedBitLinear):
        lin = nn.Linear(
            module.in_features,
            module.out_features,
            bias=module.bias is not None,
            device=module.weight.device,
            dtype=dtype,
        )
        with torch.no_grad():
            lin.weight.data.copy_(module.weight.data.to(dtype))
            if module.bias is not None and lin.bias is not None:
                lin.bias.data.copy_(module.bias.data.to(dtype))
        return lin
    for name, child in list(module.named_children()):
        if isinstance(child, PackedBitLinear):
            setattr(module, name, _replace_packed_bit_with_linear(child, dtype))
        else:
            _replace_packed_bit_with_linear(child, dtype)
    return module


def convert_to_fp16(
    model: nn.Module,
    *,
    inplace: bool = True,
) -> nn.Module:
    """Convert any PyTorch / FP8 / PackedBit model to standard ``torch.float16`` cleanly.

    Replaces any :class:`FP8Linear` or :class:`PackedBitLinear` modules with standard
    :class:`torch.nn.Linear` layers in ``torch.float16`` and safely clamps floating-point
    parameters and buffers (e.g. ``-1e9`` attention masks) into ``[-65504, 65504]``
    before casting so ``float16`` softmax remains overflow-free.
    """
    target = model if inplace else copy.deepcopy(model)
    target = convert_from_fp8(target, dtype=torch.float16, inplace=True)
    target = _replace_packed_bit_with_linear(target, torch.float16)
    with torch.no_grad():
        for p in target.parameters():
            if p.is_floating_point() and p.dtype != torch.float16:
                p.data = p.data.clamp(-65504.0, 65504.0).to(torch.float16)
        for b in target.buffers():
            if b.is_floating_point() and b.dtype != torch.float16:
                b.data = b.data.clamp(-65504.0, 65504.0).to(torch.float16)
    return target


def convert_to_packed_bit(
    model: nn.Module,
    *,
    pack_dtype: torch.dtype | str = "uint8",
    encoding: str = "redundant",
    scale_mult: float = 2.5,
    bias_w_max: float = 1.0,
    inplace: bool = True,
) -> nn.Module:
    """Recursively replace standard :class:`torch.nn.Linear` layers in ``model`` with :class:`PackedBitLinear`."""
    target = model if inplace else copy.deepcopy(model)
    if isinstance(target, nn.Linear) and not isinstance(target, PackedBitLinear):
        return PackedBitLinear.from_linear(
            target,
            pack_dtype=pack_dtype,
            encoding=encoding,
            scale_mult=scale_mult,
            bias_w_max=bias_w_max,
        )

    for name, child in list(target.named_children()):
        if isinstance(child, nn.Linear) and not isinstance(child, PackedBitLinear):
            setattr(
                target,
                name,
                PackedBitLinear.from_linear(
                    child,
                    pack_dtype=pack_dtype,
                    encoding=encoding,
                    scale_mult=scale_mult,
                    bias_w_max=bias_w_max,
                ),
            )
        else:
            convert_to_packed_bit(
                child,
                pack_dtype=pack_dtype,
                encoding=encoding,
                scale_mult=scale_mult,
                bias_w_max=bias_w_max,
                inplace=True,
            )
    return target


__all__ = [
    "CausalTransformer",
    "FP8Embedding",
    "FP8Linear",
    "LeakyRNN",
    "MLPMixer",
    "MinGRU",
    "MixerBlock",
    "PackedBitLinear",
    "ResMLP",
    "ResMLPBlock",
    "SequenceTransformer",
    "TransformerBlock",
    "VisionTransformer",
    "build_causal_transformer",
    "build_fp8_mlp",
    "build_min_gru",
    "build_mlp",
    "build_mlp_mixer",
    "build_res_mlp",
    "build_rnn",
    "build_sequence_transformer",
    "build_vit",
    "convert_from_fp8",
    "convert_to_fp16",
    "convert_to_fp8",
    "convert_to_packed_bit",
]
