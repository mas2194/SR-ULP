"""Backward-compatible re-export of :mod:`gray_ap.kernels.metal`."""

from .kernels.metal import (
    get_metal_lib,
    get_metal_luts,
    is_metal_available,
    metal_fp8_linear_forward,
    metal_fused_sr_ulp_update_layer,
    metal_pack_activations_bit1,
    metal_stateless_dfa_gate,
    metal_unpack_activations_bit1,
)

__all__ = [
    "get_metal_lib",
    "get_metal_luts",
    "is_metal_available",
    "metal_fp8_linear_forward",
    "metal_fused_sr_ulp_update_layer",
    "metal_pack_activations_bit1",
    "metal_stateless_dfa_gate",
    "metal_unpack_activations_bit1",
]
