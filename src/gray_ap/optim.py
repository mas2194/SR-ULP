"""Unified optimizer entry point for BP-free Akiho Propagation (AP) optimizers.

Exposes:
- :class:`SRULPOptimizer`: Ready-to-use Zero-State In-Place Stochastic-Rounded Ordered-ULP (SR-ULP)
  optimizer with automatic Metal / Triton / CUDA C++ fused kernel dispatch and layer-parallel updates.
- :class:`FloatBitAPOptimizer`: Full-featured IEEE-754 / FP8 SR-ULP, deterministic Ordered-ULP,
  and direct bitwise float flip optimizer.
- :class:`PackedBoolAPOptimizer`: Sub-byte (``uint8`` / ``uint16`` / ``uint32`` / ``int64``) bit-packed
  redundant thermometric popcount AP optimizer.
- :class:`BoolFlipAPOptimizer`: Pure boolean (``torch.bool``) bitwise flip AP optimizer.
- :class:`GrayAPOptimizer`: Gray-coded offset-binary integer/float64 AP optimizer.
"""

from .bool_ap import BoolFlipAPOptimizer
from .float_ap import FloatBitAPOptimizer, SRULPOptimizer
from .optimizer import GrayAPOptimizer
from .packed_ap import PackedBoolAPOptimizer

__all__ = [
    "BoolFlipAPOptimizer",
    "FloatBitAPOptimizer",
    "GrayAPOptimizer",
    "PackedBoolAPOptimizer",
    "SRULPOptimizer",
]
