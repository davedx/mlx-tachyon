"""
mlx-tachyon: Sub-cubic, finite-ring modular CRT, and Hadamard-INT8-NAX matrix multiplication
for Apple Silicon (MLX / Metal 4).
"""

from .core import (
    DispatchInfo,
    fast_linear,
    fast_matmul,
    fast_matmul_fp64,
    FastLinear,
    make_fast_linear_op,
    tachyonize,
)
from .hw import has_metal4_nax, hardware_summary

__version__ = "0.3.1"
__all__ = [
    "DispatchInfo",
    "fast_linear",
    "fast_matmul",
    "fast_matmul_fp64",
    "FastLinear",
    "make_fast_linear_op",
    "tachyonize",
    "has_metal4_nax",
    "hardware_summary",
    "__version__",
]
