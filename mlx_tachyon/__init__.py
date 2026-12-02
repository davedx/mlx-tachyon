"""
mlx-tachyon: Breaking Physical Matrix Multiplication Ceilings on Apple Silicon (MLX / Metal 4).
"""

from .core import fast_matmul, fast_matmul_fp64, FastLinear, make_fast_linear_op

__version__ = "0.2.0"
__all__ = ["fast_matmul", "fast_matmul_fp64", "FastLinear", "make_fast_linear_op", "__version__"]
