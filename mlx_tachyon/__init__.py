"""
mlx-tachyon: Breaking Physical Matrix Multiplication Ceilings on Apple Silicon (MLX / Metal 4).
"""

from .core import fast_matmul, FastLinear, make_fast_linear_op

__version__ = "0.1.0"
__all__ = ["fast_matmul", "FastLinear", "make_fast_linear_op", "__version__"]
