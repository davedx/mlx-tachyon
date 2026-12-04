"""
Runtime hardware capability detection (Apple M5 / Metal 4 NAX) and explicit numeric/index limit guards.
"""

from functools import lru_cache
import warnings
import mlx.core as mx

# Hard accumulation limits: int8 * int8 (|x| <= 127) accumulated in signed int32 (< 2^31 - 1)
# floor((2^31 - 1) / (127 * 127)) = 133,144 -> conservative power-of-2 safe limit 131,072 per NAX leaf!
MAX_INT8_NAX_K_PER_LEAF = 131_072
MAX_INDEX_DIM = (1 << 31) - 1  # Metal dextents<int, 2> requires 32-bit signed extent bounds


@lru_cache(maxsize=1)
def has_metal4_nax() -> bool:
    """
    Detect at runtime whether the current device supports Metal 4 Neural Accelerator
    (`mpp::tensor_ops::matmul2d`) kernels (Apple M5 family / applegpu_g17*).

    On M1-M4 or CPU-only environments, emits a single clear RuntimeWarning and returns False
    so `fast_matmul` falls back cleanly to native `mx.matmul` instead of failing shader compilation.
    """
    if not mx.metal.is_available():
        warnings.warn(
            "mlx-tachyon: Metal GPU not available; falling back to native mx.matmul.",
            RuntimeWarning,
            stacklevel=2,
        )
        return False

    try:
        info = mx.device_info()
        arch = str(info.get("architecture", "")).lower()
    except Exception:
        arch = ""

    # Run a tiny 1-tile 64x64 NAX compilation smoke test (cached once per process)
    try:
        k = mx.fast.metal_kernel(
            name="tachyon_hw_nax_probe",
            input_names=["A", "B"],
            output_names=["C"],
            header=(
                "#include <metal_stdlib>\n"
                "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
                "using namespace metal;\n"
                "using namespace mpp::tensor_ops;\n"
            ),
            source=(
                "auto Af = tensor<device int8_t, dextents<int, 2>, tensor_inline>(const_cast<device int8_t*>(A), dextents<int, 2>(64, 64));\n"
                "auto Bf = tensor<device int8_t, dextents<int, 2>, tensor_inline>(const_cast<device int8_t*>(B), dextents<int, 2>(64, 64));\n"
                "constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);\n"
                "matmul2d<desc, execution_simdgroups<4>> mm;\n"
                "auto cT = mm.get_destination_cooperative_tensor<decltype(Af), decltype(Bf), int32_t>();\n"
                "mm.run(Af, Bf, cT);\n"
                "if (thread_index_in_threadgroup == 0) C[0] = cT[0];\n"
            ),
            ensure_row_contiguous=True,
        )
        a = mx.zeros((64, 64), dtype=mx.int8)
        b = mx.zeros((64, 64), dtype=mx.int8)
        out = k(inputs=[a, b], grid=(128, 1, 1), threadgroup=(128, 1, 1), output_shapes=[(1,)], output_dtypes=[mx.int32])[0]
        mx.eval(out)
        return True
    except Exception as exc:
        warnings.warn(
            f"mlx-tachyon: Metal 4 NAX (mpp::tensor_ops::matmul2d) unsupported on architecture "
            f"'{arch or 'unknown'}' ({type(exc).__name__}); falling back cleanly to native mx.matmul.",
            RuntimeWarning,
            stacklevel=2,
        )
        return False


def hardware_summary(probe_gpu: bool = True) -> dict:
    """Return hardware and software environment metadata for reproducibility."""
    active_dev = mx.default_device()
    info = mx.device_info() if mx.metal.is_available() else {}
    nax_ok = has_metal4_nax() if (probe_gpu and active_dev.type == mx.DeviceType.gpu) else False
    return {
        "mlx_version": mx.__version__,
        "active_device": str(active_dev),
        "metal_available": mx.metal.is_available(),
        "device_name": info.get("device_name", "unknown"),
        "architecture": info.get("architecture", "unknown"),
        "metal4_nax_supported": nax_ok,
    }


def check_index_bounds(M: int, K: int, N: int) -> None:
    """Explicitly guard against 32-bit extent overflow in Metal `dextents<int, 2>`."""
    for name, val in (("M", M), ("K", K), ("N", N)):
        if val < 0:
            raise ValueError(f"Matrix dimension {name}={val} must be non-negative.")
        if val > MAX_INDEX_DIM:
            raise ValueError(f"Matrix dimension {name}={val} exceeds Metal dextents<int, 2> limit ({MAX_INDEX_DIM}).")


def check_int8_nax_k_limit(K: int, smirnov_factor: int = 1, context: str = "INT8-NAX") -> None:
    """
    Explicitly guard against silent int32 accumulation overflow in `int8 x int8 -> int32` NAX GEMMs.
    Each leaf inner product sums `K_leaf = K / smirnov_factor` products bounded by 127^2 = 16,129;
    signed int32 overflows above floor((2^31 - 1) / 16129) = 133,144.
    """
    max_k = MAX_INT8_NAX_K_PER_LEAF * smirnov_factor
    if K > max_k:
        raise ValueError(
            f"{context}: inner dimension K={K} exceeds safe signed-int32 accumulation limit "
            f"({max_k} = {MAX_INT8_NAX_K_PER_LEAF} * {smirnov_factor}) and would silently overflow int32. "
            f"Split K into chunks <= {max_k} or use native mx.matmul."
        )
