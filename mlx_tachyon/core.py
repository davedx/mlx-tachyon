"""
Core public API for mlx-tachyon (v0.3.0):
  - `fast_matmul` with accuracy-contract dispatch (`max_rel_err`), transparent path reporting
    (`return_info=True`), runtime M5/Metal 4 detection, explicit overflow & shape guards,
    batched/3D support, and deterministic stochastic-rounding seeds.
  - `fast_matmul_fp64` for 15-digit IEEE-754 double-precision GEMM on 8-bit integer GPU cores.
  - `FastLinear`, `make_fast_linear_op`, and `tachyonize(model)` for one-line nn.Module adoption.
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Optional, Tuple, Union
import warnings
import numpy as np
import mlx.core as mx
import mlx.nn as nn

from .hw import has_metal4_nax, check_index_bounds, check_int8_nax_k_limit
from .kernels import (
    make_rht_row_quant,
    make_sr_rht_row_quant,
    make_fast_diag_balance_kernel,
    make_col_rht64_atomic_p1,
    make_col_rht64_vec4_p2,
    make_col_rht64_vec4_p2_sr,
    make_nt_fastpath_int8_nax,
    make_rht_quant_2slice,
    make_int8_nax_ozaki2_fused,
    make_eq_fp32_to_fp16_row,
    make_eq_fp16_nax_gemm_f32out,
)
from .smirnov336 import Smirnov336ExactEngine, DirectInt8SmirnovEngine
from .modular_crt import ModularSubcubicCRTEngine
from .kronecker280 import Kronecker280ExactEngine, Kronecker280DirectInt8Engine


@dataclass(frozen=True)
class DispatchInfo:
    """Transparent metadata describing the exact kernel path executed by `fast_matmul`."""

    path: str                                   # e.g. "eq_fp16_nax", "smirnov336_fp", "rht_int8_nax", "native_fallback"
    requested_mode: str                         # user-supplied mode or "max_rel_err=..."
    effective_mode: str                         # resolved canonical mode
    layout: str                                 # "NT", "NN", "TN", "TT"
    shape: Tuple[int, int, int]                 # (M, K, N)
    dtype: str                                  # string name of input dtype
    padding: Tuple[int, int, int] = (0, 0, 0)   # (pad_m, pad_k, pad_n) applied internally
    expected_rel_err: Tuple[float, float] = (0.0, 0.0)  # typical (low, high) relative L2 error range vs FP64
    actual_hw_ops_ratio: float = 1.0            # physical multiply-adds / (2*M*K*N); <1 for sub-cubic, >1 for multi-slice
    reason: str = "ok"                          # "ok" or fallback reason


_DEPRECATED_MODES = {
    "exact": "no_quant",
    "ultra": "experimental_ultra",
}
_VALID_MODES = {"no_quant", "strict_fp32", "high_prec", "fast_train", "experimental_ultra"}


@lru_cache(maxsize=8)
def _get_fast_train_kernels(dtype: mx.Dtype):
    mtype = {mx.bfloat16: "bfloat", mx.float16: "half", mx.float32: "float"}[dtype]
    return {
        "q_row": make_rht_row_quant(mtype, with_diag=False),
        "q_row_d": make_rht_row_quant(mtype, with_diag=True),
        "q_row_sr": make_sr_rht_row_quant(mtype),
        "q_col_p1": make_col_rht64_atomic_p1(mtype),
        "q_col_p2": make_col_rht64_vec4_p2(mtype),
        "q_col_p2_sr": make_col_rht64_vec4_p2_sr(mtype),
        "diag_bal": make_fast_diag_balance_kernel(mtype),
        "gemm_nt": make_nt_fastpath_int8_nax(128, 64, 4, mtype),
    }


@lru_cache(maxsize=4)
def _get_no_quant_smirnov(dtype: mx.Dtype):
    return Smirnov336ExactEngine(dtype)


@lru_cache(maxsize=1)
def _get_eq_fp16_kernels():
    return make_eq_fp32_to_fp16_row(), make_eq_fp16_nax_gemm_f32out(128, 64, 4)


@lru_cache(maxsize=1)
def _get_ultra_engine():
    return DirectInt8SmirnovEngine()


@lru_cache(maxsize=1)
def _get_kron280_no_quant():
    return Kronecker280ExactEngine()


@lru_cache(maxsize=1)
def _get_kron280_ultra():
    return Kronecker280DirectInt8Engine()


@lru_cache(maxsize=2)
def _get_modular_crt(n_moduli: int, frac_bits: int, output_dd: bool):
    return ModularSubcubicCRTEngine(n_moduli=n_moduli, frac_bits=frac_bits, use_smirnov=True, output_dd=output_dd)


@lru_cache(maxsize=4)
def _get_ozaki2_kernels(dtype: mx.Dtype):
    mtype = {mx.bfloat16: "bfloat", mx.float16: "half", mx.float32: "float"}[dtype]
    return make_rht_quant_2slice(mtype), make_int8_nax_ozaki2_fused(64, 64, 4, mtype)


_SR_FALLBACK_COUNTER = 1


SeedLike = Optional[Union[int, mx.array]]


def _next_sr_seed(seed: Optional[int], d0: int, d1: int, salt: int = 0) -> int:
    global _SR_FALLBACK_COUNTER
    if seed is not None:
        return int((seed * 2654435761 + salt * 1009 + d0 * 17 + d1) & 0xFFFFFFFF)
    s = (_SR_FALLBACK_COUNTER * 1009 + salt * 97 + d0 * 17 + d1) & 0xFFFFFFFF
    _SR_FALLBACK_COUNTER += 1
    return int(s)


def _offset_seed(seed: SeedLike, delta: int) -> SeedLike:
    if seed is None:
        return None
    if isinstance(seed, mx.array):
        return seed.astype(mx.uint32) + mx.array(delta & 0xFFFFFFFF, dtype=mx.uint32)
    return int((seed + delta) & 0xFFFFFFFF)


def _build_sr_dims(d0: int, d1: int, seed: SeedLike, salt: int = 0) -> mx.array:
    """Build `[d0, d1, seed_u32]` without baking dynamic seeds into `@mx.compile` graphs."""
    if isinstance(seed, mx.array):
        base = seed.reshape(-1)[0].astype(mx.uint32)
        c_mul = mx.array(2654435761, dtype=mx.uint32)
        c_add = mx.array((salt * 1009 + d0 * 17 + d1) & 0xFFFFFFFF, dtype=mx.uint32)
        mixed = (base * c_mul + c_add).reshape(1)
        return mx.concatenate([mx.array([d0, d1], dtype=mx.uint32), mixed], axis=0)
    s_val = _next_sr_seed(seed, d0, d1, salt=salt)
    return mx.array([d0, d1, s_val], dtype=mx.uint32)


def _should_use_fast_train_nax(M: int, K: int, N: int, min_k: Optional[int] = None) -> bool:
    """Volume- and tile-aware dispatch predicate for `mode='fast_train'` (`rht_int8_nax`).

    - Protects tiny decode/matvec shapes (`min(M, N) < 64`) unless explicitly overridden via `min_k`.
    - For standard small-batch GEMMs, activates above `K > 1024`.
    - For tall LLM training microbatches (e.g. `M=16384` on 350M `d=1024` or 125M `d=768`),
      activates at `K >= 768` once `M*K*N >= 2^32` and `max(M, N) >= 2048, min(M, N) >= 768`.
    """
    if min_k is not None:
        return K >= int(min_k)
    if min(M, N) < 64:
        return False
    if K > 1024:
        return True
    if K >= 768 and (M * K * N >= 1024 * 1024 * 4096) and max(M, N) >= 2048 and min(M, N) >= 768:
        return True
    return False


def _quant_row(X, dtype, D=None, stochastic=False, seed: SeedLike = None, salt: int = 0):
    ks = _get_fast_train_kernels(dtype)
    M, K = X.shape
    if stochastic and D is None:
        dims_sr = _build_sr_dims(M, K, seed, salt=salt)
        return ks["q_row_sr"](
            inputs=[X, dims_sr],
            grid=(M * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(M, K), (M,)], output_dtypes=[mx.int8, mx.float32],
        )
    dims = mx.array([M, K], dtype=mx.uint32)
    if D is None:
        return ks["q_row"](
            inputs=[X, dims], grid=(M * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(M, K), (M,)], output_dtypes=[mx.int8, mx.float32],
        )
    return ks["q_row_d"](
        inputs=[X, D, dims], grid=(M * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(M, K), (M,)], output_dtypes=[mx.int8, mx.float32],
    )


def _quant_col_atomic(X, dtype, stochastic: bool = False, seed: SeedLike = None, salt: int = 0):
    ks = _get_fast_train_kernels(dtype)
    K, N = X.shape
    nk, nn_ = K // 64, N // 64
    dims = mx.array([K, N], dtype=mx.uint32)
    S_u32 = ks["q_col_p1"](
        inputs=[X, dims], grid=(nn_ * 128, nk, 1), threadgroup=(128, 1, 1),
        output_shapes=[(N,)], output_dtypes=[mx.uint32], init_value=0,
    )[0]
    if stochastic:
        dims_sr = _build_sr_dims(K, N, seed, salt=salt)
        return ks["q_col_p2_sr"](
            inputs=[X, S_u32, dims_sr], grid=(nn_ * 128, nk, 1), threadgroup=(128, 1, 1),
            output_shapes=[(N, K), (N,)], output_dtypes=[mx.int8, mx.float32],
        )
    return ks["q_col_p2"](
        inputs=[X, S_u32, dims], grid=(nn_ * 128, nk, 1), threadgroup=(128, 1, 1),
        output_shapes=[(N, K), (N,)], output_dtypes=[mx.int8, mx.float32],
    )


def _resolve_mode_from_contract(max_rel_err: float, dtype: mx.Dtype) -> str:
    """Select the fastest verified mode whose accuracy contract satisfies `max_rel_err`."""
    if max_rel_err <= 0:
        raise ValueError(f"max_rel_err must be positive, got {max_rel_err}")
    if max_rel_err < 1e-5:
        return "strict_fp32" if dtype == mx.float32 else "no_quant"
    if max_rel_err < 3e-4:
        return "high_prec" if dtype in (mx.float32, mx.float16) else "no_quant"
    if max_rel_err < 1.5e-2:
        return "no_quant"
    return "fast_train"


def _native_expected_err(dtype: mx.Dtype) -> Tuple[float, float]:
    if dtype == mx.bfloat16:
        return (1.2e-3, 2.5e-3)
    if dtype == mx.float16:
        return (1.5e-4, 4.0e-4)
    # Note: MLX 0.32.4 on M5 defaults to Metal 4 relaxed TF32-truncated float32 (~7.7e-4)
    return (5.0e-4, 1.0e-3)


def _fast_matmul_2d(
    A: mx.array,
    B: mx.array,
    layout: str,
    mode: str,
    requested_mode: str,
    diag_balance: bool,
    stochastic: bool,
    seed: SeedLike,
    check_finite: bool,
    allow_experimental: bool,
    max_rel_err: Optional[float],
    min_k: Optional[int] = None,
) -> Tuple[mx.array, DispatchInfo]:
    if A.dtype != B.dtype:
        raise ValueError(f"Input dtypes must match: got {A.dtype} and {B.dtype}.")
    dtype = A.dtype
    if dtype not in (mx.bfloat16, mx.float16, mx.float32):
        raise ValueError(f"Unsupported dtype {dtype}; expected bfloat16, float16, or float32.")
    if layout not in ("NT", "NN", "TN", "TT"):
        raise ValueError(f"Unsupported layout '{layout}'; expected one of 'NT', 'NN', 'TN', 'TT'.")

    M = A.shape[0] if layout[0] == "N" else A.shape[1]
    K_a = A.shape[1] if layout[0] == "N" else A.shape[0]
    K_b = B.shape[1] if layout[1] == "T" else B.shape[0]
    N = B.shape[0] if layout[1] == "T" else B.shape[1]
    if K_a != K_b:
        raise ValueError(f"Inner dimension mismatch for layout '{layout}': A has K={K_a}, B has K={K_b}.")
    K = K_a
    check_index_bounds(M, K, N)

    def _native(reason: str) -> Tuple[mx.array, DispatchInfo]:
        aa = A.T if layout[0] == "T" else A
        bb = B.T if layout[1] == "T" else B
        out = mx.matmul(aa, bb)
        info = DispatchInfo(
            path="native_fallback",
            requested_mode=requested_mode,
            effective_mode=mode,
            layout=layout,
            shape=(M, K, N),
            dtype=str(dtype),
            expected_rel_err=_native_expected_err(dtype),
            actual_hw_ops_ratio=1.0,
            reason=reason,
        )
        return out, info

    # Degenerate zero-size tensors
    if M == 0 or K == 0 or N == 0:
        out = mx.zeros((M, N), dtype=dtype)
        info = DispatchInfo(
            path="native_fallback",
            requested_mode=requested_mode,
            effective_mode=mode,
            layout=layout,
            shape=(M, K, N),
            dtype=str(dtype),
            expected_rel_err=(0.0, 0.0),
            actual_hw_ops_ratio=0.0,
            reason="zero_size",
        )
        return out, info

    # Runtime CPU stream & M5 / Metal 4 NAX detection (zero GPU probe on CPU stream; clean fallback on M1-M4)
    if mx.default_device().type != mx.DeviceType.gpu:
        return _native("cpu_device")
    if not has_metal4_nax():
        return _native("unsupported_hardware")

    # Optional explicit NaN/Inf safety guard (routes to IEEE-compliant native Metal path)
    if check_finite:
        is_ok = bool(mx.all(mx.isfinite(A)) and mx.all(mx.isfinite(B)))
        if not is_ok:
            return _native("non_finite_input")

    # 1. Strict IEEE-754 float32 via Finite-Ring Modular Sub-Cubic CRT-RNS-NAX
    if mode == "strict_fp32":
        if layout != "NT" or dtype != mx.float32:
            return _native("unsupported_layout_or_dtype")
        pad_m = ((-M) % 3)
        pad_k = ((-K) % 12)
        pad_n = ((-N) % 24)
        out = _get_modular_crt(7, 26, False).matmul_nt_fp32(A, B)
        info = DispatchInfo(
            path="modular_crt_strict_fp32",
            requested_mode=requested_mode,
            effective_mode=mode,
            layout=layout,
            shape=(M, K, N),
            dtype=str(dtype),
            padding=(pad_m, pad_k, pad_n),
            expected_rel_err=(2.0e-7, 6.0e-7),
            actual_hw_ops_ratio=7.0 * (40.0 / 54.0),
            reason="ok",
        )
        return out, info

    # 2. Floating-point only (ZERO INT8 quantization): EqFP16-NAX + Smirnov <3,3,6; 40> (+ opt-in Kronecker-280)
    if mode == "no_quant":
        if layout != "NT":
            return _native("unsupported_layout_or_dtype")
        if allow_experimental and dtype == mx.float16 and min(M, K, N) >= 18432:
            if max_rel_err is None or max_rel_err >= 2.0e-3:
                pad_m, pad_k, pad_n = ((-M) % 6), ((-K) % 24), ((-N) % 48)
                out = _get_kron280_no_quant().matmul_nt(A, B)
                return out, DispatchInfo(
                    path="kron280_fp_experimental",
                    requested_mode=requested_mode,
                    effective_mode=mode,
                    layout=layout,
                    shape=(M, K, N),
                    dtype=str(dtype),
                    padding=(pad_m, pad_k, pad_n),
                    expected_rel_err=(1.4e-3, 2.0e-3),
                    actual_hw_ops_ratio=280.0 / 432.0,
                    reason="ok",
                )
        if min(M, K, N) >= 6144 and (M * K * N >= 6144 * 6144 * 12288):
            sm_err = (7.0e-4, 1.1e-3) if dtype == mx.float16 else (1.5e-3, 2.2e-3)
            if max_rel_err is None or max_rel_err >= sm_err[1]:
                pad_m, pad_k, pad_n = ((-M) % 3), ((-K) % 12), ((-N) % 24)
                out = _get_no_quant_smirnov(dtype).matmul_nt(A, B)
                return out, DispatchInfo(
                    path="smirnov336_fp",
                    requested_mode=requested_mode,
                    effective_mode=mode,
                    layout=layout,
                    shape=(M, K, N),
                    dtype=str(dtype),
                    padding=(pad_m, pad_k, pad_n),
                    expected_rel_err=sm_err,
                    actual_hw_ops_ratio=40.0 / 54.0,
                    reason="ok",
                )
        if dtype == mx.float32 and (K % 4 == 0) and min(M, K, N) >= 2048:
            eq_to_h, eq_gemm = _get_eq_fp16_kernels()
            Ah, sA = eq_to_h(
                inputs=[A, mx.array([M, K], dtype=mx.uint32)],
                grid=(M * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(M, K), (M,)], output_dtypes=[mx.float16, mx.float32],
            )
            Bh, sB = eq_to_h(
                inputs=[B, mx.array([N, K], dtype=mx.uint32)],
                grid=(N * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(N, K), (N,)], output_dtypes=[mx.float16, mx.float32],
            )
            out = eq_gemm(
                inputs=[Ah, Bh, sA, sB, mx.array([M, K, N], dtype=mx.uint32)],
                grid=(((M + 127) // 128) * ((N + 63) // 64) * 128, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(M, N)], output_dtypes=[mx.float32],
            )[0]
            return out, DispatchInfo(
                path="eq_fp16_nax",
                requested_mode=requested_mode,
                effective_mode=mode,
                layout=layout,
                shape=(M, K, N),
                dtype=str(dtype),
                expected_rel_err=(2.5e-4, 3.5e-4),
                actual_hw_ops_ratio=1.0,
                reason="ok",
            )
        return _native("shape_below_threshold")

    # 3. High-Precision 2-Slice Residual Ozaki RHT-INT8 (~8.2e-5 rel L2 vs FP64)
    if mode == "high_prec":
        if layout != "NT" or (K % 64 != 0):
            return _native("unsupported_layout_or_alignment")
        check_int8_nax_k_limit(K, smirnov_factor=1, context="Ozaki-2 INT8-NAX")
        q2, g2 = _get_ozaki2_kernels(dtype)
        A0, A1, sA0, sA1 = q2(
            inputs=[A, mx.array([M, K], dtype=mx.uint32)],
            grid=(M * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(M, K), (M, K), (M,), (M,)],
            output_dtypes=[mx.int8, mx.int8, mx.float32, mx.float32],
        )
        B0, B1, sB0, sB1 = q2(
            inputs=[B, mx.array([N, K], dtype=mx.uint32)],
            grid=(N * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(N, K), (N, K), (N,), (N,)],
            output_dtypes=[mx.int8, mx.int8, mx.float32, mx.float32],
        )
        out = g2(
            inputs=[A0, A1, B0, B1, sA0, sA1, sB0, sB1, mx.array([M, K, N], dtype=mx.uint32)],
            grid=(((M + 63) // 64) * ((N + 63) // 64) * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(M, N)], output_dtypes=[dtype],
        )[0]
        return out, DispatchInfo(
            path="ozaki2_int8_nax",
            requested_mode=requested_mode,
            effective_mode=mode,
            layout=layout,
            shape=(M, K, N),
            dtype=str(dtype),
            expected_rel_err=(7.0e-5, 1.2e-4) if dtype == mx.float32 else (1.5e-4, 3.0e-4),
            actual_hw_ops_ratio=3.0,
            reason="ok",
        )

    # 4. Experimental Direct-INT8 Sub-Cubic (Smirnov-40 / Kronecker-280)
    if mode == "experimental_ultra":
        if (
            allow_experimental
            and layout == "NT"
            and dtype == mx.bfloat16
            and (M % 6 == 0) and (K % 384 == 0) and (N % 48 == 0)
            and min(M, K, N) >= 24576
        ):
            check_int8_nax_k_limit(K, smirnov_factor=6, context="Kronecker-280 Direct-INT8")
            out = _get_kron280_ultra().matmul_nt(A, B)
            return out, DispatchInfo(
                path="kron280_direct_int8_experimental",
                requested_mode=requested_mode,
                effective_mode=mode,
                layout=layout,
                shape=(M, K, N),
                dtype=str(dtype),
                expected_rel_err=(5.0e-2, 7.0e-2),
                actual_hw_ops_ratio=280.0 / 432.0,
                reason="ok",
            )
        if (
            layout == "NT"
            and dtype == mx.bfloat16
            and (M % 3 == 0) and (K % 192 == 0) and (N % 24 == 0)
            and min(M, K, N) >= 9216
        ):
            check_int8_nax_k_limit(K, smirnov_factor=3, context="Smirnov-336 Direct-INT8")
            out = _get_ultra_engine().matmul_nt(A, B)
            return out, DispatchInfo(
                path="smirnov336_direct_int8_experimental",
                requested_mode=requested_mode,
                effective_mode=mode,
                layout=layout,
                shape=(M, K, N),
                dtype=str(dtype),
                expected_rel_err=(2.5e-2, 3.8e-2),
                actual_hw_ops_ratio=40.0 / 54.0,
                reason="ok",
            )
        # Fall through cleanly to fast_train if shape doesn't meet ultra thresholds
        mode = "fast_train"

    # 5. LLM-Training-Grade: Atomic-Max Vectorized DB-RHT-INT8-NAX & SR-RHT-INT8
    if (K % 64 != 0) or (layout in ("NN", "TN", "TT") and (M % 64 != 0 or N % 64 != 0)):
        return _native("unsupported_alignment")
    if not _should_use_fast_train_nax(M, K, N, min_k=min_k):
        return _native("shape_below_threshold")

    check_int8_nax_k_limit(K, smirnov_factor=1, context="RHT-INT8-NAX")
    ks = _get_fast_train_kernels(dtype)
    if layout == "NT":
        if diag_balance:
            LA, LB = ks["diag_bal"](
                inputs=[A, B, mx.array([M, N, K], dtype=mx.uint32)],
                grid=(K, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(K,), (K,)], output_dtypes=[mx.float32, mx.float32],
            )
            Aq, sA = _quant_row(A, dtype, D=LA)
            Bq, sB = _quant_row(B, dtype, D=LB)
        else:
            Aq, sA = _quant_row(A, dtype, stochastic=stochastic, seed=seed, salt=1)
            Bq, sB = _quant_row(B, dtype, stochastic=stochastic, seed=seed, salt=2)
    elif layout == "NN":
        Aq, sA = _quant_row(A, dtype, stochastic=stochastic, seed=seed, salt=1)
        Bq, sB = _quant_col_atomic(B, dtype, stochastic=stochastic, seed=seed, salt=2)
    elif layout == "TN":
        Aq, sA = _quant_col_atomic(A, dtype, stochastic=stochastic, seed=seed, salt=1)
        Bq, sB = _quant_col_atomic(B, dtype, stochastic=stochastic, seed=seed, salt=2)
    else:  # "TT"
        Aq, sA = _quant_col_atomic(A, dtype, stochastic=stochastic, seed=seed, salt=1)
        Bq, sB = _quant_row(B, dtype, stochastic=stochastic, seed=seed, salt=2)

    out = ks["gemm_nt"](
        inputs=[Aq, Bq, sA, sB, mx.array([M, K, N], dtype=mx.uint32)],
        grid=(((M + 127) // 128) * ((N + 63) // 64) * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(M, N)], output_dtypes=[dtype],
    )[0]
    err_range = (1.4e-2, 2.0e-2) if stochastic else (1.0e-2, 1.5e-2)
    return out, DispatchInfo(
        path="rht_int8_nax",
        requested_mode=requested_mode,
        effective_mode="fast_train",
        layout=layout,
        shape=(M, K, N),
        dtype=str(dtype),
        expected_rel_err=err_range,
        actual_hw_ops_ratio=1.0,
        reason="ok",
    )


def fast_matmul(
    A: mx.array,
    B: mx.array,
    layout: str = "NT",
    mode: str = "fast_train",
    diag_balance: bool = False,
    stochastic: bool = False,
    seed: SeedLike = None,
    max_rel_err: Optional[float] = None,
    return_info: bool = False,
    check_finite: bool = False,
    allow_experimental: bool = False,
    min_k: Optional[int] = None,
) -> Union[mx.array, Tuple[mx.array, DispatchInfo]]:
    """
    Accelerated matrix multiplication for Apple Silicon (M5 / Metal 4 NAX) with transparent
    accuracy contracts, runtime hardware detection, and batched/3D+ tensor support.

    Args:
      A, B: Input 2D or batched 3D+ mx.array tensors (`bfloat16`, `float16`, or `float32`).
      layout: `"NT"` (`A @ B.T`), `"NN"` (`A @ B`), `"TN"` (`A.T @ B`), or `"TT"` (`A.T @ B.T`).
      mode:
        - `"no_quant"`:           100% floating-point (zero INT8). Uses EqFP16-NAX (fp32, ~2.9e-4)
                                  and Smirnov <3,3,6; 40> (>=6144x6144x12288, ~8.4e-4..1.9e-3).
        - `"strict_fp32"`:        Finite-ring modular sub-cubic CRT (`S=7`, ~3.8e-7 rel L2 vs FP64).
        - `"high_prec"`:          2-slice residual Ozaki RHT-INT8 (~8.2e-5 rel L2 vs FP64, NT).
        - `"fast_train"`:         Atomic-max vectorized DB-RHT-INT8-NAX (~1.2e-2 rel L2, NT/NN/TN/TT).
        - `"experimental_ultra"`: Direct-INT8 Smirnov-40 (~3.1e-2) / Kronecker-280 (~6.2e-2).
        *(Deprecated aliases `"exact"` -> `"no_quant"` and `"ultra"` -> `"experimental_ultra"`.)*
      diag_balance: Enable exact bilinear diagonal channel balancing (`Lambda * Lambda^-1 = I`).
      stochastic:   Enable unbiased in-register stochastic rounding (`E[Q(x)] = x`).
      seed:         Optional uint32 seed for reproducible stochastic rounding (replaces global counter).
      max_rel_err:  Optional relative L2 error contract (overrides `mode` to pick the fastest safe path).
      return_info:  If True, return `(output, DispatchInfo)` reporting exact kernel path & padding.
      check_finite: If True, check inputs for NaN/Inf and route non-finite inputs to native mx.matmul.
      allow_experimental: Enable experimental Kronecker-280 dispatch on >=18432^3 / >=24576^3 shapes.
    """
    if A.ndim < 2 or B.ndim < 2:
        raise ValueError(f"Inputs must be at least 2D: got shapes {A.shape} and {B.shape}.")

    # Resolve mode / deprecated aliases / accuracy contract
    if max_rel_err is not None:
        requested = f"max_rel_err={max_rel_err:.2e}"
        resolved_mode = _resolve_mode_from_contract(max_rel_err, A.dtype)
    else:
        requested = mode
        if mode in _DEPRECATED_MODES:
            new_mode = _DEPRECATED_MODES[mode]
            warnings.warn(
                f"mlx-tachyon: mode='{mode}' is deprecated; use mode='{new_mode}' instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            resolved_mode = new_mode
        elif mode in _VALID_MODES:
            resolved_mode = mode
        else:
            raise ValueError(f"Unknown mode '{mode}'. Valid modes: {sorted(_VALID_MODES)}")

    # Batched / 3D+ support:
    # Fast path: A is (..., M, K) and B is 2D (standard LLM linear layer) -> flatten A leading dims!
    if A.ndim > 2 and B.ndim == 2 and layout[0] == "N":
        lead = A.shape[:-2]
        A2 = A.reshape(-1, A.shape[-1])
        out2, info = _fast_matmul_2d(
            A2, B, layout, resolved_mode, requested,
            diag_balance, stochastic, seed, check_finite, allow_experimental, max_rel_err, min_k=min_k,
        )
        out = out2.reshape(*lead, A.shape[-2], out2.shape[-1])
        return (out, info) if return_info else out

    # General batched 3D+: broadcast batch dims and execute slice-by-slice cleanly
    if A.ndim > 2 or B.ndim > 2:
        b_shape = np.broadcast_shapes(A.shape[:-2], B.shape[:-2])
        A_b = mx.broadcast_to(A, (*b_shape, A.shape[-2], A.shape[-1])).reshape(-1, A.shape[-2], A.shape[-1])
        B_b = mx.broadcast_to(B, (*b_shape, B.shape[-2], B.shape[-1])).reshape(-1, B.shape[-2], B.shape[-1])
        n_batch = A_b.shape[0]
        outs = []
        last_info = None
        for bi in range(n_batch):
            sub_seed = _offset_seed(seed, bi * 10007)
            o_i, last_info = _fast_matmul_2d(
                A_b[bi], B_b[bi], layout, resolved_mode, requested,
                diag_balance, stochastic, sub_seed, check_finite, allow_experimental, max_rel_err, min_k=min_k,
            )
            outs.append(o_i)
        out = mx.stack(outs, axis=0).reshape(*b_shape, outs[0].shape[-2], outs[0].shape[-1])
        return (out, last_info) if return_info else out

    out, info = _fast_matmul_2d(
        A, B, layout, resolved_mode, requested,
        diag_balance, stochastic, seed, check_finite, allow_experimental, max_rel_err, min_k=min_k,
    )
    return (out, info) if return_info else out


def fast_matmul_fp64(
    A: np.ndarray,
    B: np.ndarray,
    layout: str = "NT",
    return_info: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, DispatchInfo]]:
    """
    GPU-accelerated 15-digit IEEE-754 double-precision (`float64`) matrix multiplication on Apple Silicon.

    Executes Barrett-accelerated Finite-Ring Modular Sub-Cubic Smirnov <3,3,6; 40> CRT-RNS-NAX
    (S=14 odd moduli, 72-bit Triple-Float CRT reconstruction) on M5 Max's INT8 Neural Accelerators:
    ~5.9e-15 relative L2 error at 5.9-6.8 TFLOP/s (~12-14x faster than Apple CPU Accelerate FP64).
    Falls back cleanly to CPU NumPy/Accelerate `float64` on M1-M4 or non-finite/zero-size inputs.
    """
    A64 = np.ascontiguousarray(A, dtype=np.float64)
    B64 = np.ascontiguousarray(B.T if layout == "NN" else B, dtype=np.float64)
    if A64.ndim != 2 or B64.ndim != 2:
        raise ValueError(f"fast_matmul_fp64 requires 2D arrays: got {A64.shape} and {B64.shape}.")
    M, K = A64.shape
    N, K_b = B64.shape
    if K != K_b:
        raise ValueError(f"Inner dimension mismatch: A has K={K}, B has K={K_b}.")
    check_index_bounds(M, K, N)

    def _cpu_fallback(reason: str):
        C_cpu = np.zeros((M, N), dtype=np.float64) if (M == 0 or K == 0 or N == 0) else (A64 @ B64.T)
        info = DispatchInfo(
            path="cpu_fp64_fallback",
            requested_mode="fp64",
            effective_mode="fp64",
            layout=layout,
            shape=(M, K, N),
            dtype="float64",
            expected_rel_err=(1e-16, 1e-15),
            actual_hw_ops_ratio=1.0,
            reason=reason,
        )
        return (C_cpu, info) if return_info else C_cpu

    if M == 0 or K == 0 or N == 0:
        return _cpu_fallback("zero_size")
    if mx.default_device().type != mx.DeviceType.gpu:
        return _cpu_fallback("cpu_device")
    if not has_metal4_nax():
        return _cpu_fallback("unsupported_hardware")
    if not (np.all(np.isfinite(A64)) and np.all(np.isfinite(B64))):
        return _cpu_fallback("non_finite_input")

    check_int8_nax_k_limit(((K + 11) // 12) * 12, smirnov_factor=3, context="fast_matmul_fp64")

    A_hi_np = A64.astype(np.float32)
    A_lo_np = (A64 - A_hi_np.astype(np.float64)).astype(np.float32)
    B_hi_np = B64.astype(np.float32)
    B_lo_np = (B64 - B_hi_np.astype(np.float64)).astype(np.float32)
    Ah, Al, Bh, Bl = mx.array(A_hi_np), mx.array(A_lo_np), mx.array(B_hi_np), mx.array(B_lo_np)
    Ch, Cl = _get_modular_crt(14, 53, True).matmul_nt_dd(Ah, Al, Bh, Bl)
    mx.eval(Ch, Cl)
    C_out = np.array(Ch, dtype=np.float64) + np.array(Cl, dtype=np.float64)
    info = DispatchInfo(
        path="modular_crt_fp64",
        requested_mode="fp64",
        effective_mode="fp64",
        layout=layout,
        shape=(M, K, N),
        dtype="float64",
        padding=((-M) % 3, (-K) % 12, (-N) % 24),
        expected_rel_err=(4.0e-15, 1.0e-14),
        actual_hw_ops_ratio=14.0 * (40.0 / 54.0),
        reason="ok",
    )
    return (C_out, info) if return_info else C_out


@lru_cache(maxsize=32)
def _make_dynamic_seed_linear_op(
    diag_balance: bool,
    stochastic: bool,
    min_k: Optional[int],
):
    """Cached `@mx.custom_function` taking `(x, w, seed_arr)` so `@mx.compile` never freezes SR seeds."""

    @mx.custom_function
    def _linear_dyn(x, w, seed_arr):
        orig = x.shape
        x2 = x.reshape(-1, orig[-1])
        w_act = w.astype(x2.dtype) if w.dtype != x2.dtype else w
        y2 = fast_matmul(
            x2, w_act, layout="NT", mode="fast_train",
            diag_balance=diag_balance, stochastic=stochastic, seed=seed_arr, min_k=min_k,
        )
        return y2.reshape(*orig[:-1], w.shape[0])

    @_linear_dyn.vjp
    def _linear_dyn_vjp(primals, cotangent, outputs):
        x, w, seed_arr = primals
        orig = x.shape
        x2 = x.reshape(-1, orig[-1])
        dy2 = cotangent.reshape(-1, w.shape[0])
        w_act = w.astype(dy2.dtype) if w.dtype != dy2.dtype else w
        dx2 = fast_matmul(
            dy2, w_act, layout="NN", mode="fast_train",
            stochastic=stochastic, seed=_offset_seed(seed_arr, 101), min_k=min_k,
        )
        dw = fast_matmul(
            dy2, x2, layout="TN", mode="fast_train",
            stochastic=stochastic, seed=_offset_seed(seed_arr, 211), min_k=min_k,
        )
        if dw.dtype != w.dtype:
            dw = dw.astype(w.dtype)
        return dx2.reshape(orig), dw, mx.zeros_like(seed_arr)

    return _linear_dyn


def make_fast_linear_op(
    diag_balance: bool = False,
    stochastic: bool = False,
    seed: Optional[int] = None,
    min_k: Optional[int] = None,
):
    """Create an MLX autograd-compatible linear op `y = x @ w.T` backed by DB-RHT-INT8-NAX.

    Note: when calling inside `@mx.compile` with `stochastic=True`, prefer `fast_linear(x, w, seed=step_seed)`
    where `step_seed` is a dynamic `mx.array(..., dtype=mx.uint32)` input to the compiled function so
    each step/microbatch gets a fresh PRNG seed instead of freezing the trace-time seed.
    """

    @mx.custom_function
    def _linear(x, w):
        orig = x.shape
        x2 = x.reshape(-1, orig[-1])
        w_act = w.astype(x2.dtype) if w.dtype != x2.dtype else w
        y2 = fast_matmul(
            x2, w_act, layout="NT", mode="fast_train",
            diag_balance=diag_balance, stochastic=stochastic, seed=seed, min_k=min_k,
        )
        return y2.reshape(*orig[:-1], w.shape[0])

    @_linear.vjp
    def _linear_vjp(primals, cotangent, outputs):
        x, w = primals
        orig = x.shape
        x2 = x.reshape(-1, orig[-1])
        dy2 = cotangent.reshape(-1, w.shape[0])
        w_act = w.astype(dy2.dtype) if w.dtype != dy2.dtype else w
        dx2 = fast_matmul(
            dy2, w_act, layout="NN", mode="fast_train",
            stochastic=stochastic, seed=_offset_seed(seed, 101), min_k=min_k,
        )
        dw = fast_matmul(
            dy2, x2, layout="TN", mode="fast_train",
            stochastic=stochastic, seed=_offset_seed(seed, 211), min_k=min_k,
        )
        if dw.dtype != w.dtype:
            dw = dw.astype(w.dtype)
        return dx2.reshape(orig), dw

    return _linear


def fast_linear(
    x: mx.array,
    w: mx.array,
    seed: SeedLike = None,
    *,
    diag_balance: bool = False,
    stochastic: bool = True,
    min_k: Optional[int] = None,
) -> mx.array:
    """Functional `@mx.compile`-safe linear projection `x @ w.T` for packed/custom training loops.

    Pass a dynamic `seed: mx.array` (`uint32` scalar, e.g. `base_seed + step * accum + mb`) as an input
    to `@mx.compile`-wrapped steps so every microbatch receives a fresh unbiased SR seed across forward,
    `dX`, and `dW` without recompilation.
    """
    if isinstance(seed, mx.array):
        op = _make_dynamic_seed_linear_op(bool(diag_balance), bool(stochastic), min_k)
        return op(x, w, seed)
    op = make_fast_linear_op(diag_balance=diag_balance, stochastic=stochastic, seed=seed, min_k=min_k)
    return op(x, w)


class FastLinear(nn.Module):
    """Drop-in replacement for `mlx.nn.Linear` powered by Atomic-Max DB-RHT-INT8-NAX.

    Supports fp32 master weights with bf16/fp16 activations automatically (casting weight to
    activation dtype on forward/dX and casting dW back to master weight dtype).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        dtype: mx.Dtype = mx.bfloat16,
        diag_balance: bool = False,
        stochastic: bool = False,
        seed: Optional[int] = None,
        min_k: Optional[int] = None,
    ):
        super().__init__()
        scale = float(1.0 / np.sqrt(in_features))
        self.weight = (mx.random.normal((out_features, in_features), dtype=mx.float32) * scale).astype(dtype)
        self.bias = mx.zeros((out_features,), dtype=dtype) if bias else None
        self._diag_balance = bool(diag_balance)
        self._stochastic = bool(stochastic)
        self._seed = seed
        self._min_k = min_k
        self._op = make_fast_linear_op(diag_balance=diag_balance, stochastic=stochastic, seed=seed, min_k=min_k)

    def __call__(self, x: mx.array, seed: SeedLike = None) -> mx.array:
        if isinstance(seed, mx.array):
            y = fast_linear(
                x, self.weight, seed=seed,
                diag_balance=self._diag_balance, stochastic=self._stochastic, min_k=self._min_k,
            )
        else:
            y = self._op(x, self.weight)
        if self.bias is not None:
            b = self.bias.astype(y.dtype) if self.bias.dtype != y.dtype else self.bias
            return y + b
        return y


def tachyonize(
    model: nn.Module,
    min_features: int = 1024,
    skip_names: Tuple[str, ...] = ("lm_head", "embed", "head"),
    diag_balance: bool = False,
    stochastic: bool = True,
    seed: Optional[int] = None,
) -> dict:
    """
    In-place one-line converter replacing eligible `nn.Linear` layers in an `mlx.nn.Module`
    with `FastLinear` (preserving exact weights, dtypes, and biases).

    Args:
      model:        Any `mlx.nn.Module` (e.g., a Transformer LM).
      min_features: Only replace layers where `max(in_features, out_features) > min_features`
                    and `in_features % 64 == 0` and `out_features % 64 == 0`.
      skip_names:   Substrings of module paths to leave untouched (default skips LM heads & embeddings).
      diag_balance: Enable bilinear diagonal balancing on replaced layers.
      stochastic:   Enable unbiased stochastic rounding on replaced layers (default True for training).
      seed:         Optional base seed for reproducible stochastic rounding.

    Returns:
      dict with `"replaced"` (list of dotted paths) and `"skipped"` (list of `(path, reason)`).
    """
    replaced = []
    skipped = []
    counter = [0]

    def _is_linear_like(mod) -> bool:
        if isinstance(mod, FastLinear):
            return False
        if isinstance(mod, nn.Linear):
            return True
        # Support custom bias-free Linear subclasses with 2D .weight (like gld-llm's Linear)
        return (
            isinstance(mod, nn.Module)
            and hasattr(mod, "weight")
            and isinstance(mod.weight, mx.array)
            and mod.weight.ndim == 2
            and not isinstance(mod, (nn.Embedding, nn.RMSNorm, nn.LayerNorm))
            and len(mod.children()) == 0
        )

    def _make_replacement(mod, path: str):
        w = mod.weight
        d_out, d_in = int(w.shape[0]), int(w.shape[1])
        lower_p = path.lower()
        if any(sk in lower_p for sk in skip_names):
            skipped.append((path, "skip_name"))
            return None
        if max(d_in, d_out) <= min_features:
            skipped.append((path, f"below_min_features({d_in}->{d_out})"))
            return None
        if (d_in % 64 != 0) or (d_out % 64 != 0):
            skipped.append((path, f"unaligned({d_in}->{d_out})"))
            return None
        has_bias = hasattr(mod, "bias") and (mod.bias is not None)
        layer_seed = (seed + counter[0] * 1009) if seed is not None else None
        counter[0] += 1
        fl = FastLinear(
            d_in, d_out, bias=has_bias, dtype=w.dtype,
            diag_balance=diag_balance, stochastic=stochastic, seed=layer_seed,
        )
        fl.weight = w
        if has_bias:
            fl.bias = mod.bias
        replaced.append(path)
        return fl

    def _walk(node, prefix: str):
        if isinstance(node, nn.Module):
            for name, child in list(node.children().items()):
                full = f"{prefix}.{name}" if prefix else name
                if _is_linear_like(child):
                    rep = _make_replacement(child, full)
                    if rep is not None:
                        setattr(node, name, rep)
                else:
                    _walk(child, full)
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                full = f"{prefix}[{idx}]"
                if _is_linear_like(item):
                    rep = _make_replacement(item, full)
                    if rep is not None:
                        node[idx] = rep
                else:
                    _walk(item, full)
        elif isinstance(node, dict):
            for k, item in list(node.items()):
                full = f"{prefix}.{k}" if prefix else str(k)
                if _is_linear_like(item):
                    rep = _make_replacement(item, full)
                    if rep is not None:
                        node[k] = rep
                else:
                    _walk(item, full)

    _walk(model, "")
    return {"replaced": replaced, "skipped": skipped}


def _self_test():
    print("=== mlx-tachyon v0.3.0 Self-Test ===")
    rng = np.random.default_rng(1234)
    A = mx.array(rng.standard_normal((2048, 2048)).astype(np.float32) / 45.0)
    B = mx.array(rng.standard_normal((2048, 2048)).astype(np.float32) / 45.0)
    mx.eval(A, B)
    C_ref = np.array(A, dtype=np.float64) @ np.array(B, dtype=np.float64).T
    nr = np.linalg.norm(C_ref)

    C_nq, info_nq = fast_matmul(A, B, layout="NT", mode="no_quant", return_info=True)
    err_nq = np.linalg.norm(np.array(C_nq, dtype=np.float64) - C_ref) / nr
    assert err_nq < 5e-4
    print(f"  [mode='no_quant' fp32]      path={info_nq.path:22s} rel_err={err_nq:.3e}  (PASS)")

    C_st, info_st = fast_matmul(A, B, layout="NT", max_rel_err=1e-6, return_info=True)
    err_st = np.linalg.norm(np.array(C_st, dtype=np.float64) - C_ref) / nr
    assert err_st < 1e-6
    print(f"  [max_rel_err=1e-6 fp32]     path={info_st.path:22s} rel_err={err_st:.3e}  (PASS)")

    C_hp, info_hp = fast_matmul(A, B, layout="NT", mode="high_prec", return_info=True)
    err_hp = np.linalg.norm(np.array(C_hp, dtype=np.float64) - C_ref) / nr
    assert err_hp < 2e-4
    print(f"  [mode='high_prec' fp32]     path={info_hp.path:22s} rel_err={err_hp:.3e}  (PASS)")

    A_bf, B_bf = A.astype(mx.bfloat16), B.astype(mx.bfloat16)
    mx.eval(A_bf, B_bf)
    for lay in ["NT", "NN", "TN", "TT"]:
        aa = A_bf.T if lay[0] == "T" else A_bf
        bb = B_bf.T if lay[1] == "T" else B_bf
        ref = mx.matmul(aa, bb)
        out, info_ft = fast_matmul(
            A_bf, B_bf, layout=lay, mode="fast_train", diag_balance=(lay == "NT"), return_info=True
        )
        mx.eval(ref, out)
        err = float(mx.linalg.norm((out - ref).astype(mx.float32)) / mx.linalg.norm(ref.astype(mx.float32)))
        assert err < 2.5e-2, f"Layout {lay} error too high: {err}"
        print(f"  [mode='fast_train' {lay}]      path={info_ft.path:22s} rel_err={err:.3e}  (PASS)")

    A64 = rng.standard_normal((1000, 1010)) / 32.0
    B64 = rng.standard_normal((1030, 1010)) / 32.0
    C64, info_64 = fast_matmul_fp64(A64, B64, return_info=True)
    ref64 = A64 @ B64.T
    err64 = np.linalg.norm(C64 - ref64) / np.linalg.norm(ref64)
    assert err64 < 2e-14
    print(f"  [fast_matmul_fp64 1000^3]   path={info_64.path:22s} rel_err={err64:.3e}  (PASS)")

    print("=== ALL TESTS PASSED ===")


if __name__ == "__main__":
    _self_test()
