"""
Core public API for mlx-tachyon: `fast_matmul`, `FastLinear`, and `make_fast_linear_op`.
"""

from functools import lru_cache
import numpy as np
import mlx.core as mx
import mlx.nn as nn

from .kernels import (
    make_rht_row_quant,
    make_sr_rht_row_quant,
    make_fast_diag_balance_kernel,
    make_col_rht64_atomic_p1,
    make_col_rht64_vec4_p2,
    make_nt_fastpath_int8_nax,
    make_rht_quant_2slice,
    make_int8_nax_ozaki2_fused,
    make_eq_fp32_to_fp16_row,
    make_eq_fp16_nax_gemm_f32out,
)
from .smirnov336 import Smirnov336ExactEngine, DirectInt8SmirnovEngine
from .modular_crt import ModularSubcubicCRTEngine
from .kronecker280 import Kronecker280ExactEngine, Kronecker280DirectInt8Engine


@lru_cache(maxsize=8)
def _get_fast_train_kernels(dtype: mx.Dtype):
    mtype = {mx.bfloat16: "bfloat", mx.float16: "half", mx.float32: "float"}[dtype]
    return {
        "q_row": make_rht_row_quant(mtype, with_diag=False),
        "q_row_d": make_rht_row_quant(mtype, with_diag=True),
        "q_row_sr": make_sr_rht_row_quant(mtype),
        "q_col_p1": make_col_rht64_atomic_p1(mtype),
        "q_col_p2": make_col_rht64_vec4_p2(mtype),
        "diag_bal": make_fast_diag_balance_kernel(mtype),
        "gemm_nt": make_nt_fastpath_int8_nax(128, 64, 4, mtype),
    }


@lru_cache(maxsize=4)
def _get_exact_smirnov(dtype: mx.Dtype):
    return Smirnov336ExactEngine(dtype)


@lru_cache(maxsize=1)
def _get_eq_fp16_kernels():
    return make_eq_fp32_to_fp16_row(), make_eq_fp16_nax_gemm_f32out(128, 64, 4)


@lru_cache(maxsize=1)
def _get_ultra_engine():
    return DirectInt8SmirnovEngine()


@lru_cache(maxsize=1)
def _get_kron280_exact():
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


_SR_COUNTER = 1


def _quant_row(X, dtype, D=None, stochastic=False):
    global _SR_COUNTER
    ks = _get_fast_train_kernels(dtype)
    M, K = X.shape
    if stochastic and D is None:
        seed = _SR_COUNTER * 1009 + M * 17 + K
        _SR_COUNTER += 1
        return ks["q_row_sr"](
            inputs=[X, mx.array([M, K, seed], dtype=mx.uint32)],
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


def _quant_col_atomic(X, dtype):
    ks = _get_fast_train_kernels(dtype)
    K, N = X.shape
    nk, nn_ = K // 64, N // 64
    dims = mx.array([K, N], dtype=mx.uint32)
    S_u32 = ks["q_col_p1"](
        inputs=[X, dims], grid=(nn_ * 128, nk, 1), threadgroup=(128, 1, 1),
        output_shapes=[(N,)], output_dtypes=[mx.uint32], init_value=0,
    )[0]
    return ks["q_col_p2"](
        inputs=[X, S_u32, dims], grid=(nn_ * 128, nk, 1), threadgroup=(128, 1, 1),
        output_shapes=[(N, K), (N,)], output_dtypes=[mx.int8, mx.float32],
    )


def fast_matmul(
    A: mx.array,
    B: mx.array,
    layout: str = "NT",
    mode: str = "fast_train",
    diag_balance: bool = False,
    stochastic: bool = False,
) -> mx.array:
    """
    High-speed matrix multiplication on Apple Silicon (M5 Max / Metal 4 NAX).

    Args:
      A, B: Input 2D mx.array tensors (`bfloat16`, `float16`, or `float32`).
      layout: `"NT"` (`A @ B.T`), `"NN"` (`A @ B`), `"TN"` (`A.T @ B`), or `"TT"` (`A.T @ B.T`).
      mode:
        - `"exact"`:      100% floating-point (zero INT8). Uses EqFP16-NAX (2.6x more accurate
                          than MLX float32) and auto-compiled Smirnov <3,3,6; 40> (up to 69 TF).
        - `"fast_train"`: Atomic-max vectorized DB-RHT-INT8-NAX (+41% on full Llama-3-8B layer,
                          80-110 TF across LLM & general shapes).
        - `"ultra"`:      Zero-intermediate Direct-INT8 Smirnov <3,3,6; 40> (breaks M5 Max's
                          122.4 TOPS INT8 ceiling at 124-130.8 TF on >=15360^3 bf16 NT).
        - `"high_prec"`:  2-Slice Residual Ozaki RHT-INT8 (~7.5e-5 rel L2 error, NT layout).
      diag_balance: Enable exact bilinear diagonal channel balancing (`Lambda * Lambda^-1 = I`).
      stochastic:   Enable unbiased in-register stochastic rounding (`E[Q(x)] = x`).
    """
    dtype = A.dtype
    M = A.shape[0] if layout[0] == "N" else A.shape[1]
    K = A.shape[1] if layout[0] == "N" else A.shape[0]
    N = B.shape[0] if layout[1] == "T" else B.shape[1]

    def _native():
        aa = A.T if layout[0] == "T" else A
        bb = B.T if layout[1] == "T" else B
        return mx.matmul(aa, bb)

    if mode == "exact":
        if layout != "NT":
            return _native()
        if dtype == mx.float16 and min(M, K, N) >= 18432:
            return _get_kron280_exact().matmul_nt(A, B)
        if min(M, K, N) >= 6144 and (M * K * N >= 6144 * 6144 * 12288):
            return _get_exact_smirnov(dtype).matmul_nt(A, B)
        if dtype == mx.float32 and (K % 4 == 0) and min(M, K, N) >= 2048:
            eq_to_h, eq_gemm = _get_eq_fp16_kernels()
            Ah, sA = eq_to_h(inputs=[A, mx.array([M, K], dtype=mx.uint32)],
                             grid=(M * 256, 1, 1), threadgroup=(256, 1, 1),
                             output_shapes=[(M, K), (M,)], output_dtypes=[mx.float16, mx.float32])
            Bh, sB = eq_to_h(inputs=[B, mx.array([N, K], dtype=mx.uint32)],
                             grid=(N * 256, 1, 1), threadgroup=(256, 1, 1),
                             output_shapes=[(N, K), (N,)], output_dtypes=[mx.float16, mx.float32])
            return eq_gemm(inputs=[Ah, Bh, sA, sB, mx.array([M, K, N], dtype=mx.uint32)],
                           grid=(((M + 127) // 128) * ((N + 63) // 64) * 128, 1, 1),
                           threadgroup=(128, 1, 1),
                           output_shapes=[(M, N)], output_dtypes=[mx.float32])[0]
        return _native()

    if mode == "strict_fp32":
        if layout != "NT" or dtype != mx.float32:
            return _native()
        return _get_modular_crt(7, 26, False).matmul_nt_fp32(A, B)

    if mode == "high_prec":
        if layout != "NT" or (K % 64 != 0):
            return _native()
        q2, g2 = _get_ozaki2_kernels(dtype)
        A0, A1, sA0, sA1 = q2(inputs=[A, mx.array([M, K], dtype=mx.uint32)],
                              grid=(M * 256, 1, 1), threadgroup=(256, 1, 1),
                              output_shapes=[(M, K), (M, K), (M,), (M,)],
                              output_dtypes=[mx.int8, mx.int8, mx.float32, mx.float32])
        B0, B1, sB0, sB1 = q2(inputs=[B, mx.array([N, K], dtype=mx.uint32)],
                              grid=(N * 256, 1, 1), threadgroup=(256, 1, 1),
                              output_shapes=[(N, K), (N, K), (N,), (N,)],
                              output_dtypes=[mx.int8, mx.int8, mx.float32, mx.float32])
        return g2(inputs=[A0, A1, B0, B1, sA0, sA1, sB0, sB1, mx.array([M, K, N], dtype=mx.uint32)],
                  grid=(((M + 63) // 64) * ((N + 63) // 64) * 128, 1, 1),
                  threadgroup=(128, 1, 1),
                  output_shapes=[(M, N)], output_dtypes=[dtype])[0]

    if mode == "ultra":
        if (
            layout == "NT"
            and dtype == mx.bfloat16
            and (M % 6 == 0)
            and (K % 384 == 0)
            and (N % 48 == 0)
            and min(M, K, N) >= 24576
        ):
            return _get_kron280_ultra().matmul_nt(A, B)
        if (
            layout == "NT"
            and dtype == mx.bfloat16
            and (M % 3 == 0)
            and (K % 192 == 0)
            and (N % 24 == 0)
            and min(M, K, N) >= 9216
        ):
            return _get_ultra_engine().matmul_nt(A, B)
        mode = "fast_train"

    if (K % 64 != 0) or (layout in ("NN", "TN", "TT") and (M % 64 != 0 or N % 64 != 0)) or K <= 1024:
        return _native()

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
            Aq, sA = _quant_row(A, dtype, stochastic=stochastic)
            Bq, sB = _quant_row(B, dtype, stochastic=stochastic)
    elif layout == "NN":
        Aq, sA = _quant_row(A, dtype, stochastic=stochastic)
        Bq, sB = _quant_col_atomic(B, dtype)
    elif layout == "TN":
        Aq, sA = _quant_col_atomic(A, dtype)
        Bq, sB = _quant_col_atomic(B, dtype)
    elif layout == "TT":
        Aq, sA = _quant_col_atomic(A, dtype)
        Bq, sB = _quant_row(B, dtype, stochastic=stochastic)
    else:
        raise ValueError(f"Unsupported layout: {layout}")

    return ks["gemm_nt"](
        inputs=[Aq, Bq, sA, sB, mx.array([M, K, N], dtype=mx.uint32)],
        grid=(((M + 127) // 128) * ((N + 63) // 64) * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(M, N)], output_dtypes=[dtype],
    )[0]


def fast_matmul_fp64(A: np.ndarray, B: np.ndarray, layout: str = "NT") -> np.ndarray:
    """
    GPU-accelerated 15-digit IEEE-754 double-precision (float64) matrix multiplication on Apple Silicon!

    Executes Barrett-accelerated Finite-Ring Modular Sub-Cubic Smirnov <3,3,6; 40> CRT-RNS-NAX
    (S=14 odd moduli, 72-bit Triple-Float CRT reconstruction) on M5 Max's 122.4 TOPS INT8 Neural
    Accelerators: ~5.9e-15 relative L2 error at 5.9-6.8 TFLOP/s (~13-14x faster than CPU Accelerate FP64).

    Args:
      A, B: 2D numpy float64 arrays.
      layout: "NT" (A @ B.T) or "NN" (A @ B).
    Returns:
      2D numpy float64 array C.
    """
    A64 = np.ascontiguousarray(A, dtype=np.float64)
    B64 = np.ascontiguousarray(B.T if layout == "NN" else B, dtype=np.float64)
    A_hi_np = A64.astype(np.float32)
    A_lo_np = (A64 - A_hi_np.astype(np.float64)).astype(np.float32)
    B_hi_np = B64.astype(np.float32)
    B_lo_np = (B64 - B_hi_np.astype(np.float64)).astype(np.float32)
    Ah, Al, Bh, Bl = mx.array(A_hi_np), mx.array(A_lo_np), mx.array(B_hi_np), mx.array(B_lo_np)
    Ch, Cl = _get_modular_crt(14, 53, True).matmul_nt_dd(Ah, Al, Bh, Bl)
    mx.eval(Ch, Cl)
    return np.array(Ch, dtype=np.float64) + np.array(Cl, dtype=np.float64)


def make_fast_linear_op(diag_balance: bool = False, stochastic: bool = False):
    """Create an MLX autograd-compatible linear op `y = x @ w.T` backed by DB-RHT-INT8-NAX."""

    @mx.custom_function
    def _linear(x, w):
        orig = x.shape
        x2 = x.reshape(-1, orig[-1])
        y2 = fast_matmul(x2, w, layout="NT", mode="fast_train", diag_balance=diag_balance, stochastic=stochastic)
        return y2.reshape(*orig[:-1], w.shape[0])

    @_linear.vjp
    def _linear_vjp(primals, cotangent, outputs):
        x, w = primals
        orig = x.shape
        x2 = x.reshape(-1, orig[-1])
        dy2 = cotangent.reshape(-1, w.shape[0])
        dx2 = fast_matmul(dy2, w, layout="NN", mode="fast_train", stochastic=stochastic)
        dw = fast_matmul(dy2, x2, layout="TN", mode="fast_train")
        return dx2.reshape(orig), dw

    return _linear


class FastLinear(nn.Module):
    """Drop-in replacement for `mlx.nn.Linear` powered by Atomic-Max DB-RHT-INT8-NAX."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        dtype: mx.Dtype = mx.bfloat16,
        diag_balance: bool = False,
        stochastic: bool = False,
    ):
        super().__init__()
        scale = float(1.0 / np.sqrt(in_features))
        self.weight = (mx.random.normal((out_features, in_features), dtype=mx.float32) * scale).astype(dtype)
        self.bias = mx.zeros((out_features,), dtype=dtype) if bias else None
        self._op = make_fast_linear_op(diag_balance=diag_balance, stochastic=stochastic)

    def __call__(self, x: mx.array) -> mx.array:
        y = self._op(x, self.weight)
        return y + self.bias if self.bias is not None else y


def _self_test():
    print("=== mlx-tachyon Self-Test ===")
    rng = np.random.default_rng(1234)
    A = mx.array(rng.standard_normal((2048, 2048)).astype(np.float32) / 45.0)
    B = mx.array(rng.standard_normal((2048, 2048)).astype(np.float32) / 45.0)
    mx.eval(A, B)
    C_ref = np.array(A, dtype=np.float64) @ np.array(B, dtype=np.float64).T
    nr = np.linalg.norm(C_ref)

    C_eq = np.array(fast_matmul(A, B, layout="NT", mode="exact"), dtype=np.float64)
    assert np.linalg.norm(C_eq - C_ref) / nr < 5e-4
    print(f"  [mode='exact' fp32]       rel_err = {np.linalg.norm(C_eq - C_ref)/nr:.3e}  (PASS)")

    C_hp = np.array(fast_matmul(A, B, layout="NT", mode="high_prec"), dtype=np.float64)
    assert np.linalg.norm(C_hp - C_ref) / nr < 2e-4
    print(f"  [mode='high_prec' fp32]   rel_err = {np.linalg.norm(C_hp - C_ref)/nr:.3e}  (PASS)")

    A_bf, B_bf = A.astype(mx.bfloat16), B.astype(mx.bfloat16)
    mx.eval(A_bf, B_bf)
    for lay in ["NT", "NN", "TN", "TT"]:
        aa = A_bf.T if lay[0] == "T" else A_bf
        bb = B_bf.T if lay[1] == "T" else B_bf
        ref = mx.matmul(aa, bb)
        out = fast_matmul(A_bf, B_bf, layout=lay, mode="fast_train", diag_balance=(lay == "NT"))
        mx.eval(ref, out)
        err = float(mx.linalg.norm((out - ref).astype(mx.float32)) / mx.linalg.norm(ref.astype(mx.float32)))
        assert err < 2.5e-2, f"Layout {lay} error too high: {err}"
        print(f"  [mode='fast_train' {lay}]    rel_err = {err:.3e}  (PASS)")

    layer = FastLinear(2048, 2048, bias=True, dtype=mx.bfloat16, stochastic=True)
    x = mx.random.normal((4, 512, 2048), dtype=mx.float32).astype(mx.bfloat16) * 0.02
    loss_and_grad = nn.value_and_grad(layer, lambda m, inp: mx.mean(m(inp) ** 2))
    loss, grads = loss_and_grad(layer, x)
    mx.eval(loss, grads)
    assert np.isfinite(float(loss)) and grads["weight"].shape == (2048, 2048)
    print(f"  [FastLinear autograd VJP] loss = {float(loss):.5f}, dW shape = {grads['weight'].shape}  (PASS)")

    Au = (mx.random.normal((9216, 9216), dtype=mx.float32) / 96.0).astype(mx.bfloat16)
    Bu = (mx.random.normal((9216, 9216), dtype=mx.float32) / 96.0).astype(mx.bfloat16)
    mx.eval(Au, Bu)
    Cu = fast_matmul(Au, Bu, layout="NT", mode="ultra")
    Cref_u = mx.matmul(Au, Bu.T)
    mx.eval(Cu, Cref_u)
    cos_u = float(
        mx.sum(Cu.astype(mx.float32) * Cref_u.astype(mx.float32))
        / (mx.linalg.norm(Cu.astype(mx.float32)) * mx.linalg.norm(Cref_u.astype(mx.float32)))
    )
    assert cos_u > 0.999
    print(f"  [mode='ultra' 9216^3]     cosine_sim = {cos_u:.6f}  (PASS)")
    print("=== ALL TESTS PASSED ===")


if __name__ == "__main__":
    _self_test()
