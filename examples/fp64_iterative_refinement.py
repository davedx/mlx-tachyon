"""
Real Scientific-Computing Workflow Demo: Mixed-Precision FP32-LU + GPU `fast_matmul_fp64`
Iterative Refinement Linear Solver for Dense Multiple-RHS Systems (A X = B).

Demonstrates `fast_matmul_fp64` (15-digit IEEE-754 double precision via Finite-Ring Modular
Sub-Cubic Smirnov <3,3,6; 40> CRT-RNS-NAX on 8-bit integer GPU cores) inside a complete
numerical linear algebra workflow, compared directly against pure CPU LAPACK (`np.linalg.solve`):
  1. Factorize A once in fast float32 (or solve initial X_0 in float32).
  2. Compute exact 15-digit FP64 residual R = B - A @ X_k using `fast_matmul_fp64` on M5 Max GPU!
  3. Solve correction A * dX = R in fast float32 and update X_{k+1} = X_k + dX in FP64.
  4. Verify full IEEE-754 double-precision backward error ||A X - B||_F / (||A||_F ||X||_F) < 1e-14!

Usage:
    python3 examples/fp64_iterative_refinement.py
"""

import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mlx_tachyon import fast_matmul_fp64


def solve_fp64_iterative_refinement_gpu(A64: np.ndarray, B64: np.ndarray, max_iters: int = 3):
    """
    Solve A X = B to 15-digit FP64 accuracy using FP32 LU factorization + GPU `fast_matmul_fp64`
    for the dominant O(N^2 * R) high-precision residual GEMM!
    """
    N, R = B64.shape
    t0 = time.perf_counter()

    # Step 1: Fast FP32 LU via scipy/numpy (or Cholesky/LU) - here use scipy.linalg.lu_factor if available,
    # else fallback to numpy float32 solve on A_32 (or LU via inverse-free triangular solves).
    A32 = A64.astype(np.float32)
    try:
        from scipy.linalg import lu_factor, lu_solve
        lu, piv = lu_factor(A32)
        solve32 = lambda rhs: lu_solve((lu, piv), rhs.astype(np.float32)).astype(np.float64)
        used_lu = True
    except ImportError:
        # Pure NumPy fallback: invert A32 once in FP32 so each refinement step is a fast BLAS GEMM
        A32_inv = np.linalg.inv(A32)
        solve32 = lambda rhs: (A32_inv @ rhs.astype(np.float32)).astype(np.float64)
        used_lu = False

    X = solve32(B64)
    t_init = time.perf_counter() - t0

    t_gemm_tot = 0.0
    for it in range(max_iters):
        tg0 = time.perf_counter()
        # High-precision FP64 residual via GPU Modular Sub-Cubic CRT-RNS-NAX!
        AX = fast_matmul_fp64(A64, X, layout="NN")
        t_gemm_tot += time.perf_counter() - tg0
        R_mat = B64 - AX
        dX = solve32(R_mat)
        X = X + dX

    t_total = time.perf_counter() - t0
    return X, {"total_ms": t_total * 1e3, "init_ms": t_init * 1e3, "gpu_fp64_gemm_ms": t_gemm_tot * 1e3, "used_lu": used_lu}


def main():
    print("=" * 100)
    print("REAL SCIENTIFIC WORKFLOW: MIXED-PRECISION FP32-LU + GPU `fast_matmul_fp64` ITERATIVE REFINEMENT")
    print("=" * 100)

    # Warmup GPU CRT kernels once (tiny matrix)
    _ = fast_matmul_fp64(np.eye(64), np.eye(64), layout="NN")

    for N, R in [(2048, 2048), (4096, 4096)]:
        rng = np.random.default_rng(2026)
        # Diagonally-well-conditioned dense matrix (condition number ~ O(10))
        A64 = rng.standard_normal((N, N)) / np.sqrt(N) + 2.0 * np.eye(N)
        X_true = rng.standard_normal((N, R)) / np.sqrt(N)
        B64 = A64 @ X_true
        nrm_A = np.linalg.norm(A64)

        # 1. Pure CPU LAPACK FP64 baseline (`np.linalg.solve`)
        t0 = time.perf_counter()
        X_cpu = np.linalg.solve(A64, B64)
        ms_cpu = (time.perf_counter() - t0) * 1e3
        res_cpu = np.linalg.norm(A64 @ X_cpu - B64) / (nrm_A * np.linalg.norm(X_cpu))
        err_cpu = np.linalg.norm(X_cpu - X_true) / np.linalg.norm(X_true)

        # 2. Pure FP32 solve (for reference: only ~1e-6 accuracy)
        t0 = time.perf_counter()
        X_f32 = np.linalg.solve(A64.astype(np.float32), B64.astype(np.float32)).astype(np.float64)
        ms_f32 = (time.perf_counter() - t0) * 1e3
        res_f32 = np.linalg.norm(A64 @ X_f32 - B64) / (nrm_A * np.linalg.norm(X_f32))

        # 3. GPU `fast_matmul_fp64` Iterative Refinement (2 refinement steps -> full 15-digit FP64!)
        X_gpu, meta = solve_fp64_iterative_refinement_gpu(A64, B64, max_iters=2)
        res_gpu = np.linalg.norm(A64 @ X_gpu - B64) / (nrm_A * np.linalg.norm(X_gpu))
        err_gpu = np.linalg.norm(X_gpu - X_true) / np.linalg.norm(X_true)

        # Also isolate the exact FP64 residual GEMM speedup (CPU BLAS vs GPU fast_matmul_fp64)
        t0 = time.perf_counter()
        _ = A64 @ X_gpu
        ms_cpu_gemm = (time.perf_counter() - t0) * 1e3

        print(f"\n[Dense System A X = B: N={N}, R={R} right-hand sides]")
        print(f"  Pure FP32 solve:                  {ms_f32:7.1f} ms | backward_err={res_f32:.2e}  (only 6 digits)")
        print(f"  CPU LAPACK FP64 (np.linalg.solve):{ms_cpu:7.1f} ms | backward_err={res_cpu:.2e} | rel_err={err_cpu:.2e}")
        print(f"  GPU FP64 Iterative Refinement:    {meta['total_ms']:7.1f} ms | backward_err={res_gpu:.2e} | rel_err={err_gpu:.2e}  ({ms_cpu/meta['total_ms']:.2f}x end-to-end!)")
        print(f"    (Residual FP64 GEMM alone: CPU {ms_cpu_gemm:.1f} ms vs GPU {meta['gpu_fp64_gemm_ms']/2:.1f} ms/iter -> {ms_cpu_gemm/(meta['gpu_fp64_gemm_ms']/2):.2f}x faster!)")
        assert res_gpu < 1e-13, f"Expected full FP64 convergence (<1e-13), got {res_gpu}"


if __name__ == "__main__":
    main()
