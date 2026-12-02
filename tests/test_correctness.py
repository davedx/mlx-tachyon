"""
Comprehensive correctness & statistical verification unit test suite for `mlx-tachyon`.

Compares every algorithm and mode against regular Metal (`mx.matmul`) and CPU `float64`
ground truth across matrix dimensions, layouts, dtypes, and adversarial distributions.
Outputs full-matrix error statistics (bias, stddev, NSR, p50/p95/p99/p99.9, max|err|,
relative L2, cosine similarity), multi-seed 95% CI error bars, and raw-value spot checks
for the first 10, middle 10, and last 10 entries of each output matrix.

Run (fast default suite, ~5-10s GPU):
    python3 -m unittest -v tests/test_correctness.py

Include huge 6144x6144x12288 & 9216^3 dispatch tests:
    TACHYON_TEST_LARGE=1 python3 -m unittest -v tests/test_correctness.py
"""

import os
import unittest
import numpy as np
import mlx.core as mx
import mlx.nn as nn

from mlx_tachyon import fast_matmul, fast_matmul_fp64, FastLinear
from mlx_tachyon.smirnov336 import Smirnov336ExactEngine, DirectInt8SmirnovEngine
from mlx_tachyon.modular_crt import ModularSubcubicCRTEngine
from mlx_tachyon.kronecker280 import Kronecker280ExactEngine, Kronecker280DirectInt8Engine
from tests.error_metrics import (
    compute_error_stats,
    sample_raw_entries,
    format_comparison_report,
    multi_seed_summary,
    format_error_bar_row,
)

RUN_LARGE = os.environ.get("TACHYON_TEST_LARGE", "0") == "1"
SHOW_SAMPLES = os.environ.get("TACHYON_HIDE_SAMPLES", "0") != "1"


def _native_metal_matmul(A: mx.array, B: mx.array, layout: str) -> mx.array:
    aa = A.T if layout[0] == "T" else A
    bb = B.T if layout[1] == "T" else B
    return mx.matmul(aa, bb)


def _cpu_fp64_matmul(A: mx.array, B: mx.array, layout: str) -> np.ndarray:
    a64 = np.array(A.astype(mx.float32) if A.dtype != mx.float32 else A, dtype=np.float64)
    b64 = np.array(B.astype(mx.float32) if B.dtype != mx.float32 else B, dtype=np.float64)
    if layout[0] == "T":
        a64 = a64.T
    if layout[1] == "T":
        b64 = b64.T
    return a64 @ b64


def _make_inputs(M: int, K: int, N: int, layout: str, dtype: mx.Dtype, seed: int = 42, scale: float = None):
    rng = np.random.default_rng(seed)
    sc = (1.0 / np.sqrt(K)) if scale is None else scale
    sA = (M, K) if layout[0] == "N" else (K, M)
    sB = (N, K) if layout[1] == "T" else (K, N)
    A = mx.array((rng.standard_normal(sA) * sc).astype(np.float32)).astype(dtype)
    B = mx.array((rng.standard_normal(sB) * sc).astype(np.float32)).astype(dtype)
    mx.eval(A, B)
    return A, B


def _verify_pair(
    title: str,
    actual,
    metal_ref,
    fp64_ref: np.ndarray = None,
    sample_k: int = 10,
):
    to_eval = [x for x in (actual, metal_ref) if isinstance(x, mx.array)]
    if to_eval:
        mx.eval(*to_eval)
    st_metal = compute_error_stats(actual, metal_ref)
    st_fp64 = compute_error_stats(actual, fp64_ref) if fp64_ref is not None else None
    met_fp64 = compute_error_stats(metal_ref, fp64_ref) if fp64_ref is not None else None
    samples = sample_raw_entries(actual, metal_ref, fp64_ref=fp64_ref, k=sample_k)
    print(format_comparison_report(title, st_metal, samples, st_fp64, met_fp64, show_samples=SHOW_SAMPLES), flush=True)
    return st_metal, st_fp64, met_fp64


class TestExactMode(unittest.TestCase):
    """Verify 100% floating-point exact modes (EqFP16-NAX & Auto-Compiled Smirnov <3,3,6; 40>)."""

    def test_eq_fp16_nax_fp32_shapes(self):
        # Covers square, rectangular, and non-tile-aligned dimensions (edge-masking)
        shapes = [
            (2048, 2048, 2048),
            (2048, 3072, 2560),
            (2100, 2048, 2300),
        ]
        for idx, (M, K, N) in enumerate(shapes):
            A, B = _make_inputs(M, K, N, "NT", mx.float32, seed=100 + idx)
            C_tac = fast_matmul(A, B, layout="NT", mode="no_quant")
            C_met = _native_metal_matmul(A, B, "NT")
            C_f64 = _cpu_fp64_matmul(A, B, "NT")
            st_m, st_64, met_64 = _verify_pair(f"mode='no_quant' (EqFP16-NAX) fp32 NT {M}x{K}x{N}", C_tac, C_met, C_f64)
            self.assertTrue(st_64.all_finite)
            self.assertLess(st_64.rel_l2, 4.5e-4)
            # EqFP16-NAX should actually be MORE accurate vs fp64 than MLX's relaxed float32!
            self.assertLess(st_64.rel_l2, met_64.rel_l2)
            self.assertLess(st_m.rel_l2, 1.2e-3)

    def test_eq_fp16_nax_extreme_dynamic_range(self):
        # Scales that would catastrophically overflow/underflow naive fp16
        M, K, N = 2048, 2048, 2048
        rng = np.random.default_rng(202)

        # Case 1: 1e+18 x 1e-18 (raw fp16 overflows to inf / underflows to 0)
        A = mx.array((rng.standard_normal((M, K)) * 1e18).astype(np.float32))
        B = mx.array((rng.standard_normal((N, K)) * 1e-18).astype(np.float32))
        mx.eval(A, B)
        C_tac = fast_matmul(A, B, layout="NT", mode="no_quant")
        C_met = _native_metal_matmul(A, B, "NT")
        C_f64 = _cpu_fp64_matmul(A, B, "NT")
        _, st_64, _ = _verify_pair("mode='no_quant' EqFP16-NAX EXTREME 1e+18 x 1e-18 fp32 NT 2048^3", C_tac, C_met, C_f64)
        self.assertTrue(st_64.all_finite)
        self.assertLess(st_64.rel_l2, 4.5e-4)

        # Case 2: 20 orders of magnitude row-varying scales (1e-10 .. 1e+10, overflows/underflows raw fp16!)
        row_s = (10.0 ** rng.uniform(-10, 10, size=(M, 1))).astype(np.float32)
        A2 = mx.array((rng.standard_normal((M, K)).astype(np.float32) / np.sqrt(K)) * row_s)
        B2 = mx.array((rng.standard_normal((N, K)).astype(np.float32) / np.sqrt(K)) * (1.0 / row_s))
        mx.eval(A2, B2)
        C_tac2 = fast_matmul(A2, B2, layout="NT", mode="no_quant")
        C_met2 = _native_metal_matmul(A2, B2, "NT")
        C_f642 = _cpu_fp64_matmul(A2, B2, "NT")
        _, st_64_2, _ = _verify_pair("mode='no_quant' EqFP16-NAX 20-decade row-varying scales fp32 NT 2048^3", C_tac2, C_met2, C_f642)
        self.assertTrue(st_64_2.all_finite)
        self.assertLess(st_64_2.rel_l2, 5.0e-4)

    def test_smirnov336_exact_engine_all_dtypes_and_padding(self):
        # Exercises Smirnov336ExactEngine directly on aligned AND odd padded shapes across all 3 dtypes
        cases = [
            (mx.float16, 1536, 1536, 3072, 1.5e-3),
            (mx.bfloat16, 1536, 1536, 3072, 3.5e-3),
            (mx.float32, 1536, 1536, 3072, 1.8e-3),
            # Non-multiple of (3, 12, 24) to test auto-padding & slicing!
            (mx.bfloat16, 1000, 1010, 1030, 3.5e-3),
        ]
        for idx, (dt, M, K, N, tol) in enumerate(cases):
            eng = Smirnov336ExactEngine(dt)
            A, B = _make_inputs(M, K, N, "NT", dt, seed=300 + idx)
            C_tac = eng.matmul_nt(A, B)
            C_met = _native_metal_matmul(A, B, "NT")
            C_f64 = _cpu_fp64_matmul(A, B, "NT")
            _, st_64, _ = _verify_pair(f"Smirnov336ExactEngine {dt} NT {M}x{K}x{N}", C_tac, C_met, C_f64)
            self.assertTrue(st_64.all_finite)
            self.assertLess(st_64.rel_l2, tol)

    @unittest.skipUnless(RUN_LARGE, "Set TACHYON_TEST_LARGE=1 to run 6144x6144x12288 no_quant Smirnov dispatch")
    def test_smirnov336_large_dispatch(self):
        A, B = _make_inputs(6144, 6144, 12288, "NT", mx.float16, seed=399)
        C_tac = fast_matmul(A, B, layout="NT", mode="no_quant")
        C_met = _native_metal_matmul(A, B, "NT")
        st_m, _, _ = _verify_pair("mode='no_quant' (Smirnov336 dispatch) fp16 NT 6144x6144x12288", C_tac, C_met)
        self.assertTrue(st_m.all_finite)
        self.assertLess(st_m.rel_l2, 1.5e-3)


class TestHighPrecMode(unittest.TestCase):
    """Verify 2-Slice Residual Ozaki RHT-INT8 (`mode='high_prec'`)."""

    def test_high_prec_fp32_and_fp16(self):
        cases = [
            (mx.float32, 2048, 2048, 2048, 1.5e-4),
            (mx.float32, 2048, 3072, 1536, 1.5e-4),
            (mx.float16, 2048, 2048, 2048, 5.0e-4),
        ]
        for idx, (dt, M, K, N, tol) in enumerate(cases):
            A, B = _make_inputs(M, K, N, "NT", dt, seed=400 + idx)
            C_tac = fast_matmul(A, B, layout="NT", mode="high_prec")
            C_met = _native_metal_matmul(A, B, "NT")
            C_f64 = _cpu_fp64_matmul(A, B, "NT")
            _, st_64, met_64 = _verify_pair(f"mode='high_prec' (Ozaki-2) {dt} NT {M}x{K}x{N}", C_tac, C_met, C_f64)
            self.assertTrue(st_64.all_finite)
            self.assertLess(st_64.rel_l2, tol)
            if dt == mx.float32:
                # Ozaki-2 should beat MLX's relaxed float32 by ~8-10x!
                self.assertLess(st_64.rel_l2 * 5.0, met_64.rel_l2)


class TestFastTrainMode(unittest.TestCase):
    """Verify Atomic-Max Vectorized DB-RHT-INT8-NAX & SR-RHT-INT8 (`mode='fast_train'`)."""

    def test_all_layouts_and_dtypes(self):
        for dt_i, dt in enumerate([mx.bfloat16, mx.float16, mx.float32]):
            for lay_i, layout in enumerate(["NT", "NN", "TN", "TT"]):
                A, B = _make_inputs(2048, 2048, 2048, layout, dt, seed=500 + dt_i * 10 + lay_i)
                C_tac = fast_matmul(A, B, layout=layout, mode="fast_train")
                C_met = _native_metal_matmul(A, B, layout)
                # Print full report for bf16 (all 4 layouts) + fp32 NT; still assert all 12 combos!
                if dt == mx.bfloat16 or layout == "NT":
                    st_m, _, _ = _verify_pair(f"mode='fast_train' {dt} {layout} 2048^3", C_tac, C_met)
                else:
                    mx.eval(C_tac, C_met)
                    st_m = compute_error_stats(C_tac, C_met)
                self.assertTrue(st_m.all_finite)
                self.assertLess(st_m.rel_l2, 2.0e-2)
                self.assertGreater(st_m.cosine_sim, 0.9995)

    def test_diverse_and_llm_shapes(self):
        cases = [
            ("tall_skinny_NT", "NT", 4096, 2048, 1024, mx.bfloat16),
            ("wide_NT", "NT", 2048, 2048, 4096, mx.bfloat16),
            ("non_tile_aligned_NT", "NT", 2100, 2048, 2300, mx.bfloat16),
            ("gld125m_mlp_down_fwd", "NT", 16384, 2048, 768, mx.bfloat16),
            ("gld125m_mlp_up_dX", "NN", 16384, 2048, 768, mx.bfloat16),
            ("gld125m_mlp_up_dW", "TN", 2048, 16384, 768, mx.bfloat16),
        ]
        for idx, (name, layout, M, K, N, dt) in enumerate(cases):
            A, B = _make_inputs(M, K, N, layout, dt, seed=600 + idx)
            C_tac = fast_matmul(A, B, layout=layout, mode="fast_train")
            C_met = _native_metal_matmul(A, B, layout)
            st_m, _, _ = _verify_pair(f"mode='fast_train' {name} {dt} {layout} {M}x{K}x{N}", C_tac, C_met)
            self.assertTrue(st_m.all_finite)
            self.assertLess(st_m.rel_l2, 2.0e-2)
            self.assertGreater(st_m.cosine_sim, 0.9995)

    def test_fallback_exact_identity_on_small_or_odd_shapes(self):
        # Shapes below threshold or non-multiple of 64 must fall back bit-identically to mx.matmul
        for idx, (layout, M, K, N) in enumerate([
            ("NT", 127, 193, 251),
            ("NN", 512, 768, 512),
            ("TN", 256, 1024, 512),
        ]):
            A, B = _make_inputs(M, K, N, layout, mx.bfloat16, seed=700 + idx)
            C_tac = fast_matmul(A, B, layout=layout, mode="fast_train")
            C_met = _native_metal_matmul(A, B, layout)
            mx.eval(C_tac, C_met)
            st = compute_error_stats(C_tac, C_met)
            self.assertEqual(st.max_abs, 0.0, f"Fallback should be bit-identical on {layout} {M}x{K}x{N}")

    def test_adversarial_distributions(self):
        M, K, N = 2048, 2048, 2048
        rng = np.random.default_rng(800)

        # 1. Zero matrix & zero rows (checks 0/0 scale guards -> zero NaN/Inf)
        A_z = mx.zeros((M, K), dtype=mx.bfloat16)
        B_z = mx.array((rng.standard_normal((N, K)) * 0.02).astype(np.float32)).astype(mx.bfloat16)
        mx.eval(A_z, B_z)
        C_z = fast_matmul(A_z, B_z, layout="NT", mode="fast_train", diag_balance=True)
        mx.eval(C_z)
        st_z = compute_error_stats(C_z, mx.zeros((M, N), dtype=mx.bfloat16))
        self.assertTrue(st_z.all_finite)
        self.assertEqual(st_z.max_abs, 0.0)

        # 2. Identity matrix: A @ I^T == A
        A_id = mx.array((rng.standard_normal((M, K)) * 0.5).astype(np.float32)).astype(mx.bfloat16)
        I_mat = mx.eye(K, dtype=mx.bfloat16)
        mx.eval(A_id, I_mat)
        C_id = fast_matmul(A_id, I_mat, layout="NT", mode="fast_train")
        st_id, _, _ = _verify_pair("mode='fast_train' ADVERSARIAL Identity (A @ I^T) bf16 2048^3", C_id, A_id)
        self.assertTrue(st_id.all_finite)
        self.assertLess(st_id.rel_l2, 2.5e-2)

        # 3. 50x LLM outlier channels: diag_balance=True must strictly beat diag_balance=False
        A_out = (rng.standard_normal((M, K)) / np.sqrt(K)).astype(np.float32)
        B_out = (rng.standard_normal((N, K)) / np.sqrt(K)).astype(np.float32)
        A_out[:, :16] *= 50.0  # 50x outlier channels in activations
        A_mx, B_mx = mx.array(A_out).astype(mx.bfloat16), mx.array(B_out).astype(mx.bfloat16)
        mx.eval(A_mx, B_mx)
        C_met = _native_metal_matmul(A_mx, B_mx, "NT")
        C_no_db = fast_matmul(A_mx, B_mx, layout="NT", mode="fast_train", diag_balance=False)
        C_db = fast_matmul(A_mx, B_mx, layout="NT", mode="fast_train", diag_balance=True)
        mx.eval(C_no_db, C_db, C_met)
        st_nodb = compute_error_stats(C_no_db, C_met)
        st_db, _, _ = _verify_pair(
            f"mode='fast_train' ADVERSARIAL 50x LLM Outliers (diag_balance=True vs False {st_nodb.rel_l2:.3e})",
            C_db, C_met,
        )
        self.assertLess(st_db.rel_l2, st_nodb.rel_l2 * 0.5)
        self.assertGreater(st_db.cosine_sim, 0.9998)

        # 4. 100x non-stationary K-blocks: diag_balance=True collapses error dramatically
        A_ns = (rng.standard_normal((M, K)) / np.sqrt(K)).astype(np.float32)
        B_ns = (rng.standard_normal((N, K)) / np.sqrt(K)).astype(np.float32)
        A_ns[:, :K // 2] *= 100.0
        B_ns[:, :K // 2] /= 100.0
        A_ns_mx, B_ns_mx = mx.array(A_ns).astype(mx.bfloat16), mx.array(B_ns).astype(mx.bfloat16)
        mx.eval(A_ns_mx, B_ns_mx)
        C_met_ns = _native_metal_matmul(A_ns_mx, B_ns_mx, "NT")
        C_nodb_ns = fast_matmul(A_ns_mx, B_ns_mx, layout="NT", mode="fast_train", diag_balance=False)
        C_db_ns = fast_matmul(A_ns_mx, B_ns_mx, layout="NT", mode="fast_train", diag_balance=True)
        mx.eval(C_nodb_ns, C_db_ns, C_met_ns)
        st_nodb_ns = compute_error_stats(C_nodb_ns, C_met_ns)
        st_db_ns, _, _ = _verify_pair(
            f"mode='fast_train' ADVERSARIAL 100x Non-Stationary K-blocks (DB vs no-DB {st_nodb_ns.rel_l2:.3e})",
            C_db_ns, C_met_ns,
        )
        self.assertLess(st_db_ns.rel_l2, st_nodb_ns.rel_l2 * 0.05)
        self.assertLess(st_db_ns.rel_l2, 2.0e-2)

    def test_stochastic_rounding_unbiasedness(self):
        # Average T=16 stochastic calls -> error must collapse (~1/sqrt(T) = 0.25x of single call)
        A, B = _make_inputs(2048, 2048, 2048, "NT", mx.bfloat16, seed=888)
        C_met = _native_metal_matmul(A, B, "NT")
        C_f64 = _cpu_fp64_matmul(A, B, "NT")
        mx.eval(C_met)

        T = 16
        acc = np.zeros((2048, 2048), dtype=np.float64)
        single_errs = []
        for _ in range(T):
            out = fast_matmul(A, B, layout="NT", mode="fast_train", stochastic=True)
            mx.eval(out)
            out_np = np.array(out.astype(mx.float32), dtype=np.float64)
            single_errs.append(compute_error_stats(out_np, C_f64).rel_l2)
            acc += out_np
        avg = acc / T
        st_avg = compute_error_stats(avg, C_f64)
        mean_single = float(np.mean(single_errs))
        ratio = st_avg.rel_l2 / mean_single
        print(
            f"\n[Stochastic Rounding Unbiasedness T={T}] single_rel_L2={mean_single:.4e} -> "
            f"avg_rel_L2={st_avg.rel_l2:.4e} (ratio={ratio:.3f}, theoretical 1/sqrt({T})={1/np.sqrt(T):.3f}, "
            f"bias={st_avg.mean_err:+.2e})",
            flush=True,
        )
        self.assertLess(ratio, 0.40)


class TestFastLinearAutograd(unittest.TestCase):
    """Verify FastLinear forward output and backward gradients (dX, dW, db) against native nn.Linear."""

    def test_forward_and_backward_gradients_vs_native(self):
        B_sz, T_seq, D_in, D_out = 4, 512, 2048, 2048
        rng = np.random.default_rng(900)

        w_np = (rng.standard_normal((D_out, D_in)) / np.sqrt(D_in)).astype(np.float32)
        b_np = (rng.standard_normal((D_out,)) * 0.05).astype(np.float32)
        x_np = (rng.standard_normal((B_sz, T_seq, D_in)) * 0.5).astype(np.float32)
        g_np = (rng.standard_normal((B_sz, T_seq, D_out)) * 0.1).astype(np.float32)

        x_bf = mx.array(x_np).astype(mx.bfloat16)
        g_bf = mx.array(g_np).astype(mx.bfloat16)

        fast_lin = FastLinear(D_in, D_out, bias=True, dtype=mx.bfloat16)
        fast_lin.weight = mx.array(w_np).astype(mx.bfloat16)
        fast_lin.bias = mx.array(b_np).astype(mx.bfloat16)

        ref_lin = nn.Linear(D_in, D_out, bias=True)
        ref_lin.weight = mx.array(w_np).astype(mx.bfloat16)
        ref_lin.bias = mx.array(b_np).astype(mx.bfloat16)
        mx.eval(x_bf, g_bf, fast_lin.parameters(), ref_lin.parameters())

        # Forward
        y_fast = fast_lin(x_bf)
        y_ref = ref_lin(x_bf)
        st_y, _, _ = _verify_pair("FastLinear Forward y vs nn.Linear (bf16 2048x2048)", y_fast.reshape(-1, D_out), y_ref.reshape(-1, D_out))
        self.assertLess(st_y.rel_l2, 2.0e-2)

        # Backward (dX, dW, db) with random upstream cotangent g_bf: loss = sum(y * g_bf)
        def loss_fast(x_in, w_in, b_in):
            fast_lin.weight = w_in
            fast_lin.bias = b_in
            return mx.sum(fast_lin(x_in).astype(mx.float32) * g_bf.astype(mx.float32))

        def loss_ref(x_in, w_in, b_in):
            ref_lin.weight = w_in
            ref_lin.bias = b_in
            return mx.sum(ref_lin(x_in).astype(mx.float32) * g_bf.astype(mx.float32))

        dx_f, dw_f, db_f = mx.grad(loss_fast, argnums=(0, 1, 2))(x_bf, fast_lin.weight, fast_lin.bias)
        dx_r, dw_r, db_r = mx.grad(loss_ref, argnums=(0, 1, 2))(x_bf, ref_lin.weight, ref_lin.bias)

        st_dx, _, _ = _verify_pair("FastLinear Backward dX vs nn.Linear (bf16 NN)", dx_f.reshape(-1, D_in), dx_r.reshape(-1, D_in))
        st_dw, _, _ = _verify_pair("FastLinear Backward dW vs nn.Linear (bf16 TN)", dw_f, dw_r)
        mx.eval(db_f, db_r)
        st_db = compute_error_stats(db_f, db_r)

        self.assertLess(st_dx.rel_l2, 2.0e-2)
        self.assertGreater(st_dx.cosine_sim, 0.9995)
        self.assertLess(st_dw.rel_l2, 2.5e-2)
        self.assertGreater(st_dw.cosine_sim, 0.9995)
        self.assertLess(st_db.rel_l2, 1.0e-3)


class TestUltraMode(unittest.TestCase):
    """Verify Zero-Intermediate Direct-INT8 Smirnov <3,3,6; 40> (`mode='ultra'`)."""

    def test_direct_int8_smirnov_engine_moderate_shapes(self):
        # Exercises DirectInt8SmirnovEngine directly without needing 9216^3 RAM/GPU time
        eng = DirectInt8SmirnovEngine()
        for idx, (M, K, N) in enumerate([(1536, 1536, 1536), (2304, 1536, 3072)]):
            A, B = _make_inputs(M, K, N, "NT", mx.bfloat16, seed=950 + idx)
            C_tac = eng.matmul_nt(A, B)
            C_met = _native_metal_matmul(A, B, "NT")
            C_f64 = _cpu_fp64_matmul(A, B, "NT")
            st_m, st_64, _ = _verify_pair(f"DirectInt8SmirnovEngine (mode='ultra') bf16 NT {M}x{K}x{N}", C_tac, C_met, C_f64)
            self.assertTrue(st_m.all_finite)
            self.assertGreater(st_m.cosine_sim, 0.999)
            self.assertLess(st_64.rel_l2, 4.5e-2)

    @unittest.skipUnless(RUN_LARGE, "Set TACHYON_TEST_LARGE=1 to run 9216^3 mode='experimental_ultra' dispatch")
    def test_ultra_large_9216_dispatch(self):
        A, B = _make_inputs(9216, 9216, 9216, "NT", mx.bfloat16, seed=999)
        C_tac = fast_matmul(A, B, layout="NT", mode="experimental_ultra")
        C_met = _native_metal_matmul(A, B, "NT")
        st_m, _, _ = _verify_pair("mode='experimental_ultra' (DirectInt8Smirnov dispatch) bf16 NT 9216^3", C_tac, C_met)
        self.assertTrue(st_m.all_finite)
        self.assertGreater(st_m.cosine_sim, 0.999)


class TestModularSubcubicCRT(unittest.TestCase):
    """Verify Finite-Ring Modular Sub-Cubic Smirnov <3,3,6; 40> CRT-RNS-NAX (strict_fp32 & GPU fp64)."""

    def test_bit_exact_ring_homomorphism_and_strict_fp32(self):
        M, K, N = 1536, 1536, 3072
        A, B = _make_inputs(M, K, N, "NT", mx.float32, seed=1100)
        C_met = _native_metal_matmul(A, B, "NT")
        C_f64 = _cpu_fp64_matmul(A, B, "NT")

        # 1. Bit-exact ring homomorphism: Direct CRT vs Smirnov <3,3,6; 40> CRT must be 0.000e+0!
        eng_dir = ModularSubcubicCRTEngine(n_moduli=6, frac_bits=22, use_smirnov=False, output_dd=False)
        eng_sm = ModularSubcubicCRTEngine(n_moduli=6, frac_bits=22, use_smirnov=True, output_dd=False)
        C_d = eng_dir.matmul_nt_fp32(A, B)
        C_s = eng_sm.matmul_nt_fp32(A, B)
        mx.eval(C_d, C_s)
        st_hom = compute_error_stats(C_s, C_d)
        self.assertEqual(st_hom.max_abs, 0.0, "Finite-ring Smirnov CRT must be bit-exact vs Direct CRT!")

        # 2. mode="strict_fp32" (S=7, b=26) -> ~3.8e-7 rel_L2 (>2000x more accurate than MLX relaxed fp32!)
        C_st = fast_matmul(A, B, layout="NT", mode="strict_fp32")
        _, st_64, met_64 = _verify_pair("mode='strict_fp32' (Modular Smirnov CRT S=7) fp32 NT 1536x1536x3072", C_st, C_met, C_f64)
        self.assertTrue(st_64.all_finite)
        self.assertLess(st_64.rel_l2, 1.0e-6)
        self.assertLess(st_64.rel_l2 * 1000.0, met_64.rel_l2)

    def test_gpu_fp64_double_precision(self):
        # Full 15-digit IEEE-754 float64 on 8-bit integer GPU cores (including odd padded shape!)
        rng = np.random.default_rng(1150)
        for M, K, N in [(1536, 1536, 3072), (1000, 1010, 1030)]:
            A64 = rng.standard_normal((M, K)) / np.sqrt(K)
            B64 = rng.standard_normal((N, K)) / np.sqrt(K)
            C_f64 = A64 @ B64.T
            C_gpu64 = fast_matmul_fp64(A64, B64, layout="NT")
            # Compare against CPU float64 ground truth (and show Metal fp32 for contrast)
            C_met_f32 = _native_metal_matmul(mx.array(A64.astype(np.float32)), mx.array(B64.astype(np.float32)), "NT")
            _, st_64, _ = _verify_pair(f"fast_matmul_fp64 (Modular Smirnov CRT S=14) {M}x{K}x{N}", C_gpu64, C_met_f32, C_f64)
            self.assertTrue(st_64.all_finite)
            self.assertLess(st_64.rel_l2, 2.0e-14)
            self.assertLess(st_64.max_abs, 1.0e-14)


class TestKronecker280Mode(unittest.TestCase):
    """Verify Register-Fused Streaming Kronecker <6,6,12; 280> (Exact FP16 & Direct-INT8)."""

    def test_kronecker280_exact_fp16_and_direct_int8(self):
        # 1. Exact FP16 (aligned & odd padded)
        ex_eng = Kronecker280ExactEngine()
        for idx, (M, K, N) in enumerate([(1536, 1536, 1536), (1000, 1010, 1030)]):
            A, B = _make_inputs(M, K, N, "NT", mx.float16, seed=1200 + idx)
            C_tac = ex_eng.matmul_nt(A, B)
            C_met = _native_metal_matmul(A, B, "NT")
            C_f64 = _cpu_fp64_matmul(A, B, "NT")
            _, st_64, _ = _verify_pair(f"Kronecker280ExactEngine fp16 NT {M}x{K}x{N}", C_tac, C_met, C_f64)
            self.assertTrue(st_64.all_finite)
            self.assertLess(st_64.rel_l2, 2.5e-3)

        # 2. Direct-INT8 bf16
        i8_eng = Kronecker280DirectInt8Engine()
        A_b, B_b = _make_inputs(1536, 1536, 1536, "NT", mx.bfloat16, seed=1210)
        C_u = i8_eng.matmul_nt(A_b, B_b)
        C_m = _native_metal_matmul(A_b, B_b, "NT")
        C_64 = _cpu_fp64_matmul(A_b, B_b, "NT")
        st_m, _, _ = _verify_pair("Kronecker280DirectInt8Engine bf16 NT 1536^3", C_u, C_m, C_64)
        self.assertTrue(st_m.all_finite)
        self.assertGreater(st_m.cosine_sim, 0.997)


class TestMultiSeedErrorBars(unittest.TestCase):
    """Compute multi-seed error bars (mean +- 95% CI, [min..max]) across S=5 independent seeds."""

    def test_error_bars_summary(self):
        n_seeds = int(os.environ.get("TACHYON_TEST_SEEDS", "5"))
        configs = [
            ("no_quant (EqFP16-NAX) fp32 NT", "no_quant", "NT", mx.float32,  2048, 2048, 2048, False, True),
            ("high_prec (Ozaki-2) fp32 NT", "high_prec",  "NT", mx.float32,  2048, 2048, 2048, False, True),
            ("fast_train bf16 NT",          "fast_train", "NT", mx.bfloat16, 2048, 2048, 2048, False, False),
            ("fast_train bf16 NT (DB)",     "fast_train", "NT", mx.bfloat16, 2048, 2048, 2048, True,  False),
            ("fast_train bf16 NN",          "fast_train", "NN", mx.bfloat16, 2048, 2048, 2048, False, False),
            ("fast_train bf16 TN",          "fast_train", "TN", mx.bfloat16, 2048, 2048, 2048, False, False),
        ]

        print("\n" + "=" * 124)
        print(f"MULTI-SEED ERROR BAR SUMMARY (S={n_seeds} independent random seeds per config, 95% Student-t CI)")
        print("  (fp32 exact/high_prec evaluated vs true CPU FP64; bf16 fast_train evaluated vs Metal mx.matmul)")
        print("-" * 124)
        for label, mode, layout, dt, M, K, N, db, use_fp64 in configs:
            stats_list = []
            for s in range(n_seeds):
                A, B = _make_inputs(M, K, N, layout, dt, seed=1000 + s * 37)
                out = fast_matmul(A, B, layout=layout, mode=mode, diag_balance=db)
                if use_fp64:
                    mx.eval(out)
                    ref = _cpu_fp64_matmul(A, B, layout)
                else:
                    ref = _native_metal_matmul(A, B, layout)
                    mx.eval(out, ref)
                stats_list.append(compute_error_stats(out, ref))
            agg = multi_seed_summary(stats_list)
            print(format_error_bar_row(label, agg), flush=True)
            self.assertTrue(all(st.all_finite for st in stats_list))
            self.assertGreater(agg["cosine_sim"]["min"], 0.9995)
        print("=" * 124, flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
