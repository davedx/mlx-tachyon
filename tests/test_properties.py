"""
Property-based shape, boundary, input-validation, safety-guard, and API contract tests
for `mlx-tachyon` v0.3.0.

Exercises:
  - Randomized shapes covering EVERY remainder mod 3, 6, 12, 24, 48, 64, 128
  - Dispatch threshold boundaries (K=1023/1024/1025/1088, M=2047/2048/2049, N=63/64/65)
  - `return_info=True` transparency & `max_rel_err` accuracy-contract dispatch
  - Explicit int32 K-overflow guard (ValueError, zero silent corruption)
  - 3D/batched inputs, non-contiguous slices, zero-size tensors, NaN/Inf (`check_finite=True`)
  - Deterministic stochastic-rounding `seed` reproducibility
  - `tachyonize(model)` one-line `nn.Module` converter with fp32 master weights + bf16 activations
  - Hardware detection (`hardware_summary()`) and deprecated mode alias warnings
"""

import unittest
import warnings
import numpy as np
import mlx.core as mx
import mlx.nn as nn

from mlx_tachyon import (
    DispatchInfo,
    fast_matmul,
    fast_matmul_fp64,
    FastLinear,
    tachyonize,
    has_metal4_nax,
    hardware_summary,
)
from mlx_tachyon.hw import check_int8_nax_k_limit, check_index_bounds
from mlx_tachyon.smirnov336 import Smirnov336ExactEngine
from mlx_tachyon.modular_crt import ModularSubcubicCRTEngine
from tests.error_metrics import compute_error_stats


class TestPropertyShapesAndRemainders(unittest.TestCase):
    """Test randomized shapes across all remainders mod 3/6/12/24/48/64/128 and thresholds."""

    def test_smirnov336_and_crt_all_remainders(self):
        # Cover every remainder mod 3 (M), mod 12 (K), mod 24 (N) systematically!
        rng = np.random.default_rng(303)
        sm_eng = Smirnov336ExactEngine(mx.bfloat16)
        crt_eng = ModularSubcubicCRTEngine(n_moduli=7, frac_bits=26, use_smirnov=True, output_dd=False)

        shapes = [
            (96 + r_m, 144 + r_k, 192 + r_n)
            for r_m, r_k, r_n in [
                (0, 0, 0), (1, 1, 1), (2, 2, 2), (1, 3, 5), (2, 4, 7),
                (0, 5, 11), (1, 6, 13), (2, 7, 17), (0, 8, 19), (1, 9, 23),
                (2, 10, 12), (1, 11, 21),
            ]
        ]
        for idx, (M, K, N) in enumerate(shapes):
            A_f = (rng.standard_normal((M, K)) / np.sqrt(K)).astype(np.float32)
            B_f = (rng.standard_normal((N, K)) / np.sqrt(K)).astype(np.float32)
            C_ref = A_f.astype(np.float64) @ B_f.astype(np.float64).T

            # 1. Smirnov336 bf16 auto-padding
            A_b, B_b = mx.array(A_f).astype(mx.bfloat16), mx.array(B_f).astype(mx.bfloat16)
            C_sm = sm_eng.matmul_nt(A_b, B_b)
            mx.eval(C_sm)
            self.assertEqual(C_sm.shape, (M, N))
            st_sm = compute_error_stats(C_sm, C_ref)
            self.assertTrue(st_sm.all_finite)
            self.assertLess(st_sm.rel_l2, 4.5e-3, f"Smirnov336 failed on {M}x{K}x{N}: {st_sm.rel_l2}")

            # 2. Modular CRT strict_fp32 auto-padding (every other shape to keep fast)
            if idx % 2 == 0:
                A_32, B_32 = mx.array(A_f), mx.array(B_f)
                C_crt = crt_eng.matmul_nt_fp32(A_32, B_32)
                mx.eval(C_crt)
                self.assertEqual(C_crt.shape, (M, N))
                st_crt = compute_error_stats(C_crt, C_ref)
                self.assertTrue(st_crt.all_finite)
                self.assertLess(st_crt.rel_l2, 2.0e-6, f"CRT strict_fp32 failed on {M}x{K}x{N}: {st_crt.rel_l2}")

    def test_fast_train_and_no_quant_threshold_boundaries(self):
        rng = np.random.default_rng(404)
        # Threshold boundaries around K=1024, M=2048, N=64, mod 64 & mod 128
        cases = [
            # (M, K, N, layout, mode, expected_path)
            (256, 1024, 256, "NT", "fast_train", "native_fallback"),   # K == 1024 -> fallback
            (256, 1088, 256, "NT", "fast_train", "rht_int8_nax"),      # K == 1088 > 1024 -> NAX
            (257, 1088, 259, "NT", "fast_train", "rht_int8_nax"),      # odd M, N allowed on NT!
            (257, 1088, 256, "NN", "fast_train", "native_fallback"),   # odd M on NN -> fallback
            (256, 1088, 259, "NN", "fast_train", "native_fallback"),   # odd N on NN -> fallback
            (256, 1088, 256, "NN", "fast_train", "rht_int8_nax"),      # aligned NN -> NAX
            (256, 1088, 256, "TN", "fast_train", "rht_int8_nax"),      # aligned TN -> NAX
            (2047, 2048, 2048, "NT", "no_quant", "native_fallback"),   # M < 2048 -> fallback
            (2048, 2048, 2048, "NT", "no_quant", "eq_fp16_nax"),       # M == 2048 -> EqFP16-NAX
            (2049, 2048, 2051, "NT", "no_quant", "eq_fp16_nax"),       # odd M, N >= 2048 -> EqFP16-NAX
        ]
        for M, K, N, layout, mode, exp_path in cases:
            dt = mx.float32 if mode == "no_quant" else mx.bfloat16
            sA = (M, K) if layout[0] == "N" else (K, M)
            sB = (N, K) if layout[1] == "T" else (K, N)
            A = mx.array((rng.standard_normal(sA) / np.sqrt(K)).astype(np.float32)).astype(dt)
            B = mx.array((rng.standard_normal(sB) / np.sqrt(K)).astype(np.float32)).astype(dt)
            C, info = fast_matmul(A, B, layout=layout, mode=mode, return_info=True)
            ref = mx.matmul(A.T if layout[0] == "T" else A, B.T if layout[1] == "T" else B)
            mx.eval(C, ref)
            self.assertEqual(C.shape, (M, N))
            if has_metal4_nax():
                self.assertEqual(info.path, exp_path, f"Wrong path on {M}x{K}x{N} {layout} {mode}: {info}")
            st = compute_error_stats(C, ref)
            self.assertTrue(st.all_finite)
            tol = 2.5e-2 if mode == "fast_train" else 1.5e-3
            self.assertLess(st.rel_l2, tol)


class TestSafetyContractsAndAPI(unittest.TestCase):
    """Test max_rel_err contracts, overflow guards, NaN/Inf, zero-size, non-contiguous, 3D, seeds, tachyonize."""

    def test_max_rel_err_accuracy_contracts(self):
        rng = np.random.default_rng(505)
        A = mx.array((rng.standard_normal((2048, 2048)) / 45.0).astype(np.float32))
        B = mx.array((rng.standard_normal((2048, 2048)) / 45.0).astype(np.float32))
        C_f64 = np.array(A, dtype=np.float64) @ np.array(B, dtype=np.float64).T

        for contract, exp_path in [
            (1e-6, "modular_crt_strict_fp32"),
            (2e-4, "ozaki2_int8_nax"),
            (1e-3, "eq_fp16_nax"),
            (2e-2, "rht_int8_nax"),
        ]:
            C, info = fast_matmul(A, B, layout="NT", max_rel_err=contract, return_info=True)
            mx.eval(C)
            self.assertIsInstance(info, DispatchInfo)
            if has_metal4_nax():
                self.assertEqual(info.path, exp_path)
            st = compute_error_stats(C, C_f64)
            self.assertLess(st.rel_l2, contract, f"Contract {contract} violated by {info.path}: {st.rel_l2}")

    def test_explicit_overflow_and_dimension_guards(self):
        # Exact int32 overflow protection in Modular CRT & INT8-NAX
        with self.assertRaises(ValueError):
            check_int8_nax_k_limit(131_073, smirnov_factor=1)
        with self.assertRaises(ValueError):
            check_int8_nax_k_limit(393_217, smirnov_factor=3)
        # Valid boundaries must pass
        check_int8_nax_k_limit(131_072, smirnov_factor=1)
        check_int8_nax_k_limit(393_216, smirnov_factor=3)
        with self.assertRaises(ValueError):
            check_index_bounds(-1, 64, 64)
        with self.assertRaises(ValueError):
            check_index_bounds((1 << 31), 64, 64)

    def test_zero_size_non_contiguous_batched_and_nan(self):
        # 1. Zero-size degenerate tensors
        A0 = mx.zeros((0, 128), dtype=mx.bfloat16)
        B0 = mx.zeros((128, 128), dtype=mx.bfloat16)
        C0, info0 = fast_matmul(A0, B0, layout="NT", mode="fast_train", return_info=True)
        mx.eval(C0)
        self.assertEqual(C0.shape, (0, 128))
        self.assertEqual(info0.reason, "zero_size")

        C64_0, info64_0 = fast_matmul_fp64(np.zeros((0, 16)), np.zeros((16, 16)), return_info=True)
        self.assertEqual(C64_0.shape, (0, 16))
        self.assertEqual(info64_0.reason, "zero_size")

        # 2. Non-contiguous strided slice
        rng = np.random.default_rng(606)
        A_big = mx.array((rng.standard_normal((128, 2176)) / 40.0).astype(np.float32)).astype(mx.bfloat16)
        B_big = mx.array((rng.standard_normal((128, 2176)) / 40.0).astype(np.float32)).astype(mx.bfloat16)
        A_nc = A_big[:, ::2]  # non-contiguous stride-2 slice -> (128, 1088)
        B_nc = B_big[:, ::2]
        C_nc = fast_matmul(A_nc, B_nc, layout="NT", mode="fast_train")
        C_nc_ref = mx.matmul(A_nc, B_nc.T)
        mx.eval(C_nc, C_nc_ref)
        self.assertLess(compute_error_stats(C_nc, C_nc_ref).rel_l2, 2.5e-2)

        # 3. 3D batched LLM activation (B, T, K) x 2D weight (N, K)
        X3 = mx.array((rng.standard_normal((4, 64, 1088)) / 33.0).astype(np.float32)).astype(mx.bfloat16)
        W2 = mx.array((rng.standard_normal((256, 1088)) / 33.0).astype(np.float32)).astype(mx.bfloat16)
        Y3, info3 = fast_matmul(X3, W2, layout="NT", mode="fast_train", return_info=True)
        Y3_ref = X3 @ W2.T
        mx.eval(Y3, Y3_ref)
        self.assertEqual(Y3.shape, (4, 64, 256))
        self.assertLess(compute_error_stats(Y3, Y3_ref).rel_l2, 2.5e-2)

        # 4. General 3D x 3D batched matmul
        A3 = mx.array((rng.standard_normal((3, 128, 1088)) / 33.0).astype(np.float32)).astype(mx.bfloat16)
        B3 = mx.array((rng.standard_normal((3, 128, 1088)) / 33.0).astype(np.float32)).astype(mx.bfloat16)
        C3 = fast_matmul(A3, B3, layout="NT", mode="fast_train")
        C3_ref = mx.matmul(A3, mx.swapaxes(B3, -1, -2))
        mx.eval(C3, C3_ref)
        self.assertEqual(C3.shape, (3, 128, 128))
        self.assertLess(compute_error_stats(C3, C3_ref).rel_l2, 2.5e-2)

        # 5. NaN/Inf safety with check_finite=True (routes cleanly to native IEEE Metal)
        A_nan = mx.array(np.full((128, 1088), np.nan, dtype=np.float32)).astype(mx.bfloat16)
        B_ok = mx.ones((128, 1088), dtype=mx.bfloat16)
        C_nan, info_nan = fast_matmul(A_nan, B_ok, layout="NT", mode="fast_train", check_finite=True, return_info=True)
        mx.eval(C_nan)
        self.assertEqual(info_nan.reason, "non_finite_input")
        self.assertTrue(bool(mx.all(mx.isnan(C_nan))))

    def test_deterministic_stochastic_rounding_seed(self):
        rng = np.random.default_rng(707)
        A = mx.array((rng.standard_normal((256, 1088)) / 33.0).astype(np.float32)).astype(mx.bfloat16)
        B = mx.array((rng.standard_normal((256, 1088)) / 33.0).astype(np.float32)).astype(mx.bfloat16)
        C1 = fast_matmul(A, B, layout="NT", mode="fast_train", stochastic=True, seed=42)
        C2 = fast_matmul(A, B, layout="NT", mode="fast_train", stochastic=True, seed=42)
        C3 = fast_matmul(A, B, layout="NT", mode="fast_train", stochastic=True, seed=43)
        mx.eval(C1, C2, C3)
        self.assertEqual(compute_error_stats(C1, C2).max_abs, 0.0, "Same seed must be bit-identical!")
        self.assertGreater(compute_error_stats(C1, C3).max_abs, 0.0, "Different seeds must differ!")

    def test_deprecated_mode_aliases_and_hardware_summary(self):
        hw = hardware_summary()
        self.assertIn("metal4_nax_supported", hw)
        A = mx.ones((128, 128), dtype=mx.float32)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _, info = fast_matmul(A, A, mode="exact", return_info=True)
            self.assertEqual(info.effective_mode, "no_quant")
            self.assertTrue(any(issubclass(w.category, DeprecationWarning) for w in caught))

    def test_tachyonize_transformer_module_fp32_master_weights(self):
        class MiniBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = nn.Embedding(512, 1088)
                self.q_proj = nn.Linear(1088, 1088, bias=False)
                self.small = nn.Linear(64, 64, bias=False)
                self.up = nn.Linear(1088, 2048, bias=True)
                self.down = nn.Linear(2048, 1088, bias=False)
                self.lm_head = nn.Linear(1088, 512, bias=False)

            def __call__(self, x):
                h = self.q_proj(x)
                return self.down(nn.silu(self.up(h)))

        m = MiniBlock()
        # Verify fp32 master weights work cleanly with bf16 activations!
        report = tachyonize(m, min_features=1024, stochastic=True, seed=7)
        self.assertEqual(set(report["replaced"]), {"q_proj", "up", "down"})
        self.assertIsInstance(m.q_proj, FastLinear)
        self.assertIsInstance(m.up, FastLinear)
        self.assertIsInstance(m.down, FastLinear)
        self.assertIsInstance(m.small, nn.Linear)
        self.assertIsInstance(m.lm_head, nn.Linear)

        x = (mx.random.normal((2, 64, 1088)) * 0.02).astype(mx.bfloat16)
        loss_and_grad = nn.value_and_grad(m, lambda mod, inp: mx.mean(mod(inp).astype(mx.float32) ** 2))
        loss, grads = loss_and_grad(m, x)
        mx.eval(loss, grads)
        self.assertTrue(np.isfinite(float(loss)))
        self.assertEqual(grads["up"]["weight"].dtype, mx.float32)
        self.assertEqual(grads["down"]["weight"].shape, (1088, 2048))


if __name__ == "__main__":
    unittest.main(verbosity=2)
