# Verification, Accuracy & Unit Test Results

Extraordinary speedups deserve rigorous correctness verification. This document explains what our unit test suite checks, translates the numerical error statistics into plain English, and records the full results from running [`python3 -m tests.verify_report`](tests/verify_report.py) on Apple M5 Max.

---

## Plain-English Summary

Every `mlx-tachyon` mode behaves mathematically as designed — **zero NaNs, zero Infs, zero hidden outlier cells, and razor-thin variance across random matrices**:

1. **`mode="no_quant"` for `float32` (`EqFP16-NAX`) is 2.6× more accurate than MLX's default relaxed `float32` on M5:**
   - Typical error vs true 64-bit math: **~0.029%** (about 3 parts in 10,000).
   - Default MLX `0.32.4` `mx.matmul(float32)` error on M5 Max: **~0.077%**, because Metal 4's `relaxed_precision=true` path truncates `float32` inputs toward zero to 10-bit TF32 precision (verified empirically: $1 + 0.75 \cdot 2^{-10} \to 1.0000000000$, whereas IEEE FP16 round-to-nearest-even gives $1.0009765625$).
   - Even on extreme numbers (`10¹⁸ × 10⁻¹⁸`) that overflow raw 16-bit math to infinity, exact power-of-2 row equilibration holds error at **0.029%**. For **strict IEEE-754 `float32`** (`3.8e-7`), use `mode="strict_fp32"`.
2. **`mode="no_quant"` for `bfloat16` (Smirnov $\langle 3,3,6; 40 \rangle$) is effectively indistinguishable from native `bfloat16`:**
   - Regular Metal `bfloat16` already has **~0.17%** error vs 64-bit math (`bfloat16` only has 7 mantissa bits).
   - Our sub-cubic Smirnov engine does **35% fewer multiplications** and achieves **~0.18%** error vs 64-bit math.
   - Its **median difference (`p50`) against regular Metal `bfloat16` is literally `0.0`** — over half of all 4.7 million output entries come out **bit-for-bit identical** to standard Metal `bfloat16` (including on odd auto-padded shapes like `1000×1010×1030`).
3. **`mode="high_prec"` (`Ozaki-2`) is ~9.3× more accurate than regular Metal `float32`:**
   - Typical error vs 64-bit math: **~0.008%** (8 parts in 100,000, >4 decimal digits of accuracy), computed entirely on 8-bit integer silicon via two residual slices.
4. **`mode="fast_train"` (LLM training, `bfloat16`) has ~1.2% zero-bias noise, safe for training:**
   - **~1.2%** elementwise noise (`cosine similarity = 0.99993`) across forward outputs and `FastLinear` backward gradients (`dX`, `dW`), with **essentially zero mean bias (`~10⁻⁸`)** so updates do not drift over thousands of steps.
   - **Unbiased stochastic rounding verified:** Averaging $T = 16$ runs with `stochastic=True` shrinks the error by **exactly 4.00×** (`ratio = 0.250` vs theoretical $1/\sqrt{16} = 0.250$), proving the rounding error is pure zero-mean noise.
   - **Adversarial outliers handled:** On a synthetic 100× non-stationary $K$-block stress test where plain INT8 suffers **74.9% error**, turning on `diag_balance=True` collapses error **62×** down to **1.2%**.
5. **`mode="ultra"` (Direct-INT8 Smirnov, up to 2.66× faster on giant matrices) has ~3.1% zero-bias noise:**
   - `cosine similarity = 0.99952`, cleanly bounded with zero blowups — higher noise than `fast_train` in exchange for skipping multi-gigabyte intermediate tensors to break 122.4 TOPS.

---

## What the Unit Test Suite Tests

The suite lives in [`tests/`](tests/) (`error_metrics.py`, `test_correctness.py`, `test_properties.py`, `verify_report.py`) and runs with zero extra dependencies beyond `mlx` and `numpy`:

- `test_correctness.py` (**17 tests**): full-matrix error distributions, 5-seed 95% Student-$t$ CI error bars, `FastLinear` `y`/`dX`/`dW`/`db` gradient checks, adversarial outliers/non-stationary/extreme-range tests, $T=16$ stochastic-rounding unbiasedness, and First/Mid/Last 10 raw value spot checks.
- `test_properties.py` (**8 tests**): randomized shapes covering every remainder mod 3/6/12/24/48/64/128, dispatch threshold boundaries, `max_rel_err` contracts, `return_info=True`, explicit `int32` $K$-overflow guards, 3D/batched & non-contiguous inputs, zero-size tensors, `NaN`/`Inf` handling, deterministic SR seeds, and `tachyonize(model)` with `fp32` master weights + `bf16` activations.

```bash
# Fast default suite (~14s GPU): all modes, layouts, dtypes, gradients, adversarial tests & 5-seed error bars
python3 -m tests.verify_report

# Include huge 6144x6144x12288 exact Smirnov & 9216^3 ultra dispatch tests
python3 -m tests.verify_report --large --seeds 5

# Or via Python's built-in unittest / pytest
python3 -m unittest -v tests/test_correctness.py
```

For **every single entry** $E_{ij} = \hat{C}_{ij} - C_{ij}^{\text{ref}}$ of each output matrix, [`tests/error_metrics.py`](tests/error_metrics.py) computes:
- `all_finite` (zero NaN/Inf across all elements)
- Signed `bias` ($\mu_E$), standard deviation (`std`, $\sigma_E$), and noise-to-signal ratio (`NSR` = $\sigma_E / \sigma_{\text{ref}}$)
- Tail quantiles of $|E_{ij}|$: `p50` (median), `p95`, `p99`, `p99.9`, and **`max`** (single worst cell in the entire matrix)
- Relative Frobenius L2 error (`rel_L2`) and cosine similarity (`cos`)
- **First 10, middle 10, and last 10 raw entries** printed side-by-side against regular Metal `mx.matmul` (and CPU `float64` ground truth)

---

## Recorded Test Run Results (Apple M5 Max, MLX `0.32.4`)

**Command:** `python3 -m tests.verify_report`  
**Outcome:** `Ran 25 tests in 13.164s — OK` *(17 correctness + 8 property/safety tests; 2 `--large` tests skipped by default)*

### 1. Multi-Seed Error Bars (`2048×2048×2048`, $S = 5$ Independent Seeds, 95% Student-$t$ CI)

| Configuration | Reference | `rel_L2` (mean ± 95% CI) | `[min .. max]` | `p99 |err|` (mean ± 95% CI) | `max |err|` (mean ± 95% CI) |
|---|---|---:|---:|---:|---:|
| `exact` (`EqFP16-NAX`) `fp32` `NT` | CPU `FP64` | **`2.926e-4 ± 1.04e-7`** | `[2.93e-4 .. 2.93e-4]` | `1.67e-5 ± 1.6e-8` | `3.39e-5 ± 2.5e-6` |
| `high_prec` (`Ozaki-2`) `fp32` `NT` | CPU `FP64` | **`8.228e-5 ± 2.68e-7`** | `[8.21e-5 .. 8.26e-5]` | `4.78e-6 ± 1.4e-8` | `1.11e-5 ± 1.1e-6` |
| *Baseline: Metal `mx.matmul` `fp32` `NT`* | *CPU `FP64`* | *`7.679e-4`* | — | *`4.38e-5`* | *`9.40e-5`* |
| `fast_train` `bf16` `NT` | Metal `bf16` | **`1.191e-2 ± 2.61e-5`** | `[1.19e-2 .. 1.19e-2]` | `7.32e-4 ± 0.0e+0` | `1.44e-3 ± 6.8e-5` |
| `fast_train` `bf16` `NT` (`diag_balance`) | Metal `bf16` | **`1.200e-2 ± 2.33e-5`** | `[1.20e-2 .. 1.20e-2]` | `7.32e-4 ± 0.0e+0` | `1.54e-3 ± 1.1e-4` |
| `fast_train` `bf16` `NN` | Metal `bf16` | **`1.193e-2 ± 1.47e-5`** | `[1.19e-2 .. 1.20e-2]` | `7.32e-4 ± 0.0e+0` | `1.47e-3 ± 4.2e-6` |
| `fast_train` `bf16` `TN` | Metal `bf16` | **`1.194e-2 ± 2.42e-5`** | `[1.19e-2 .. 1.20e-2]` | `7.32e-4 ± 0.0e+0` | `1.45e-3 ± 3.4e-5` |

### 2. Full Matrix Coverage, Autograd & Adversarial Stress Tests

| Test Case | Shape / Dtype | Elements | vs Metal `rel_L2` | vs `FP64` `rel_L2` | Cosine Sim | Bias ($\mu_E$) | `p99` / `max \|err\|` |
|---|---|---:|---:|---:|---:|---:|---:|
| `EqFP16-NAX` non-aligned | `2100×2048×2300` `fp32` | 4,830,000 | `8.729e-4` | **`2.928e-4`** | `1.000000` | `-6.62e-9` | `1.67e-5` / `3.45e-5` |
| `EqFP16-NAX` `1e+18 × 1e-18` | `2048^3` `fp32` | 4,194,304 | `8.747e-4` | **`2.939e-4`** | `1.000000` | `-4.03e-6` | `3.43e-2` / `7.43e-2` |
| `EqFP16-NAX` 20-decade rows | `2048^3` `fp32` | 4,194,304 | `8.816e-4` | **`2.971e-4`** | `1.000000` | — | *(all finite, 2.6× < Metal)* |
| `Smirnov336Exact` `fp16` | `1536×1536×3072` `fp16` | 4,718,592 | `8.601e-4` | **`8.354e-4`** | `1.000000` | `+1.52e-10` | `5.59e-5` / `1.14e-4` |
| `Smirnov336Exact` `bf16` | `1536×1536×3072` `bf16` | 4,718,592 | `1.686e-3` *(p50=0!)* | **`1.829e-3`** | `0.999998` | `-1.14e-8` | `1.39e-4` / `4.73e-4` |
| `Smirnov336Exact` odd padded | `1000×1010×1030` `bf16` | 1,030,000 | `1.755e-3` *(p50=0!)* | **`1.875e-3`** | `0.999998` | `-8.14e-8` | `1.95e-4` / `5.12e-4` |
| `Ozaki-2` (`high_prec`) rect | `2048×3072×1536` `fp32` | 3,145,728 | `7.759e-4` | **`8.625e-5`** | `1.000000` | `-9.06e-11` | `4.08e-6` / `9.89e-6` |
| `fast_train` LLM `125m` `dW` | `2048×16384×768` `bf16` `TN` | 1,572,864 | **`1.355e-2`** | — | `0.999908` | `+4.34e-8` | `2.75e-4` / `6.10e-4` |
| `FastLinear` Forward `y` | `4×512×2048→2048` `bf16` | 4,194,304 | **`1.202e-2`** | — | `0.999928` | `+3.31e-6` | `1.56e-2` / `3.12e-2` |
| `FastLinear` Backward `dX` | `4×512×2048` `bf16` `NN` | 4,194,304 | **`1.196e-2`** | — | `0.999928` | `+5.97e-7` | `2.93e-3` / `6.84e-3` |
| `FastLinear` Backward `dW` | `2048×2048` `bf16` `TN` | 4,194,304 | **`1.189e-2`** | — | `0.999929` | `+1.66e-5` | `6.99e-2` / `1.56e-1` |
| Adversarial: Zero Matrix | `2048^3` `bf16` (DB) | 4,194,304 | **`0.000e+0`** | — | `1.000000` | `0.0` | `0.0` / `0.0` |
| Adversarial: Identity ($A I^T$) | `2048^3` `bf16` | 4,194,304 | **`8.449e-3`** | — | `0.999964` | `-2.42e-6` | `1.17e-2` / `2.34e-2` |
| Adversarial: 50× LLM Outliers | `2048^3` `bf16` (DB) | 4,194,304 | **`7.586e-3`** *(no-DB: `2.86e-2`)* | — | `0.999971` | `-8.79e-8` | `1.95e-3` / `5.37e-3` |
| Adversarial: 100× $K$-Blocks | `2048^3` `bf16` (DB) | 4,194,304 | **`1.206e-2`** *(no-DB: `7.49e-1`)* | — | `0.999927` | `+1.40e-7` | `7.32e-4` / `1.46e-3` |
| Stochastic Rounding ($T=16$) | `2048^3` `bf16` | 4,194,304 | `1.663e-2 → 4.157e-3` | **ratio `0.250`** | *(theory `0.250`)* | `+4.63e-10` | — |
| `DirectInt8Smirnov` (`ultra`) | `2304×1536×3072` `bf16` | 7,077,888 | `3.091e-2` | **`3.087e-2`** | `0.999524` | `-3.17e-7` | `2.05e-3` / `4.62e-3` |
| `ModularSubcubicCRT` Homomorphism | `1536×1536×3072` `fp32` | 4,718,592 | **`0.000e+0`** *(bit-exact vs Direct CRT!)* | `6.011e-6` | `1.000000` | `0.0` | `0.0` / `0.0` |
| `mode="strict_fp32"` (CRT `S=7`) | `1536×1536×3072` `fp32` | 4,718,592 | `7.680e-4` | **`3.817e-7`** *(2,010× < Metal!)* | `1.000000` | `-5.56e-12` | `2.71e-8` / `6.52e-8` |
| `fast_matmul_fp64` (CRT `S=14`) | `1536×1536×3072` `fp64` | 4,718,592 | — | **`5.912e-15`** *(15-digit IEEE!)* | `1.000000` | `+8.16e-20` | `4.16e-16` / `9.38e-16` |
| `fast_matmul_fp64` odd padded | `1000×1010×1030` `fp64` | 1,030,000 | — | **`4.905e-15`** *(15-digit IEEE!)* | `1.000000` | `+2.13e-18` | `4.25e-16` / `8.74e-16` |
| `Kronecker280Exact` `fp16` | `1536^3` & `1000×1010×1030` | 2,359,296 | `1.692e-3` | **`1.680e-3`** | `0.999999` | `+1.55e-8` | `1.23e-4` / `2.83e-4` |
| `Kronecker280DirectInt8` `bf16` | `1536^3` `bf16` | 2,359,296 | `6.192e-2` | `6.190e-2` | `0.998090` | `+3.01e-7` | `4.54e-3` / `1.01e-2` |
| Small/Odd Fallback (`127×193×251`, etc.) | `bf16` `NT/NN/TN` | — | **`0.000e+0`** *(bit-identical)* | — | `1.000000` | `0.0` | `0.0` / `0.0` |

---

## Sample Raw-Value Spot-Checks (First / Mid / Last Entries)

### A. `mode="exact"` (`EqFP16-NAX`) on Extreme `1e+18 × 1e-18` (`float32` `2048^3`)
Notice how `Tac - FP64` is consistently smaller than `Met - FP64`:

```text
Region     (row, col) |    Metal (raw) |  Tachyon (raw) |   Tac - Metal |    FP64 (true) |    Tac - FP64 |    Met - FP64
first   (    0,    0) |  -1.152792e+01 |  -1.155344e+01 |   -2.5519e-02 |  -1.154990e+01 |   -3.5385e-03 |   +2.1981e-02
first   (    0,    1) |  +6.769558e+01 |  +6.777212e+01 |   +7.6538e-02 |  +6.776355e+01 |   +8.5646e-03 |   -6.7973e-02
first   (    0,    2) |  +4.605357e+01 |  +4.607498e+01 |   +2.1404e-02 |  +4.607436e+01 |   +6.1364e-04 |   -2.0791e-02
................................................................................................................
mid     ( 1024,    2) |  -6.305313e+00 |  -6.283010e+00 |   +2.2304e-02 |  -6.298411e+00 |   +1.5402e-02 |   -6.9020e-03
mid     ( 1024,    3) |  +4.823521e+01 |  +4.825098e+01 |   +1.5778e-02 |  +4.824961e+01 |   +1.3713e-03 |   -1.4406e-02
mid     ( 1024,    4) |  +2.508864e+01 |  +2.512153e+01 |   +3.2892e-02 |  +2.511024e+01 |   +1.1291e-02 |   -2.1602e-02
................................................................................................................
last    ( 2047, 2042) |  +4.076324e+01 |  +4.080103e+01 |   +3.7788e-02 |  +4.079235e+01 |   +8.6777e-03 |   -2.9111e-02
last    ( 2047, 2043) |  -4.476167e+01 |  -4.478148e+01 |   -1.9814e-02 |  -4.478682e+01 |   +5.3393e-03 |   +2.5153e-02
last    ( 2047, 2044) |  +1.831031e+01 |  +1.829758e+01 |   -1.2724e-02 |  +1.831050e+01 |   -1.2922e-02 |   -1.9788e-04
```

### B. `mode="fast_train"` (`bfloat16` `NT` `2048^3`)
Raw values vs native Metal `mx.matmul(bfloat16)` (`rel_L2 = 1.191e-2`, `cos = 0.999929`):

```text
Region     (row, col) |    Metal (raw) |  Tachyon (raw) |   Tac - Metal
first   (    0,    0) |  -9.826660e-03 |  -9.643555e-03 |   +1.8311e-04
first   (    0,    1) |  +1.300049e-02 |  +1.281738e-02 |   -1.8311e-04
first   (    0,    5) |  +3.320312e-02 |  +3.320312e-02 |   +0.0000e+00
........................................................................
mid     ( 1023, 2044) |  +4.272461e-02 |  +4.272461e-02 |   +0.0000e+00
mid     ( 1024,    1) |  +1.757812e-02 |  +1.745605e-02 |   -1.2207e-04
mid     ( 1024,    3) |  -2.014160e-02 |  -2.026367e-02 |   -1.2207e-04
........................................................................
last    ( 2047, 2045) |  -4.211426e-03 |  -3.967285e-03 |   +2.4414e-04
last    ( 2047, 2046) |  -3.845215e-03 |  -3.631592e-03 |   +2.1362e-04
last    ( 2047, 2047) |  -7.373047e-02 |  -7.373047e-02 |   +0.0000e+00
```
