# mlx-tachyon

**Faster matrix multiplication for Apple Silicon (MLX / Metal 4) — beating MLX's `mx.matmul` by +30% to +211% (3.11×), breaking M5 Max's 16-bit and 8-bit ceilings, and unlocking 13.7× faster 15-digit IEEE-754 `float64` on 8-bit integer GPU cores.**

---

## What is this?

`mlx-tachyon` is an open-source drop-in matrix multiplication library for [Apple MLX](https://github.com/ml-explore/mlx) built for M5-series Apple Silicon GPUs.

MLX's built-in `mx.matmul` already achieves ~93% of the M5 Max's physical 16-bit compute ceiling (~59 out of 63.8 TFLOP/s), so conventional kernel tuning cannot go much faster. `mlx-tachyon` breaks past that wall with **new algorithms** instead of tuning BLAS parameters:

1. **Exact sub-cubic matrix multiplication (`mode="exact"`):** Auto-compiles pure-dyadic Smirnov $\langle 3,3,6; 40 \rangle$ (`1.35×` fewer multiplies) and **Register-Fused Streaming Kronecker $\langle 6,6,12; 280 \rangle$** (`1.543×` fewer multiplies, 4× lower leaf memory) plus exact power-of-2 row equilibration — **100% floating-point with zero INT8 quantization**, reaching **77.00 TFLOP/s (+81.7% over MLX, 21% above M5 Max's 63.8 TF physical 16-bit roof!)** and beating MLX `float32` by up to **+77%** while being **2.6× more accurate** on standard shapes.
2. **Finite-ring modular sub-cubic arithmetic (`mode="strict_fp32"` & `fast_matmul_fp64`):** Runs pure-dyadic Smirnov $\langle 3,3,6; 40 \rangle$ *inside* pairwise-coprime odd residue rings $\mathbb{Z}/m_s\mathbb{Z}$ (`0.000e+0` bit-exact homomorphism — zero sub-cubic numerical instability!) with 1-cycle Barrett reduction and 72-bit triple-float CRT reconstruction on 8-bit integer NAX cores — delivering **strict IEEE-754 `float32` (`3.8e-7`, 2,018× more accurate than MLX `fp32`) up to +69.7% faster than M5 Max's strict-FP32 hardware**, and **full 15-digit IEEE-754 `float64` (`5.9e-15` rel error, `max|err| < 1e-15`) at 6.79 TFLOP/s (`13.73×` faster than Apple CPU Accelerate `FP64`!)** on a GPU that has no native `double` matrix hardware.
3. **LLM-training-grade Hadamard INT8-NAX (`mode="fast_train"`):** Maps standard `bfloat16`/`float16`/`float32` matrices onto M5 Max's **122.4 TOPS** INT8 Neural Accelerators (`mpp::tensor_ops::matmul2d`) using bilinear diagonal channel balancing ($\Lambda \Lambda^{-1} = I$), vectorized atomic-max column transforms, and optional unbiased stochastic rounding — speeding up a **full 21-GEMM Llama-3-8B training layer (forward + backward) by +41.0% (1.41×)** while matching native `bfloat16` training loss.
4. **Sub-cubic + Direct-INT8 synthesis (`mode="ultra"`):** Fuses Smirnov $\langle 3,3,6; 40 \rangle$ and Kronecker $\langle 6,6,12; 280 \rangle$ directly with Randomized Hadamard INT8 encoding, reaching **129.1 TFLOP/s (peak 130.8 TF, 2.66×)** at $18432^3$ and **131.5 TFLOP/s (peak 131.9 TF, +211.2% / 3.11× faster than MLX `bfloat16`)** at $24576^3$.

---

## Who is it for?

`mlx-tachyon` is built for people pushing Apple Silicon GPUs hard on dense matrix math:

- **LLM trainers & fine-tuners on Mac Studio / MacBook Pro (M5 family):** Speed up `bfloat16`/`float16` forward and backward passes with drop-in `FastLinear` layers or `fast_matmul(..., mode="fast_train")`.
- **Scientific computing, numerical linear algebra & `float32` workloads:** Get **+30% to +77% faster** `float32` matmuls with **better accuracy** than MLX's default relaxed `float32` (`mode="exact"`), or **10× higher accuracy** (`7.57e-5` rel error) via `mode="high_prec"`.
- **Large-matrix & high-batch workloads:** Dense multiplications at $9216^3$–$18432^3$ (e.g., spectral methods, large-batch projections, embedding/covariance matrices) see the biggest gains — up to **+49% exact** and **+166% (2.66×) ultra**.
- **GPU & ML systems researchers:** Full Metal 4 NAX microbenchmarks (`applegpu_g17s`), DCE-proof hardware probes, and reproducible scripts covering every experiment.

### Which workloads benefit the most (and when to stick with `mx.matmul`)

| Workload | Expected Speedup | Recommended Mode |
|---|---|---|
| **Large LLM training (`>= 1B–70B`**, hidden dims `>= 2048`, `M >= 4096`) | **+30% to +45%** end-to-end linear ops (**+41%** full Llama-3-8B layer) | `mode="fast_train"` / `FastLinear` |
| **Small LLM training (`~125M–350M`, e.g. `d=768, ffn=2048, M=16384`)** | **+10% to +58%** on wide MLPs (`down`/`up`) and large-vocab LM heads (`32k+`); smaller `Q/K/V` projections stay native | `mode="fast_train"` on MLP / large projections |
| **`float32` dense GEMMs (`>= 2048`)** | **+29% to +77%** faster **and** up to **2.6× more accurate** than MLX `fp32` | `mode="exact"` |
| **Huge `bfloat16` / `float16` GEMMs (`>= 12288^3`)** | **+26% to +49%** (exact FP) or **+114% to +166%** (Direct-INT8 Smirnov) | `mode="exact"` or `mode="ultra"` |
| **Single-token LLM decode (`M = 1`) or tiny matrices (`< 1024`)** | No gain (memory-bandwidth bound) — `mlx-tachyon` falls back cleanly to `mx.matmul` | Native `mx.matmul` |

> **Hardware requirement:** Requires an Apple Silicon Mac with **Metal 4 / Neural Accelerators (M5 family)** for the custom `mpp::tensor_ops::matmul2d` kernels (developed and verified on Apple M5 Max, 128 GB unified memory, macOS 27.2.1, MLX `0.32.4`).

---

## How do you use it?

### Install

```bash
git clone https://github.com/davedx/mlx-tachyon.git
cd mlx-tachyon
pip install -e .
```

### Option 1: Drop-in `fast_matmul`

Choose the mode that matches your accuracy and speed needs:

- **`mode="fast_train"`** — Best for LLM training (`NT`, `NN`, `TN`, `TT` layouts; supports `diag_balance=True` for extreme outlier channels and `stochastic=True` for unbiased gradients).
- **`mode="exact"`** — 100% floating-point (zero INT8 quantization). Uses `EqFP16-NAX` for `float32` and auto-compiled Smirnov $\langle 3,3,6; 40 \rangle$ for large matrices (`NT` layout).
- **`mode="high_prec"`** — Ultra-high-precision 2-slice Ozaki RHT-INT8 (`~7.6e-5` rel error, 10× more accurate than MLX `float32`, `NT` layout).
- **`mode="ultra"`** — Maximum throughput on huge `bfloat16` matrices (`>= 9216^3`, `NT` layout), breaking M5 Max's 122.4 TOPS INT8 ceiling at `>= 15360^3`.

```python
import mlx.core as mx
from mlx_tachyon import fast_matmul

A = mx.random.normal((4096, 4096)).astype(mx.bfloat16)
B = mx.random.normal((14336, 4096)).astype(mx.bfloat16)

# 1. LLM-training-grade (A @ B.T, supports NT / NN / TN / TT)
C_train = fast_matmul(A, B, layout="NT", mode="fast_train", diag_balance=True)

# 2. 100% exact floating-point (zero INT8)
C_exact = fast_matmul(A.astype(mx.float32), B.astype(mx.float32), layout="NT", mode="exact")

# 3. Ultra-high-precision (~7.6e-5 rel L2 error, 10x more accurate than MLX fp32)
C_hp = fast_matmul(A.astype(mx.float32), B.astype(mx.float32), layout="NT", mode="high_prec")

# 4. Ultra throughput on huge matrices (>= 9216^3 bf16 NT; breaks 122.4 TOPS at >= 15360^3)
A_big = mx.random.normal((15360, 15360)).astype(mx.bfloat16)
B_big = mx.random.normal((15360, 15360)).astype(mx.bfloat16)
C_ultra = fast_matmul(A_big, B_big, layout="NT", mode="ultra")
```

### Option 2: Drop-in Autograd `FastLinear` Layer

Drop `FastLinear` directly into an `mlx.nn.Module` in place of `nn.Linear`. Both forward (`NT`) and backward (`dX` `NN`, `dW` `TN`) are wired through MLX autograd (`@mx.custom_function` + `.vjp`):

```python
import mlx.core as mx
import mlx.nn as nn
from mlx_tachyon import FastLinear

layer = FastLinear(4096, 14336, bias=False, dtype=mx.bfloat16, stochastic=True)
x = mx.random.normal((4, 1024, 4096)).astype(mx.bfloat16) * 0.02

loss_and_grad = nn.value_and_grad(layer, lambda m, inp: mx.mean(m(inp) ** 2))
loss, grads = loss_and_grad(layer, x)
mx.eval(loss, grads)
```

---

## Technical Details & Headline Results

All measurements below were recorded on **Apple M5 Max (`applegpu_g17s`, 128 GB unified memory, macOS 27.2.1, MLX `0.32.4`)**.

| Mode | Algorithm | Precision / Fidelity | Peak Throughput | Speedup vs MLX | Key Milestone |
|---|---|---|---|---|---|
| **`exact`** | Auto-Compiled **EqSmirnov336** ($\langle 3,3,6; 40 \rangle$) + **Kronecker-280** ($\langle 6,6,12; 280 \rangle$) + **EqFP16-NAX** | **100% floating-point (zero INT8)**: `2.93e-4` on `fp32` (2.6× more accurate than MLX `fp32`), `8.35e-4`–`1.70e-3` on `fp16`/`bf16` | **77.00 TFLOP/s** (`fp16`)<br>**68.99 TFLOP/s** (`bf16`)<br>**61.67 TFLOP/s** (`fp32`) | **+32.3% to +81.7%** (`bf16`/`fp16`)<br>**+29.7% to +77.4%** (`fp32`) | **Breaks M5 Max's `63.8 TF` 16-bit roof by +21%** |
| **`strict_fp32` / `fp64`** | **Finite-Ring Modular Sub-Cubic Smirnov CRT-RNS-NAX** (Barrett + 72-bit Triple-Float CRT) | **`3.80e-7`** (`strict_fp32`, 2,018× > MLX `fp32`)<br>**`5.91e-15`** (`fast_matmul_fp64`, 15-digit IEEE `fp64`!) | **14.2–17.3 TFLOP/s** (`strict_fp32`)<br>**6.79 TFLOP/s** (`float64`) | **+26% to +69.7%** vs strict-FP32 NAX<br>**13.73× faster** than CPU Accelerate `FP64` | **Bit-exact (`0.0`) sub-cubic homomorphism + GPU `FP64` on INT8 cores!** |
| **`fast_train`** | Atomic-Max Vectorized **DB-RHT-INT8-NAX** & Unbiased **SR-RHT-INT8** (`NT`/`NN`/`TN`/`TT`) | LLM-training-grade: 100-step Llama AdamW convergence `+0.0082` loss gap vs native `bf16` (`2.5222` vs `2.5140`); unbiased $1/\sqrt{T}$ variance collapse | **110.52 TFLOP/s** (`bf16`)<br>**68.24 eff TFLOP/s** (full 21-GEMM layer) | **+41.0% (1.41×)** full Llama-3-8B fwd+bwd layer (`110.72 → 78.55 ms`)<br>**+38–43%** geomean (`bf16`/`fp16`), **+88.5%** (`fp32`) | End-to-end autograd `FastLinear` drop-in replacement |
| **`ultra`** | Zero-Intermediate **Direct-INT8 Smirnov-40 / Kronecker-280** + Analytical Gaussian-Crest Scaling | `cos = 0.99952` (Smirnov-40) / `0.9981` (Kron-280) | **131.50 TFLOP/s**<br>(peak **131.93 TFLOP/s**) | **+166.2% (2.66×)** @ $18432^3$<br>**+211.2% (3.11×)** @ $24576^3$ | **Breaks M5 Max's `122.4 TOPS` INT8 roof from raw `bf16` (3.11× MLX!)** |
| **`high_prec`** | 2-Slice Residual **Ozaki RHT-INT8** | **`7.57e-5`** rel L2 error (**9.3× more accurate than MLX `float32`**) | ~48 TFLOP/s | Faster & ~10× more accurate than relaxed `fp32` | Ultra-accurate floating-point via INT8 silicon |

See [`RESEARCH_REPORT.md`](RESEARCH_REPORT.md) for the complete M5 Max microarchitecture map (`applegpu_g17s`), 11-workload tables, training convergence logs, and derivations; [`BENCHMARKING.md`](BENCHMARKING.md) for how performance is measured (synchronization, overhead inclusion, DCE guards, and caveats); and [`VERIFICATION.md`](VERIFICATION.md) for the plain-English accuracy breakdown, 5-seed 95% CI error bars, and raw-value spot checks.

### How It Works Under the Hood

1. **Exact-Range Power-of-2 Equilibration + Auto-Compiled Smirnov $\langle 3,3,6; 40 \rangle$ (`mode="exact"`):**
   - For `float32`, `EqFP16-NAX` shifts each row by an exact IEEE-754 power of two ($2^{-e}$ — zero mantissa rounding), executes on the 63.8 TF FP16 NAX pipeline with FP32 accumulation, and rescales in registers—achieving `2.94e-4` relative error across $10^{\pm 18}$ dynamic range (2.6× more accurate than MLX's relaxed `float32` at `7.70e-4`).
   - For large matrices, [`mlx_tachyon/smirnov336.py`](mlx_tachyon/smirnov336.py) parses the pure-dyadic ($\pm 1, /2, /4$) CSE-optimized Smirnov $\langle 3,3,6; 40 \rangle$ straight-line program (`54/40 = 1.350×` fewer multiplies, $\omega = 2.7743$) and auto-compiles 4-wide vectorized Metal 4 encode/decode kernels fused with exact power-of-2 equilibration, breaking M5 Max's `63.8 TFLOP/s` 16-bit roof at `68.99 TFLOP/s`.
2. **Bilinear Diagonal-Balanced Randomized Hadamard INT8-NAX (`mode="fast_train"`):**
   - Exploits the exact algebraic identity:
     $$A B^T = \frac{1}{64} \Big(A \, \Lambda \, D \, H_{64}\Big) \Big(B \, \Lambda^{-1} \, D \, H_{64}\Big)^T$$
   - Diagonal balancing ($\Lambda \Lambda^{-1} = I$) collapses 100× non-stationary $K$-block error by **62×** (`7.13e-1 → 1.15e-2`) and 50× LLM channel outlier error by **3.3×**.
   - For backward `NN`/`TN` layouts, a vectorized `bfloat4` + IEEE-754 `uint` atomic-max column-RHT kernel eliminates intermediate transpose/reduction buffers, delivering **`+41.0%`** end-to-end speedup across all 21 GEMMs of a full Llama-3-8B Transformer forward+backward layer.
   - Optional in-register stochastic rounding (`stochastic=True`) guarantees unbiased gradient estimators ($\mathbb{E}[Q(x)] = x$).
3. **Zero-Intermediate Direct-INT8 Smirnov $\langle 3,3,6; 40 \rangle$ (`mode="ultra"`):**
   - Because $D H_{64}$ commutes with Smirnov's block linear combinations along $K$ and transforms every row into sub-Gaussian coordinates, each leaf row's standard deviation is computed analytically from input row RMS values via symbolic L2 variance weights $\|U_r\|_2^2$.
   - This eliminates multi-gigabyte intermediate floating-point leaf tensors (5× less DRAM traffic) and feeds a batch-major L2-swizzled INT8-NAX kernel to reach **`129.09 TFLOP/s`** (peak **`130.75 TFLOP/s`**) end-to-end from raw `bfloat16`—breaking M5 Max's `122.4 TOPS` physical INT8 ceiling.

### Repository Layout

```text
mlx-tachyon/
├── mlx_tachyon/                    # Self-contained installable Python package (v0.2.0)
│   ├── __init__.py                 # Public exports: fast_matmul, fast_matmul_fp64, FastLinear
│   ├── core.py                     # Unified dispatch engine, autograd VJP & self-test
│   ├── kernels.py                  # Metal 4 NAX, RHT-64, Atomic-Max, EqFP16 & Ozaki-2 kernels
│   ├── smirnov336.py               # Auto-compiler for Smirnov <3,3,6; 40> (exact & direct-INT8)
│   ├── modular_crt.py              # Finite-Ring Modular Sub-Cubic CRT-RNS-NAX (strict_fp32 & fp64)
│   ├── kronecker280.py             # Register-Fused Streaming Kronecker <6,6,12; 280> (77 TF exact / 131.5 TF ultra)
│   └── third_party/                # Upstream CeCILL-B Smirnov <3,3,6; 40> program & license
│       ├── FMMa_3_3_6.m
│       ├── AUTHORS.md
│       └── Licence_CeCILL-B_V1-en.txt
├── benchmarks/
│   ├── benchmark_baseline.py       # MLX baseline suite across LLM & general shapes
│   └── probes/                     # DCE-proof M5 Max Metal 4 silicon & format probes
├── tests/                          # Unit tests, error bars & raw-value spot-check suite
│   ├── error_metrics.py            # Full-matrix bias/stddev/quantiles, 95% CI & sampling
│   ├── test_correctness.py         # All modes, layouts, dtypes, gradients & adversarial tests
│   └── verify_report.py            # CLI verification runner (`python3 -m tests.verify_report`)
├── experiments/                    # All 11 chronological research & verification scripts
├── results/                        # Raw JSON benchmark & training logs
├── BENCHMARKING.md                 # How performance is measured, DCE guards & caveats
├── VERIFICATION.md                 # Unit test results, 95% CI error bars & raw spot checks
├── RESEARCH_REPORT.md              # Full technical report & roofline analysis
├── NOTICE                          # Third-party software & academic attributions
├── LICENSE                         # MIT License
└── pyproject.toml
```

---

## How to Verify the Results Yourself

### 1. Full Correctness Suite, Error Bars & Raw Value Spot-Checks (~14 seconds)

Runs all unit tests across every algorithm (`EqFP16-NAX`, `Smirnov336ExactEngine`, `Ozaki-2`, `DB-RHT-INT8-NAX`, `SR-RHT-INT8`, `DirectInt8SmirnovEngine`, and `FastLinear` forward + `dX`/`dW`/`db` backward gradients), comparing against regular Metal (`mx.matmul`) and CPU `float64` ground truth.

For every test it prints:
- **Full-matrix elementwise statistics** over every entry: signed bias, standard deviation, noise-to-signal ratio, `p50` / `p95` / `p99` / `p99.9` / `max |err|`, relative L2 error, and cosine similarity.
- **First 10, middle 10, and last 10 raw matrix values** side-by-side against regular Metal `mx.matmul` (and `float64`), so you can inspect the exact numbers yourself.
- **Multi-seed 95% CI error bars** across 5 independent random seeds (`mean ± 95% CI` and `[min..max]`).

```bash
# Default suite (~14s GPU, covers all modes, layouts, dtypes, adversarial inputs & 5-seed error bars)
python3 -m tests.verify_report

# Include huge 6144x6144x12288 exact Smirnov & 9216^3 ultra dispatch tests
python3 -m tests.verify_report --large --seeds 5

# Or run directly via Python's stdlib unittest / pytest
python3 -m unittest -v tests/test_correctness.py
```

For a minimal quick smoke check, you can also run `python3 -m mlx_tachyon.core`. See [`VERIFICATION.md`](VERIFICATION.md) for our recorded unit test tables, 5-seed error bars, and plain-English explanation of the error distributions, and [`BENCHMARKING.md`](BENCHMARKING.md) for our exact timing methodology.

### 2. Measure Your Machine's Native MLX Baseline & Hardware Ceilings

```bash
# Native MLX matmul baseline across LLM & square workloads
python3 benchmarks/benchmark_baseline.py

# DCE-proof Metal 4 NAX & SIMD silicon peak probes
python3 benchmarks/probes/probe_dce_proof.py
python3 benchmarks/probes/probe_m5_hidden_features.py
```

### 3. Reproduce the Headline Speedups & Training Convergence

*(Experiment scripts import shared helpers from `experiments/`, so run them with `PYTHONPATH=experiments`. Make sure no other GPU-heavy job is running in parallel for clean timings.)*

```bash
# Exact floating-point EqFP16-NAX (2.6x more accurate & up to +41% faster than MLX fp32)
PYTHONPATH=experiments python3 experiments/exp6_exact_breakthrough.py

# Real 100-step Llama Transformer AdamW training convergence & unbiased stochastic rounding check
PYTHONPATH=experiments python3 experiments/exp8_real_llm_training.py

# Exact Smirnov <3,3,6; 40> breaking the 63.8 TF 16-bit ceiling (requires ~16+ GB free RAM for 18432^3)
PYTHONPATH=experiments python3 experiments/exp10_smirnov336_and_tlb_fmm.py

# Full 21-GEMM Llama-3-8B forward+backward layer (+41.0% speedup) & atomic-max column RHT
PYTHONPATH=experiments python3 experiments/exp11_smirnov_int8_and_atomic_rht.py

# Zero-intermediate Direct-INT8 Smirnov breaking the 122.4 TOPS INT8 ceiling (up to 130.8 TF)
PYTHONPATH=experiments python3 experiments/exp11c_shatter_122tops.py
```

All raw JSON outputs from our M5 Max runs are saved in [`results/`](results/) so you can compare your hardware directly against ours.

---

## Attribution & Citations

This project includes third-party open-source material and builds directly on published mathematical and systems research. See [`NOTICE`](NOTICE) for full details.

- **Pure-Dyadic Smirnov $\langle 3,3,6; 40 \rangle$ Straight-Line Program (`mlx_tachyon/third_party/FMMa_3_3_6.m`):**
  Authored by **Jean-Guillaume Dumas, Clément Pernet, and Alexandre Sedoglavic** in [`jgdumas/Fast-Matrix-Multiplication`](https://github.com/jgdumas/Fast-Matrix-Multiplication) (*"Strassen's algorithm is not optimally accurate,"* ISSAC 2024), distributed under the permissive **CeCILL-B V1** license (see [`mlx_tachyon/third_party/Licence_CeCILL-B_V1-en.txt`](mlx_tachyon/third_party/Licence_CeCILL-B_V1-en.txt) and [`mlx_tachyon/third_party/AUTHORS.md`](mlx_tachyon/third_party/AUTHORS.md)).
- **Smirnov $\langle 3,3,6; 40 \rangle$ Tensor Decomposition:**
  A. V. Smirnov, *"The bilinear complexity and practical algorithms for matrix multiplication,"* Computational Mathematics and Mathematical Physics, 53(12):1781–1795, 2013.
- **Alternative-Basis Strassen–Winograd:**
  E. Karstadt and O. Schwartz, *"Matrix Multiplication, a Little Faster,"* SPAA 2017 / JACM 67(1):1–31, 2020.
- **Ozaki Error-Free Transformations:**
  K. Ozaki, T. Ogita, S. Oishi, and S. M. Rump, *"Error-free transformations of matrix multiplication by using fast routines of matrix multiplication and its applications,"* Numerical Algorithms, 59(1):95–118, 2012.
- **AlphaTensor Comparative Analysis:**
  A. Fawzi et al., *"Discovering faster matrix multiplication algorithms with reinforcement learning,"* Nature, 610:47–53, 2022.
- **Framework & Hardware Primitives:**
  Built on [Apple MLX](https://github.com/ml-explore/mlx) (MIT License) and Apple Metal 4 Performance Primitives (`mpp::tensor_ops::matmul2d`).

---

## License

`mlx-tachyon` is released under the **MIT License** (see [`LICENSE`](LICENSE)).  
Included third-party file [`mlx_tachyon/third_party/FMMa_3_3_6.m`](mlx_tachyon/third_party/FMMa_3_3_6.m) remains under the **CeCILL-B V1** license (see [`mlx_tachyon/third_party/Licence_CeCILL-B_V1-en.txt`](mlx_tachyon/third_party/Licence_CeCILL-B_V1-en.txt) and [`NOTICE`](NOTICE)).
