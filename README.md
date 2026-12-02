# mlx-tachyon

**Sub-cubic & Hadamard-INT8-NAX matrix multiplication breaking physical silicon ceilings on Apple Silicon (MLX / Metal 4).**

`mlx-tachyon` is an open-source research library and drop-in MLX accelerator developed and benchmarked on **Apple M5 Max (`applegpu_g17s`, 128 GB unified memory, macOS 27.2.1, MLX `0.32.4`)**. Rather than tuning BLAS tile sizes, it combines **exact bilinear sub-cubic tensor decompositions** (auto-compiled pure-dyadic Smirnov $\langle 3,3,6; 40 \rangle$), **bilinear diagonal-balanced Randomized Hadamard Transforms** ($\Lambda \Lambda^{-1} = I$), **IEEE-754 atomic-max vectorized column transforms**, and **Apple Metal 4 Neural Accelerator (`mpp::tensor_ops::matmul2d`)** kernels to exceed **both** the physical 16-bit (`63.8 TFLOP/s`) and physical 8-bit (`122.4 TOPS`) $O(N^3)$ hardware ceilings of Apple M5 Max end-to-end from standard floating-point inputs.

---

## Headline Results (Apple M5 Max, MLX `0.32.4`)

| Mode | Algorithm | Precision / Fidelity | Peak Throughput | Speedup vs MLX | Key Milestone |
|---|---|---|---|---|---|
| **`exact`** | Auto-Compiled Dyadic **EqSmirnov336** ($\langle 3,3,6; 40 \rangle$, $\omega = 2.7743$) + **EqFP16-NAX** | **100% floating-point (zero INT8)**: `2.94e-4` on `fp32` (2.6× more accurate than MLX `fp32`), `8.35e-4` on `fp16`, `1.98e-3` on `bf16` | **68.99 TFLOP/s** (`bf16`)<br>**68.86 TFLOP/s** (`fp16`)<br>**61.67 TFLOP/s** (`fp32`) | **+32.3% to +49.2%** (`bf16`/`fp16`)<br>**+29.7% to +77.4%** (`fp32`) | **Breaks M5 Max's `63.8 TFLOP/s` physical 16-bit $O(N^3)$ roof** |
| **`fast_train`** | Atomic-Max Vectorized **DB-RHT-INT8-NAX** & Unbiased **SR-RHT-INT8** (`NT`/`NN`/`TN`/`TT`) | LLM-training-grade: 100-step Llama AdamW convergence `+0.0082` loss gap vs native `bf16` (`2.5222` vs `2.5140`); unbiased $1/\sqrt{T}$ variance collapse | **110.52 TFLOP/s** (`bf16`)<br>**68.24 eff TFLOP/s** (full 21-GEMM layer) | **+41.0% (1.41×)** full Llama-3-8B fwd+bwd layer (`110.72 → 78.55 ms`)<br>**+38–43%** geomean (`bf16`/`fp16`), **+88.5%** (`fp32`) | End-to-end autograd `FastLinear` drop-in replacement |
| **`ultra`** | Zero-Intermediate **Direct-INT8 Smirnov $\langle 3,3,6; 40 \rangle$** + Analytical Gaussian-Crest Scaling | `cos = 0.99952` vs native `bf16` | **129.09 TFLOP/s**<br>(peak **130.75 TFLOP/s**) | **+141.2%** @ $15360^3$<br>**+166.2% (2.66×)** @ $18432^3$ | **Breaks M5 Max's `122.4 TOPS` physical INT8 ceiling from raw `bf16`** |
| **`high_prec`** | 2-Slice Residual **Ozaki RHT-INT8** | **`7.57e-5`** rel L2 error (**10× more accurate than MLX `float32`**) | ~48 TFLOP/s | Faster & 10× more accurate than relaxed `fp32` | Ultra-accurate floating-point via INT8 silicon |

See [`RESEARCH_REPORT.md`](RESEARCH_REPORT.md) for the full M5 Max microarchitecture map (`applegpu_g17s`), 11-workload tables, training curves, and mathematical derivations.

---

## Requirements

- **Apple Silicon Mac with Metal 4 / Neural Accelerators (M5 family)** for `mpp::tensor_ops::matmul2d` kernels (tested on Apple M5 Max, macOS 27.2.1).
- Python `>= 3.10`, `mlx >= 0.30.0` (tested on `0.32.4`), `numpy`.

---

## Installation

```bash
git clone https://github.com/davedx/mlx-tachyon.git
cd mlx-tachyon
pip install -e .
```

Verify all 4 modes and autograd VJP on your machine:

```bash
python3 -m mlx_tachyon.core
```

---

## Quick Start

### 1. Drop-In `fast_matmul`

```python
import mlx.core as mx
from mlx_tachyon import fast_matmul

A = mx.random.normal((4096, 4096)).astype(mx.bfloat16)
B = mx.random.normal((14336, 4096)).astype(mx.bfloat16)

# LLM-training-grade: Atomic-Max DB-RHT-INT8-NAX (supports NT, NN, TN, TT)
C_train = fast_matmul(A, B, layout="NT", mode="fast_train", diag_balance=True)

# 100% exact floating-point (zero INT8): EqFP16-NAX + Auto-Compiled Smirnov <3,3,6; 40>
C_exact = fast_matmul(A.astype(mx.float32), B.astype(mx.float32), layout="NT", mode="exact")

# Ultra-high-precision (7.57e-5 rel error, 10x more accurate than MLX float32)
C_hp = fast_matmul(A.astype(mx.float32), B.astype(mx.float32), layout="NT", mode="high_prec")

# Ultra throughput on huge matrices (>= 9216^3 bf16 NT, breaks 122.4 TOPS at >= 15360^3)
A_big = mx.random.normal((15360, 15360)).astype(mx.bfloat16)
B_big = mx.random.normal((15360, 15360)).astype(mx.bfloat16)
C_ultra = fast_matmul(A_big, B_big, layout="NT", mode="ultra")
```

### 2. Drop-In Autograd `FastLinear` Layer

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

## How It Works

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

---

## Repository Layout

```text
mlx-tachyon/
├── mlx_tachyon/                    # Self-contained installable Python package
│   ├── __init__.py                 # Public exports: fast_matmul, FastLinear, make_fast_linear_op
│   ├── core.py                     # Unified dispatch engine, autograd VJP & self-test
│   ├── kernels.py                  # Metal 4 NAX, RHT-64, Atomic-Max, EqFP16 & Ozaki-2 kernels
│   ├── smirnov336.py               # Auto-compiler for Smirnov <3,3,6; 40> (exact & direct-INT8)
│   └── third_party/                # Upstream CeCILL-B Smirnov <3,3,6; 40> program & license
│       ├── FMMa_3_3_6.m
│       ├── AUTHORS.md
│       └── Licence_CeCILL-B_V1-en.txt
├── benchmarks/
│   ├── benchmark_baseline.py       # MLX baseline suite across LLM & general shapes
│   └── probes/                     # DCE-proof M5 Max Metal 4 silicon & format probes
├── experiments/                    # All 11 chronological research & verification scripts
├── results/                        # Raw JSON benchmark & training logs
├── RESEARCH_REPORT.md              # Full technical report & roofline analysis
├── NOTICE                          # Third-party software & academic attributions
├── LICENSE                         # MIT License
└── pyproject.toml
```

### Reproducing Benchmarks & Experiments

```bash
# 1. Establish MLX baseline
python3 benchmarks/benchmark_baseline.py

# 2. Run M5 Max hardware silicon probes
python3 benchmarks/probes/probe_dce_proof.py
python3 benchmarks/probes/probe_m5_hidden_features.py

# 3. Reproduce key breakthroughs (experiments import shared helpers from experiments/)
PYTHONPATH=experiments python3 experiments/exp6_exact_breakthrough.py
PYTHONPATH=experiments python3 experiments/exp8_real_llm_training.py
PYTHONPATH=experiments python3 experiments/exp10_smirnov336_and_tlb_fmm.py
PYTHONPATH=experiments python3 experiments/exp11_smirnov_int8_and_atomic_rht.py
PYTHONPATH=experiments python3 experiments/exp11c_shatter_122tops.py
```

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
