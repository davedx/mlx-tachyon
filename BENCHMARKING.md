# How We Measure Performance

This document explains the exact timing methodology, hardware conventions, dead-code-elimination guards, and caveats behind every performance number reported for `mlx-tachyon`.

All headline benchmarks were measured on **Apple M5 Max (`applegpu_g17s`)**, 128 GB unified memory, macOS 27.2.1, MLX `0.32.4`, on an idle GPU.

---

## 1. End-to-End Synchronized Wall-Clock Timing

MLX builds computation graphs lazily — calling `mx.matmul(A, B)` or a Metal kernel only enqueues work and returns immediately. Measuring only the Python call would measure graph construction, not GPU execution.

Every benchmark in [`benchmarks/benchmark_baseline.py`](benchmarks/benchmark_baseline.py) and [`experiments/`](experiments/) therefore follows the same synchronized protocol:

1. **Warmup first (`2–5` iterations):** Execute `fn()`, call `mx.eval(out)`, and call `mx.synchronize()`. This pays one-time Metal shader JIT compilation, allocator warmup, and GPU clock ramp-up before the clock starts.
2. **Timed loop (`4–20` iterations):**
   ```python
   t0 = time.perf_counter()
   out = fn()           # complete algorithm: raw float in -> float out
   mx.eval(out)         # execute the MLX graph
   mx.synchronize()     # block until the Metal GPU completely finishes
   t1 = time.perf_counter()
   ```
3. **Median, not cherry-picked minimum:** Every headline TFLOP/s and speedup percentage uses **`statistics.median`** across all timed iterations. Whenever a best-of-N run is shown, it is explicitly labeled **`peak`** (for example, `129.09 TF (peak 130.75 TF)`).
4. **Symmetric allocator cleanup on huge matrices:** For $9216^3$–$18432^3$ benchmarks (`exp10`, `exp11c`), `mx.clear_cache()` is called between MLX and `mlx-tachyon` runs so both execute under clean, symmetric memory pressure.

---

## 2. Everything Is Inside the Clock (No Pre-Quantized Caching)

Every timed `mlx-tachyon` call starts from **raw floating-point inputs `A` and `B`** (`bfloat16`, `float16`, or `float32`) and produces the **final floating-point output `C`**:

- **Included on every single timed iteration:**
  - `mode="exact"`: Power-of-2 row equilibration (`EqFP16-NAX`), or full Smirnov $\langle 3,3,6; 40 \rangle$ encode (`encA`, `encB`) + all 40 batched `half` GEMMs + decode (`decC`) + exact power-of-2 rescaling.
  - `mode="fast_train"`: Randomized Hadamard Transform (`RHT-64`), dynamic diagonal balancing ($\Lambda, \Lambda^{-1}$) or two-pass IEEE-754 atomic-max column RHT (`NN`/`TN`/`TT`), INT8 quantization, INT8-NAX GEMM, and in-register FP32 dequantization to output dtype.
  - `mode="ultra"`: `RHT-64` + RMS computation, zero-intermediate direct-to-INT8 Smirnov encoding (`40` leaves), batch-major L2-swizzled INT8-NAX GEMM, and Smirnov decode back to `bfloat16`.
  - `mode="high_prec"`: 2-slice residual RHT-INT8 quantization (`A0, A1, B0, B1`) + fused 3-product Ozaki INT8-NAX accumulation.
- **No weights or activations are pre-quantized across iterations.**  
  *(In the full 21-GEMM Llama-3-8B Transformer layer benchmark in [`exp11_smirnov_int8_and_atomic_rht.py`](experiments/exp11_smirnov_int8_and_atomic_rht.py), projections that legitimately share the same input tensor inside a single layer—`Q`/`K`/`V` and `Gate`/`Up`—reuse the quantized activation within that pass, just as a production layer would, while still re-quantizing everything from raw `bfloat16` on every timed iteration.)*

---

## 3. How "Effective TFLOP/s" Is Defined

Following standard dense linear-algebra benchmarking convention, every matrix multiplication of shape $(M, K) \times (K, N)$ is credited with the standard $2 M K N$ floating-point operations:

$$\text{Effective TFLOP/s} = \frac{2 M K N}{10^{12} \times t_{\text{median}}}$$

This is why our sub-cubic Smirnov $\langle 3,3,6; 40 \rangle$ algorithms can exceed Apple M5 Max's physical $O(N^3)$ ceilings:
- **Exact `EqSmirnov336` (`68.99 eff TFLOP/s` vs `63.8 TF` physical 16-bit roof):** It does not violate hardware physics — it computes the exact same $2MKN$-FLOP matrix product while executing **35% fewer physical multiply-adds** ($40/54 = 0.741\times$).
- **Ultra `Direct-INT8 Smirnov` (`129.09 eff TFLOP/s` vs `122.4 TOPS` physical INT8 roof):** Combines the 2× physical INT8 NAX datapath with the $54/40 = 1.35\times$ sub-cubic multiplication reduction.

---

## 4. Guarding Against Dead-Code Elimination (DCE)

GPU compilers aggressively delete arithmetic whose outputs are never observed in global memory:

- **Caught and fixed during silicon probing:** An early dual-issue SIMD microbenchmark ([`probe_dual_issue.py`](benchmarks/probes/probe_dual_issue.py)) only stored 1 of 8 `simdgroup_matrix` accumulators, allowing Metal to dead-code-eliminate 7/8ths of the instructions (falsely reporting 78 TFLOP/s). We caught the anomaly, wrote a DCE-proof harness ([`probe_dce_proof.py`](benchmarks/probes/probe_dce_proof.py)) that reduces and stores all 8 accumulators, and verified the true classic SIMD peak of **13.7 TFLOP/s** (+7.4% dual-issue overlap with NAX).
- **Verified outputs in every benchmark:** Every experiment script computes the full output matrix and checks its numerical error against `mx.matmul` and/or CPU `float64` in the same run, guaranteeing zero dead-code elimination.

---

## 5. Honest Caveats to Keep in Mind

1. **Cold JIT compile overhead is excluded via warmup:** The first call for a given kernel signature compiles Metal source once (~tens of milliseconds) and caches the compiled kernel via `@lru_cache` for the lifetime of the Python process.
2. **Same input tensors reused across timed iterations:** Like standard MLX and cuBLAS GEMM microbenchmarks, a timed loop repeatedly multiplies the same allocated `A, B` tensors. For smaller matrices that fit inside Apple Silicon's L2/SLC cache, both MLX and `mlx-tachyon` benefit equally from warm caches; for large matrices ($12288^3$–$18432^3$, hundreds of MB to GB), tensors overflow cache on every iteration anyway.
3. **Iteration counts on giant matrices:** On $15360^3$–$18432^3$ shapes, each individual matmul takes `60–260 ms`, so we run `2` warmup + `4–5` timed iterations (~1–2 seconds of sustained GPU load per shape).
4. **Idle vs shared GPU:** All headline tables in [`README.md`](README.md) and [`RESEARCH_REPORT.md`](RESEARCH_REPORT.md) were recorded on an idle M5 Max. Whenever benchmarking alongside another GPU workload, interleave MLX and `mlx-tachyon` back-to-back (`A-B-A-B`) per shape so relative speedups remain unaffected by contention drift.

---

## 6. Reproducing Benchmarks

```bash
# Native MLX baseline across LLM & general shapes
python3 benchmarks/benchmark_baseline.py

# DCE-proof M5 Max silicon ceilings (NAX fp32/bf16/fp16/fp8/fp4/int8/int4/int2 & SIMD)
python3 benchmarks/probes/probe_dce_proof.py
python3 benchmarks/probes/probe_m5_hidden_features.py
python3 benchmarks/probes/probe_m5_packed.py

# Headline algorithm speedups
PYTHONPATH=experiments python3 experiments/exp6_exact_breakthrough.py
PYTHONPATH=experiments python3 experiments/exp10_smirnov336_and_tlb_fmm.py
PYTHONPATH=experiments python3 experiments/exp11_smirnov_int8_and_atomic_rht.py
PYTHONPATH=experiments python3 experiments/exp11c_shatter_122tops.py
```

Raw JSON benchmark logs from our M5 Max runs are preserved in [`results/`](results/).
