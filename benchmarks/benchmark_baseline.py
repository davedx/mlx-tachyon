"""
Baseline Matrix Multiplication Benchmark Suite on MLX (Apple M5 Max).

Measures:
1. Effective unified memory bandwidth (GB/s) via large streaming copy/add.
2. Dense mx.matmul throughput (TFLOP/s) across:
   - General-purpose square shapes (512 to 8192)
   - Typical LLM training shapes (Forward X @ W^T, Backward dX = dY @ W,
     Backward dW = dY^T @ X, Batched Attention QK^T and AV)
   - Standard dtypes: float32, bfloat16, float16
   - Layouts: NN, NT, TN, TT
3. Reference hardware peak probes via mx.qqmm (mxfp8, nvfp4) to characterize
   Apple M5 Max Neural Accelerator (NAX) compute ceilings.

Saves structured JSON results to baseline_results.json.
"""

import json
from pathlib import Path
import statistics
import time
from dataclasses import dataclass, asdict
from typing import Callable, List, Tuple

import mlx.core as mx


def bench_fn(fn: Callable[[], mx.array], warmup: int = 5, iters: int = 20, batch_calls: int = 1) -> dict:
    """Time an MLX operation accurately with warmup and GPU synchronization."""
    # Warmup
    for _ in range(warmup):
        out = fn()
        mx.eval(out)
    mx.synchronize()

    times_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        outs = [fn() for _ in range(batch_calls)]
        mx.eval(*outs)
        mx.synchronize()
        t1 = time.perf_counter()
        times_ms.append(((t1 - t0) * 1000.0) / batch_calls)

    times_ms.sort()
    return {
        "min_ms": times_ms[0],
        "median_ms": statistics.median(times_ms),
        "p90_ms": times_ms[int(0.9 * (len(times_ms) - 1))],
        "mean_ms": statistics.mean(times_ms),
    }


def measure_memory_bandwidth() -> dict:
    """Measure effective GPU unified memory bandwidth (GB/s) with streaming triad."""
    n = 128 * 1024 * 1024  # 128M float32 = 512 MB per array -> 1.5 GB total traffic
    a = mx.random.normal((n,), dtype=mx.float32)
    b = mx.random.normal((n,), dtype=mx.float32)
    mx.eval(a, b)
    mx.synchronize()

    stats = bench_fn(lambda: a + b, warmup=3, iters=10, batch_calls=1)
    bytes_moved = 3 * n * 4  # read a, read b, write c
    gb_per_s = (bytes_moved / 1e9) / (stats["median_ms"] / 1e3)
    return {"bytes_gb": bytes_moved / 1e9, "median_ms": stats["median_ms"], "gb_per_s": gb_per_s}


def bench_gemm(
    name: str,
    M: int,
    K: int,
    N: int,
    dtype: mx.Dtype,
    layout: str = "NN",
    batch: int = 0,
    iters: int = 15,
) -> dict:
    """Benchmark C = op(A) @ op(B) for shape (M, K) x (K, N) -> (M, N)."""
    trans_a = layout[0] == "T"
    trans_b = layout[1] == "T"

    shape_a = (K, M) if trans_a else (M, K)
    shape_b = (N, K) if trans_b else (K, N)
    if batch > 0:
        shape_a = (batch,) + shape_a
        shape_b = (batch,) + shape_b

    # Use small-magnitude random numbers to avoid fp16 overflow
    scale = (1.0 / (K ** 0.5))
    a = (mx.random.normal(shape_a, dtype=mx.float32) * scale).astype(dtype)
    b = (mx.random.normal(shape_b, dtype=mx.float32) * scale).astype(dtype)
    mx.eval(a, b)
    mx.synchronize()

    def run():
        aa = mx.swapaxes(a, -1, -2) if trans_a else a
        bb = mx.swapaxes(b, -1, -2) if trans_b else b
        return mx.matmul(aa, bb)

    flops = 2.0 * M * K * N * (batch if batch > 0 else 1)
    # Choose batch_calls so each timed window is >= ~10-30ms to amortize launch overhead
    est_ms = flops / (15e12) * 1000.0
    batch_calls = max(1, min(20, int(15.0 / max(est_ms, 0.2))))

    stats = bench_fn(run, warmup=4, iters=iters, batch_calls=batch_calls)
    tflops_med = (flops / 1e12) / (stats["median_ms"] / 1e3)
    tflops_max = (flops / 1e12) / (stats["min_ms"] / 1e3)

    bpe = 4 if dtype == mx.float32 else 2
    total_bytes = bpe * (M * K + K * N + M * N) * (batch if batch > 0 else 1)
    arith_intensity = flops / total_bytes

    return {
        "name": name,
        "batch": batch,
        "M": M,
        "K": K,
        "N": N,
        "dtype": str(dtype).split(".")[-1],
        "layout": layout,
        "batch_calls": batch_calls,
        "arith_intensity": round(arith_intensity, 1),
        "median_ms": round(stats["median_ms"], 4),
        "min_ms": round(stats["min_ms"], 4),
        "tflops_median": round(tflops_med, 3),
        "tflops_peak": round(tflops_max, 3),
    }


def bench_qqmm_probe(M: int, K: int, N: int, mode: str, dtype: mx.Dtype = mx.bfloat16) -> dict:
    """Probe hardware ceiling with mx.qqmm (on-the-fly & pre-quantized weight)."""
    scale = 1.0 / (K ** 0.5)
    x = (mx.random.normal((M, K), dtype=mx.float32) * scale).astype(dtype)
    w = (mx.random.normal((N, K), dtype=mx.float32) * scale).astype(dtype)
    mx.eval(x, w)
    mx.synchronize()

    flops = 2.0 * M * K * N
    res = {}

    # 1. Both unquantized (quantized on the fly, training-like)
    try:
        stats_otf = bench_fn(lambda: mx.qqmm(x, w, mode=mode), warmup=4, iters=12, batch_calls=3)
        res["otf_tflops"] = round((flops / 1e12) / (stats_otf["median_ms"] / 1e3), 3)
        res["otf_ms"] = round(stats_otf["median_ms"], 4)
    except Exception as e:
        res["otf_error"] = str(e)

    # 2. Pre-quantized w (inference-like)
    try:
        wq, ws = mx.quantize(w, mode=mode)
        mx.eval(wq, ws)
        mx.synchronize()
        stats_pre = bench_fn(lambda: mx.qqmm(x, wq, ws, mode=mode), warmup=4, iters=12, batch_calls=3)
        res["preq_tflops"] = round((flops / 1e12) / (stats_pre["median_ms"] / 1e3), 3)
        res["preq_ms"] = round(stats_pre["median_ms"], 4)
    except Exception as e:
        res["preq_error"] = str(e)

    return {"M": M, "K": K, "N": N, "mode": mode, "dtype": str(dtype).split(".")[-1], **res}


def main():
    info = mx.device_info()
    print("=" * 88)
    print(f"MLX {mx.__version__} | Device: {info['device_name']} ({info['architecture']})")
    print(f"Memory: {info['memory_size'] / (1024**3):.1f} GB")
    print("=" * 88)

    bw = measure_memory_bandwidth()
    print(f"\n[Memory Bandwidth] Streaming Add (1.5 GB): {bw['gb_per_s']:.1f} GB/s ({bw['median_ms']:.2f} ms)")

    # Suite of workloads:
    # A. General-purpose square GEMMs
    # B. LLM Training (Llama-3-8B / Qwen-style: B*S=4096, D=4096, F=14336; and smaller B*S=2048)
    #    - Forward:  X(M, K) @ W(N, K)^T  -> NT
    #    - Grad dX:  dY(M, N) @ W(N, K)   -> NN
    #    - Grad dW:  dY(M, N)^T @ X(M, K) -> TN (large reduction K=B*S)
    # C. Batched Attention QK^T and AV: (B*H=32, S=2048, D_h=128)
    workloads = [
        # General square
        ("sq_1024", 1024, 1024, 1024, "NN", 0),
        ("sq_2048", 2048, 2048, 2048, "NN", 0),
        ("sq_4096", 4096, 4096, 4096, "NN", 0),
        ("sq_8192", 8192, 8192, 8192, "NN", 0),
        # Layout comparison at 4096
        ("sq_4096_NT", 4096, 4096, 4096, "NT", 0),
        ("sq_4096_TN", 4096, 4096, 4096, "TN", 0),
        ("sq_4096_TT", 4096, 4096, 4096, "TT", 0),
        # LLM Training (Llama-3-8B style, B*S = 4096)
        ("llm_proj_fwd", 4096, 4096, 4096, "NT", 0),
        ("llm_ffn_up_fwd", 4096, 4096, 14336, "NT", 0),
        ("llm_ffn_down_fwd", 4096, 14336, 4096, "NT", 0),
        ("llm_ffn_up_dX", 4096, 14336, 4096, "NN", 0),
        ("llm_ffn_up_dW", 14336, 4096, 4096, "TN", 0),
        ("llm_ffn_down_dW", 4096, 4096, 14336, "TN", 0),
        # LLM Training smaller microbatch (B*S = 1024, D=4096, F=14336)
        ("llm_mb1024_up_fwd", 1024, 4096, 14336, "NT", 0),
        ("llm_mb1024_up_dW", 14336, 1024, 4096, "TN", 0),
        # LLM Training large-K weight grad (B*S = 8192, D=4096)
        ("llm_mb8192_dW", 4096, 8192, 4096, "TN", 0),
        # Batched Attention (32 heads, seq 2048, head_dim 128)
        ("attn_qkt_32x2048x128", 2048, 128, 2048, "NT", 32),
        ("attn_av_32x2048x128", 2048, 2048, 128, "NN", 32),
    ]

    all_results = []
    for dtype in [mx.float32, mx.bfloat16, mx.float16]:
        dname = str(dtype).split(".")[-1]
        print(f"\n--- Dense mx.matmul ({dname}) ---")
        print(f"{'Name':<24} {'Shape (B,M,K,N)':<22} {'Lay':<4} {'AI':>6} {'Med ms':>9} {'TFLOP/s':>9} {'Peak':>9}")
        for name, M, K, N, layout, batch in workloads:
            # Fewer iters for huge 8192 fp32
            iters = 8 if (M * K * N >= 8192**3) else 15
            r = bench_gemm(name, M, K, N, dtype, layout=layout, batch=batch, iters=iters)
            all_results.append(r)
            s_str = f"{batch}x{M}x{K}x{N}" if batch else f"{M}x{K}x{N}"
            print(
                f"{name:<24} {s_str:<22} {layout:<4} {r['arith_intensity']:>6.1f} "
                f"{r['median_ms']:>9.3f} {r['tflops_median']:>9.2f} {r['tflops_peak']:>9.2f}"
            )

    print("\n--- Hardware Peak Probes: mx.qqmm (4096x4096x4096 & 4096x4096x14336) ---")
    qqmm_results = []
    for mode in ["mxfp8", "nvfp4"]:
        for M, K, N in [(4096, 4096, 4096), (4096, 4096, 14336)]:
            qr = bench_qqmm_probe(M, K, N, mode=mode, dtype=mx.bfloat16)
            qqmm_results.append(qr)
            print(f"  qqmm {mode:<6} {M}x{K}x{N}: {qr}")

    payload = {
        "mlx_version": mx.__version__,
        "device_info": info,
        "memory_bandwidth": bw,
        "dense_gemm": all_results,
        "qqmm_probes": qqmm_results,
    }
    with open(str(Path(__file__).resolve().parent.parent / "results" / "baseline_results.json"), "w") as f:
        json.dump(payload, f, indent=2)
    print("\nSaved baseline results to results/baseline_results.json")


if __name__ == "__main__":
    main()
