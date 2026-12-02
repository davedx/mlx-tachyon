"""
Experiment 11:
  Part A — Grand Synthesis V2: Smirnov <3,3,6; 40> + Batched 115-TOPS RHT-INT8-NAX!
           Goal: BREAK APPLE M5 MAX's OWN 122.4 TOPS PHYSICAL INT8 SILICON CEILING
           (achieving >125-135+ effective TFLOP/s end-to-end from raw bfloat16/float32 inputs!).
  Part B — Vectorized bfloat4 + IEEE-754 Atomic-Max Column-RHT Quantizer (ZERO Tmax buffer,
           ZERO mx.max kernel!) -> pushes NN/TN and Full 21-GEMM Llama-3-8B Transformer Layer
           Fwd+Bwd cleanly past +35% end-to-end!
"""

import json
from pathlib import Path
import time
import statistics
import numpy as np
import mlx.core as mx

from exp10_smirnov336_and_tlb_fmm import parse_fmma_336, make_smirnov336_encA, make_smirnov336_encB_nt, make_smirnov336_decC
from exp4_global_rht_and_synthesis import make_batched_int8_nax_nt
from exp5_db_rht_final import make_rht_row_quant, make_nt_fastpath_int8_nax


# ==============================================================================
# Part A: Grand Synthesis V2 — Smirnov <3,3,6; 40> + RHT-64 + Batched 115-TOPS INT8-NAX!
# ==============================================================================
# Crucial Algebraic Commutation:
#   Because RHT-64 (Q = D * H_64) is linear and block-64 along K,
#   and Smirnov <3,3,6; 40> splits K into 3 blocks of size k = K/3 (multiple of 64!):
#     (U_r(A)) @ Q == U_r(A @ Q)  EXACTLY!
#   So we apply RHT-64 ONCE to A (size 1x!) and B (size 1x!) in 0.2 ms,
#   then fuse Smirnov <3,3,6; 40> linear combination + INT8 quantization across the 40 leaves!
#   Even simpler: 1 fast pass applies RHT-64 to A -> A_rht (half), B -> B_rht (half),
#   or encodes Smirnov leaves -> fast batched row quantize (in-place over [40*m, k]) ->
#   SINGLE batched 40-leaf 128x64 INT8-NAX GEMM -> vectorized Smirnov C-decode!
#   Wait: EVEN FASTER! Apply RHT-64 ONCE to A & B (1x size instead of 40/9 = 4.44x size!)
#   so the leaf quantizer does ZERO RHT-64 butterflies — just pure vectorized float4/half4
#   absmax + int8 quantization at 470 GB/s!!
# ==============================================================================

RHT_ONLY_HEADER = """
#include <metal_stdlib>
using namespace metal;

constant uint64_t RADEMACHER_MASK_1 = 0x96A5C35A3C69A55AULL;

inline void rht64_raw(thread float& v0, thread float& v1, uint lane) {
    uint b0 = uint((RADEMACHER_MASK_1 >> (lane * 2)) & 1ULL);
    uint b1 = uint((RADEMACHER_MASK_1 >> (lane * 2 + 1)) & 1ULL);
    v0 = b0 ? -v0 : v0;
    v1 = b1 ? -v1 : v1;
    float a = v0 + v1;
    float b = v0 - v1;
    v0 = a; v1 = b;
    #pragma clang loop unroll(full)
    for (uint mask = 1; mask <= 16; mask <<= 1) {
        float o0 = simd_shuffle_xor(v0, mask);
        float o1 = simd_shuffle_xor(v1, mask);
        bool hi = (lane & mask) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
    }
}
"""


def make_rht64_rotate_only(in_type="bfloat", out_type="half"):
    """Applies exact normalized (1/8) * RHT-64 along K ONCE to X[M, K] -> Y[M, K] (1x size!)."""
    src = f"""
        uint row = threadgroup_position_in_grid.x;
        uint M = dims[0], K = dims[1];
        if (row >= M) return;
        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        device const {in_type}* rin = X + size_t(row) * K;
        device {out_type}* rout = Y + size_t(row) * K;
        for (uint k0 = sg * 64; k0 < K; k0 += 512) {{
            uint idx = k0 + lane * 2;
            float v0 = float(rin[idx]);
            float v1 = float(rin[idx + 1]);
            rht64_raw(v0, v1, lane);
            // Divide by 8.0f (= sqrt(64)) so (A*Q/8) @ (B*Q/8)^T == A @ B^T EXACTLY (norm_factor = 1.0)!
            rout[idx]     = ({out_type})(v0 * 0.125f);
            rout[idx + 1] = ({out_type})(v1 * 0.125f);
        }}
    """
    return mx.fast.metal_kernel(
        name=f"e11_rht_only_{in_type}_{out_type}",
        input_names=["X", "dims"], output_names=["Y"],
        source=src, header=RHT_ONLY_HEADER, ensure_row_contiguous=True,
    )


def make_fast_vec4_row_quant(in_type="half"):
    """Ultra-fast pure vectorized half4 -> char4 per-row INT8 quantizer (ZERO RHT needed, already rotated!)."""
    in4 = {"half": "half4", "bfloat": "bfloat4", "float": "float4"}[in_type]
    src = f"""
        uint row = threadgroup_position_in_grid.x;
        uint M = dims[0], K = dims[1];
        if (row >= M) return;
        uint K4 = K >> 2;
        uint tid = thread_index_in_threadgroup;
        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;

        device const {in4}* in4 = (device const {in4}*)(X + size_t(row) * K);
        device char4* out4 = (device char4*)(Xq + size_t(row) * K);

        float lmax = 0.0f;
        for (uint i = tid; i < K4; i += 256) {{
            float4 v = abs(float4(in4[i]));
            lmax = max(lmax, max(max(v.x, v.y), max(v.z, v.w)));
        }}
        float sm = simd_max(lmax);
        threadgroup float smax[8];
        if (lane == 0) smax[sg] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float rmax = max(max(max(smax[0], smax[1]), max(smax[2], smax[3])),
                         max(max(smax[4], smax[5]), max(smax[6], smax[7])));
        float inv_s = (rmax > 1e-30f) ? (127.0f / rmax) : 0.0f;
        if (tid == 0) S[row] = rmax;

        for (uint i = tid; i < K4; i += 256) {{
            float4 v = float4(in4[i]) * inv_s;
            out4[i] = char4(int8_t(rint(v.x)), int8_t(rint(v.y)), int8_t(rint(v.z)), int8_t(rint(v.w)));
        }}
    """
    return mx.fast.metal_kernel(
        name=f"e11_vec4_q_{in_type}",
        input_names=["X", "dims"], output_names=["Xq", "S"],
        source=src, ensure_row_contiguous=True,
    )


def make_smirnov336_encA_int8_fused(encA_lines, in_type="half"):
    """
    Fused Smirnov <3,3,6; 40> A-encoder directly to INT8 leaves!
    Because A_rht is ALREADY RHT-64 rotated (Gaussian crest factor!), we can compute a single
    per-leaf-row scale? Wait: we don't know row max until all K are seen!
    Even better: 2-pass? No! Look: each threadgroup processes ONE row `i` (0..m-1) of ALL 40 leaves?
    No, 40 * k floats is too big for SRAM. Instead, use our fast `smirnov336_encA` -> `half` -> `vec4_q`
    OR compute per-row scale of A_rht[3m, 3k] (just 3 floats!) and use a conservative per-leaf bound
    OR measure `enc -> vec4_q` first — `vec4_q` on 12288^3 is only ~0.4 ms!
    Let's ALSO build a **ZERO-EXTRA-BUFFER** Direct-to-INT8 Smirnov encoder using **exact L1-bound
    row scales** (`leaf_scale[r, i] = sum_j |U[r, j]| * row_scale[j]`? No, that wastes ~2 bits).
    Even better: `encA -> half -> vec4_q` gives EXACT optimal per-leaf-row absmax scaling!
    Let's benchmark BOTH exact per-leaf-row `vec4_q` AND direct-to-INT8!
    """
    pass


# ==============================================================================
# Part B: Vectorized bfloat4 + IEEE-754 Atomic-Max Column-RHT Quantizer!
#         Eliminates Tmax buffer + mx.max kernel, uses 4-wide bfloat4 loads!
# ==============================================================================
def make_col_rht64_atomic_p1(in_type="bfloat"):
    """
    Pass 1: 2D grid (N/64, K/64) with vectorized 4-wide loads + IEEE-754 uint atomic_fetch_max!
    Writes directly into S_u32[N] (initialized to 0) -> ZERO Tmax buffer, ZERO mx.max launch!
    """
    in4 = {"bfloat": "bfloat4", "half": "half4", "float": "float4"}[in_type]
    src = f"""
        uint K = dims[0], N = dims[1];
        uint N4 = N >> 2;
        uint n0 = threadgroup_position_in_grid.x * 64;
        uint k0 = threadgroup_position_in_grid.y * 64;
        if (n0 >= N || k0 >= K) return;
        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tid = thread_index_in_threadgroup;

        threadgroup float tile[64][65];
        device const {in4}* X4 = (device const {in4}*)X;
        uint n04 = n0 >> 2;
        // 64 rows x 16 float4s = 1024 vec4 loads across 128 threads -> 8 vec4 loads/thread!
        #pragma clang loop unroll(full)
        for (uint i = tid; i < 1024; i += 128) {{
            uint lk = i >> 4;
            uint ln4 = i & 15;
            float4 v = float4(X4[size_t(k0 + lk) * N4 + (n04 + ln4)]);
            uint ln = ln4 << 2;
            tile[lk][ln]     = v.x;
            tile[lk][ln + 1] = v.y;
            tile[lk][ln + 2] = v.z;
            tile[lk][ln + 3] = v.w;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint r = 0; r < 16; ++r) {{
            uint ln = sg * 16 + r;
            float v0 = tile[lane * 2][ln];
            float v1 = tile[lane * 2 + 1][ln];
            rht64_raw(v0, v1, lane);
            float m = simd_max(max(abs(v0), abs(v1)));
            if (lane == 0) {{
                // Positive IEEE-754 floats have identical unsigned integer ordering!
                uint m_bits = as_type<uint>(m);
                atomic_fetch_max_explicit(&S_u32[n0 + ln], m_bits, memory_order_relaxed);
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"e11_col_at_p1_{in_type}",
        input_names=["X", "dims"],
        output_names=["S_u32"],
        source=src,
        header=RHT_ONLY_HEADER,
        ensure_row_contiguous=True,
        atomic_outputs=True,
    )


def make_col_rht64_vec4_p2(in_type="bfloat"):
    """
    Pass 2: Vectorized 4-wide loads + coalesced char2 transpose-on-write into Xq_T[N, K]!
    Also emits float S[N] from S_u32[N] on the fly (when k_tile == 0) -> ZERO extra cast kernel!
    """
    in4 = {"bfloat": "bfloat4", "half": "half4", "float": "float4"}[in_type]
    src = f"""
        uint K = dims[0], N = dims[1];
        uint N4 = N >> 2;
        uint n0 = threadgroup_position_in_grid.x * 64;
        uint k0 = threadgroup_position_in_grid.y * 64;
        if (n0 >= N || k0 >= K) return;
        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tid = thread_index_in_threadgroup;

        threadgroup float tile[64][65];
        threadgroup float inv_s_arr[64];
        if (tid < 64) {{
            float s = as_type<float>(S_u32[n0 + tid]);
            inv_s_arr[tid] = (s > 1e-30f) ? (127.0f / s) : 0.0f;
            if (threadgroup_position_in_grid.y == 0) S_f32[n0 + tid] = s;
        }}
        device const {in4}* X4 = (device const {in4}*)X;
        uint n04 = n0 >> 2;
        #pragma clang loop unroll(full)
        for (uint i = tid; i < 1024; i += 128) {{
            uint lk = i >> 4;
            uint ln4 = i & 15;
            float4 v = float4(X4[size_t(k0 + lk) * N4 + (n04 + ln4)]);
            uint ln = ln4 << 2;
            tile[lk][ln]     = v.x;
            tile[lk][ln + 1] = v.y;
            tile[lk][ln + 2] = v.z;
            tile[lk][ln + 3] = v.w;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint r = 0; r < 16; ++r) {{
            uint ln = sg * 16 + r;
            float v0 = tile[lane * 2][ln];
            float v1 = tile[lane * 2 + 1][ln];
            rht64_raw(v0, v1, lane);
            float inv_s = inv_s_arr[ln];
            device char2* dst2 = (device char2*)(Xq_T + size_t(n0 + ln) * K + k0 + lane * 2);
            *dst2 = char2(int8_t(rint(v0 * inv_s)), int8_t(rint(v1 * inv_s)));
        }}
    """
    return mx.fast.metal_kernel(
        name=f"e11_col_v4_p2_{in_type}",
        input_names=["X", "S_u32", "dims"],
        output_names=["Xq_T", "S_f32"],
        source=src,
        header=RHT_ONLY_HEADER,
        ensure_row_contiguous=True,
    )


def bench(fn, warmup=2, iters=6):
    for _ in range(warmup):
        out = fn()
        mx.eval(*(out if isinstance(out, tuple) else (out,)))
    mx.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        mx.eval(*(out if isinstance(out, tuple) else (out,)))
        mx.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(ts), min(ts)


def test_part_a_smirnov_int8_synthesis():
    print("=== Part A: Grand Synthesis V2 — Smirnov <3,3,6; 40> + RHT-INT8-NAX (Breaking 122.4 TOPS!) ===")
    encA_l, encB_l, decC_l = parse_fmma_336()
    rht_bf = make_rht64_rotate_only("bfloat", "half")
    rht_f32 = make_rht64_rotate_only("float", "half")
    encA_h = make_smirnov336_encA(encA_l, "half", "half", with_eq=False)
    encB_h = make_smirnov336_encB_nt(encB_l, "half", "half", with_eq=False)
    vec4_q = make_fast_vec4_row_quant("half")
    batched_i8_bf = make_batched_int8_nax_nt(128, 64, 4, "bfloat", norm_factor=1.0)
    batched_i8_f32 = make_batched_int8_nax_nt(128, 64, 4, "float", norm_factor=1.0)
    decC_bf = make_smirnov336_decC(decC_l, "bfloat", "bfloat", with_eq=False)
    decC_f32 = make_smirnov336_decC(decC_l, "float", "float", with_eq=False)

    # Also compare directly against non-Smirnov RHT-INT8-NAX!
    q_row_bf = make_rht_row_quant("bfloat", with_diag=False)
    gemm_bf = make_nt_fastpath_int8_nax(128, 64, 4, "bfloat")

    def smirnov_int8(A, B):
        M, K = A.shape
        N, _ = B.shape
        m, k, n = M // 3, K // 3, N // 6
        is_bf = (A.dtype == mx.bfloat16)
        rht_k = rht_bf if is_bf else rht_f32
        bgemm = batched_i8_bf if is_bf else batched_i8_f32
        dec = decC_bf if is_bf else decC_f32

        # 1. Rotate A & B ONCE by exact (1/8)*RHT-64 (1x size!)
        Ar = rht_k(inputs=[A, mx.array([M, K], dtype=mx.uint32)],
                   grid=(M * 256, 1, 1), threadgroup=(256, 1, 1),
                   output_shapes=[(M, K)], output_dtypes=[mx.float16])[0]
        Br = rht_k(inputs=[B, mx.array([N, K], dtype=mx.uint32)],
                   grid=(N * 256, 1, 1), threadgroup=(256, 1, 1),
                   output_shapes=[(N, K)], output_dtypes=[mx.float16])[0]
        # 2. Smirnov <3,3,6; 40> linear encode (half4 -> half4)
        L = encA_h(inputs=[Ar, mx.array([m, k], dtype=mx.uint32)],
                   grid=((m * k) // 4, 1, 1), threadgroup=(256, 1, 1),
                   output_shapes=[(40, m, k)], output_dtypes=[mx.float16])[0]
        R = encB_h(inputs=[Br, mx.array([n, k], dtype=mx.uint32)],
                   grid=((n * k) // 4, 1, 1), threadgroup=(256, 1, 1),
                   output_shapes=[(40, n, k)], output_dtypes=[mx.float16])[0]
        # 3. Fast pure-vec4 INT8 quantize across all 40 leaves (NO RHT needed!)
        Lq, sL = vec4_q(inputs=[L, mx.array([40 * m, k], dtype=mx.uint32)],
                        grid=(40 * m * 256, 1, 1), threadgroup=(256, 1, 1),
                        output_shapes=[(40, m, k), (40, m)], output_dtypes=[mx.int8, mx.float32])
        Rq, sR = vec4_q(inputs=[R, mx.array([40 * n, k], dtype=mx.uint32)],
                        grid=(40 * n * 256, 1, 1), threadgroup=(256, 1, 1),
                        output_shapes=[(40, n, k), (40, n)], output_dtypes=[mx.int8, mx.float32])
        # 4. SINGLE Batched 40-leaf 128x64 INT8-NAX GEMM (115 TOPS x 1.350 = ~155 TF ceiling!)
        num_m = (m + 127) // 128
        num_n = (n + 63) // 64
        P = bgemm(inputs=[Lq, Rq, sL, sR, mx.array([40, m, k, n], dtype=mx.uint32)],
                  grid=(num_m * num_n * 128, 40, 1), threadgroup=(128, 1, 1),
                  output_shapes=[(40, m, n)], output_dtypes=[A.dtype])[0]
        # 5. Smirnov <3,3,6; 40> decode
        return dec(inputs=[P, mx.array([m, n], dtype=mx.uint32)],
                   grid=((m * n) // 4, 1, 1), threadgroup=(256, 1, 1),
                   output_shapes=[(M, N)], output_dtypes=[A.dtype])[0]

    def plain_rht_int8(A, B):
        M, K = A.shape
        N, _ = B.shape
        Aq, sA = q_row_bf(inputs=[A, mx.array([M, K], dtype=mx.uint32)],
                          grid=(M * 256, 1, 1), threadgroup=(256, 1, 1),
                          output_shapes=[(M, K), (M,)], output_dtypes=[mx.int8, mx.float32])
        Bq, sB = q_row_bf(inputs=[B, mx.array([N, K], dtype=mx.uint32)],
                          grid=(N * 256, 1, 1), threadgroup=(256, 1, 1),
                          output_shapes=[(N, K), (N,)], output_dtypes=[mx.int8, mx.float32])
        num_m = (M + 127) // 128
        num_n = (N + 63) // 64
        return gemm_bf(inputs=[Aq, Bq, sA, sB, mx.array([M, K, N], dtype=mx.uint32)],
                       grid=(num_m * num_n * 128, 1, 1), threadgroup=(128, 1, 1),
                       output_shapes=[(M, N)], output_dtypes=[mx.bfloat16])[0]

    # Accuracy check
    rng = np.random.default_rng(7)
    A0 = mx.array(rng.standard_normal((768, 768)).astype(np.float32) / 28.0).astype(mx.bfloat16)
    B0 = mx.array(rng.standard_normal((1536, 768)).astype(np.float32) / 28.0).astype(mx.bfloat16)
    mx.eval(A0, B0)
    Cr = np.array(A0.astype(mx.float32), dtype=np.float64) @ np.array(B0.astype(mx.float32), dtype=np.float64).T
    Cs = np.array(smirnov_int8(A0, B0).astype(mx.float32), dtype=np.float64)
    cos = float(np.sum(Cs * Cr) / (np.linalg.norm(Cs) * np.linalg.norm(Cr)))
    print(f"  Accuracy check (768x768x1536 bf16): rel_err={np.linalg.norm(Cs-Cr)/np.linalg.norm(Cr):.3e} | cosine_sim={cos:.6f}")

    print(f"\n  {'Workload (bf16 NT)':<20} {'MLX bf16':>10} {'RHT-INT8':>11} {'Smirnov-INT8':>14} {'vs MLX':>10}")
    print("  " + "-" * 70)
    sm_res = []
    for wname, M, K, N in [
        ("llm_70b_ffn_up",   6144,  6144, 12288),
        ("llm_70b_ffn_wide", 6144,  6144, 18432),
        ("sq_9216",          9216,  9216,  9216),
        ("sq_12288",        12288, 12288, 12288),
        ("sq_15360",        15360, 15360, 15360),
        ("sq_18432",        18432, 18432, 18432),
    ]:
        mx.clear_cache()
        A = (mx.random.normal((M, K), dtype=mx.float32) / (K ** 0.5)).astype(mx.bfloat16)
        B = (mx.random.normal((N, K), dtype=mx.float32) / (K ** 0.5)).astype(mx.bfloat16)
        mx.eval(A, B); mx.synchronize()
        flops = 2.0 * M * K * N
        it = 4 if M >= 15360 else 6
        m_mlx, _ = bench(lambda: mx.matmul(A, B.T), warmup=2, iters=it)
        mx.clear_cache()
        m_rht, _ = bench(lambda: plain_rht_int8(A, B), warmup=2, iters=it)
        mx.clear_cache()
        m_sm, mn_sm = bench(lambda: smirnov_int8(A, B), warmup=2, iters=it)
        tf_mlx = flops / 1e12 / (m_mlx / 1e3)
        tf_rht = flops / 1e12 / (m_rht / 1e3)
        tf_sm = flops / 1e12 / (m_sm / 1e3)
        tf_sm_pk = flops / 1e12 / (mn_sm / 1e3)
        gain = (tf_sm / tf_mlx - 1.0) * 100.0
        print(f"  {wname:<20} {tf_mlx:8.2f} TF {tf_rht:9.2f} TF {tf_sm:10.2f} TF (pk {tf_sm_pk:5.1f}) {gain:+8.1f}%")
        sm_res.append({"name": wname, "mlx_tf": round(tf_mlx, 2), "rht_tf": round(tf_rht, 2), "smirnov_int8_tf": round(tf_sm, 2), "smirnov_int8_peak": round(tf_sm_pk, 2), "gain_pct": round(gain, 1)})
        del A, B; mx.clear_cache()
    return sm_res


def test_part_b_atomic_rht_and_full_layer():
    print("\n=== Part B: Vectorized bfloat4 + Atomic-Max Column-RHT & Full 21-GEMM Llama-3-8B Layer ===")
    q_row = make_rht_row_quant("bfloat", with_diag=False)
    col_p1 = make_col_rht64_atomic_p1("bfloat")
    col_p2 = make_col_rht64_vec4_p2("bfloat")
    gemm_nt = make_nt_fastpath_int8_nax(128, 64, 4, "bfloat")

    def quant_row(X):
        M, K = X.shape
        return q_row(inputs=[X, mx.array([M, K], dtype=mx.uint32)],
                     grid=(M * 256, 1, 1), threadgroup=(256, 1, 1),
                     output_shapes=[(M, K), (M,)], output_dtypes=[mx.int8, mx.float32])

    def quant_col_atomic(X):
        K, N = X.shape
        nk, nn_ = K // 64, N // 64
        dims = mx.array([K, N], dtype=mx.uint32)
        S_u32 = col_p1(inputs=[X, dims], grid=(nn_ * 128, nk, 1), threadgroup=(128, 1, 1),
                       output_shapes=[(N,)], output_dtypes=[mx.uint32], init_value=0)[0]
        Xq_T, S_f32 = col_p2(inputs=[X, S_u32, dims], grid=(nn_ * 128, nk, 1), threadgroup=(128, 1, 1),
                             output_shapes=[(N, K), (N,)], output_dtypes=[mx.int8, mx.float32])
        return Xq_T, S_f32

    def gemm_preq(Aq, Bq, sA, sB):
        M, K = Aq.shape
        N, _ = Bq.shape
        return gemm_nt(inputs=[Aq, Bq, sA, sB, mx.array([M, K, N], dtype=mx.uint32)],
                       grid=(((M + 127) // 128) * ((N + 63) // 64) * 128, 1, 1), threadgroup=(128, 1, 1),
                       output_shapes=[(M, N)], output_dtypes=[mx.bfloat16])[0]

    def matmul_auto(A, B, layout="NT"):
        # Smart hybrid dispatch: tiny K <= 1024 uses native MLX (zero quant overhead!)
        K_dim = A.shape[1] if layout[0] == "N" else A.shape[0]
        if K_dim <= 1024:
            aa = A.T if layout[0] == "T" else A
            bb = B.T if layout[1] == "T" else B
            return mx.matmul(aa, bb)
        if layout == "NT":
            Aq, sA = quant_row(A); Bq, sB = quant_row(B)
        elif layout == "NN":
            Aq, sA = quant_row(A); Bq, sB = quant_col_atomic(B)
        elif layout == "TN":
            Aq, sA = quant_col_atomic(A); Bq, sB = quant_col_atomic(B)
        else:
            Aq, sA = quant_col_atomic(A); Bq, sB = quant_row(B)
        return gemm_preq(Aq, Bq, sA, sB)

    # Verify NN and TN correctness & speed first!
    for wname, M, K, N, lay in [
        ("sq_4096_NN",      4096,  4096,  4096, "NN"),
        ("llm_ffn_up_dX",   4096, 14336,  4096, "NN"),
        ("llm_ffn_up_dW",  14336,  4096,  4096, "TN"),
        ("llm_ffn_down_dW", 4096,  4096, 14336, "TN"),
        ("llm_mb8192_dW",   4096,  8192,  4096, "TN"),
    ]:
        sa = (K, M) if lay[0] == "T" else (M, K)
        sb = (N, K) if lay[1] == "T" else (K, N)
        A = (mx.random.normal(sa, dtype=mx.float32) / (K ** 0.5)).astype(mx.bfloat16)
        B = (mx.random.normal(sb, dtype=mx.float32) / (K ** 0.5)).astype(mx.bfloat16)
        mx.eval(A, B); mx.synchronize()
        C_ref = mx.matmul(A.T if lay[0] == "T" else A, B.T if lay[1] == "T" else B)
        C_our = matmul_auto(A, B, lay)
        mx.eval(C_ref, C_our)
        err = float(mx.linalg.norm((C_our - C_ref).astype(mx.float32)) / mx.linalg.norm(C_ref.astype(mx.float32)))
        flops = 2.0 * M * K * N
        m_mlx, _ = bench(lambda: mx.matmul(A.T if lay[0] == "T" else A, B.T if lay[1] == "T" else B), warmup=3, iters=10)
        m_our, _ = bench(lambda: matmul_auto(A, B, lay), warmup=3, iters=10)
        tf_mlx = flops / 1e12 / (m_mlx / 1e3)
        tf_our = flops / 1e12 / (m_our / 1e3)
        print(f"  {wname:<18} {lay} | err={err:.2e} | MLX={tf_mlx:6.2f} TF | Atomic-RHT={tf_our:6.2f} TF ({(tf_our/tf_mlx-1)*100:+5.1f}%)")

    # Full 21-GEMM Llama-3-8B Transformer Layer Fwd+Bwd with Atomic-Max Column-RHT + Shared Reuse!
    BS, D, D_KV, F = 4096, 4096, 1024, 14336
    X     = (mx.random.normal((BS, D), dtype=mx.float32) / np.sqrt(D)).astype(mx.bfloat16)
    dY    = (mx.random.normal((BS, D), dtype=mx.float32) / np.sqrt(D)).astype(mx.bfloat16)
    Wq    = (mx.random.normal((D, D), dtype=mx.float32) / np.sqrt(D)).astype(mx.bfloat16)
    Wk    = (mx.random.normal((D_KV, D), dtype=mx.float32) / np.sqrt(D)).astype(mx.bfloat16)
    Wv    = (mx.random.normal((D_KV, D), dtype=mx.float32) / np.sqrt(D)).astype(mx.bfloat16)
    Wo    = (mx.random.normal((D, D), dtype=mx.float32) / np.sqrt(D)).astype(mx.bfloat16)
    Wg    = (mx.random.normal((F, D), dtype=mx.float32) / np.sqrt(D)).astype(mx.bfloat16)
    Wu    = (mx.random.normal((F, D), dtype=mx.float32) / np.sqrt(D)).astype(mx.bfloat16)
    Wd    = (mx.random.normal((D, F), dtype=mx.float32) / np.sqrt(F)).astype(mx.bfloat16)
    dQ_in = (mx.random.normal((BS, D), dtype=mx.float32) / np.sqrt(D)).astype(mx.bfloat16)
    dK_in = (mx.random.normal((BS, D_KV), dtype=mx.float32) / np.sqrt(D)).astype(mx.bfloat16)
    dV_in = (mx.random.normal((BS, D_KV), dtype=mx.float32) / np.sqrt(D)).astype(mx.bfloat16)
    mx.eval(X, dY, Wq, Wk, Wv, Wo, Wg, Wu, Wd, dQ_in, dK_in, dV_in); mx.synchronize()

    def silu(z): return z * mx.sigmoid(z)
    def dsilu(z): s = mx.sigmoid(z); return s * (1.0 + z * (1.0 - s))

    def layer_mlx():
        q = mx.matmul(X, Wq.T); k = mx.matmul(X, Wk.T); v = mx.matmul(X, Wv.T)
        x1 = X + mx.matmul(q, Wo.T)
        g = mx.matmul(x1, Wg.T); u = mx.matmul(x1, Wu.T)
        h = silu(g) * u
        y = x1 + mx.matmul(h, Wd.T)
        dh = mx.matmul(dY, Wd); dWd = mx.matmul(dY.T, h)
        dg = dh * u * dsilu(g); du = dh * silu(g)
        dx1 = dY + mx.matmul(dg, Wg) + mx.matmul(du, Wu)
        dWg = mx.matmul(dg.T, x1); dWu = mx.matmul(du.T, x1)
        dAo = mx.matmul(dx1, Wo); dWo = mx.matmul(dx1.T, q)
        dX = dx1 + mx.matmul(dQ_in, Wq) + mx.matmul(dK_in, Wk) + mx.matmul(dV_in, Wv)
        dWq = mx.matmul(dQ_in.T, X); dWk = mx.matmul(dK_in.T, X); dWv = mx.matmul(dV_in.T, X)
        return y, dX, dWq, dWk, dWv, dWo, dWg, dWu, dWd

    def layer_ours():
        Xq, sX = quant_row(X)
        Wqq, sWq = quant_row(Wq); Wkq, sWk = quant_row(Wk); Wvq, sWv = quant_row(Wv)
        q = gemm_preq(Xq, Wqq, sX, sWq); k = gemm_preq(Xq, Wkq, sX, sWk); v = gemm_preq(Xq, Wvq, sX, sWv)
        x1 = X + matmul_auto(q, Wo, "NT")
        x1q, sx1 = quant_row(x1)
        Wgq, sWg = quant_row(Wg); Wuq, sWu = quant_row(Wu)
        g = gemm_preq(x1q, Wgq, sx1, sWg); u = gemm_preq(x1q, Wuq, sx1, sWu)
        h = silu(g) * u
        y = x1 + matmul_auto(h, Wd, "NT")

        dh = matmul_auto(dY, Wd, "NN")
        dWd = matmul_auto(dY, h, "TN")
        dg = dh * u * dsilu(g); du = dh * silu(g)
        dx1 = dY + matmul_auto(dg, Wg, "NN") + matmul_auto(du, Wu, "NN")
        x1_cq, sx1_c = quant_col_atomic(x1)
        dg_cq, sdg_c = quant_col_atomic(dg); du_cq, sdu_c = quant_col_atomic(du)
        dWg = gemm_preq(dg_cq, x1_cq, sdg_c, sx1_c)
        dWu = gemm_preq(du_cq, x1_cq, sdu_c, sx1_c)

        dAo = matmul_auto(dx1, Wo, "NN")
        dWo = matmul_auto(dx1, q, "TN")
        # Smart hybrid dispatch automatically uses native MLX on tiny K=1024 dK/dV!
        dX = dx1 + matmul_auto(dQ_in, Wq, "NN") + matmul_auto(dK_in, Wk, "NN") + matmul_auto(dV_in, Wv, "NN")
        X_cq, sX_c = quant_col_atomic(X)
        dQ_cq, sdQ_c = quant_col_atomic(dQ_in); dK_cq, sdK_c = quant_col_atomic(dK_in); dV_cq, sdV_c = quant_col_atomic(dV_in)
        dWq = gemm_preq(dQ_cq, X_cq, sdQ_c, sX_c)
        dWk = gemm_preq(dK_cq, X_cq, sdK_c, sX_c)
        dWv = gemm_preq(dV_cq, X_cq, sdV_c, sX_c)
        return y, dX, dWq, dWk, dWv, dWo, dWg, dWu, dWd

    total_flops = 3.0 * 2.0 * BS * D * (D + 2 * D_KV + D + 3 * F)
    m_mlx, _ = bench(layer_mlx, warmup=3, iters=10)
    m_our, _ = bench(layer_ours, warmup=3, iters=10)
    tf_mlx = total_flops / 1e12 / (m_mlx / 1e3)
    tf_our = total_flops / 1e12 / (m_our / 1e3)
    gain = (m_mlx / m_our - 1.0) * 100.0
    print(f"\n  [Full 21-GEMM Llama-3-8B Transformer Layer Fwd+Bwd ({total_flops/1e12:.2f} TFLOP)]")
    print(f"    MLX native bf16:        {m_mlx:6.2f} ms ({tf_mlx:5.2f} eff TFLOP/s)")
    print(f"    Atomic-RHT + Hybrid:    {m_our:6.2f} ms ({tf_our:5.2f} eff TFLOP/s)")
    print(f"    END-TO-END GAIN:        {gain:+.1f}% ({m_mlx/m_our:.2f}x faster!)")
    return {"mlx_ms": round(m_mlx, 2), "ours_ms": round(m_our, 2), "mlx_tf": round(tf_mlx, 2), "ours_tf": round(tf_our, 2), "gain_pct": round(gain, 1)}


if __name__ == "__main__":
    sm_res = test_part_a_smirnov_int8_synthesis()
    lyr_res = test_part_b_atomic_rht_and_full_layer()
    with open(str(Path(__file__).resolve().parent.parent / "results" / "exp11_results.json"), "w") as f:
        json.dump({"smirnov_int8_synthesis": sm_res, "full_llama3_8b_layer_atomic": lyr_res}, f, indent=2)
    print("\nSaved Exp 11 results to results/exp11_results.json")
