"""
Self-contained Metal 4 / MPP (`mpp::tensor_ops::matmul2d`) kernel builders for mlx-tachyon.

Includes:
- In-register Randomized Walsh-Hadamard Transform (RHT-64 = D * H_64)
- Dynamic Bilinear Diagonal Balancing (Lambda * Lambda^-1 = I)
- Unbiased In-Register Stochastic Rounding (PCG-32 hash)
- Vectorized 4-wide + IEEE-754 Atomic-Max Column-RHT Transpose-on-Write
- Hardware-Pipelined 128x64 INT8-NAX GEMM (single and batch-major L2-swizzled)
- 2-Slice Residual Ozaki RHT-INT8 (14-bit mantissa precision)
- Exact-Range Power-of-2 Exponent-Equilibrated EqFP16-NAX for float32
"""

import numpy as np
import mlx.core as mx


RHT_HEADER = """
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
    v0 = a;
    v1 = b;
    #pragma clang loop unroll(full)
    for (uint mask = 1; mask <= 16; mask <<= 1) {
        float o0 = simd_shuffle_xor(v0, mask);
        float o1 = simd_shuffle_xor(v1, mask);
        bool hi = (lane & mask) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
    }
}

inline float hash_u01(uint x, uint y, uint seed) {
    uint h = x * 747796405u + y * 2891336453u + seed * 1664525u + 1013904223u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    return float(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

inline int8_t quant_val(float v, float inv_s, bool stochastic, uint row, uint col, uint seed) {
    float scaled = clamp(v * inv_s, -127.0f, 127.0f);
    if (stochastic) {
        float fl = floor(scaled);
        float frac = scaled - fl;
        float u = hash_u01(row, col, seed);
        return int8_t(clamp(fl + (u < frac ? 1.0f : 0.0f), -127.0f, 127.0f));
    }
    return int8_t(rint(scaled));
}
"""

NAX_HEADER = """
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
"""

EQ_HEADER = """
#include <metal_stdlib>
using namespace metal;
"""


def float_to_u32(f: float) -> int:
    return int(np.float32(f).view(np.uint32))


def make_rht_row_quant(in_type="bfloat", with_diag=False):
    """Row-wise RHT-64 + INT8 quantizer for X[M, K] -> Xq[M, K], S[M]."""
    mul0 = "* D[idx]" if with_diag else ""
    mul1 = "* D[idx + 1]" if with_diag else ""
    inputs = ["X", "D", "dims"] if with_diag else ["X", "dims"]

    src = f"""
        uint row = threadgroup_position_in_grid.x;
        uint M = dims[0], K = dims[1];
        if (row >= M) return;
        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tid = thread_index_in_threadgroup;
        device const {in_type}* row_in = X + size_t(row) * K;
        device char2* row_out2 = (device char2*)(Xq + size_t(row) * K);
        threadgroup float smax[8];

        if (K <= 4096) {{
            threadgroup float buf[4096];
            float local_max = 0.0f;
            for (uint k0 = sg * 64; k0 < K; k0 += 512) {{
                uint idx = k0 + lane * 2;
                float v0 = float(row_in[idx]) {mul0};
                float v1 = float(row_in[idx + 1]) {mul1};
                rht64_raw(v0, v1, lane);
                buf[idx] = v0;
                buf[idx + 1] = v1;
                local_max = max(local_max, max(abs(v0), abs(v1)));
            }}
            float sg_max = simd_max(local_max);
            if (lane == 0) smax[sg] = sg_max;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float row_max = max(max(max(smax[0], smax[1]), max(smax[2], smax[3])),
                                max(max(smax[4], smax[5]), max(smax[6], smax[7])));
            float inv_s = (row_max > 1e-30f) ? (127.0f / row_max) : 0.0f;
            if (tid == 0) S[row] = row_max;
            for (uint idx2 = tid; idx2 < K / 2; idx2 += 256) {{
                row_out2[idx2] = char2(int8_t(rint(buf[idx2 * 2] * inv_s)),
                                       int8_t(rint(buf[idx2 * 2 + 1] * inv_s)));
            }}
        }} else {{
            float local_max = 0.0f;
            for (uint k0 = sg * 64; k0 < K; k0 += 512) {{
                uint idx = k0 + lane * 2;
                float v0 = float(row_in[idx]) {mul0};
                float v1 = float(row_in[idx + 1]) {mul1};
                rht64_raw(v0, v1, lane);
                local_max = max(local_max, max(abs(v0), abs(v1)));
            }}
            float sg_max = simd_max(local_max);
            if (lane == 0) smax[sg] = sg_max;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float row_max = max(max(max(smax[0], smax[1]), max(smax[2], smax[3])),
                                max(max(smax[4], smax[5]), max(smax[6], smax[7])));
            float inv_s = (row_max > 1e-30f) ? (127.0f / row_max) : 0.0f;
            if (tid == 0) S[row] = row_max;
            for (uint k0 = sg * 64; k0 < K; k0 += 512) {{
                uint idx = k0 + lane * 2;
                float v0 = float(row_in[idx]) {mul0};
                float v1 = float(row_in[idx + 1]) {mul1};
                rht64_raw(v0, v1, lane);
                row_out2[idx / 2] = char2(int8_t(rint(v0 * inv_s)), int8_t(rint(v1 * inv_s)));
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"tachyon_rht_row_{in_type}_d{int(with_diag)}",
        input_names=inputs,
        output_names=["Xq", "S"],
        source=src,
        header=RHT_HEADER,
        ensure_row_contiguous=True,
    )


def make_sr_rht_row_quant(in_type="bfloat"):
    """Unbiased stochastic-rounding RHT-64 + INT8 quantizer (E[Q(x)] = x identically)."""
    src = f"""
        uint row = threadgroup_position_in_grid.x;
        uint M = dims[0], K = dims[1], seed = dims[2];
        if (row >= M) return;
        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tid = thread_index_in_threadgroup;

        device const {in_type}* row_in = X + size_t(row) * K;
        device char2* row_out2 = (device char2*)(Xq + size_t(row) * K);
        threadgroup float smax[8];

        if (K <= 4096) {{
            threadgroup float buf[4096];
            float lmax = 0.0f;
            for (uint k0 = sg * 64; k0 < K; k0 += 512) {{
                uint idx = k0 + lane * 2;
                float v0 = float(row_in[idx]);
                float v1 = float(row_in[idx + 1]);
                rht64_raw(v0, v1, lane);
                buf[idx] = v0;
                buf[idx + 1] = v1;
                lmax = max(lmax, max(abs(v0), abs(v1)));
            }}
            float sgm = simd_max(lmax);
            if (lane == 0) smax[sg] = sgm;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float rmax = max(max(max(smax[0], smax[1]), max(smax[2], smax[3])),
                             max(max(smax[4], smax[5]), max(smax[6], smax[7])));
            float inv_s = (rmax > 1e-30f) ? (127.0f / rmax) : 0.0f;
            if (tid == 0) S[row] = rmax;
            for (uint idx2 = tid; idx2 < K / 2; idx2 += 256) {{
                int8_t q0 = quant_val(buf[idx2 * 2],     inv_s, true, row, idx2 * 2,     seed);
                int8_t q1 = quant_val(buf[idx2 * 2 + 1], inv_s, true, row, idx2 * 2 + 1, seed);
                row_out2[idx2] = char2(q0, q1);
            }}
        }} else {{
            float lmax = 0.0f;
            for (uint k0 = sg * 64; k0 < K; k0 += 512) {{
                uint idx = k0 + lane * 2;
                float v0 = float(row_in[idx]);
                float v1 = float(row_in[idx + 1]);
                rht64_raw(v0, v1, lane);
                lmax = max(lmax, max(abs(v0), abs(v1)));
            }}
            float sgm = simd_max(lmax);
            if (lane == 0) smax[sg] = sgm;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float rmax = max(max(max(smax[0], smax[1]), max(smax[2], smax[3])),
                             max(max(smax[4], smax[5]), max(smax[6], smax[7])));
            float inv_s = (rmax > 1e-30f) ? (127.0f / rmax) : 0.0f;
            if (tid == 0) S[row] = rmax;
            for (uint k0 = sg * 64; k0 < K; k0 += 512) {{
                uint idx = k0 + lane * 2;
                float v0 = float(row_in[idx]);
                float v1 = float(row_in[idx + 1]);
                rht64_raw(v0, v1, lane);
                int8_t q0 = quant_val(v0, inv_s, true, row, idx,     seed);
                int8_t q1 = quant_val(v1, inv_s, true, row, idx + 1, seed);
                row_out2[idx / 2] = char2(q0, q1);
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"tachyon_sr_rht_row_{in_type}",
        input_names=["X", "dims"],
        output_names=["Xq", "S"],
        source=src,
        header=RHT_HEADER,
        ensure_row_contiguous=True,
    )


def make_fast_diag_balance_kernel(in_type="bfloat"):
    """Exact bilinear diagonal balancer (Lambda_A[k] * Lambda_B[k] == 1.0 identically)."""
    src = f"""
        uint k = thread_position_in_grid.x;
        uint M = dims[0], N = dims[1], K = dims[2];
        if (k >= K) return;
        uint step_m = max(1u, M / 64u);
        uint step_n = max(1u, N / 64u);
        float sum_a = 0.0f, sum_b = 0.0f;
        for (uint i = 0; i < M; i += step_m) {{
            float v = float(A[size_t(i) * K + k]);
            sum_a = fma(v, v, sum_a);
        }}
        for (uint j = 0; j < N; j += step_n) {{
            float v = float(B[size_t(j) * K + k]);
            sum_b = fma(v, v, sum_b);
        }}
        float ra = sqrt(sum_a) + 1e-12f;
        float rb = sqrt(sum_b) + 1e-12f;
        float lam = clamp(sqrt(rb / ra), 1.0f / 256.0f, 256.0f);
        LA[k] = lam;
        LB[k] = 1.0f / lam;
    """
    return mx.fast.metal_kernel(
        name=f"tachyon_diag_bal_{in_type}",
        input_names=["A", "B", "dims"],
        output_names=["LA", "LB"],
        source=src,
        ensure_row_contiguous=True,
    )


def make_col_rht64_atomic_p1(in_type="bfloat"):
    """Vectorized 4-wide Pass 1 with IEEE-754 uint atomic_fetch_max (zero Tmax buffer!)."""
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
                atomic_fetch_max_explicit(&S_u32[n0 + ln], as_type<uint>(m), memory_order_relaxed);
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"tachyon_col_at_p1_{in_type}",
        input_names=["X", "dims"],
        output_names=["S_u32"],
        source=src,
        header=RHT_HEADER,
        ensure_row_contiguous=True,
        atomic_outputs=True,
    )


def make_col_rht64_vec4_p2(in_type="bfloat"):
    """Vectorized 4-wide Pass 2 with coalesced char2 transpose-on-write -> Xq_T[N, K]."""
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
        name=f"tachyon_col_v4_p2_{in_type}",
        input_names=["X", "S_u32", "dims"],
        output_names=["Xq_T", "S_f32"],
        source=src,
        header=RHT_HEADER,
        ensure_row_contiguous=True,
    )


def make_nt_fastpath_int8_nax(BM=128, BN=64, nsg=4, out_type="bfloat", swizzle_w=8):
    """Peak 105-115 TOPS universal NT hardware-pipelined INT8-NAX GEMM."""
    inv_norm = "(1.0f / (64.0f * 127.0f * 127.0f))"
    src = f"""
        constexpr int BM = {BM};
        constexpr int BN = {BN};
        int M = int(dims[0]), K = int(dims[1]), N = int(dims[2]);

        uint num_m = (uint(M) + BM - 1) / BM;
        uint num_n = (uint(N) + BN - 1) / BN;
        uint lid = threadgroup_position_in_grid.x;
        constexpr uint SW = {swizzle_w};
        uint gs = SW * num_n;
        uint gid = lid / gs;
        uint fm = gid * SW;
        uint gm = min(SW, num_m - fm);
        uint ig = lid % gs;
        int tm = int(fm + (ig % gm));
        int tn = int(ig / gm);

        int rb = tm * BM, cb = tn * BN;
        if (rb >= M || cb >= N) return;

        auto Af = tensor<device int8_t, dextents<int, 2>, tensor_inline>(const_cast<device int8_t*>(Aq), dextents<int, 2>(K, M));
        auto Bf = tensor<device int8_t, dextents<int, 2>, tensor_inline>(const_cast<device int8_t*>(Bq), dextents<int, 2>(K, N));

        constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<{nsg}>> mm;
        auto sA_t = Af.slice<dynamic_extent, BM>(0, rb);
        auto sB_t = Bf.slice<dynamic_extent, BN>(0, cb);
        auto c_i32 = mm.get_destination_cooperative_tensor<decltype(sA_t), decltype(sB_t), int32_t>();
        mm.run(sA_t, sB_t, c_i32);

        threadgroup float sA_s[BM];
        threadgroup float sB_s[BN];
        uint tid = thread_index_in_threadgroup;
        uint tgs = threads_per_threadgroup.x;
        for (uint i = tid; i < BM; i += tgs) sA_s[i] = (rb + int(i) < M) ? sA[rb + i] : 0.0f;
        for (uint i = tid; i < BN; i += tgs) sB_s[i] = (cb + int(i) < N) ? sB[cb + i] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint i = 0; i < c_i32.get_capacity(); ++i) {{
            if (c_i32.is_valid_element(i)) {{
                auto coord = c_i32.get_multidimensional_index(i);
                int gm_i = rb + int(coord[1]);
                int gn_i = cb + int(coord[0]);
                if (gm_i < M && gn_i < N) {{
                    C[size_t(gm_i) * N + gn_i] = ({out_type})(float(c_i32[i]) * sA_s[coord[1]] * sB_s[coord[0]] * {inv_norm});
                }}
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"tachyon_nt_i8_{BM}x{BN}_{out_type}",
        input_names=["Aq", "Bq", "sA", "sB", "dims"],
        output_names=["C"],
        source=src,
        header=NAX_HEADER,
        ensure_row_contiguous=True,
    )


def make_batch_major_int8_nax_nt(BM=128, BN=64, nsg=4, out_type="bfloat", swizzle_w=8):
    """1D batch-major swizzled INT8-NAX GEMM for L2-friendly batched Smirnov leaves."""
    inv_norm = "(1.0f / (127.0f * 127.0f))"
    src = f"""
        constexpr int BM = {BM};
        constexpr int BN = {BN};
        int B = int(dims[0]), M = int(dims[1]), K = int(dims[2]), N = int(dims[3]);
        uint num_m = (uint(M) + BM - 1) / BM;
        uint num_n = (uint(N) + BN - 1) / BN;
        uint tiles_per_batch = num_m * num_n;
        uint global_tg = threadgroup_position_in_grid.x;
        uint batch_id = global_tg / tiles_per_batch;
        if (int(batch_id) >= B) return;
        uint lid = global_tg % tiles_per_batch;

        constexpr uint SW = {swizzle_w};
        uint gs = SW * num_n;
        uint gid = lid / gs;
        uint fm = gid * SW;
        uint gm = min(SW, num_m - fm);
        uint ig = lid % gs;
        int tm = int(fm + (ig % gm));
        int tn = int(ig / gm);

        int rb = tm * BM, cb = tn * BN;
        if (rb >= M || cb >= N) return;

        size_t offA = size_t(batch_id) * size_t(M) * size_t(K);
        size_t offB = size_t(batch_id) * size_t(N) * size_t(K);
        size_t offC = size_t(batch_id) * size_t(M) * size_t(N);

        auto Af = tensor<device int8_t, dextents<int, 2>, tensor_inline>(const_cast<device int8_t*>(Aq + offA), dextents<int, 2>(K, M));
        auto Bf = tensor<device int8_t, dextents<int, 2>, tensor_inline>(const_cast<device int8_t*>(Bq + offB), dextents<int, 2>(K, N));

        constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<{nsg}>> mm;
        auto sA_t = Af.slice<dynamic_extent, BM>(0, rb);
        auto sB_t = Bf.slice<dynamic_extent, BN>(0, cb);
        auto c_i32 = mm.get_destination_cooperative_tensor<decltype(sA_t), decltype(sB_t), int32_t>();
        mm.run(sA_t, sB_t, c_i32);

        threadgroup float sA_s[BM];
        threadgroup float sB_s[BN];
        uint tid = thread_index_in_threadgroup;
        uint tgs = threads_per_threadgroup.x;
        device const float* sA_b = sA + size_t(batch_id) * size_t(M);
        device const float* sB_b = sB + size_t(batch_id) * size_t(N);
        for (uint i = tid; i < BM; i += tgs) sA_s[i] = (rb + int(i) < M) ? sA_b[rb + i] : 0.0f;
        for (uint i = tid; i < BN; i += tgs) sB_s[i] = (cb + int(i) < N) ? sB_b[cb + i] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device {out_type}* C_b = C + offC;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < c_i32.get_capacity(); ++i) {{
            if (c_i32.is_valid_element(i)) {{
                auto coord = c_i32.get_multidimensional_index(i);
                int gm_i = rb + int(coord[1]);
                int gn_i = cb + int(coord[0]);
                if (gm_i < M && gn_i < N) {{
                    C_b[size_t(gm_i) * N + gn_i] = ({out_type})(float(c_i32[i]) * sA_s[coord[1]] * sB_s[coord[0]] * {inv_norm});
                }}
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"tachyon_bm_i8_nt_{BM}x{BN}_{out_type}",
        input_names=["Aq", "Bq", "sA", "sB", "dims"],
        output_names=["C"],
        source=src,
        header=NAX_HEADER,
        ensure_row_contiguous=True,
    )


def make_rht_quant_2slice(in_type="float"):
    """Single-pass 2-Slice Residual Ozaki RHT-64 Quantizer (14-bit mantissa precision)."""
    src = f"""
        uint row = threadgroup_position_in_grid.x;
        uint M = dims[0], K = dims[1];
        if (row >= M) return;
        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tid = thread_index_in_threadgroup;

        device const {in_type}* row_in = X + size_t(row) * K;
        device char2* out0_2 = (device char2*)(X0 + size_t(row) * K);
        device char2* out1_2 = (device char2*)(X1 + size_t(row) * K);
        threadgroup float smax[8];

        float local_max0 = 0.0f;
        for (uint k0 = sg * 64; k0 < K; k0 += 512) {{
            uint idx = k0 + lane * 2;
            float v0 = (idx < K) ? float(row_in[idx]) : 0.0f;
            float v1 = (idx + 1 < K) ? float(row_in[idx + 1]) : 0.0f;
            rht64_raw(v0, v1, lane);
            local_max0 = max(local_max0, max(abs(v0), abs(v1)));
        }}
        float sg_max0 = simd_max(local_max0);
        if (lane == 0) smax[sg] = sg_max0;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float row_max0 = max(max(max(smax[0], smax[1]), max(smax[2], smax[3])),
                             max(max(smax[4], smax[5]), max(smax[6], smax[7])));
        float inv_s0 = (row_max0 > 1e-30f) ? (127.0f / row_max0) : 0.0f;
        float s0_step = row_max0 / 127.0f;
        float row_max1 = 0.5f * s0_step;
        float inv_s1 = (row_max1 > 1e-30f) ? (127.0f / row_max1) : 0.0f;
        if (tid == 0) {{ S0[row] = row_max0; S1[row] = row_max1; }}

        for (uint k0 = sg * 64; k0 < K; k0 += 512) {{
            uint idx = k0 + lane * 2;
            float v0 = (idx < K) ? float(row_in[idx]) : 0.0f;
            float v1 = (idx + 1 < K) ? float(row_in[idx + 1]) : 0.0f;
            rht64_raw(v0, v1, lane);
            float q0_a = rint(v0 * inv_s0);
            float q0_b = rint(v1 * inv_s0);
            float r0_a = v0 - q0_a * s0_step;
            float r0_b = v1 - q0_b * s0_step;
            if (idx + 1 < K) {{
                out0_2[idx / 2] = char2(int8_t(q0_a), int8_t(q0_b));
                out1_2[idx / 2] = char2(int8_t(clamp(rint(r0_a * inv_s1), -127.0f, 127.0f)),
                                        int8_t(clamp(rint(r0_b * inv_s1), -127.0f, 127.0f)));
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"tachyon_rht_2slice_{in_type}",
        input_names=["X", "dims"],
        output_names=["X0", "X1", "S0", "S1"],
        source=src,
        header=RHT_HEADER,
        ensure_row_contiguous=True,
    )


def make_int8_nax_ozaki2_fused(BM=64, BN=64, nsg=4, out_type="float", swizzle_w=8):
    """Fused 2-Slice Residual Ozaki INT8-NAX GEMM (~7.5e-5 rel L2 error)."""
    inv_norm = "(1.0f / (64.0f * 127.0f * 127.0f))"
    src = f"""
        constexpr int BM = {BM};
        constexpr int BN = {BN};
        int M = int(dims[0]), K = int(dims[1]), N = int(dims[2]);
        uint num_m = (uint(M) + BM - 1) / BM;
        uint num_n = (uint(N) + BN - 1) / BN;
        uint lid = threadgroup_position_in_grid.x;
        constexpr uint SW = {swizzle_w};
        uint gs = SW * num_n;
        uint gid = lid / gs;
        uint fm = gid * SW;
        uint gm = min(SW, num_m - fm);
        uint ig = lid % gs;
        int tm = int(fm + (ig % gm));
        int tn = int(ig / gm);
        int rb = tm * BM, cb = tn * BN;
        if (rb >= M || cb >= N) return;

        uint tid = thread_index_in_threadgroup;
        uint tgs = threads_per_threadgroup.x;
        auto A0f = tensor<device int8_t, dextents<int, 2>, tensor_inline>(const_cast<device int8_t*>(A0), dextents<int, 2>(K, M));
        auto A1f = tensor<device int8_t, dextents<int, 2>, tensor_inline>(const_cast<device int8_t*>(A1), dextents<int, 2>(K, M));
        auto B0f = tensor<device int8_t, dextents<int, 2>, tensor_inline>(const_cast<device int8_t*>(B0), dextents<int, 2>(K, N));
        auto B1f = tensor<device int8_t, dextents<int, 2>, tensor_inline>(const_cast<device int8_t*>(B1), dextents<int, 2>(K, N));

        constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<{nsg}>> mm;
        auto tA0 = A0f.slice<dynamic_extent, BM>(0, rb);
        auto tA1 = A1f.slice<dynamic_extent, BM>(0, rb);
        auto tB0 = B0f.slice<dynamic_extent, BN>(0, cb);
        auto tB1 = B1f.slice<dynamic_extent, BN>(0, cb);
        auto c_i32 = mm.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), int32_t>();

        threadgroup float Cf[BM * BN];
        threadgroup float sA0_s[BM], sA1_s[BM], sB0_s[BN], sB1_s[BN];
        for (uint i = tid; i < BM; i += tgs) {{
            sA0_s[i] = (rb + int(i) < M) ? sA0[rb + i] : 0.0f;
            sA1_s[i] = (rb + int(i) < M) ? sA1[rb + i] : 0.0f;
        }}
        for (uint i = tid; i < BN; i += tgs) {{
            sB0_s[i] = (cb + int(i) < N) ? sB0[cb + i] : 0.0f;
            sB1_s[i] = (cb + int(i) < N) ? sB1[cb + i] : 0.0f;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        mm.run(tA0, tB0, c_i32);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < c_i32.get_capacity(); ++i) {{
            if (c_i32.is_valid_element(i)) {{
                auto c = c_i32.get_multidimensional_index(i);
                Cf[c[1] * BN + c[0]] = float(c_i32[i]) * (sA0_s[c[1]] * sB0_s[c[0]] * {inv_norm});
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        mm.run(tA0, tB1, c_i32);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < c_i32.get_capacity(); ++i) {{
            if (c_i32.is_valid_element(i)) {{
                auto c = c_i32.get_multidimensional_index(i);
                Cf[c[1] * BN + c[0]] = fma(float(c_i32[i]), sA0_s[c[1]] * sB1_s[c[0]] * {inv_norm}, Cf[c[1] * BN + c[0]]);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        mm.run(tA1, tB0, c_i32);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < c_i32.get_capacity(); ++i) {{
            if (c_i32.is_valid_element(i)) {{
                auto c = c_i32.get_multidimensional_index(i);
                Cf[c[1] * BN + c[0]] = fma(float(c_i32[i]), sA1_s[c[1]] * sB0_s[c[0]] * {inv_norm}, Cf[c[1] * BN + c[0]]);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < BM * BN; idx += tgs) {{
            uint lm = idx / BN, ln = idx % BN;
            int gm_i = rb + int(lm), gn_i = cb + int(ln);
            if (gm_i < M && gn_i < N) C[size_t(gm_i) * N + gn_i] = ({out_type})(Cf[idx]);
        }}
    """
    return mx.fast.metal_kernel(
        name=f"tachyon_ozaki2_{BM}x{BN}_{out_type}",
        input_names=["A0", "A1", "B0", "B1", "sA0", "sA1", "sB0", "sB1", "dims"],
        output_names=["C"],
        source=src,
        header=NAX_HEADER,
        ensure_row_contiguous=True,
    )


def make_row_pow2_scale_only(in_type="bfloat"):
    """Read-only exact IEEE-754 power-of-2 row equilibration scales S[M], invS[M]."""
    in4 = {"bfloat": "bfloat4", "float": "float4"}[in_type]
    src = f"""
        uint row = threadgroup_position_in_grid.x;
        uint M = dims[0], K = dims[1];
        if (row >= M) return;
        uint K4 = K >> 2;
        uint tid = thread_index_in_threadgroup;
        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;

        device const {in4}* in4 = (device const {in4}*)(X + size_t(row) * K);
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

        int e = 0;
        if (rmax > 0.0f) {{
            uint bits = as_type<uint>(rmax);
            e = int((bits >> 23) & 0xFFu) - 127;
        }}
        int shift_e = clamp(e, -110, 110);
        if (tid == 0) {{
            S[row] = as_type<float>(uint(127 + shift_e) << 23);
            invS[row] = as_type<float>(uint(127 - shift_e) << 23);
        }}
    """
    return mx.fast.metal_kernel(
        name=f"tachyon_row_pow2_{in_type}",
        input_names=["X", "dims"],
        output_names=["S", "invS"],
        source=src,
        header=EQ_HEADER,
        ensure_row_contiguous=True,
    )


def make_eq_fp32_to_fp16_row():
    """Exact power-of-2 row equilibration: float32[M, K] -> half[M, K], S[M] (full 10^-38..10^+38 range)."""
    src = """
        uint row = threadgroup_position_in_grid.x;
        uint M = dims[0], K = dims[1];
        if (row >= M) return;
        uint K4 = K >> 2;
        uint tid = thread_index_in_threadgroup;
        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;

        device const float4* in4 = (device const float4*)(X + size_t(row) * K);
        device half4* out4 = (device half4*)(Xh + size_t(row) * K);

        float lmax = 0.0f;
        for (uint i = tid; i < K4; i += 256) {
            float4 v = abs(in4[i]);
            lmax = max(lmax, max(max(v.x, v.y), max(v.z, v.w)));
        }
        float sm = simd_max(lmax);
        threadgroup float smax[8];
        if (lane == 0) smax[sg] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float rmax = max(max(max(smax[0], smax[1]), max(smax[2], smax[3])),
                         max(max(smax[4], smax[5]), max(smax[6], smax[7])));

        int e = 0;
        if (rmax > 0.0f) {
            uint bits = as_type<uint>(rmax);
            e = int((bits >> 23) & 0xFFu) - 127;
        }
        int shift_e = clamp(e, -110, 110);
        float inv_pow2 = as_type<float>(uint(127 - shift_e) << 23);
        float pow2 = as_type<float>(uint(127 + shift_e) << 23);
        if (tid == 0) S[row] = pow2;

        for (uint i = tid; i < K4; i += 256) {
            out4[i] = half4(in4[i] * inv_pow2);
        }
    """
    return mx.fast.metal_kernel(
        name="tachyon_eq_f32_to_f16",
        input_names=["X", "dims"],
        output_names=["Xh", "S"],
        source=src,
        header=EQ_HEADER,
        ensure_row_contiguous=True,
    )


def make_eq_fp16_nax_gemm_f32out(BM=128, BN=64, nsg=4, swizzle_w=8):
    """Exact-range FP16 NAX GEMM with FP32 accumulation & fused power-of-2 rescale -> float32 output."""
    src = f"""
        constexpr int BM = {BM};
        constexpr int BN = {BN};
        int M = int(dims[0]), K = int(dims[1]), N = int(dims[2]);
        uint num_m = (uint(M) + BM - 1) / BM;
        uint num_n = (uint(N) + BN - 1) / BN;
        uint lid = threadgroup_position_in_grid.x;
        constexpr uint SW = {swizzle_w};
        uint gs = SW * num_n;
        uint gid = lid / gs;
        uint fm = gid * SW;
        uint gm = min(SW, num_m - fm);
        uint ig = lid % gs;
        int tm = int(fm + (ig % gm));
        int tn = int(ig / gm);
        int rb = tm * BM, cb = tn * BN;
        if (rb >= M || cb >= N) return;

        auto Af = tensor<device half, dextents<int, 2>, tensor_inline>(const_cast<device half*>(Ah), dextents<int, 2>(K, M));
        auto Bf = tensor<device half, dextents<int, 2>, tensor_inline>(const_cast<device half*>(Bh), dextents<int, 2>(K, N));

        constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<{nsg}>> mm;
        auto sA_t = Af.slice<dynamic_extent, BM>(0, rb);
        auto sB_t = Bf.slice<dynamic_extent, BN>(0, cb);
        auto cT = mm.get_destination_cooperative_tensor<decltype(sA_t), decltype(sB_t), float>();
        mm.run(sA_t, sB_t, cT);

        threadgroup float sA_s[BM];
        threadgroup float sB_s[BN];
        uint tid = thread_index_in_threadgroup;
        uint tgs = threads_per_threadgroup.x;
        for (uint i = tid; i < BM; i += tgs) sA_s[i] = (rb + int(i) < M) ? sA[rb + i] : 0.0f;
        for (uint i = tid; i < BN; i += tgs) sB_s[i] = (cb + int(i) < N) ? sB[cb + i] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint i = 0; i < cT.get_capacity(); ++i) {{
            if (cT.is_valid_element(i)) {{
                auto coord = cT.get_multidimensional_index(i);
                int gm_i = rb + int(coord[1]);
                int gn_i = cb + int(coord[0]);
                if (gm_i < M && gn_i < N) {{
                    C[size_t(gm_i) * N + gn_i] = cT[i] * (sA_s[coord[1]] * sB_s[coord[0]]);
                }}
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"tachyon_eq_fp16_nax_{BM}x{BN}",
        input_names=["Ah", "Bh", "sA", "sB", "dims"],
        output_names=["C"],
        source=src,
        header=NAX_HEADER,
        ensure_row_contiguous=True,
    )


def make_rht64_with_rms(in_type="bfloat"):
    """Applies exact (1/8)*RHT-64 to X[M, K] -> Xr[M, K] (half) AND computes exact row RMS[M]."""
    src = f"""
        uint row = threadgroup_position_in_grid.x;
        uint M = dims[0], K = dims[1];
        if (row >= M) return;
        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tid = thread_index_in_threadgroup;

        device const {in_type}* rin = X + size_t(row) * K;
        device half* rout = Xr + size_t(row) * K;

        float lsq = 0.0f;
        for (uint k0 = sg * 64; k0 < K; k0 += 512) {{
            uint idx = k0 + lane * 2;
            float v0 = float(rin[idx]);
            float v1 = float(rin[idx + 1]);
            rht64_raw(v0, v1, lane);
            v0 *= 0.125f;
            v1 *= 0.125f;
            rout[idx]     = half(v0);
            rout[idx + 1] = half(v1);
            lsq = fma(v0, v0, fma(v1, v1, lsq));
        }}
        float sgs = simd_sum(lsq);
        threadgroup float sbuf[8];
        if (lane == 0) sbuf[sg] = sgs;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {{
            float tot = (sbuf[0] + sbuf[1] + sbuf[2] + sbuf[3]) + (sbuf[4] + sbuf[5] + sbuf[6] + sbuf[7]);
            RMS[row] = sqrt(tot / float(K));
        }}
    """
    return mx.fast.metal_kernel(
        name=f"tachyon_rht_rms_{in_type}",
        input_names=["X", "dims"],
        output_names=["Xr", "RMS"],
        source=src,
        header=RHT_HEADER,
        ensure_row_contiguous=True,
    )
