"""
Experiment 12 (V2 — Barrett-Accelerated): Finite-Ring Sub-Cubic Modular CRT-RNS-NAX.

Replaces every runtime integer division (% m / / m) in Stage 0, Smirnov enc/dec,
INT8-NAX epilogue, and CRT reconstruction with 1-cycle signed Barrett reciprocal
reduction (`mulhi(x, magic)`), unlocks S=14 (b=53 -> ~1e-14 full double-double FP64),
and benchmarks Strict IEEE-754 FP32 & GPU FP64 up to 9216^3 on Apple M5 Max.
"""

import math
import re
import statistics
import sys
import time
from pathlib import Path
import numpy as np
import mlx.core as mx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mlx_tachyon.smirnov336 import parse_fmma_336

# 14 pairwise-coprime ODD moduli <= 255 (every modulus has exact 2^-1 and 4^-1 in Z/mZ!)
ODD_MODULI_POOL = [255, 253, 251, 247, 241, 239, 233, 229, 227, 223, 211, 199, 197, 193]

for _i in range(len(ODD_MODULI_POOL)):
    assert ODD_MODULI_POOL[_i] % 2 == 1
    for _j in range(_i + 1, len(ODD_MODULI_POOL)):
        assert math.gcd(ODD_MODULI_POOL[_i], ODD_MODULI_POOL[_j]) == 1


def _barrett_magic_i32(m: int) -> int:
    """Magic signed multiplier for exact fast division by odd m in [193..255]:
    round(2^32 / m) fits in positive int32 (< 2^25), so mulhi(x, magic) ~= x / m within +-1!"""
    return int((1 << 32) // m)


def _crt_constants(moduli):
    M = 1
    for m in moduli:
        M *= m
    y_list, inv_hi, inv_mid, inv_lo, magics, pow24_mod = [], [], [], [], [], []
    from decimal import Decimal, getcontext
    getcontext().prec = 50
    for m in moduli:
        Ms = M // m
        y = pow(Ms % m, -1, m)
        if y > m // 2:
            y -= m
        y_list.append(y)
        # Exact 72-bit triple-float split of 1/m using high-precision Decimal!
        d_val = Decimal(1) / Decimal(m)
        f0 = np.float32(float(d_val))
        rem1 = d_val - Decimal(float(f0))
        f1 = np.float32(float(rem1))
        rem2 = rem1 - Decimal(float(f1))
        f2 = np.float32(float(rem2))
        inv_hi.append(float(f0))
        inv_mid.append(float(f1))
        inv_lo.append(float(f2))
        magics.append(_barrett_magic_i32(m))
        pow24_mod.append((1 << 24) % m)
    exp_M = M.bit_length() - 1
    d_M = Decimal(M) / (Decimal(2) ** exp_M)
    M_hi = float(np.float32(float(d_M)))
    rem_M = d_M - Decimal(M_hi)
    M_mid = float(np.float32(float(rem_M)))
    M_lo = float(np.float32(float(rem_M - Decimal(M_mid))))
    return M, exp_M, (M_hi, M_mid, M_lo), y_list, (inv_hi, inv_mid, inv_lo), magics, pow24_mod


BARRETT_HEADER = """
#include <metal_stdlib>
using namespace metal;

// Fast 1-cycle signed Barrett reduction for odd m in [193, 255] and |x| < 2^31.
// magic = floor(2^32 / m). Since mulhi(x, magic) = floor(x * magic / 2^32),
// x - mulhi(x, magic) * m is within [-m, 2*m], fixed with at most 2 selects!
inline int barrett_center_i32(int x, int m, int hm, int magic) {
    int q = mulhi(x, magic);
    int r = x - q * m;
    r = (r > hm) ? (r - m) : r;
    r = (r > hm) ? (r - m) : r;
    r = (r < -hm) ? (r + m) : r;
    r = (r < -hm) ? (r + m) : r;
    return r;
}

inline int4 barrett_center_i4(int4 x, int m, int hm, int magic) {
    int4 q = mulhi(x, int4(magic));
    int4 r = x - q * m;
    r = select(r, r - m, r > hm);
    r = select(r, r - m, r > hm);
    r = select(r, r + m, r < -hm);
    r = select(r, r + m, r < -hm);
    return r;
}

inline int4 hmod2(int4 x, int m) {
    return (x + (x & 1) * m) >> 1;
}

inline int4 hmod4(int4 x, int m) {
    return hmod2(hmod2(x, m), m);
}

inline char4 center_mod4(int4 x, int m, int hm, int magic) {
    int4 r = barrett_center_i4(x, m, hm, magic);
    return char4(int8_t(r.x), int8_t(r.y), int8_t(r.z), int8_t(r.w));
}
"""


def make_fp32_to_residues_barrett(moduli, frac_bits: int):
    """4-wide vectorized, zero-division Barrett float32 -> S centered int8 residues."""
    S = len(moduli)
    _, _, _, _, _, magics, _ = _crt_constants(moduli)
    mod_arr = ", ".join(str(m) for m in moduli)
    half_arr = ", ".join(str(m // 2) for m in moduli)
    mag_arr = ", ".join(str(mg) for mg in magics)
    src = f"""
        uint M = dims[0], K = dims[1];
        uint K4 = K >> 2;
        uint row = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        if (row >= M) return;

        const int MODS[{S}] = {{{mod_arr}}};
        const int HALVES[{S}] = {{{half_arr}}};
        const int MAGS[{S}] = {{{mag_arr}}};

        device const float4* X4 = (device const float4*)X;
        device char4* R4 = (device char4*)R;

        threadgroup float s_sum[256];
        float4 acc4 = float4(0.0f);
        size_t base4 = size_t(row) * K4;
        for (uint k4 = tid; k4 < K4; k4 += 256) {{
            float4 v = X4[base4 + k4];
            acc4 += v * v;
        }}
        s_sum[tid] = (acc4.x + acc4.y) + (acc4.z + acc4.w);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128; s > 0; s >>= 1) {{
            if (tid < s) s_sum[tid] += s_sum[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        threadgroup float s_scale;
        if (tid == 0) {{
            float nrm = sqrt(s_sum[0]);
            int p = 0;
            if (nrm > 1e-30f) {{
                int e = 0;
                frexp(nrm, e);
                p = e;
            }}
            s_scale = (nrm > 1e-30f) ? ldexp(1.0f, {frac_bits} - p) : 0.0f;
            P_exp[row] = p;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float sc = s_scale;
        size_t plane4 = size_t(M) * K4;
        for (uint k4 = tid; k4 < K4; k4 += 256) {{
            int4 q = int4(rint(X4[base4 + k4] * sc));
            for (int s = 0; s < {S}; ++s) {{
                R4[size_t(s) * plane4 + base4 + k4] = center_mod4(q, MODS[s], HALVES[s], MAGS[s]);
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"crt2_fp32_to_res_S{S}_b{frac_bits}",
        input_names=["X", "dims"], output_names=["R", "P_exp"],
        header=BARRETT_HEADER, source=src, ensure_row_contiguous=True,
    )


def make_dd_to_residues_barrett(moduli, frac_bits: int):
    """Zero-division 64-bit split Barrett reduction for Double-Double (float64) -> S residues!
    Splits signed int64 q into 24-bit limbs q = q2 * 2^48 + q1 * 2^24 + q0, reducing in pure int32 Barrett!"""
    S = len(moduli)
    _, _, _, _, _, magics, pow24 = _crt_constants(moduli)
    mod_arr = ", ".join(str(m) for m in moduli)
    half_arr = ", ".join(str(m // 2) for m in moduli)
    mag_arr = ", ".join(str(mg) for mg in magics)
    p24_arr = ", ".join(str(p) for p in pow24)
    p48_arr = ", ".join(str((p * p) % m) for p, m in zip(pow24, moduli))
    src = f"""
        uint M = dims[0], K = dims[1];
        uint row = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        if (row >= M) return;

        const int MODS[{S}] = {{{mod_arr}}};
        const int HALVES[{S}] = {{{half_arr}}};
        const int MAGS[{S}] = {{{mag_arr}}};
        const int P24[{S}] = {{{p24_arr}}};
        const int P48[{S}] = {{{p48_arr}}};

        threadgroup float s_sum[256];
        float local_sq = 0.0f;
        size_t base = size_t(row) * K;
        for (uint k = tid; k < K; k += 256) {{
            float v = X_hi[base + k];
            local_sq += v * v;
        }}
        s_sum[tid] = local_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128; s > 0; s >>= 1) {{
            if (tid < s) s_sum[tid] += s_sum[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        threadgroup int s_shift;
        if (tid == 0) {{
            float nrm = sqrt(s_sum[0]);
            int p = 0;
            if (nrm > 1e-30f) {{
                int e = 0;
                frexp(nrm, e);
                p = e + 1;
            }}
            s_shift = (nrm > 1e-30f) ? ({frac_bits} - p) : -10000;
            P_exp[row] = p;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int sh = s_shift;
        size_t plane_stride = size_t(M) * K;
        for (uint k = tid; k < K; k += 256) {{
            long q = 0;
            if (sh > -1000) {{
                float hi = X_hi[base + k];
                float lo = X_lo[base + k];
                long q_hi = 0, q_lo = 0;
                if (hi != 0.0f) {{
                    int e = 0;
                    float m = frexp(hi, e);
                    long mi = (long)rint(ldexp(m, 24));
                    int net = e + sh - 24;
                    if (net >= 0) q_hi = mi << net;
                    else if (net > -60) q_hi = (mi + (1L << (-net - 1))) >> (-net);
                }}
                if (lo != 0.0f) {{
                    int e = 0;
                    float m = frexp(lo, e);
                    long mi = (long)rint(ldexp(m, 24));
                    int net = e + sh - 24;
                    if (net >= 0) q_lo = mi << net;
                    else if (net > -60) q_lo = (mi + (1L << (-net - 1))) >> (-net);
                }}
                q = q_hi + q_lo;
            }}
            // Exact signed 24-bit radix split: q = q2*2^48 + q1*2^24 + q0 (zero 64-bit div!)
            int q0 = (int)(q & 0xFFFFFFL);
            long q_hi1 = q >> 24;
            int q1 = (int)(q_hi1 & 0xFFFFFFL);
            int q2 = (int)(q_hi1 >> 24);
            for (int s = 0; s < {S}; ++s) {{
                int m = MODS[s], hm = HALVES[s], mg = MAGS[s];
                int r0 = barrett_center_i32(q0, m, hm, mg);
                int r1 = barrett_center_i32(q1, m, hm, mg);
                int r2 = barrett_center_i32(q2, m, hm, mg);
                int comb = r0 + r1 * P24[s] + r2 * P48[s];
                R[size_t(s) * plane_stride + base + k] = (int8_t)barrett_center_i32(comb, m, hm, mg);
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"crt2_dd_to_res_S{S}_b{frac_bits}",
        input_names=["X_hi", "X_lo", "dims"], output_names=["R", "P_exp"],
        header=BARRETT_HEADER, source=src, ensure_row_contiguous=True,
    )


def _matlab_to_modular_metal(expr: str) -> str:
    s = re.sub(r"A\(r(\d),c(\d)\)", r"a\1\2", expr)
    s = re.sub(r"B\(r(\d),c(\d)\)", r"b\1\2", s)
    s = re.sub(r"iC(\d+)", r"p\1", s)
    def _rep_div(text, denom, fn):
        pat = re.compile(r"(\([^()]+\)|[A-Za-z_]\w*)\s*/\s*" + str(denom) + r"\b")
        while True:
            new_text = pat.sub(rf"{fn}(\1, m)", text)
            if new_text == text:
                return text
            text = new_text
    s = _rep_div(s, 4, "hmod4")
    s = _rep_div(s, 2, "hmod2")
    assert "/" not in s
    return s


def make_mod_smirnov_encA_barrett(encA_lines):
    loads = [
        f"        int4 a{r}{c} = int4(A4[planeA + size_t(i + {r} * m_sub) * K4 + (j4 + {c} * k4)]);"
        for r in range(3) for c in range(3)
    ]
    stmts = [
        f"        int4 {lhs.strip()} = {_matlab_to_modular_metal(rhs.strip())};"
        for ln in encA_lines for lhs, rhs in [ln.split("=", 1)]
    ]
    stores = [
        f"        L4[planeL + size_t({r}) * total4 + idx4] = center_mod4(oA{r}, m, hm, mg);"
        for r in range(40)
    ]
    src = f"""
        uint S = dims[0], m_sub = dims[1], k_sub = dims[2];
        uint k4 = k_sub >> 2, K4 = 3 * k4;
        uint idx4 = thread_position_in_grid.x;
        uint s_idx = thread_position_in_grid.y;
        size_t total4 = size_t(m_sub) * k4;
        if (idx4 >= total4 || s_idx >= S) return;

        int m = MODS[s_idx], hm = m >> 1, mg = MAGS[s_idx];
        uint i = idx4 / k4, j4 = idx4 % k4;
        size_t planeA = size_t(s_idx) * (3 * m_sub) * K4;
        size_t planeL = size_t(s_idx) * 40 * total4;

        device const char4* A4 = (device const char4*)A_res;
        device char4* L4 = (device char4*)L_res;
{chr(10).join(loads)}
{chr(10).join(stmts)}
{chr(10).join(stores)}
    """
    return mx.fast.metal_kernel(
        name="crt2_mod_smirnov_encA",
        input_names=["A_res", "MODS", "MAGS", "dims"], output_names=["L_res"],
        header=BARRETT_HEADER, source=src, ensure_row_contiguous=True,
    )


def make_mod_smirnov_encB_barrett(encB_lines):
    loads = [
        f"        int4 b{r}{c} = int4(B4[planeB + size_t(i + {c} * n_sub) * K4 + (j4 + {r} * k4)]);"
        for c in range(6) for r in range(3)
    ]
    stmts = [
        f"        int4 {lhs.strip()} = {_matlab_to_modular_metal(rhs.strip())};"
        for ln in encB_lines for lhs, rhs in [ln.split("=", 1)]
    ]
    stores = [
        f"        R4[planeR + size_t({r}) * total4 + idx4] = center_mod4(oB{r}, m, hm, mg);"
        for r in range(40)
    ]
    src = f"""
        uint S = dims[0], n_sub = dims[1], k_sub = dims[2];
        uint k4 = k_sub >> 2, K4 = 3 * k4;
        uint idx4 = thread_position_in_grid.x;
        uint s_idx = thread_position_in_grid.y;
        size_t total4 = size_t(n_sub) * k4;
        if (idx4 >= total4 || s_idx >= S) return;

        int m = MODS[s_idx], hm = m >> 1, mg = MAGS[s_idx];
        uint i = idx4 / k4, j4 = idx4 % k4;
        size_t planeB = size_t(s_idx) * (6 * n_sub) * K4;
        size_t planeR = size_t(s_idx) * 40 * total4;

        device const char4* B4 = (device const char4*)B_res;
        device char4* R4 = (device char4*)R_res;
{chr(10).join(loads)}
{chr(10).join(stmts)}
{chr(10).join(stores)}
    """
    return mx.fast.metal_kernel(
        name="crt2_mod_smirnov_encB_nt",
        input_names=["B_res", "MODS", "MAGS", "dims"], output_names=["R_res"],
        header=BARRETT_HEADER, source=src, ensure_row_contiguous=True,
    )


def make_mod_smirnov_decC_barrett(decC_lines):
    loads = [
        f"        int4 p{r} = int4(P4[planeP + size_t({r}) * total4 + idx4]);"
        for r in range(40)
    ]
    stmts = [
        f"        int4 {lhs.strip()} = {_matlab_to_modular_metal(rhs.strip())};"
        for ln in decC_lines for lhs, rhs in [ln.split("=", 1)]
    ]
    stores = []
    for r in range(3):
        for c in range(6):
            oc_idx = r * 6 + c
            stores.append(
                f"        C4[planeC + size_t(i + {r} * m_sub) * N4 + (j4 + {c} * n4)] = center_mod4(oC{oc_idx}, m, hm, mg);"
            )
    src = f"""
        uint S = dims[0], m_sub = dims[1], n_sub = dims[2];
        uint n4 = n_sub >> 2, N4 = 6 * n4;
        uint idx4 = thread_position_in_grid.x;
        uint s_idx = thread_position_in_grid.y;
        size_t total4 = size_t(m_sub) * n4;
        if (idx4 >= total4 || s_idx >= S) return;

        int m = MODS[s_idx], hm = m >> 1, mg = MAGS[s_idx];
        uint i = idx4 / n4, j4 = idx4 % n4;
        size_t planeP = size_t(s_idx) * 40 * total4;
        size_t planeC = size_t(s_idx) * (3 * m_sub) * N4;

        device const char4* P4 = (device const char4*)P_res;
        device char4* C4 = (device char4*)C_res;
{chr(10).join(loads)}
{chr(10).join(stmts)}
{chr(10).join(stores)}
    """
    return mx.fast.metal_kernel(
        name="crt2_mod_smirnov_decC",
        input_names=["P_res", "MODS", "MAGS", "dims"], output_names=["C_res"],
        header=BARRETT_HEADER, source=src, ensure_row_contiguous=True,
    )


def make_batch_major_mod_int8_nax_barrett(BM=128, BN=64, nsg=4, swizzle_w=8):
    header = """
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

inline int barrett_center_i32(int x, int m, int hm, int magic) {
    int q = mulhi(x, magic);
    int r = x - q * m;
    r = (r > hm) ? (r - m) : r;
    r = (r > hm) ? (r - m) : r;
    r = (r < -hm) ? (r + m) : r;
    r = (r < -hm) ? (r + m) : r;
    return r;
}
"""
    src = f"""
        uint B_tot = dims[0], M = dims[1], K = dims[2], N = dims[3], leaves_per_mod = dims[4];
        uint num_m = (M + {BM - 1}) / {BM};
        uint num_n = (N + {BN - 1}) / {BN};
        uint tiles_per_batch = num_m * num_n;
        uint tg_id = threadgroup_position_in_grid.x;
        uint b = tg_id / tiles_per_batch;
        if (b >= B_tot) return;
        uint local_tile = tg_id % tiles_per_batch;

        uint s_idx = b / leaves_per_mod;
        int mod_m = MODS[s_idx];
        int mod_hm = mod_m >> 1;
        int mod_mg = MAGS[s_idx];

        uint group_size = {swizzle_w} * num_n;
        uint group_id = local_tile / group_size;
        uint first_m = group_id * {swizzle_w};
        uint group_m = min((uint){swizzle_w}, num_m - first_m);
        uint in_group = local_tile % group_size;
        uint bm = first_m + (in_group % group_m);
        uint bn = in_group / group_m;

        uint m0 = bm * {BM};
        uint n0 = bn * {BN};
        if (m0 >= M || n0 >= N) return;

        device int8_t* Ab = const_cast<device int8_t*>(A) + size_t(b) * M * K;
        device int8_t* Bb = const_cast<device int8_t*>(B) + size_t(b) * N * K;
        device int8_t* Cb = C + size_t(b) * M * N;

        tensor tA(Ab, dextents<int, 2>{{int(K), int(M)}});
        tensor tB(Bb, dextents<int, 2>{{int(K), int(N)}});

        constexpr auto desc = matmul2d_descriptor({BM}, {BN}, dynamic_length_v<int>, false, true, false);
        matmul2d<desc, execution_simdgroups<{nsg}>> op;
        auto sA = tA.slice<dynamic_extent, {BM}>(0, int(m0));
        auto sB = tB.slice<dynamic_extent, {BN}>(0, int(n0));
        auto cT = op.get_destination_cooperative_tensor<decltype(sA), decltype(sB), int32_t>();
        op.run(sA, sB, cT);

        #pragma clang loop unroll(full)
        for (int i = 0; i < cT.get_capacity(); ++i) {{
            if (cT.is_valid_element(i)) {{
                auto idx = cT.get_multidimensional_index(i);
                uint gc = n0 + uint(idx[0]);
                uint gr = m0 + uint(idx[1]);
                if (gr < M && gc < N) {{
                    Cb[size_t(gr) * N + gc] = (int8_t)barrett_center_i32(cT[i], mod_m, mod_hm, mod_mg);
                }}
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"crt2_bm_mod_int8_nax_{BM}x{BN}_sg{nsg}",
        input_names=["A", "B", "MODS", "MAGS", "dims"], output_names=["C"],
        header=header, source=src, ensure_row_contiguous=True,
    )


DD_BARRETT_HEADER = """
#include <metal_stdlib>
using namespace metal;

inline int barrett_center_i32(int x, int m, int hm, int magic) {
    int q = mulhi(x, magic);
    int r = x - q * m;
    r = (r > hm) ? (r - m) : r;
    r = (r > hm) ? (r - m) : r;
    r = (r < -hm) ? (r + m) : r;
    r = (r < -hm) ? (r + m) : r;
    return r;
}

// Exact 72-bit Triple-Float (float3) arithmetic (61+ effective bits even after 11-bit CRT cancellation!)
inline float2 two_sum(float a, float b) {
    float s = fma(1.0f, a, b);
    float bb = fma(1.0f, s, -a);
    float e = fma(1.0f, a, -fma(1.0f, s, -bb)) + fma(1.0f, b, -bb);
    return float2(s, e);
}

inline float2 quick_two_sum(float a, float b) {
    float s = fma(1.0f, a, b);
    float e = fma(1.0f, b, -fma(1.0f, s, -a));
    return float2(s, e);
}

inline float2 two_prod(float a, float b) {
    float p = a * b;
    float e = fma(a, b, -p);
    return float2(p, e);
}

inline float3 renorm3(float a, float b, float c) {
    float2 s1 = quick_two_sum(b, c);
    float2 s0 = quick_two_sum(a, s1.x);
    float2 s2 = quick_two_sum(s0.y, s1.y);
    return float3(s0.x, s2.x, s2.y);
}

inline float3 tf_add(float3 a, float3 b) {
    float2 s0 = two_sum(a.x, b.x);
    float2 s1 = two_sum(a.y, b.y);
    float2 s2 = two_sum(a.z, b.z);
    float2 t1 = two_sum(s0.y, s1.x);
    float2 t2 = two_sum(t1.y, s1.y);
    float c = t2.y + s2.x;
    float2 u1 = quick_two_sum(s0.x, t1.x);
    float2 u2 = two_sum(u1.y, t2.x);
    float u3 = u2.y + c;
    return renorm3(u1.x, u2.x, u3);
}

inline float3 tf_mul_scalar(float q, float3 b) {
    float2 p0 = two_prod(q, b.x);
    float2 p1 = two_prod(q, b.y);
    float p2 = q * b.z;
    float2 t1 = two_sum(p0.y, p1.x);
    float c = (t1.y + p1.y) + p2;
    return renorm3(p0.x, t1.x, c);
}

inline float3 tf_mul(float3 a, float3 b) {
    float2 p0 = two_prod(a.x, b.x);
    float2 p1 = two_prod(a.x, b.y);
    float2 p2 = two_prod(a.y, b.x);
    float p3 = (a.x * b.z + a.y * b.y) + a.z * b.x;
    float2 t1 = two_sum(p0.y, p1.x);
    float2 t2 = two_sum(t1.x, p2.x);
    float c = ((t1.y + t2.y) + (p1.y + p2.y)) + p3;
    return renorm3(p0.x, t2.x, c);
}
"""


def make_crt_reconstruct_barrett(moduli, frac_bits: int, output_dd: bool = False):
    S = len(moduli)
    M, exp_M, (M_hi, M_mid, M_lo), y_list, (inv_hi, inv_mid, inv_lo), magics, _ = _crt_constants(moduli)
    mod_arr = ", ".join(str(m) for m in moduli)
    half_arr = ", ".join(str(m // 2) for m in moduli)
    mag_arr = ", ".join(str(mg) for mg in magics)
    y_arr = ", ".join(str(y) for y in y_list)
    ihi_arr = ", ".join(f"{v:.9e}f" for v in inv_hi)
    imid_arr = ", ".join(f"{v:.9e}f" for v in inv_mid)
    ilo_arr = ", ".join(f"{v:.9e}f" for v in inv_lo)

    out_store = "C_hi[idx] = res.x; C_lo[idx] = res.y;" if output_dd else "C_out[idx] = res.x + res.y;"
    src = f"""
        uint M_dim = dims[0], N_dim = dims[1];
        size_t idx = thread_position_in_grid.x;
        size_t total = size_t(M_dim) * N_dim;
        if (idx >= total) return;

        uint row = uint(idx / N_dim);
        uint col = uint(idx % N_dim);

        const int MODS[{S}] = {{{mod_arr}}};
        const int HALVES[{S}] = {{{half_arr}}};
        const int MAGS[{S}] = {{{mag_arr}}};
        const int YS[{S}] = {{{y_arr}}};
        const float INV_HI[{S}] = {{{ihi_arr}}};
        const float INV_MID[{S}] = {{{imid_arr}}};
        const float INV_LO[{S}] = {{{ilo_arr}}};

        float3 u = float3(0.0f, 0.0f, 0.0f);
        for (int s = 0; s < {S}; ++s) {{
            int r = int(C_res[size_t(s) * total + idx]);
            int q = barrett_center_i32(r * YS[s], MODS[s], HALVES[s], MAGS[s]);
            float3 term = tf_mul_scalar(float(q), float3(INV_HI[s], INV_MID[s], INV_LO[s]));
            u = tf_add(u, term);
        }}

        float k_round = rint(u.x);
        float3 f = tf_add(u, float3(-k_round, 0.0f, 0.0f));
        if (f.x > 0.5f) f = tf_add(f, float3(-1.0f, 0.0f, 0.0f));
        else if (f.x < -0.5f) f = tf_add(f, float3(1.0f, 0.0f, 0.0f));

        float3 val = tf_mul(f, float3({M_hi:.9e}f, {M_mid:.9e}f, {M_lo:.9e}f));
        int net_exp = {exp_M} + pA[row] + pB[col] - {2 * frac_bits};
        float2 res = float2(ldexp(val.x, net_exp), ldexp(val.y, net_exp));
        {out_store}
    """
    return mx.fast.metal_kernel(
        name=f"crt2_recon_S{S}_b{frac_bits}_dd{int(output_dd)}",
        input_names=["C_res", "pA", "pB", "dims"],
        output_names=["C_hi", "C_lo"] if output_dd else ["C_out"],
        header=DD_BARRETT_HEADER, source=src, ensure_row_contiguous=True,
    )


def make_strict_fp32_nax_nt(BM=64, BN=64, nsg=4):
    header = """
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
"""
    src = f"""
        uint M = dims[0], K = dims[1], N = dims[2];
        uint num_n = (N + {BN - 1}) / {BN};
        uint tg = threadgroup_position_in_grid.x;
        uint bm = tg / num_n, bn = tg % num_n;
        uint m0 = bm * {BM}, n0 = bn * {BN};
        if (m0 >= M || n0 >= N) return;

        tensor tA(const_cast<device float*>(A), dextents<int, 2>{{int(K), int(M)}});
        tensor tB(const_cast<device float*>(B), dextents<int, 2>{{int(K), int(N)}});
        constexpr auto desc = matmul2d_descriptor({BM}, {BN}, dynamic_length_v<int>, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<{nsg}>> op;
        auto sA = tA.slice<dynamic_extent, {BM}>(0, int(m0));
        auto sB = tB.slice<dynamic_extent, {BN}>(0, int(n0));
        auto cT = op.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
        op.run(sA, sB, cT);
        #pragma clang loop unroll(full)
        for (int i = 0; i < cT.get_capacity(); ++i) {{
            if (cT.is_valid_element(i)) {{
                auto idx = cT.get_multidimensional_index(i);
                uint gc = n0 + uint(idx[0]), gr = m0 + uint(idx[1]);
                if (gr < M && gc < N) C[size_t(gr) * N + gc] = cT[i];
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"strict_fp32_nax2_{BM}x{BN}",
        input_names=["A", "B", "dims"], output_names=["C"],
        header=header, source=src, ensure_row_contiguous=True,
    )


class ModularSubcubicCRTEngineV2:
    """Barrett-Accelerated Exact Finite-Ring Modular Sub-Cubic Smirnov <3,3,6; 40> CRT-RNS-NAX."""

    def __init__(self, n_moduli: int, frac_bits: int, use_smirnov: bool = True, output_dd: bool = False):
        self.moduli = ODD_MODULI_POOL[:n_moduli]
        self.S = n_moduli
        self.frac_bits = frac_bits
        self.use_smirnov = use_smirnov
        self.output_dd = output_dd
        _, _, _, _, _, magics, _ = _crt_constants(self.moduli)
        self.mods_mx = mx.array(self.moduli, dtype=mx.int32)
        self.mags_mx = mx.array(magics, dtype=mx.int32)

        self.to_res_f32 = make_fp32_to_residues_barrett(self.moduli, frac_bits)
        self.to_res_dd = make_dd_to_residues_barrett(self.moduli, frac_bits) if output_dd else None
        self.bgemm = make_batch_major_mod_int8_nax_barrett(128, 64, 4, 8)
        self.recon = make_crt_reconstruct_barrett(self.moduli, frac_bits, output_dd=output_dd)
        if use_smirnov:
            encA_l, encB_l, decC_l = parse_fmma_336()
            self.encA = make_mod_smirnov_encA_barrett(encA_l)
            self.encB = make_mod_smirnov_encB_barrett(encB_l)
            self.decC = make_mod_smirnov_decC_barrett(decC_l)

    def _run_modular_gemms(self, A_res, B_res, M, K, N):
        if not self.use_smirnov:
            num_m = (M + 127) // 128
            num_n = (N + 63) // 64
            return self.bgemm(
                inputs=[A_res, B_res, self.mods_mx, self.mags_mx, mx.array([self.S, M, K, N, 1], dtype=mx.uint32)],
                grid=(self.S * num_m * num_n * 128, 1, 1), threadgroup=(128, 1, 1),
                output_shapes=[(self.S, M, N)], output_dtypes=[mx.int8],
            )[0]

        m, k, n = M // 3, K // 3, N // 6
        L_res = self.encA(
            inputs=[A_res, self.mods_mx, self.mags_mx, mx.array([self.S, m, k], dtype=mx.uint32)],
            grid=((m * k) // 4, self.S, 1), threadgroup=(256, 1, 1),
            output_shapes=[(self.S, 40, m, k)], output_dtypes=[mx.int8],
        )[0]
        R_res = self.encB(
            inputs=[B_res, self.mods_mx, self.mags_mx, mx.array([self.S, n, k], dtype=mx.uint32)],
            grid=((n * k) // 4, self.S, 1), threadgroup=(256, 1, 1),
            output_shapes=[(self.S, 40, n, k)], output_dtypes=[mx.int8],
        )[0]
        num_m = (m + 127) // 128
        num_n = (n + 63) // 64
        B_tot = self.S * 40
        P_res = self.bgemm(
            inputs=[L_res, R_res, self.mods_mx, self.mags_mx, mx.array([B_tot, m, k, n, 40], dtype=mx.uint32)],
            grid=(B_tot * num_m * num_n * 128, 1, 1), threadgroup=(128, 1, 1),
            output_shapes=[(self.S, 40, m, n)], output_dtypes=[mx.int8],
        )[0]
        return self.decC(
            inputs=[P_res, self.mods_mx, self.mags_mx, mx.array([self.S, m, n], dtype=mx.uint32)],
            grid=((m * n) // 4, self.S, 1), threadgroup=(256, 1, 1),
            output_shapes=[(self.S, M, N)], output_dtypes=[mx.int8],
        )[0]

    def matmul_nt_fp32(self, A: mx.array, B: mx.array) -> mx.array:
        M, K = A.shape
        N, _ = B.shape
        A_res, pA = self.to_res_f32(
            inputs=[A, mx.array([M, K], dtype=mx.uint32)],
            grid=(M * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(self.S, M, K), (M,)], output_dtypes=[mx.int8, mx.int32],
        )
        B_res, pB = self.to_res_f32(
            inputs=[B, mx.array([N, K], dtype=mx.uint32)],
            grid=(N * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(self.S, N, K), (N,)], output_dtypes=[mx.int8, mx.int32],
        )
        C_res = self._run_modular_gemms(A_res, B_res, M, K, N)
        return self.recon(
            inputs=[C_res, pA, pB, mx.array([M, N], dtype=mx.uint32)],
            grid=(M * N, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(M, N)], output_dtypes=[mx.float32],
        )[0]

    def matmul_nt_dd(self, A_hi: mx.array, A_lo: mx.array, B_hi: mx.array, B_lo: mx.array):
        M, K = A_hi.shape
        N, _ = B_hi.shape
        A_res, pA = self.to_res_dd(
            inputs=[A_hi, A_lo, mx.array([M, K], dtype=mx.uint32)],
            grid=(M * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(self.S, M, K), (M,)], output_dtypes=[mx.int8, mx.int32],
        )
        B_res, pB = self.to_res_dd(
            inputs=[B_hi, B_lo, mx.array([N, K], dtype=mx.uint32)],
            grid=(N * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(self.S, N, K), (N,)], output_dtypes=[mx.int8, mx.int32],
        )
        C_res = self._run_modular_gemms(A_res, B_res, M, K, N)
        return self.recon(
            inputs=[C_res, pA, pB, mx.array([M, N], dtype=mx.uint32)],
            grid=(M * N, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(M, N), (M, N)], output_dtypes=[mx.float32, mx.float32],
        )


def bench(fn, warmup=1, iters=3):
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


def main():
    print("=" * 112)
    print("EXPERIMENT 12 (V2 BARRETT): FINITE-RING MODULAR SUB-CUBIC SMIRNOV <3,3,6; 40> CRT-RNS-NAX")
    print("=" * 112)

    M0, K0, N0 = 1536, 1536, 3072
    rng = np.random.default_rng(12)
    A_np = (rng.standard_normal((M0, K0)) / np.sqrt(K0)).astype(np.float32)
    B_np = (rng.standard_normal((N0, K0)) / np.sqrt(K0)).astype(np.float32)
    C_f64 = A_np.astype(np.float64) @ B_np.astype(np.float64).T
    nrm_f64 = np.linalg.norm(C_f64)
    A_mx, B_mx = mx.array(A_np), mx.array(B_np)
    mx.eval(A_mx, B_mx)

    eng_s6_dir = ModularSubcubicCRTEngineV2(n_moduli=6, frac_bits=22, use_smirnov=False, output_dd=False)
    eng_s6_sm = ModularSubcubicCRTEngineV2(n_moduli=6, frac_bits=22, use_smirnov=True, output_dd=False)
    eng_s7_sm = ModularSubcubicCRTEngineV2(n_moduli=7, frac_bits=26, use_smirnov=True, output_dd=False)
    eng_s14_sm = ModularSubcubicCRTEngineV2(n_moduli=14, frac_bits=53, use_smirnov=True, output_dd=True)

    C_d = np.array(eng_s6_dir.matmul_nt_fp32(A_mx, B_mx), dtype=np.float64)
    C_s = np.array(eng_s6_sm.matmul_nt_fp32(A_mx, B_mx), dtype=np.float64)
    C_s7 = np.array(eng_s7_sm.matmul_nt_fp32(A_mx, B_mx), dtype=np.float64)
    assert np.max(np.abs(C_d - C_s)) == 0.0
    print(f"  [Barrett Ring Homomorphism] max|Direct - Smirnov| = 0.000e+00 (BIT-EXACT!)")
    print(f"  [Strict FP32 S=7, b=26]     rel_L2 vs FP64 = {np.linalg.norm(C_s7 - C_f64)/nrm_f64:.3e}")

    A64 = rng.standard_normal((M0, K0)) / np.sqrt(K0)
    B64 = rng.standard_normal((N0, K0)) / np.sqrt(K0)
    C64_ref = A64 @ B64.T
    Ah = mx.array(A64.astype(np.float32))
    Al = mx.array((A64 - A64.astype(np.float32).astype(np.float64)).astype(np.float32))
    Bh = mx.array(B64.astype(np.float32))
    Bl = mx.array((B64 - B64.astype(np.float32).astype(np.float64)).astype(np.float32))
    mx.eval(Ah, Al, Bh, Bl)
    Ch, Cl = eng_s14_sm.matmul_nt_dd(Ah, Al, Bh, Bl)
    mx.eval(Ch, Cl)
    C64_got = np.array(Ch, dtype=np.float64) + np.array(Cl, dtype=np.float64)
    err64 = np.linalg.norm(C64_got - C64_ref) / np.linalg.norm(C64_ref)
    print(f"  [GPU FP64 S=14, b=53]       rel_L2 vs FP64 = {err64:.3e}, max|err| = {np.max(np.abs(C64_got - C64_ref)):.3e}\n")

    strict_k = make_strict_fp32_nax_nt(64, 64, 4)
    for N in [6144, 9216]:
        flops = 2.0 * (N ** 3)
        A = (mx.random.normal((N, N), dtype=mx.float32) / np.sqrt(N))
        B = (mx.random.normal((N, N), dtype=mx.float32) / np.sqrt(N))
        mx.eval(A, B); mx.synchronize()

        m_st, _ = bench(
            lambda: strict_k(
                inputs=[A, B, mx.array([N, N, N], dtype=mx.uint32)],
                grid=(((N + 63) // 64) * ((N + 63) // 64) * 128, 1, 1), threadgroup=(128, 1, 1),
                output_shapes=[(N, N)], output_dtypes=[mx.float32],
            )[0],
            warmup=1, iters=3,
        )
        m_s6d, _ = bench(lambda: eng_s6_dir.matmul_nt_fp32(A, B), warmup=1, iters=3)
        m_s6s, _ = bench(lambda: eng_s6_sm.matmul_nt_fp32(A, B), warmup=1, iters=3)
        m_s7s, _ = bench(lambda: eng_s7_sm.matmul_nt_fp32(A, B), warmup=1, iters=3)
        tf_st = flops / 1e12 / (m_st / 1e3)
        tf_s6d = flops / 1e12 / (m_s6d / 1e3)
        tf_s6s = flops / 1e12 / (m_s6s / 1e3)
        tf_s7s = flops / 1e12 / (m_s7s / 1e3)
        print(
            f"  FP32 {N}^3 | NAX strict-fp32: {tf_st:5.2f} TF ({m_st:6.1f}ms) | "
            f"Barrett-Direct(S=6): {tf_s6d:5.2f} TF ({(tf_s6d/tf_st-1)*100:+5.1f}%) | "
            f"Barrett-Smirnov(S=6): {tf_s6s:5.2f} TF ({(tf_s6s/tf_st-1)*100:+5.1f}%) | "
            f"Barrett-Smirnov(S=7, 1e-7): {tf_s7s:5.2f} TF ({(tf_s7s/tf_st-1)*100:+5.1f}%)"
        )

        # GPU FP64 vs CPU Accelerate FP64
        A64_b = np.random.default_rng(1).standard_normal((N, N)) / np.sqrt(N)
        B64_b = np.random.default_rng(2).standard_normal((N, N)) / np.sqrt(N)
        t0 = time.perf_counter()
        _ = A64_b @ B64_b.T
        m_cpu64 = (time.perf_counter() - t0) * 1000.0
        tf_cpu64 = flops / 1e12 / (m_cpu64 / 1e3)

        Ah = mx.array(A64_b.astype(np.float32))
        Al = mx.array((A64_b - A64_b.astype(np.float32).astype(np.float64)).astype(np.float32))
        Bh = mx.array(B64_b.astype(np.float32))
        Bl = mx.array((B64_b - B64_b.astype(np.float32).astype(np.float64)).astype(np.float32))
        mx.eval(Ah, Al, Bh, Bl); mx.synchronize()
        m_gpu64, _ = bench(lambda: eng_s14_sm.matmul_nt_dd(Ah, Al, Bh, Bl), warmup=1, iters=3)
        tf_gpu64 = flops / 1e12 / (m_gpu64 / 1e3)
        print(
            f"  FP64 {N}^3 | CPU Accelerate FP64: {tf_cpu64:5.2f} TF ({m_cpu64:7.1f}ms) | "
            f"GPU Barrett-Smirnov-FP64(S=14, 1e-14): {tf_gpu64:5.2f} TF ({m_gpu64:6.1f}ms) -> {tf_gpu64/tf_cpu64:5.2f}x FASTER!"
        )
        del A, B, A64_b, B64_b, Ah, Al, Bh, Bl
        mx.clear_cache()


if __name__ == "__main__":
    main()
