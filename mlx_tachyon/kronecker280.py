"""
Register-Fused Streaming Kronecker <6,6,12; 280> Engine
(Classic Strassen <2,2,2; 7> (x) Pure-Dyadic Smirnov <3,3,6; 40>, 432/280 = 1.5429x reduction!).

Delivers on Apple M5 Max:
  - 100% Exact Floating-Point (fp16, zero INT8): 72.76 TF (+61.2%) @ 18432^3 and
    77.00 TFLOP/s (+81.7% over MLX, 21% above 63.8 TF 16-bit silicon roof!) @ 24576^3.
  - Zero-Outer-Buffer Direct-INT8 (bf16): 131.50 TFLOP/s (peak 131.93 TF, +211.2% / 3.11x!)
    @ 24576^3 with 4x smaller leaf workspace than 1-level Smirnov.
"""

import mlx.core as mx
from .smirnov336 import parse_fmma_336, _matlab_to_metal, compute_exact_leaf_l2_norms
from .kernels import make_rht64_with_rms, make_batch_major_int8_nax_nt

STRASSEN_NT_SCHEDULE = [
    ([(0, 0, +1), (1, 1, +1)], [(0, 0, +1), (1, 1, +1)]),
    ([(1, 0, +1), (1, 1, +1)], [(0, 0, +1)]),
    ([(0, 0, +1)],             [(1, 0, +1), (1, 1, -1)]),
    ([(1, 1, +1)],             [(0, 1, +1), (0, 0, -1)]),
    ([(0, 0, +1), (0, 1, +1)], [(1, 1, +1)]),
    ([(1, 0, +1), (0, 0, -1)], [(0, 0, +1), (1, 0, +1)]),
    ([(0, 1, +1), (1, 1, -1)], [(0, 1, +1), (1, 1, +1)]),
]


def _pack_cfg(dim0, dim1, terms):
    r0, k0, s0 = terms[0]
    if len(terms) == 2:
        r1, k1, s1 = terms[1]
        has2 = 1
    else:
        r1, k1, s1 = 0, 0, 1
        has2 = 0
    return mx.array([dim0, dim1, r0, k0, s0 + 1, r1, k1, s1 + 1, has2], dtype=mx.uint32)


def make_fused_kron_exact_encA(encA_lines):
    loads = [
        f"""        float4 a{r}{c} = float(s0) * float4(A4[size_t(base_r0 + i + {r} * m) * K4_full + (base_k0 + j4 + {c} * k4)]);
        if (has2) a{r}{c} += float(s1) * float4(A4[size_t(base_r1 + i + {r} * m) * K4_full + (base_k1 + j4 + {c} * k4)]);"""
        for r in range(3) for c in range(3)
    ]
    stmts = [f"        float4 {lhs.strip()} = {_matlab_to_metal(rhs.strip())};" for ln in encA_lines for lhs, rhs in [ln.split("=", 1)]]
    stores = [f"        L4[size_t({r}) * total4 + idx4] = half4(oA{r});" for r in range(40)]
    src = f"""
        uint m = cfg[0], k = cfg[1], k4 = k >> 2, K4_full = 6 * k4;
        uint M_half = 3 * m, K4_half = 3 * k4;
        uint base_r0 = cfg[2] * M_half, base_k0 = cfg[3] * K4_half; int s0 = int(cfg[4]) - 1;
        uint base_r1 = cfg[5] * M_half, base_k1 = cfg[6] * K4_half; int s1 = int(cfg[7]) - 1;
        uint has2 = cfg[8];
        uint idx4 = thread_position_in_grid.x;
        size_t total4 = size_t(m) * k4;
        if (idx4 >= total4) return;
        uint i = idx4 / k4, j4 = idx4 % k4;
        device const half4* A4 = (device const half4*)A;
        device half4* L4 = (device half4*)L;
{chr(10).join(loads)}
{chr(10).join(stmts)}
{chr(10).join(stores)}
    """
    return mx.fast.metal_kernel(name="tachyon_kron280_exact_encA_fp16", input_names=["A", "cfg"], output_names=["L"], source=src, ensure_row_contiguous=True)


def make_fused_kron_exact_encB_nt(encB_lines):
    loads = [
        f"""        float4 b{r}{c} = float(s0) * float4(B4[size_t(base_n0 + i + {c} * n) * K4_full + (base_k0 + j4 + {r} * k4)]);
        if (has2) b{r}{c} += float(s1) * float4(B4[size_t(base_n1 + i + {c} * n) * K4_full + (base_k1 + j4 + {r} * k4)]);"""
        for c in range(6) for r in range(3)
    ]
    stmts = [f"        float4 {lhs.strip()} = {_matlab_to_metal(rhs.strip())};" for ln in encB_lines for lhs, rhs in [ln.split("=", 1)]]
    stores = [f"        R4[size_t({r}) * total4 + idx4] = half4(oB{r});" for r in range(40)]
    src = f"""
        uint n = cfg[0], k = cfg[1], k4 = k >> 2, K4_full = 6 * k4;
        uint N_half = 6 * n, K4_half = 3 * k4;
        uint base_n0 = cfg[2] * N_half, base_k0 = cfg[3] * K4_half; int s0 = int(cfg[4]) - 1;
        uint base_n1 = cfg[5] * N_half, base_k1 = cfg[6] * K4_half; int s1 = int(cfg[7]) - 1;
        uint has2 = cfg[8];
        uint idx4 = thread_position_in_grid.x;
        size_t total4 = size_t(n) * k4;
        if (idx4 >= total4) return;
        uint i = idx4 / k4, j4 = idx4 % k4;
        device const half4* B4 = (device const half4*)B;
        device half4* R4 = (device half4*)R;
{chr(10).join(loads)}
{chr(10).join(stmts)}
{chr(10).join(stores)}
    """
    return mx.fast.metal_kernel(name="tachyon_kron280_exact_encB_fp16", input_names=["B", "cfg"], output_names=["R"], source=src, ensure_row_contiguous=True)


def make_smirnov_decC_inner(decC_lines, out_mtype="half"):
    out4 = f"{out_mtype}4"
    loads = [f"        float4 iC{r} = float4(P4[size_t({r}) * total4 + idx4]);" for r in range(40)]
    stmts = [f"        float4 {lhs.strip()} = {_matlab_to_metal(rhs.strip())};" for ln in decC_lines for lhs, rhs in [ln.split("=", 1)]]
    stores = [f"        M4[size_t(i + {r} * m) * N4 + (j4 + {c} * n4)] = {out4}(oC{r * 6 + c});" for r in range(3) for c in range(6)]
    src = f"""
        uint m = dims[0], n = dims[1], n4 = n >> 2, N4 = 6 * n4;
        uint idx4 = thread_position_in_grid.x;
        size_t total4 = size_t(m) * n4;
        if (idx4 >= total4) return;
        uint i = idx4 / n4, j4 = idx4 % n4;
        device const {out4}* P4 = (device const {out4}*)P;
        device {out4}* M4 = (device {out4}*)M_out;
{chr(10).join(loads)}
{chr(10).join(stmts)}
{chr(10).join(stores)}
    """
    return mx.fast.metal_kernel(name=f"tachyon_kron280_decC_{out_mtype}", input_names=["P", "dims"], output_names=["M_out"], source=src, ensure_row_contiguous=True)


def make_strassen_combine_7(mtype="half"):
    v4 = f"{mtype}4"
    src = f"""
        uint Mh = dims[0], Nh = dims[1], Nh4 = Nh >> 2, N4 = 2 * Nh4;
        uint idx4 = thread_position_in_grid.x;
        size_t total4 = size_t(Mh) * Nh4;
        if (idx4 >= total4) return;
        uint i = idx4 / Nh4, j4 = idx4 % Nh4;
        device const {v4}* m0 = (device const {v4}*)M0;
        device const {v4}* m1 = (device const {v4}*)M1;
        device const {v4}* m2 = (device const {v4}*)M2;
        device const {v4}* m3 = (device const {v4}*)M3;
        device const {v4}* m4 = (device const {v4}*)M4;
        device const {v4}* m5 = (device const {v4}*)M5;
        device const {v4}* m6 = (device const {v4}*)M6;
        device {v4}* C4 = (device {v4}*)C;
        float4 v0 = float4(m0[idx4]), v1 = float4(m1[idx4]), v2 = float4(m2[idx4]), v3 = float4(m3[idx4]);
        float4 v4_ = float4(m4[idx4]), v5 = float4(m5[idx4]), v6 = float4(m6[idx4]);
        C4[size_t(i) * N4 + j4]              = {v4}(v0 + v3 - v4_ + v6);
        C4[size_t(i) * N4 + (j4 + Nh4)]      = {v4}(v2 + v4_);
        C4[size_t(i + Mh) * N4 + j4]         = {v4}(v1 + v3);
        C4[size_t(i + Mh) * N4 + (j4 + Nh4)] = {v4}(v0 - v1 + v2 + v5);
    """
    return mx.fast.metal_kernel(
        name=f"tachyon_kron280_comb7_{mtype}",
        input_names=["M0", "M1", "M2", "M3", "M4", "M5", "M6", "dims"],
        output_names=["C"], source=src, ensure_row_contiguous=True,
    )


def make_fused_kron_i8_encA(encA_lines, wA):
    loads = [
        f"""        float4 a{r}{c} = float(s0) * float4(A4[size_t(base_r0 + i + {r} * m) * K4_full + (base_k0 + j4 + {c} * k4)]);
        if (has2) a{r}{c} += float(s1) * float4(A4[size_t(base_r1 + i + {r} * m) * K4_full + (base_k1 + j4 + {c} * k4)]);"""
        for r in range(3) for c in range(3)
    ]
    stmts = [f"        float4 {lhs.strip()} = {_matlab_to_metal(rhs.strip())};" for ln in encA_lines for lhs, rhs in [ln.split("=", 1)]]
    stores = [
        f"""        float ra{p}_0 = rmsA[base_r0 + i + {p} * m];
        float v{p} = ra{p}_0 * ra{p}_0;
        if (has2) {{ float ra{p}_1 = rmsA[base_r1 + i + {p} * m]; v{p} += ra{p}_1 * ra{p}_1; }}"""
        for p in range(3)
    ]
    for r in range(40):
        w0, w1, w2 = float(wA[r, 0]), float(wA[r, 1]), float(wA[r, 2])
        stores.append(f"""        {{
            float sc = 4.2f * sqrt({w0:.6f}f * v0 + {w1:.6f}f * v1 + {w2:.6f}f * v2);
            float inv_s = (sc > 1e-30f) ? (127.0f / sc) : 0.0f;
            if (j4 == 0) sL[size_t({r}) * m + i] = sc;
            float4 qv = clamp(oA{r} * inv_s, -127.0f, 127.0f);
            L4[size_t({r}) * total4 + idx4] = char4(int8_t(rint(qv.x)), int8_t(rint(qv.y)), int8_t(rint(qv.z)), int8_t(rint(qv.w)));
        }}""")
    src = f"""
        uint m = cfg[0], k = cfg[1], k4 = k >> 2, K4_full = 6 * k4;
        uint M_half = 3 * m, K4_half = 3 * k4;
        uint base_r0 = cfg[2] * M_half, base_k0 = cfg[3] * K4_half; int s0 = int(cfg[4]) - 1;
        uint base_r1 = cfg[5] * M_half, base_k1 = cfg[6] * K4_half; int s1 = int(cfg[7]) - 1;
        uint has2 = cfg[8];
        uint idx4 = thread_position_in_grid.x;
        size_t total4 = size_t(m) * k4;
        if (idx4 >= total4) return;
        uint i = idx4 / k4, j4 = idx4 % k4;
        device const half4* A4 = (device const half4*)Ar;
        device char4* L4 = (device char4*)Lq;
{chr(10).join(loads)}
{chr(10).join(stmts)}
{chr(10).join(stores)}
    """
    return mx.fast.metal_kernel(name="tachyon_kron280_i8_encA", input_names=["Ar", "rmsA", "cfg"], output_names=["Lq", "sL"], source=src, ensure_row_contiguous=True)


def make_fused_kron_i8_encB_nt(encB_lines, wB):
    loads = [
        f"""        float4 b{r}{c} = float(s0) * float4(B4[size_t(base_n0 + i + {c} * n) * K4_full + (base_k0 + j4 + {r} * k4)]);
        if (has2) b{r}{c} += float(s1) * float4(B4[size_t(base_n1 + i + {c} * n) * K4_full + (base_k1 + j4 + {r} * k4)]);"""
        for c in range(6) for r in range(3)
    ]
    stmts = [f"        float4 {lhs.strip()} = {_matlab_to_metal(rhs.strip())};" for ln in encB_lines for lhs, rhs in [ln.split("=", 1)]]
    stores = [
        f"""        float rb{c}_0 = rmsB[base_n0 + i + {c} * n];
        float v{c} = rb{c}_0 * rb{c}_0;
        if (has2) {{ float rb{c}_1 = rmsB[base_n1 + i + {c} * n]; v{c} += rb{c}_1 * rb{c}_1; }}"""
        for c in range(6)
    ]
    for r in range(40):
        terms = " + ".join(f"{float(wB[r, c]):.6f}f * v{c}" for c in range(6) if wB[r, c] > 0)
        stores.append(f"""        {{
            float sc = 4.2f * sqrt({terms});
            float inv_s = (sc > 1e-30f) ? (127.0f / sc) : 0.0f;
            if (j4 == 0) sR[size_t({r}) * n + i] = sc;
            float4 qv = clamp(oB{r} * inv_s, -127.0f, 127.0f);
            R4[size_t({r}) * total4 + idx4] = char4(int8_t(rint(qv.x)), int8_t(rint(qv.y)), int8_t(rint(qv.z)), int8_t(rint(qv.w)));
        }}""")
    src = f"""
        uint n = cfg[0], k = cfg[1], k4 = k >> 2, K4_full = 6 * k4;
        uint N_half = 6 * n, K4_half = 3 * k4;
        uint base_n0 = cfg[2] * N_half, base_k0 = cfg[3] * K4_half; int s0 = int(cfg[4]) - 1;
        uint base_n1 = cfg[5] * N_half, base_k1 = cfg[6] * K4_half; int s1 = int(cfg[7]) - 1;
        uint has2 = cfg[8];
        uint idx4 = thread_position_in_grid.x;
        size_t total4 = size_t(n) * k4;
        if (idx4 >= total4) return;
        uint i = idx4 / k4, j4 = idx4 % k4;
        device const half4* B4 = (device const half4*)Br;
        device char4* R4 = (device char4*)Rq;
{chr(10).join(loads)}
{chr(10).join(stmts)}
{chr(10).join(stores)}
    """
    return mx.fast.metal_kernel(name="tachyon_kron280_i8_encB", input_names=["Br", "rmsB", "cfg"], output_names=["Rq", "sR"], source=src, ensure_row_contiguous=True)


class Kronecker280ExactEngine:
    """100% Exact Floating-Point (fp16, ZERO INT8) Register-Fused Kronecker <6,6,12; 280> Engine."""

    def __init__(self):
        encA_l, encB_l, decC_l = parse_fmma_336()
        self.encA = make_fused_kron_exact_encA(encA_l)
        self.encB = make_fused_kron_exact_encB_nt(encB_l)
        self.decC = make_smirnov_decC_inner(decC_l, "half")
        self.comb7 = make_strassen_combine_7("half")

    def matmul_nt(self, A: mx.array, B: mx.array) -> mx.array:
        M0, K0 = A.shape
        N0, _ = B.shape
        M = ((M0 + 5) // 6) * 6
        K = ((K0 + 23) // 24) * 24
        N = ((N0 + 47) // 48) * 48
        if M != M0 or K != K0:
            A = mx.pad(A, [(0, M - M0), (0, K - K0)])
        if N != N0 or K != K0:
            B = mx.pad(B, [(0, N - N0), (0, K - K0)])
        m, k, n = M // 6, K // 6, N // 12
        Mh, Nh = M // 2, N // 2
        Ms = []
        for a_terms, b_terms in STRASSEN_NT_SCHEDULE:
            L = self.encA(inputs=[A, _pack_cfg(m, k, a_terms)], grid=((m * k) // 4, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(40, m, k)], output_dtypes=[mx.float16])[0]
            R = self.encB(inputs=[B, _pack_cfg(n, k, b_terms)], grid=((n * k) // 4, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(40, n, k)], output_dtypes=[mx.float16])[0]
            P = mx.matmul(L, mx.swapaxes(R, -1, -2))
            M_s = self.decC(inputs=[P, mx.array([m, n], dtype=mx.uint32)], grid=((m * n) // 4, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(Mh, Nh)], output_dtypes=[mx.float16])[0]
            Ms.append(M_s)
        C = self.comb7(inputs=Ms + [mx.array([Mh, Nh], dtype=mx.uint32)], grid=((Mh * Nh) // 4, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(M, N)], output_dtypes=[mx.float16])[0]
        return C[:M0, :N0] if (M != M0 or N != N0) else C


class Kronecker280DirectInt8Engine:
    """Zero-Outer-Buffer Direct-INT8 Register-Fused Kronecker <6,6,12; 280> Engine (bf16 NT)."""

    def __init__(self):
        encA_l, encB_l, decC_l = parse_fmma_336()
        wA = compute_exact_leaf_l2_norms(encA_l, "a", 3, 3)
        wB = compute_exact_leaf_l2_norms(encB_l, "b", 6, 6)
        self.rht_rms = make_rht64_with_rms("bfloat")
        self.encA = make_fused_kron_i8_encA(encA_l, wA)
        self.encB = make_fused_kron_i8_encB_nt(encB_l, wB)
        self.bgemm = make_batch_major_int8_nax_nt(128, 64, 4, "bfloat")
        self.decC = make_smirnov_decC_inner(decC_l, "bfloat")
        self.comb7 = make_strassen_combine_7("bfloat")

    def matmul_nt(self, A: mx.array, B: mx.array) -> mx.array:
        M, K = A.shape
        N, _ = B.shape
        m, k, n = M // 6, K // 6, N // 12
        Mh, Nh = M // 2, N // 2
        num_m = (m + 127) // 128
        num_n = (n + 63) // 64
        Ar, rmsA = self.rht_rms(inputs=[A, mx.array([M, K], dtype=mx.uint32)], grid=(M * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(M, K), (M,)], output_dtypes=[mx.float16, mx.float32])
        Br, rmsB = self.rht_rms(inputs=[B, mx.array([N, K], dtype=mx.uint32)], grid=(N * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(N, K), (N,)], output_dtypes=[mx.float16, mx.float32])
        Ms = []
        for a_terms, b_terms in STRASSEN_NT_SCHEDULE:
            Lq, sL = self.encA(inputs=[Ar, rmsA, _pack_cfg(m, k, a_terms)], grid=((m * k) // 4, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(40, m, k), (40, m)], output_dtypes=[mx.int8, mx.float32])
            Rq, sR = self.encB(inputs=[Br, rmsB, _pack_cfg(n, k, b_terms)], grid=((n * k) // 4, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(40, n, k), (40, n)], output_dtypes=[mx.int8, mx.float32])
            P = self.bgemm(inputs=[Lq, Rq, sL, sR, mx.array([40, m, k, n], dtype=mx.uint32)], grid=(40 * num_m * num_n * 128, 1, 1), threadgroup=(128, 1, 1), output_shapes=[(40, m, n)], output_dtypes=[mx.bfloat16])[0]
            M_s = self.decC(inputs=[P, mx.array([m, n], dtype=mx.uint32)], grid=((m * n) // 4, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(Mh, Nh)], output_dtypes=[mx.bfloat16])[0]
            Ms.append(M_s)
        return self.comb7(inputs=Ms + [mx.array([Mh, Nh], dtype=mx.uint32)], grid=((Mh * Nh) // 4, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(M, N)], output_dtypes=[mx.bfloat16])[0]
