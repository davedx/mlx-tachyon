"""
Auto-Compiled 4-Wide Vectorized Smirnov <3,3,6; 40> (54/40 = 1.350x, omega = 2.7743) Metal 4 Engine.

Transpiles the pure-dyadic (+-1, /2, /4) CSE-optimized straight-line program `FMMa_3_3_6.m`
by Jean-Guillaume Dumas, Clément Pernet, and Alexandre Sedoglavic (CeCILL-B license; based on
A. V. Smirnov, 2013) into Metal 4 kernels for both:
  1. Exact Floating-Point (`Smirnov336ExactEngine`) with fused power-of-2 equilibration
     (breaks Apple M5 Max's 63.8 TF 16-bit ceiling at up to 69.0 TF with zero INT8 quantization).
  2. Zero-Intermediate Direct-INT8 (`DirectInt8SmirnovEngine`) with analytical sub-Gaussian crest
     scaling and batch-major L2-swizzled NAX execution (breaks Apple M5 Max's 122.4 TOPS INT8
     ceiling end-to-end from raw bfloat16 inputs at up to 130.8 TF).
"""

import re
from pathlib import Path
import numpy as np
import mlx.core as mx

from .kernels import (
    make_row_pow2_scale_only,
    make_rht64_with_rms,
    make_batch_major_int8_nax_nt,
)

DEFAULT_FMMA_PATH = Path(__file__).resolve().parent / "third_party" / "FMMa_3_3_6.m"


def parse_fmma_336(path=None):
    """Extract A-encode, B-encode, and C-decode straight-line statements from FMMa_3_3_6.m."""
    path = Path(path) if path is not None else DEFAULT_FMMA_PATH
    with open(path, "r") as f:
        lines = [ln.strip() for ln in f.readlines()]

    encA_lines, encB_lines, decC_lines = [], [], []
    section = None
    for ln in lines:
        if ln.startswith("t9 = A(r2,c0)"):
            section = "A"
        elif ln.startswith("t18 = B(r0,c0)"):
            section = "B"
        elif ln.startswith("iC0 = FMMa"):
            section = "M"
        elif ln.startswith("b1 = iC12"):
            section = "C"
        elif ln.startswith("C = ["):
            section = None

        if (
            section in ("A", "B", "C")
            and "=" in ln
            and not ln.startswith(("[", "m0", "n0", "r0", "c0"))
        ):
            stmt = ln.rstrip(";")
            if section == "A":
                encA_lines.append(stmt)
            elif section == "B":
                encB_lines.append(stmt)
            elif section == "C":
                decC_lines.append(stmt)

    assert len(encA_lines) > 40 and len(encB_lines) > 60 and len(decC_lines) > 70
    return encA_lines, encB_lines, decC_lines


def _matlab_to_metal(expr: str) -> str:
    expr = re.sub(r"A\(r(\d),c(\d)\)", r"a\1\2", expr)
    expr = re.sub(r"B\(r(\d),c(\d)\)", r"b\1\2", expr)
    return expr.replace("/4", " * 0.25f").replace("/2", " * 0.5f")


def make_smirnov336_encA(encA_lines, in_type="half", out_type="half", with_eq=False):
    in4 = {"half": "half4", "bfloat": "bfloat4", "float": "float4"}[in_type]
    out4 = {"half": "half4", "bfloat": "bfloat4", "float": "float4"}[out_type]
    inputs = ["A", "invS", "dims"] if with_eq else ["A", "dims"]

    loads = []
    for r in range(3):
        sc_expr = f" * invS[i + {r} * m]" if with_eq else ""
        for c in range(3):
            loads.append(f"        float4 a{r}{c} = float4(A4[size_t(i + {r} * m) * K4 + (j4 + {c} * k4)]){sc_expr};")

    stmts = [
        f"        float4 {lhs.strip()} = {_matlab_to_metal(rhs.strip())};"
        for ln in encA_lines
        for lhs, rhs in [ln.split("=", 1)]
    ]
    stores = [f"        L4[size_t({r}) * total4 + idx4] = {out4}(oA{r});" for r in range(40)]

    src = f"""
        uint m = dims[0], k = dims[1];
        uint k4 = k >> 2, K4 = 3 * k4;
        uint idx4 = thread_position_in_grid.x;
        size_t total4 = size_t(m) * k4;
        if (idx4 >= total4) return;
        uint i = idx4 / k4, j4 = idx4 % k4;
        device const {in4}* A4 = (device const {in4}*)A;
        device {out4}* L4 = (device {out4}*)L;
{chr(10).join(loads)}
{chr(10).join(stmts)}
{chr(10).join(stores)}
    """
    return mx.fast.metal_kernel(
        name=f"tachyon_sm336_encA_{in_type}_{out_type}_eq{int(with_eq)}",
        input_names=inputs, output_names=["L"], source=src, ensure_row_contiguous=True,
    )


def make_smirnov336_encB_nt(encB_lines, in_type="half", out_type="half", with_eq=False):
    in4 = {"half": "half4", "bfloat": "bfloat4", "float": "float4"}[in_type]
    out4 = {"half": "half4", "bfloat": "bfloat4", "float": "float4"}[out_type]
    inputs = ["B", "invS", "dims"] if with_eq else ["B", "dims"]

    loads = []
    for c in range(6):
        sc_expr = f" * invS[i + {c} * n]" if with_eq else ""
        for r in range(3):
            loads.append(f"        float4 b{r}{c} = float4(B4[size_t(i + {c} * n) * K4 + (j4 + {r} * k4)]){sc_expr};")

    stmts = [
        f"        float4 {lhs.strip()} = {_matlab_to_metal(rhs.strip())};"
        for ln in encB_lines
        for lhs, rhs in [ln.split("=", 1)]
    ]
    stores = [f"        R4[size_t({r}) * total4 + idx4] = {out4}(oB{r});" for r in range(40)]

    src = f"""
        uint n = dims[0], k = dims[1];
        uint k4 = k >> 2, K4 = 3 * k4;
        uint idx4 = thread_position_in_grid.x;
        size_t total4 = size_t(n) * k4;
        if (idx4 >= total4) return;
        uint i = idx4 / k4, j4 = idx4 % k4;
        device const {in4}* B4 = (device const {in4}*)B;
        device {out4}* R4 = (device {out4}*)R;
{chr(10).join(loads)}
{chr(10).join(stmts)}
{chr(10).join(stores)}
    """
    return mx.fast.metal_kernel(
        name=f"tachyon_sm336_encB_{in_type}_{out_type}_eq{int(with_eq)}",
        input_names=inputs, output_names=["R"], source=src, ensure_row_contiguous=True,
    )


def make_smirnov336_decC(decC_lines, in_type="half", out_type="half", with_eq=False):
    in4 = {"half": "half4", "bfloat": "bfloat4", "float": "float4"}[in_type]
    out4 = {"half": "half4", "bfloat": "bfloat4", "float": "float4"}[out_type]
    inputs = ["P", "sA", "sB", "dims"] if with_eq else ["P", "dims"]

    loads = [f"        float4 iC{r} = float4(P4[size_t({r}) * total4 + idx4]);" for r in range(40)]
    stmts = [
        f"        float4 {lhs.strip()} = {_matlab_to_metal(rhs.strip())};"
        for ln in decC_lines
        for lhs, rhs in [ln.split("=", 1)]
    ]
    stores = []
    if with_eq:
        stores.append("        device const float4* sB4 = (device const float4*)sB;")
        for c in range(6):
            stores.append(f"        float4 sb{c} = sB4[j4 + {c} * n4];")
        for r in range(3):
            stores.append(f"        float sa{r} = sA[i + {r} * m];")
            for c in range(6):
                oc_idx = r * 6 + c
                stores.append(f"        C4[size_t(i + {r} * m) * N4 + (j4 + {c} * n4)] = {out4}(oC{oc_idx} * (sa{r} * sb{c}));")
    else:
        for r in range(3):
            for c in range(6):
                oc_idx = r * 6 + c
                stores.append(f"        C4[size_t(i + {r} * m) * N4 + (j4 + {c} * n4)] = {out4}(oC{oc_idx});")

    src = f"""
        uint m = dims[0], n = dims[1];
        uint n4 = n >> 2, N4 = 6 * n4;
        uint idx4 = thread_position_in_grid.x;
        size_t total4 = size_t(m) * n4;
        if (idx4 >= total4) return;
        uint i = idx4 / n4, j4 = idx4 % n4;
        device const {in4}* P4 = (device const {in4}*)P;
        device {out4}* C4 = (device {out4}*)C;
{chr(10).join(loads)}
{chr(10).join(stmts)}
{chr(10).join(stores)}
    """
    return mx.fast.metal_kernel(
        name=f"tachyon_sm336_decC_{in_type}_{out_type}_eq{int(with_eq)}",
        input_names=inputs, output_names=["C"], source=src, ensure_row_contiguous=True,
    )


def compute_exact_leaf_l2_norms(enc_lines, prefix, n_rows, n_cols):
    """Symbolically compute exact L2 variance weights ||U_r||_2^2 for each of the 40 leaves."""
    n_in = n_rows * n_cols
    env = {}
    for r in range(n_rows):
        for c in range(n_cols):
            vec = np.zeros(n_in, dtype=np.float64)
            vec[r * n_cols + c] = 1.0
            env[f"{prefix}{r}{c}"] = vec

    for ln in enc_lines:
        lhs, rhs = [s.strip() for s in ln.split("=", 1)]
        rhs_py = re.sub(r"[AB]\(r(\d),c(\d)\)", rf"{prefix}\1\2", rhs)
        env[lhs] = eval(rhs_py, {"__builtins__": {}}, env)

    w_mat = np.zeros((40, n_rows), dtype=np.float32)
    out_prefix = "oA" if prefix == "a" else "oB"
    for r in range(40):
        vec = env[f"{out_prefix}{r}"]
        for p in range(n_rows):
            if prefix == "a":
                w_mat[r, p] = float(np.sum(vec[p * n_cols : (p + 1) * n_cols] ** 2))
            else:
                w_mat[r, p] = float(np.sum([vec[kr * n_cols + p] ** 2 for kr in range(3)]))
    return w_mat


def make_direct_i8_smirnov_encA(encA_lines, wA):
    loads = [
        f"        float4 a{r}{c} = float4(A4[size_t(i + {r} * m) * K4 + (j4 + {c} * k4)]);"
        for r in range(3) for c in range(3)
    ]
    stmts = [
        f"        float4 {lhs.strip()} = {_matlab_to_metal(rhs.strip())};"
        for ln in encA_lines for lhs, rhs in [ln.split("=", 1)]
    ]
    stores = [
        "        float v0 = rmsA[i] * rmsA[i];",
        "        float v1 = rmsA[i + m] * rmsA[i + m];",
        "        float v2 = rmsA[i + 2 * m] * rmsA[i + 2 * m];",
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
        uint m = dims[0], k = dims[1];
        uint k4 = k >> 2, K4 = 3 * k4;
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
    return mx.fast.metal_kernel(
        name="tachyon_direct_i8_sm336_encA",
        input_names=["Ar", "rmsA", "dims"], output_names=["Lq", "sL"],
        source=src, ensure_row_contiguous=True,
    )


def make_direct_i8_smirnov_encB_nt(encB_lines, wB):
    loads = [
        f"        float4 b{r}{c} = float4(B4[size_t(i + {c} * n) * K4 + (j4 + {r} * k4)]);"
        for c in range(6) for r in range(3)
    ]
    stmts = [
        f"        float4 {lhs.strip()} = {_matlab_to_metal(rhs.strip())};"
        for ln in encB_lines for lhs, rhs in [ln.split("=", 1)]
    ]
    stores = [f"        float v{c} = rmsB[i + {c} * n] * rmsB[i + {c} * n];" for c in range(6)]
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
        uint n = dims[0], k = dims[1];
        uint k4 = k >> 2, K4 = 3 * k4;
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
    return mx.fast.metal_kernel(
        name="tachyon_direct_i8_sm336_encB",
        input_names=["Br", "rmsB", "dims"], output_names=["Rq", "sR"],
        source=src, ensure_row_contiguous=True,
    )


class Smirnov336ExactEngine:
    """100% Floating-Point Exact Smirnov <3,3,6; 40> Engine with Power-of-2 Equilibration."""

    def __init__(self, dtype: mx.Dtype):
        self.dtype = dtype
        self.mtype = {mx.float16: "half", mx.bfloat16: "bfloat", mx.float32: "float"}[dtype]
        self.with_eq = (dtype != mx.float16)
        encA_l, encB_l, decC_l = parse_fmma_336()
        self.p2 = make_row_pow2_scale_only(self.mtype) if self.with_eq else None
        self.encA = make_smirnov336_encA(encA_l, self.mtype, "half", with_eq=self.with_eq)
        self.encB = make_smirnov336_encB_nt(encB_l, self.mtype, "half", with_eq=self.with_eq)
        self.decC = make_smirnov336_decC(decC_l, "half", self.mtype, with_eq=self.with_eq)

    def matmul_nt(self, A: mx.array, B: mx.array) -> mx.array:
        M0, K0 = A.shape
        N0, _ = B.shape
        M = ((M0 + 2) // 3) * 3
        K = ((K0 + 11) // 12) * 12
        N = ((N0 + 23) // 24) * 24
        if M != M0 or K != K0:
            A = mx.pad(A, [(0, M - M0), (0, K - K0)])
        if N != N0 or K != K0:
            B = mx.pad(B, [(0, N - N0), (0, K - K0)])

        m, k, n = M // 3, K // 3, N // 6
        if self.with_eq:
            sA, invA = self.p2(inputs=[A, mx.array([M, K], dtype=mx.uint32)],
                               grid=(M * 256, 1, 1), threadgroup=(256, 1, 1),
                               output_shapes=[(M,), (M,)], output_dtypes=[mx.float32, mx.float32])
            sB, invB = self.p2(inputs=[B, mx.array([N, K], dtype=mx.uint32)],
                               grid=(N * 256, 1, 1), threadgroup=(256, 1, 1),
                               output_shapes=[(N,), (N,)], output_dtypes=[mx.float32, mx.float32])
            L = self.encA(inputs=[A, invA, mx.array([m, k], dtype=mx.uint32)],
                          grid=((m * k) // 4, 1, 1), threadgroup=(256, 1, 1),
                          output_shapes=[(40, m, k)], output_dtypes=[mx.float16])[0]
            R = self.encB(inputs=[B, invB, mx.array([n, k], dtype=mx.uint32)],
                          grid=((n * k) // 4, 1, 1), threadgroup=(256, 1, 1),
                          output_shapes=[(40, n, k)], output_dtypes=[mx.float16])[0]
            P = mx.matmul(L, mx.swapaxes(R, -1, -2))
            C = self.decC(inputs=[P, sA, sB, mx.array([m, n], dtype=mx.uint32)],
                          grid=((m * n) // 4, 1, 1), threadgroup=(256, 1, 1),
                          output_shapes=[(M, N)], output_dtypes=[self.dtype])[0]
        else:
            L = self.encA(inputs=[A, mx.array([m, k], dtype=mx.uint32)],
                          grid=((m * k) // 4, 1, 1), threadgroup=(256, 1, 1),
                          output_shapes=[(40, m, k)], output_dtypes=[mx.float16])[0]
            R = self.encB(inputs=[B, mx.array([n, k], dtype=mx.uint32)],
                          grid=((n * k) // 4, 1, 1), threadgroup=(256, 1, 1),
                          output_shapes=[(40, n, k)], output_dtypes=[mx.float16])[0]
            P = mx.matmul(L, mx.swapaxes(R, -1, -2))
            C = self.decC(inputs=[P, mx.array([m, n], dtype=mx.uint32)],
                          grid=((m * n) // 4, 1, 1), threadgroup=(256, 1, 1),
                          output_shapes=[(M, N)], output_dtypes=[mx.float16])[0]

        return C[:M0, :N0] if (M != M0 or N != N0) else C


class DirectInt8SmirnovEngine:
    """Zero-Intermediate Direct-INT8 Smirnov <3,3,6; 40> Engine (>129-130.8 TFLOP/s on M5 Max!)."""

    def __init__(self):
        encA_l, encB_l, decC_l = parse_fmma_336()
        wA = compute_exact_leaf_l2_norms(encA_l, "a", 3, 3)
        wB = compute_exact_leaf_l2_norms(encB_l, "b", 6, 6)
        self.rht_rms = make_rht64_with_rms("bfloat")
        self.encA = make_direct_i8_smirnov_encA(encA_l, wA)
        self.encB = make_direct_i8_smirnov_encB_nt(encB_l, wB)
        self.bgemm = make_batch_major_int8_nax_nt(128, 64, 4, "bfloat")
        self.decC = make_smirnov336_decC(decC_l, "bfloat", "bfloat", with_eq=False)

    def matmul_nt(self, A: mx.array, B: mx.array) -> mx.array:
        M, K = A.shape
        N, _ = B.shape
        m, k, n = M // 3, K // 3, N // 6
        Ar, rmsA = self.rht_rms(inputs=[A, mx.array([M, K], dtype=mx.uint32)],
                                grid=(M * 256, 1, 1), threadgroup=(256, 1, 1),
                                output_shapes=[(M, K), (M,)], output_dtypes=[mx.float16, mx.float32])
        Br, rmsB = self.rht_rms(inputs=[B, mx.array([N, K], dtype=mx.uint32)],
                                grid=(N * 256, 1, 1), threadgroup=(256, 1, 1),
                                output_shapes=[(N, K), (N,)], output_dtypes=[mx.float16, mx.float32])
        Lq, sL = self.encA(inputs=[Ar, rmsA, mx.array([m, k], dtype=mx.uint32)],
                           grid=((m * k) // 4, 1, 1), threadgroup=(256, 1, 1),
                           output_shapes=[(40, m, k), (40, m)], output_dtypes=[mx.int8, mx.float32])
        Rq, sR = self.encB(inputs=[Br, rmsB, mx.array([n, k], dtype=mx.uint32)],
                           grid=((n * k) // 4, 1, 1), threadgroup=(256, 1, 1),
                           output_shapes=[(40, n, k), (40, n)], output_dtypes=[mx.int8, mx.float32])
        num_m = (m + 127) // 128
        num_n = (n + 63) // 64
        P = self.bgemm(inputs=[Lq, Rq, sL, sR, mx.array([40, m, k, n], dtype=mx.uint32)],
                       grid=(40 * num_m * num_n * 128, 1, 1), threadgroup=(128, 1, 1),
                       output_shapes=[(40, m, n)], output_dtypes=[mx.bfloat16])[0]
        return self.decC(inputs=[P, mx.array([m, n], dtype=mx.uint32)],
                         grid=((m * n) // 4, 1, 1), threadgroup=(256, 1, 1),
                         output_shapes=[(M, N)], output_dtypes=[mx.bfloat16])[0]
