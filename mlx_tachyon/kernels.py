"""
Metal 4 / MPP (`mpp::tensor_ops::matmul2d`) kernel builders for mlx-tachyon.

All Metal shader sources and headers live in `mlx_tachyon/metal/*.metal` so they can be
read, diffed, linted, and audited directly without Python string escaping.
"""

from functools import lru_cache
from pathlib import Path
from string import Template
import numpy as np
import mlx.core as mx

METAL_DIR = Path(__file__).resolve().parent / "metal"


@lru_cache(maxsize=16)
def load_metal_file(filename: str) -> str:
    """Read a raw `.metal` header or template file from `mlx_tachyon/metal/`."""
    return (METAL_DIR / filename).read_text(encoding="utf-8")


@lru_cache(maxsize=16)
def _parse_metal_sections(filename: str) -> dict:
    """Split a `.metal` template file on `// @KERNEL: <name>` markers."""
    sections = {}
    current = None
    buf = []
    for line in load_metal_file(filename).splitlines():
        if line.strip().startswith("// @KERNEL:"):
            if current is not None:
                sections[current] = "\n".join(buf)
            current = line.split(":", 1)[1].strip()
            buf = []
        else:
            buf.append(line)
    if current is not None:
        sections[current] = "\n".join(buf)
    return sections


def render_kernel(filename: str, kernel_name: str, **subs) -> str:
    """Render a named Metal kernel template with `${KEY}` substitutions."""
    tmpl = _parse_metal_sections(filename)[kernel_name]
    return Template(tmpl).substitute(**subs)


RHT_HEADER = load_metal_file("rht_common.metal")
NAX_HEADER = load_metal_file("nax_common.metal")
EQ_HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"


def float_to_u32(f: float) -> int:
    return int(np.float32(f).view(np.uint32))


@lru_cache(maxsize=16)
def make_rht_row_quant(in_type="bfloat", with_diag=False):
    """Row-wise RHT-64 + INT8 quantizer for X[M, K] -> Xq[M, K], S[M]."""
    src = render_kernel(
        "rht_kernels.metal",
        "rht_row_quant",
        IN_TYPE=in_type,
        MUL0="* D[idx]" if with_diag else "",
        MUL1="* D[idx + 1]" if with_diag else "",
    )
    return mx.fast.metal_kernel(
        name=f"tachyon_rht_row_{in_type}_d{int(with_diag)}",
        input_names=["X", "D", "dims"] if with_diag else ["X", "dims"],
        output_names=["Xq", "S"],
        source=src,
        header=RHT_HEADER,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=8)
def make_sr_rht_row_quant(in_type="bfloat"):
    """Unbiased stochastic-rounding RHT-64 + INT8 quantizer (E[Q(x)] = x identically)."""
    src = render_kernel("rht_kernels.metal", "sr_rht_row_quant", IN_TYPE=in_type)
    return mx.fast.metal_kernel(
        name=f"tachyon_sr_rht_row_{in_type}",
        input_names=["X", "dims"],
        output_names=["Xq", "S"],
        source=src,
        header=RHT_HEADER,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=8)
def make_fast_diag_balance_kernel(in_type="bfloat"):
    """Exact bilinear diagonal balancer (Lambda_A[k] * Lambda_B[k] == 1.0 identically)."""
    src = render_kernel("rht_kernels.metal", "fast_diag_balance")
    return mx.fast.metal_kernel(
        name=f"tachyon_diag_bal_{in_type}",
        input_names=["A", "B", "dims"],
        output_names=["LA", "LB"],
        source=src,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=8)
def make_col_rht64_atomic_p1(in_type="bfloat"):
    """Vectorized 4-wide Pass 1 with IEEE-754 uint atomic_fetch_max (zero Tmax buffer)."""
    in4 = {"bfloat": "bfloat4", "half": "half4", "float": "float4"}[in_type]
    src = render_kernel("rht_kernels.metal", "col_rht64_atomic_p1", IN4=in4)
    return mx.fast.metal_kernel(
        name=f"tachyon_col_at_p1_{in_type}",
        input_names=["X", "dims"],
        output_names=["S_u32"],
        source=src,
        header=RHT_HEADER,
        ensure_row_contiguous=True,
        atomic_outputs=True,
    )


@lru_cache(maxsize=8)
def make_col_rht64_vec4_p2(in_type="bfloat"):
    """Vectorized 4-wide Pass 2 with coalesced char2 transpose-on-write -> Xq_T[N, K]."""
    in4 = {"bfloat": "bfloat4", "half": "half4", "float": "float4"}[in_type]
    src = render_kernel("rht_kernels.metal", "col_rht64_vec4_p2", IN4=in4)
    return mx.fast.metal_kernel(
        name=f"tachyon_col_v4_p2_{in_type}",
        input_names=["X", "S_u32", "dims"],
        output_names=["Xq_T", "S_f32"],
        source=src,
        header=RHT_HEADER,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=8)
def make_col_rht64_vec4_p2_sr(in_type="bfloat"):
    """Vectorized 4-wide Pass 2 with unbiased stochastic rounding (E[Q(x)] = x) -> Xq_T[N, K]."""
    in4 = {"bfloat": "bfloat4", "half": "half4", "float": "float4"}[in_type]
    src = render_kernel("rht_kernels.metal", "col_rht64_vec4_p2_sr", IN4=in4)
    return mx.fast.metal_kernel(
        name=f"tachyon_col_v4_p2_sr_{in_type}",
        input_names=["X", "S_u32", "dims"],
        output_names=["Xq_T", "S_f32"],
        source=src,
        header=RHT_HEADER,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=16)
def make_nt_fastpath_int8_nax(BM=128, BN=64, nsg=4, out_type="bfloat", swizzle_w=8):
    """Hardware-pipelined NT INT8-NAX GEMM."""
    src = render_kernel(
        "nax_gemm.metal",
        "nt_fastpath_int8_nax",
        BM=BM, BN=BN, NSG=nsg, OUT_TYPE=out_type, SWIZZLE_W=swizzle_w,
    )
    return mx.fast.metal_kernel(
        name=f"tachyon_nt_i8_{BM}x{BN}_{out_type}",
        input_names=["Aq", "Bq", "sA", "sB", "dims"],
        output_names=["C"],
        source=src,
        header=NAX_HEADER,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=16)
def make_batch_major_int8_nax_nt(BM=128, BN=64, nsg=4, out_type="bfloat", swizzle_w=8):
    """1D batch-major swizzled INT8-NAX GEMM for L2-friendly batched Smirnov leaves."""
    src = render_kernel(
        "nax_gemm.metal",
        "batch_major_int8_nax_nt",
        BM=BM, BN=BN, NSG=nsg, OUT_TYPE=out_type, SWIZZLE_W=swizzle_w,
    )
    return mx.fast.metal_kernel(
        name=f"tachyon_bm_i8_nt_{BM}x{BN}_{out_type}",
        input_names=["Aq", "Bq", "sA", "sB", "dims"],
        output_names=["C"],
        source=src,
        header=NAX_HEADER,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=8)
def make_rht_quant_2slice(in_type="float"):
    """Single-pass 2-Slice Residual Ozaki RHT-64 Quantizer (14-bit mantissa precision)."""
    src = render_kernel("rht_kernels.metal", "rht_quant_2slice", IN_TYPE=in_type)
    return mx.fast.metal_kernel(
        name=f"tachyon_rht_2slice_{in_type}",
        input_names=["X", "dims"],
        output_names=["X0", "X1", "S0", "S1"],
        source=src,
        header=RHT_HEADER,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=16)
def make_int8_nax_ozaki2_fused(BM=64, BN=64, nsg=4, out_type="float", swizzle_w=8):
    """Fused 2-Slice Residual Ozaki INT8-NAX GEMM (~8.2e-5 rel L2 error vs FP64)."""
    src = render_kernel(
        "nax_gemm.metal",
        "int8_nax_ozaki2_fused",
        BM=BM, BN=BN, NSG=nsg, OUT_TYPE=out_type, SWIZZLE_W=swizzle_w,
    )
    return mx.fast.metal_kernel(
        name=f"tachyon_ozaki2_{BM}x{BN}_{out_type}",
        input_names=["A0", "A1", "B0", "B1", "sA0", "sA1", "sB0", "sB1", "dims"],
        output_names=["C"],
        source=src,
        header=NAX_HEADER,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=8)
def make_row_pow2_scale_only(in_type="bfloat"):
    """Read-only exact IEEE-754 power-of-2 row equilibration scales S[M], invS[M]."""
    in4 = {"bfloat": "bfloat4", "float": "float4"}[in_type]
    src = render_kernel("nax_gemm.metal", "row_pow2_scale_only", IN4=in4)
    return mx.fast.metal_kernel(
        name=f"tachyon_row_pow2_{in_type}",
        input_names=["X", "dims"],
        output_names=["S", "invS"],
        source=src,
        header=EQ_HEADER,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=2)
def make_eq_fp32_to_fp16_row():
    """Exact power-of-2 row equilibration: float32[M, K] -> half[M, K], S[M] (full 10^-38..10^+38 range)."""
    src = render_kernel("nax_gemm.metal", "eq_fp32_to_fp16_row")
    return mx.fast.metal_kernel(
        name="tachyon_eq_f32_to_f16",
        input_names=["X", "dims"],
        output_names=["Xh", "S"],
        source=src,
        header=EQ_HEADER,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=8)
def make_eq_fp16_nax_gemm_f32out(BM=128, BN=64, nsg=4, swizzle_w=8):
    """Exact-range FP16 NAX GEMM with FP32 accumulation & fused power-of-2 rescale -> float32 output."""
    src = render_kernel(
        "nax_gemm.metal",
        "eq_fp16_nax_gemm_f32out",
        BM=BM, BN=BN, NSG=nsg, SWIZZLE_W=swizzle_w,
    )
    return mx.fast.metal_kernel(
        name=f"tachyon_eq_fp16_nax_{BM}x{BN}",
        input_names=["Ah", "Bh", "sA", "sB", "dims"],
        output_names=["C"],
        source=src,
        header=NAX_HEADER,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=8)
def make_rht64_with_rms(in_type="bfloat"):
    """Applies exact (1/8)*RHT-64 to X[M, K] -> Xr[M, K] (half) AND computes exact row RMS[M]."""
    src = render_kernel("rht_kernels.metal", "rht64_with_rms", IN_TYPE=in_type)
    return mx.fast.metal_kernel(
        name=f"tachyon_rht_rms_{in_type}",
        input_names=["X", "dims"],
        output_names=["Xr", "RMS"],
        source=src,
        header=RHT_HEADER,
        ensure_row_contiguous=True,
    )
