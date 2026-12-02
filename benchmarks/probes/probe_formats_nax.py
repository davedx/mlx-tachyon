"""
Probe:
1. Exact dynamic_extent NAX GEMM for bfloat16, float16, float32 (relaxed=true and false)
   on 4096^3, 4096x4096x14336, and 4096x14336x4096 (large-K where MLX dropped to 32-46 TF!).
2. Check if Metal 4 native FP8 (e4m3) / INT4 works via tensor<device uint8_t, ..., format>.
"""

import time
import statistics
import mlx.core as mx

HEADER = """
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
"""


def bench(fn, warmup=3, iters=10, batch_calls=2):
    for _ in range(warmup):
        out = fn()
        mx.eval(out)
    mx.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        outs = [fn() for _ in range(batch_calls)]
        mx.eval(*outs)
        mx.synchronize()
        t1 = time.perf_counter()
        ts.append(((t1 - t0) * 1000.0) / batch_calls)
    return statistics.median(ts), min(ts)


def test_exact_nax_dyn(mtype, mx_dtype, relaxed=False, BM=128, BN=64, nsg=4):
    rel_s = "true" if relaxed else "false"
    source = f"""
        constexpr int BM = {BM};
        constexpr int BN = {BN};
        int M = int(dims[0]), K = int(dims[1]), N = int(dims[2]);
        uint num_m = (uint(M) + BM - 1) / BM;
        uint num_n = (uint(N) + BN - 1) / BN;
        uint lid = threadgroup_position_in_grid.x;
        constexpr uint SW = 8;
        uint gs = SW * num_n;
        uint gid = lid / gs;
        uint fm = gid * SW;
        uint gm = min(SW, num_m - fm);
        uint ig = lid % gs;
        int tm = int(fm + (ig % gm));
        int tn = int(ig / gm);
        int rb = tm * BM, cb = tn * BN;
        if (rb >= M || cb >= N) return;

        auto Af = tensor<device {mtype}, dextents<int, 2>, tensor_inline>(const_cast<device {mtype}*>(A), dextents<int, 2>(K, M));
        auto Bf = tensor<device {mtype}, dextents<int, 2>, tensor_inline>(const_cast<device {mtype}*>(B), dextents<int, 2>(K, N));

        constexpr auto desc = matmul2d_descriptor(BM, BN, dynamic_extent, false, true, {rel_s}, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<{nsg}>> mm;
        auto sA = Af.slice<dynamic_extent, BM>(0, rb);
        auto sB = Bf.slice<dynamic_extent, BN>(0, cb);
        auto cT = mm.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
        mm.run(sA, sB, cT);

        #pragma clang loop unroll(full)
        for (uint i = 0; i < cT.get_capacity(); ++i) {{
            if (cT.is_valid_element(i)) {{
                auto coord = cT.get_multidimensional_index(i);
                int gm_i = rb + int(coord[1]);
                int gn_i = cb + int(coord[0]);
                if (gm_i < M && gn_i < N) C[gm_i * N + gn_i] = ({mtype})(cT[i]);
            }}
        }}
    """
    k = mx.fast.metal_kernel(
        name=f"exact_dyn_{mtype}_rel{int(relaxed)}_{BM}x{BN}_sg{nsg}",
        input_names=["A", "B", "dims"], output_names=["C"],
        source=source, header=HEADER, ensure_row_contiguous=True,
    )
    for M, K, N in [(4096, 4096, 4096), (4096, 4096, 14336), (4096, 14336, 4096)]:
        A = (mx.random.normal((M, K), dtype=mx.float32) / (K**0.5)).astype(mx_dtype)
        B = (mx.random.normal((N, K), dtype=mx.float32) / (K**0.5)).astype(mx_dtype)
        dims = mx.array([M, K, N], dtype=mx.uint32)
        mx.eval(A, B, dims)
        mx.synchronize()
        flops = 2.0 * M * K * N
        num_m = (M + BM - 1) // BM
        num_n = (N + BN - 1) // BN
        threads = nsg * 32

        med_mlx, _ = bench(lambda: mx.matmul(A, B.T), batch_calls=3)
        med_k, _ = bench(lambda: k(inputs=[A, B, dims], grid=(num_m * num_n * threads, 1, 1),
                                   threadgroup=(threads, 1, 1), output_shapes=[(M, N)], output_dtypes=[mx_dtype])[0], batch_calls=3)
        tf_mlx = flops / 1e12 / (med_mlx / 1e3)
        tf_k = flops / 1e12 / (med_k / 1e3)
        print(f"  [Exact {mtype:<6} rel={int(relaxed)} {BM}x{BN} {M}x{K}x{N:<5}] MLX={tf_mlx:6.2f} TF | Ours={tf_k:6.2f} TF ({(tf_k/tf_mlx-1)*100:+5.1f}%)")


def probe_fp8_int4_device(name, fmt_type, acc_type, mx_out, M=4096, K=4096, N=4096, BM=128, BN=64, nsg=4, bytes_div=1):
    """Test native FP8 / INT4 / FP4 device tensor matmul2d."""
    source = f"""
        constexpr int BM = {BM};
        constexpr int BN = {BN};
        int M = int(dims[0]), K = int(dims[1]), N = int(dims[2]);
        uint num_m = (uint(M) + BM - 1) / BM;
        uint num_n = (uint(N) + BN - 1) / BN;
        uint lid = threadgroup_position_in_grid.x;
        constexpr uint SW = 8;
        uint gs = SW * num_n;
        uint gid = lid / gs;
        uint fm = gid * SW;
        uint gm = min(SW, num_m - fm);
        uint ig = lid % gs;
        int tm = int(fm + (ig % gm));
        int tn = int(ig / gm);
        int rb = tm * BM, cb = tn * BN;
        if (rb >= M || cb >= N) return;

        auto Af = tensor<device {fmt_type}, dextents<int, 2>, tensor_inline>(reinterpret_cast<device {fmt_type}*>(const_cast<device uint8_t*>(A)), dextents<int, 2>(K, M));
        auto Bf = tensor<device {fmt_type}, dextents<int, 2>, tensor_inline>(reinterpret_cast<device {fmt_type}*>(const_cast<device uint8_t*>(B)), dextents<int, 2>(K, N));

        constexpr auto desc = matmul2d_descriptor(BM, BN, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<{nsg}>> mm;
        auto sA = Af.slice<dynamic_extent, BM>(0, rb);
        auto sB = Bf.slice<dynamic_extent, BN>(0, cb);
        auto cT = mm.get_destination_cooperative_tensor<decltype(sA), decltype(sB), {acc_type}>();
        mm.run(sA, sB, cT);

        #pragma clang loop unroll(full)
        for (uint i = 0; i < cT.get_capacity(); ++i) {{
            if (cT.is_valid_element(i)) {{
                auto coord = cT.get_multidimensional_index(i);
                int gm_i = rb + int(coord[1]);
                int gn_i = cb + int(coord[0]);
                if (gm_i < M && gn_i < N) C[gm_i * N + gn_i] = ({acc_type})(cT[i]);
            }}
        }}
    """
    try:
        k = mx.fast.metal_kernel(
            name=f"fmt_dev_{name}",
            input_names=["A", "B", "dims"], output_names=["C"],
            source=source, header=HEADER, ensure_row_contiguous=True,
        )
        A = mx.ones((M, K // bytes_div), dtype=mx.uint8)
        B = mx.ones((N, K // bytes_div), dtype=mx.uint8)
        dims = mx.array([M, K, N], dtype=mx.uint32)
        mx.eval(A, B, dims)
        mx.synchronize()
        num_m = (M + BM - 1) // BM
        num_n = (N + BN - 1) // BN
        threads = nsg * 32
        flops = 2.0 * M * K * N
        med, mn = bench(lambda: k(inputs=[A, B, dims], grid=(num_m * num_n * threads, 1, 1),
                                  threadgroup=(threads, 1, 1), output_shapes=[(M, N)], output_dtypes=[mx_out])[0], batch_calls=3)
        print(f"  [Format {name:<16} 4096^3] med={med:6.3f}ms -> {flops/1e12/(med/1e3):7.2f} TOPS (peak={flops/1e12/(mn/1e3):7.2f})")
    except Exception as e:
        print(f"  [Format {name:<16} 4096^3] ERR: {str(e).splitlines()[-3:]}")


if __name__ == "__main__":
    print("=== 1. Exact Dynamic-Extent NAX GEMM vs MLX ===")
    test_exact_nax_dyn("bfloat", mx.bfloat16, relaxed=False, BM=128, BN=64, nsg=4)
    test_exact_nax_dyn("half",   mx.float16,  relaxed=False, BM=128, BN=64, nsg=4)
    test_exact_nax_dyn("float",  mx.float32,  relaxed=True,  BM=128, BN=64, nsg=4)

    print("\n=== 2. Native FP8 / INT4 / FP4 Device-Tensor NAX GEMM (4096^3) ===")
    probe_fp8_int4_device("fp8_e4m3", "metal_fp8_e4m3_format", "float", mx.float32, bytes_div=1)
    probe_fp8_int4_device("fp8_e5m2", "metal_fp8_e5m2_format", "float", mx.float32, bytes_div=1)
    probe_fp8_int4_device("int4b",    "int4b_format",          "int32_t", mx.int32, bytes_div=2)
    probe_fp8_int4_device("fp4_e2m1", "metal_fp4_e2m1_format", "float", mx.float32, bytes_div=2)
