"""
Benchmark ALL hidden Apple M5 Max (applegpu_g17s) Metal 4 silicon matrix formats:
- metal_fp8_e4m3_format x metal_fp8_e4m3_format -> float
- metal_fp8_e5m2_format x metal_fp8_e5m2_format -> float
- metal_fp4_e2m1_format x metal_fp4_e2m1_format -> float
- int8_t x int4b_format -> int32_t
- int8_t x int2b_format -> int32_t
- HARDWARE MULTIPLANE BLOCKWISE-32:
  * MXFP8:  metal_fp8_e4m3_format + tensor_blockwise<scales, ue8m0, 32, 1>
  * MXFP4:  metal_fp4_e2m1_format + tensor_blockwise<scales, ue8m0, 32, 1>
  * MXINT8: int8_t                + tensor_blockwise<scales, ue8m0, 32, 1>
"""

import time, statistics
import mlx.core as mx

HEADER = """
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
"""

def bench(fn, warmup=3, iters=10, batch_calls=3):
    for _ in range(warmup):
        mx.eval(fn())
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


def test_packed(name, typeA, typeB, accType, mxOut, ptrCastA, ptrCastB, bytesDivA=1, bytesDivB=1, M=4096, K=4096, N=4096, BM=128, BN=64):
    src = f"""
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

        using ExtA = extents<int, {K}, dynamic_extent>;
        using ExtB = extents<int, {K}, dynamic_extent>;
        auto Af = tensor<device {typeA}, ExtA, tensor_inline>({ptrCastA}, ExtA(M));
        auto Bf = tensor<device {typeB}, ExtB, tensor_inline>({ptrCastB}, ExtB(N));

        constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<4>> mm;
        auto sA = Af.slice<dynamic_extent, BM>(0, rb);
        auto sB = Bf.slice<dynamic_extent, BN>(0, cb);
        auto cT = mm.get_destination_cooperative_tensor<decltype(sA), decltype(sB), {accType}>();
        mm.run(sA, sB, cT);

        #pragma clang loop unroll(full)
        for (uint i = 0; i < cT.get_capacity(); ++i) {{
            if (cT.is_valid_element(i)) {{
                auto coord = cT.get_multidimensional_index(i);
                int gm_i = rb + int(coord[1]);
                int gn_i = cb + int(coord[0]);
                if (gm_i < M && gn_i < N) C[gm_i * N + gn_i] = cT[i];
            }}
        }}
    """
    try:
        k = mx.fast.metal_kernel(name=f"pk2_{name}", input_names=["A", "B", "dims"], output_names=["C"],
                                 source=src, header=HEADER, ensure_row_contiguous=True)
        A = mx.ones((M, K // bytesDivA), dtype=mx.uint8)
        B = mx.ones((N, K // bytesDivB), dtype=mx.uint8)
        dims = mx.array([M, K, N], dtype=mx.uint32)
        mx.eval(A, B, dims)
        mx.synchronize()
        num_m = (M + BM - 1) // BM
        num_n = (N + BN - 1) // BN
        flops = 2.0 * M * K * N
        med, mn = bench(lambda: k(inputs=[A, B, dims], grid=(num_m * num_n * 128, 1, 1),
                                  threadgroup=(128, 1, 1), output_shapes=[(M, N)], output_dtypes=[mxOut])[0])
        print(f"  [{name:<20}] 4096^3: med={med:6.3f}ms -> {flops/1e12/(med/1e3):7.2f} TOPS (peak {flops/1e12/(mn/1e3):7.2f})")
    except Exception as e:
        lines = [l for l in str(e).splitlines() if "error:" in l or "note:" in l]
        print(f"  [{name:<20}] ERR: {lines[:3]}")


def test_blockwise(name, elemType, accType, mxOut, ptrCastA, ptrCastB, bytesDiv=1, M=4096, K=4096, N=4096, BM=128, BN=64):
    src = f"""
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

        using ScaleTag = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>;
        using ExtA = extents<int, {K}, dynamic_extent>;
        using ExtB = extents<int, {K}, dynamic_extent>;
        auto Af = tensor<device {elemType}, ExtA, tensor_inline, ScaleTag>(
            {ptrCastA}, ExtA(M), ScaleTag(const_cast<device uint8_t*>(sA))
        );
        auto Bf = tensor<device {elemType}, ExtB, tensor_inline, ScaleTag>(
            {ptrCastB}, ExtB(N), ScaleTag(const_cast<device uint8_t*>(sB))
        );

        constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<4>> mm;
        auto sA_t = Af.slice<dynamic_extent, BM>(0, rb);
        auto sB_t = Bf.slice<dynamic_extent, BN>(0, cb);
        auto cT = mm.get_destination_cooperative_tensor<decltype(sA_t), decltype(sB_t), {accType}>();
        mm.run(sA_t, sB_t, cT);

        #pragma clang loop unroll(full)
        for (uint i = 0; i < cT.get_capacity(); ++i) {{
            if (cT.is_valid_element(i)) {{
                auto coord = cT.get_multidimensional_index(i);
                int gm_i = rb + int(coord[1]);
                int gn_i = cb + int(coord[0]);
                if (gm_i < M && gn_i < N) C[gm_i * N + gn_i] = cT[i];
            }}
        }}
    """
    try:
        k = mx.fast.metal_kernel(name=f"bw2_{name}", input_names=["A", "B", "sA", "sB", "dims"], output_names=["C"],
                                 source=src, header=HEADER, ensure_row_contiguous=True)
        A = mx.ones((M, K // bytesDiv), dtype=mx.uint8)
        B = mx.ones((N, K // bytesDiv), dtype=mx.uint8)
        sA = mx.full((M, K // 32), 127, dtype=mx.uint8)
        sB = mx.full((N, K // 32), 127, dtype=mx.uint8)
        dims = mx.array([M, K, N], dtype=mx.uint32)
        mx.eval(A, B, sA, sB, dims)
        mx.synchronize()
        num_m = (M + BM - 1) // BM
        num_n = (N + BN - 1) // BN
        flops = 2.0 * M * K * N
        med, mn = bench(lambda: k(inputs=[A, B, sA, sB, dims], grid=(num_m * num_n * 128, 1, 1),
                                  threadgroup=(128, 1, 1), output_shapes=[(M, N)], output_dtypes=[mxOut])[0])
        print(f"  [HW-BLOCK32 {name:<10}] 4096^3: med={med:6.3f}ms -> {flops/1e12/(med/1e3):7.2f} TOPS (peak {flops/1e12/(mn/1e3):7.2f})")
    except Exception as e:
        lines = [l for l in str(e).splitlines() if "error:" in l]
        print(f"  [HW-BLOCK32 {name:<10}] ERR: {lines[:3]}")


if __name__ == "__main__":
    p_void_A = "const_cast<device uint8_t*>(A)"
    p_void_B = "const_cast<device uint8_t*>(B)"
    p_i8_A   = "const_cast<device int8_t*>(reinterpret_cast<device const int8_t*>(A))"
    p_i8_B   = "const_cast<device int8_t*>(reinterpret_cast<device const int8_t*>(B))"

    print("=== 1. Native Packed Formats on Apple M5 Max (4096^3) ===")
    test_packed("fp8_e4m3",    "metal_fp8_e4m3_format", "metal_fp8_e4m3_format", "float",   mx.float32, p_void_A, p_void_B, 1, 1)
    test_packed("fp8_e5m2",    "metal_fp8_e5m2_format", "metal_fp8_e5m2_format", "float",   mx.float32, p_void_A, p_void_B, 1, 1)
    test_packed("fp4_e2m1",    "metal_fp4_e2m1_format", "metal_fp4_e2m1_format", "float",   mx.float32, p_void_A, p_void_B, 2, 2)
    test_packed("int8_x_int4", "int8_t",                "int4b_format",          "int32_t", mx.int32,   p_i8_A,   p_void_B, 1, 2)
    test_packed("int8_x_int2", "int8_t",                "int2b_format",          "int32_t", mx.int32,   p_i8_A,   p_void_B, 1, 4)
    test_packed("half_x_fp8",  "half",                  "metal_fp8_e4m3_format", "float",   mx.float32, "const_cast<device half*>(reinterpret_cast<device const half*>(A))", p_void_B, 1, 1)

    print("\n=== 2. Hardware Multiplane Blockwise-32 (MXFP8, MXFP4, MXINT8) ===")
    test_blockwise("mxfp8",  "metal_fp8_e4m3_format", "float", mx.float32, p_void_A, p_void_B, bytesDiv=1)
    test_blockwise("mxfp4",  "metal_fp4_e2m1_format", "float", mx.float32, p_void_A, p_void_B, bytesDiv=2)
    test_blockwise("mxint8", "int8_t",                "float", mx.float32, p_i8_A,   p_i8_B,   bytesDiv=1)
