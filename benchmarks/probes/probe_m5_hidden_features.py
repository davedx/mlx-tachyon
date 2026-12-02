"""
Probe hidden/cutting-edge Metal 4 MPP silicon capabilities on Apple M5 Max (applegpu_g17s):
1. Query compile-time feature macros (__HAVE_TENSOR_MULTIPLANE__, FP8, FP4, INT4, INT2).
2. Benchmark packed numeric formats (FP8 E4M3, FP4 E2M1, INT8xINT4, MXINT8 block-32 if supported).
3. Benchmark Zero-Copy Fused-Prologue NAX (loading & adding 2 sub-blocks directly into threadgroup
   SRAM on-the-fly vs plain 1-block load) for bfloat16, float16, and float32!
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


def check_feature_macros():
    src = """
        if (thread_position_in_grid.x == 0) {
            out[0] =
            #if defined(__HAVE_TENSOR__)
                1;
            #else
                0;
            #endif
            out[1] =
            #if defined(__HAVE_TENSOR_MULTIPLANE__)
                1;
            #else
                0;
            #endif
            out[2] =
            #if defined(__HAVE_PACKED_NUMERIC__)
                1;
            #else
                0;
            #endif
            out[3] =
            #if defined(__HAVE_METAL_FP8_E4M3_FORMAT_TYPE__)
                1;
            #else
                0;
            #endif
            out[4] =
            #if defined(__HAVE_METAL_FP4_E2M1_FORMAT_TYPE__)
                1;
            #else
                0;
            #endif
            out[5] =
            #if defined(__HAVE_INT4B_FORMAT_TYPE__)
                1;
            #else
                0;
            #endif
            out[6] =
            #if defined(__HAVE_INT2B_FORMAT_TYPE__)
                1;
            #else
                0;
            #endif
        }
    """
    k = mx.fast.metal_kernel(name="check_macros", input_names=["inp"], output_names=["out"], source=src, header=HEADER)
    res = k(inputs=[mx.zeros((1,), dtype=mx.int32)], grid=(1, 1, 1), threadgroup=(1, 1, 1),
            output_shapes=[(7,)], output_dtypes=[mx.int32])[0]
    mx.eval(res)
    names = ["TENSOR", "TENSOR_MULTIPLANE", "PACKED_NUMERIC", "FP8_E4M3", "FP4_E2M1", "INT4B", "INT2B"]
    print("=== 1. Metal 4 Silicon Feature Macros on Apple M5 Max ===")
    for nm, v in zip(names, res.tolist()):
        print(f"  __HAVE_{nm}__: {v}")


def probe_packed_gemm(name, typeA, typeB, accType, mxOut, bytesDivA=1, bytesDivB=1, M=4096, K=4096, N=4096, BM=128, BN=64, BK=64):
    """Benchmark packed numeric formats using explicit static_cast<int>(dynamic_extent) or fixed BK."""
    src = f"""
        constexpr int BM = {BM};
        constexpr int BN = {BN};
        constexpr int BK = {BK};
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

        auto Af = tensor<device {typeA}, dextents<int, 2>, tensor_inline>(reinterpret_cast<device {typeA}*>(const_cast<device uint8_t*>(A)), dextents<int, 2>(K, M));
        auto Bf = tensor<device {typeB}, dextents<int, 2>, tensor_inline>(reinterpret_cast<device {typeB}*>(const_cast<device uint8_t*>(B)), dextents<int, 2>(K, N));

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
        k = mx.fast.metal_kernel(name=f"pk_{name}", input_names=["A", "B", "dims"], output_names=["C"],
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
        lines = [l for l in str(e).splitlines() if "error:" in l]
        print(f"  [{name:<20}] ERR: {lines[:2]}")


def probe_blockwise_mxfp8_or_mxint8(name, elemType, accType, mxOut, M=4096, K=4096, N=4096, BM=128, BN=64):
    """Test hardware multiplane tensor_blockwise<tensor_plane_scales, ue8m0, 32, 1> directly in matmul2d!"""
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
        auto Af = tensor<device {elemType}, dextents<int, 2>, tensor_inline, ScaleTag>(
            reinterpret_cast<device {elemType}*>(const_cast<device uint8_t*>(A)),
            dextents<int, 2>(K, M),
            ScaleTag(reinterpret_cast<device metal_fp8_ue8m0_format*>(const_cast<device uint8_t*>(sA)))
        );
        auto Bf = tensor<device {elemType}, dextents<int, 2>, tensor_inline, ScaleTag>(
            reinterpret_cast<device {elemType}*>(const_cast<device uint8_t*>(B)),
            dextents<int, 2>(K, N),
            ScaleTag(reinterpret_cast<device metal_fp8_ue8m0_format*>(const_cast<device uint8_t*>(sB)))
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
        k = mx.fast.metal_kernel(name=f"bw_{name}", input_names=["A", "B", "sA", "sB", "dims"], output_names=["C"],
                                 source=src, header=HEADER, ensure_row_contiguous=True)
        A = mx.ones((M, K), dtype=mx.uint8)
        B = mx.ones((N, K), dtype=mx.uint8)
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


def probe_fused_prologue_nax(mtype="half", mx_dtype=mx.float16, relaxed=False, n_add=2, BM=64, BN=64, BK=32):
    """
    Measure speed of a ZERO-COPY FUSED-PROLOGUE NAX kernel (computes (A0 + A1) @ (B0 + B1)^T
    directly from raw A0, A1, B0, B1 with ZERO intermediate DRAM buffers!) on 2048x2048x2048!
    """
    rel_s = "true" if relaxed else "false"
    vec_type = {"half": "half4", "bfloat": "bfloat4", "float": "float4"}[mtype]
    add_a = "a0 + a1" if n_add == 2 else "a0"
    add_b = "b0 + b1" if n_add == 2 else "b0"
    src = f"""
        constexpr int BM = {BM};
        constexpr int BN = {BN};
        constexpr int BK = {BK};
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

        uint tid = thread_index_in_threadgroup;
        threadgroup {mtype} As[BM * BK];
        threadgroup {mtype} Bs[BN * BK];
        threadgroup {vec_type}* As4 = (threadgroup {vec_type}*)As;
        threadgroup {vec_type}* Bs4 = (threadgroup {vec_type}*)Bs;

        device const {vec_type}* A0_4 = (device const {vec_type}*)A0;
        device const {vec_type}* A1_4 = (device const {vec_type}*)A1;
        device const {vec_type}* B0_4 = (device const {vec_type}*)B0;
        device const {vec_type}* B1_4 = (device const {vec_type}*)B1;
        uint K4 = uint(K) / 4;
        constexpr uint BK4 = BK / 4;

        constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, {rel_s}, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<4>> mm;
        auto tA = tensor<threadgroup {mtype}, dextents<int, 2>, tensor_inline>(As, dextents<int, 2>(BK, BM));
        auto tB = tensor<threadgroup {mtype}, dextents<int, 2>, tensor_inline>(Bs, dextents<int, 2>(BK, BN));
        auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        #pragma clang loop unroll(full)
        for (uint i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

        for (uint k0 = 0; k0 < uint(K); k0 += BK) {{
            uint k04 = k0 / 4;
            #pragma clang loop unroll(full)
            for (uint i = tid; i < BM * BK4; i += 128) {{
                uint r = i / BK4, c = i % BK4;
                uint off = uint(rb + int(r)) * K4 + k04 + c;
                {vec_type} a0 = A0_4[off];
                {vec_type} a1 = A1_4[off];
                As4[i] = {add_a};
            }}
            #pragma clang loop unroll(full)
            for (uint i = tid; i < BN * BK4; i += 128) {{
                uint r = i / BK4, c = i % BK4;
                uint off = uint(cb + int(r)) * K4 + k04 + c;
                {vec_type} b0 = B0_4[off];
                {vec_type} b1 = B1_4[off];
                Bs4[i] = {add_b};
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            mm.run(tA, tB, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        #pragma clang loop unroll(full)
        for (uint i = 0; i < cT.get_capacity(); ++i) {{
            if (cT.is_valid_element(i)) {{
                auto coord = cT.get_multidimensional_index(i);
                C[(rb + int(coord[1])) * N + (cb + int(coord[0]))] = ({mtype})(cT[i]);
            }}
        }}
    """
    k = mx.fast.metal_kernel(name=f"fp_{mtype}_n{n_add}_{BM}x{BN}x{BK}",
                             input_names=["A0", "A1", "B0", "B1", "dims"], output_names=["C"],
                             source=src, header=HEADER, ensure_row_contiguous=True)
    M = K = N = 4096
    A0 = (mx.random.normal((M, K), dtype=mx.float32) / 64.0).astype(mx_dtype)
    A1 = (mx.random.normal((M, K), dtype=mx.float32) / 64.0).astype(mx_dtype)
    B0 = (mx.random.normal((N, K), dtype=mx.float32) / 64.0).astype(mx_dtype)
    B1 = (mx.random.normal((N, K), dtype=mx.float32) / 64.0).astype(mx_dtype)
    dims = mx.array([M, K, N], dtype=mx.uint32)
    mx.eval(A0, A1, B0, B1, dims)
    mx.synchronize()
    flops = 2.0 * M * K * N
    med, mn = bench(lambda: k(inputs=[A0, A1, B0, B1, dims],
                              grid=(((M // BM) * (N // BN)) * 128, 1, 1),
                              threadgroup=(128, 1, 1), output_shapes=[(M, N)], output_dtypes=[mx_dtype])[0])
    print(f"  [FusedPrologue {mtype:<6} n_add={n_add} {BM}x{BN}x{BK}] 4096^3: med={med:6.3f}ms -> {flops/1e12/(med/1e3):6.2f} TF (peak {flops/1e12/(mn/1e3):6.2f})")


if __name__ == "__main__":
    check_feature_macros()
    print("\n=== 2. Native Packed Formats (FP8, FP4, INT8xINT4) ===")
    probe_packed_gemm("fp8_e4m3", "metal_fp8_e4m3_format", "metal_fp8_e4m3_format", "float", mx.float32, 1, 1)
    probe_packed_gemm("fp8_e5m2", "metal_fp8_e5m2_format", "metal_fp8_e5m2_format", "float", mx.float32, 1, 1)
    probe_packed_gemm("fp4_e2m1", "metal_fp4_e2m1_format", "metal_fp4_e2m1_format", "float", mx.float32, 2, 2)
    probe_packed_gemm("int8_x_int4", "int8_t", "int4b_format", "int32_t", mx.int32, 1, 2)
    probe_packed_gemm("int8_x_int2", "int8_t", "int2b_format", "int32_t", mx.int32, 1, 4)

    print("\n=== 3. Hardware Multiplane Blockwise-32 Scaling (MXFP8 / MXINT8) ===")
    probe_blockwise_mxfp8_or_mxint8("mxfp8", "metal_fp8_e4m3_format", "float", mx.float32)
    probe_blockwise_mxfp8_or_mxint8("mxint8", "int8_t", "float", mx.float32)

    print("\n=== 4. Zero-Copy Fused-Prologue NAX Speed Probe ===")
    probe_fused_prologue_nax("half", mx.float16, False, n_add=1, BM=64, BN=64, BK=32)
    probe_fused_prologue_nax("half", mx.float16, False, n_add=2, BM=64, BN=64, BK=32)
    probe_fused_prologue_nax("half", mx.float16, False, n_add=2, BM=128, BN=64, BK=32)
    probe_fused_prologue_nax("bfloat", mx.bfloat16, False, n_add=2, BM=64, BN=64, BK=32)
    probe_fused_prologue_nax("float", mx.float32, True, n_add=2, BM=64, BN=64, BK=32)
