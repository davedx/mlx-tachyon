"""
Hardware Microarchitecture Probe for Apple M5 Max (applegpu_g17s) via mx.fast.metal_kernel.

Tests:
1. Whether MetalPerformancePrimitives (mpp::tensor_ops::matmul2d) compiles in mx.fast.metal_kernel.
2. Raw compute peak of mpp::tensor_ops::matmul2d for float32, bfloat16, float16, int8.
3. Raw compute peak of simdgroup_multiply_accumulate for float32, float16.
4. Whether NAX (matmul2d) + SIMD (simdgroup_multiply_accumulate) can dual-issue concurrently!
5. True peak unified memory bandwidth with vectorized float4 Metal copy kernel.
6. Check if mx.compile / mx.addmm improves on mx.matmul baseline.
"""

import time
import statistics
import mlx.core as mx


def bench(fn, warmup=3, iters=10, batch_calls=1):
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


def test_metal_bw():
    """Vectorized float4 streaming copy to measure true unified memory bandwidth."""
    src = """
        uint idx = thread_position_in_grid.x;
        device const float4* a4 = (device const float4*)inp;
        device float4* o4 = (device float4*)out;
        o4[idx] = a4[idx];
    """
    k = mx.fast.metal_kernel(name="bw_copy4", input_names=["inp"], output_names=["out"], source=src)
    n = 128 * 1024 * 1024  # 512 MB read + 512 MB write = 1.07 GB
    a = mx.random.normal((n,), dtype=mx.float32)
    mx.eval(a)
    mx.synchronize()

    def run():
        return k(inputs=[a], grid=(n // 4, 1, 1), threadgroup=(256, 1, 1),
                 output_shapes=[(n,)], output_dtypes=[mx.float32])[0]

    med, mn = bench(run, warmup=3, iters=10)
    bytes_total = 2 * n * 4
    print(f"[BW float4 copy] 1.07 GB: med={med:.3f} ms ({bytes_total/1e9/(med/1e3):.1f} GB/s), peak={bytes_total/1e9/(mn/1e3):.1f} GB/s")


def test_nax_peak(dtype_name, metal_type, acc_type, mx_dtype, out_mx_dtype, tile_m=64, tile_n=64, tile_k=32, k_iters=512, num_tgs=4096):
    """Pure compute peak probe for mpp::tensor_ops::matmul2d (in-register/threadgroup loop)."""
    header = """
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
"""
    source = f"""
        threadgroup {metal_type} As[{tile_m} * {tile_k}];
        threadgroup {metal_type} Bs[{tile_k} * {tile_n}];

        uint tid = thread_index_in_threadgroup;
        uint tg_size = threads_per_threadgroup.x;
        for (uint i = tid; i < {tile_m} * {tile_k}; i += tg_size) {{
            As[i] = ({metal_type})(inp[i % 1024]);
        }}
        for (uint i = tid; i < {tile_k} * {tile_n}; i += tg_size) {{
            Bs[i] = ({metal_type})(inp[(i + 17) % 1024]);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        constexpr auto desc = matmul2d_descriptor(
            {tile_m}, {tile_n}, {tile_k},
            false, false, false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<desc, execution_simdgroups<4>> mm;

        auto tA = tensor<threadgroup {metal_type}, dextents<int, 2>, tensor_inline>(As, dextents<int, 2>({tile_k}, {tile_m}));
        auto tB = tensor<threadgroup {metal_type}, dextents<int, 2>, tensor_inline>(Bs, dextents<int, 2>({tile_n}, {tile_k}));
        auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), {acc_type}>();

        #pragma clang loop unroll(full)
        for (uint i = 0; i < cT.get_capacity(); ++i) {{
            if (cT.is_valid_element(i)) cT[i] = ({acc_type})(0);
        }}

        for (uint k = 0; k < {k_iters}; ++k) {{
            mm.run(tA, tB, cT);
        }}

        // Prevent dead-code elimination by writing one element per thread
        {acc_type} sum = 0;
        for (uint i = 0; i < cT.get_capacity(); ++i) {{
            if (cT.is_valid_element(i)) sum += cT[i];
        }}
        uint gid = thread_position_in_grid.x;
        if (tid == 0) {{
            out[threadgroup_position_in_grid.x] = sum;
        }}
    """
    try:
        k = mx.fast.metal_kernel(
            name=f"nax_peak_{dtype_name}_{tile_m}x{tile_n}x{tile_k}",
            input_names=["inp"],
            output_names=["out"],
            source=source,
            header=header,
        )
        inp = mx.ones((1024,), dtype=mx_dtype)
        mx.eval(inp)
        mx.synchronize()

        def run():
            return k(
                inputs=[inp],
                grid=(num_tgs * 128, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(num_tgs,)],
                output_dtypes=[out_mx_dtype],
            )[0]

        med, mn = bench(run, warmup=3, iters=10)
        ops = 2.0 * num_tgs * k_iters * tile_m * tile_n * tile_k
        print(f"[NAX peak {dtype_name:<8} {tile_m}x{tile_n}x{tile_k}] med={med:.3f} ms -> {ops/1e12/(med/1e3):.2f} TFLOP/s (peak {ops/1e12/(mn/1e3):.2f})")
        return ops / 1e12 / (med / 1e3)
    except Exception as e:
        print(f"[NAX peak {dtype_name:<8} {tile_m}x{tile_n}x{tile_k}] ERROR: {e}")
        return None


def test_simd_peak(dtype_name, metal_type, acc_type, mx_dtype, out_mx_dtype, k_iters=2048, num_tgs=4096):
    """Pure compute peak probe for classic simdgroup_multiply_accumulate."""
    header = """
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
"""
    source = f"""
        simdgroup_matrix<{metal_type}, 8, 8> a0, a1, b0, b1;
        simdgroup_matrix<{acc_type}, 8, 8> c00, c01, c10, c11;
        threadgroup {metal_type} smem[64];
        uint tid = thread_index_in_threadgroup;
        if (tid < 64) smem[tid] = ({metal_type})(inp[tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_load(a0, smem, 8);
        simdgroup_load(a1, smem, 8);
        simdgroup_load(b0, smem, 8);
        simdgroup_load(b1, smem, 8);
        c00 = make_filled_simdgroup_matrix<{acc_type}, 8, 8>(0);
        c01 = make_filled_simdgroup_matrix<{acc_type}, 8, 8>(0);
        c10 = make_filled_simdgroup_matrix<{acc_type}, 8, 8>(0);
        c11 = make_filled_simdgroup_matrix<{acc_type}, 8, 8>(0);

        for (uint k = 0; k < {k_iters}; ++k) {{
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }}

        threadgroup {acc_type} out_s[256];
        uint sg = simdgroup_index_in_threadgroup;
        simdgroup_store(c00, out_s + sg * 64, 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {{
            out[threadgroup_position_in_grid.x] = out_s[0] + out_s[64] + out_s[128] + out_s[192];
        }}
    """
    try:
        k = mx.fast.metal_kernel(
            name=f"simd_peak_{dtype_name}",
            input_names=["inp"],
            output_names=["out"],
            source=source,
            header=header,
        )
        inp = mx.ones((64,), dtype=mx_dtype)
        mx.eval(inp)
        mx.synchronize()

        def run():
            return k(
                inputs=[inp],
                grid=(num_tgs * 128, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(num_tgs,)],
                output_dtypes=[out_mx_dtype],
            )[0]

        med, mn = bench(run, warmup=3, iters=10)
        # 4 simdgroups per TG, 4 8x8x8 MMAs per iter -> 4 * 4 * 2 * 8^3 = 16384 ops/TG/iter
        ops = 16384.0 * num_tgs * k_iters
        print(f"[SIMD peak {dtype_name:<8}] med={med:.3f} ms -> {ops/1e12/(med/1e3):.2f} TFLOP/s (peak {ops/1e12/(mn/1e3):.2f})")
        return ops / 1e12 / (med / 1e3)
    except Exception as e:
        print(f"[SIMD peak {dtype_name:<8}] ERROR: {e}")
        return None


def test_dual_issue_nax_plus_simd(k_iters=512, num_tgs=4096):
    """Test whether NAX (matmul2d) and SIMD (simdgroup_multiply_accumulate) can dual-issue concurrently!"""
    header = """
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
"""
    source = f"""
        threadgroup half As[64 * 32];
        threadgroup half Bs[32 * 64];
        uint tid = thread_index_in_threadgroup;
        uint sg = simdgroup_index_in_threadgroup;
        uint tg_size = threads_per_threadgroup.x;
        for (uint i = tid; i < 64 * 32; i += tg_size) As[i] = (half)(inp[i % 1024]);
        for (uint i = tid; i < 32 * 64; i += tg_size) Bs[i] = (half)(inp[(i + 17) % 1024]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // NAX descriptor for 4 simdgroups
        constexpr auto desc = matmul2d_descriptor(
            64, 64, 32, false, false, false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<desc, execution_simdgroups<4>> mm;
        auto tA = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(As, dextents<int, 2>(32, 64));
        auto tB = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(Bs, dextents<int, 2>(64, 32));
        auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        for (uint i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

        // Also prepare SIMD matrices
        simdgroup_matrix<half, 8, 8> sa0, sa1, sb0, sb1;
        simdgroup_matrix<float, 8, 8> sc00, sc01, sc10, sc11;
        simdgroup_load(sa0, As, 8);
        simdgroup_load(sa1, As + 64, 8);
        simdgroup_load(sb0, Bs, 8);
        simdgroup_load(sb1, Bs + 64, 8);
        sc00 = make_filled_simdgroup_matrix<float, 8, 8>(0);
        sc01 = make_filled_simdgroup_matrix<float, 8, 8>(0);
        sc10 = make_filled_simdgroup_matrix<float, 8, 8>(0);
        sc11 = make_filled_simdgroup_matrix<float, 8, 8>(0);

        for (uint k = 0; k < {k_iters}; ++k) {{
            mm.run(tA, tB, cT);
            // 8 SIMD MMAs per NAX step = 4*8*1024 = 32768 ops vs NAX 2*64*64*32 = 262144 ops
            simdgroup_multiply_accumulate(sc00, sa0, sb0, sc00);
            simdgroup_multiply_accumulate(sc01, sa0, sb1, sc01);
            simdgroup_multiply_accumulate(sc10, sa1, sb0, sc10);
            simdgroup_multiply_accumulate(sc11, sa1, sb1, sc11);
            simdgroup_multiply_accumulate(sc00, sa1, sb1, sc00);
            simdgroup_multiply_accumulate(sc01, sa1, sb0, sc01);
            simdgroup_multiply_accumulate(sc10, sa0, sb1, sc10);
            simdgroup_multiply_accumulate(sc11, sa0, sb0, sc11);
        }}

        float sum = 0;
        for (uint i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) sum += cT[i];
        threadgroup float out_s[256];
        simdgroup_store(sc00, out_s + sg * 64, 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {{
            out[threadgroup_position_in_grid.x] = sum + out_s[0];
        }}
    """
    try:
        k = mx.fast.metal_kernel(
            name="dual_issue_nax_simd_fp16",
            input_names=["inp"],
            output_names=["out"],
            source=source,
            header=header,
        )
        inp = mx.ones((1024,), dtype=mx.float16)
        mx.eval(inp)
        mx.synchronize()

        def run():
            return k(
                inputs=[inp],
                grid=(num_tgs * 128, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(num_tgs,)],
                output_dtypes=[mx.float32],
            )[0]

        med, mn = bench(run, warmup=3, iters=10)
        nax_ops = 2.0 * num_tgs * k_iters * 64 * 64 * 32
        simd_ops = 4.0 * 8.0 * 1024.0 * num_tgs * k_iters
        tot_ops = nax_ops + simd_ops
        print(f"[DUAL NAX+SIMD fp16] med={med:.3f} ms -> total={tot_ops/1e12/(med/1e3):.2f} TFLOP/s (NAX-only equiv={nax_ops/1e12/(med/1e3):.2f})")
    except Exception as e:
        print(f"[DUAL NAX+SIMD fp16] ERROR: {e}")


def test_compile_baseline():
    """Verify if mx.compile changes matmul speed."""
    a = mx.random.normal((4096, 4096), dtype=mx.bfloat16) * (1.0 / 64.0)
    b = mx.random.normal((14336, 4096), dtype=mx.bfloat16) * (1.0 / 64.0)
    mx.eval(a, b)
    mx.synchronize()
    flops = 2.0 * 4096 * 4096 * 14336

    med1, _ = bench(lambda: mx.matmul(a, b.T), warmup=4, iters=12, batch_calls=3)
    compiled = mx.compile(lambda x, y: mx.matmul(x, y.T))
    med2, _ = bench(lambda: compiled(a, b), warmup=4, iters=12, batch_calls=3)
    print(f"[Baseline check 4096x4096x14336 bf16 NT] eager={flops/1e12/(med1/1e3):.2f} TFLOP/s ({med1:.3f} ms), mx.compile={flops/1e12/(med2/1e3):.2f} TFLOP/s ({med2:.3f} ms)")


if __name__ == "__main__":
    print("=== Apple M5 Max (applegpu_g17s) Hardware Microarchitecture Probes ===")
    test_metal_bw()
    test_compile_baseline()
    print("\n--- NAX mpp::tensor_ops::matmul2d Peak Compute Probes ---")
    test_nax_peak("fp16", "half", "float", mx.float16, mx.float32, 64, 64, 32, k_iters=512)
    test_nax_peak("fp16_128", "half", "float", mx.float16, mx.float32, 128, 64, 32, k_iters=256)
    test_nax_peak("bf16", "bfloat", "float", mx.bfloat16, mx.float32, 64, 64, 32, k_iters=512)
    test_nax_peak("fp32", "float", "float", mx.float32, mx.float32, 64, 64, 16, k_iters=512)
    test_nax_peak("int8", "int8_t", "int32_t", mx.int8, mx.int32, 64, 64, 64, k_iters=512)
    test_nax_peak("int8_32", "int8_t", "int32_t", mx.int8, mx.int32, 64, 64, 32, k_iters=512)
    print("\n--- SIMD simdgroup_multiply_accumulate Peak Compute Probes ---")
    test_simd_peak("fp16", "half", "float", mx.float16, mx.float32, k_iters=2048)
    test_simd_peak("fp32", "float", "float", mx.float32, mx.float32, k_iters=2048)
    print("\n--- Dual-Issue NAX + SIMD Concurrency Probe ---")
    test_dual_issue_nax_plus_simd(k_iters=512)
