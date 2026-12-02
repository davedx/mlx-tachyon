"""
Deep Microarchitecture Probe on Apple M5 Max (applegpu_g17s):
1. Sweep NAX tile sizes, K-depth, simdgroups/TG, and accumulator types for fp16, bf16, fp32, int8.
2. Sweep SIMD occupancy (2, 4, 8, 16 simdgroups/TG) for fp16 and fp32.
3. Sweep Dual-Issue NAX + SIMD ratio (interleaved in same SG vs specialized SGs in same TG)
   to find the EXACT physical dual-issue TFLOP/s ceiling!
"""

import time
import statistics
import mlx.core as mx


def bench(fn, warmup=3, iters=10):
    for _ in range(warmup):
        out = fn()
        mx.eval(out)
    mx.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        mx.eval(out)
        mx.synchronize()
        t1 = time.perf_counter()
        ts.append((t1 - t0) * 1000.0)
    return statistics.median(ts), min(ts)


def probe_nax(name, mtype, atype, mx_in, mx_out, M, N, K, nsg, k_iters=512, num_tgs=4096):
    header = """
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
"""
    source = f"""
        threadgroup {mtype} As[{M} * {K}];
        threadgroup {mtype} Bs[{K} * {N}];
        uint tid = thread_index_in_threadgroup;
        uint tgs = threads_per_threadgroup.x;
        for (uint i = tid; i < {M} * {K}; i += tgs) As[i] = ({mtype})(inp[i & 1023]);
        for (uint i = tid; i < {K} * {N}; i += tgs) Bs[i] = ({mtype})(inp[(i + 13) & 1023]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        constexpr auto desc = matmul2d_descriptor(
            {M}, {N}, {K}, false, false, false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<desc, execution_simdgroups<{nsg}>> mm;
        auto tA = tensor<threadgroup {mtype}, dextents<int, 2>, tensor_inline>(As, dextents<int, 2>({K}, {M}));
        auto tB = tensor<threadgroup {mtype}, dextents<int, 2>, tensor_inline>(Bs, dextents<int, 2>({N}, {K}));
        auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), {atype}>();
        #pragma clang loop unroll(full)
        for (uint i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = ({atype})(0);

        for (uint k = 0; k < {k_iters}; ++k) {{
            mm.run(tA, tB, cT);
        }}

        {atype} s = 0;
        for (uint i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) s += cT[i];
        if (tid == 0) out[threadgroup_position_in_grid.x] = s;
    """
    try:
        k = mx.fast.metal_kernel(name=f"p_nax_{name}", input_names=["inp"], output_names=["out"], source=source, header=header)
        inp = mx.ones((1024,), dtype=mx_in)
        mx.eval(inp)
        mx.synchronize()
        threads = nsg * 32
        med, mn = bench(lambda: k(inputs=[inp], grid=(num_tgs * threads, 1, 1), threadgroup=(threads, 1, 1),
                                  output_shapes=[(num_tgs,)], output_dtypes=[mx_out])[0])
        ops = 2.0 * num_tgs * k_iters * M * N * K
        print(f"  [NAX {name:<22}] {M}x{N}x{K} sg={nsg:<2} -> med={ops/1e12/(med/1e3):6.2f} TFLOP/s (peak={ops/1e12/(mn/1e3):6.2f}, {med:.2f}ms)")
    except Exception as e:
        print(f"  [NAX {name:<22}] ERROR: {str(e)[:120]}")


def probe_simd(name, mtype, atype, mx_in, mx_out, nsg, k_iters=2048, num_tgs=4096):
    header = """
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
"""
    source = f"""
        simdgroup_matrix<{mtype}, 8, 8> a0, a1, a2, a3, b0, b1;
        simdgroup_matrix<{atype}, 8, 8> c00, c01, c10, c11, c20, c21, c30, c31;
        threadgroup {mtype} smem[64];
        uint tid = thread_index_in_threadgroup;
        if (tid < 64) smem[tid] = ({mtype})(inp[tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_load(a0, smem, 8); simdgroup_load(a1, smem, 8);
        simdgroup_load(a2, smem, 8); simdgroup_load(a3, smem, 8);
        simdgroup_load(b0, smem, 8); simdgroup_load(b1, smem, 8);
        c00 = make_filled_simdgroup_matrix<{atype}, 8, 8>(0);
        c01 = make_filled_simdgroup_matrix<{atype}, 8, 8>(0);
        c10 = make_filled_simdgroup_matrix<{atype}, 8, 8>(0);
        c11 = make_filled_simdgroup_matrix<{atype}, 8, 8>(0);
        c20 = make_filled_simdgroup_matrix<{atype}, 8, 8>(0);
        c21 = make_filled_simdgroup_matrix<{atype}, 8, 8>(0);
        c30 = make_filled_simdgroup_matrix<{atype}, 8, 8>(0);
        c31 = make_filled_simdgroup_matrix<{atype}, 8, 8>(0);

        for (uint k = 0; k < {k_iters}; ++k) {{
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
            simdgroup_multiply_accumulate(c20, a2, b0, c20);
            simdgroup_multiply_accumulate(c21, a2, b1, c21);
            simdgroup_multiply_accumulate(c30, a3, b0, c30);
            simdgroup_multiply_accumulate(c31, a3, b1, c31);
        }}

        threadgroup {atype} out_s[{nsg} * 64];
        uint sg = simdgroup_index_in_threadgroup;
        simdgroup_store(c00, out_s + sg * 64, 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) out[threadgroup_position_in_grid.x] = out_s[0];
    """
    try:
        k = mx.fast.metal_kernel(name=f"p_simd_{name}", input_names=["inp"], output_names=["out"], source=source, header=header)
        inp = mx.ones((64,), dtype=mx_in)
        mx.eval(inp)
        mx.synchronize()
        threads = nsg * 32
        med, mn = bench(lambda: k(inputs=[inp], grid=(num_tgs * threads, 1, 1), threadgroup=(threads, 1, 1),
                                  output_shapes=[(num_tgs,)], output_dtypes=[mx_out])[0])
        ops = nsg * 8.0 * 1024.0 * num_tgs * k_iters
        print(f"  [SIMD {name:<21}] sg={nsg:<2} -> med={ops/1e12/(med/1e3):6.2f} TFLOP/s (peak={ops/1e12/(mn/1e3):6.2f}, {med:.2f}ms)")
    except Exception as e:
        print(f"  [SIMD {name:<21}] ERROR: {str(e)[:120]}")


def probe_dual_interleaved(simd_mmas_per_nax, mtype="half", mx_in=mx.float16, k_iters=512, num_tgs=4096):
    """Same 4 simdgroups interleave NAX matmul2d(64,64,32) with N SIMD 8x8x8 MMAs per iter."""
    header = """
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
"""
    mma_lines = []
    for i in range(simd_mmas_per_nax):
        c = f"sc{i % 8}"
        a = f"sa{(i // 2) % 4}"
        b = f"sb{i % 2}"
        mma_lines.append(f"simdgroup_multiply_accumulate({c}, {a}, {b}, {c});")
    mma_block = "\n            ".join(mma_lines)

    source = f"""
        threadgroup {mtype} As[64 * 32];
        threadgroup {mtype} Bs[32 * 64];
        uint tid = thread_index_in_threadgroup;
        uint sg = simdgroup_index_in_threadgroup;
        for (uint i = tid; i < 64 * 32; i += 128) As[i] = ({mtype})(inp[i & 1023]);
        for (uint i = tid; i < 32 * 64; i += 128) Bs[i] = ({mtype})(inp[(i + 17) & 1023]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        constexpr auto desc = matmul2d_descriptor(64, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<4>> mm;
        auto tA = tensor<threadgroup {mtype}, dextents<int, 2>, tensor_inline>(As, dextents<int, 2>(32, 64));
        auto tB = tensor<threadgroup {mtype}, dextents<int, 2>, tensor_inline>(Bs, dextents<int, 2>(64, 32));
        auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        for (uint i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

        simdgroup_matrix<{mtype}, 8, 8> sa0, sa1, sa2, sa3, sb0, sb1;
        simdgroup_matrix<float, 8, 8> sc0, sc1, sc2, sc3, sc4, sc5, sc6, sc7;
        simdgroup_load(sa0, As, 8); simdgroup_load(sa1, As + 64, 8);
        simdgroup_load(sa2, As + 128, 8); simdgroup_load(sa3, As + 192, 8);
        simdgroup_load(sb0, Bs, 8); simdgroup_load(sb1, Bs + 64, 8);
        sc0 = make_filled_simdgroup_matrix<float, 8, 8>(0); sc1 = sc0; sc2 = sc0; sc3 = sc0;
        sc4 = sc0; sc5 = sc0; sc6 = sc0; sc7 = sc0;

        for (uint k = 0; k < {k_iters}; ++k) {{
            mm.run(tA, tB, cT);
            {mma_block}
        }}

        float sum = 0;
        for (uint i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) sum += cT[i];
        threadgroup float out_s[256];
        simdgroup_store(sc0, out_s + sg * 64, 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) out[threadgroup_position_in_grid.x] = sum + out_s[0];
    """
    k = mx.fast.metal_kernel(name=f"dual_inter_{mtype}_{simd_mmas_per_nax}", input_names=["inp"], output_names=["out"], source=source, header=header)
    inp = mx.ones((1024,), dtype=mx_in)
    mx.eval(inp)
    mx.synchronize()
    med, mn = bench(lambda: k(inputs=[inp], grid=(num_tgs * 128, 1, 1), threadgroup=(128, 1, 1),
                              output_shapes=[(num_tgs,)], output_dtypes=[mx.float32])[0])
    nax_ops = 2.0 * num_tgs * k_iters * 64 * 64 * 32
    simd_ops = 4.0 * simd_mmas_per_nax * 1024.0 * num_tgs * k_iters
    tot = nax_ops + simd_ops
    print(f"  [Interleaved {mtype} mmas={simd_mmas_per_nax:<3}] med={med:6.2f}ms -> total={tot/1e12/(med/1e3):6.2f} TFLOP/s (peak={tot/1e12/(mn/1e3):6.2f} | NAX={nax_ops/1e12/(med/1e3):5.2f} + SIMD={simd_ops/1e12/(med/1e3):5.2f})")


def probe_dual_specialized(simd_sgs, simd_mmas_per_iter, k_iters=512, num_tgs=4096):
    """
    Threadgroup Specialization:
    - Simdgroups 0..3 execute NAX matmul2d(64,64,32)
    - Simdgroups 4..(4+simd_sgs-1) execute SIMD simdgroup_multiply_accumulate
    CONCURRENTLY inside the SAME threadgroup!
    """
    header = """
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
"""
    mma_lines = []
    for i in range(simd_mmas_per_iter):
        c = f"sc{i % 8}"
        a = f"sa{(i // 2) % 4}"
        b = f"sb{i % 2}"
        mma_lines.append(f"simdgroup_multiply_accumulate({c}, {a}, {b}, {c});")
    mma_block = "\n                ".join(mma_lines)

    tot_sgs = 4 + simd_sgs
    threads = tot_sgs * 32
    source = f"""
        threadgroup half As[64 * 32];
        threadgroup half Bs[32 * 64];
        threadgroup float out_s[{tot_sgs} * 64];
        uint tid = thread_index_in_threadgroup;
        uint sg = simdgroup_index_in_threadgroup;
        for (uint i = tid; i < 64 * 32; i += {threads}) As[i] = (half)(inp[i & 1023]);
        for (uint i = tid; i < 32 * 64; i += {threads}) Bs[i] = (half)(inp[(i + 17) & 1023]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < 4) {{
            constexpr auto desc = matmul2d_descriptor(64, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<desc, execution_simdgroups<4>> mm;
            auto tA = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(As, dextents<int, 2>(32, 64));
            auto tB = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(Bs, dextents<int, 2>(64, 32));
            auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
            for (uint i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

            for (uint k = 0; k < {k_iters}; ++k) {{
                mm.run(tA, tB, cT);
            }}
            float sum = 0;
            for (uint i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) sum += cT[i];
            if (thread_index_in_simdgroup == 0) out_s[sg * 64] = sum;
        }} else {{
            simdgroup_matrix<half, 8, 8> sa0, sa1, sa2, sa3, sb0, sb1;
            simdgroup_matrix<float, 8, 8> sc0, sc1, sc2, sc3, sc4, sc5, sc6, sc7;
            simdgroup_load(sa0, As, 8); simdgroup_load(sa1, As + 64, 8);
            simdgroup_load(sa2, As + 128, 8); simdgroup_load(sa3, As + 192, 8);
            simdgroup_load(sb0, Bs, 8); simdgroup_load(sb1, Bs + 64, 8);
            sc0 = make_filled_simdgroup_matrix<float, 8, 8>(0); sc1 = sc0; sc2 = sc0; sc3 = sc0;
            sc4 = sc0; sc5 = sc0; sc6 = sc0; sc7 = sc0;

            for (uint k = 0; k < {k_iters}; ++k) {{
                {mma_block}
            }}
            simdgroup_store(sc0, out_s + sg * 64, 8);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {{
            float tot = 0;
            for (uint i = 0; i < {tot_sgs}; ++i) tot += out_s[i * 64];
            out[threadgroup_position_in_grid.x] = tot;
        }}
    """
    try:
        k = mx.fast.metal_kernel(name=f"dual_spec_sg{simd_sgs}_m{simd_mmas_per_iter}", input_names=["inp"], output_names=["out"], source=source, header=header)
        inp = mx.ones((1024,), dtype=mx.float16)
        mx.eval(inp)
        mx.synchronize()
        med, mn = bench(lambda: k(inputs=[inp], grid=(num_tgs * threads, 1, 1), threadgroup=(threads, 1, 1),
                                  output_shapes=[(num_tgs,)], output_dtypes=[mx.float32])[0])
        nax_ops = 2.0 * num_tgs * k_iters * 64 * 64 * 32
        simd_ops = simd_sgs * simd_mmas_per_iter * 1024.0 * num_tgs * k_iters
        tot = nax_ops + simd_ops
        print(f"  [Specialized 4NAX+{simd_sgs}SIMD mmas={simd_mmas_per_iter:<3}] med={med:6.2f}ms -> total={tot/1e12/(med/1e3):6.2f} TFLOP/s (peak={tot/1e12/(mn/1e3):6.2f} | NAX={nax_ops/1e12/(med/1e3):5.2f} + SIMD={simd_ops/1e12/(med/1e3):5.2f})")
    except Exception as e:
        print(f"  [Specialized 4NAX+{simd_sgs}SIMD] ERROR: {str(e)[:120]}")


if __name__ == "__main__":
    print("=== 1. NAX Tile & Scope Sweep ===")
    probe_nax("fp16_64x64x32_sg4", "half", "float", mx.float16, mx.float32, 64, 64, 32, 4, k_iters=512)
    probe_nax("fp16_64x64x32_hacc", "half", "half", mx.float16, mx.float16, 64, 64, 32, 4, k_iters=512)
    probe_nax("fp16_128x64x32_sg4", "half", "float", mx.float16, mx.float32, 128, 64, 32, 4, k_iters=256)
    probe_nax("fp16_128x128x32_sg4", "half", "float", mx.float16, mx.float32, 128, 128, 32, 4, k_iters=128)
    probe_nax("fp16_64x64x64_sg4", "half", "float", mx.float16, mx.float32, 64, 64, 64, 4, k_iters=256)
    probe_nax("fp16_32x32x32_sg1", "half", "float", mx.float16, mx.float32, 32, 32, 32, 1, k_iters=2048)
    probe_nax("bf16_128x64x32_sg4", "bfloat", "float", mx.bfloat16, mx.float32, 128, 64, 32, 4, k_iters=256)
    probe_nax("bf16_128x128x32_sg4", "bfloat", "float", mx.bfloat16, mx.float32, 128, 128, 32, 4, k_iters=128)
    probe_nax("fp32_64x64x32_sg4", "float", "float", mx.float32, mx.float32, 64, 64, 32, 4, k_iters=256)
    probe_nax("fp32_128x64x16_sg4", "float", "float", mx.float32, mx.float32, 128, 64, 16, 4, k_iters=256)
    probe_nax("fp32_32x32x32_sg1", "float", "float", mx.float32, mx.float32, 32, 32, 32, 1, k_iters=2048)
    probe_nax("int8_128x64x64_sg4", "int8_t", "int32_t", mx.int8, mx.int32, 128, 64, 64, 4, k_iters=256)
    probe_nax("int8_64x64x128_sg4", "int8_t", "int32_t", mx.int8, mx.int32, 64, 64, 128, 4, k_iters=256)

    print("\n=== 2. SIMD Occupancy Sweep ===")
    for nsg in [2, 4, 8, 16]:
        probe_simd(f"fp16_sg{nsg}", "half", "float", mx.float16, mx.float32, nsg, k_iters=2048 // (nsg // 2))
    for nsg in [2, 4, 8, 16]:
        probe_simd(f"fp32_sg{nsg}", "float", "float", mx.float32, mx.float32, nsg, k_iters=2048 // (nsg // 2))

    print("\n=== 3. Dual-Issue Interleaved (Same Simdgroups: NAX + SIMD) ===")
    for mmas in [0, 8, 16, 24, 32, 48, 64]:
        probe_dual_interleaved(mmas, "half", mx.float16, k_iters=512)

    print("\n=== 4. Dual-Issue Simdgroup-Specialized (4 NAX SGs + K SIMD SGs in same TG) ===")
    for simd_sgs, mmas in [(2, 32), (4, 16), (4, 32), (4, 48), (4, 64), (8, 24), (8, 32)]:
        probe_dual_specialized(simd_sgs, mmas, k_iters=512)
