"""
DCE-proof hardware microarchitecture verification on Apple M5 Max:
1. Verify ALL accumulators are summed/stored so ZERO dead-code elimination occurs.
2. Measure TRUE SIMD peak (fp16, fp32) and TRUE NAX peak (fp16, bf16, fp32, int8).
3. Measure TRUE Dual-Issue NAX + SIMD concurrency (with all SIMD accumulators live!).
4. Check numerical precision of MLX mx.matmul(float32) vs numpy float64 to see if MLX uses FP32 or TF32/NAX!
5. Test NAX matmul2d with compile_options math_mode="fast" and relaxed_precision=true!
"""

import time
import statistics
import numpy as np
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


def check_mlx_fp32_accuracy():
    """Check if MLX float32 matmul is true 23-bit FP32 or TF32 (10-bit mantissa)."""
    rng = np.random.default_rng(42)
    A = rng.standard_normal((1024, 1024)).astype(np.float32)
    B = rng.standard_normal((1024, 1024)).astype(np.float32)
    C_ref = A.astype(np.float64) @ B.astype(np.float64)
    C_mlx = np.array(mx.matmul(mx.array(A), mx.array(B)), dtype=np.float64)
    rel_err = np.linalg.norm(C_mlx - C_ref) / np.linalg.norm(C_ref)
    max_err = np.max(np.abs(C_mlx - C_ref))

    # Also compare with TF32-truncated inputs
    def to_tf32(x):
        u = x.view(np.uint32)
        u = (u + 0x1000) & 0xFFFFE000
        return u.view(np.float32)
    C_tf32 = to_tf32(A).astype(np.float64) @ to_tf32(B).astype(np.float64)
    tf32_err = np.linalg.norm(C_tf32 - C_ref) / np.linalg.norm(C_ref)
    mlx_vs_tf32 = np.linalg.norm(C_mlx - C_tf32) / np.linalg.norm(C_ref)
    print(f"[MLX FP32 Accuracy 1024^3] rel_err vs fp64 = {rel_err:.3e} (max={max_err:.3e})")
    print(f"  (reference TF32 rel_err = {tf32_err:.3e}; MLX vs TF32 = {mlx_vs_tf32:.3e})")


def probe_simd_true(name, mtype, atype, mx_in, mx_out, nsg=4, k_iters=512, num_tgs=4096):
    """DCE-proof SIMD peak: ALL 8 accumulators are stored & reduced!"""
    header = """
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
"""
    source = f"""
        simdgroup_matrix<{mtype}, 8, 8> a0, a1, a2, a3, b0, b1;
        simdgroup_matrix<{atype}, 8, 8> c0, c1, c2, c3, c4, c5, c6, c7;
        threadgroup {mtype} smem[256];
        uint tid = thread_index_in_threadgroup;
        uint sg = simdgroup_index_in_threadgroup;
        if (tid < 256) smem[tid] = ({mtype})(inp[tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_load(a0, smem + 0, 8);
        simdgroup_load(a1, smem + 64, 8);
        simdgroup_load(a2, smem + 128, 8);
        simdgroup_load(a3, smem + 192, 8);
        simdgroup_load(b0, smem + 0, 8);
        simdgroup_load(b1, smem + 64, 8);
        c0 = make_filled_simdgroup_matrix<{atype}, 8, 8>(0);
        c1 = make_filled_simdgroup_matrix<{atype}, 8, 8>(0);
        c2 = make_filled_simdgroup_matrix<{atype}, 8, 8>(0);
        c3 = make_filled_simdgroup_matrix<{atype}, 8, 8>(0);
        c4 = make_filled_simdgroup_matrix<{atype}, 8, 8>(0);
        c5 = make_filled_simdgroup_matrix<{atype}, 8, 8>(0);
        c6 = make_filled_simdgroup_matrix<{atype}, 8, 8>(0);
        c7 = make_filled_simdgroup_matrix<{atype}, 8, 8>(0);

        for (uint k = 0; k < {k_iters}; ++k) {{
            simdgroup_multiply_accumulate(c0, a0, b0, c0);
            simdgroup_multiply_accumulate(c1, a0, b1, c1);
            simdgroup_multiply_accumulate(c2, a1, b0, c2);
            simdgroup_multiply_accumulate(c3, a1, b1, c3);
            simdgroup_multiply_accumulate(c4, a2, b0, c4);
            simdgroup_multiply_accumulate(c5, a2, b1, c5);
            simdgroup_multiply_accumulate(c6, a3, b0, c6);
            simdgroup_multiply_accumulate(c7, a3, b1, c7);
        }}

        // Store ALL 8 accumulators so compiler cannot eliminate ANY of them!
        threadgroup {atype} out_s[{nsg} * 64];
        {atype} acc = 0;
        simdgroup_store(c0, out_s + sg * 64, 8); acc += out_s[sg * 64 + (tid & 31)];
        simdgroup_store(c1, out_s + sg * 64, 8); acc += out_s[sg * 64 + (tid & 31)];
        simdgroup_store(c2, out_s + sg * 64, 8); acc += out_s[sg * 64 + (tid & 31)];
        simdgroup_store(c3, out_s + sg * 64, 8); acc += out_s[sg * 64 + (tid & 31)];
        simdgroup_store(c4, out_s + sg * 64, 8); acc += out_s[sg * 64 + (tid & 31)];
        simdgroup_store(c5, out_s + sg * 64, 8); acc += out_s[sg * 64 + (tid & 31)];
        simdgroup_store(c6, out_s + sg * 64, 8); acc += out_s[sg * 64 + (tid & 31)];
        simdgroup_store(c7, out_s + sg * 64, 8); acc += out_s[sg * 64 + (tid & 31)];
        out_s[tid % ({nsg} * 64)] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {{
            {atype} s = 0;
            for (uint i = 0; i < {nsg} * 32; ++i) s += out_s[i];
            out[threadgroup_position_in_grid.x] = s;
        }}
    """
    k = mx.fast.metal_kernel(name=f"simd_true_{name}", input_names=["inp"], output_names=["out"], source=source, header=header)
    inp = mx.array(np.linspace(0.001, 0.01, 256), dtype=mx_in)
    mx.eval(inp)
    mx.synchronize()
    threads = nsg * 32
    res = k(inputs=[inp], grid=(num_tgs * threads, 1, 1), threadgroup=(threads, 1, 1),
            output_shapes=[(num_tgs,)], output_dtypes=[mx_out])[0]
    mx.eval(res)
    med, mn = bench(lambda: k(inputs=[inp], grid=(num_tgs * threads, 1, 1), threadgroup=(threads, 1, 1),
                              output_shapes=[(num_tgs,)], output_dtypes=[mx_out])[0])
    ops = nsg * 8.0 * 1024.0 * num_tgs * k_iters
    print(f"  [TRUE SIMD {name:<14}] sg={nsg:<2} val={float(res[0]):.4f} med={med:6.2f}ms -> {ops/1e12/(med/1e3):6.2f} TFLOP/s (peak={ops/1e12/(mn/1e3):6.2f})")


def probe_dual_true(simd_sgs, simd_mmas, k_iters=512, num_tgs=4096):
    """DCE-proof Dual-Issue: 4 NAX SGs + simd_sgs SIMD SGs, ALL accumulators live & reduced!"""
    header = """
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
"""
    mma_lines = []
    for i in range(simd_mmas):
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
        uint lane = thread_index_in_simdgroup;
        for (uint i = tid; i < 64 * 32; i += {threads}) As[i] = (half)(inp[i & 255]);
        for (uint i = tid; i < 32 * 64; i += {threads}) Bs[i] = (half)(inp[(i + 17) & 255]);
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
            out_s[sg * 64 + lane] = sum;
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
            float acc = 0;
            simdgroup_store(sc0, out_s + sg * 64, 8); acc += out_s[sg * 64 + lane];
            simdgroup_store(sc1, out_s + sg * 64, 8); acc += out_s[sg * 64 + lane];
            simdgroup_store(sc2, out_s + sg * 64, 8); acc += out_s[sg * 64 + lane];
            simdgroup_store(sc3, out_s + sg * 64, 8); acc += out_s[sg * 64 + lane];
            simdgroup_store(sc4, out_s + sg * 64, 8); acc += out_s[sg * 64 + lane];
            simdgroup_store(sc5, out_s + sg * 64, 8); acc += out_s[sg * 64 + lane];
            simdgroup_store(sc6, out_s + sg * 64, 8); acc += out_s[sg * 64 + lane];
            simdgroup_store(sc7, out_s + sg * 64, 8); acc += out_s[sg * 64 + lane];
            out_s[sg * 64 + lane] = acc;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {{
            float tot = 0;
            for (uint i = 0; i < {tot_sgs}; ++i)
                for (uint j = 0; j < 32; ++j)
                    tot += out_s[i * 64 + j];
            out[threadgroup_position_in_grid.x] = tot;
        }}
    """
    k = mx.fast.metal_kernel(name=f"dual_true_sg{simd_sgs}_m{simd_mmas}", input_names=["inp"], output_names=["out"], source=source, header=header)
    inp = mx.array(np.linspace(0.001, 0.01, 256), dtype=mx.float16)
    mx.eval(inp)
    mx.synchronize()
    med, mn = bench(lambda: k(inputs=[inp], grid=(num_tgs * threads, 1, 1), threadgroup=(threads, 1, 1),
                              output_shapes=[(num_tgs,)], output_dtypes=[mx.float32])[0])
    nax_ops = 2.0 * num_tgs * k_iters * 64 * 64 * 32
    simd_ops = simd_sgs * simd_mmas * 1024.0 * num_tgs * k_iters
    tot = nax_ops + simd_ops
    print(f"  [TRUE DUAL 4NAX+{simd_sgs}SIMD m={simd_mmas:<2}] med={med:6.2f}ms -> total={tot/1e12/(med/1e3):6.2f} TFLOP/s (peak={tot/1e12/(mn/1e3):6.2f} | NAX={nax_ops/1e12/(med/1e3):5.2f} + SIMD={simd_ops/1e12/(med/1e3):5.2f})")


def probe_nax_fp32_relaxed(k_iters=512, num_tgs=4096):
    """Test NAX fp32 with relaxed_precision=true and fast math!"""
    header = """
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
"""
    for relaxed in [False, True]:
        for math_mode in ["safe", "fast"]:
            rel_str = "true" if relaxed else "false"
            source = f"""
                threadgroup float As[64 * 32];
                threadgroup float Bs[32 * 64];
                uint tid = thread_index_in_threadgroup;
                for (uint i = tid; i < 64 * 32; i += 128) As[i] = inp[i & 255];
                for (uint i = tid; i < 32 * 64; i += 128) Bs[i] = inp[(i + 13) & 255];
                threadgroup_barrier(mem_flags::mem_threadgroup);

                constexpr auto desc = matmul2d_descriptor(
                    64, 64, 32, false, false, {rel_str},
                    matmul2d_descriptor::mode::multiply_accumulate
                );
                matmul2d<desc, execution_simdgroups<4>> mm;
                auto tA = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(As, dextents<int, 2>(32, 64));
                auto tB = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(Bs, dextents<int, 2>(64, 32));
                auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
                for (uint i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
                for (uint k = 0; k < {k_iters}; ++k) mm.run(tA, tB, cT);
                float s = 0;
                for (uint i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) s += cT[i];
                if (tid == 0) out[threadgroup_position_in_grid.x] = s;
            """
            k = mx.fast.metal_kernel(
                name=f"nax_fp32_rel{int(relaxed)}_{math_mode}",
                input_names=["inp"], output_names=["out"], source=source, header=header,
                compile_options={"math_mode": math_mode},
            )
            inp = mx.array(np.linspace(0.001, 0.01, 256), dtype=mx.float32)
            mx.eval(inp)
            mx.synchronize()
            med, mn = bench(lambda: k(inputs=[inp], grid=(num_tgs * 128, 1, 1), threadgroup=(128, 1, 1),
                                      output_shapes=[(num_tgs,)], output_dtypes=[mx.float32])[0])
            ops = 2.0 * num_tgs * k_iters * 64 * 64 * 32
            print(f"  [NAX fp32 relaxed={str(relaxed):<5} math={math_mode:<4}] med={med:6.2f}ms -> {ops/1e12/(med/1e3):6.2f} TFLOP/s (peak={ops/1e12/(mn/1e3):6.2f})")


if __name__ == "__main__":
    check_mlx_fp32_accuracy()
    print("\n=== DCE-Proof SIMD Peak ===")
    probe_simd_true("fp16_sg4", "half", "float", mx.float16, mx.float32, nsg=4, k_iters=512)
    probe_simd_true("fp16_sg8", "half", "float", mx.float16, mx.float32, nsg=8, k_iters=256)
    probe_simd_true("fp32_sg4", "float", "float", mx.float32, mx.float32, nsg=4, k_iters=512)
    probe_simd_true("fp32_sg8", "float", "float", mx.float32, mx.float32, nsg=8, k_iters=256)
    print("\n=== NAX FP32 Relaxed / Fast-Math Probe ===")
    probe_nax_fp32_relaxed(k_iters=256)
    print("\n=== DCE-Proof Dual-Issue (4 NAX SGs + K SIMD SGs) ===")
    probe_dual_true(0, 0, k_iters=512)
    probe_dual_true(2, 16, k_iters=512)
    probe_dual_true(4, 8, k_iters=512)
    probe_dual_true(4, 16, k_iters=512)
    probe_dual_true(4, 24, k_iters=512)
    probe_dual_true(4, 32, k_iters=512)
    probe_dual_true(8, 16, k_iters=512)
