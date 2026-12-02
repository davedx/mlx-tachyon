"""
Experiment 11B: Fix Batch-Major L2 Grid Scheduling in Smirnov <3,3,6; 40> + RHT-INT8-NAX
to break Apple M5 Max's 122.4 TOPS physical INT8 silicon ceiling!
"""

import time, statistics
import mlx.core as mx
from exp10_smirnov336_and_tlb_fmm import parse_fmma_336, make_smirnov336_encA, make_smirnov336_encB_nt, make_smirnov336_decC
from exp11_smirnov_int8_and_atomic_rht import make_rht64_rotate_only, make_fast_vec4_row_quant

NAX_HEADER = """
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
"""


def make_batch_major_int8_nax_nt(BM=128, BN=64, nsg=4, out_type="bfloat", swizzle_w=8):
    """1D batch-major swizzled grid so each batch completes in L2 before the next batch starts!"""
    inv_norm = "(1.0f / (127.0f * 127.0f))"
    src = f"""
        constexpr int BM = {BM};
        constexpr int BN = {BN};
        int B = int(dims[0]), M = int(dims[1]), K = int(dims[2]), N = int(dims[3]);
        uint num_m = (uint(M) + BM - 1) / BM;
        uint num_n = (uint(N) + BN - 1) / BN;
        uint tiles_per_batch = num_m * num_n;
        uint global_tg = threadgroup_position_in_grid.x;
        uint batch_id = global_tg / tiles_per_batch;
        if (int(batch_id) >= B) return;
        uint lid = global_tg % tiles_per_batch;

        constexpr uint SW = {swizzle_w};
        uint gs = SW * num_n;
        uint gid = lid / gs;
        uint fm = gid * SW;
        uint gm = min(SW, num_m - fm);
        uint ig = lid % gs;
        int tm = int(fm + (ig % gm));
        int tn = int(ig / gm);

        int rb = tm * BM, cb = tn * BN;
        if (rb >= M || cb >= N) return;

        size_t offA = size_t(batch_id) * size_t(M) * size_t(K);
        size_t offB = size_t(batch_id) * size_t(N) * size_t(K);
        size_t offC = size_t(batch_id) * size_t(M) * size_t(N);

        auto Af = tensor<device int8_t, dextents<int, 2>, tensor_inline>(const_cast<device int8_t*>(Aq + offA), dextents<int, 2>(K, M));
        auto Bf = tensor<device int8_t, dextents<int, 2>, tensor_inline>(const_cast<device int8_t*>(Bq + offB), dextents<int, 2>(K, N));

        constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<{nsg}>> mm;
        auto sA_t = Af.slice<dynamic_extent, BM>(0, rb);
        auto sB_t = Bf.slice<dynamic_extent, BN>(0, cb);
        auto c_i32 = mm.get_destination_cooperative_tensor<decltype(sA_t), decltype(sB_t), int32_t>();
        mm.run(sA_t, sB_t, c_i32);

        threadgroup float sA_s[BM];
        threadgroup float sB_s[BN];
        uint tid = thread_index_in_threadgroup;
        uint tgs = threads_per_threadgroup.x;
        device const float* sA_b = sA + size_t(batch_id) * size_t(M);
        device const float* sB_b = sB + size_t(batch_id) * size_t(N);
        for (uint i = tid; i < BM; i += tgs) sA_s[i] = (rb + int(i) < M) ? sA_b[rb + i] : 0.0f;
        for (uint i = tid; i < BN; i += tgs) sB_s[i] = (cb + int(i) < N) ? sB_b[cb + i] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device {out_type}* C_b = C + offC;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < c_i32.get_capacity(); ++i) {{
            if (c_i32.is_valid_element(i)) {{
                auto coord = c_i32.get_multidimensional_index(i);
                int gm_i = rb + int(coord[1]);
                int gn_i = cb + int(coord[0]);
                if (gm_i < M && gn_i < N) {{
                    C_b[size_t(gm_i) * N + gn_i] = ({out_type})(float(c_i32[i]) * sA_s[coord[1]] * sB_s[coord[0]] * {inv_norm});
                }}
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"bm_i8_nt_{BM}x{BN}_{out_type}",
        input_names=["Aq", "Bq", "sA", "sB", "dims"],
        output_names=["C"],
        source=src, header=NAX_HEADER, ensure_row_contiguous=True,
    )


def bench(fn, warmup=2, iters=5):
    for _ in range(warmup):
        mx.eval(fn())
    mx.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        mx.eval(fn())
        mx.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(ts), min(ts)


def main():
    encA_l, encB_l, decC_l = parse_fmma_336()
    rht_bf = make_rht64_rotate_only("bfloat", "half")
    encA_h = make_smirnov336_encA(encA_l, "half", "half", with_eq=False)
    encB_h = make_smirnov336_encB_nt(encB_l, "half", "half", with_eq=False)
    vec4_q = make_fast_vec4_row_quant("half")
    bgemm = make_batch_major_int8_nax_nt(128, 64, 4, "bfloat")
    decC = make_smirnov336_decC(decC_l, "bfloat", "bfloat", with_eq=False)

    def smirnov_int8_bm(A, B):
        M, K = A.shape
        N, _ = B.shape
        m, k, n = M // 3, K // 3, N // 6
        Ar = rht_bf(inputs=[A, mx.array([M, K], dtype=mx.uint32)], grid=(M * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(M, K)], output_dtypes=[mx.float16])[0]
        Br = rht_bf(inputs=[B, mx.array([N, K], dtype=mx.uint32)], grid=(N * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(N, K)], output_dtypes=[mx.float16])[0]
        L = encA_h(inputs=[Ar, mx.array([m, k], dtype=mx.uint32)], grid=((m * k) // 4, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(40, m, k)], output_dtypes=[mx.float16])[0]
        R = encB_h(inputs=[Br, mx.array([n, k], dtype=mx.uint32)], grid=((n * k) // 4, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(40, n, k)], output_dtypes=[mx.float16])[0]
        Lq, sL = vec4_q(inputs=[L, mx.array([40 * m, k], dtype=mx.uint32)], grid=(40 * m * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(40, m, k), (40, m)], output_dtypes=[mx.int8, mx.float32])
        Rq, sR = vec4_q(inputs=[R, mx.array([40 * n, k], dtype=mx.uint32)], grid=(40 * n * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(40, n, k), (40, n)], output_dtypes=[mx.int8, mx.float32])
        num_m = (m + 127) // 128
        num_n = (n + 63) // 64
        P = bgemm(inputs=[Lq, Rq, sL, sR, mx.array([40, m, k, n], dtype=mx.uint32)],
                  grid=(40 * num_m * num_n * 128, 1, 1), threadgroup=(128, 1, 1),
                  output_shapes=[(40, m, n)], output_dtypes=[mx.bfloat16])[0]
        return decC(inputs=[P, mx.array([m, n], dtype=mx.uint32)], grid=((m * n) // 4, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(M, N)], output_dtypes=[mx.bfloat16])[0]

    print("=== Batch-Major L2-Friendly Smirnov <3,3,6; 40> + RHT-INT8-NAX (bfloat16 NT) ===")
    for N in [12288, 15360, 18432]:
        mx.clear_cache()
        A = (mx.random.normal((N, N), dtype=mx.float32) / (N ** 0.5)).astype(mx.bfloat16)
        B = (mx.random.normal((N, N), dtype=mx.float32) / (N ** 0.5)).astype(mx.bfloat16)
        mx.eval(A, B); mx.synchronize()
        flops = 2.0 * (N ** 3)
        m_mlx, _ = bench(lambda: mx.matmul(A, B.T), warmup=2, iters=4)
        mx.clear_cache()
        m_sm, mn_sm = bench(lambda: smirnov_int8_bm(A, B), warmup=2, iters=5)
        tf_mlx = flops / 1e12 / (m_mlx / 1e3)
        tf_sm = flops / 1e12 / (m_sm / 1e3)
        tf_pk = flops / 1e12 / (mn_sm / 1e3)
        print(f"  {N}x{N}x{N:<6} | MLX={tf_mlx:6.2f} TF ({m_mlx:6.1f}ms) | Smirnov-INT8={tf_sm:6.2f} TF (peak {tf_pk:6.2f} TF, {m_sm:6.1f}ms) | {(tf_sm/tf_mlx-1)*100:+6.1f}%")
        del A, B; mx.clear_cache()


if __name__ == "__main__":
    main()
