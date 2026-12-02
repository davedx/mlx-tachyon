"""Diagnose timing breakdown of WS1/WS2: encode vs batched mx.matmul vs loop mx.matmul vs decode."""
import time, statistics
import mlx.core as mx
from exp2_exact_subcubic_fmm import ExactSubCubicMM

def bench(fn, w=3, n=8):
    for _ in range(w): mx.eval(fn())
    mx.synchronize()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        mx.eval(fn())
        mx.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(ts)

for dtype, dname in [(mx.bfloat16, "bfloat16"), (mx.float16, "float16"), (mx.float32, "float32")]:
    print(f"\n=== Breakdown ({dname}, 8192x8192x8192 NT) ===")
    fmm = ExactSubCubicMM(dtype)
    A = (mx.random.normal((8192, 8192), dtype=mx.float32) / 90.0).astype(dtype)
    B = (mx.random.normal((8192, 8192), dtype=mx.float32) / 90.0).astype(dtype)
    mx.eval(A, B); mx.synchronize()
    flops = 2.0 * 8192**3

    t_mlx = bench(lambda: mx.matmul(A, B.T))
    print(f"  MLX 8192^3 NT:            {t_mlx:6.2f} ms ({flops/1e12/(t_mlx/1e3):5.2f} TF)")

    # WS1 breakdown
    dims = mx.array([4096, 4096], dtype=mx.uint32)
    t_encA = bench(lambda: fmm.ws1_enc_A(inputs=[A, dims], grid=(4096*4096,1,1), threadgroup=(256,1,1), output_shapes=[(7,4096,4096)], output_dtypes=[dtype])[0])
    L = fmm.ws1_enc_A(inputs=[A, dims], grid=(4096*4096,1,1), threadgroup=(256,1,1), output_shapes=[(7,4096,4096)], output_dtypes=[dtype])[0]
    R = fmm.ws1_enc_B_nt(inputs=[B, dims], grid=(4096*4096,1,1), threadgroup=(256,1,1), output_shapes=[(7,4096,4096)], output_dtypes=[dtype])[0]
    mx.eval(L, R); mx.synchronize()
    t_bmm = bench(lambda: mx.matmul(L, mx.swapaxes(R, -1, -2)))
    t_loop = bench(lambda: [mx.matmul(L[i], R[i].T) for i in range(7)])
    P = mx.matmul(L, mx.swapaxes(R, -1, -2)); mx.eval(P); mx.synchronize()
    t_dec = bench(lambda: fmm.ws1_dec_C(inputs=[P, dims], grid=(4096*4096,1,1), threadgroup=(256,1,1), output_shapes=[(8192,8192)], output_dtypes=[dtype])[0])
    leaf_flops = 7 * 2.0 * 4096**3
    print(f"  WS1 encA: {t_encA:5.2f}ms | encB~{t_encA:5.2f}ms | batched_7x4096^3: {t_bmm:5.2f}ms ({leaf_flops/1e12/(t_bmm/1e3):5.2f} TF) | loop_7x4096^3: {t_loop:5.2f}ms ({leaf_flops/1e12/(t_loop/1e3):5.2f} TF) | decC: {t_dec:5.2f}ms")

    # WS2 breakdown
    dims2 = mx.array([2048, 2048], dtype=mx.uint32)
    t_enc2 = bench(lambda: fmm.ws2_enc_A(inputs=[A, dims2], grid=(2048*2048,1,1), threadgroup=(256,1,1), output_shapes=[(49,2048,2048)], output_dtypes=[dtype])[0])
    L2 = fmm.ws2_enc_A(inputs=[A, dims2], grid=(2048*2048,1,1), threadgroup=(256,1,1), output_shapes=[(49,2048,2048)], output_dtypes=[dtype])[0]
    R2 = fmm.ws2_enc_B_nt(inputs=[B, dims2], grid=(2048*2048,1,1), threadgroup=(256,1,1), output_shapes=[(49,2048,2048)], output_dtypes=[dtype])[0]
    mx.eval(L2, R2); mx.synchronize()
    t_bmm2 = bench(lambda: mx.matmul(L2, mx.swapaxes(R2, -1, -2)))
    P2 = mx.matmul(L2, mx.swapaxes(R2, -1, -2)); mx.eval(P2); mx.synchronize()
    t_dec2 = bench(lambda: fmm.ws2_dec_C(inputs=[P2, dims2], grid=(2048*2048,1,1), threadgroup=(256,1,1), output_shapes=[(8192,8192)], output_dtypes=[dtype])[0])
    leaf2_flops = 49 * 2.0 * 2048**3
    print(f"  WS2 encA: {t_enc2:5.2f}ms | encB~{t_enc2:5.2f}ms | batched_49x2048^3: {t_bmm2:5.2f}ms ({leaf2_flops/1e12/(t_bmm2/1e3):5.2f} TF) | decC: {t_dec2:5.2f}ms")
