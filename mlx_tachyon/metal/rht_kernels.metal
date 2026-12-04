// @KERNEL: rht_row_quant
        uint row = threadgroup_position_in_grid.x;
        uint M = dims[0], K = dims[1];
        if (row >= M) return;
        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tid = thread_index_in_threadgroup;
        device const ${IN_TYPE}* row_in = X + size_t(row) * K;
        device char2* row_out2 = (device char2*)(Xq + size_t(row) * K);
        threadgroup float smax[8];

        if (K <= 4096) {
            threadgroup float buf[4096];
            float local_max = 0.0f;
            for (uint k0 = sg * 64; k0 < K; k0 += 512) {
                uint idx = k0 + lane * 2;
                float v0 = float(row_in[idx]) ${MUL0};
                float v1 = float(row_in[idx + 1]) ${MUL1};
                rht64_raw(v0, v1, lane);
                buf[idx] = v0;
                buf[idx + 1] = v1;
                local_max = max(local_max, max(abs(v0), abs(v1)));
            }
            float sg_max = simd_max(local_max);
            if (lane == 0) smax[sg] = sg_max;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float row_max = max(max(max(smax[0], smax[1]), max(smax[2], smax[3])),
                                max(max(smax[4], smax[5]), max(smax[6], smax[7])));
            float inv_s = (row_max > 1e-30f) ? (127.0f / row_max) : 0.0f;
            if (tid == 0) S[row] = row_max;
            for (uint idx2 = tid; idx2 < K / 2; idx2 += 256) {
                row_out2[idx2] = char2(int8_t(rint(buf[idx2 * 2] * inv_s)),
                                       int8_t(rint(buf[idx2 * 2 + 1] * inv_s)));
            }
        } else {
            float local_max = 0.0f;
            for (uint k0 = sg * 64; k0 < K; k0 += 512) {
                uint idx = k0 + lane * 2;
                float v0 = float(row_in[idx]) ${MUL0};
                float v1 = float(row_in[idx + 1]) ${MUL1};
                rht64_raw(v0, v1, lane);
                local_max = max(local_max, max(abs(v0), abs(v1)));
            }
            float sg_max = simd_max(local_max);
            if (lane == 0) smax[sg] = sg_max;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float row_max = max(max(max(smax[0], smax[1]), max(smax[2], smax[3])),
                                max(max(smax[4], smax[5]), max(smax[6], smax[7])));
            float inv_s = (row_max > 1e-30f) ? (127.0f / row_max) : 0.0f;
            if (tid == 0) S[row] = row_max;
            for (uint k0 = sg * 64; k0 < K; k0 += 512) {
                uint idx = k0 + lane * 2;
                float v0 = float(row_in[idx]) ${MUL0};
                float v1 = float(row_in[idx + 1]) ${MUL1};
                rht64_raw(v0, v1, lane);
                row_out2[idx / 2] = char2(int8_t(rint(v0 * inv_s)), int8_t(rint(v1 * inv_s)));
            }
        }

// @KERNEL: sr_rht_row_quant
        uint row = threadgroup_position_in_grid.x;
        uint M = dims[0], K = dims[1], seed = dims[2];
        if (row >= M) return;
        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tid = thread_index_in_threadgroup;

        device const ${IN_TYPE}* row_in = X + size_t(row) * K;
        device char2* row_out2 = (device char2*)(Xq + size_t(row) * K);
        threadgroup float smax[8];

        if (K <= 4096) {
            threadgroup float buf[4096];
            float lmax = 0.0f;
            for (uint k0 = sg * 64; k0 < K; k0 += 512) {
                uint idx = k0 + lane * 2;
                float v0 = float(row_in[idx]);
                float v1 = float(row_in[idx + 1]);
                rht64_raw(v0, v1, lane);
                buf[idx] = v0;
                buf[idx + 1] = v1;
                lmax = max(lmax, max(abs(v0), abs(v1)));
            }
            float sgm = simd_max(lmax);
            if (lane == 0) smax[sg] = sgm;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float rmax = max(max(max(smax[0], smax[1]), max(smax[2], smax[3])),
                             max(max(smax[4], smax[5]), max(smax[6], smax[7])));
            float inv_s = (rmax > 1e-30f) ? (127.0f / rmax) : 0.0f;
            if (tid == 0) S[row] = rmax;
            for (uint idx2 = tid; idx2 < K / 2; idx2 += 256) {
                int8_t q0 = quant_val(buf[idx2 * 2],     inv_s, true, row, idx2 * 2,     seed);
                int8_t q1 = quant_val(buf[idx2 * 2 + 1], inv_s, true, row, idx2 * 2 + 1, seed);
                row_out2[idx2] = char2(q0, q1);
            }
        } else {
            float lmax = 0.0f;
            for (uint k0 = sg * 64; k0 < K; k0 += 512) {
                uint idx = k0 + lane * 2;
                float v0 = float(row_in[idx]);
                float v1 = float(row_in[idx + 1]);
                rht64_raw(v0, v1, lane);
                lmax = max(lmax, max(abs(v0), abs(v1)));
            }
            float sgm = simd_max(lmax);
            if (lane == 0) smax[sg] = sgm;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float rmax = max(max(max(smax[0], smax[1]), max(smax[2], smax[3])),
                             max(max(smax[4], smax[5]), max(smax[6], smax[7])));
            float inv_s = (rmax > 1e-30f) ? (127.0f / rmax) : 0.0f;
            if (tid == 0) S[row] = rmax;
            for (uint k0 = sg * 64; k0 < K; k0 += 512) {
                uint idx = k0 + lane * 2;
                float v0 = float(row_in[idx]);
                float v1 = float(row_in[idx + 1]);
                rht64_raw(v0, v1, lane);
                int8_t q0 = quant_val(v0, inv_s, true, row, idx,     seed);
                int8_t q1 = quant_val(v1, inv_s, true, row, idx + 1, seed);
                row_out2[idx / 2] = char2(q0, q1);
            }
        }

// @KERNEL: fast_diag_balance
        uint k = thread_position_in_grid.x;
        uint M = dims[0], N = dims[1], K = dims[2];
        if (k >= K) return;
        uint step_m = max(1u, M / 64u);
        uint step_n = max(1u, N / 64u);
        float sum_a = 0.0f, sum_b = 0.0f;
        for (uint i = 0; i < M; i += step_m) {
            float v = float(A[size_t(i) * K + k]);
            sum_a = fma(v, v, sum_a);
        }
        for (uint j = 0; j < N; j += step_n) {
            float v = float(B[size_t(j) * K + k]);
            sum_b = fma(v, v, sum_b);
        }
        float ra = sqrt(sum_a) + 1e-12f;
        float rb = sqrt(sum_b) + 1e-12f;
        float lam = clamp(sqrt(rb / ra), 1.0f / 256.0f, 256.0f);
        LA[k] = lam;
        LB[k] = 1.0f / lam;

// @KERNEL: col_rht64_atomic_p1
        uint K = dims[0], N = dims[1];
        uint N4 = N >> 2;
        uint n0 = threadgroup_position_in_grid.x * 64;
        uint k0 = threadgroup_position_in_grid.y * 64;
        if (n0 >= N || k0 >= K) return;
        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tid = thread_index_in_threadgroup;

        threadgroup float tile[64][65];
        device const ${IN4}* X4 = (device const ${IN4}*)X;
        uint n04 = n0 >> 2;
        #pragma clang loop unroll(full)
        for (uint i = tid; i < 1024; i += 128) {
            uint lk = i >> 4;
            uint ln4 = i & 15;
            float4 v = float4(X4[size_t(k0 + lk) * N4 + (n04 + ln4)]);
            uint ln = ln4 << 2;
            tile[lk][ln]     = v.x;
            tile[lk][ln + 1] = v.y;
            tile[lk][ln + 2] = v.z;
            tile[lk][ln + 3] = v.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint r = 0; r < 16; ++r) {
            uint ln = sg * 16 + r;
            float v0 = tile[lane * 2][ln];
            float v1 = tile[lane * 2 + 1][ln];
            rht64_raw(v0, v1, lane);
            float m = simd_max(max(abs(v0), abs(v1)));
            if (lane == 0) {
                atomic_fetch_max_explicit(&S_u32[n0 + ln], as_type<uint>(m), memory_order_relaxed);
            }
        }

// @KERNEL: col_rht64_vec4_p2
        uint K = dims[0], N = dims[1];
        uint N4 = N >> 2;
        uint n0 = threadgroup_position_in_grid.x * 64;
        uint k0 = threadgroup_position_in_grid.y * 64;
        if (n0 >= N || k0 >= K) return;
        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tid = thread_index_in_threadgroup;

        threadgroup float tile[64][65];
        threadgroup float inv_s_arr[64];
        if (tid < 64) {
            float s = as_type<float>(S_u32[n0 + tid]);
            inv_s_arr[tid] = (s > 1e-30f) ? (127.0f / s) : 0.0f;
            if (threadgroup_position_in_grid.y == 0) S_f32[n0 + tid] = s;
        }
        device const ${IN4}* X4 = (device const ${IN4}*)X;
        uint n04 = n0 >> 2;
        #pragma clang loop unroll(full)
        for (uint i = tid; i < 1024; i += 128) {
            uint lk = i >> 4;
            uint ln4 = i & 15;
            float4 v = float4(X4[size_t(k0 + lk) * N4 + (n04 + ln4)]);
            uint ln = ln4 << 2;
            tile[lk][ln]     = v.x;
            tile[lk][ln + 1] = v.y;
            tile[lk][ln + 2] = v.z;
            tile[lk][ln + 3] = v.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint r = 0; r < 16; ++r) {
            uint ln = sg * 16 + r;
            float v0 = tile[lane * 2][ln];
            float v1 = tile[lane * 2 + 1][ln];
            rht64_raw(v0, v1, lane);
            float inv_s = inv_s_arr[ln];
            device char2* dst2 = (device char2*)(Xq_T + size_t(n0 + ln) * K + k0 + lane * 2);
            *dst2 = char2(int8_t(rint(v0 * inv_s)), int8_t(rint(v1 * inv_s)));
        }

// @KERNEL: col_rht64_vec4_p2_sr
        uint K = dims[0], N = dims[1], seed = dims[2];
        uint N4 = N >> 2;
        uint n0 = threadgroup_position_in_grid.x * 64;
        uint k0 = threadgroup_position_in_grid.y * 64;
        if (n0 >= N || k0 >= K) return;
        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tid = thread_index_in_threadgroup;

        threadgroup float tile[64][65];
        threadgroup float inv_s_arr[64];
        if (tid < 64) {
            float s = as_type<float>(S_u32[n0 + tid]);
            inv_s_arr[tid] = (s > 1e-30f) ? (127.0f / s) : 0.0f;
            if (threadgroup_position_in_grid.y == 0) S_f32[n0 + tid] = s;
        }
        device const ${IN4}* X4 = (device const ${IN4}*)X;
        uint n04 = n0 >> 2;
        #pragma clang loop unroll(full)
        for (uint i = tid; i < 1024; i += 128) {
            uint lk = i >> 4;
            uint ln4 = i & 15;
            float4 v = float4(X4[size_t(k0 + lk) * N4 + (n04 + ln4)]);
            uint ln = ln4 << 2;
            tile[lk][ln]     = v.x;
            tile[lk][ln + 1] = v.y;
            tile[lk][ln + 2] = v.z;
            tile[lk][ln + 3] = v.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint r = 0; r < 16; ++r) {
            uint ln = sg * 16 + r;
            float v0 = tile[lane * 2][ln];
            float v1 = tile[lane * 2 + 1][ln];
            rht64_raw(v0, v1, lane);
            float inv_s = inv_s_arr[ln];
            uint out_row = n0 + ln;
            uint out_col0 = k0 + lane * 2;
            int8_t q0 = quant_val(v0, inv_s, true, out_row, out_col0,     seed);
            int8_t q1 = quant_val(v1, inv_s, true, out_row, out_col0 + 1, seed);
            device char2* dst2 = (device char2*)(Xq_T + size_t(out_row) * K + out_col0);
            *dst2 = char2(q0, q1);
        }

// @KERNEL: rht_quant_2slice
        uint row = threadgroup_position_in_grid.x;
        uint M = dims[0], K = dims[1];
        if (row >= M) return;
        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tid = thread_index_in_threadgroup;

        device const ${IN_TYPE}* row_in = X + size_t(row) * K;
        device char2* out0_2 = (device char2*)(X0 + size_t(row) * K);
        device char2* out1_2 = (device char2*)(X1 + size_t(row) * K);
        threadgroup float smax[8];

        float local_max0 = 0.0f;
        for (uint k0 = sg * 64; k0 < K; k0 += 512) {
            uint idx = k0 + lane * 2;
            float v0 = (idx < K) ? float(row_in[idx]) : 0.0f;
            float v1 = (idx + 1 < K) ? float(row_in[idx + 1]) : 0.0f;
            rht64_raw(v0, v1, lane);
            local_max0 = max(local_max0, max(abs(v0), abs(v1)));
        }
        float sg_max0 = simd_max(local_max0);
        if (lane == 0) smax[sg] = sg_max0;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float row_max0 = max(max(max(smax[0], smax[1]), max(smax[2], smax[3])),
                             max(max(smax[4], smax[5]), max(smax[6], smax[7])));
        float inv_s0 = (row_max0 > 1e-30f) ? (127.0f / row_max0) : 0.0f;
        float s0_step = row_max0 / 127.0f;
        float row_max1 = 0.5f * s0_step;
        float inv_s1 = (row_max1 > 1e-30f) ? (127.0f / row_max1) : 0.0f;
        if (tid == 0) { S0[row] = row_max0; S1[row] = row_max1; }

        for (uint k0 = sg * 64; k0 < K; k0 += 512) {
            uint idx = k0 + lane * 2;
            float v0 = (idx < K) ? float(row_in[idx]) : 0.0f;
            float v1 = (idx + 1 < K) ? float(row_in[idx + 1]) : 0.0f;
            rht64_raw(v0, v1, lane);
            float q0_a = rint(v0 * inv_s0);
            float q0_b = rint(v1 * inv_s0);
            float r0_a = v0 - q0_a * s0_step;
            float r0_b = v1 - q0_b * s0_step;
            if (idx + 1 < K) {
                out0_2[idx / 2] = char2(int8_t(q0_a), int8_t(q0_b));
                out1_2[idx / 2] = char2(int8_t(clamp(rint(r0_a * inv_s1), -127.0f, 127.0f)),
                                        int8_t(clamp(rint(r0_b * inv_s1), -127.0f, 127.0f)));
            }
        }

// @KERNEL: rht64_with_rms
        uint row = threadgroup_position_in_grid.x;
        uint M = dims[0], K = dims[1];
        if (row >= M) return;
        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tid = thread_index_in_threadgroup;

        device const ${IN_TYPE}* rin = X + size_t(row) * K;
        device half* rout = Xr + size_t(row) * K;

        float lsq = 0.0f;
        for (uint k0 = sg * 64; k0 < K; k0 += 512) {
            uint idx = k0 + lane * 2;
            float v0 = float(rin[idx]);
            float v1 = float(rin[idx + 1]);
            rht64_raw(v0, v1, lane);
            v0 *= 0.125f;
            v1 *= 0.125f;
            rout[idx]     = half(v0);
            rout[idx + 1] = half(v1);
            lsq = fma(v0, v0, fma(v1, v1, lsq));
        }
        float sgs = simd_sum(lsq);
        threadgroup float sbuf[8];
        if (lane == 0) sbuf[sg] = sgs;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tot = (sbuf[0] + sbuf[1] + sbuf[2] + sbuf[3]) + (sbuf[4] + sbuf[5] + sbuf[6] + sbuf[7]);
            RMS[row] = sqrt(tot / float(K));
        }
