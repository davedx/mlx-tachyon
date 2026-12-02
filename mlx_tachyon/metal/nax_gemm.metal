// @KERNEL: nt_fastpath_int8_nax
        constexpr int BM = ${BM};
        constexpr int BN = ${BN};
        int M = int(dims[0]), K = int(dims[1]), N = int(dims[2]);

        uint num_m = (uint(M) + BM - 1) / BM;
        uint num_n = (uint(N) + BN - 1) / BN;
        uint lid = threadgroup_position_in_grid.x;
        constexpr uint SW = ${SWIZZLE_W};
        uint gs = SW * num_n;
        uint gid = lid / gs;
        uint fm = gid * SW;
        uint gm = min(SW, num_m - fm);
        uint ig = lid % gs;
        int tm = int(fm + (ig % gm));
        int tn = int(ig / gm);

        int rb = tm * BM, cb = tn * BN;
        if (rb >= M || cb >= N) return;

        auto Af = tensor<device int8_t, dextents<int, 2>, tensor_inline>(const_cast<device int8_t*>(Aq), dextents<int, 2>(K, M));
        auto Bf = tensor<device int8_t, dextents<int, 2>, tensor_inline>(const_cast<device int8_t*>(Bq), dextents<int, 2>(K, N));

        constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<${NSG}>> mm;
        auto sA_t = Af.slice<dynamic_extent, BM>(0, rb);
        auto sB_t = Bf.slice<dynamic_extent, BN>(0, cb);
        auto c_i32 = mm.get_destination_cooperative_tensor<decltype(sA_t), decltype(sB_t), int32_t>();
        mm.run(sA_t, sB_t, c_i32);

        threadgroup float sA_s[BM];
        threadgroup float sB_s[BN];
        uint tid = thread_index_in_threadgroup;
        uint tgs = threads_per_threadgroup.x;
        for (uint i = tid; i < BM; i += tgs) sA_s[i] = (rb + int(i) < M) ? sA[rb + i] : 0.0f;
        for (uint i = tid; i < BN; i += tgs) sB_s[i] = (cb + int(i) < N) ? sB[cb + i] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint i = 0; i < c_i32.get_capacity(); ++i) {
            if (c_i32.is_valid_element(i)) {
                auto coord = c_i32.get_multidimensional_index(i);
                int gm_i = rb + int(coord[1]);
                int gn_i = cb + int(coord[0]);
                if (gm_i < M && gn_i < N) {
                    C[size_t(gm_i) * N + gn_i] = (${OUT_TYPE})(float(c_i32[i]) * sA_s[coord[1]] * sB_s[coord[0]] * (1.0f / (64.0f * 127.0f * 127.0f)));
                }
            }
        }

// @KERNEL: batch_major_int8_nax_nt
        constexpr int BM = ${BM};
        constexpr int BN = ${BN};
        int B = int(dims[0]), M = int(dims[1]), K = int(dims[2]), N = int(dims[3]);
        uint num_m = (uint(M) + BM - 1) / BM;
        uint num_n = (uint(N) + BN - 1) / BN;
        uint tiles_per_batch = num_m * num_n;
        uint global_tg = threadgroup_position_in_grid.x;
        uint batch_id = global_tg / tiles_per_batch;
        if (int(batch_id) >= B) return;
        uint lid = global_tg % tiles_per_batch;

        constexpr uint SW = ${SWIZZLE_W};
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
        matmul2d<desc, execution_simdgroups<${NSG}>> mm;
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

        device ${OUT_TYPE}* C_b = C + offC;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < c_i32.get_capacity(); ++i) {
            if (c_i32.is_valid_element(i)) {
                auto coord = c_i32.get_multidimensional_index(i);
                int gm_i = rb + int(coord[1]);
                int gn_i = cb + int(coord[0]);
                if (gm_i < M && gn_i < N) {
                    C_b[size_t(gm_i) * N + gn_i] = (${OUT_TYPE})(float(c_i32[i]) * sA_s[coord[1]] * sB_s[coord[0]] * (1.0f / (127.0f * 127.0f)));
                }
            }
        }

// @KERNEL: int8_nax_ozaki2_fused
        constexpr int BM = ${BM};
        constexpr int BN = ${BN};
        int M = int(dims[0]), K = int(dims[1]), N = int(dims[2]);
        uint num_m = (uint(M) + BM - 1) / BM;
        uint num_n = (uint(N) + BN - 1) / BN;
        uint lid = threadgroup_position_in_grid.x;
        constexpr uint SW = ${SWIZZLE_W};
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
        uint tgs = threads_per_threadgroup.x;
        auto A0f = tensor<device int8_t, dextents<int, 2>, tensor_inline>(const_cast<device int8_t*>(A0), dextents<int, 2>(K, M));
        auto A1f = tensor<device int8_t, dextents<int, 2>, tensor_inline>(const_cast<device int8_t*>(A1), dextents<int, 2>(K, M));
        auto B0f = tensor<device int8_t, dextents<int, 2>, tensor_inline>(const_cast<device int8_t*>(B0), dextents<int, 2>(K, N));
        auto B1f = tensor<device int8_t, dextents<int, 2>, tensor_inline>(const_cast<device int8_t*>(B1), dextents<int, 2>(K, N));

        constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<${NSG}>> mm;
        auto tA0 = A0f.slice<dynamic_extent, BM>(0, rb);
        auto tA1 = A1f.slice<dynamic_extent, BM>(0, rb);
        auto tB0 = B0f.slice<dynamic_extent, BN>(0, cb);
        auto tB1 = B1f.slice<dynamic_extent, BN>(0, cb);
        auto c_i32 = mm.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), int32_t>();

        threadgroup float Cf[BM * BN];
        threadgroup float sA0_s[BM], sA1_s[BM], sB0_s[BN], sB1_s[BN];
        for (uint i = tid; i < BM; i += tgs) {
            sA0_s[i] = (rb + int(i) < M) ? sA0[rb + i] : 0.0f;
            sA1_s[i] = (rb + int(i) < M) ? sA1[rb + i] : 0.0f;
        }
        for (uint i = tid; i < BN; i += tgs) {
            sB0_s[i] = (cb + int(i) < N) ? sB0[cb + i] : 0.0f;
            sB1_s[i] = (cb + int(i) < N) ? sB1[cb + i] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        constexpr float INV_NORM = 1.0f / (64.0f * 127.0f * 127.0f);
        mm.run(tA0, tB0, c_i32);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < c_i32.get_capacity(); ++i) {
            if (c_i32.is_valid_element(i)) {
                auto c = c_i32.get_multidimensional_index(i);
                Cf[c[1] * BN + c[0]] = float(c_i32[i]) * (sA0_s[c[1]] * sB0_s[c[0]] * INV_NORM);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        mm.run(tA0, tB1, c_i32);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < c_i32.get_capacity(); ++i) {
            if (c_i32.is_valid_element(i)) {
                auto c = c_i32.get_multidimensional_index(i);
                Cf[c[1] * BN + c[0]] = fma(float(c_i32[i]), sA0_s[c[1]] * sB1_s[c[0]] * INV_NORM, Cf[c[1] * BN + c[0]]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        mm.run(tA1, tB0, c_i32);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < c_i32.get_capacity(); ++i) {
            if (c_i32.is_valid_element(i)) {
                auto c = c_i32.get_multidimensional_index(i);
                Cf[c[1] * BN + c[0]] = fma(float(c_i32[i]), sA1_s[c[1]] * sB0_s[c[0]] * INV_NORM, Cf[c[1] * BN + c[0]]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < BM * BN; idx += tgs) {
            uint lm = idx / BN, ln = idx % BN;
            int gm_i = rb + int(lm), gn_i = cb + int(ln);
            if (gm_i < M && gn_i < N) C[size_t(gm_i) * N + gn_i] = (${OUT_TYPE})(Cf[idx]);
        }

// @KERNEL: row_pow2_scale_only
        uint row = threadgroup_position_in_grid.x;
        uint M = dims[0], K = dims[1];
        if (row >= M) return;
        uint K4 = K >> 2;
        uint tid = thread_index_in_threadgroup;
        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;

        device const ${IN4}* in4 = (device const ${IN4}*)(X + size_t(row) * K);
        float lmax = 0.0f;
        for (uint i = tid; i < K4; i += 256) {
            float4 v = abs(float4(in4[i]));
            lmax = max(lmax, max(max(v.x, v.y), max(v.z, v.w)));
        }
        float sm = simd_max(lmax);
        threadgroup float smax[8];
        if (lane == 0) smax[sg] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float rmax = max(max(max(smax[0], smax[1]), max(smax[2], smax[3])),
                         max(max(smax[4], smax[5]), max(smax[6], smax[7])));

        int e = 0;
        if (rmax > 0.0f) {
            uint bits = as_type<uint>(rmax);
            e = int((bits >> 23) & 0xFFu) - 127;
        }
        int shift_e = clamp(e, -110, 110);
        if (tid == 0) {
            S[row] = as_type<float>(uint(127 + shift_e) << 23);
            invS[row] = as_type<float>(uint(127 - shift_e) << 23);
        }

// @KERNEL: eq_fp32_to_fp16_row
        uint row = threadgroup_position_in_grid.x;
        uint M = dims[0], K = dims[1];
        if (row >= M) return;
        uint K4 = K >> 2;
        uint tid = thread_index_in_threadgroup;
        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;

        device const float4* in4 = (device const float4*)(X + size_t(row) * K);
        device half4* out4 = (device half4*)(Xh + size_t(row) * K);

        float lmax = 0.0f;
        for (uint i = tid; i < K4; i += 256) {
            float4 v = abs(in4[i]);
            lmax = max(lmax, max(max(v.x, v.y), max(v.z, v.w)));
        }
        float sm = simd_max(lmax);
        threadgroup float smax[8];
        if (lane == 0) smax[sg] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float rmax = max(max(max(smax[0], smax[1]), max(smax[2], smax[3])),
                         max(max(smax[4], smax[5]), max(smax[6], smax[7])));

        int e = 0;
        if (rmax > 0.0f) {
            uint bits = as_type<uint>(rmax);
            e = int((bits >> 23) & 0xFFu) - 127;
        }
        int shift_e = clamp(e, -110, 110);
        float inv_pow2 = as_type<float>(uint(127 - shift_e) << 23);
        float pow2 = as_type<float>(uint(127 + shift_e) << 23);
        if (tid == 0) S[row] = pow2;

        for (uint i = tid; i < K4; i += 256) {
            out4[i] = half4(in4[i] * inv_pow2);
        }

// @KERNEL: eq_fp16_nax_gemm_f32out
        constexpr int BM = ${BM};
        constexpr int BN = ${BN};
        int M = int(dims[0]), K = int(dims[1]), N = int(dims[2]);
        uint num_m = (uint(M) + BM - 1) / BM;
        uint num_n = (uint(N) + BN - 1) / BN;
        uint lid = threadgroup_position_in_grid.x;
        constexpr uint SW = ${SWIZZLE_W};
        uint gs = SW * num_n;
        uint gid = lid / gs;
        uint fm = gid * SW;
        uint gm = min(SW, num_m - fm);
        uint ig = lid % gs;
        int tm = int(fm + (ig % gm));
        int tn = int(ig / gm);
        int rb = tm * BM, cb = tn * BN;
        if (rb >= M || cb >= N) return;

        auto Af = tensor<device half, dextents<int, 2>, tensor_inline>(const_cast<device half*>(Ah), dextents<int, 2>(K, M));
        auto Bf = tensor<device half, dextents<int, 2>, tensor_inline>(const_cast<device half*>(Bh), dextents<int, 2>(K, N));

        constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<${NSG}>> mm;
        auto sA_t = Af.slice<dynamic_extent, BM>(0, rb);
        auto sB_t = Bf.slice<dynamic_extent, BN>(0, cb);
        auto cT = mm.get_destination_cooperative_tensor<decltype(sA_t), decltype(sB_t), float>();
        mm.run(sA_t, sB_t, cT);

        threadgroup float sA_s[BM];
        threadgroup float sB_s[BN];
        uint tid = thread_index_in_threadgroup;
        uint tgs = threads_per_threadgroup.x;
        for (uint i = tid; i < BM; i += tgs) sA_s[i] = (rb + int(i) < M) ? sA[rb + i] : 0.0f;
        for (uint i = tid; i < BN; i += tgs) sB_s[i] = (cb + int(i) < N) ? sB[cb + i] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto coord = cT.get_multidimensional_index(i);
                int gm_i = rb + int(coord[1]);
                int gn_i = cb + int(coord[0]);
                if (gm_i < M && gn_i < N) {
                    C[size_t(gm_i) * N + gn_i] = cT[i] * (sA_s[coord[1]] * sB_s[coord[0]]);
                }
            }
        }
