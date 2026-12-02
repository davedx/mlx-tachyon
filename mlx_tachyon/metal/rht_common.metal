#include <metal_stdlib>
using namespace metal;

constant uint64_t RADEMACHER_MASK_1 = 0x96A5C35A3C69A55AULL;

inline void rht64_raw(thread float& v0, thread float& v1, uint lane) {
    uint b0 = uint((RADEMACHER_MASK_1 >> (lane * 2)) & 1ULL);
    uint b1 = uint((RADEMACHER_MASK_1 >> (lane * 2 + 1)) & 1ULL);
    v0 = b0 ? -v0 : v0;
    v1 = b1 ? -v1 : v1;

    float a = v0 + v1;
    float b = v0 - v1;
    v0 = a;
    v1 = b;
    #pragma clang loop unroll(full)
    for (uint mask = 1; mask <= 16; mask <<= 1) {
        float o0 = simd_shuffle_xor(v0, mask);
        float o1 = simd_shuffle_xor(v1, mask);
        bool hi = (lane & mask) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
    }
}

inline float hash_u01(uint x, uint y, uint seed) {
    uint h = x * 747796405u + y * 2891336453u + seed * 1664525u + 1013904223u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    return float(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

inline int8_t quant_val(float v, float inv_s, bool stochastic, uint row, uint col, uint seed) {
    float scaled = clamp(v * inv_s, -127.0f, 127.0f);
    if (stochastic) {
        float fl = floor(scaled);
        float frac = scaled - fl;
        float u = hash_u01(row, col, seed);
        return int8_t(clamp(fl + (u < frac ? 1.0f : 0.0f), -127.0f, 127.0f));
    }
    return int8_t(rint(scaled));
}
