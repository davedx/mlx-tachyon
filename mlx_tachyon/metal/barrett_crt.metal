#include <metal_stdlib>
using namespace metal;

// Fast 1-cycle signed Barrett reduction for odd m in [193, 255] and |x| < 2^31.
inline int barrett_center_i32(int x, int m, int hm, int magic) {
    int q = mulhi(x, magic);
    int r = x - q * m;
    r = (r > hm) ? (r - m) : r;
    r = (r > hm) ? (r - m) : r;
    r = (r < -hm) ? (r + m) : r;
    r = (r < -hm) ? (r + m) : r;
    return r;
}

inline int4 barrett_center_i4(int4 x, int m, int hm, int magic) {
    int4 q = mulhi(x, int4(magic));
    int4 r = x - q * m;
    r = select(r, r - m, r > hm);
    r = select(r, r - m, r > hm);
    r = select(r, r + m, r < -hm);
    r = select(r, r + m, r < -hm);
    return r;
}

inline int4 hmod2(int4 x, int m) { return (x + (x & 1) * m) >> 1; }
inline int4 hmod4(int4 x, int m) { return hmod2(hmod2(x, m), m); }

inline char4 center_mod4(int4 x, int m, int hm, int magic) {
    int4 r = barrett_center_i4(x, m, hm, magic);
    return char4(int8_t(r.x), int8_t(r.y), int8_t(r.z), int8_t(r.w));
}

// Exact 72-bit Triple-Float (float3) arithmetic using fma barriers to prevent -ffast-math folding.
inline float2 two_sum(float a, float b) {
    float s = fma(1.0f, a, b);
    float bb = fma(1.0f, s, -a);
    float e = fma(1.0f, a, -fma(1.0f, s, -bb)) + fma(1.0f, b, -bb);
    return float2(s, e);
}

inline float2 quick_two_sum(float a, float b) {
    float s = fma(1.0f, a, b);
    float e = fma(1.0f, b, -fma(1.0f, s, -a));
    return float2(s, e);
}

inline float2 two_prod(float a, float b) {
    float p = a * b;
    float e = fma(a, b, -p);
    return float2(p, e);
}

inline float3 renorm3(float a, float b, float c) {
    float2 s1 = quick_two_sum(b, c);
    float2 s0 = quick_two_sum(a, s1.x);
    float2 s2 = quick_two_sum(s0.y, s1.y);
    return float3(s0.x, s2.x, s2.y);
}

inline float3 tf_add(float3 a, float3 b) {
    float2 s0 = two_sum(a.x, b.x);
    float2 s1 = two_sum(a.y, b.y);
    float2 s2 = two_sum(a.z, b.z);
    float2 t1 = two_sum(s0.y, s1.x);
    float2 t2 = two_sum(t1.y, s1.y);
    float c = t2.y + s2.x;
    float2 u1 = quick_two_sum(s0.x, t1.x);
    float2 u2 = two_sum(u1.y, t2.x);
    float u3 = u2.y + c;
    return renorm3(u1.x, u2.x, u3);
}

inline float3 tf_mul_scalar(float q, float3 b) {
    float2 p0 = two_prod(q, b.x);
    float2 p1 = two_prod(q, b.y);
    float p2 = q * b.z;
    float2 t1 = two_sum(p0.y, p1.x);
    float c = (t1.y + p1.y) + p2;
    return renorm3(p0.x, t1.x, c);
}

inline float3 tf_mul(float3 a, float3 b) {
    float2 p0 = two_prod(a.x, b.x);
    float2 p1 = two_prod(a.x, b.y);
    float2 p2 = two_prod(a.y, b.x);
    float p3 = (a.x * b.z + a.y * b.y) + a.z * b.x;
    float2 t1 = two_sum(p0.y, p1.x);
    float2 t2 = two_sum(t1.x, p2.x);
    float c = ((t1.y + t2.y) + (p1.y + p2.y)) + p3;
    return renorm3(p0.x, t2.x, c);
}
