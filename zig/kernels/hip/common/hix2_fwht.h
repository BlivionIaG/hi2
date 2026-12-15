#pragma once

#include "hix2_abi.h"
#include "hix2_common.h"

__device__ __forceinline__ uint32_t hix2_pw_sbit(uint32_t seed, uint32_t idx) {
    return ((seed ^ idx) * HIX2_HASH_MUL) & 0x80000000u;
}

__device__ __forceinline__ float hix2_xor_sign(float v, uint32_t sbit) {
    return __uint_as_float(__float_as_uint(v) ^ sbit);
}

__device__ __forceinline__ float hix2_rademacher_sign(uint32_t seed, uint32_t idx) {
    const uint32_t h = (seed ^ idx) * HIX2_HASH_MUL;
    return __builtin_bit_cast(float, 0x3F800000u | (h & 0x80000000u));
}

template <int Mask>
__device__ __forceinline__ void hix2_fwht_bfly_step(float (&a)[4], uint32_t lane) {
    const bool hi = (lane & static_cast<uint32_t>(Mask)) != 0u;
    const float p0 = hix2_shfl_xor_f32<Mask>(a[0]);
    const float p1 = hix2_shfl_xor_f32<Mask>(a[1]);
    const float p2 = hix2_shfl_xor_f32<Mask>(a[2]);
    const float p3 = hix2_shfl_xor_f32<Mask>(a[3]);
    a[0] = hi ? (p0 - a[0]) : (a[0] + p0);
    a[1] = hi ? (p1 - a[1]) : (a[1] + p1);
    a[2] = hi ? (p2 - a[2]) : (a[2] + p2);
    a[3] = hi ? (p3 - a[3]) : (a[3] + p3);
}

__device__ __forceinline__ void hix2_fwht128_wave32_regs(float (&a)[4], uint32_t lane) {
    const float x0 = a[0] + a[1];
    const float x1 = a[0] - a[1];
    const float x2 = a[2] + a[3];
    const float x3 = a[2] - a[3];
    a[0] = x0 + x2;
    a[1] = x1 + x3;
    a[2] = x0 - x2;
    a[3] = x1 - x3;

    hix2_fwht_bfly_step<1>(a, lane);
    hix2_fwht_bfly_step<2>(a, lane);
    hix2_fwht_bfly_step<4>(a, lane);
    hix2_fwht_bfly_step<8>(a, lane);
    hix2_fwht_bfly_step<16>(a, lane);

    constexpr float inv_sqrt128 = 0.08838834764831845f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        a[i] *= inv_sqrt128;
    }
}

__device__ __forceinline__ void hix2_fwht128_wave32(
    float v0, float v1, float v2, float v3, int lane,
    float& r0, float& r1, float& r2, float& r3) {
    float a[4] = { v0, v1, v2, v3 };
    hix2_fwht128_wave32_regs(a, static_cast<uint32_t>(lane));
    r0 = a[0];
    r1 = a[1];
    r2 = a[2];
    r3 = a[3];
}
