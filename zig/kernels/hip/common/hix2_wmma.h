#pragma once

#include "hix2_common.h"

#if defined(HIX2_RDNA3)

using hix2_f16x16 = _Float16 __attribute__((ext_vector_type(16)));
using hix2_bf16x16 = short __attribute__((ext_vector_type(16)));
using hix2_f32x8 = float __attribute__((ext_vector_type(8)));
using hix2_i32x4 = int __attribute__((ext_vector_type(4)));
using hix2_i32x2 = int __attribute__((ext_vector_type(2)));
using hix2_i32x8 = int __attribute__((ext_vector_type(8)));
using hix2_u32x8 = uint32_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ hix2_f32x8 hix2_wmma_f32_f16(
    hix2_f16x16 a, hix2_f16x16 b, hix2_f32x8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

__device__ __forceinline__ hix2_f32x8 hix2_wmma_f32_bf16(
    hix2_bf16x16 a, hix2_bf16x16 b, hix2_f32x8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

__device__ __forceinline__ hix2_i32x8 hix2_wmma_i32_s8(
    hix2_i32x4 a, hix2_i32x4 b, hix2_i32x8 c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}

__device__ __forceinline__ hix2_i32x8 hix2_wmma_i32_s4(
    hix2_i32x2 a, hix2_i32x2 b, hix2_i32x8 c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a, true, b, c, false);
}

// RDNA3 Wave32 C/D layout: VGPR i holds rows 2*i (lanes 0..15) and 2*i+1 (lanes 16..31).
__device__ __forceinline__ int hix2_wmma_row(int lane, int i) {
    return (i << 1) | (lane >> 4);
}

__device__ __forceinline__ int hix2_wmma_col(int lane) {
    return lane & 15;
}

__device__ __forceinline__ hix2_f16x16 hix2_wmma_pack_f16x16(v4u32 lo, v4u32 hi) {
    const hix2_u32x8 w = {lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]};
    return __builtin_bit_cast(hix2_f16x16, w);
}

// Replicate lanes 0..15 into b_lo and lanes 16..31 into b_hi across both half-waves.
__device__ __forceinline__ void hix2_wmma_split32_i8(
    const uint32_t q[4], uint32_t lane, hix2_i32x4& b_lo, hix2_i32x4& b_hi) {
    const bool lo_half = (lane < 16u);
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t peer = hix2_shfl_xor_u32<16>(q[s]);
        b_lo[s] = static_cast<int>(lo_half ? q[s] : peer);
        b_hi[s] = static_cast<int>(lo_half ? peer : q[s]);
    }
}

#endif
