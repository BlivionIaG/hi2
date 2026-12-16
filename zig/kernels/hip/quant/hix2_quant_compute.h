// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// HIX2-KIR: header-only quantizer preprocessing compute primitives.
//
// Shared device building blocks for the quantizer kernels:
//   - 128-wide normalized FWHT rotation with HI2 column signs
//   - per-row weight scale derivation (RMS / sigma_c, zero-row safe)
//   - per-token symmetric int8 activation quantize/dequantize
//
// Self-contained with the existing KIR include path (`-I abi`,
// `-I kernels/hip/common`, `-I kernels/hip/quant`) and offline HIP syntax
// checks (`-nogpuinc -nogpulib`). When the shared `hix2_fwht.h` path is
// available, wave32 FWHT, column signs, and int8 packing delegate directly to
// it; the fallback mirrors the same semantics for offline builds that do not
// have HIP runtime headers. Arch gating uses `hix2_arch_spec.h`.

#pragma once

#include <stdint.h>

#include "hix2_abi.h"
#include "hix2_arch_spec.h"

#if defined(__AMDGCN__) && defined(__has_include)
#if __has_include(<hip/hip_runtime.h>)
#include "hix2_fwht.h"
#define HIX2_QUANT_COMPUTE_HAS_SHARED_FWHT 1
#endif
#endif
#ifndef HIX2_QUANT_COMPUTE_HAS_SHARED_FWHT
#define HIX2_QUANT_COMPUTE_HAS_SHARED_FWHT 0
#endif

#if !defined(__HIPCC__) && !defined(__HIP__) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__AMDGCN__)
#ifndef __device__
#define __device__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#endif

namespace hix2_kir {

static constexpr uint32_t kHix2QuantTile = 128u;
static constexpr float kHix2QuantInvSqrt128 = 0.08838834764831845f;
static constexpr float kHix2QuantI8Max = 127.0f;
static constexpr float kHix2QuantI8InvMax = 1.0f / 127.0f;
static constexpr uint32_t kHix2QuantHashMul = HIX2_HASH_MUL;

static_assert(HIX2_TILE == 128u, "HIX2-KIR quant compute requires 128-wide tiles");
static_assert(HIX2_WAVE == 32u, "HIX2-KIR quant compute requires wave32");
static_assert(kTargetArch.wave_size == 32,
              "HIX2-KIR quant compute requires a wave32 target");
static_assert(kTargetArch.has_dot4_i8,
              "HIX2-KIR quant compute requires int8 dot4 support");

__device__ __forceinline__ float kir_quant_col_sign(uint32_t seed, uint32_t idx) {
#if HIX2_QUANT_COMPUTE_HAS_SHARED_FWHT
    return ::hix2_rademacher_sign(seed, idx);
#else
    const uint32_t h = (seed ^ idx) * kHix2QuantHashMul;
    return __builtin_bit_cast(float, 0x3F800000u | (h & 0x80000000u));
#endif
}

// Scalar reference / non-wave32 128-wide normalized FWHT.
__device__ __forceinline__ void kir_quant_fwht128_scalar(float (&x)[kHix2QuantTile]) {
    for (uint32_t n = 1u; n < kHix2QuantTile; n <<= 1) {
        const uint32_t span = n << 1;
        for (uint32_t i = 0u; i < kHix2QuantTile; i += span) {
            for (uint32_t j = 0u; j < n; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + n];
                x[i + j] = a + b;
                x[i + j + n] = a - b;
            }
        }
    }
    for (uint32_t i = 0u; i < kHix2QuantTile; ++i) {
        x[i] *= kHix2QuantInvSqrt128;
    }
}

__device__ __forceinline__ void kir_quant_rotate128_scalar(
    float (&x)[kHix2QuantTile], uint32_t col_off, uint32_t seed) {
    for (uint32_t i = 0u; i < kHix2QuantTile; ++i) {
        x[i] *= kir_quant_col_sign(seed, col_off + i);
    }
    kir_quant_fwht128_scalar(x);
}

__device__ __forceinline__ void kir_quant_unrotate128_scalar(
    float (&x)[kHix2QuantTile], uint32_t col_off, uint32_t seed) {
    kir_quant_fwht128_scalar(x);
    for (uint32_t i = 0u; i < kHix2QuantTile; ++i) {
        x[i] *= kir_quant_col_sign(seed, col_off + i);
    }
}

// Wave32 register layout: lane holds elements [lane * 4, lane * 4 + 4).
#if HIX2_QUANT_COMPUTE_HAS_SHARED_FWHT
__device__ __forceinline__ void kir_quant_fwht128_wave32_regs(
    float (&a)[4], uint32_t lane) {
    ::hix2_fwht128_wave32_regs(a, lane);
}
#elif defined(__AMDGCN__)
template <uint32_t MASK>
__device__ __forceinline__ float kir_quant_shfl_xor_f32(float v) {
    return __builtin_bit_cast(
        float,
        __builtin_amdgcn_ds_swizzle(
            __builtin_bit_cast(int, v),
            static_cast<int>((MASK << 10) | 0x1Fu)));
}

template <uint32_t MASK>
__device__ __forceinline__ void kir_quant_fwht_bfly_step(
    float (&a)[4], uint32_t lane) {
    const bool hi = (lane & MASK) != 0u;
    for (int i = 0; i < 4; ++i) {
        const float p = kir_quant_shfl_xor_f32<MASK>(a[i]);
        a[i] = hi ? (p - a[i]) : (a[i] + p);
    }
}

__device__ __forceinline__ void kir_quant_fwht128_wave32_regs(
    float (&a)[4], uint32_t lane) {
    const float x0 = a[0] + a[1];
    const float x1 = a[0] - a[1];
    const float x2 = a[2] + a[3];
    const float x3 = a[2] - a[3];
    a[0] = x0 + x2;
    a[1] = x1 + x3;
    a[2] = x0 - x2;
    a[3] = x1 - x3;

    kir_quant_fwht_bfly_step<1>(a, lane);
    kir_quant_fwht_bfly_step<2>(a, lane);
    kir_quant_fwht_bfly_step<4>(a, lane);
    kir_quant_fwht_bfly_step<8>(a, lane);
    kir_quant_fwht_bfly_step<16>(a, lane);

    for (int i = 0; i < 4; ++i) {
        a[i] *= kHix2QuantInvSqrt128;
    }
}
#endif

#if HIX2_QUANT_COMPUTE_HAS_SHARED_FWHT || defined(__AMDGCN__)
__device__ __forceinline__ void kir_quant_rotate128_wave32(
    float (&a)[4], uint32_t lane, uint32_t col_off, uint32_t seed) {
    const uint32_t base = lane * 4u;
    for (uint32_t i = 0u; i < 4u; ++i) {
        a[i] *= kir_quant_col_sign(seed, col_off + base + i);
    }
    kir_quant_fwht128_wave32_regs(a, lane);
}

__device__ __forceinline__ void kir_quant_unrotate128_wave32(
    float (&a)[4], uint32_t lane, uint32_t col_off, uint32_t seed) {
    kir_quant_fwht128_wave32_regs(a, lane);
    const uint32_t base = lane * 4u;
    for (uint32_t i = 0u; i < 4u; ++i) {
        a[i] *= kir_quant_col_sign(seed, col_off + base + i);
    }
}
#endif

// ---------------------------------------------------------------------------
// Per-row scale derivation
// ---------------------------------------------------------------------------

__device__ __forceinline__ float kir_quant_row_amax(float amax, float x) {
    return __builtin_fmaxf(amax, __builtin_fabsf(x));
}

__device__ __forceinline__ float kir_quant_row_rms_from_sum_sq(
    float sum_sq, uint32_t count) {
    if (count == 0u || !(sum_sq > 0.0f)) {
        return 0.0f;
    }
    return __builtin_sqrtf(sum_sq / static_cast<float>(count));
}

__device__ __forceinline__ float kir_quant_row_scale_from_rms(
    float rms, float sigma_c) {
    if (!(rms > 0.0f) || !(sigma_c > 0.0f)) {
        return 1.0f;
    }
    return rms / sigma_c;
}

__device__ __forceinline__ float kir_quant_row_scale_from_sum_sq(
    float sum_sq, uint32_t count, float sigma_c) {
    return kir_quant_row_scale_from_rms(
        kir_quant_row_rms_from_sum_sq(sum_sq, count), sigma_c);
}

__device__ __forceinline__ float kir_quant_derive_row_scale(
    const float* row, uint32_t count, float sigma_c) {
    float sum_sq = 0.0f;
    for (uint32_t i = 0u; i < count; ++i) {
        const float v = row[i];
        sum_sq += v * v;
    }
    return kir_quant_row_scale_from_sum_sq(sum_sq, count, sigma_c);
}

__device__ __forceinline__ float kir_quant_row_scale_from_amax(float amax) {
    return (amax > 0.0f) ? (amax * kHix2QuantI8InvMax) : 0.0f;
}

__device__ __forceinline__ float kir_quant_row_inv_scale_from_amax(float amax) {
    return (amax > 0.0f) ? (kHix2QuantI8Max / amax) : 0.0f;
}

// ---------------------------------------------------------------------------
// Per-token symmetric int8 activation quantization
// ---------------------------------------------------------------------------

__device__ __forceinline__ int8_t kir_quant_quantize_i8(float x, float inv_scale) {
    const float r = __builtin_rintf(x * inv_scale);
    const float c = (r < -kHix2QuantI8Max) ? -kHix2QuantI8Max :
        ((r > kHix2QuantI8Max) ? kHix2QuantI8Max : r);
    return static_cast<int8_t>(static_cast<int32_t>(c));
}

__device__ __forceinline__ float kir_quant_dequantize_i8(int8_t q, float scale) {
    return static_cast<float>(q) * scale;
}

#if HIX2_QUANT_COMPUTE_HAS_SHARED_FWHT
__device__ __forceinline__ uint32_t kir_quant_pack_i8x4(
    float v0, float v1, float v2, float v3, float inv_scale) {
    return ::hix2_pack_i8x4_from_f(v0, v1, v2, v3, inv_scale);
}
#else
__device__ __forceinline__ uint32_t kir_quant_pack_i8x4(
    float v0, float v1, float v2, float v3, float inv_scale) {
    return static_cast<uint32_t>(static_cast<uint8_t>(
               kir_quant_quantize_i8(v0, inv_scale))) |
        (static_cast<uint32_t>(static_cast<uint8_t>(
             kir_quant_quantize_i8(v1, inv_scale))) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(
             kir_quant_quantize_i8(v2, inv_scale))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(
             kir_quant_quantize_i8(v3, inv_scale))) << 24);
}
#endif

__device__ __forceinline__ void kir_quant_quantize_token_i8(
    const float* src, int8_t* dst, uint32_t count, float* scale_out) {
    float amax = 0.0f;
    for (uint32_t i = 0u; i < count; ++i) {
        amax = kir_quant_row_amax(amax, src[i]);
    }
    const float scale = kir_quant_row_scale_from_amax(amax);
    const float inv_scale = kir_quant_row_inv_scale_from_amax(amax);
    for (uint32_t i = 0u; i < count; ++i) {
        dst[i] = kir_quant_quantize_i8(src[i], inv_scale);
    }
    if (scale_out != nullptr) {
        *scale_out = scale;
    }
}

__device__ __forceinline__ void kir_quant_dequantize_token_i8(
    const int8_t* src, float* dst, uint32_t count, float scale) {
    for (uint32_t i = 0u; i < count; ++i) {
        dst[i] = kir_quant_dequantize_i8(src[i], scale);
    }
}

} // namespace hix2_kir
