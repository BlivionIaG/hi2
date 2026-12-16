// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// HIX2-KIR-HIP: quantizer raw-row preprocessing (V620 / gfx1030, wave32).
//
// Plain AMDGCN/HIP-source kernel: no ROCm/HIP runtime headers and no runtime
// API calls. Compiled offline to a standalone HSACO loaded through hix2's
// direct KFD/AQL loader.
//
// Matches kernels/metal/quant/preprocess_rows.metal and the CPU transform in
// src/quantizer/hi2_v62.zig / kir_compute.zig:
//   src:        contiguous F32 [rows * cols] raw row-major input.
//   targets:    contiguous F32 [n_tiles * 256] normalized 16x16 tile-major
//               targets (`n_tiles = (rows / 16) * (cols / 16)`).
//   row_scale:  contiguous F32 [rows] full-row scales (`rms / sigma_c`,
//               zero row -> 1.0).
//   blk_scale:  contiguous F16 [rows * n_blk] relative block scales when
//               `blk_k != 0` (`n_blk = cols / blk_k`), unused otherwise.
//
// `cols` is a positive multiple of 128 and `rows` a positive multiple of 16.
// `blk_k` is 0 or a multiple of 128 dividing `cols`. `src` and `targets` must
// not alias (the tile-major output is a per-16-row-strip permutation).
//
// One wave (32 lanes x 4 elements) rotates one full row over its 128-wide
// blocks, reduces the post-rotation sum of squares, writes the row scale and
// optional block scales, and normalizes the tile-major targets in place. A
// 256-thread (8-wave) workgroup handles 8 rows, matching the gfx1030 KIR
// planner launch bounds.
//
// Exact transform:
//   x[r, i]   = src[r, i] * col_sign(HIX2_SEED_COL, i)  per 128-wide block
//   x[r, :]   = normalized FWHT-128(x[r, :])
//   scale[r]  = (rms(x[r, :]) > 0 && sigma_c > 0) ? rms / sigma_c : 1.0
//   for blk_k != 0, per block b:
//     rel[b]  = (rms != 0 && brms[b] != 0) ? brms[b] / rms : 1.0
//     targets = x / (scale[r] * float(f16(rel[b])))
//   otherwise:
//     targets = x / scale[r]
// All FWHT/sign/RMS/scale math comes from hix2_quant_compute.h; this file only
// schedules rows/waves and the tile-major scatter (no duplicate FWHT/sign code).

#include <stddef.h>
#include <stdint.h>

#include "hix2_quant_compute.h"
#include "hix2_arch_spec.h"

struct KirHipPreprocessRowsArgs {
    unsigned long long src_va;
    unsigned long long targets_va;
    unsigned long long row_scale_va;
    unsigned long long blk_scale_va;
    unsigned int rows;
    unsigned int cols;
    unsigned int blk_k;
    float sigma_c;
};
static_assert(sizeof(KirHipPreprocessRowsArgs) == 48,
              "KirHipPreprocessRowsArgs must be 48 bytes");
static_assert(offsetof(KirHipPreprocessRowsArgs, src_va) == 0,
              "KirHipPreprocessRowsArgs.src_va offset");
static_assert(offsetof(KirHipPreprocessRowsArgs, targets_va) == 8,
              "KirHipPreprocessRowsArgs.targets_va offset");
static_assert(offsetof(KirHipPreprocessRowsArgs, row_scale_va) == 16,
              "KirHipPreprocessRowsArgs.row_scale_va offset");
static_assert(offsetof(KirHipPreprocessRowsArgs, blk_scale_va) == 24,
              "KirHipPreprocessRowsArgs.blk_scale_va offset");
static_assert(offsetof(KirHipPreprocessRowsArgs, rows) == 32,
              "KirHipPreprocessRowsArgs.rows offset");
static_assert(offsetof(KirHipPreprocessRowsArgs, cols) == 36,
              "KirHipPreprocessRowsArgs.cols offset");
static_assert(offsetof(KirHipPreprocessRowsArgs, blk_k) == 40,
              "KirHipPreprocessRowsArgs.blk_k offset");
static_assert(offsetof(KirHipPreprocessRowsArgs, sigma_c) == 44,
              "KirHipPreprocessRowsArgs.sigma_c offset");

namespace hix2_kir {

static constexpr uint32_t kHix2PreprocessThreads = 256u;
static constexpr uint32_t kHix2PreprocessWave = 32u;
static constexpr uint32_t kHix2PreprocessRowsPerBlock =
    kHix2PreprocessThreads / kHix2PreprocessWave;
/// Occupancy floor matching kir_plan.LaunchBounds for gfx1030: 256 threads
/// (8 waves) per workgroup, 2 resident workgroups per CU = 8 waves/SIMD.
static constexpr uint32_t kHix2PreprocessMinWavesPerSimd = 8u;
static constexpr uint32_t kHix2PreprocessLdsBytes = 0u;

static_assert(kHix2PreprocessWave ==
                  static_cast<uint32_t>(kTargetArch.wave_size),
              "HIX2 preprocess rows requires wave32");
static_assert(kHix2PreprocessThreads % kHix2PreprocessWave == 0u,
              "HIX2 preprocess rows block must be whole waves");
static_assert(kHix2PreprocessRowsPerBlock == 8u,
              "HIX2 preprocess rows workgroup spans 8 row waves");
static_assert(kHix2PreprocessMinWavesPerSimd <=
                  static_cast<uint32_t>(kTargetArch.max_waves_per_simd),
              "HIX2 preprocess rows occupancy exceeds target");
static_assert(kHix2PreprocessLdsBytes <=
                  static_cast<uint32_t>(kTargetArch.lds_per_cu_bytes),
              "HIX2 preprocess rows LDS exceeds target budget");
static_assert(kHix2QuantTile == 128u,
              "HIX2 preprocess rows requires 128-wide rotation tiles");

} // namespace hix2_kir

#if defined(__HIP_DEVICE_COMPILE__)
#define KIR_PREPROCESS_GPTR(T) T __attribute__((address_space(1))) *
#define KIR_PREPROCESS_GCPTR(T) const T __attribute__((address_space(1))) *
#else
#define KIR_PREPROCESS_GPTR(T) T*
#define KIR_PREPROCESS_GCPTR(T) const T*
#endif

typedef float KirPreprocessF32x4 __attribute__((ext_vector_type(4)));

// 16-byte (f32x4) index of `row`'s columns starting at `block * 128 + lane * 4`
// inside the 16x16 tile-major `[n_tiles, 256]` target buffer. Each lane's four
// columns stay within one 16-column tile.
__device__ __forceinline__ uint64_t kir_preprocess_target_vec_offset(
    uint32_t row, uint32_t block, uint32_t lane, uint32_t cols) {
    const uint32_t n_kt = cols >> 4u;
    const uint32_t col0 = block * hix2_kir::kHix2QuantTile + lane * 4u;
    const uint64_t tile_idx =
        static_cast<uint64_t>(row >> 4u) * static_cast<uint64_t>(n_kt) +
        static_cast<uint64_t>(col0 >> 4u);
    return tile_idx * 64u + static_cast<uint64_t>(row & 15u) * 4u +
        static_cast<uint64_t>((col0 & 15u) >> 2u);
}

__device__ __forceinline__ float kir_preprocess_wave_sum(float v) {
#if HIX2_QUANT_COMPUTE_HAS_SHARED_FWHT
    v += ::hix2_shfl_xor_f32<16>(v);
    v += ::hix2_shfl_xor_f32<8>(v);
    v += ::hix2_shfl_xor_f32<4>(v);
    v += ::hix2_shfl_xor_f32<2>(v);
    v += ::hix2_shfl_xor_f32<1>(v);
#elif defined(__AMDGCN__)
    v += hix2_kir::kir_quant_shfl_xor_f32<16>(v);
    v += hix2_kir::kir_quant_shfl_xor_f32<8>(v);
    v += hix2_kir::kir_quant_shfl_xor_f32<4>(v);
    v += hix2_kir::kir_quant_shfl_xor_f32<2>(v);
    v += hix2_kir::kir_quant_shfl_xor_f32<1>(v);
#endif
    return v;
}

extern "C" __global__ __launch_bounds__(
    hix2_kir::kHix2PreprocessThreads, hix2_kir::kHix2PreprocessMinWavesPerSimd)
void kir_hip_preprocess_rows(KirHipPreprocessRowsArgs args) {
    using namespace hix2_kir;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid / kHix2PreprocessWave;
    const uint32_t lane = tid % kHix2PreprocessWave;
    const uint32_t row =
        static_cast<uint32_t>(blockIdx.x) * kHix2PreprocessRowsPerBlock + wave;
    if (row >= args.rows) {
        return;
    }

    KIR_PREPROCESS_GCPTR(KirPreprocessF32x4) src =
        reinterpret_cast<KIR_PREPROCESS_GCPTR(KirPreprocessF32x4)>(args.src_va);
    KIR_PREPROCESS_GPTR(KirPreprocessF32x4) targets =
        reinterpret_cast<KIR_PREPROCESS_GPTR(KirPreprocessF32x4)>(args.targets_va);
    KIR_PREPROCESS_GPTR(float) row_scales =
        reinterpret_cast<KIR_PREPROCESS_GPTR(float)>(args.row_scale_va);

    const uint32_t blocks = args.cols / kHix2QuantTile;
    const uint64_t src_row_base =
        static_cast<uint64_t>(row) * static_cast<uint64_t>(args.cols / 4u);

    // Pass 1: rotate each 128-wide block, write the unnormalized rotated row
    // into the 16x16 tile-major targets, and accumulate the row sum of squares.
    float sum_sq = 0.0f;
    for (uint32_t b = 0u; b < blocks; ++b) {
        const uint64_t src_idx =
            src_row_base + static_cast<uint64_t>(b) * kHix2PreprocessWave + lane;
        const KirPreprocessF32x4 in = src[src_idx];
        float a[4] = { in[0], in[1], in[2], in[3] };
        kir_quant_rotate128_wave32(a, lane, b * kHix2QuantTile, HIX2_SEED_COL);
        KirPreprocessF32x4 out;
        out[0] = a[0];
        out[1] = a[1];
        out[2] = a[2];
        out[3] = a[3];
        targets[kir_preprocess_target_vec_offset(row, b, lane, args.cols)] = out;
        sum_sq = sum_sq + a[0] * a[0];
        sum_sq = sum_sq + a[1] * a[1];
        sum_sq = sum_sq + a[2] * a[2];
        sum_sq = sum_sq + a[3] * a[3];
    }

    sum_sq = kir_preprocess_wave_sum(sum_sq);
    const float rms = kir_quant_row_rms_from_sum_sq(sum_sq, args.cols);
    const float scale = kir_quant_row_scale_from_rms(rms, args.sigma_c);
    if (lane == 0u) {
        row_scales[row] = scale;
    }

    if (args.blk_k == 0u) {
        // Pass 2: normalize the rotated row in place (each lane owns only its
        // own tile-major elements).
        const float inv_scale = 1.0f / scale;
        for (uint32_t b = 0u; b < blocks; ++b) {
            const uint64_t off =
                kir_preprocess_target_vec_offset(row, b, lane, args.cols);
            KirPreprocessF32x4 v = targets[off];
            v[0] = v[0] * inv_scale;
            v[1] = v[1] * inv_scale;
            v[2] = v[2] * inv_scale;
            v[3] = v[3] * inv_scale;
            targets[off] = v;
        }
        return;
    }

    // v6.1 block scales: per blk_k block relative RMS, pushed to f16 to match
    // the CPU/Metal wire value, then normalize each block by scale * rel_h.
    const uint32_t blk_k = args.blk_k;
    const uint32_t blocks_per_blk = blk_k / kHix2QuantTile;
    const uint32_t n_blk = args.cols / blk_k;
    KIR_PREPROCESS_GPTR(__fp16) blk_scales =
        reinterpret_cast<KIR_PREPROCESS_GPTR(__fp16)>(args.blk_scale_va);
    const uint64_t blk_row_base = static_cast<uint64_t>(row) * n_blk;

    for (uint32_t b = 0u; b < n_blk; ++b) {
        const uint32_t block0 = b * blocks_per_blk;
        float blk_sum = 0.0f;
        for (uint32_t bi = 0u; bi < blocks_per_blk; ++bi) {
            const uint64_t off = kir_preprocess_target_vec_offset(
                row, block0 + bi, lane, args.cols);
            const KirPreprocessF32x4 v = targets[off];
            blk_sum = blk_sum + v[0] * v[0];
            blk_sum = blk_sum + v[1] * v[1];
            blk_sum = blk_sum + v[2] * v[2];
            blk_sum = blk_sum + v[3] * v[3];
        }
        blk_sum = kir_preprocess_wave_sum(blk_sum);
        const float brms = kir_quant_row_rms_from_sum_sq(blk_sum, blk_k);
        float rel = 1.0f;
        if (rms != 0.0f && brms != 0.0f) {
            rel = brms / rms;
        }
        const __fp16 rel_h = static_cast<__fp16>(rel);
        if (lane == 0u) {
            blk_scales[blk_row_base + b] = rel_h;
        }
        const float sc = scale * static_cast<float>(rel_h);
        const float inv_sc = 1.0f / sc;
        for (uint32_t bi = 0u; bi < blocks_per_blk; ++bi) {
            const uint64_t off = kir_preprocess_target_vec_offset(
                row, block0 + bi, lane, args.cols);
            KirPreprocessF32x4 v = targets[off];
            v[0] = v[0] * inv_sc;
            v[1] = v[1] * inv_sc;
            v[2] = v[2] * inv_sc;
            v[3] = v[3] * inv_sc;
            targets[off] = v;
        }
    }
}
