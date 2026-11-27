// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hi2 project
//
// HI2 v4.0 standalone RDNA2 (gfx1030) decode & 1D FWHT-128 microbenchmark.
//
// Credits & Attribution:
//   The zero-LDS wave32 1D FWHT-128 butterfly transform (Knuth multiplicative-hash
//   signs SEED_COL = 0x12345678, 4 values per lane across 32 lanes) is adapted from
//   Ash (ashhart) and the TFQ project (https://github.com/ashhart/TFQ, Apache-2.0).
//
//   This microbenchmark pairs that wave32 rotation with HI2 v4.0's input-side-only
//   decode path on gfx1030:
//     * Sign-magnitude 2+1 split INT3 via v_perm_b32 + v_xor_b32(0x8000) + v_dot2_f32_f16
//     * 4-entry LUT INT2 and 8-mag LUT INT4 via v_perm_b32 + v_dot2_f32_f16
//     * Hoisted per-row fp16 row_scale applied once at wave reduction epilogue
//     * Compact HI2 v3.2 INT4/B32 baseline (0x6400 magic + v_pk_fma_f16) for A/B speed check
//
// Compile (CPU-only, RDNA2 gfx1030):
//   /opt/rocm/core-7.14/bin/hipcc -O3 --offload-arch=gfx1030 hi2v4_microbench.hip -o hi2v4_microbench

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

typedef _Float16 v2h __attribute__((ext_vector_type(2)));

constexpr int kWave = 32;
constexpr int kTile = 128;
constexpr uint32_t kSeedCol = 0x12345678u;
constexpr uint32_t kHashMul = 2654435761u;

//Lloyd-Max N(0, 1) fp16 codebooks matching hi2/transform.py:gauss_levels.
// For INT2: [-1.510, -0.4528, +0.4528, +1.510]
// For INT3 magnitudes (levels 4..7): [0.2451, 0.7559, 1.344, 2.152]
// For INT4 magnitudes (levels 8..15): [0.1284, 0.3882, 0.6567, 0.9424, 1.256, 1.618, 2.068, 2.732]
__device__ __host__ inline uint16_t f32_to_f16_bits(float x) {
  __half h = __float2half_rn(x);
  return *reinterpret_cast<const uint16_t*>(&h);
}

__device__ __forceinline__ float wave_reduce_sum(float val) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    val += __shfl_xor(val, off, kWave);
  }
  return val;
}

__device__ __host__ inline float pw_sgn(uint32_t seed, int idx) {
  uint32_t h = (seed ^ static_cast<uint32_t>(idx)) * kHashMul;
  return ((h >> 31) & 1u) ? -1.0f : 1.0f;
}

// ---------------------------------------------------------------------------
// 1. Zero-LDS Wave32 1D FWHT-128 activation rotation: y = H_128 D_R x
// One wave32 transforms one 128-wide tile (4 floats per lane, 7 butterflies:
// 2 in-lane + 5 wave shuffles). Inspired by ashhart/TFQ pw_fwht128_simd4.
// ---------------------------------------------------------------------------
__global__ void act_fwht128_wave32_kernel(const __half* __restrict__ x,
                                          __half* __restrict__ y,
                                          const int M, const int K,
                                          const int col_off) {
  const int tile_idx = blockIdx.x * (blockDim.x / kWave) + (threadIdx.x / kWave);
  const int tiles_per_row = K / kTile;
  const int m = tile_idx / tiles_per_row;
  if (m >= M) return;
  const int t = tile_idx % tiles_per_row;
  const int lane = threadIdx.x & (kWave - 1);
  const int base_col = t * kTile + lane * 4;
  const __half* xp = x + static_cast<int64_t>(m) * K + base_col;

  float v0 = __half2float(xp[0]) * pw_sgn(kSeedCol, col_off + base_col + 0);
  float v1 = __half2float(xp[1]) * pw_sgn(kSeedCol, col_off + base_col + 1);
  float v2 = __half2float(xp[2]) * pw_sgn(kSeedCol, col_off + base_col + 2);
  float v3 = __half2float(xp[3]) * pw_sgn(kSeedCol, col_off + base_col + 3);

  // Stage 1 (stride 1 inside lane)
  float a0 = v0 + v1, a1 = v0 - v1;
  float a2 = v2 + v3, a3 = v2 - v3;
  // Stage 2 (stride 2 inside lane)
  float b0 = a0 + a2, b1 = a1 + a3;
  float b2 = a0 - a2, b3 = a1 - a3;

  // Stages 3..7 (strides 4, 8, 16, 32, 64 across 32 wave lanes)
  #pragma unroll
  for (int bit = 1; bit < kWave; bit <<= 1) {
    const float sgn = (lane & bit) ? -1.0f : 1.0f;
    b0 = sgn * b0 + __shfl_xor(b0, bit, kWave);
    b1 = sgn * b1 + __shfl_xor(b1, bit, kWave);
    b2 = sgn * b2 + __shfl_xor(b2, bit, kWave);
    b3 = sgn * b3 + __shfl_xor(b3, bit, kWave);
  }

  constexpr float inv_sqrt128 = 0.08838834764831844f;
  __half* yp = y + static_cast<int64_t>(m) * K + base_col;
  yp[0] = __float2half_rn(b0 * inv_sqrt128);
  yp[1] = __float2half_rn(b1 * inv_sqrt128);
  yp[2] = __float2half_rn(b2 * inv_sqrt128);
  yp[3] = __float2half_rn(b3 * inv_sqrt128);
}

// Reference HI2 v3.2 order-16 Hadamard transform (one thread per 16-group).
__global__ void act_h16_ref_kernel(const __half* __restrict__ x,
                                   __half* __restrict__ y,
                                   const int M, const int K) {
  const int groups = K / 16;
  const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (gid >= static_cast<int64_t>(M) * groups) return;
  const __half* xp = x + gid * 16;
  float v[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = __half2float(xp[i]);
  #pragma unroll
  for (int len = 1; len < 16; len <<= 1) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      if ((i & len) == 0) {
        const float a = v[i], b = v[i + len];
        v[i] = a + b;
        v[i + len] = a - b;
      }
    }
  }
  __half* yp = y + gid * 16;
  #pragma unroll
  for (int i = 0; i < 16; ++i) yp[i] = __float2half_rn(v[i] * 0.25f);
}

// ---------------------------------------------------------------------------
// Fast RDNA2 v_perm_b32 codebook lookup helpers
// ---------------------------------------------------------------------------
// Map 2-bit pair (c0 in bits[1:0], c1 in bits[3:2]) -> half2 via 1 v_perm_b32.
__device__ __forceinline__ v2h lut4_pair_v2h(uint32_t u4, uint32_t lut23, uint32_t lut01) {
  const uint32_t sel =
      0x01000100u + ((u4 & 0x3u) * 0x00000202u) + (((u4 >> 2) & 0x3u) * 0x02020000u);
  const uint32_t packed = __builtin_amdgcn_perm(lut23, lut01, sel);
  return *reinterpret_cast<const v2h*>(&packed);
}

// Map 2-bit magnitude pair (u4) + 2-bit sign pair (s2) -> signed half2 via 1 v_perm_b32 + XOR.
__device__ __forceinline__ v2h lut4_sm_pair_v2h(uint32_t u4, uint32_t s2,
                                                uint32_t lut23, uint32_t lut01) {
  const uint32_t sel =
      0x01000100u + ((u4 & 0x3u) * 0x00000202u) + (((u4 >> 2) & 0x3u) * 0x02020000u);
  uint32_t packed = __builtin_amdgcn_perm(lut23, lut01, sel);
  packed ^= ((s2 & 1u) << 15) | ((s2 & 2u) << 30);
  return *reinterpret_cast<const v2h*>(&packed);
}

// Map 3-bit magnitude pair (m0 in bits[2:0], m1 in bits[5:3]) + 2-bit sign -> signed half2.
__device__ __forceinline__ v2h lut8_sm_pair_v2h(uint32_t m0, uint32_t m1, uint32_t s2,
                                                uint32_t lut23, uint32_t lut01,
                                                uint32_t lut67, uint32_t lut45) {
  const uint32_t sel = 0x01000100u + ((m0 & 0x3u) * 0x00000202u) + ((m1 & 0x3u) * 0x02020000u);
  const uint32_t lo = __builtin_amdgcn_perm(lut23, lut01, sel);
  const uint32_t hi = __builtin_amdgcn_perm(lut67, lut45, sel);
  const uint32_t lo_w = (m0 & 4u) ? (hi & 0xFFFFu) : (lo & 0xFFFFu);
  const uint32_t hi_w = (m1 & 4u) ? (hi & 0xFFFF0000u) : (lo & 0xFFFF0000u);
  uint32_t packed = (lo_w | hi_w) ^ (((s2 & 1u) << 15) | ((s2 & 2u) << 30));
  return *reinterpret_cast<const v2h*>(&packed);
}

// ---------------------------------------------------------------------------
// 2. HI2 v4.0 GEMV INT2 (16 weights / int32 word, 1 wave32 per output row)
// ---------------------------------------------------------------------------
template <int WAVES_PER_BLK = 8>
__global__ void gemv_v4_int2_kernel(const uint32_t* __restrict__ codes,
                                    const __half* __restrict__ row_scale,
                                    const __half* __restrict__ x_rot,
                                    __half* __restrict__ out,
                                    const int R, const int K,
                                    const uint32_t lut01, const uint32_t lut23) {
  const int row = blockIdx.x * WAVES_PER_BLK + (threadIdx.x / kWave);
  if (row >= R) return;
  const int lane = threadIdx.x & (kWave - 1);
  const int nwords = K / 16;  // 16 INT2 per int32
  const uint32_t* row_w = codes + static_cast<int64_t>(row) * nwords;
  const v2h* xv = reinterpret_cast<const v2h*>(x_rot);

  float acc = 0.0f;
  for (int wi = lane; wi < nwords; wi += kWave) {
    uint32_t word = row_w[wi];
    const int k2 = wi * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const v2h w2 = lut4_pair_v2h(word & 0xFu, lut23, lut01);
      acc = __builtin_amdgcn_fdot2(w2, xv[k2 + j], acc, false);
      word >>= 4;
    }
  }
  acc = wave_reduce_sum(acc);
  if (lane == 0) {
    out[row] = __float2half_rn(acc * __half2float(row_scale[row]));
  }
}

// ---------------------------------------------------------------------------
// 3. HI2 v4.0 GEMV 2+1 Split Sign-Magnitude INT3 (3 words / 32 weights)
// Each wave lane processes one 32-weight group per stride -> loads w0, w1, w2.
// ---------------------------------------------------------------------------
template <int WAVES_PER_BLK = 8>
__global__ void gemv_v4_int3_sm_kernel(const uint32_t* __restrict__ codes,
                                       const __half* __restrict__ row_scale,
                                       const __half* __restrict__ x_rot,
                                       __half* __restrict__ out,
                                       const int R, const int K,
                                       const uint32_t lut01, const uint32_t lut23) {
  const int row = blockIdx.x * WAVES_PER_BLK + (threadIdx.x / kWave);
  if (row >= R) return;
  const int lane = threadIdx.x & (kWave - 1);
  const int ng = K / 32;  // 3 words per 32 weights
  const uint32_t* row_w = codes + static_cast<int64_t>(row) * (ng * 3);
  const v2h* xv = reinterpret_cast<const v2h*>(x_rot);

  float acc = 0.0f;
  for (int g = lane; g < ng; g += kWave) {
    uint32_t w0 = row_w[g * 3 + 0];
    uint32_t w1 = row_w[g * 3 + 1];
    uint32_t s = row_w[g * 3 + 2];
    const int k2 = g * 16;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const v2h wt = lut4_sm_pair_v2h(w0 & 0xFu, s & 0x3u, lut23, lut01);
      acc = __builtin_amdgcn_fdot2(wt, xv[k2 + j], acc, false);
      w0 >>= 4;
      s >>= 2;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const v2h wt = lut4_sm_pair_v2h(w1 & 0xFu, s & 0x3u, lut23, lut01);
      acc = __builtin_amdgcn_fdot2(wt, xv[k2 + 8 + j], acc, false);
      w1 >>= 4;
      s >>= 2;
    }
  }
  acc = wave_reduce_sum(acc);
  if (lane == 0) {
    out[row] = __float2half_rn(acc * __half2float(row_scale[row]));
  }
}

// ---------------------------------------------------------------------------
// 4. HI2 v4.0 GEMV INT4 Gauss Lloyd-Max (8 INT4 per int32, 8-mag LUT + sign)
// Ascending wire code c in 0..15: neg = (c < 8), mag = neg ? (7 - c) : (c - 8).
// Or equivalently: sign_bit = (c >> 3) ^ 1, mag_bits = sign_bit ? (7 - (c&7)) : (c&7).
// ---------------------------------------------------------------------------
template <int WAVES_PER_BLK = 8>
__global__ void gemv_v4_int4_lm_kernel(const uint32_t* __restrict__ codes,
                                       const __half* __restrict__ row_scale,
                                       const __half* __restrict__ x_rot,
                                       __half* __restrict__ out,
                                       const int R, const int K,
                                       const uint32_t lut01, const uint32_t lut23,
                                       const uint32_t lut45, const uint32_t lut67) {
  const int row = blockIdx.x * WAVES_PER_BLK + (threadIdx.x / kWave);
  if (row >= R) return;
  const int lane = threadIdx.x & (kWave - 1);
  const int nwords = K / 8;  // 8 INT4 per int32
  const uint32_t* row_w = codes + static_cast<int64_t>(row) * nwords;
  const v2h* xv = reinterpret_cast<const v2h*>(x_rot);

  float acc = 0.0f;
  for (int wi = lane; wi < nwords; wi += kWave) {
    uint32_t word = row_w[wi];
    const int k2 = wi * 4;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t c0 = word & 0xFu;
      const uint32_t c1 = (word >> 4) & 0xFu;
      const uint32_t neg0 = (c0 < 8u) ? 1u : 0u;
      const uint32_t neg1 = (c1 < 8u) ? 1u : 0u;
      const uint32_t m0 = neg0 ? (7u - c0) : (c0 - 8u);
      const uint32_t m1 = neg1 ? (7u - c1) : (c1 - 8u);
      const v2h wt =
          lut8_sm_pair_v2h(m0, m1, neg0 | (neg1 << 1), lut23, lut01, lut67, lut45);
      acc = __builtin_amdgcn_fdot2(wt, xv[k2 + j], acc, false);
      word >>= 8;
    }
  }
  acc = wave_reduce_sum(acc);
  if (lane == 0) {
    out[row] = __float2half_rn(acc * __half2float(row_scale[row]));
  }
}

// ---------------------------------------------------------------------------
// 5. HI2 v4.0 Mixed-Row Ragged Dispatcher (2/3/4-bit rows via row_nbits + code_off)
// ---------------------------------------------------------------------------
template <int WAVES_PER_BLK = 8>
__global__ void gemv_v4_mixed_kernel(const uint32_t* __restrict__ codes,
                                     const int32_t* __restrict__ code_off,
                                     const __half* __restrict__ row_scale,
                                     const uint8_t* __restrict__ row_nbits,
                                     const __half* __restrict__ x_rot,
                                     __half* __restrict__ out,
                                     const int R, const int K,
                                     const uint32_t lut2_01, const uint32_t lut2_23,
                                     const uint32_t lut3_01, const uint32_t lut3_23,
                                     const uint32_t lut4_01, const uint32_t lut4_23,
                                     const uint32_t lut4_45, const uint32_t lut4_67) {
  const int row = blockIdx.x * WAVES_PER_BLK + (threadIdx.x / kWave);
  if (row >= R) return;
  const int lane = threadIdx.x & (kWave - 1);
  const int nb = row_nbits[row];
  const uint32_t* row_w = codes + code_off[row];
  const v2h* xv = reinterpret_cast<const v2h*>(x_rot);

  float acc = 0.0f;
  if (nb == 4) {
    const int nwords = K / 8;
    for (int wi = lane; wi < nwords; wi += kWave) {
      uint32_t word = row_w[wi];
      const int k2 = wi * 4;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t c0 = word & 0xFu;
        const uint32_t c1 = (word >> 4) & 0xFu;
        const uint32_t neg0 = (c0 < 8u) ? 1u : 0u;
        const uint32_t neg1 = (c1 < 8u) ? 1u : 0u;
        const uint32_t m0 = neg0 ? (7u - c0) : (c0 - 8u);
        const uint32_t m1 = neg1 ? (7u - c1) : (c1 - 8u);
        const v2h wt = lut8_sm_pair_v2h(m0, m1, neg0 | (neg1 << 1), lut4_23, lut4_01, lut4_67, lut4_45);
        acc = __builtin_amdgcn_fdot2(wt, xv[k2 + j], acc, false);
        word >>= 8;
      }
    }
  } else if (nb == 3) {
    const int ng = K / 32;
    for (int g = lane; g < ng; g += kWave) {
      uint32_t w0 = row_w[g * 3 + 0];
      uint32_t w1 = row_w[g * 3 + 1];
      uint32_t s = row_w[g * 3 + 2];
      const int k2 = g * 16;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        acc = __builtin_amdgcn_fdot2(lut4_sm_pair_v2h(w0 & 0xFu, s & 0x3u, lut3_23, lut3_01), xv[k2 + j], acc, false);
        w0 >>= 4;
        s >>= 2;
      }
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        acc = __builtin_amdgcn_fdot2(lut4_sm_pair_v2h(w1 & 0xFu, s & 0x3u, lut3_23, lut3_01), xv[k2 + 8 + j], acc, false);
        w1 >>= 4;
        s >>= 2;
      }
    }
  } else {
    const int nwords = K / 16;
    for (int wi = lane; wi < nwords; wi += kWave) {
      uint32_t word = row_w[wi];
      const int k2 = wi * 8;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        acc = __builtin_amdgcn_fdot2(lut4_pair_v2h(word & 0xFu, lut2_23, lut2_01), xv[k2 + j], acc, false);
        word >>= 4;
      }
    }
  }
  acc = wave_reduce_sum(acc);
  if (lane == 0) {
    out[row] = __float2half_rn(acc * __half2float(row_scale[row]));
  }
}

// ---------------------------------------------------------------------------
// 6. HI2 v3.2 Compact Reference: INT4/B32 (0x6400 magic + v_pk_fma_f16)
// ---------------------------------------------------------------------------
__device__ __forceinline__ v2h codes_to_v2h(uint32_t c0, uint32_t c1) {
  union {
    uint32_t u;
    v2h h;
  } v;
  v.u = (0x6400u | c0) | ((0x6400u | c1) << 16);
  const v2h sub = {(_Float16)1024.0f, (_Float16)1024.0f};
  return v.h - sub;
}

template <int WAVES_PER_BLK = 8>
__global__ void gemv_v32_int4_b32_ref_kernel(const uint32_t* __restrict__ codes,
                                             const uint8_t* __restrict__ blk_params,
                                             const __half* __restrict__ row_consts,
                                             const __half* __restrict__ x_rot,
                                             __half* __restrict__ out,
                                             const int R, const int K) {
  const int row = blockIdx.x * WAVES_PER_BLK + (threadIdx.x / kWave);
  if (row >= R) return;
  const int lane = threadIdx.x & (kWave - 1);
  const int nwords = K / 8;
  const uint32_t* row_w = codes + static_cast<int64_t>(row) * nwords;
  const uint8_t* row_p = blk_params + static_cast<int64_t>(row) * (K / 32) * 2;
  const float lo_min = __half2float(row_consts[row * 3 + 0]);
  const float lo_scale = __half2float(row_consts[row * 3 + 1]);
  const float st_scale = __half2float(row_consts[row * 3 + 2]);
  const v2h* xv = reinterpret_cast<const v2h*>(x_rot);

  float acc = 0.0f;
  // Every 4 int32 words = 32 weights = 1 B32 block
  for (int wi = lane; wi < nwords; wi += kWave) {
    const int blk = wi >> 2;
    const __half lo = __float2half_rn(__fmaf_rn(static_cast<float>(row_p[blk * 2]), lo_scale, lo_min));
    const __half st = __float2half_rn(static_cast<float>(row_p[blk * 2 + 1]) * st_scale);
    const v2h v_lo = {static_cast<_Float16>(lo), static_cast<_Float16>(lo)};
    const v2h v_st = {static_cast<_Float16>(st), static_cast<_Float16>(st)};

    uint32_t word = row_w[wi];
    const int k2 = wi * 4;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const v2h q = codes_to_v2h(word & 0xFu, (word >> 4) & 0xFu);
      const v2h w = q * v_st + v_lo;
      acc = __builtin_amdgcn_fdot2(w, xv[k2 + j], acc, false);
      word >>= 8;
    }
  }
  acc = wave_reduce_sum(acc);
  if (lane == 0) out[row] = __float2half_rn(acc);
}

// ---------------------------------------------------------------------------
// 7. Optimized RDNA2 (gfx1030) Decode Kernels (v2)
//    * as_v2h & coalesced uint4 x_rot reuse across 2 rows/wave
//    * LDS byte-quad/pair LUTs (no multi-way register select chains)
//    * Plane-major SoA INT3 (w0[ng], w1[ng], s[ng] - zero stride-3 coalescing loss)
//    * Zero-LUT uniform INT4 (0x64006400u + (-1031.5)) for latency comparison
//    * Ragged & bucketed mixed 2/3/4-bit dispatchers + 2 rows/wave v32 baseline
// ---------------------------------------------------------------------------
__device__ __forceinline__ v2h as_v2h(uint32_t u) {
  union {
    uint32_t u;
    v2h h;
  } cvt;
  cvt.u = u;
  return cvt.h;
}

__device__ __host__ inline uint32_t pack_f16_pair(float a, float b) {
  return static_cast<uint32_t>(f32_to_f16_bits(a)) |
         (static_cast<uint32_t>(f32_to_f16_bits(b)) << 16);
}

__device__ __forceinline__ uint16_t lm4_wire_f16_bits(int c, uint32_t l01, uint32_t l23,
                                                      uint32_t l45, uint32_t l67) {
  const uint32_t neg = (c < 8) ? 1u : 0u;
  const uint32_t m = neg ? static_cast<uint32_t>(7 - c) : static_cast<uint32_t>(c - 8);
  const uint32_t pair = (m < 2u) ? l01 : ((m < 4u) ? l23 : ((m < 6u) ? l45 : l67));
  const uint16_t mag_bits = static_cast<uint16_t>((pair >> ((m & 1u) * 16u)) & 0xFFFFu);
  return static_cast<uint16_t>(mag_bits ^ (neg << 15));
}

// 7a. INT2 LDS quad-LUT + 2 rows/wave + uint4 x_rot reuse (2 KiB LDS)
template <int WAVES_PER_BLK = 8>
__global__ void gemv_v4_int2_lds_kernel(const uint32_t* __restrict__ codes,
                                        const __half* __restrict__ row_scale,
                                        const __half* __restrict__ x_rot,
                                        __half* __restrict__ out,
                                        const int R, const int K,
                                        const uint32_t lut01, const uint32_t lut23) {
  __shared__ uint2 lds_i2[256];
  if (threadIdx.x < 256) {
    const uint32_t t = threadIdx.x;
    const uint32_t b[4] = {
        lut01 & 0xFFFFu,
        lut01 >> 16,
        lut23 & 0xFFFFu,
        lut23 >> 16,
    };
    lds_i2[t] = make_uint2(b[t & 3u] | (b[(t >> 2) & 3u] << 16),
                           b[(t >> 4) & 3u] | (b[(t >> 6) & 3u] << 16));
  }
  __syncthreads();

  const int row0 = (blockIdx.x * WAVES_PER_BLK + (threadIdx.x / kWave)) * 2;
  if (row0 >= R) return;
  const int row1 = row0 + 1;
  const bool has1 = row1 < R;
  const int lane = threadIdx.x & (kWave - 1);
  const int nwords = K / 16;
  const uint32_t* r0_w = codes + static_cast<int64_t>(row0) * nwords;
  const uint32_t* r1_w = has1 ? (codes + static_cast<int64_t>(row1) * nwords) : r0_w;
  const uint4* xv4 = reinterpret_cast<const uint4*>(x_rot);

  float acc0 = 0.0f, acc1 = 0.0f;
  for (int wi = lane; wi < nwords; wi += kWave) {
    const uint4 x0 = xv4[wi * 2 + 0];
    const uint4 x1 = xv4[wi * 2 + 1];
    const uint32_t w0 = r0_w[wi];
    const uint32_t w1 = has1 ? r1_w[wi] : 0u;

    const uint2 a0 = lds_i2[w0 & 0xFFu];
    const uint2 a1 = lds_i2[(w0 >> 8) & 0xFFu];
    const uint2 a2 = lds_i2[(w0 >> 16) & 0xFFu];
    const uint2 a3 = lds_i2[(w0 >> 24) & 0xFFu];
    acc0 = __builtin_amdgcn_fdot2(as_v2h(a0.x), as_v2h(x0.x), acc0, false);
    acc0 = __builtin_amdgcn_fdot2(as_v2h(a0.y), as_v2h(x0.y), acc0, false);
    acc0 = __builtin_amdgcn_fdot2(as_v2h(a1.x), as_v2h(x0.z), acc0, false);
    acc0 = __builtin_amdgcn_fdot2(as_v2h(a1.y), as_v2h(x0.w), acc0, false);
    acc0 = __builtin_amdgcn_fdot2(as_v2h(a2.x), as_v2h(x1.x), acc0, false);
    acc0 = __builtin_amdgcn_fdot2(as_v2h(a2.y), as_v2h(x1.y), acc0, false);
    acc0 = __builtin_amdgcn_fdot2(as_v2h(a3.x), as_v2h(x1.z), acc0, false);
    acc0 = __builtin_amdgcn_fdot2(as_v2h(a3.y), as_v2h(x1.w), acc0, false);

    if (has1) {
      const uint2 b0 = lds_i2[w1 & 0xFFu];
      const uint2 b1 = lds_i2[(w1 >> 8) & 0xFFu];
      const uint2 b2 = lds_i2[(w1 >> 16) & 0xFFu];
      const uint2 b3 = lds_i2[(w1 >> 24) & 0xFFu];
      acc1 = __builtin_amdgcn_fdot2(as_v2h(b0.x), as_v2h(x0.x), acc1, false);
      acc1 = __builtin_amdgcn_fdot2(as_v2h(b0.y), as_v2h(x0.y), acc1, false);
      acc1 = __builtin_amdgcn_fdot2(as_v2h(b1.x), as_v2h(x0.z), acc1, false);
      acc1 = __builtin_amdgcn_fdot2(as_v2h(b1.y), as_v2h(x0.w), acc1, false);
      acc1 = __builtin_amdgcn_fdot2(as_v2h(b2.x), as_v2h(x1.x), acc1, false);
      acc1 = __builtin_amdgcn_fdot2(as_v2h(b2.y), as_v2h(x1.y), acc1, false);
      acc1 = __builtin_amdgcn_fdot2(as_v2h(b3.x), as_v2h(x1.z), acc1, false);
      acc1 = __builtin_amdgcn_fdot2(as_v2h(b3.y), as_v2h(x1.w), acc1, false);
    }
  }
  acc0 = wave_reduce_sum(acc0);
  if (has1) acc1 = wave_reduce_sum(acc1);
  if (lane == 0) {
    out[row0] = __float2half_rn(acc0 * __half2float(row_scale[row0]));
    if (has1) out[row1] = __float2half_rn(acc1 * __half2float(row_scale[row1]));
  }
}

// 7b. Plane-major SoA INT3 LDS quad-magnitude LUT + sign XOR + 2 rows/wave (2 KiB LDS)
__device__ __forceinline__ float dot16_i3_byte_quads(uint32_t w, uint32_t s16,
                                                     const uint4 x0, const uint4 x1,
                                                     const uint2* __restrict__ lds_mag,
                                                     float acc) {
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    uint2 m = lds_mag[(w >> (k * 8)) & 0xFFu];
    const uint32_t s4 = (s16 >> (k * 4)) & 0xFu;
    m.x ^= ((s4 & 1u) << 15) | ((s4 & 2u) << 30);
    m.y ^= ((s4 & 4u) << 13) | ((s4 & 8u) << 28);
    const uint32_t hx = (k == 0) ? x0.x : ((k == 1) ? x0.z : ((k == 2) ? x1.x : x1.z));
    const uint32_t hy = (k == 0) ? x0.y : ((k == 1) ? x0.w : ((k == 2) ? x1.y : x1.w));
    acc = __builtin_amdgcn_fdot2(as_v2h(m.x), as_v2h(hx), acc, false);
    acc = __builtin_amdgcn_fdot2(as_v2h(m.y), as_v2h(hy), acc, false);
  }
  return acc;
}

template <int WAVES_PER_BLK = 8>
__global__ void gemv_v4_int3_soa_lds_kernel(const uint32_t* __restrict__ codes,
                                            const __half* __restrict__ row_scale,
                                            const __half* __restrict__ x_rot,
                                            __half* __restrict__ out,
                                            const int R, const int K,
                                            const uint32_t lut01, const uint32_t lut23) {
  __shared__ uint2 lds_i3_mag[256];
  if (threadIdx.x < 256) {
    const uint32_t t = threadIdx.x;
    const uint32_t b[4] = {
        lut01 & 0xFFFFu,
        lut01 >> 16,
        lut23 & 0xFFFFu,
        lut23 >> 16,
    };
    lds_i3_mag[t] = make_uint2(b[t & 3u] | (b[(t >> 2) & 3u] << 16),
                               b[(t >> 4) & 3u] | (b[(t >> 6) & 3u] << 16));
  }
  __syncthreads();

  const int row0 = (blockIdx.x * WAVES_PER_BLK + (threadIdx.x / kWave)) * 2;
  if (row0 >= R) return;
  const int row1 = row0 + 1;
  const bool has1 = row1 < R;
  const int lane = threadIdx.x & (kWave - 1);
  const int ng = K / 32;
  const uint32_t* r0_base = codes + static_cast<int64_t>(row0) * (ng * 3);
  const uint32_t* r1_base = has1 ? (codes + static_cast<int64_t>(row1) * (ng * 3)) : r0_base;
  const uint4* xv4 = reinterpret_cast<const uint4*>(x_rot);

  float acc0 = 0.0f, acc1 = 0.0f;
  for (int g = lane; g < ng; g += kWave) {
    const uint4 x0 = xv4[g * 4 + 0];
    const uint4 x1 = xv4[g * 4 + 1];
    const uint4 x2 = xv4[g * 4 + 2];
    const uint4 x3 = xv4[g * 4 + 3];

    const uint32_t r0_w0 = r0_base[g];
    const uint32_t r0_w1 = r0_base[ng + g];
    const uint32_t r0_s = r0_base[2 * ng + g];
    acc0 = dot16_i3_byte_quads(r0_w0, r0_s & 0xFFFFu, x0, x1, lds_i3_mag, acc0);
    acc0 = dot16_i3_byte_quads(r0_w1, r0_s >> 16, x2, x3, lds_i3_mag, acc0);

    if (has1) {
      const uint32_t r1_w0 = r1_base[g];
      const uint32_t r1_w1 = r1_base[ng + g];
      const uint32_t r1_s = r1_base[2 * ng + g];
      acc1 = dot16_i3_byte_quads(r1_w0, r1_s & 0xFFFFu, x0, x1, lds_i3_mag, acc1);
      acc1 = dot16_i3_byte_quads(r1_w1, r1_s >> 16, x2, x3, lds_i3_mag, acc1);
    }
  }
  acc0 = wave_reduce_sum(acc0);
  if (has1) acc1 = wave_reduce_sum(acc1);
  if (lane == 0) {
    out[row0] = __float2half_rn(acc0 * __half2float(row_scale[row0]));
    if (has1) out[row1] = __float2half_rn(acc1 * __half2float(row_scale[row1]));
  }
}

// 7c. Plane-major SoA INT3 signed 64-entry LDS LUT (256 B LDS, zero XOR) + 2 rows/wave
template <int WAVES_PER_BLK = 8>
__global__ void gemv_v4_int3_soa_lut64_kernel(const uint32_t* __restrict__ codes,
                                              const __half* __restrict__ row_scale,
                                              const __half* __restrict__ x_rot,
                                              __half* __restrict__ out,
                                              const int R, const int K,
                                              const uint32_t lut01, const uint32_t lut23) {
  __shared__ uint32_t lds_i3_s64[64];
  if (threadIdx.x < 64) {
    const uint32_t t = threadIdx.x;
    const uint32_t u4 = t & 0xFu;
    const uint32_t s2 = t >> 4;
    const uint32_t b[4] = {
        lut01 & 0xFFFFu,
        lut01 >> 16,
        lut23 & 0xFFFFu,
        lut23 >> 16,
    };
    const uint32_t p = b[u4 & 3u] | (b[u4 >> 2] << 16);
    lds_i3_s64[t] = p ^ (((s2 & 1u) << 15) | ((s2 & 2u) << 30));
  }
  __syncthreads();

  const int row0 = (blockIdx.x * WAVES_PER_BLK + (threadIdx.x / kWave)) * 2;
  if (row0 >= R) return;
  const int row1 = row0 + 1;
  const bool has1 = row1 < R;
  const int lane = threadIdx.x & (kWave - 1);
  const int ng = K / 32;
  const uint32_t* r0_base = codes + static_cast<int64_t>(row0) * (ng * 3);
  const uint32_t* r1_base = has1 ? (codes + static_cast<int64_t>(row1) * (ng * 3)) : r0_base;
  const uint4* xv4 = reinterpret_cast<const uint4*>(x_rot);

  auto dot8_pairs = [&](uint32_t w, uint32_t s16, const uint4 xa, const uint4 xb, float acc) {
    acc = __builtin_amdgcn_fdot2(as_v2h(lds_i3_s64[((s16 & 0x0003u) << 4) | (w & 0xFu)]), as_v2h(xa.x), acc, false);
    acc = __builtin_amdgcn_fdot2(as_v2h(lds_i3_s64[((s16 & 0x000Cu) << 2) | ((w >> 4) & 0xFu)]), as_v2h(xa.y), acc, false);
    acc = __builtin_amdgcn_fdot2(as_v2h(lds_i3_s64[(s16 & 0x0030u) | ((w >> 8) & 0xFu)]), as_v2h(xa.z), acc, false);
    acc = __builtin_amdgcn_fdot2(as_v2h(lds_i3_s64[((s16 >> 2) & 0x30u) | ((w >> 12) & 0xFu)]), as_v2h(xa.w), acc, false);
    acc = __builtin_amdgcn_fdot2(as_v2h(lds_i3_s64[((s16 >> 4) & 0x30u) | ((w >> 16) & 0xFu)]), as_v2h(xb.x), acc, false);
    acc = __builtin_amdgcn_fdot2(as_v2h(lds_i3_s64[((s16 >> 6) & 0x30u) | ((w >> 20) & 0xFu)]), as_v2h(xb.y), acc, false);
    acc = __builtin_amdgcn_fdot2(as_v2h(lds_i3_s64[((s16 >> 8) & 0x30u) | ((w >> 24) & 0xFu)]), as_v2h(xb.z), acc, false);
    acc = __builtin_amdgcn_fdot2(as_v2h(lds_i3_s64[((s16 >> 10) & 0x30u) | ((w >> 28) & 0xFu)]), as_v2h(xb.w), acc, false);
    return acc;
  };

  float acc0 = 0.0f, acc1 = 0.0f;
  for (int g = lane; g < ng; g += kWave) {
    const uint4 x0 = xv4[g * 4 + 0];
    const uint4 x1 = xv4[g * 4 + 1];
    const uint4 x2 = xv4[g * 4 + 2];
    const uint4 x3 = xv4[g * 4 + 3];

    const uint32_t r0_w0 = r0_base[g];
    const uint32_t r0_w1 = r0_base[ng + g];
    const uint32_t r0_s = r0_base[2 * ng + g];
    acc0 = dot8_pairs(r0_w0, r0_s & 0xFFFFu, x0, x1, acc0);
    acc0 = dot8_pairs(r0_w1, r0_s >> 16, x2, x3, acc0);

    if (has1) {
      const uint32_t r1_w0 = r1_base[g];
      const uint32_t r1_w1 = r1_base[ng + g];
      const uint32_t r1_s = r1_base[2 * ng + g];
      acc1 = dot8_pairs(r1_w0, r1_s & 0xFFFFu, x0, x1, acc1);
      acc1 = dot8_pairs(r1_w1, r1_s >> 16, x2, x3, acc1);
    }
  }
  acc0 = wave_reduce_sum(acc0);
  if (has1) acc1 = wave_reduce_sum(acc1);
  if (lane == 0) {
    out[row0] = __float2half_rn(acc0 * __half2float(row_scale[row0]));
    if (has1) out[row1] = __float2half_rn(acc1 * __half2float(row_scale[row1]));
  }
}

// 7d. Exact gauss_lm INT4 LDS byte-pair LUT (1 KiB LDS, zero wire-format change) + 2 rows/wave
template <int WAVES_PER_BLK = 8>
__global__ void gemv_v4_int4_lm_lds_kernel(const uint32_t* __restrict__ codes,
                                           const __half* __restrict__ row_scale,
                                           const __half* __restrict__ x_rot,
                                           __half* __restrict__ out,
                                           const int R, const int K,
                                           const uint32_t lut01, const uint32_t lut23,
                                           const uint32_t lut45, const uint32_t lut67) {
  __shared__ uint32_t lds_i4[256];
  if (threadIdx.x < 256) {
    const int c0 = static_cast<int>(threadIdx.x & 0xFu);
    const int c1 = static_cast<int>(threadIdx.x >> 4);
    const uint32_t h0 = lm4_wire_f16_bits(c0, lut01, lut23, lut45, lut67);
    const uint32_t h1 = lm4_wire_f16_bits(c1, lut01, lut23, lut45, lut67);
    lds_i4[threadIdx.x] = h0 | (h1 << 16);
  }
  __syncthreads();

  const int row0 = (blockIdx.x * WAVES_PER_BLK + (threadIdx.x / kWave)) * 2;
  if (row0 >= R) return;
  const int row1 = row0 + 1;
  const bool has1 = row1 < R;
  const int lane = threadIdx.x & (kWave - 1);
  const int nwords = K / 8;
  const uint32_t* r0_w = codes + static_cast<int64_t>(row0) * nwords;
  const uint32_t* r1_w = has1 ? (codes + static_cast<int64_t>(row1) * nwords) : r0_w;
  const uint4* xv4 = reinterpret_cast<const uint4*>(x_rot);

  float acc0 = 0.0f, acc1 = 0.0f;
  for (int wi = lane; wi < nwords; wi += kWave) {
    const uint4 x4 = xv4[wi];
    const uint32_t w0 = r0_w[wi];
    const uint32_t w1 = has1 ? r1_w[wi] : 0u;

    acc0 = __builtin_amdgcn_fdot2(as_v2h(lds_i4[w0 & 0xFFu]), as_v2h(x4.x), acc0, false);
    acc0 = __builtin_amdgcn_fdot2(as_v2h(lds_i4[(w0 >> 8) & 0xFFu]), as_v2h(x4.y), acc0, false);
    acc0 = __builtin_amdgcn_fdot2(as_v2h(lds_i4[(w0 >> 16) & 0xFFu]), as_v2h(x4.z), acc0, false);
    acc0 = __builtin_amdgcn_fdot2(as_v2h(lds_i4[(w0 >> 24) & 0xFFu]), as_v2h(x4.w), acc0, false);

    if (has1) {
      acc1 = __builtin_amdgcn_fdot2(as_v2h(lds_i4[w1 & 0xFFu]), as_v2h(x4.x), acc1, false);
      acc1 = __builtin_amdgcn_fdot2(as_v2h(lds_i4[(w1 >> 8) & 0xFFu]), as_v2h(x4.y), acc1, false);
      acc1 = __builtin_amdgcn_fdot2(as_v2h(lds_i4[(w1 >> 16) & 0xFFu]), as_v2h(x4.z), acc1, false);
      acc1 = __builtin_amdgcn_fdot2(as_v2h(lds_i4[(w1 >> 24) & 0xFFu]), as_v2h(x4.w), acc1, false);
    }
  }
  acc0 = wave_reduce_sum(acc0);
  if (has1) acc1 = wave_reduce_sum(acc1);
  if (lane == 0) {
    out[row0] = __float2half_rn(acc0 * __half2float(row_scale[row0]));
    if (has1) out[row1] = __float2half_rn(acc1 * __half2float(row_scale[row1]));
  }
}

// 7e. Zero-LUT uniform INT4 (nibble-interleaved pair packing) + 2 rows/wave (0 B LDS)
__device__ __forceinline__ v2h unif4_pair_v2h(uint32_t shifted_word) {
  const uint32_t u = (shifted_word & 0x000F000Fu) | 0x64006400u;
  const v2h bias = {(_Float16)(-1032.0f), (_Float16)(-1032.0f)};
  return as_v2h(u) + bias;
}

template <int WAVES_PER_BLK = 8>
__global__ void gemv_v4_int4_unif_kernel(const uint32_t* __restrict__ codes,
                                         const __half* __restrict__ row_scale,
                                         const __half* __restrict__ x_rot,
                                         __half* __restrict__ out,
                                         const int R, const int K,
                                         const float half_sum_x) {
  const int row0 = (blockIdx.x * WAVES_PER_BLK + (threadIdx.x / kWave)) * 2;
  if (row0 >= R) return;
  const int row1 = row0 + 1;
  const bool has1 = row1 < R;
  const int lane = threadIdx.x & (kWave - 1);
  const int nwords = K / 8;
  const uint32_t* r0_w = codes + static_cast<int64_t>(row0) * nwords;
  const uint32_t* r1_w = has1 ? (codes + static_cast<int64_t>(row1) * nwords) : r0_w;
  const uint4* xv4 = reinterpret_cast<const uint4*>(x_rot);

  float acc0 = 0.0f, acc1 = 0.0f;
  for (int wi = lane; wi < nwords; wi += kWave) {
    const uint4 x4 = xv4[wi];
    const uint32_t w0 = r0_w[wi];
    const uint32_t w1 = has1 ? r1_w[wi] : 0u;

    acc0 = __builtin_amdgcn_fdot2(unif4_pair_v2h(w0), as_v2h(x4.x), acc0, false);
    acc0 = __builtin_amdgcn_fdot2(unif4_pair_v2h(w0 >> 4), as_v2h(x4.y), acc0, false);
    acc0 = __builtin_amdgcn_fdot2(unif4_pair_v2h(w0 >> 8), as_v2h(x4.z), acc0, false);
    acc0 = __builtin_amdgcn_fdot2(unif4_pair_v2h(w0 >> 12), as_v2h(x4.w), acc0, false);

    if (has1) {
      acc1 = __builtin_amdgcn_fdot2(unif4_pair_v2h(w1), as_v2h(x4.x), acc1, false);
      acc1 = __builtin_amdgcn_fdot2(unif4_pair_v2h(w1 >> 4), as_v2h(x4.y), acc1, false);
      acc1 = __builtin_amdgcn_fdot2(unif4_pair_v2h(w1 >> 8), as_v2h(x4.z), acc1, false);
      acc1 = __builtin_amdgcn_fdot2(unif4_pair_v2h(w1 >> 12), as_v2h(x4.w), acc1, false);
    }
  }
  acc0 = wave_reduce_sum(acc0);
  if (has1) acc1 = wave_reduce_sum(acc1);
  if (lane == 0) {
    out[row0] = __float2half_rn((acc0 + half_sum_x) * __half2float(row_scale[row0]));
    if (has1) out[row1] = __float2half_rn((acc1 + half_sum_x) * __half2float(row_scale[row1]));
  }
}

// 7f. Optimized Mixed-Row Dispatchers (SoA INT3, LDS LUT, uint4 x_rot)
template <int WAVES_PER_BLK = 8>
__global__ void gemv_v4_mix_lm_lds_kernel(const uint32_t* __restrict__ codes,
                                          const int32_t* __restrict__ code_off,
                                          const __half* __restrict__ row_scale,
                                          const uint8_t* __restrict__ row_nbits,
                                          const __half* __restrict__ x_rot,
                                          __half* __restrict__ out,
                                          const int R, const int K,
                                          const uint32_t lut2_01, const uint32_t lut2_23,
                                          const uint32_t lut3_01, const uint32_t lut3_23,
                                          const uint32_t lut4_01, const uint32_t lut4_23,
                                          const uint32_t lut4_45, const uint32_t lut4_67) {
  __shared__ uint2 lds_i2[256];
  __shared__ uint2 lds_i3_mag[256];
  __shared__ uint32_t lds_i4[256];
  if (threadIdx.x < 256) {
    const uint32_t t = threadIdx.x;
    const uint32_t b2[4] = {lut2_01 & 0xFFFFu, lut2_01 >> 16, lut2_23 & 0xFFFFu, lut2_23 >> 16};
    const uint32_t b3[4] = {lut3_01 & 0xFFFFu, lut3_01 >> 16, lut3_23 & 0xFFFFu, lut3_23 >> 16};
    lds_i2[t] = make_uint2(b2[t & 3u] | (b2[(t >> 2) & 3u] << 16),
                           b2[(t >> 4) & 3u] | (b2[(t >> 6) & 3u] << 16));
    lds_i3_mag[t] = make_uint2(b3[t & 3u] | (b3[(t >> 2) & 3u] << 16),
                               b3[(t >> 4) & 3u] | (b3[(t >> 6) & 3u] << 16));
    const uint32_t h0 = lm4_wire_f16_bits(static_cast<int>(t & 0xFu), lut4_01, lut4_23, lut4_45, lut4_67);
    const uint32_t h1 = lm4_wire_f16_bits(static_cast<int>(t >> 4), lut4_01, lut4_23, lut4_45, lut4_67);
    lds_i4[t] = h0 | (h1 << 16);
  }
  __syncthreads();

  const int row = blockIdx.x * WAVES_PER_BLK + (threadIdx.x / kWave);
  if (row >= R) return;
  const int lane = threadIdx.x & (kWave - 1);
  const int nb = row_nbits[row];
  const uint32_t* row_w = codes + code_off[row];
  const uint4* xv4 = reinterpret_cast<const uint4*>(x_rot);

  float acc = 0.0f;
  if (nb == 4) {
    const int nwords = K / 8;
    for (int wi = lane; wi < nwords; wi += kWave) {
      const uint4 x4 = xv4[wi];
      const uint32_t w = row_w[wi];
      acc = __builtin_amdgcn_fdot2(as_v2h(lds_i4[w & 0xFFu]), as_v2h(x4.x), acc, false);
      acc = __builtin_amdgcn_fdot2(as_v2h(lds_i4[(w >> 8) & 0xFFu]), as_v2h(x4.y), acc, false);
      acc = __builtin_amdgcn_fdot2(as_v2h(lds_i4[(w >> 16) & 0xFFu]), as_v2h(x4.z), acc, false);
      acc = __builtin_amdgcn_fdot2(as_v2h(lds_i4[(w >> 24) & 0xFFu]), as_v2h(x4.w), acc, false);
    }
  } else if (nb == 3) {
    const int ng = K / 32;
    for (int g = lane; g < ng; g += kWave) {
      const uint4 x0 = xv4[g * 4 + 0];
      const uint4 x1 = xv4[g * 4 + 1];
      const uint4 x2 = xv4[g * 4 + 2];
      const uint4 x3 = xv4[g * 4 + 3];
      const uint32_t w0 = row_w[g];
      const uint32_t w1 = row_w[ng + g];
      const uint32_t s = row_w[2 * ng + g];
      acc = dot16_i3_byte_quads(w0, s & 0xFFFFu, x0, x1, lds_i3_mag, acc);
      acc = dot16_i3_byte_quads(w1, s >> 16, x2, x3, lds_i3_mag, acc);
    }
  } else {
    const int nwords = K / 16;
    for (int wi = lane; wi < nwords; wi += kWave) {
      const uint4 x0 = xv4[wi * 2 + 0];
      const uint4 x1 = xv4[wi * 2 + 1];
      const uint32_t w = row_w[wi];
      const uint2 a0 = lds_i2[w & 0xFFu];
      const uint2 a1 = lds_i2[(w >> 8) & 0xFFu];
      const uint2 a2 = lds_i2[(w >> 16) & 0xFFu];
      const uint2 a3 = lds_i2[(w >> 24) & 0xFFu];
      acc = __builtin_amdgcn_fdot2(as_v2h(a0.x), as_v2h(x0.x), acc, false);
      acc = __builtin_amdgcn_fdot2(as_v2h(a0.y), as_v2h(x0.y), acc, false);
      acc = __builtin_amdgcn_fdot2(as_v2h(a1.x), as_v2h(x0.z), acc, false);
      acc = __builtin_amdgcn_fdot2(as_v2h(a1.y), as_v2h(x0.w), acc, false);
      acc = __builtin_amdgcn_fdot2(as_v2h(a2.x), as_v2h(x1.x), acc, false);
      acc = __builtin_amdgcn_fdot2(as_v2h(a2.y), as_v2h(x1.y), acc, false);
      acc = __builtin_amdgcn_fdot2(as_v2h(a3.x), as_v2h(x1.z), acc, false);
      acc = __builtin_amdgcn_fdot2(as_v2h(a3.y), as_v2h(x1.w), acc, false);
    }
  }
  acc = wave_reduce_sum(acc);
  if (lane == 0) out[row] = __float2half_rn(acc * __half2float(row_scale[row]));
}

template <int WAVES_PER_BLK = 8>
__global__ void gemv_v4_mix_hyb_kernel(const uint32_t* __restrict__ codes,
                                       const int32_t* __restrict__ code_off,
                                       const __half* __restrict__ row_scale,
                                       const uint8_t* __restrict__ row_nbits,
                                       const __half* __restrict__ x_rot,
                                       __half* __restrict__ out,
                                       const int R, const int K,
                                       const uint32_t lut2_01, const uint32_t lut2_23,
                                       const uint32_t lut3_01, const uint32_t lut3_23,
                                       const float half_sum_x) {
  __shared__ uint2 lds_i2[256];
  __shared__ uint2 lds_i3_mag[256];
  if (threadIdx.x < 256) {
    const uint32_t t = threadIdx.x;
    const uint32_t b2[4] = {lut2_01 & 0xFFFFu, lut2_01 >> 16, lut2_23 & 0xFFFFu, lut2_23 >> 16};
    const uint32_t b3[4] = {lut3_01 & 0xFFFFu, lut3_01 >> 16, lut3_23 & 0xFFFFu, lut3_23 >> 16};
    lds_i2[t] = make_uint2(b2[t & 3u] | (b2[(t >> 2) & 3u] << 16),
                           b2[(t >> 4) & 3u] | (b2[(t >> 6) & 3u] << 16));
    lds_i3_mag[t] = make_uint2(b3[t & 3u] | (b3[(t >> 2) & 3u] << 16),
                               b3[(t >> 4) & 3u] | (b3[(t >> 6) & 3u] << 16));
  }
  __syncthreads();

  const int row = blockIdx.x * WAVES_PER_BLK + (threadIdx.x / kWave);
  if (row >= R) return;
  const int lane = threadIdx.x & (kWave - 1);
  const int nb = row_nbits[row];
  const uint32_t* row_w = codes + code_off[row];
  const uint4* xv4 = reinterpret_cast<const uint4*>(x_rot);

  float acc = 0.0f;
  if (nb == 4) {
    const int nwords = K / 8;
    for (int wi = lane; wi < nwords; wi += kWave) {
      const uint4 x4 = xv4[wi];
      const uint32_t w = row_w[wi];
      acc = __builtin_amdgcn_fdot2(unif4_pair_v2h(w), as_v2h(x4.x), acc, false);
      acc = __builtin_amdgcn_fdot2(unif4_pair_v2h(w >> 4), as_v2h(x4.y), acc, false);
      acc = __builtin_amdgcn_fdot2(unif4_pair_v2h(w >> 8), as_v2h(x4.z), acc, false);
      acc = __builtin_amdgcn_fdot2(unif4_pair_v2h(w >> 12), as_v2h(x4.w), acc, false);
    }
  } else if (nb == 3) {
    const int ng = K / 32;
    for (int g = lane; g < ng; g += kWave) {
      const uint4 x0 = xv4[g * 4 + 0];
      const uint4 x1 = xv4[g * 4 + 1];
      const uint4 x2 = xv4[g * 4 + 2];
      const uint4 x3 = xv4[g * 4 + 3];
      const uint32_t w0 = row_w[g];
      const uint32_t w1 = row_w[ng + g];
      const uint32_t s = row_w[2 * ng + g];
      acc = dot16_i3_byte_quads(w0, s & 0xFFFFu, x0, x1, lds_i3_mag, acc);
      acc = dot16_i3_byte_quads(w1, s >> 16, x2, x3, lds_i3_mag, acc);
    }
  } else {
    const int nwords = K / 16;
    for (int wi = lane; wi < nwords; wi += kWave) {
      const uint4 x0 = xv4[wi * 2 + 0];
      const uint4 x1 = xv4[wi * 2 + 1];
      const uint32_t w = row_w[wi];
      const uint2 a0 = lds_i2[w & 0xFFu];
      const uint2 a1 = lds_i2[(w >> 8) & 0xFFu];
      const uint2 a2 = lds_i2[(w >> 16) & 0xFFu];
      const uint2 a3 = lds_i2[(w >> 24) & 0xFFu];
      acc = __builtin_amdgcn_fdot2(as_v2h(a0.x), as_v2h(x0.x), acc, false);
      acc = __builtin_amdgcn_fdot2(as_v2h(a0.y), as_v2h(x0.y), acc, false);
      acc = __builtin_amdgcn_fdot2(as_v2h(a1.x), as_v2h(x0.z), acc, false);
      acc = __builtin_amdgcn_fdot2(as_v2h(a1.y), as_v2h(x0.w), acc, false);
      acc = __builtin_amdgcn_fdot2(as_v2h(a2.x), as_v2h(x1.x), acc, false);
      acc = __builtin_amdgcn_fdot2(as_v2h(a2.y), as_v2h(x1.y), acc, false);
      acc = __builtin_amdgcn_fdot2(as_v2h(a3.x), as_v2h(x1.z), acc, false);
      acc = __builtin_amdgcn_fdot2(as_v2h(a3.y), as_v2h(x1.w), acc, false);
    }
  }
  acc = wave_reduce_sum(acc);
  if (lane == 0) {
    const float corr = (nb == 4) ? half_sum_x : 0.0f;
    out[row] = __float2half_rn((acc + corr) * __half2float(row_scale[row]));
  }
}

// 7g. Fair 2 rows/wave + uint4 x_rot HI2 v3.2 INT4/B32 baseline
template <int WAVES_PER_BLK = 8>
__global__ void gemv_v32_int4_b32_r2_kernel(const uint32_t* __restrict__ codes,
                                            const uint8_t* __restrict__ blk_params,
                                            const __half* __restrict__ row_consts,
                                            const __half* __restrict__ x_rot,
                                            __half* __restrict__ out,
                                            const int R, const int K) {
  const int row0 = (blockIdx.x * WAVES_PER_BLK + (threadIdx.x / kWave)) * 2;
  if (row0 >= R) return;
  const int row1 = row0 + 1;
  const bool has1 = row1 < R;
  const int lane = threadIdx.x & (kWave - 1);
  const int nwords = K / 8;
  const int nblk = K / 32;

  const uint32_t* r0_w = codes + static_cast<int64_t>(row0) * nwords;
  const uint32_t* r1_w = has1 ? (codes + static_cast<int64_t>(row1) * nwords) : r0_w;
  const uint8_t* r0_p = blk_params + static_cast<int64_t>(row0) * nblk * 2;
  const uint8_t* r1_p = has1 ? (blk_params + static_cast<int64_t>(row1) * nblk * 2) : r0_p;

  const float lo_min0 = __half2float(row_consts[row0 * 3 + 0]);
  const float lo_sc0 = __half2float(row_consts[row0 * 3 + 1]);
  const float st_sc0 = __half2float(row_consts[row0 * 3 + 2]);
  const float lo_min1 = has1 ? __half2float(row_consts[row1 * 3 + 0]) : 0.0f;
  const float lo_sc1 = has1 ? __half2float(row_consts[row1 * 3 + 1]) : 0.0f;
  const float st_sc1 = has1 ? __half2float(row_consts[row1 * 3 + 2]) : 0.0f;

  const uint4* xv4 = reinterpret_cast<const uint4*>(x_rot);
  float acc0 = 0.0f, acc1 = 0.0f;
  for (int wi = lane; wi < nwords; wi += kWave) {
    const uint4 x4 = xv4[wi];
    const int blk = wi >> 2;
    {
      const __half lo = __float2half_rn(__fmaf_rn(static_cast<float>(r0_p[blk * 2]), lo_sc0, lo_min0));
      const __half st = __float2half_rn(static_cast<float>(r0_p[blk * 2 + 1]) * st_sc0);
      const v2h v_lo = {static_cast<_Float16>(lo), static_cast<_Float16>(lo)};
      const v2h v_st = {static_cast<_Float16>(st), static_cast<_Float16>(st)};
      uint32_t word = r0_w[wi];
      acc0 = __builtin_amdgcn_fdot2(codes_to_v2h(word & 0xFu, (word >> 4) & 0xFu) * v_st + v_lo, as_v2h(x4.x), acc0, false);
      word >>= 8;
      acc0 = __builtin_amdgcn_fdot2(codes_to_v2h(word & 0xFu, (word >> 4) & 0xFu) * v_st + v_lo, as_v2h(x4.y), acc0, false);
      word >>= 8;
      acc0 = __builtin_amdgcn_fdot2(codes_to_v2h(word & 0xFu, (word >> 4) & 0xFu) * v_st + v_lo, as_v2h(x4.z), acc0, false);
      word >>= 8;
      acc0 = __builtin_amdgcn_fdot2(codes_to_v2h(word & 0xFu, (word >> 4) & 0xFu) * v_st + v_lo, as_v2h(x4.w), acc0, false);
    }
    if (has1) {
      const __half lo = __float2half_rn(__fmaf_rn(static_cast<float>(r1_p[blk * 2]), lo_sc1, lo_min1));
      const __half st = __float2half_rn(static_cast<float>(r1_p[blk * 2 + 1]) * st_sc1);
      const v2h v_lo = {static_cast<_Float16>(lo), static_cast<_Float16>(lo)};
      const v2h v_st = {static_cast<_Float16>(st), static_cast<_Float16>(st)};
      uint32_t word = r1_w[wi];
      acc1 = __builtin_amdgcn_fdot2(codes_to_v2h(word & 0xFu, (word >> 4) & 0xFu) * v_st + v_lo, as_v2h(x4.x), acc1, false);
      word >>= 8;
      acc1 = __builtin_amdgcn_fdot2(codes_to_v2h(word & 0xFu, (word >> 4) & 0xFu) * v_st + v_lo, as_v2h(x4.y), acc1, false);
      word >>= 8;
      acc1 = __builtin_amdgcn_fdot2(codes_to_v2h(word & 0xFu, (word >> 4) & 0xFu) * v_st + v_lo, as_v2h(x4.z), acc1, false);
      word >>= 8;
      acc1 = __builtin_amdgcn_fdot2(codes_to_v2h(word & 0xFu, (word >> 4) & 0xFu) * v_st + v_lo, as_v2h(x4.w), acc1, false);
    }
  }
  acc0 = wave_reduce_sum(acc0);
  if (has1) acc1 = wave_reduce_sum(acc1);
  if (lane == 0) {
    out[row0] = __float2half_rn(acc0);
    if (has1) out[row1] = __float2half_rn(acc1);
  }
}

// ---------------------------------------------------------------------------
// Self-test + Bandwidth/Latency Benchmark Host Harness
// ---------------------------------------------------------------------------
#define HIP_CHECK(call)                                                        \
  do {                                                                         \
    hipError_t e_ = (call);                                                    \
    if (e_ != hipSuccess) {                                                    \
      std::fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__,        \
                   hipGetErrorString(e_));                                     \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

static double time_ms(hipStream_t st, int warmup, int iters, auto&& fn) {
  for (int i = 0; i < warmup; ++i) fn();
  HIP_CHECK(hipStreamSynchronize(st));
  hipEvent_t s, e;
  HIP_CHECK(hipEventCreate(&s));
  HIP_CHECK(hipEventCreate(&e));
  HIP_CHECK(hipEventRecord(s, st));
  for (int i = 0; i < iters; ++i) fn();
  HIP_CHECK(hipEventRecord(e, st));
  HIP_CHECK(hipEventSynchronize(e));
  float ms = 0.0f;
  HIP_CHECK(hipEventElapsedTime(&ms, s, e));
  HIP_CHECK(hipEventDestroy(s));
  HIP_CHECK(hipEventDestroy(e));
  return static_cast<double>(ms) / iters;
}

static double time_ms_idx(hipStream_t st, int warmup, int iters, auto&& fn) {
  for (int i = 0; i < warmup; ++i) fn(i);
  HIP_CHECK(hipStreamSynchronize(st));
  hipEvent_t s, e;
  HIP_CHECK(hipEventCreate(&s));
  HIP_CHECK(hipEventCreate(&e));
  HIP_CHECK(hipEventRecord(s, st));
  for (int i = 0; i < iters; ++i) fn(i);
  HIP_CHECK(hipEventRecord(e, st));
  HIP_CHECK(hipEventSynchronize(e));
  float ms = 0.0f;
  HIP_CHECK(hipEventElapsedTime(&ms, s, e));
  HIP_CHECK(hipEventDestroy(s));
  HIP_CHECK(hipEventDestroy(e));
  return static_cast<double>(ms) / iters;
}

int main() {
  // Exact fp16 Lloyd-Max tables from hi2/transform.py:gauss_levels
  const float lm2[4] = {-1.510f, -0.4528f, 0.4528f, 1.510f};
  const float lm3_mag[4] = {0.2451f, 0.7559f, 1.344f, 2.152f};
  const float lm4_mag[8] = {0.1284f, 0.3882f, 0.6567f, 0.9424f, 1.256f, 1.618f, 2.068f, 2.732f};
  constexpr float kUnifDelta4 = 0.3352f;
  const uint32_t l2_01 = pack_f16_pair(lm2[0], lm2[1]), l2_23 = pack_f16_pair(lm2[2], lm2[3]);
  const uint32_t l3_01 = pack_f16_pair(lm3_mag[0], lm3_mag[1]), l3_23 = pack_f16_pair(lm3_mag[2], lm3_mag[3]);
  const uint32_t l4_01 = pack_f16_pair(lm4_mag[0], lm4_mag[1]), l4_23 = pack_f16_pair(lm4_mag[2], lm4_mag[3]);
  const uint32_t l4_45 = pack_f16_pair(lm4_mag[4], lm4_mag[5]), l4_67 = pack_f16_pair(lm4_mag[6], lm4_mag[7]);
  auto lm4_val = [&](int c) -> double {
    bool neg = c < 8;
    int m = neg ? (7 - c) : (c - 8);
    return static_cast<double>(__half2float(__float2half_rn(lm4_mag[m]))) * (neg ? -1.0 : 1.0);
  };

  // 1. CPU reference parity tests on R=64, K=256 for all kernels
  {
    constexpr int R = 64, K = 256;
    std::vector<__half> h_x(K), h_rs(R), h_rs_unif(R), h_rc32(R * 3), h_out(R);
    for (int i = 0; i < K; ++i) h_x[i] = __float2half_rn(0.1f * std::sin(i * 0.37f) + 0.03f * std::cos(i * 0.19f));
    for (int r = 0; r < R; ++r) {
      float s = 0.05f + 0.01f * (r % 7);
      h_rs[r] = __float2half_rn(s);
      h_rs_unif[r] = __float2half_rn(__half2float(h_rs[r]) * kUnifDelta4);
      h_rc32[r * 3 + 0] = __float2half_rn(-0.2f + 0.01f * (r % 5));
      h_rc32[r * 3 + 1] = __float2half_rn(0.004f + 0.0005f * (r % 3));
      h_rc32[r * 3 + 2] = __float2half_rn(0.003f + 0.0004f * (r % 4));
    }

    __half *d_x, *d_rs, *d_rs_unif, *d_rc32, *d_o;
    HIP_CHECK(hipMalloc(&d_x, K * 2));
    HIP_CHECK(hipMalloc(&d_rs, R * 2));
    HIP_CHECK(hipMalloc(&d_rs_unif, R * 2));
    HIP_CHECK(hipMalloc(&d_rc32, R * 6));
    HIP_CHECK(hipMalloc(&d_o, R * 2));
    HIP_CHECK(hipMemcpy(d_x, h_x.data(), K * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_rs, h_rs.data(), R * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_rs_unif, h_rs_unif.data(), R * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_rc32, h_rc32.data(), R * 6, hipMemcpyHostToDevice));

    auto check_err = [&](const char* name, const std::vector<double>& ref) {
      HIP_CHECK(hipMemcpy(h_out.data(), d_o, R * 2, hipMemcpyDeviceToHost));
      double max_err = 0.0;
      for (int r = 0; r < R; ++r) max_err = std::max(max_err, std::abs(__half2float(h_out[r]) - ref[r]));
      std::printf("Parity %-18s max_abs_err=%.3e\n", name, max_err);
      if (!(max_err < 2e-3)) {
        std::fprintf(stderr, "PARITY FAIL for %s: %.6e >= 2e-3\n", name, max_err);
        std::exit(2);
      }
    };

    // 1a. INT2 (v4_i2 & v4_i2_lds)
    {
      const int nwords = K / 16;
      std::vector<uint32_t> h_c2(R * nwords, 0u);
      std::vector<double> ref2(R, 0.0);
      for (int r = 0; r < R; ++r) {
        for (int wi = 0; wi < nwords; ++wi) {
          uint32_t w = 0;
          for (int j = 0; j < 16; ++j) {
            uint32_t c = (r * 11 + wi * 5 + j * 3) & 3u;
            w |= (c << (2 * j));
            ref2[r] += static_cast<double>(__half2float(__float2half_rn(lm2[c]))) *
                       static_cast<double>(__half2float(h_x[wi * 16 + j]));
          }
          h_c2[r * nwords + wi] = w;
        }
        ref2[r] *= static_cast<double>(__half2float(h_rs[r]));
      }
      uint32_t* d_c2;
      HIP_CHECK(hipMalloc(&d_c2, h_c2.size() * 4));
      HIP_CHECK(hipMemcpy(d_c2, h_c2.data(), h_c2.size() * 4, hipMemcpyHostToDevice));
      gemv_v4_int2_lds_kernel<8><<<((R + 1) / 2 + 7) / 8, 256>>>(d_c2, d_rs, d_x, d_o, R, K, l2_01, l2_23);
      check_err("v4_i2_lds", ref2);
      HIP_CHECK(hipFree(d_c2));
    }

    // 1b. INT3 (stride-3 baseline + SoA LDS + SoA LUT64)
    const int ng = K / 32;
    std::vector<uint32_t> h_c3_str3(R * ng * 3), h_c3_soa(R * ng * 3);
    std::vector<double> ref3(R, 0.0);
    for (int r = 0; r < R; ++r) {
      for (int g = 0; g < ng; ++g) {
        uint32_t w0 = 0, w1 = 0, ws = 0;
        for (int j = 0; j < 32; ++j) {
          uint32_t c = (r * 13 + g * 7 + j * 5) & 7u;
          bool neg = c < 4u;
          uint32_t mag = neg ? (3u - c) : (c - 4u);
          double val = __half2float(__float2half_rn(lm3_mag[mag])) * (neg ? -1.0 : 1.0);
          ref3[r] += val * static_cast<double>(__half2float(h_x[g * 32 + j]));
          if (j < 16) w0 |= (mag << (2 * j));
          else w1 |= (mag << (2 * (j - 16)));
          if (neg) ws |= (1u << j);
        }
        h_c3_str3[(r * ng + g) * 3 + 0] = w0;
        h_c3_str3[(r * ng + g) * 3 + 1] = w1;
        h_c3_str3[(r * ng + g) * 3 + 2] = ws;
        h_c3_soa[r * ng * 3 + g] = w0;
        h_c3_soa[r * ng * 3 + ng + g] = w1;
        h_c3_soa[r * ng * 3 + 2 * ng + g] = ws;
      }
      ref3[r] *= static_cast<double>(__half2float(h_rs[r]));
    }
    {
      uint32_t *d_c3_str3, *d_c3_soa;
      HIP_CHECK(hipMalloc(&d_c3_str3, h_c3_str3.size() * 4));
      HIP_CHECK(hipMalloc(&d_c3_soa, h_c3_soa.size() * 4));
      HIP_CHECK(hipMemcpy(d_c3_str3, h_c3_str3.data(), h_c3_str3.size() * 4, hipMemcpyHostToDevice));
      HIP_CHECK(hipMemcpy(d_c3_soa, h_c3_soa.data(), h_c3_soa.size() * 4, hipMemcpyHostToDevice));
      gemv_v4_int3_sm_kernel<8><<<(R + 7) / 8, 256>>>(d_c3_str3, d_rs, d_x, d_o, R, K, l3_01, l3_23);
      check_err("v4_i3_str3", ref3);
      gemv_v4_int3_soa_lds_kernel<8><<<((R + 1) / 2 + 7) / 8, 256>>>(d_c3_soa, d_rs, d_x, d_o, R, K, l3_01, l3_23);
      check_err("v4_i3_soa_lds", ref3);
      gemv_v4_int3_soa_lut64_kernel<8><<<((R + 1) / 2 + 7) / 8, 256>>>(d_c3_soa, d_rs, d_x, d_o, R, K, l3_01, l3_23);
      check_err("v4_i3_soa_lut64", ref3);
      HIP_CHECK(hipFree(d_c3_str3));
      HIP_CHECK(hipFree(d_c3_soa));
    }

    // 1c. INT4 gauss_lm (LDS) & INT4 uniform_sym (nibble-interleaved)
    const int nwords4 = K / 8;
    std::vector<uint32_t> h_c4_lm(R * nwords4, 0u), h_c4_unif(R * nwords4, 0u);
    std::vector<double> ref4_lm(R, 0.0), ref4_unif(R, 0.0);
    for (int r = 0; r < R; ++r) {
      for (int wi = 0; wi < nwords4; ++wi) {
        uint32_t wl = 0, wu = 0;
        for (int p = 0; p < 4; ++p) {
          int c0 = (r * 17 + wi * 7 + p * 5) & 15;
          int c1 = (r * 13 + wi * 11 + p * 3 + 1) & 15;
          wl |= (static_cast<uint32_t>(c0) << (8 * p)) | (static_cast<uint32_t>(c1) << (8 * p + 4));
          wu |= (static_cast<uint32_t>(c0) << (4 * p)) | (static_cast<uint32_t>(c1) << (16 + 4 * p));
          ref4_lm[r] += lm4_val(c0) * static_cast<double>(__half2float(h_x[wi * 8 + 2 * p]));
          ref4_lm[r] += lm4_val(c1) * static_cast<double>(__half2float(h_x[wi * 8 + 2 * p + 1]));
          ref4_unif[r] += (static_cast<double>(c0) - 7.5) *
                          static_cast<double>(__half2float(h_x[wi * 8 + 2 * p]));
          ref4_unif[r] += (static_cast<double>(c1) - 7.5) *
                          static_cast<double>(__half2float(h_x[wi * 8 + 2 * p + 1]));
        }
        h_c4_lm[r * nwords4 + wi] = wl;
        h_c4_unif[r * nwords4 + wi] = wu;
      }
      ref4_lm[r] *= static_cast<double>(__half2float(h_rs[r]));
      ref4_unif[r] *= static_cast<double>(__half2float(h_rs_unif[r]));
    }
    {
      uint32_t *d_c4_lm, *d_c4_unif;
      HIP_CHECK(hipMalloc(&d_c4_lm, h_c4_lm.size() * 4));
      HIP_CHECK(hipMalloc(&d_c4_unif, h_c4_unif.size() * 4));
      HIP_CHECK(hipMemcpy(d_c4_lm, h_c4_lm.data(), h_c4_lm.size() * 4, hipMemcpyHostToDevice));
      HIP_CHECK(hipMemcpy(d_c4_unif, h_c4_unif.data(), h_c4_unif.size() * 4, hipMemcpyHostToDevice));
      gemv_v4_int4_lm_lds_kernel<8><<<((R + 1) / 2 + 7) / 8, 256>>>(d_c4_lm, d_rs, d_x, d_o, R, K, l4_01, l4_23, l4_45, l4_67);
      check_err("v4_i4_lm_lds", ref4_lm);
      float half_sum_x = 0.0f;
      for (int i = 0; i < K; ++i) half_sum_x += 0.5f * __half2float(h_x[i]);
      gemv_v4_int4_unif_kernel<8><<<((R + 1) / 2 + 7) / 8, 256>>>(d_c4_unif, d_rs_unif, d_x, d_o, R, K, half_sum_x);
      check_err("v4_i4_unif", ref4_unif);
      HIP_CHECK(hipFree(d_c4_lm));
      HIP_CHECK(hipFree(d_c4_unif));
    }

    // 1d. Mixed 2/3/4-bit (v4_mix_lm_lds)
    {
      std::vector<uint8_t> h_nb(R);
      std::vector<int32_t> h_off(R + 1, 0);
      std::vector<uint32_t> h_cmix;
      std::vector<double> refm(R, 0.0);
      for (int r = 0; r < R; ++r) {
        int m = r % 3;
        uint8_t nb = (m == 0) ? 2 : ((m == 1) ? 3 : 4);
        h_nb[r] = nb;
        h_off[r + 1] = h_off[r] + (K * nb) / 32;
        if (nb == 2) {
          for (int wi = 0; wi < K / 16; ++wi) {
            uint32_t w = 0;
            for (int j = 0; j < 16; ++j) {
              uint32_t c = (r * 9 + wi * 3 + j) & 3u;
              w |= (c << (2 * j));
              refm[r] += static_cast<double>(__half2float(__float2half_rn(lm2[c]))) *
                         static_cast<double>(__half2float(h_x[wi * 16 + j]));
            }
            h_cmix.push_back(w);
          }
        } else if (nb == 3) {
          for (int p = 0; p < ng * 3; ++p) h_cmix.push_back(h_c3_soa[r * ng * 3 + p]);
          refm[r] = ref3[r];
          continue;
        } else {
          for (int wi = 0; wi < nwords4; ++wi) h_cmix.push_back(h_c4_lm[r * nwords4 + wi]);
          refm[r] = ref4_lm[r];
          continue;
        }
        refm[r] *= static_cast<double>(__half2float(h_rs[r]));
      }
      uint32_t* d_cmix;
      int32_t* d_off;
      uint8_t* d_nb;
      HIP_CHECK(hipMalloc(&d_cmix, h_cmix.size() * 4));
      HIP_CHECK(hipMalloc(&d_off, h_off.size() * 4));
      HIP_CHECK(hipMalloc(&d_nb, h_nb.size()));
      HIP_CHECK(hipMemcpy(d_cmix, h_cmix.data(), h_cmix.size() * 4, hipMemcpyHostToDevice));
      HIP_CHECK(hipMemcpy(d_off, h_off.data(), h_off.size() * 4, hipMemcpyHostToDevice));
      HIP_CHECK(hipMemcpy(d_nb, h_nb.data(), h_nb.size(), hipMemcpyHostToDevice));
      gemv_v4_mix_lm_lds_kernel<8><<<(R + 7) / 8, 256>>>(
          d_cmix, d_off, d_rs, d_nb, d_x, d_o, R, K,
          l2_01, l2_23, l3_01, l3_23, l4_01, l4_23, l4_45, l4_67);
      check_err("v4_mix_lm_lds", refm);
      HIP_CHECK(hipFree(d_cmix));
      HIP_CHECK(hipFree(d_off));
      HIP_CHECK(hipFree(d_nb));
    }

    // 1e. v32_i4b32_r2 vs v32_i4b32 ref
    {
      const int nblk = K / 32;
      std::vector<uint8_t> h_p32(R * nblk * 2);
      for (size_t i = 0; i < h_p32.size(); ++i) h_p32[i] = static_cast<uint8_t>((i * 19 + 3) & 0xFFu);
      uint32_t* d_c4;
      uint8_t* d_p32;
      std::vector<__half> h_ref32(R);
      HIP_CHECK(hipMalloc(&d_c4, h_c4_lm.size() * 4));
      HIP_CHECK(hipMalloc(&d_p32, h_p32.size()));
      HIP_CHECK(hipMemcpy(d_c4, h_c4_lm.data(), h_c4_lm.size() * 4, hipMemcpyHostToDevice));
      HIP_CHECK(hipMemcpy(d_p32, h_p32.data(), h_p32.size(), hipMemcpyHostToDevice));
      gemv_v32_int4_b32_ref_kernel<8><<<(R + 7) / 8, 256>>>(d_c4, d_p32, d_rc32, d_x, d_o, R, K);
      HIP_CHECK(hipMemcpy(h_ref32.data(), d_o, R * 2, hipMemcpyDeviceToHost));
      std::vector<double> ref32(R);
      for (int r = 0; r < R; ++r) ref32[r] = __half2float(h_ref32[r]);
      gemv_v32_int4_b32_r2_kernel<8><<<((R + 1) / 2 + 7) / 8, 256>>>(d_c4, d_p32, d_rc32, d_x, d_o, R, K);
      check_err("v32_i4b32_r2", ref32);
      HIP_CHECK(hipFree(d_c4));
      HIP_CHECK(hipFree(d_p32));
    }

    HIP_CHECK(hipFree(d_x));
    HIP_CHECK(hipFree(d_rs));
    HIP_CHECK(hipFree(d_rs_unif));
    HIP_CHECK(hipFree(d_rc32));
    HIP_CHECK(hipFree(d_o));
  }

  auto bw = [](double bytes, double ms) { return (bytes / 1e9) / (ms / 1e3); };

  // Helper to build mixed 3.5 bpw metadata (~6% 2b, 44% 3b, 50% 4b)
  auto make_mix_meta = [](int R, int K, bool bucketed,
                          std::vector<int32_t>& h_off, std::vector<uint8_t>& h_nb) {
    h_off.assign(R + 1, 0);
    h_nb.assign(R, 3);
    int n2 = (R * 6) / 100, n3 = (R * 44) / 100;
    for (int r = 0; r < R; ++r) {
      uint8_t nb;
      if (bucketed) {
        nb = (r < n2) ? 2 : ((r < n2 + n3) ? 3 : 4);
      } else {
        int m = r % 100;
        nb = (m < 6) ? 2 : ((m < 50) ? 3 : 4);
      }
      h_nb[r] = nb;
      h_off[r + 1] = h_off[r] + (K * nb) / 32;
    }
  };

  struct Shape { int R, K; };

  // -------------------------------------------------------------------------
  // Section A: Cache-Hot Decode Sweep (1-slot)
  // -------------------------------------------------------------------------
  std::printf("\n=== Section A: Cache-Hot (1-slot) Decode Sweep ===\n");
  const Shape hot_shapes[] = {{4096, 4096}, {11008, 4096}, {4096, 11008}, {3584, 1024}, {1024, 3584}};
  for (const auto& s : hot_shapes) {
    const int R = s.R, K = s.K;
    uint32_t *d_c2, *d_c3, *d_c4, *d_cmix_rag, *d_cmix_bkt;
    int32_t *d_off_rag, *d_off_bkt;
    uint8_t *d_nb_rag, *d_nb_bkt, *d_p32;
    __half *d_x, *d_y, *d_rs, *d_rc32, *d_o;
    HIP_CHECK(hipMalloc(&d_x, K * 2));
    HIP_CHECK(hipMalloc(&d_y, K * 2));
    HIP_CHECK(hipMalloc(&d_rs, R * 2));
    HIP_CHECK(hipMalloc(&d_rc32, R * 6));
    HIP_CHECK(hipMalloc(&d_o, R * 2));
    HIP_CHECK(hipMalloc(&d_c2, static_cast<size_t>(R) * (K / 16) * 4));
    HIP_CHECK(hipMalloc(&d_c3, static_cast<size_t>(R) * (K / 32) * 12));
    HIP_CHECK(hipMalloc(&d_c4, static_cast<size_t>(R) * (K / 8) * 4));
    HIP_CHECK(hipMalloc(&d_p32, static_cast<size_t>(R) * (K / 32) * 2));
    HIP_CHECK(hipMemset(d_x, 0x3C, K * 2));
    HIP_CHECK(hipMemset(d_y, 0x3C, K * 2));
    HIP_CHECK(hipMemset(d_rs, 0x3C, R * 2));
    HIP_CHECK(hipMemset(d_rc32, 0x3C, R * 6));
    HIP_CHECK(hipMemset(d_c2, 0x5A, static_cast<size_t>(R) * (K / 16) * 4));
    HIP_CHECK(hipMemset(d_c3, 0x5A, static_cast<size_t>(R) * (K / 32) * 12));
    HIP_CHECK(hipMemset(d_c4, 0x5A, static_cast<size_t>(R) * (K / 8) * 4));
    HIP_CHECK(hipMemset(d_p32, 0x5A, static_cast<size_t>(R) * (K / 32) * 2));

    std::vector<int32_t> h_off_rag, h_off_bkt;
    std::vector<uint8_t> h_nb_rag, h_nb_bkt;
    make_mix_meta(R, K, false, h_off_rag, h_nb_rag);
    make_mix_meta(R, K, true, h_off_bkt, h_nb_bkt);
    HIP_CHECK(hipMalloc(&d_off_rag, (R + 1) * 4));
    HIP_CHECK(hipMalloc(&d_nb_rag, R));
    HIP_CHECK(hipMalloc(&d_cmix_rag, static_cast<size_t>(h_off_rag[R]) * 4));
    HIP_CHECK(hipMemcpy(d_off_rag, h_off_rag.data(), (R + 1) * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_nb_rag, h_nb_rag.data(), R, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(d_cmix_rag, 0x5A, static_cast<size_t>(h_off_rag[R]) * 4));

    HIP_CHECK(hipMalloc(&d_off_bkt, (R + 1) * 4));
    HIP_CHECK(hipMalloc(&d_nb_bkt, R));
    HIP_CHECK(hipMalloc(&d_cmix_bkt, static_cast<size_t>(h_off_bkt[R]) * 4));
    HIP_CHECK(hipMemcpy(d_off_bkt, h_off_bkt.data(), (R + 1) * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_nb_bkt, h_nb_bkt.data(), R, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(d_cmix_bkt, 0x5A, static_cast<size_t>(h_off_bkt[R]) * 4));

    const int blk1 = (R + 7) / 8;
    const int blk2 = ((R + 1) / 2 + 7) / 8;

    const double ms_fwht = time_ms(0, 20, 200, [&] {
      const int waves = K / 128;
      act_fwht128_wave32_kernel<<<(waves + 7) / 8, 256>>>(d_x, d_y, 1, K, 0);
    });
    const double ms_i2_lds = time_ms(0, 20, 200, [&] {
      gemv_v4_int2_lds_kernel<8><<<blk2, 256>>>(d_c2, d_rs, d_y, d_o, R, K, l2_01, l2_23);
    });
    const double ms_i3_soa = time_ms(0, 20, 200, [&] {
      gemv_v4_int3_soa_lds_kernel<8><<<blk2, 256>>>(d_c3, d_rs, d_y, d_o, R, K, l3_01, l3_23);
    });
    const double ms_i3_l64 = time_ms(0, 20, 200, [&] {
      gemv_v4_int3_soa_lut64_kernel<8><<<blk2, 256>>>(d_c3, d_rs, d_y, d_o, R, K, l3_01, l3_23);
    });
    const double ms_i4_lm = time_ms(0, 20, 200, [&] {
      gemv_v4_int4_lm_lds_kernel<8><<<blk2, 256>>>(d_c4, d_rs, d_y, d_o, R, K, l4_01, l4_23, l4_45, l4_67);
    });
    const double ms_i4_unif = time_ms(0, 20, 200, [&] {
      gemv_v4_int4_unif_kernel<8><<<blk2, 256>>>(d_c4, d_rs, d_y, d_o, R, K, 0.0f);
    });
    const double ms_mix_rag = time_ms(0, 20, 200, [&] {
      gemv_v4_mix_lm_lds_kernel<8><<<blk1, 256>>>(
          d_cmix_rag, d_off_rag, d_rs, d_nb_rag, d_y, d_o, R, K,
          l2_01, l2_23, l3_01, l3_23, l4_01, l4_23, l4_45, l4_67);
    });
    const double ms_mix_bkt = time_ms(0, 20, 200, [&] {
      gemv_v4_mix_lm_lds_kernel<8><<<blk1, 256>>>(
          d_cmix_bkt, d_off_bkt, d_rs, d_nb_bkt, d_y, d_o, R, K,
          l2_01, l2_23, l3_01, l3_23, l4_01, l4_23, l4_45, l4_67);
    });
    const double ms_mix_hyb = time_ms(0, 20, 200, [&] {
      gemv_v4_mix_hyb_kernel<8><<<blk1, 256>>>(
          d_cmix_bkt, d_off_bkt, d_rs, d_nb_bkt, d_y, d_o, R, K,
          l2_01, l2_23, l3_01, l3_23, 0.0f);
    });
    const double ms_v32 = time_ms(0, 20, 200, [&] {
      gemv_v32_int4_b32_ref_kernel<8><<<blk1, 256>>>(d_c4, d_p32, d_rc32, d_y, d_o, R, K);
    });
    const double ms_v32_r2 = time_ms(0, 20, 200, [&] {
      gemv_v32_int4_b32_r2_kernel<8><<<blk2, 256>>>(d_c4, d_p32, d_rc32, d_y, d_o, R, K);
    });

    const double b_i2 = static_cast<double>(R) * K * 0.25 + R * 2.0;
    const double b_i3 = static_cast<double>(R) * K * 0.375 + R * 2.0;
    const double b_i4 = static_cast<double>(R) * K * 0.50 + R * 2.0;
    const double b_mix_rag = static_cast<double>(h_off_rag[R]) * 4.0 + R * 7.0;
    const double b_mix_bkt = static_cast<double>(h_off_bkt[R]) * 4.0 + R * 7.0;
    const double b_v32 = static_cast<double>(R) * K * 0.5625 + R * 6.0;

    std::printf(
        "HOT %5dx%5d | fwht=%.1fus | i2_lds=%.1fus(%.0f) i3_soa=%.1fus(%.0f) i3_l64=%.1fus(%.0f) "
        "i4_lm=%.1fus(%.0f) i4_unif=%.1fus(%.0f) | mix_rag=%.1fus(%.0f) mix_bkt=%.1fus(%.0f) mix_hyb=%.1fus(%.0f) | "
        "v32=%.1fus(%.0f) v32_r2=%.1fus(%.0f)\n",
        R, K, ms_fwht * 1e3,
        ms_i2_lds * 1e3, bw(b_i2, ms_i2_lds),
        ms_i3_soa * 1e3, bw(b_i3, ms_i3_soa),
        ms_i3_l64 * 1e3, bw(b_i3, ms_i3_l64),
        ms_i4_lm * 1e3, bw(b_i4, ms_i4_lm),
        ms_i4_unif * 1e3, bw(b_i4, ms_i4_unif),
        ms_mix_rag * 1e3, bw(b_mix_rag, ms_mix_rag),
        ms_mix_bkt * 1e3, bw(b_mix_bkt, ms_mix_bkt),
        ms_mix_hyb * 1e3, bw(b_mix_bkt, ms_mix_hyb),
        ms_v32 * 1e3, bw(b_v32, ms_v32),
        ms_v32_r2 * 1e3, bw(b_v32, ms_v32_r2));

    HIP_CHECK(hipFree(d_x));
    HIP_CHECK(hipFree(d_y));
    HIP_CHECK(hipFree(d_rs));
    HIP_CHECK(hipFree(d_rc32));
    HIP_CHECK(hipFree(d_o));
    HIP_CHECK(hipFree(d_c2));
    HIP_CHECK(hipFree(d_c3));
    HIP_CHECK(hipFree(d_c4));
    HIP_CHECK(hipFree(d_p32));
    HIP_CHECK(hipFree(d_off_rag));
    HIP_CHECK(hipFree(d_nb_rag));
    HIP_CHECK(hipFree(d_cmix_rag));
    HIP_CHECK(hipFree(d_off_bkt));
    HIP_CHECK(hipFree(d_nb_bkt));
    HIP_CHECK(hipFree(d_cmix_bkt));
  }

  // -------------------------------------------------------------------------
  // Section B: Cold-HBM Ring Sweep (>= 256 MiB to bypass 128 MiB Infinity Cache)
  // -------------------------------------------------------------------------
  std::printf("\n=== Section B: Cold-HBM Ring (>= 256 MiB, bypasses 128 MiB Infinity Cache) ===\n");
  constexpr size_t kMinRingBytes = 256ull * 1024ull * 1024ull;
  const Shape cold_shapes[] = {{4096, 4096}, {11008, 4096}, {4096, 11008}};
  for (const auto& s : cold_shapes) {
    const int R = s.R, K = s.K;
    const int blk1 = (R + 7) / 8;
    const int blk2 = ((R + 1) / 2 + 7) / 8;
    __half *d_y, *d_o;
    HIP_CHECK(hipMalloc(&d_y, K * 2));
    HIP_CHECK(hipMalloc(&d_o, R * 2));
    HIP_CHECK(hipMemset(d_y, 0x3C, K * 2));

    auto ring_slots = [&](size_t slot_bytes) -> int {
      size_t n = (kMinRingBytes + slot_bytes - 1) / slot_bytes;
      return static_cast<int>(std::max<size_t>(2, n));
    };

    // INT2 ring
    double ms_i2_lds = 0; int ns_i2 = 0;
    {
      const size_t w_words = static_cast<size_t>(R) * (K / 16);
      ns_i2 = ring_slots(w_words * 4 + R * 2);
      uint32_t* d_c; __half* d_rs;
      HIP_CHECK(hipMalloc(&d_c, static_cast<size_t>(ns_i2) * w_words * 4));
      HIP_CHECK(hipMalloc(&d_rs, static_cast<size_t>(ns_i2) * R * 2));
      HIP_CHECK(hipMemset(d_c, 0x5A, static_cast<size_t>(ns_i2) * w_words * 4));
      HIP_CHECK(hipMemset(d_rs, 0x3C, static_cast<size_t>(ns_i2) * R * 2));
      ms_i2_lds = time_ms_idx(0, 16, 100, [&](int it) {
        int sl = it % ns_i2;
        gemv_v4_int2_lds_kernel<8><<<blk2, 256>>>(d_c + static_cast<size_t>(sl) * w_words,
                                                  d_rs + static_cast<size_t>(sl) * R,
                                                  d_y, d_o, R, K, l2_01, l2_23);
      });
      HIP_CHECK(hipFree(d_c)); HIP_CHECK(hipFree(d_rs));
    }

    // INT3 SoA ring
    double ms_i3_soa = 0; int ns_i3 = 0;
    {
      const size_t w_words = static_cast<size_t>(R) * (K / 32) * 3;
      ns_i3 = ring_slots(w_words * 4 + R * 2);
      uint32_t* d_c; __half* d_rs;
      HIP_CHECK(hipMalloc(&d_c, static_cast<size_t>(ns_i3) * w_words * 4));
      HIP_CHECK(hipMalloc(&d_rs, static_cast<size_t>(ns_i3) * R * 2));
      HIP_CHECK(hipMemset(d_c, 0x5A, static_cast<size_t>(ns_i3) * w_words * 4));
      HIP_CHECK(hipMemset(d_rs, 0x3C, static_cast<size_t>(ns_i3) * R * 2));
      ms_i3_soa = time_ms_idx(0, 16, 100, [&](int it) {
        int sl = it % ns_i3;
        gemv_v4_int3_soa_lds_kernel<8><<<blk2, 256>>>(d_c + static_cast<size_t>(sl) * w_words,
                                                      d_rs + static_cast<size_t>(sl) * R,
                                                      d_y, d_o, R, K, l3_01, l3_23);
      });
      HIP_CHECK(hipFree(d_c)); HIP_CHECK(hipFree(d_rs));
    }

    // INT4 LM LDS & INT4 Unif ring
    double ms_i4_lm = 0, ms_i4_unif = 0; int ns_i4 = 0;
    {
      const size_t w_words = static_cast<size_t>(R) * (K / 8);
      ns_i4 = ring_slots(w_words * 4 + R * 2);
      uint32_t* d_c; __half* d_rs;
      HIP_CHECK(hipMalloc(&d_c, static_cast<size_t>(ns_i4) * w_words * 4));
      HIP_CHECK(hipMalloc(&d_rs, static_cast<size_t>(ns_i4) * R * 2));
      HIP_CHECK(hipMemset(d_c, 0x5A, static_cast<size_t>(ns_i4) * w_words * 4));
      HIP_CHECK(hipMemset(d_rs, 0x3C, static_cast<size_t>(ns_i4) * R * 2));
      ms_i4_lm = time_ms_idx(0, 16, 100, [&](int it) {
        int sl = it % ns_i4;
        gemv_v4_int4_lm_lds_kernel<8><<<blk2, 256>>>(d_c + static_cast<size_t>(sl) * w_words,
                                                     d_rs + static_cast<size_t>(sl) * R,
                                                     d_y, d_o, R, K, l4_01, l4_23, l4_45, l4_67);
      });
      ms_i4_unif = time_ms_idx(0, 16, 100, [&](int it) {
        int sl = it % ns_i4;
        gemv_v4_int4_unif_kernel<8><<<blk2, 256>>>(d_c + static_cast<size_t>(sl) * w_words,
                                                   d_rs + static_cast<size_t>(sl) * R,
                                                   d_y, d_o, R, K, 0.0f);
      });
      HIP_CHECK(hipFree(d_c)); HIP_CHECK(hipFree(d_rs));
    }

    // Mixed 3.5 bpw bucketed ring
    double ms_mix_bkt = 0, ms_mix_hyb = 0, b_mix_bkt = 0; int ns_mix = 0;
    {
      std::vector<int32_t> h_off; std::vector<uint8_t> h_nb;
      make_mix_meta(R, K, true, h_off, h_nb);
      const size_t w_words = static_cast<size_t>(h_off[R]);
      b_mix_bkt = static_cast<double>(w_words) * 4.0 + R * 7.0;
      ns_mix = ring_slots(static_cast<size_t>(b_mix_bkt));
      uint32_t* d_c; int32_t* d_off; uint8_t* d_nb; __half* d_rs;
      HIP_CHECK(hipMalloc(&d_c, static_cast<size_t>(ns_mix) * w_words * 4));
      HIP_CHECK(hipMalloc(&d_off, (R + 1) * 4));
      HIP_CHECK(hipMalloc(&d_nb, R));
      HIP_CHECK(hipMalloc(&d_rs, static_cast<size_t>(ns_mix) * R * 2));
      HIP_CHECK(hipMemcpy(d_off, h_off.data(), (R + 1) * 4, hipMemcpyHostToDevice));
      HIP_CHECK(hipMemcpy(d_nb, h_nb.data(), R, hipMemcpyHostToDevice));
      HIP_CHECK(hipMemset(d_c, 0x5A, static_cast<size_t>(ns_mix) * w_words * 4));
      HIP_CHECK(hipMemset(d_rs, 0x3C, static_cast<size_t>(ns_mix) * R * 2));
      ms_mix_bkt = time_ms_idx(0, 16, 100, [&](int it) {
        int sl = it % ns_mix;
        gemv_v4_mix_lm_lds_kernel<8><<<blk1, 256>>>(
            d_c + static_cast<size_t>(sl) * w_words, d_off,
            d_rs + static_cast<size_t>(sl) * R, d_nb, d_y, d_o, R, K,
            l2_01, l2_23, l3_01, l3_23, l4_01, l4_23, l4_45, l4_67);
      });
      ms_mix_hyb = time_ms_idx(0, 16, 100, [&](int it) {
        int sl = it % ns_mix;
        gemv_v4_mix_hyb_kernel<8><<<blk1, 256>>>(
            d_c + static_cast<size_t>(sl) * w_words, d_off,
            d_rs + static_cast<size_t>(sl) * R, d_nb, d_y, d_o, R, K,
            l2_01, l2_23, l3_01, l3_23, 0.0f);
      });
      HIP_CHECK(hipFree(d_c)); HIP_CHECK(hipFree(d_off)); HIP_CHECK(hipFree(d_nb)); HIP_CHECK(hipFree(d_rs));
    }

    // v32 I4B32 (ref & r2) ring
    double ms_v32 = 0, ms_v32_r2 = 0; int ns_v32 = 0;
    {
      const size_t w_words = static_cast<size_t>(R) * (K / 8);
      const size_t p_bytes = static_cast<size_t>(R) * (K / 32) * 2;
      ns_v32 = ring_slots(w_words * 4 + p_bytes + R * 6);
      uint32_t* d_c; uint8_t* d_p; __half* d_rc;
      HIP_CHECK(hipMalloc(&d_c, static_cast<size_t>(ns_v32) * w_words * 4));
      HIP_CHECK(hipMalloc(&d_p, static_cast<size_t>(ns_v32) * p_bytes));
      HIP_CHECK(hipMalloc(&d_rc, static_cast<size_t>(ns_v32) * R * 6));
      HIP_CHECK(hipMemset(d_c, 0x5A, static_cast<size_t>(ns_v32) * w_words * 4));
      HIP_CHECK(hipMemset(d_p, 0x5A, static_cast<size_t>(ns_v32) * p_bytes));
      HIP_CHECK(hipMemset(d_rc, 0x3C, static_cast<size_t>(ns_v32) * R * 6));
      ms_v32 = time_ms_idx(0, 16, 100, [&](int it) {
        int sl = it % ns_v32;
        gemv_v32_int4_b32_ref_kernel<8><<<blk1, 256>>>(
            d_c + static_cast<size_t>(sl) * w_words,
            d_p + static_cast<size_t>(sl) * p_bytes,
            d_rc + static_cast<size_t>(sl) * (R * 3),
            d_y, d_o, R, K);
      });
      ms_v32_r2 = time_ms_idx(0, 16, 100, [&](int it) {
        int sl = it % ns_v32;
        gemv_v32_int4_b32_r2_kernel<8><<<blk2, 256>>>(
            d_c + static_cast<size_t>(sl) * w_words,
            d_p + static_cast<size_t>(sl) * p_bytes,
            d_rc + static_cast<size_t>(sl) * (R * 3),
            d_y, d_o, R, K);
      });
      HIP_CHECK(hipFree(d_c)); HIP_CHECK(hipFree(d_p)); HIP_CHECK(hipFree(d_rc));
    }

    const double b_i2 = static_cast<double>(R) * K * 0.25 + R * 2.0;
    const double b_i3 = static_cast<double>(R) * K * 0.375 + R * 2.0;
    const double b_i4 = static_cast<double>(R) * K * 0.50 + R * 2.0;
    const double b_v32 = static_cast<double>(R) * K * 0.5625 + R * 6.0;

    std::printf(
        "COLD %5dx%5d (slots i2=%d i3=%d i4=%d mix=%d v32=%d) | "
        "i2_lds=%.1fus(%.0f) i3_soa=%.1fus(%.0f) i4_lm=%.1fus(%.0f) i4_unif=%.1fus(%.0f) | "
        "mix_bkt=%.1fus(%.0f) mix_hyb=%.1fus(%.0f) | v32=%.1fus(%.0f) v32_r2=%.1fus(%.0f)\n",
        R, K, ns_i2, ns_i3, ns_i4, ns_mix, ns_v32,
        ms_i2_lds * 1e3, bw(b_i2, ms_i2_lds),
        ms_i3_soa * 1e3, bw(b_i3, ms_i3_soa),
        ms_i4_lm * 1e3, bw(b_i4, ms_i4_lm),
        ms_i4_unif * 1e3, bw(b_i4, ms_i4_unif),
        ms_mix_bkt * 1e3, bw(b_mix_bkt, ms_mix_bkt),
        ms_mix_hyb * 1e3, bw(b_mix_bkt, ms_mix_hyb),
        ms_v32 * 1e3, bw(b_v32, ms_v32),
        ms_v32_r2 * 1e3, bw(b_v32, ms_v32_r2));

    HIP_CHECK(hipFree(d_y));
    HIP_CHECK(hipFree(d_o));
  }
  return 0;
}
