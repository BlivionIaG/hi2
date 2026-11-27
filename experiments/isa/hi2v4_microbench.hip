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

int main() {
  // Exact fp16 Lloyd-Max tables from hi2/transform.py:gauss_levels
  const float lm2[4] = {-1.510f, -0.4528f, 0.4528f, 1.510f};
  const float lm3_mag[4] = {0.2451f, 0.7559f, 1.344f, 2.152f};
  const float lm4_mag[8] = {0.1284f, 0.3882f, 0.6567f, 0.9424f, 1.256f, 1.618f, 2.068f, 2.732f};
  auto pack2h = [](float a, float b) -> uint32_t {
    return static_cast<uint32_t>(f32_to_f16_bits(a)) |
           (static_cast<uint32_t>(f32_to_f16_bits(b)) << 16);
  };
  const uint32_t l2_01 = pack2h(lm2[0], lm2[1]), l2_23 = pack2h(lm2[2], lm2[3]);
  const uint32_t l3_01 = pack2h(lm3_mag[0], lm3_mag[1]), l3_23 = pack2h(lm3_mag[2], lm3_mag[3]);
  const uint32_t l4_01 = pack2h(lm4_mag[0], lm4_mag[1]), l4_23 = pack2h(lm4_mag[2], lm4_mag[3]);
  const uint32_t l4_45 = pack2h(lm4_mag[4], lm4_mag[5]), l4_67 = pack2h(lm4_mag[6], lm4_mag[7]);

  // 1. CPU reference parity test on R=64, K=256
  {
    constexpr int R = 64, K = 256;
    std::vector<__half> h_x(K), h_rs(R), h_out(R);
    for (int i = 0; i < K; ++i) h_x[i] = __float2half_rn(0.1f * std::sin(i * 0.37f));
    for (int r = 0; r < R; ++r) h_rs[r] = __float2half_rn(0.05f + 0.01f * (r % 7));

    // Verify 2+1 split INT3
    const int ng = K / 32;
    std::vector<uint32_t> h_c3(R * ng * 3);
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
        h_c3[(r * ng + g) * 3 + 0] = w0;
        h_c3[(r * ng + g) * 3 + 1] = w1;
        h_c3[(r * ng + g) * 3 + 2] = ws;
      }
      ref3[r] *= static_cast<double>(__half2float(h_rs[r]));
    }
    uint32_t* d_c3;
    __half *d_x, *d_rs, *d_o;
    HIP_CHECK(hipMalloc(&d_c3, h_c3.size() * 4));
    HIP_CHECK(hipMalloc(&d_x, K * 2));
    HIP_CHECK(hipMalloc(&d_rs, R * 2));
    HIP_CHECK(hipMalloc(&d_o, R * 2));
    HIP_CHECK(hipMemcpy(d_c3, h_c3.data(), h_c3.size() * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_x, h_x.data(), K * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_rs, h_rs.data(), R * 2, hipMemcpyHostToDevice));
    gemv_v4_int3_sm_kernel<8><<<(R + 7) / 8, 256>>>(d_c3, d_rs, d_x, d_o, R, K, l3_01, l3_23);
    HIP_CHECK(hipMemcpy(h_out.data(), d_o, R * 2, hipMemcpyDeviceToHost));
    double max_err = 0.0;
    for (int r = 0; r < R; ++r) max_err = std::max(max_err, std::abs(__half2float(h_out[r]) - ref3[r]));
    std::printf("Parity INT3 2+1 max_abs_err=%.3e\n", max_err);
    HIP_CHECK(hipFree(d_c3));
    HIP_CHECK(hipFree(d_x));
    HIP_CHECK(hipFree(d_rs));
    HIP_CHECK(hipFree(d_o));
  }

  // 2. Decode shape sweep
  struct Shape { int R, K; };
  const Shape shapes[] = {{4096, 4096}, {11008, 4096}, {4096, 11008}, {3584, 1024}, {1024, 3584}};
  for (const auto& s : shapes) {
    const int R = s.R, K = s.K;
    uint32_t *d_c2, *d_c3, *d_c4, *d_cmix;
    int32_t* d_off;
    uint8_t *d_nb, *d_p32;
    __half *d_x, *d_y, *d_rs, *d_rc32, *d_o;
    HIP_CHECK(hipMalloc(&d_x, K * 2));
    HIP_CHECK(hipMalloc(&d_y, K * 2));
    HIP_CHECK(hipMalloc(&d_rs, R * 2));
    HIP_CHECK(hipMalloc(&d_rc32, R * 3 * 2));
    HIP_CHECK(hipMalloc(&d_o, R * 2));
    HIP_CHECK(hipMalloc(&d_c2, static_cast<size_t>(R) * (K / 16) * 4));
    HIP_CHECK(hipMalloc(&d_c3, static_cast<size_t>(R) * (K / 32) * 12));
    HIP_CHECK(hipMalloc(&d_c4, static_cast<size_t>(R) * (K / 8) * 4));
    HIP_CHECK(hipMalloc(&d_p32, static_cast<size_t>(R) * (K / 32) * 2));
    HIP_CHECK(hipMemset(d_x, 0, K * 2));
    HIP_CHECK(hipMemset(d_rs, 0, R * 2));
    HIP_CHECK(hipMemset(d_rc32, 0, R * 6));
    HIP_CHECK(hipMemset(d_c2, 0, static_cast<size_t>(R) * (K / 16) * 4));
    HIP_CHECK(hipMemset(d_c3, 0, static_cast<size_t>(R) * (K / 32) * 12));
    HIP_CHECK(hipMemset(d_c4, 0, static_cast<size_t>(R) * (K / 8) * 4));
    HIP_CHECK(hipMemset(d_p32, 0, static_cast<size_t>(R) * (K / 32) * 2));

    // Mixed 3.5 bpw synthetic metadata (~6% 2b, 44% 3b, 50% 4b)
    std::vector<int32_t> h_off(R + 1, 0);
    std::vector<uint8_t> h_nb(R, 3);
    for (int r = 0; r < R; ++r) {
      int m = r % 100;
      uint8_t nb = (m < 6) ? 2 : ((m < 50) ? 3 : 4);
      h_nb[r] = nb;
      h_off[r + 1] = h_off[r] + (K * nb) / 32;
    }
    HIP_CHECK(hipMalloc(&d_off, (R + 1) * 4));
    HIP_CHECK(hipMalloc(&d_nb, R));
    HIP_CHECK(hipMalloc(&d_cmix, static_cast<size_t>(h_off[R]) * 4));
    HIP_CHECK(hipMemcpy(d_off, h_off.data(), (R + 1) * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_nb, h_nb.data(), R, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(d_cmix, 0, static_cast<size_t>(h_off[R]) * 4));

    const double ms_fwht = time_ms(0, 20, 200, [&] {
      const int waves = K / 128;
      act_fwht128_wave32_kernel<<<(waves + 7) / 8, 256>>>(d_x, d_y, 1, K, 0);
    });
    const double ms_h16 = time_ms(0, 20, 200, [&] {
      const int g = K / 16;
      act_h16_ref_kernel<<<(g + 255) / 256, 256>>>(d_x, d_y, 1, K);
    });
    const int blk = (R + 7) / 8;
    const double ms_i2 = time_ms(0, 20, 200, [&] {
      gemv_v4_int2_kernel<8><<<blk, 256>>>(d_c2, d_rs, d_y, d_o, R, K, l2_01, l2_23);
    });
    const double ms_i3 = time_ms(0, 20, 200, [&] {
      gemv_v4_int3_sm_kernel<8><<<blk, 256>>>(d_c3, d_rs, d_y, d_o, R, K, l3_01, l3_23);
    });
    const double ms_i4 = time_ms(0, 20, 200, [&] {
      gemv_v4_int4_lm_kernel<8><<<blk, 256>>>(d_c4, d_rs, d_y, d_o, R, K, l4_01, l4_23, l4_45, l4_67);
    });
    const double ms_mix = time_ms(0, 20, 200, [&] {
      gemv_v4_mixed_kernel<8><<<blk, 256>>>(
          d_cmix, d_off, d_rs, d_nb, d_y, d_o, R, K,
          l2_01, l2_23, l3_01, l3_23, l4_01, l4_23, l4_45, l4_67);
    });
    const double ms_v32 = time_ms(0, 20, 200, [&] {
      gemv_v32_int4_b32_ref_kernel<8><<<blk, 256>>>(d_c4, d_p32, d_rc32, d_y, d_o, R, K);
    });

    auto bw = [](double bytes, double ms) { return (bytes / 1e9) / (ms / 1e3); };
    const double b_i2 = static_cast<double>(R) * K * 0.25 + R * 2.0;
    const double b_i3 = static_cast<double>(R) * K * 0.375 + R * 2.0;
    const double b_i4 = static_cast<double>(R) * K * 0.50 + R * 2.0;
    const double b_mix = static_cast<double>(h_off[R]) * 4.0 + R * 7.0;
    const double b_v32 = static_cast<double>(R) * K * 0.5625 + R * 6.0;
    std::printf(
        "Shape %5dx%5d | act fwht128=%.1fus h16=%.1fus | "
        "v4_i2=%.1fus(%.0fGB/s) v4_i3=%.1fus(%.0fGB/s) v4_i4=%.1fus(%.0fGB/s) "
        "v4_mix=%.1fus(%.0fGB/s) v32_i4b32=%.1fus(%.0fGB/s)\n",
        R, K, ms_fwht * 1e3, ms_h16 * 1e3,
        ms_i2 * 1e3, bw(b_i2, ms_i2),
        ms_i3 * 1e3, bw(b_i3, ms_i3),
        ms_i4 * 1e3, bw(b_i4, ms_i4),
        ms_mix * 1e3, bw(b_mix, ms_mix),
        ms_v32 * 1e3, bw(b_v32, ms_v32));

    HIP_CHECK(hipFree(d_x));
    HIP_CHECK(hipFree(d_y));
    HIP_CHECK(hipFree(d_rs));
    HIP_CHECK(hipFree(d_rc32));
    HIP_CHECK(hipFree(d_o));
    HIP_CHECK(hipFree(d_c2));
    HIP_CHECK(hipFree(d_c3));
    HIP_CHECK(hipFree(d_c4));
    HIP_CHECK(hipFree(d_p32));
    HIP_CHECK(hipFree(d_off));
    HIP_CHECK(hipFree(d_nb));
    HIP_CHECK(hipFree(d_cmix));
  }
  return 0;
}
