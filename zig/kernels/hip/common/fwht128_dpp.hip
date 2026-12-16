#include "hix2_abi.h"
#include "hix2_fwht.h"

static constexpr int kWave = 32;
static constexpr int kXformWaves = 2;
static constexpr int kXformThreads = kXformWaves * kWave;

#define pw_sbit hix2_pw_sbit
#define xor_sign hix2_xor_sign
#define half_bits_to_float hix2_h_bits2f
#define fwht128_wave32 hix2_fwht128_wave32

extern "C" __global__ __launch_bounds__(kXformThreads)
void hix2_fwht128_f16(
    const uint16_t* __restrict__ x,
    uint16_t* __restrict__ y,
    uint32_t num_tiles,
    uint32_t col_off,
    uint32_t seed) {
    const uint32_t wave_idx =
        static_cast<uint32_t>(blockIdx.x) * kXformWaves +
        (static_cast<uint32_t>(threadIdx.x) / kWave);
    if (wave_idx >= num_tiles) {
        return;
    }

    const int lane = static_cast<int>(threadIdx.x) & (kWave - 1);
    const uint32_t base_col = (wave_idx * HIX2_TILE) + static_cast<uint32_t>(lane * 4);

    const uint2 raw = *reinterpret_cast<G_CPTR(uint2)>(reinterpret_cast<uint64_t>(x) + static_cast<uint64_t>(base_col) * 2u);
    const __half2 h01 = __builtin_bit_cast(__half2, raw.x);
    const __half2 h23 = __builtin_bit_cast(__half2, raw.y);

    const uint32_t g_col = col_off + base_col;
    const float v0 = xor_sign(__half2float(__low2half(h01)), pw_sbit(seed, g_col + 0u));
    const float v1 = xor_sign(__half2float(__high2half(h01)), pw_sbit(seed, g_col + 1u));
    const float v2 = xor_sign(__half2float(__low2half(h23)), pw_sbit(seed, g_col + 2u));
    const float v3 = xor_sign(__half2float(__high2half(h23)), pw_sbit(seed, g_col + 3u));

    float r0, r1, r2, r3;
    fwht128_wave32(v0, v1, v2, v3, lane, r0, r1, r2, r3);

    const __half2 o01 = __halves2half2(__float2half_rn(r0), __float2half_rn(r1));
    const __half2 o23 = __halves2half2(__float2half_rn(r2), __float2half_rn(r3));
    uint2 out;
    out.x = __builtin_bit_cast(uint32_t, o01);
    out.y = __builtin_bit_cast(uint32_t, o23);
    *reinterpret_cast<G_PTR(uint2)>(reinterpret_cast<uint64_t>(y) + static_cast<uint64_t>(base_col) * 2u) = out;
}

extern "C" __global__ __launch_bounds__(kXformThreads)
void hix2_fwht128_scale_f16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ inv_col_scale,
    uint16_t* __restrict__ y,
    uint32_t m_tokens,
    uint32_t k_local,
    uint32_t k_pad,
    uint32_t act_offset,
    uint32_t col_off,
    uint32_t seed) {
    const uint32_t wave_idx =
        static_cast<uint32_t>(blockIdx.x) * kXformWaves +
        (static_cast<uint32_t>(threadIdx.x) / kWave);
    const uint32_t tiles_per_tok = k_pad / HIX2_TILE;
    const uint32_t total_waves = m_tokens * tiles_per_tok;
    if (wave_idx >= total_waves) {
        return;
    }

    const uint32_t m = wave_idx / tiles_per_tok;
    const uint32_t t = wave_idx % tiles_per_tok;
    const int lane = static_cast<int>(threadIdx.x) & (kWave - 1);
    const uint32_t tile_col = t * HIX2_TILE + static_cast<uint32_t>(lane * 4);
    const uint64_t x_row_off = static_cast<uint64_t>(m) * k_local;
    const uint32_t act_end = act_offset + k_local;

    G_CPTR(uint16_t) x_g = reinterpret_cast<G_CPTR(uint16_t)>(reinterpret_cast<uint64_t>(x));
    G_CPTR(uint16_t) ics_g = reinterpret_cast<G_CPTR(uint16_t)>(reinterpret_cast<uint64_t>(inv_col_scale));
    float v[4];
    #pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
        const uint32_t c = tile_col + j;
        if (c >= act_offset && c < act_end) {
            float fv = half_bits_to_float(x_g[x_row_off + (c - act_offset)]);
            if (inv_col_scale != nullptr) {
                fv *= half_bits_to_float(ics_g[c]);
            }
            v[j] = xor_sign(fv, pw_sbit(seed, col_off + c));
        } else {
            v[j] = 0.0f;
        }
    }

    float r0, r1, r2, r3;
    fwht128_wave32(v[0], v[1], v[2], v[3], lane, r0, r1, r2, r3);

    const __half2 o01 = __halves2half2(__float2half_rn(r0), __float2half_rn(r1));
    const __half2 o23 = __halves2half2(__float2half_rn(r2), __float2half_rn(r3));
    uint2 out;
    out.x = __builtin_bit_cast(uint32_t, o01);
    out.y = __builtin_bit_cast(uint32_t, o23);
    *reinterpret_cast<G_PTR(uint2)>(reinterpret_cast<uint64_t>(y) + (static_cast<uint64_t>(m) * k_pad + tile_col) * 2u) = out;
}
