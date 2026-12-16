#include "hix2_abi.h"
#include "hix2_hi2_v4.h"

static constexpr int kDecodeThreads = 64;

#define as_v2h hix2_as_v2h
#define half_bits_to_float hix2_h_bits2f
#define float_to_half_bits hix2_f2h_bits
#define dot8_i3_perm hix2_dot8_i3_perm
#define dot8_i3_perm_sym hix2_dot8_i3_perm_sym
#define decode8_i3 hix2_decode8_i3
#define dot8_decoded hix2_dot8_decoded

extern "C" __global__ __launch_bounds__(kDecodeThreads)
void hix2_hi2_gemv_f16(
    const uint16_t* __restrict__ x_rot,
    const uint32_t* __restrict__ w_i3,
    const uint32_t* __restrict__ w_i4,
    const uint32_t* __restrict__ w_i2,
    const uint16_t* __restrict__ row_scale,
    const uint16_t* __restrict__ row_id,
    const uint16_t* __restrict__ cb2,
    const uint16_t* __restrict__ cb4,
    uint16_t* __restrict__ out,
    uint32_t cb3_pos_lo,
    uint32_t cb3_pos_hi,
    uint32_t cb3_neg_lo,
    uint32_t cb3_neg_hi,
    uint32_t m_tokens,
    uint32_t r_total,
    uint32_t c3,
    uint32_t c4,
    uint32_t c2,
    uint32_t k_pad) {
    __shared__ union {
        uint32_t i4[256];
        uint2 i2[256];
    } lds;

    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * 4u;
    if (m_base >= m_tokens) {
        return;
    }
    const uint32_t rem_m = m_tokens - m_base;
    const uint32_t n_m = rem_m < 4u ? rem_m : 4u;
    const bool sym = (cb3_neg_lo == cb3_pos_lo) && (cb3_neg_hi == (cb3_pos_hi ^ 0x80808080u));

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t bx = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tiles3 = (c3 + 63u) / 64u;
    const uint32_t tiles4 = (c4 + 63u) / 64u;

    uint32_t global_bucket_r = 0u;
    if (!hix2_hi2_v4_load_lut(
            bx, tiles3, tiles4, c3, c4, c2, tid,
            reinterpret_cast<G_CPTR(uint16_t)>(reinterpret_cast<uint64_t>(cb4)),
            reinterpret_cast<G_CPTR(uint16_t)>(reinterpret_cast<uint64_t>(cb2)),
            lds.i4, lds.i2, global_bucket_r)) {
        return;
    }

    G_CPTR(uint4) xr4 = reinterpret_cast<G_CPTR(uint4)>(reinterpret_cast<uint64_t>(x_rot));
    const uint32_t in_rows[4] = {
        m_base + 0u,
        m_base + (n_m > 1u ? 1u : 0u),
        m_base + (n_m > 2u ? 2u : 0u),
        m_base + (n_m > 3u ? 3u : 0u),
    };
    const uint32_t out_rows[4] = {m_base + 0u, m_base + 1u, m_base + 2u, m_base + 3u};
    hix2_hi2_v4_dot_rows(
        xr4, in_rows, n_m, bx, tiles3, tiles4, c3, c4, c2, k_pad,
        sym, cb3_pos_lo, cb3_pos_hi, cb3_neg_lo, cb3_neg_hi,
        reinterpret_cast<G_CPTR(uint32_t)>(reinterpret_cast<uint64_t>(w_i3)),
        reinterpret_cast<G_CPTR(uint32_t)>(reinterpret_cast<uint64_t>(w_i4)),
        reinterpret_cast<G_CPTR(uint32_t)>(reinterpret_cast<uint64_t>(w_i2)),
        reinterpret_cast<G_CPTR(uint16_t)>(reinterpret_cast<uint64_t>(row_scale)),
        reinterpret_cast<G_CPTR(uint16_t)>(reinterpret_cast<uint64_t>(row_id)),
        lds.i4, lds.i2, global_bucket_r,
        reinterpret_cast<G_PTR(uint16_t)>(reinterpret_cast<uint64_t>(out)),
        r_total, out_rows);
}
