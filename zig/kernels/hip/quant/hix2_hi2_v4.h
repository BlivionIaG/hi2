#pragma once

#include "hix2_common.h"

__device__ __forceinline__ uint32_t hix2_decode_i3_pair(
    const uint32_t m2,
    const uint32_t s2,
    const uint32_t pos_lo,
    const uint32_t pos_hi,
    const uint32_t neg_lo,
    const uint32_t neg_hi) {
    const uint32_t m0 = m2 & 3u;
    const uint32_t m1 = (m2 >> 2) & 3u;
    const uint32_t m_sel = m0 | ((m0 + 4u) << 8) | (m1 << 16) | ((m1 + 4u) << 24);
    const uint32_t p = hix2_v_perm_u32(pos_hi, pos_lo, m_sel);
    const uint32_t n = hix2_v_perm_u32(neg_hi, neg_lo, m_sel);
    const uint32_t s_sel = 0x03020100u | ((s2 & 1u) * 0x0404u) |
                           ((s2 & 2u) << 17) | ((s2 & 2u) << 25);
    return hix2_v_perm_u32(n, p, s_sel);
}

__device__ __forceinline__ uint32_t hix2_decode_i3_pair_sym(
    const uint32_t m2,
    const uint32_t s2,
    const uint32_t pos_lo,
    const uint32_t pos_hi) {
    const uint32_t m0 = m2 & 3u;
    const uint32_t m1 = (m2 >> 2) & 3u;
    const uint32_t m_sel = m0 | ((m0 + 4u) << 8) | (m1 << 16) | ((m1 + 4u) << 24);
    const uint32_t p = hix2_v_perm_u32(pos_hi, pos_lo, m_sel);
    const uint32_t sign_xor = ((s2 & 1u) << 15) | ((s2 & 2u) << 30);
    return p ^ sign_xor;
}

__device__ __forceinline__ void hix2_decode8_i3(
    const uint32_t w,
    const uint32_t s16,
    const bool sym,
    const uint32_t pos_lo,
    const uint32_t pos_hi,
    const uint32_t neg_lo,
    const uint32_t neg_hi,
    uint32_t (&d)[8]) {
    if (sym) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            d[i] = hix2_decode_i3_pair_sym(w >> (4 * i), s16 >> (2 * i), pos_lo, pos_hi);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            d[i] = hix2_decode_i3_pair(w >> (4 * i), s16 >> (2 * i), pos_lo, pos_hi, neg_lo, neg_hi);
        }
    }
}

__device__ __forceinline__ float hix2_dot8_decoded(
    const uint32_t (&d)[8],
    const uint4 xa,
    const uint4 xb,
    float acc) {
    acc = hix2_dot2_u32(d[0], xa.x, acc);
    acc = hix2_dot2_u32(d[1], xa.y, acc);
    acc = hix2_dot2_u32(d[2], xa.z, acc);
    acc = hix2_dot2_u32(d[3], xa.w, acc);
    acc = hix2_dot2_u32(d[4], xb.x, acc);
    acc = hix2_dot2_u32(d[5], xb.y, acc);
    acc = hix2_dot2_u32(d[6], xb.z, acc);
    acc = hix2_dot2_u32(d[7], xb.w, acc);
    return acc;
}

__device__ __forceinline__ float hix2_dot8_i3_perm(
    const uint32_t w,
    const uint32_t s16,
    const uint4 xa,
    const uint4 xb,
    const uint32_t pos_lo,
    const uint32_t pos_hi,
    const uint32_t neg_lo,
    const uint32_t neg_hi,
    float acc) {
    acc = hix2_dot2_u32(hix2_decode_i3_pair(w, s16, pos_lo, pos_hi, neg_lo, neg_hi), xa.x, acc);
    acc = hix2_dot2_u32(hix2_decode_i3_pair(w >> 4, s16 >> 2, pos_lo, pos_hi, neg_lo, neg_hi), xa.y, acc);
    acc = hix2_dot2_u32(hix2_decode_i3_pair(w >> 8, s16 >> 4, pos_lo, pos_hi, neg_lo, neg_hi), xa.z, acc);
    acc = hix2_dot2_u32(hix2_decode_i3_pair(w >> 12, s16 >> 6, pos_lo, pos_hi, neg_lo, neg_hi), xa.w, acc);
    acc = hix2_dot2_u32(hix2_decode_i3_pair(w >> 16, s16 >> 8, pos_lo, pos_hi, neg_lo, neg_hi), xb.x, acc);
    acc = hix2_dot2_u32(hix2_decode_i3_pair(w >> 20, s16 >> 10, pos_lo, pos_hi, neg_lo, neg_hi), xb.y, acc);
    acc = hix2_dot2_u32(hix2_decode_i3_pair(w >> 24, s16 >> 12, pos_lo, pos_hi, neg_lo, neg_hi), xb.z, acc);
    acc = hix2_dot2_u32(hix2_decode_i3_pair(w >> 28, s16 >> 14, pos_lo, pos_hi, neg_lo, neg_hi), xb.w, acc);
    return acc;
}

__device__ __forceinline__ float hix2_dot8_i3_perm_sym(
    const uint32_t w,
    const uint32_t s16,
    const uint4 xa,
    const uint4 xb,
    const uint32_t pos_lo,
    const uint32_t pos_hi,
    float acc) {
    acc = hix2_dot2_u32(hix2_decode_i3_pair_sym(w, s16, pos_lo, pos_hi), xa.x, acc);
    acc = hix2_dot2_u32(hix2_decode_i3_pair_sym(w >> 4, s16 >> 2, pos_lo, pos_hi), xa.y, acc);
    acc = hix2_dot2_u32(hix2_decode_i3_pair_sym(w >> 8, s16 >> 4, pos_lo, pos_hi), xa.z, acc);
    acc = hix2_dot2_u32(hix2_decode_i3_pair_sym(w >> 12, s16 >> 6, pos_lo, pos_hi), xa.w, acc);
    acc = hix2_dot2_u32(hix2_decode_i3_pair_sym(w >> 16, s16 >> 8, pos_lo, pos_hi), xb.x, acc);
    acc = hix2_dot2_u32(hix2_decode_i3_pair_sym(w >> 20, s16 >> 10, pos_lo, pos_hi), xb.y, acc);
    acc = hix2_dot2_u32(hix2_decode_i3_pair_sym(w >> 24, s16 >> 12, pos_lo, pos_hi), xb.z, acc);
    acc = hix2_dot2_u32(hix2_decode_i3_pair_sym(w >> 28, s16 >> 14, pos_lo, pos_hi), xb.w, acc);
    return acc;
}

__device__ __forceinline__ bool hix2_hi2_v4_load_lut(
    uint32_t bx,
    uint32_t tiles3,
    uint32_t tiles4,
    uint32_t c3,
    uint32_t c4,
    uint32_t c2,
    uint32_t tid,
    G_CPTR(uint16_t) cb4,
    G_CPTR(uint16_t) cb2,
    uint32_t* lds_i4,
    uint2* lds_i2,
    uint32_t& global_bucket_r) {
    if (bx < tiles3) {
        const uint32_t r = bx * 64u + tid;
        if (r >= c3) return false;
        global_bucket_r = r;
        return true;
    }
    if (bx < tiles3 + tiles4) {
        #pragma unroll
        for (uint32_t t = tid; t < 256u; t += 64u) {
            const uint32_t c0 = cb4[t & 0xFu];
            const uint32_t c1 = cb4[t >> 4];
            lds_i4[t] = c0 | (c1 << 16);
        }
        __syncthreads();
        const uint32_t r = (bx - tiles3) * 64u + tid;
        if (r >= c4) return false;
        global_bucket_r = c3 + r;
        return true;
    }
    #pragma unroll
    for (uint32_t t = tid; t < 256u; t += 64u) {
        const uint32_t e0 = cb2[t & 3u];
        const uint32_t e1 = cb2[(t >> 2) & 3u];
        const uint32_t e2 = cb2[(t >> 4) & 3u];
        const uint32_t e3 = cb2[(t >> 6) & 3u];
        lds_i2[t] = make_uint2(e0 | (e1 << 16), e2 | (e3 << 16));
    }
    __syncthreads();
    const uint32_t r = (bx - tiles3 - tiles4) * 64u + tid;
    if (r >= c2) return false;
    global_bucket_r = c3 + c4 + r;
    return true;
}

__device__ __forceinline__ void hix2_hi2_v4_dot_rows(
    G_CPTR(uint4) x_base,
    const uint32_t (&in_rows)[4],
    uint32_t n_m,
    uint32_t bx,
    uint32_t tiles3,
    uint32_t tiles4,
    uint32_t c3,
    uint32_t c4,
    uint32_t c2,
    uint32_t k_pad,
    bool sym,
    uint32_t cb3_pos_lo,
    uint32_t cb3_pos_hi,
    uint32_t cb3_neg_lo,
    uint32_t cb3_neg_hi,
    G_CPTR(uint32_t) w_i3,
    G_CPTR(uint32_t) w_i4,
    G_CPTR(uint32_t) w_i2,
    G_CPTR(uint16_t) row_scale,
    G_CPTR(uint16_t) row_id,
    const uint32_t* lds_i4,
    const uint2* lds_i2,
    uint32_t global_bucket_r,
    G_PTR(uint16_t) out_base,
    uint32_t out_stride,
    const uint32_t (&out_rows)[4]) {
    const uint32_t c3_p = (c3 + 3u) & ~3u;
    const uint32_t c4_p = (c4 + 3u) & ~3u;
    const uint32_t c2_p = (c2 + 3u) & ~3u;
    const uint64_t k_v4 = static_cast<uint64_t>(k_pad >> 3);
    const uint64_t x_off0 = static_cast<uint64_t>(in_rows[0]) * k_v4;
    const uint64_t x_off1 = static_cast<uint64_t>(in_rows[1]) * k_v4;
    const uint64_t x_off2 = static_cast<uint64_t>(in_rows[2]) * k_v4;
    const uint64_t x_off3 = static_cast<uint64_t>(in_rows[3]) * k_v4;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    if (bx < tiles3) {
        const uint32_t r = global_bucket_r;
        const uint32_t ng = k_pad / 32u;
        G_CPTR(uint4) x0 = x_base + x_off0;
        if (n_m == 1u) {
            if (sym) {
                for (uint32_t g = 0u; g < ng; ++g) {
                    const uint32_t w0 = __builtin_nontemporal_load(w_i3 + static_cast<uint64_t>(g * 3u + 0u) * c3_p + r);
                    const uint32_t w1 = __builtin_nontemporal_load(w_i3 + static_cast<uint64_t>(g * 3u + 1u) * c3_p + r);
                    const uint32_t s32 = __builtin_nontemporal_load(w_i3 + static_cast<uint64_t>(g * 3u + 2u) * c3_p + r);
                    acc0 = hix2_dot8_i3_perm_sym(w0, s32, x0[g * 4u + 0u], x0[g * 4u + 1u], cb3_pos_lo, cb3_pos_hi, acc0);
                    acc0 = hix2_dot8_i3_perm_sym(w1, s32 >> 16, x0[g * 4u + 2u], x0[g * 4u + 3u], cb3_pos_lo, cb3_pos_hi, acc0);
                }
            } else {
                for (uint32_t g = 0u; g < ng; ++g) {
                    const uint32_t w0 = __builtin_nontemporal_load(w_i3 + static_cast<uint64_t>(g * 3u + 0u) * c3_p + r);
                    const uint32_t w1 = __builtin_nontemporal_load(w_i3 + static_cast<uint64_t>(g * 3u + 1u) * c3_p + r);
                    const uint32_t s32 = __builtin_nontemporal_load(w_i3 + static_cast<uint64_t>(g * 3u + 2u) * c3_p + r);
                    acc0 = hix2_dot8_i3_perm(w0, s32, x0[g * 4u + 0u], x0[g * 4u + 1u], cb3_pos_lo, cb3_pos_hi, cb3_neg_lo, cb3_neg_hi, acc0);
                    acc0 = hix2_dot8_i3_perm(w1, s32 >> 16, x0[g * 4u + 2u], x0[g * 4u + 3u], cb3_pos_lo, cb3_pos_hi, cb3_neg_lo, cb3_neg_hi, acc0);
                }
            }
        } else {
            G_CPTR(uint4) x1 = x_base + x_off1;
            G_CPTR(uint4) x2 = x_base + x_off2;
            G_CPTR(uint4) x3 = x_base + x_off3;
            for (uint32_t g = 0u; g < ng; ++g) {
                const uint32_t w0 = __builtin_nontemporal_load(w_i3 + static_cast<uint64_t>(g * 3u + 0u) * c3_p + r);
                const uint32_t w1 = __builtin_nontemporal_load(w_i3 + static_cast<uint64_t>(g * 3u + 1u) * c3_p + r);
                const uint32_t s32 = __builtin_nontemporal_load(w_i3 + static_cast<uint64_t>(g * 3u + 2u) * c3_p + r);
                uint32_t d[8];
                hix2_decode8_i3(w0, s32, sym, cb3_pos_lo, cb3_pos_hi, cb3_neg_lo, cb3_neg_hi, d);
                acc0 = hix2_dot8_decoded(d, x0[g * 4u + 0u], x0[g * 4u + 1u], acc0);
                acc1 = hix2_dot8_decoded(d, x1[g * 4u + 0u], x1[g * 4u + 1u], acc1);
                if (n_m > 2u) acc2 = hix2_dot8_decoded(d, x2[g * 4u + 0u], x2[g * 4u + 1u], acc2);
                if (n_m > 3u) acc3 = hix2_dot8_decoded(d, x3[g * 4u + 0u], x3[g * 4u + 1u], acc3);
                hix2_decode8_i3(w1, s32 >> 16, sym, cb3_pos_lo, cb3_pos_hi, cb3_neg_lo, cb3_neg_hi, d);
                acc0 = hix2_dot8_decoded(d, x0[g * 4u + 2u], x0[g * 4u + 3u], acc0);
                acc1 = hix2_dot8_decoded(d, x1[g * 4u + 2u], x1[g * 4u + 3u], acc1);
                if (n_m > 2u) acc2 = hix2_dot8_decoded(d, x2[g * 4u + 2u], x2[g * 4u + 3u], acc2);
                if (n_m > 3u) acc3 = hix2_dot8_decoded(d, x3[g * 4u + 2u], x3[g * 4u + 3u], acc3);
            }
        }
    } else if (bx < tiles3 + tiles4) {
        const uint32_t r = global_bucket_r - c3;
        const uint32_t nw = k_pad / 8u;
        G_CPTR(uint4) x0 = x_base + x_off0;
        G_CPTR(uint4) x1 = x_base + x_off1;
        G_CPTR(uint4) x2 = x_base + x_off2;
        G_CPTR(uint4) x3 = x_base + x_off3;
        for (uint32_t wi = 0u; wi < nw; ++wi) {
            const uint32_t w = __builtin_nontemporal_load(w_i4 + static_cast<uint64_t>(wi) * c4_p + r);
            const uint32_t d0 = lds_i4[w & 0xFFu];
            const uint32_t d1 = lds_i4[(w >> 8) & 0xFFu];
            const uint32_t d2 = lds_i4[(w >> 16) & 0xFFu];
            const uint32_t d3 = lds_i4[w >> 24];
            auto dot4_row = [&](G_CPTR(uint4) xv, float a) -> float {
                const uint4 x = xv[wi];
                a = hix2_dot2_u32(d0, x.x, a);
                a = hix2_dot2_u32(d1, x.y, a);
                a = hix2_dot2_u32(d2, x.z, a);
                a = hix2_dot2_u32(d3, x.w, a);
                return a;
            };
            acc0 = dot4_row(x0, acc0);
            if (n_m > 1u) acc1 = dot4_row(x1, acc1);
            if (n_m > 2u) acc2 = dot4_row(x2, acc2);
            if (n_m > 3u) acc3 = dot4_row(x3, acc3);
        }
    } else {
        const uint32_t r = global_bucket_r - (c3 + c4);
        const uint32_t nw = k_pad / 16u;
        G_CPTR(uint4) x0 = x_base + x_off0;
        G_CPTR(uint4) x1 = x_base + x_off1;
        G_CPTR(uint4) x2 = x_base + x_off2;
        G_CPTR(uint4) x3 = x_base + x_off3;
        for (uint32_t wi = 0u; wi < nw; ++wi) {
            const uint32_t w = __builtin_nontemporal_load(w_i2 + static_cast<uint64_t>(wi) * c2_p + r);
            const uint2 d0 = lds_i2[w & 0xFFu];
            const uint2 d1 = lds_i2[(w >> 8) & 0xFFu];
            const uint2 d2 = lds_i2[(w >> 16) & 0xFFu];
            const uint2 d3 = lds_i2[w >> 24];
            auto dot2_row = [&](G_CPTR(uint4) xv, float a) -> float {
                const uint4 lo = xv[wi * 2u + 0u];
                const uint4 hi = xv[wi * 2u + 1u];
                a = hix2_dot2_u32(d0.x, lo.x, a); a = hix2_dot2_u32(d0.y, lo.y, a);
                a = hix2_dot2_u32(d1.x, lo.z, a); a = hix2_dot2_u32(d1.y, lo.w, a);
                a = hix2_dot2_u32(d2.x, hi.x, a); a = hix2_dot2_u32(d2.y, hi.y, a);
                a = hix2_dot2_u32(d3.x, hi.z, a); a = hix2_dot2_u32(d3.y, hi.w, a);
                return a;
            };
            acc0 = dot2_row(x0, acc0);
            if (n_m > 1u) acc1 = dot2_row(x1, acc1);
            if (n_m > 2u) acc2 = dot2_row(x2, acc2);
            if (n_m > 3u) acc3 = dot2_row(x3, acc3);
        }
    }

    const float sc = hix2_h_bits2f(row_scale[global_bucket_r]);
    const uint32_t dst_row = static_cast<uint32_t>(row_id[global_bucket_r]);
    out_base[static_cast<uint64_t>(out_rows[0]) * out_stride + dst_row] = hix2_f2h_bits(acc0 * sc);
    if (n_m > 1u) out_base[static_cast<uint64_t>(out_rows[1]) * out_stride + dst_row] = hix2_f2h_bits(acc1 * sc);
    if (n_m > 2u) out_base[static_cast<uint64_t>(out_rows[2]) * out_stride + dst_row] = hix2_f2h_bits(acc2 * sc);
    if (n_m > 3u) out_base[static_cast<uint64_t>(out_rows[3]) * out_stride + dst_row] = hix2_f2h_bits(acc3 * sc);
}
