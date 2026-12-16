#pragma once

#include "hix2_abi.h"
#include "hix2_common.h"

// ---------------------------------------------------------------------------
// HI2 v6.0 / v6.1 Shared Device Decoders & Tile Primitives (Zero Duplication)
// ---------------------------------------------------------------------------

struct Hix2V6CodeMeta {
    int n_words;
    int ks_c;
    int f_bits;
    int fam;
    int delta;
    int cb_idx;
};

// Packed as: n_words[7:0] | ks_c[11:8] | f_bits[14:12] | fam[17:15] | delta[22:18] | cb_idx[24:23]
#define HIX2_V6_META(nw, ks, fb, fam, dl, cbi) \
    (static_cast<uint32_t>(nw) | (static_cast<uint32_t>(ks) << 8) | \
     (static_cast<uint32_t>(fb) << 12) | (static_cast<uint32_t>(fam) << 15) | \
     (static_cast<uint32_t>(dl) << 18) | (static_cast<uint32_t>(cbi) << 23))

static __constant__ const uint32_t kHix2V6CodeMetaPacked[33] = {
    HIX2_V6_META(12, 6, 0, 0, 0, 0),
    HIX2_V6_META(16, 8, 0, 0, 0, 0),
    HIX2_V6_META(20, 10, 0, 0, 0, 0),
    HIX2_V6_META(20, 6, 1, 0, 4, 0),
    HIX2_V6_META(20, 6, 1, 0, 6, 0),
    HIX2_V6_META(22, 7, 1, 0, 4, 0),
    HIX2_V6_META(24, 8, 1, 0, 3, 0),
    HIX2_V6_META(24, 8, 1, 0, 6, 0),
    HIX2_V6_META(24, 12, 0, 0, 0, 0),
    HIX2_V6_META(32, 8, 2, 0, 2, 0),
    HIX2_V6_META(34, 9, 2, 0, 2, 0),
    HIX2_V6_META(28, 6, 2, 1, 3, 0),
    HIX2_V6_META(28, 6, 2, 1, 4, 0),
    HIX2_V6_META(32, 8, 2, 2, 4, 0),
    HIX2_V6_META(16, 8, 0, 3, 0, 0),
    HIX2_V6_META(22, 7, 1, 3, 16, 0),
    HIX2_V6_META(24, 8, 1, 3, 20, 0),
    HIX2_V6_META(26, 9, 1, 3, 16, 0),
    HIX2_V6_META(30, 7, 2, 3, 10, 0),
    HIX2_V6_META(24, 8, 1, 4, 20, 0),
    HIX2_V6_META(26, 9, 1, 4, 16, 0),
    HIX2_V6_META(34, 9, 2, 4, 10, 0),
    HIX2_V6_META(48, 0, 0, 5, 0, 0),
    HIX2_V6_META(64, 0, 0, 6, 0, 0),
    HIX2_V6_META(40, 8, 3, 3, 6, 0),
    HIX2_V6_META(40, 8, 3, 4, 8, 0),
    HIX2_V6_META(42, 9, 3, 3, 6, 1),
    HIX2_V6_META(42, 9, 3, 4, 8, 0),
    HIX2_V6_META(48, 8, 4, 3, 3, 0),
    HIX2_V6_META(48, 8, 4, 4, 4, 0),
    HIX2_V6_META(56, 8, 5, 3, 2, 2),
    HIX2_V6_META(56, 8, 5, 4, 2, 0),
    HIX2_V6_META(56, 0, 0, 7, 0, 0),
};
#undef HIX2_V6_META

__device__ __forceinline__ Hix2V6CodeMeta hix2_v6_code_meta(int cid) {
    const uint32_t p = (cid >= 0 && cid < 33) ? kHix2V6CodeMetaPacked[cid] : 0x00030040u;
    return {
        static_cast<int>(p & 0xFFu),
        static_cast<int>((p >> 8) & 0xFu),
        static_cast<int>((p >> 12) & 0x7u),
        static_cast<int>((p >> 15) & 0x7u),
        static_cast<int>((p >> 18) & 0x1Fu),
        static_cast<int>((p >> 23) & 0x3u),
    };
}

static __constant__ const uint32_t kHix2V6U24K0[4] = {0x9C08B7u, 0x21C301u, 0xBE79B1u, 0x93FDEDu};
static __constant__ const uint32_t kHix2V6U24K1[4] = {0xA3BAE7u, 0x541CA5u, 0x64AA37u, 0xB0A0D3u};

static __constant__ const uint32_t kHix2V6P3Lut[12] = {
    0x3D362C1Au, 0x66544A43u, 0x3F3B352Bu, 0x554B4541u, // 100: A0, A1, B0, B1
    0x3C342710u, 0x70594C44u, 0x3F3A3226u, 0x5A4E4641u, // 125: A0, A1, B0, B1
    0x3C312207u, 0x795E4F44u, 0x3E383020u, 0x60504842u, // 150: A0, A1, B0, B1
};

// cid=18 SWAR LUT bytes: P3A+49, P3B+49 => (va + vb + fw*20) = val + 128 in [39..217]
static __constant__ const uint32_t kHix2V6Cid18Lut[4] = {
    0x2E271D0Bu, // A_W0
    0x57453B34u, // A_W1
    0x302C261Cu, // B_W0
    0x463C3632u, // B_W1
};

// cid=20 SWAR LUT bytes: Cb4A+64, Cb4B+48 => (va + vb + (fw<<5)) = val + 128 in [32..224]
static __constant__ const uint32_t kHix2V6Cid20Lut[8] = {
    0x2922180Au, // A_Lo0
    0x3E39342Fu, // A_Lo1
    0x514C4742u, // A_Hi0
    0x76685E57u, // A_Hi1
    0x26221E16u, // B_Lo0
    0x2F2D2B29u, // B_Lo1
    0x37353331u, // B_Hi0
    0x4A423E3Au, // B_Hi1
};

__device__ __forceinline__ uint32_t hix2_v6_umul24(uint32_t x, uint32_t k) {
    return (x & 0xFFFFFFu) * (k & 0xFFFFFFu);
}

__device__ __forceinline__ int32_t hix2_v6_sdot4(uint32_t w, uint32_t x, int32_t acc) {
    return sdot4_i8(static_cast<int32_t>(w), static_cast<int32_t>(x), acc);
}

__device__ __forceinline__ int hix2_v6_clamp_i8(int v) {
    return (v < -127) ? -127 : ((v > 127) ? 127 : v);
}

__device__ __forceinline__ uint32_t hix2_v6_decode_cid9_k(uint32_t x_win, uint32_t fw4, uint32_t k) {
    const uint32_t a = hix2_v6_umul24(x_win, k);
    const uint32_t hi = (a >> 4) & 0x0F0F0F0Fu;
    const uint32_t lo = a & 0x0F0F0F0Fu;
    return ((hi + fw4 + 0x7A7A7A7Au) - lo) ^ 0x80808080u;
}

template <int PHASE>
__device__ __forceinline__ uint32_t hix2_v6_decode_cid9_step(uint32_t x_win, uint32_t fw) {
    uint32_t fw4;
    if constexpr (PHASE == 0) {
        fw4 = (fw << 2) & 0x0C0C0C0Cu;
    } else if constexpr (PHASE == 1) {
        fw4 = fw & 0x0C0C0C0Cu;
    } else if constexpr (PHASE == 2) {
        fw4 = (fw >> 2) & 0x0C0C0C0Cu;
    } else {
        fw4 = (fw >> 4) & 0x0C0C0C0Cu;
    }
    return hix2_v6_decode_cid9_k(x_win, fw4, kHix2V6U24K0[PHASE]);
}

#if defined(HIX2_V6_GENERIC_LANE_NOUNROLL)
__device__ __forceinline__ uint32_t hix2_v6_vz_from_v(uint32_t v) {
    uint32_t z;
    asm("v_and_b32 %0, 0, %1" : "=v"(z) : "v"(v));
    return z;
}
#else
__device__ __forceinline__ uint32_t hix2_v6_vz_from_v(uint32_t) {
    return 0u;
}
#endif

__device__ __forceinline__ uint32_t hix2_v6_decode_cid18_k_luts_fw4(
    uint32_t x_win, uint32_t fw4, uint32_t k, uint32_t a1, uint32_t b1) {
    const uint32_t a = hix2_v6_umul24(x_win, k);
    const uint32_t ia = (a >> 5) & 0x07070707u;
    const uint32_t ib = (a >> 1) & 0x07070707u;
    const uint32_t va = hix2_v_perm_u32(a1, kHix2V6Cid18Lut[0], ia);
    const uint32_t vb = hix2_v_perm_u32(b1, kHix2V6Cid18Lut[2], ib);
    uint32_t fw20 = 0u;
    asm("v_lshl_add_u32 %0, %1, 2, %1" : "=v"(fw20) : "v"(fw4));
    return ((fw20 + va) + vb) ^ 0x80808080u;
}

__device__ __forceinline__ uint32_t hix2_v6_decode_cid18_k_luts(
    uint32_t x_win, uint32_t fw, uint32_t k, uint32_t a1, uint32_t b1) {
    return hix2_v6_decode_cid18_k_luts_fw4(x_win, fw << 2, k, a1, b1);
}

__device__ __forceinline__ uint32_t hix2_v6_decode_cid18_k(uint32_t x_win, uint32_t fw, uint32_t k) {
    return hix2_v6_decode_cid18_k_luts(x_win, fw, k, kHix2V6Cid18Lut[1], kHix2V6Cid18Lut[3]);
}

template <int PHASE>
__device__ __forceinline__ uint32_t hix2_v6_decode_cid18_step(uint32_t x_win, uint32_t fw) {
    return hix2_v6_decode_cid18_k(x_win, fw, kHix2V6U24K0[PHASE]);
}

__device__ __forceinline__ void hix2_v6_decode_p4sum_luts_raw(
    uint32_t x_win,
    uint32_t k,
    uint32_t l1,
    uint32_t l3,
    uint32_t l5,
    uint32_t l7,
    uint32_t& va_out,
    uint32_t& vb_out) {
    const uint32_t a = hix2_v6_umul24(x_win, k);
    const uint32_t ia = (a >> 4) & 0x07070707u;
    const uint32_t ib = a & 0x07070707u;
    const uint32_t va_lo = hix2_v_perm_u32(l1, kHix2V6Cid20Lut[0], ia);
    const uint32_t va_hi = hix2_v_perm_u32(l3, kHix2V6Cid20Lut[2], ia);
    const uint32_t msa = a & 0x80808080u;
    const uint32_t ma = msa - (msa >> 7);
    asm("v_bfi_b32 %0, %1, %2, %3" : "=v"(va_out) : "v"(ma), "v"(va_hi), "v"(va_lo));
    const uint32_t vb_lo = hix2_v_perm_u32(l5, kHix2V6Cid20Lut[4], ib);
    const uint32_t vb_hi = hix2_v_perm_u32(l7, kHix2V6Cid20Lut[6], ib);
    const uint32_t msb = (a << 4) & 0x80808080u;
    const uint32_t mb = msb - (msb >> 7);
    asm("v_bfi_b32 %0, %1, %2, %3" : "=v"(vb_out) : "v"(mb), "v"(vb_hi), "v"(vb_lo));
}

__device__ __forceinline__ uint32_t hix2_v6_decode_cid20_k_luts_fw5(
    uint32_t x_win,
    uint32_t fw5,
    uint32_t k,
    uint32_t l1,
    uint32_t l3,
    uint32_t l5,
    uint32_t l7) {
    uint32_t va = 0u, vb = 0u;
    hix2_v6_decode_p4sum_luts_raw(x_win, k, l1, l3, l5, l7, va, vb);
    return (va + vb + fw5) ^ 0x80808080u;
}

__device__ __forceinline__ uint32_t hix2_v6_decode_cid20_k_luts(
    uint32_t x_win,
    uint32_t fw,
    uint32_t k,
    uint32_t l1,
    uint32_t l3,
    uint32_t l5,
    uint32_t l7) {
    return hix2_v6_decode_cid20_k_luts_fw5(x_win, fw << 5, k, l1, l3, l5, l7);
}

__device__ __forceinline__ uint32_t hix2_v6_decode_p4sum_f3_k_luts(
    uint32_t x_win,
    uint32_t fw,
    uint32_t k,
    uint32_t l1,
    uint32_t l3,
    uint32_t l5,
    uint32_t l7) {
    uint32_t va = 0u, vb = 0u;
    hix2_v6_decode_p4sum_luts_raw(x_win, k, l1, l3, l5, l7, va, vb);
    return ((va + vb + (fw << 3)) - 0x10101010u) ^ 0x80808080u;
}

__device__ __forceinline__ uint32_t hix2_v6_decode_cid20_k(uint32_t x_win, uint32_t fw, uint32_t k) {
    return hix2_v6_decode_cid20_k_luts(
        x_win, fw, k,
        kHix2V6Cid20Lut[1], kHix2V6Cid20Lut[3], kHix2V6Cid20Lut[5], kHix2V6Cid20Lut[7]);
}

template <int PHASE>
__device__ __forceinline__ uint32_t hix2_v6_decode_cid20_step(uint32_t x_win, uint32_t fw) {
    return hix2_v6_decode_cid20_k(x_win, fw, kHix2V6U24K0[PHASE]);
}

__device__ __forceinline__ uint32_t hix2_v6_decode_u24_step_generic(
    const Hix2V6CodeMeta& meta,
    uint32_t x_win,
    uint32_t fw,
    int phase,
    bool has_cb3,
    uint32_t cb3_a0,
    uint32_t cb3_a1,
    uint32_t cb3_b0,
    uint32_t cb3_b1) {
    const uint32_t a = hix2_v6_umul24(x_win, kHix2V6U24K0[phase]);
    if (meta.fam == 0) {
        const uint32_t vz = hix2_v6_vz_from_v(x_win);
        const uint32_t d_v = static_cast<uint32_t>(meta.delta) ^ vz;
        const uint32_t fb_v = static_cast<uint32_t>(meta.f_bits) ^ vz;
        const uint32_t hi = (a >> 4) & 0x0F0F0F0Fu;
        const uint32_t lo = a & 0x0F0F0F0Fu;
        const uint32_t sym = (1u << fb_v) - 1u;
        const uint32_t bias_c = 0x80808080u - (d_v * sym) * 0x01010101u;
        uint32_t hi_t = hi + fw * (2u * d_v);
#if defined(HIX2_V6_GENERIC_LANE_NOUNROLL)
        asm("" : "+v"(hi_t));
#endif
        uint32_t hi_b = hi_t + bias_c;
#if defined(HIX2_V6_GENERIC_LANE_NOUNROLL)
        asm("" : "+v"(hi_b));
#endif
        return (hi_b - lo) ^ 0x80808080u;
    }
    if (meta.fam == 1) {
        const uint32_t vz = hix2_v6_vz_from_v(x_win);
        const uint32_t d_v = static_cast<uint32_t>(meta.delta) ^ vz;
        const uint32_t fb_v = static_cast<uint32_t>(meta.f_bits) ^ vz;
        const uint32_t b = hix2_v6_umul24(x_win, kHix2V6U24K1[phase]);
        const uint32_t pos = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
        const uint32_t neg = (b & 0x0F0F0F0Fu) + ((b >> 4) & 0x0F0F0F0Fu);
        const uint32_t sym = (1u << fb_v) - 1u;
        const uint32_t bias_c = 0x80808080u - (d_v * sym) * 0x01010101u;
        uint32_t hi_t = pos + fw * (2u * d_v);
#if defined(HIX2_V6_GENERIC_LANE_NOUNROLL)
        asm("" : "+v"(hi_t));
#endif
        uint32_t hi_b = hi_t + bias_c;
#if defined(HIX2_V6_GENERIC_LANE_NOUNROLL)
        asm("" : "+v"(hi_b));
#endif
        return (hi_b - neg) ^ 0x80808080u;
    }
    if (meta.fam == 2) {
        const uint32_t c = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
        const uint32_t r = c + (fw << 2);
        return (((r | 0x80808080u) - 0x15151515u) ^ 0x80808080u);
    }

    uint32_t va_pk = 0u, vb_pk = 0u;
    int bias_sub = 0;
    if (meta.fam == 3) {
        const uint32_t ia = (a >> 5) & 0x07070707u;
        const uint32_t ib = (a >> 1) & 0x07070707u;
        if (has_cb3) {
            va_pk = hix2_v_perm_u32(cb3_a1 ^ 0x80808080u, cb3_a0 ^ 0x80808080u, ia);
            vb_pk = hix2_v_perm_u32(cb3_b1 ^ 0x80808080u, cb3_b0 ^ 0x80808080u, ib);
            bias_sub = 256;
        } else {
            const uint32_t vz = hix2_v6_vz_from_v(x_win);
            const int cb_v = meta.cb_idx ^ static_cast<int>(vz);
            const int p3_base = (cb_v == 1) ? 4 : ((cb_v == 2) ? 8 : 0);
            const uint32_t pa0 = kHix2V6P3Lut[p3_base + 0];
            const uint32_t pa1 = kHix2V6P3Lut[p3_base + 1];
            const uint32_t pb0 = kHix2V6P3Lut[p3_base + 2];
            const uint32_t pb1 = kHix2V6P3Lut[p3_base + 3];
            va_pk = hix2_v_perm_u32(pa1 ^ vz, pa0 ^ vz, ia);
            vb_pk = hix2_v_perm_u32(pb1 ^ vz, pb0 ^ vz, ib);
            bias_sub = 128;
        }
    } else {
        const uint32_t vz = hix2_v6_vz_from_v(x_win);
        const uint32_t ia = (a >> 4) & 0x07070707u;
        const uint32_t ib = a & 0x07070707u;
        const uint32_t va_lo = hix2_v_perm_u32(kHix2V6Cid20Lut[1] ^ vz, kHix2V6Cid20Lut[0], ia);
        const uint32_t va_hi = hix2_v_perm_u32(kHix2V6Cid20Lut[3] ^ vz, kHix2V6Cid20Lut[2], ia);
        const uint32_t ma = (0x80808080u - ((a >> 7) & 0x01010101u)) ^ 0x80808080u;
        va_pk = (va_hi & ma) | (va_lo & ~ma);
        const uint32_t vb_lo = hix2_v_perm_u32(kHix2V6Cid20Lut[5] ^ vz, kHix2V6Cid20Lut[4], ib);
        const uint32_t vb_hi = hix2_v_perm_u32(kHix2V6Cid20Lut[7] ^ vz, kHix2V6Cid20Lut[6], ib);
        const uint32_t mb = (0x80808080u - ((a >> 3) & 0x01010101u)) ^ 0x80808080u;
        vb_pk = (vb_hi & mb) | (vb_lo & ~mb);
        bias_sub = 112;
    }

    uint32_t out = 0u;
    const int fb = meta.f_bits;
    const int sym = (1 << fb) - 1;
    const int bias_asym = (fb >= 3) ? (1 << (fb - 1)) : 0;
#if defined(HIX2_V6_GENERIC_LANE_NOUNROLL)
    #pragma nounroll
#else
    #pragma unroll
#endif
    for (int lane = 0; lane < 4; ++lane) {
        const int a_val = static_cast<int>((va_pk >> (8 * lane)) & 0xFFu);
        const int b_val = static_cast<int>((vb_pk >> (8 * lane)) & 0xFFu);
        int val = a_val + b_val - bias_sub;
        const int f_lane = static_cast<int>((fw >> (8 * lane)) & 0xFFu);
        if (fb >= 3) {
            val += meta.delta * (f_lane - bias_asym);
        } else if (fb > 0) {
            val += meta.delta * (2 * f_lane - sym);
        }
        const uint8_t b = static_cast<uint8_t>(static_cast<int8_t>(hix2_v6_clamp_i8(val)));
        out |= static_cast<uint32_t>(b) << (8 * lane);
    }
    return out;
}

template <bool USE_SLC>
__device__ __forceinline__ uint32_t hix2_v6_load_u32(G_CPTR(uint32_t) __restrict__ p) {
    if constexpr (USE_SLC) {
        return __builtin_nontemporal_load(p);
    } else {
        return *p;
    }
}

template <bool USE_SLC>
__device__ __forceinline__ uint32_t hix2_v6_extract_fine_word(
    G_CPTR(uint32_t) wf,
    int stride,
    int fb,
    int t) {
    if (fb <= 0) return 0u;
    const int bit_pos = t * fb;
    const int wi = bit_pos >> 3;
    const int sb = bit_pos & 7;
    const int lo_b = (fb < (8 - sb)) ? fb : (8 - sb);
    const uint32_t lo_m = ((1u << lo_b) - 1u) * 0x01010101u;
    uint32_t val = (hix2_v6_load_u32<USE_SLC>(wf + wi * stride) >> sb) & lo_m;
    if (lo_b < fb) {
        const uint32_t hi_m = (((1u << (fb - lo_b)) - 1u) << lo_b) * 0x01010101u;
        val |= (hix2_v6_load_u32<USE_SLC>(wf + (wi + 1) * stride) << lo_b) & hi_m;
    }
    return val;
}

__device__ __forceinline__ int hix2_v6_div_blk(int kt, int tiles_per_blk) {
    if (tiles_per_blk == 8) return kt >> 3;
    if (tiles_per_blk == 16) return kt >> 4;
    if (tiles_per_blk == 32) return kt >> 5;
    return kt / tiles_per_blk;
}

template <int KS_C, int WC, bool USE_SLC>
struct Hix2V6BitStream {
    G_CPTR(uint32_t) ptr;
    int stride;
    int wi;
    uint32_t w0;
    uint32_t w1;
    int s;

    template <int ROWS>
    __device__ __forceinline__ void init_slice(G_CPTR(uint32_t) p, int st, int slice_idx) {
        constexpr int bc = 64 * KS_C;
        int s0 = (slice_idx * ROWS * 4 + 1) * KS_C - 24;
        if (s0 < 0) s0 += bc;
        ptr = p;
        stride = st;
        s = s0;
        wi = s >> 5;
        w0 = hix2_v6_load_u32<USE_SLC>(p + wi * st);
        w1 = hix2_v6_load_u32<USE_SLC>(p + ((wi + 1 < WC) ? (wi + 1) : 0) * st);
    }

    __device__ __forceinline__ uint32_t next() {
        const int sb = s & 31;
        const uint64_t pair = (static_cast<uint64_t>(w0) << 32) | static_cast<uint64_t>(w1);
        const uint32_t x_win = static_cast<uint32_t>(pair >> (40 - sb)) & 0xFFFFFFu;
        s += KS_C;
        constexpr int bc = 64 * KS_C;
        if (s >= bc) s -= bc;
        const int next_wi = s >> 5;
        if (next_wi != wi) {
            wi = next_wi;
            w0 = w1;
            const int w1_idx = (wi + 1 < WC) ? (wi + 1) : 0;
            w1 = hix2_v6_load_u32<USE_SLC>(ptr + w1_idx * stride);
        }
        return x_win;
    }
};

// Parameterized slice visitors for ROWS in {4 (quarter), 8 (half), 16 (full tile)}.
// Eliminates duplicate cid=9 / cid=18 / cid=20 / plain8 / fam=5,6,7 / generic u24 loops.
template <int ROWS, bool USE_SLC, typename Fn>
__device__ __forceinline__ void hix2_v6_visit_plain8_slice(
    G_CPTR(uint32_t) codes,
    int rt,
    int kt,
    int n_kt,
    int slice_idx,
    Fn&& fn) {
    G_CPTR(uint32_t) base = codes + (static_cast<size_t>(rt) * 64 + slice_idx * (ROWS * 4)) * n_kt + kt;
    #pragma nounroll
    for (int r_sub = 0; r_sub < ROWS; ++r_sub) {
        fn(r_sub,
           hix2_v6_load_u32<USE_SLC>(base + (4 * r_sub + 0) * n_kt),
           hix2_v6_load_u32<USE_SLC>(base + (4 * r_sub + 1) * n_kt),
           hix2_v6_load_u32<USE_SLC>(base + (4 * r_sub + 2) * n_kt),
           hix2_v6_load_u32<USE_SLC>(base + (4 * r_sub + 3) * n_kt));
    }
}

template <int ROWS, bool USE_SLC, typename Fn>
__device__ __forceinline__ void hix2_v6_visit_cid9_slice(
    G_CPTR(uint32_t) codes,
    int rt,
    int kt,
    int n_kt,
    int slice_idx,
    Fn&& fn) {
    G_CPTR(uint32_t) base = codes + static_cast<size_t>(rt) * 32 * n_kt + kt;
    const int r_off = slice_idx * ROWS;
    uint32_t prev = hix2_v6_load_u32<USE_SLC>(base + ((r_off == 0) ? 15 : (r_off - 1)) * n_kt);
    #pragma nounroll
    for (int r_sub = 0; r_sub < ROWS; ++r_sub) {
        const int r = r_off + r_sub;
        const uint32_t cw = hix2_v6_load_u32<USE_SLC>(base + r * n_kt);
        const uint32_t fw = hix2_v6_load_u32<USE_SLC>(base + (16 + r) * n_kt);
        const uint32_t s0 = hix2_v_perm_u32(prev, cw, 0x06050403u);
        const uint32_t s1 = hix2_v_perm_u32(prev, cw, 0x05040302u);
        prev = cw;
        fn(r_sub,
           hix2_v6_decode_cid9_step<0>(s0, fw),
           hix2_v6_decode_cid9_step<1>(s1, fw),
           hix2_v6_decode_cid9_step<2>(cw >> 8, fw),
           hix2_v6_decode_cid9_step<3>(cw, fw));
    }
}

template <int ROWS, bool USE_SLC, typename Fn>
__device__ __forceinline__ void hix2_v6_visit_cid18_slice(
    G_CPTR(uint32_t) tile_ptr,
    int stride,
    int slice_idx,
    Fn&& fn) {
    Hix2V6BitStream<7, 14, USE_SLC> bs;
    bs.template init_slice<ROWS>(tile_ptr, stride, slice_idx);
    const uint32_t vz = hix2_v6_vz_from_v(bs.w0);
    const uint32_t a1 = kHix2V6Cid18Lut[1] ^ vz;
    const uint32_t b1 = kHix2V6Cid18Lut[3] ^ vz;
    G_CPTR(uint32_t) wf = tile_ptr + (14 + slice_idx * ROWS) * stride;
    #pragma nounroll
    for (int r = 0; r < ROWS; ++r) {
        const uint32_t f_raw = hix2_v6_load_u32<USE_SLC>(wf + r * stride);
        const uint32_t q0 = hix2_v6_decode_cid18_k_luts(bs.next(), f_raw & 0x03030303u, kHix2V6U24K0[0], a1, b1);
        const uint32_t q1 = hix2_v6_decode_cid18_k_luts(bs.next(), (f_raw >> 2) & 0x03030303u, kHix2V6U24K0[1], a1, b1);
        const uint32_t q2 = hix2_v6_decode_cid18_k_luts(bs.next(), (f_raw >> 4) & 0x03030303u, kHix2V6U24K0[2], a1, b1);
        const uint32_t q3 = hix2_v6_decode_cid18_k_luts(bs.next(), (f_raw >> 6) & 0x03030303u, kHix2V6U24K0[3], a1, b1);
        fn(r, q0, q1, q2, q3);
    }
}

template <int ROWS, bool USE_SLC, typename Fn>
__device__ __forceinline__ void hix2_v6_visit_cid20_slice(
    G_CPTR(uint32_t) tile_ptr,
    int stride,
    int slice_idx,
    Fn&& fn) {
    Hix2V6BitStream<9, 18, USE_SLC> bs;
    bs.template init_slice<ROWS>(tile_ptr, stride, slice_idx);
    const uint32_t vz = hix2_v6_vz_from_v(bs.w0);
    const uint32_t l1 = kHix2V6Cid20Lut[1] ^ vz;
    const uint32_t l3 = kHix2V6Cid20Lut[3] ^ vz;
    const uint32_t l5 = kHix2V6Cid20Lut[5] ^ vz;
    const uint32_t l7 = kHix2V6Cid20Lut[7] ^ vz;
    G_CPTR(uint32_t) wf = tile_ptr + (18 + slice_idx * (ROWS >> 1)) * stride;
    uint32_t f_raw = 0u;
    #pragma nounroll
    for (int r = 0; r < ROWS; ++r) {
        if ((r & 1) == 0) {
            f_raw = hix2_v6_load_u32<USE_SLC>(wf + (r >> 1) * stride);
        }
        const uint32_t fnib = (r & 1) ? (f_raw >> 4) : f_raw;
        const uint32_t q0 = hix2_v6_decode_cid20_k_luts_fw5(bs.next(), (fnib << 5) & 0x20202020u, kHix2V6U24K0[0], l1, l3, l5, l7);
        const uint32_t q1 = hix2_v6_decode_cid20_k_luts_fw5(bs.next(), (fnib << 4) & 0x20202020u, kHix2V6U24K0[1], l1, l3, l5, l7);
        const uint32_t q2 = hix2_v6_decode_cid20_k_luts_fw5(bs.next(), (fnib << 3) & 0x20202020u, kHix2V6U24K0[2], l1, l3, l5, l7);
        const uint32_t q3 = hix2_v6_decode_cid20_k_luts_fw5(bs.next(), (fnib << 2) & 0x20202020u, kHix2V6U24K0[3], l1, l3, l5, l7);
        fn(r, q0, q1, q2, q3);
    }
}

template <int ROWS, bool USE_SLC, typename Fn>
__device__ __forceinline__ void hix2_v6_visit_slice_generic_g(
    G_CPTR(uint32_t) tile_ptr,
    int stride,
    int cid,
    bool has_cb3,
    uint32_t cb3_a0,
    uint32_t cb3_a1,
    uint32_t cb3_b0,
    uint32_t cb3_b1,
    int slice_idx,
    Fn&& fn) {
    static_assert(ROWS == 16 || ROWS == 8 || ROWS == 4, "ROWS must divide 16");
    if (cid == 20) {
        hix2_v6_visit_cid20_slice<ROWS, USE_SLC>(tile_ptr, stride, slice_idx, fn);
        return;
    }
    if (cid == 18 && !has_cb3) {
        hix2_v6_visit_cid18_slice<ROWS, USE_SLC>(tile_ptr, stride, slice_idx, fn);
        return;
    }
    const Hix2V6CodeMeta meta = hix2_v6_code_meta(cid);
    if (meta.fam == 6) {
        const int w_off = slice_idx * (ROWS * 4);
        #pragma nounroll
        for (int r_sub = 0; r_sub < ROWS; ++r_sub) {
            fn(r_sub,
               hix2_v6_load_u32<USE_SLC>(tile_ptr + (w_off + 4 * r_sub + 0) * stride),
               hix2_v6_load_u32<USE_SLC>(tile_ptr + (w_off + 4 * r_sub + 1) * stride),
               hix2_v6_load_u32<USE_SLC>(tile_ptr + (w_off + 4 * r_sub + 2) * stride),
               hix2_v6_load_u32<USE_SLC>(tile_ptr + (w_off + 4 * r_sub + 3) * stride));
        }
        return;
    }
    if (meta.fam == 5) {
        const int w_off = slice_idx * (ROWS * 3);
        #pragma nounroll
        for (int r_sub = 0; r_sub < ROWS; ++r_sub) {
            const uint32_t w0 = hix2_v6_load_u32<USE_SLC>(tile_ptr + (w_off + 3 * r_sub + 0) * stride);
            const uint32_t w1 = hix2_v6_load_u32<USE_SLC>(tile_ptr + (w_off + 3 * r_sub + 1) * stride);
            const uint32_t w2 = hix2_v6_load_u32<USE_SLC>(tile_ptr + (w_off + 3 * r_sub + 2) * stride);
            const uint32_t u0 = w0 & 0x3F3F3F3Fu;
            const uint32_t u1 = ((w0 >> 6) & 0x03030303u) | ((w1 & 0x0F0F0F0Fu) << 2);
            const uint32_t u2 = ((w1 >> 4) & 0x0F0F0F0Fu) | ((w2 & 0x03030303u) << 4);
            const uint32_t u3 = (w2 >> 2) & 0x3F3F3F3Fu;
            fn(r_sub,
               (((u0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u),
               (((u1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u),
               (((u2 | 0x80808080u) - 0x20202020u) ^ 0x80808080u),
               (((u3 | 0x80808080u) - 0x20202020u) ^ 0x80808080u));
        }
        return;
    }
    if (meta.fam == 7) {
        constexpr int kPairs = ROWS >> 1;
        const int g_off = slice_idx * kPairs;
        #pragma nounroll
        for (int g = 0; g < kPairs; ++g) {
            const int b = 7 * (g_off + g);
            const uint32_t w0 = hix2_v6_load_u32<USE_SLC>(tile_ptr + (b + 0) * stride);
            const uint32_t w1 = hix2_v6_load_u32<USE_SLC>(tile_ptr + (b + 1) * stride);
            const uint32_t w2 = hix2_v6_load_u32<USE_SLC>(tile_ptr + (b + 2) * stride);
            const uint32_t w3 = hix2_v6_load_u32<USE_SLC>(tile_ptr + (b + 3) * stride);
            const uint32_t w4 = hix2_v6_load_u32<USE_SLC>(tile_ptr + (b + 4) * stride);
            const uint32_t w5 = hix2_v6_load_u32<USE_SLC>(tile_ptr + (b + 5) * stride);
            const uint32_t w6 = hix2_v6_load_u32<USE_SLC>(tile_ptr + (b + 6) * stride);
            const uint32_t u0 = w0 & 0x7F7F7F7Fu;
            const uint32_t u1 = ((w0 >> 7) & 0x01010101u) | ((w1 & 0x3F3F3F3Fu) << 1);
            const uint32_t u2 = ((w1 >> 6) & 0x03030303u) | ((w2 & 0x1F1F1F1Fu) << 2);
            const uint32_t u3 = ((w2 >> 5) & 0x07070707u) | ((w3 & 0x0F0F0F0Fu) << 3);
            fn(2 * g + 0,
               (((u0 | 0x80808080u) - 0x40404040u) ^ 0x80808080u),
               (((u1 | 0x80808080u) - 0x40404040u) ^ 0x80808080u),
               (((u2 | 0x80808080u) - 0x40404040u) ^ 0x80808080u),
               (((u3 | 0x80808080u) - 0x40404040u) ^ 0x80808080u));
            const uint32_t u4 = ((w3 >> 4) & 0x0F0F0F0Fu) | ((w4 & 0x07070707u) << 4);
            const uint32_t u5 = ((w4 >> 3) & 0x1F1F1F1Fu) | ((w5 & 0x03030303u) << 5);
            const uint32_t u6 = ((w5 >> 2) & 0x3F3F3F3Fu) | ((w6 & 0x01010101u) << 6);
            const uint32_t u7 = (w6 >> 1) & 0x7F7F7F7Fu;
            fn(2 * g + 1,
               (((u4 | 0x80808080u) - 0x40404040u) ^ 0x80808080u),
               (((u5 | 0x80808080u) - 0x40404040u) ^ 0x80808080u),
               (((u6 | 0x80808080u) - 0x40404040u) ^ 0x80808080u),
               (((u7 | 0x80808080u) - 0x40404040u) ^ 0x80808080u));
        }
        return;
    }

    const int wc = (64 * meta.ks_c + 31) >> 5;
    const int bc = 64 * meta.ks_c;
    G_CPTR(uint32_t) wf = tile_ptr + wc * stride;
    const int r_off = slice_idx * ROWS;
    #pragma nounroll
    for (int r_sub = 0; r_sub < ROWS; ++r_sub) {
        const int r = r_off + r_sub;
        uint32_t q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
        #pragma nounroll
        for (int p = 0; p < 4; ++p) {
            const int t = r * 4 + p;
            int s = (t + 1) * meta.ks_c - 24;
            if (s < 0) s += bc;
            const int wi = s >> 5;
            const int sb = s & 31;
            const uint32_t w_hi = hix2_v6_load_u32<USE_SLC>(tile_ptr + wi * stride);
            uint32_t x_win;
            if (sb <= 8) {
                x_win = (w_hi >> (8 - sb)) & 0xFFFFFFu;
            } else {
                const uint32_t w_lo = hix2_v6_load_u32<USE_SLC>(tile_ptr + ((wi + 1 < wc) ? (wi + 1) : 0) * stride);
                x_win = ((w_hi << (sb - 8)) | (w_lo >> (40 - sb))) & 0xFFFFFFu;
            }
            const uint32_t fw = hix2_v6_extract_fine_word<USE_SLC>(wf, stride, meta.f_bits, t);
            const uint32_t qw = hix2_v6_decode_u24_step_generic(meta, x_win, fw, p, has_cb3, cb3_a0, cb3_a1, cb3_b0, cb3_b1);
            if (p == 0) q0 = qw;
            else if (p == 1) q1 = qw;
            else if (p == 2) q2 = qw;
            else q3 = qw;
        }
        fn(r_sub, q0, q1, q2, q3);
    }
}

template <int ROWS, bool USE_SLC, bool ASSUME_SOA = false, typename Fn>
__device__ __forceinline__ void hix2_v6_visit_slice_soa(
    G_CPTR(Hix2Hi2V6Desc) desc,
    int rt,
    int kt,
    int n_kt,
    int slice_idx,
    Fn&& fn) {
    G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
    const int ucid = desc->uniform_cid;
    const bool is_soa = ASSUME_SOA || ((desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u);
    if (is_soa && ucid == 23) {
        hix2_v6_visit_plain8_slice<ROWS, USE_SLC>(codes, rt, kt, n_kt, slice_idx, fn);
        return;
    }
    if (is_soa && ucid == 9) {
        hix2_v6_visit_cid9_slice<ROWS, USE_SLC>(codes, rt, kt, n_kt, slice_idx, fn);
        return;
    }
    const bool has_cb3 = (desc->flags & HIX2_HI2V6_FLAG_HAS_CB3) != 0u;
    G_CPTR(uint32_t) tile_ptr = nullptr;
    int tile_stride = 1;
    int cid_t = ucid;
    if (is_soa) {
        tile_ptr = codes + (static_cast<size_t>(rt) * desc->n_words) * n_kt + kt;
        tile_stride = n_kt;
    } else {
        const int tid_tile = rt * n_kt + kt;
        G_CPTR(uint32_t) tile_off = reinterpret_cast<G_CPTR(uint32_t)>(desc->tile_off_va);
        G_CPTR(uint8_t) tile_cid = reinterpret_cast<G_CPTR(uint8_t)>(desc->tile_cid_va);
        tile_ptr = codes + tile_off[tid_tile];
        cid_t = static_cast<int>(tile_cid[tid_tile]);
    }
    hix2_v6_visit_slice_generic_g<ROWS, USE_SLC>(
        tile_ptr, tile_stride, cid_t, has_cb3,
        desc->cb3_a_words[0], desc->cb3_a_words[1],
        desc->cb3_b_words[0], desc->cb3_b_words[1],
        slice_idx, fn);
}

// Hoists `is_soa && uniform_cid` dispatch OUTSIDE the `kt` reduction loop so
// fast-path SoA codebooks do not suffer register pressure from the generic path.
template <int ROWS, bool USE_SLC, typename StepFn>
__device__ __forceinline__ void hix2_v6_run_kt_loop(
    G_CPTR(Hix2Hi2V6Desc) desc,
    int rt,
    int slice_idx,
    int kt_start,
    int kt_stride,
    int n_kt,
    StepFn&& step_fn) {
    G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
    const int ucid = desc->uniform_cid;
    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool has_cb3 = (desc->flags & HIX2_HI2V6_FLAG_HAS_CB3) != 0u;
    auto run_loop = [&](auto visit_kt) __attribute__((always_inline)) {
        #pragma nounroll
        for (int kt = kt_start; kt < n_kt; kt += kt_stride) {
            visit_kt(kt, [&](int r_sub, uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3) {
                step_fn(kt, r_sub, q0, q1, q2, q3);
            });
        }
    };
    if (is_soa && ucid == 23) {
        run_loop([&](int kt, auto&& fn) {
            hix2_v6_visit_plain8_slice<ROWS, USE_SLC>(codes, rt, kt, n_kt, slice_idx, fn);
        });
    } else if (is_soa && ucid == 9) {
        run_loop([&](int kt, auto&& fn) {
            hix2_v6_visit_cid9_slice<ROWS, USE_SLC>(codes, rt, kt, n_kt, slice_idx, fn);
        });
    } else if (is_soa && ucid == 20) {
        const size_t row_off = static_cast<size_t>(rt) * desc->n_words * n_kt;
        run_loop([&](int kt, auto&& fn) {
            hix2_v6_visit_cid20_slice<ROWS, USE_SLC>(codes + row_off + kt, n_kt, slice_idx, fn);
        });
    } else if (is_soa && ucid == 18 && !has_cb3) {
        const size_t row_off = static_cast<size_t>(rt) * desc->n_words * n_kt;
        run_loop([&](int kt, auto&& fn) {
            hix2_v6_visit_cid18_slice<ROWS, USE_SLC>(codes + row_off + kt, n_kt, slice_idx, fn);
        });
    } else {
        G_CPTR(uint32_t) tile_off = reinterpret_cast<G_CPTR(uint32_t)>(desc->tile_off_va);
        G_CPTR(uint8_t) tile_cid = reinterpret_cast<G_CPTR(uint8_t)>(desc->tile_cid_va);
        run_loop([&](int kt, auto&& fn) {
            const int tid_tile = rt * n_kt + kt;
            G_CPTR(uint32_t) tile_ptr = is_soa
                ? (codes + (static_cast<size_t>(rt) * desc->n_words) * n_kt + kt)
                : (codes + tile_off[tid_tile]);
            const int cid_t = is_soa ? ucid : static_cast<int>(tile_cid[tid_tile]);
            hix2_v6_visit_slice_generic_g<ROWS, USE_SLC>(
                tile_ptr, is_soa ? n_kt : 1, cid_t, has_cb3,
                desc->cb3_a_words[0], desc->cb3_a_words[1],
                desc->cb3_b_words[0], desc->cb3_b_words[1],
                slice_idx, fn);
        });
    }
}

__device__ __forceinline__ uint32_t hix2_v6_shfl_u32(uint32_t v, uint32_t src_lane) {
    return static_cast<uint32_t>(__shfl(static_cast<int>(v), static_cast<int>(src_lane & 31u), 32));
}

__device__ __forceinline__ uint32_t hix2_v6_shfl_w64(uint32_t w_lo, uint32_t w_hi, uint32_t idx) {
    const uint32_t a = hix2_v6_shfl_u32(w_lo, idx);
    const uint32_t b = hix2_v6_shfl_u32(w_hi, idx);
    return (idx < 32u) ? a : b;
}

__device__ __forceinline__ void hix2_v6_extract_ksc8_pair(
    uint32_t w_lo, uint32_t ln, uint32_t& x0, uint32_t& x1) {
    const uint32_t r = ln >> 1;
    const uint32_t h = ln & 1u;
    const uint32_t cur = hix2_v6_shfl_u32(w_lo, r);
    const uint32_t prev = hix2_v6_shfl_u32(w_lo, (r == 0u) ? 15u : (r - 1u));
    x0 = h ? (cur >> 8) : hix2_v_perm_u32(prev, cur, 0x06050403u);
    x1 = h ? cur : hix2_v_perm_u32(prev, cur, 0x05040302u);
}

__device__ __forceinline__ void hix2_v6_extract_ksc9_pair(
    uint32_t w_lo, uint32_t ln, uint32_t& x0, uint32_t& x1) {
    int s0 = static_cast<int>(2u * ln + 1u) * 9 - 24;
    if (s0 < 0) s0 += 576;
    const uint32_t wi0 = static_cast<uint32_t>(s0 >> 5);
    const uint32_t sb0 = static_cast<uint32_t>(s0 & 31);
    const uint32_t wi1 = (wi0 + 1u < 18u) ? (wi0 + 1u) : 0u;
    const uint32_t wa = hix2_v6_shfl_u32(w_lo, wi0);
    const uint32_t wb = hix2_v6_shfl_u32(w_lo, wi1);
    x1 = __builtin_amdgcn_alignbit(wa, wb, 31u - sb0) & 0xFFFFFFu;
    x0 = ((sb0 < 9u) ? (wa >> (8u - sb0)) : __builtin_amdgcn_alignbit(wa, wb, 40u - sb0)) & 0xFFFFFFu;
}

__device__ __forceinline__ void hix2_v6_extract_ksc7_pair(
    uint32_t w_lo, uint32_t ln, uint32_t& x0, uint32_t& x1) {
    int s0 = static_cast<int>(2u * ln + 1u) * 7 - 24;
    if (s0 < 0) s0 += 448;
    const uint32_t wi0 = static_cast<uint32_t>(s0 >> 5);
    const uint32_t sb0 = static_cast<uint32_t>(s0 & 31);
    const uint32_t wi1 = (wi0 + 1u < 14u) ? (wi0 + 1u) : 0u;
    const uint32_t wa = hix2_v6_shfl_u32(w_lo, wi0);
    const uint32_t wb = hix2_v6_shfl_u32(w_lo, wi1);
    const uint32_t w31 = (sb0 >= 2u)
        ? __builtin_amdgcn_alignbit(wa, wb, 33u - sb0)
        : ((sb0 == 1u) ? wa : (wa >> 1));
    x0 = (w31 >> 7) & 0xFFFFFFu;
    x1 = w31 & 0xFFFFFFu;
}

__device__ __forceinline__ void hix2_v6_decode_cid20_pre(
    uint32_t ln, uint32_t w_lo, uint32_t& q0_out, uint32_t& q1_out) {
    uint32_t x0 = 0u, x1 = 0u;
    hix2_v6_extract_ksc9_pair(w_lo, ln, x0, x1);
    const uint32_t f_raw = hix2_v6_shfl_u32(w_lo, 18u + (ln >> 2));
    const uint32_t f_sh = f_raw >> ((ln & 3u) * 2u);
    const uint32_t h = ln & 1u;
    const uint32_t k0 = h ? kHix2V6U24K0[2] : kHix2V6U24K0[0];
    const uint32_t k1 = h ? kHix2V6U24K0[3] : kHix2V6U24K0[1];
    const uint32_t vz = hix2_v6_vz_from_v(w_lo);
    const uint32_t l1 = kHix2V6Cid20Lut[1] ^ vz;
    const uint32_t l3 = kHix2V6Cid20Lut[3] ^ vz;
    const uint32_t l5 = kHix2V6Cid20Lut[5] ^ vz;
    const uint32_t l7 = kHix2V6Cid20Lut[7] ^ vz;
    q0_out = hix2_v6_decode_cid20_k_luts_fw5(x0, (f_sh << 5) & 0x20202020u, k0, l1, l3, l5, l7);
    q1_out = hix2_v6_decode_cid20_k_luts_fw5(x1, (f_sh << 4) & 0x20202020u, k1, l1, l3, l5, l7);
}

__device__ __forceinline__ void hix2_v6_decode_cid18_pre(
    uint32_t ln, uint32_t w_lo, uint32_t& q0_out, uint32_t& q1_out) {
    uint32_t x0 = 0u, x1 = 0u;
    hix2_v6_extract_ksc7_pair(w_lo, ln, x0, x1);
    const uint32_t f_raw = hix2_v6_shfl_u32(w_lo, 14u + (ln >> 1));
    const uint32_t h = ln & 1u;
    const uint32_t f_sh = f_raw >> (h * 4u);
    const uint32_t k0 = h ? kHix2V6U24K0[2] : kHix2V6U24K0[0];
    const uint32_t k1 = h ? kHix2V6U24K0[3] : kHix2V6U24K0[1];
    const uint32_t vz = hix2_v6_vz_from_v(w_lo);
    const uint32_t a1 = kHix2V6Cid18Lut[1] ^ vz;
    const uint32_t b1 = kHix2V6Cid18Lut[3] ^ vz;
    q0_out = hix2_v6_decode_cid18_k_luts(x0, f_sh & 0x03030303u, k0, a1, b1);
    q1_out = hix2_v6_decode_cid18_k_luts(x1, (f_sh >> 2) & 0x03030303u, k1, a1, b1);
}

__device__ __forceinline__ void hix2_v6_decode_cid9_pre(
    uint32_t ln, uint32_t w_lo, uint32_t& q0_out, uint32_t& q1_out) {
    uint32_t x0 = 0u, x1 = 0u;
    hix2_v6_extract_ksc8_pair(w_lo, ln, x0, x1);
    const uint32_t r = ln >> 1;
    const uint32_t h = ln & 1u;
    const uint32_t fw = hix2_v6_shfl_u32(w_lo, 16u + r);
    const uint32_t f0 = (h ? (fw >> 2) : (fw << 2)) & 0x0C0C0C0Cu;
    const uint32_t f1 = (h ? (fw >> 4) : fw) & 0x0C0C0C0Cu;
    const uint32_t k0 = h ? kHix2V6U24K0[2] : kHix2V6U24K0[0];
    const uint32_t k1 = h ? kHix2V6U24K0[3] : kHix2V6U24K0[1];
    q0_out = hix2_v6_decode_cid9_k(x0, f0, k0);
    q1_out = hix2_v6_decode_cid9_k(x1, f1, k1);
}

__device__ __forceinline__ void hix2_v6_decode_cid10_pre_w(
    uint32_t ln, uint32_t w_lo, uint32_t w_hi, uint32_t& q0_out, uint32_t& q1_out) {
    uint32_t x0 = 0u, x1 = 0u;
    hix2_v6_extract_ksc9_pair(w_lo, ln, x0, x1);
    const uint32_t f_raw = hix2_v6_shfl_w64(w_lo, w_hi, 18u + (ln >> 1));
    const uint32_t h = ln & 1u;
    const uint32_t f_sh = f_raw >> (h * 4u);
    const uint32_t k0 = h ? kHix2V6U24K0[2] : kHix2V6U24K0[0];
    const uint32_t k1 = h ? kHix2V6U24K0[3] : kHix2V6U24K0[1];
    q0_out = hix2_v6_decode_cid9_k(x0, (f_sh << 2) & 0x0C0C0C0Cu, k0);
    q1_out = hix2_v6_decode_cid9_k(x1, f_sh & 0x0C0C0C0Cu, k1);
}

template <bool USE_SLC>
__device__ __forceinline__ void hix2_v6_decode_cid10_pre(
    G_CPTR(uint32_t) tile_ptr, uint32_t ln, uint32_t w_lo, uint32_t& q0_out, uint32_t& q1_out) {
    const uint32_t w_hi = (ln < 2u) ? hix2_v6_load_u32<USE_SLC>(tile_ptr + 32u + ln) : 0u;
    hix2_v6_decode_cid10_pre_w(ln, w_lo, w_hi, q0_out, q1_out);
}

__device__ __forceinline__ void hix2_v6_decode_cid25_27_pre_w(
    int cid, uint32_t ln, uint32_t w_lo, uint32_t w_hi, uint32_t& q0_out, uint32_t& q1_out) {
    const bool is_27 = (cid == 27);
    const uint32_t nw_f3 = is_27 ? 42u : 40u;
    uint32_t x0 = 0u, x1 = 0u;
    if (is_27) {
        hix2_v6_extract_ksc9_pair(w_lo, ln, x0, x1);
    } else {
        hix2_v6_extract_ksc8_pair(w_lo, ln, x0, x1);
    }
    const uint32_t f_base = is_27 ? 18u : 16u;
    const uint32_t q = ln >> 2;
    const uint32_t m4 = ln & 3u;
    const uint32_t f_idx0 = f_base + 3u * q + (m4 - ((m4 > 0u) ? 1u : 0u));
    const uint32_t f_idx1 = (f_idx0 + 1u < nw_f3) ? (f_idx0 + 1u) : f_idx0;
    const uint32_t fa = hix2_v6_shfl_w64(w_lo, w_hi, f_idx0);
    const uint32_t fb = hix2_v6_shfl_w64(w_lo, w_hi, f_idx1);
    const uint32_t sb0 = (m4 == 0u) ? 0u : (8u - 2u * m4);
    const uint32_t lo_m0 = (m4 == 1u) ? 0x03030303u : 0x07070707u;
    const uint32_t fw0 = ((fa >> sb0) & lo_m0) | ((m4 == 1u) ? ((fb << 2) & 0x04040404u) : 0u);
    const uint32_t f1_src = (m4 == 1u) ? fb : fa;
    const uint32_t sb1 = (m4 == 0u) ? 3u : ((m4 == 1u) ? 1u : ((m4 == 2u) ? 7u : 5u));
    const uint32_t lo_m1 = (m4 == 2u) ? 0x01010101u : 0x07070707u;
    const uint32_t fw1 = ((f1_src >> sb1) & lo_m1) | ((m4 == 2u) ? ((fb << 1) & 0x06060606u) : 0u);
    const uint32_t h = ln & 1u;
    const uint32_t k0 = h ? kHix2V6U24K0[2] : kHix2V6U24K0[0];
    const uint32_t k1 = h ? kHix2V6U24K0[3] : kHix2V6U24K0[1];
    const uint32_t vz = hix2_v6_vz_from_v(w_lo);
    const uint32_t l1 = kHix2V6Cid20Lut[1] ^ vz;
    const uint32_t l3 = kHix2V6Cid20Lut[3] ^ vz;
    const uint32_t l5 = kHix2V6Cid20Lut[5] ^ vz;
    const uint32_t l7 = kHix2V6Cid20Lut[7] ^ vz;
    q0_out = hix2_v6_decode_p4sum_f3_k_luts(x0, fw0, k0, l1, l3, l5, l7);
    q1_out = hix2_v6_decode_p4sum_f3_k_luts(x1, fw1, k1, l1, l3, l5, l7);
}

template <bool USE_SLC>
__device__ __forceinline__ void hix2_v6_decode_cid25_27_pre(
    G_CPTR(uint32_t) tile_ptr, int cid, uint32_t ln, uint32_t w_lo, uint32_t& q0_out, uint32_t& q1_out) {
    const uint32_t nw_f3 = (cid == 27) ? 42u : 40u;
    const uint32_t w_hi = (32u + ln < nw_f3) ? hix2_v6_load_u32<USE_SLC>(tile_ptr + 32u + ln) : 0u;
    hix2_v6_decode_cid25_27_pre_w(cid, ln, w_lo, w_hi, q0_out, q1_out);
}

// Wave32-cooperative-per-tile decoder for non-SoA (`stride == 1`) HI2v6/v6.1 tiles:
// `lane` (`0..31`) computes row `r = lane >> 1` (`0..15`), half `h = lane & 1`:
// `q0_out` holds columns `0..3` (`h == 0`) or `8..11` (`h == 1`), `q1_out` holds `4..7` or `12..15`.
// `cid`, `has_cb3`, and `tile_ptr` must be wave-uniform (`cid` via `hix2_readfirst_u32`).
template <bool USE_SLC, bool SKIP_FAST_CIDS = false, typename GetDesc>
__device__ __forceinline__ void hix2_v6_decode_tile_coop_w32_fn(
    GetDesc&& get_desc,
    bool has_cb3,
    G_CPTR(uint32_t) tile_ptr,
    int cid,
    uint32_t lane,
    uint32_t& q0_out,
    uint32_t& q1_out) {
    // Keep per-CID lane indexing inside each active branch rather than LICM-hoisting
    // all decoders' shuffle offsets and SGPR compare masks across the kt loop.
    uint32_t ln = lane;
    asm volatile("" : "+v"(ln));
    if constexpr (!SKIP_FAST_CIDS) {
    if (cid == 20) {
        const uint32_t w_lo = (ln < 26u) ? hix2_v6_load_u32<USE_SLC>(tile_ptr + ln) : 0u;
        hix2_v6_decode_cid20_pre(ln, w_lo, q0_out, q1_out);
        return;
    }
    if (cid == 18 && !has_cb3) {
        const uint32_t w_lo = (ln < 30u) ? hix2_v6_load_u32<USE_SLC>(tile_ptr + ln) : 0u;
        hix2_v6_decode_cid18_pre(ln, w_lo, q0_out, q1_out);
        return;
    }
    if (cid == 9) {
        const uint32_t w_lo = hix2_v6_load_u32<USE_SLC>(tile_ptr + ln);
        hix2_v6_decode_cid9_pre(ln, w_lo, q0_out, q1_out);
        return;
    }
    if (cid == 10) {
        const uint32_t w_lo = hix2_v6_load_u32<USE_SLC>(tile_ptr + ln);
        hix2_v6_decode_cid10_pre<USE_SLC>(tile_ptr, ln, w_lo, q0_out, q1_out);
        return;
    }
    if (cid == 25 || cid == 27) {
        const uint32_t w_lo = hix2_v6_load_u32<USE_SLC>(tile_ptr + ln);
        hix2_v6_decode_cid25_27_pre<USE_SLC>(tile_ptr, cid, ln, w_lo, q0_out, q1_out);
        return;
    }
    }
    if (cid == 23) {
        q0_out = hix2_v6_load_u32<USE_SLC>(tile_ptr + 2u * ln);
        q1_out = hix2_v6_load_u32<USE_SLC>(tile_ptr + 2u * ln + 1u);
        return;
    }

    const Hix2V6CodeMeta meta = hix2_v6_code_meta(cid);
    const uint32_t nw = static_cast<uint32_t>(meta.n_words);
    const uint32_t w_lo = (ln < nw) ? hix2_v6_load_u32<USE_SLC>(tile_ptr + ln) : 0u;
    const uint32_t w_hi = (32u + ln < nw) ? hix2_v6_load_u32<USE_SLC>(tile_ptr + 32u + ln) : 0u;
    if (meta.fam == 6) {
        const uint32_t idx0 = (ln & 15u) * 2u;
        const uint32_t a0 = hix2_v6_shfl_u32(w_lo, idx0);
        const uint32_t b0 = hix2_v6_shfl_u32(w_hi, idx0);
        const uint32_t a1 = hix2_v6_shfl_u32(w_lo, idx0 + 1u);
        const uint32_t b1 = hix2_v6_shfl_u32(w_hi, idx0 + 1u);
        q0_out = (ln < 16u) ? a0 : b0;
        q1_out = (ln < 16u) ? a1 : b1;
        return;
    }
    if (meta.fam == 5) {
        const uint32_t r = ln >> 1;
        const uint32_t h = ln & 1u;
        const uint32_t wa = hix2_v6_shfl_w64(w_lo, w_hi, 3u * r + h);
        const uint32_t wb = hix2_v6_shfl_w64(w_lo, w_hi, 3u * r + h + 1u);
        const uint32_t u0 = h
            ? (((wa >> 4) & 0x0F0F0F0Fu) | ((wb & 0x03030303u) << 4))
            : (wa & 0x3F3F3F3Fu);
        const uint32_t u1 = h
            ? ((wb >> 2) & 0x3F3F3F3Fu)
            : (((wa >> 6) & 0x03030303u) | ((wb & 0x0F0F0F0Fu) << 2));
        q0_out = (((u0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        q1_out = (((u1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        return;
    }
    if (meta.fam == 7) {
        const uint32_t g = ln >> 2;
        const uint32_t m4 = ln & 3u;
        const uint32_t off = (m4 == 0u) ? 0u : ((m4 == 1u) ? 1u : ((m4 == 2u) ? 3u : 5u));
        const uint32_t base = 7u * g + off;
        const uint32_t wa = hix2_v6_shfl_w64(w_lo, w_hi, base);
        const uint32_t wb = hix2_v6_shfl_w64(w_lo, w_hi, base + 1u);
        const uint32_t wc = hix2_v6_shfl_w64(w_lo, w_hi, (base + 2u < 56u) ? (base + 2u) : 55u);
        uint32_t u0 = 0u, u1 = 0u;
        if (m4 == 0u) {
            u0 = wa & 0x7F7F7F7Fu;
            u1 = ((wa >> 7) & 0x01010101u) | ((wb & 0x3F3F3F3Fu) << 1);
        } else if (m4 == 1u) {
            u0 = ((wa >> 6) & 0x03030303u) | ((wb & 0x1F1F1F1Fu) << 2);
            u1 = ((wb >> 5) & 0x07070707u) | ((wc & 0x0F0F0F0Fu) << 3);
        } else if (m4 == 2u) {
            u0 = ((wa >> 4) & 0x0F0F0F0Fu) | ((wb & 0x07070707u) << 4);
            u1 = ((wb >> 3) & 0x1F1F1F1Fu) | ((wc & 0x03030303u) << 5);
        } else {
            u0 = ((wa >> 2) & 0x3F3F3F3Fu) | ((wb & 0x01010101u) << 6);
            u1 = (wb >> 1) & 0x7F7F7F7Fu;
        }
        q0_out = (((u0 | 0x80808080u) - 0x40404040u) ^ 0x80808080u);
        q1_out = (((u1 | 0x80808080u) - 0x40404040u) ^ 0x80808080u);
        return;
    }

    const int vz_i = static_cast<int>(hix2_v6_vz_from_v(w_lo));
    const Hix2V6CodeMeta m_v = {
        meta.n_words,
        meta.ks_c ^ vz_i,
        meta.f_bits ^ vz_i,
        meta.fam,
        meta.delta ^ vz_i,
        meta.cb_idx ^ vz_i,
    };
    const int wc = (64 * m_v.ks_c + 31) >> 5;
    const int bc = 64 * m_v.ks_c;
    #pragma nounroll
    for (int half = 0; half < 2; ++half) {
        const int t = static_cast<int>(2u * ln) + half;
        const int phase = static_cast<int>((ln & 1u) * 2u) + half;
        int s = (t + 1) * m_v.ks_c - 24;
        if (s < 0) s += bc;
        const int wi = s >> 5;
        const int sb = s & 31;
        const uint32_t w_top = hix2_v6_shfl_w64(w_lo, w_hi, static_cast<uint32_t>(wi));
        const int wi_n = (wi + 1 < wc) ? (wi + 1) : 0;
        const uint32_t w_bot = hix2_v6_shfl_w64(w_lo, w_hi, static_cast<uint32_t>(wi_n));
        const uint64_t pair = (static_cast<uint64_t>(w_top) << 32) | static_cast<uint64_t>(w_bot);
        const uint32_t x_win = static_cast<uint32_t>(pair >> (40 - sb)) & 0xFFFFFFu;
        uint32_t fw = 0u;
        if (m_v.f_bits > 0) {
            const int bit_pos = t * m_v.f_bits;
            const int fi = bit_pos >> 3;
            const int fsb = bit_pos & 7;
            const int lo_b = (m_v.f_bits < (8 - fsb)) ? m_v.f_bits : (8 - fsb);
            const uint32_t lo_m = ((1u << lo_b) - 1u) * 0x01010101u;
            const uint32_t f_lo = hix2_v6_shfl_w64(w_lo, w_hi, static_cast<uint32_t>(wc + fi));
            const uint32_t f_hi_idx = (wc + fi + 1 < m_v.n_words) ? static_cast<uint32_t>(wc + fi + 1) : 0u;
            const uint32_t f_hi = hix2_v6_shfl_w64(w_lo, w_hi, f_hi_idx);
            fw = (f_lo >> fsb) & lo_m;
            if (lo_b < m_v.f_bits) {
                const uint32_t hi_m = (((1u << (m_v.f_bits - lo_b)) - 1u) << lo_b) * 0x01010101u;
                fw |= (f_hi << lo_b) & hi_m;
            }
        }
        const bool need_cb3 = (m_v.fam == 3) && has_cb3;
        uint32_t cb3_a0 = 0u, cb3_a1 = 0u, cb3_b0 = 0u, cb3_b1 = 0u;
        if (need_cb3) {
            G_CPTR(Hix2Hi2V6Desc) cb_desc = get_desc();
            cb3_a0 = cb_desc->cb3_a_words[0];
            cb3_a1 = cb_desc->cb3_a_words[1];
            cb3_b0 = cb_desc->cb3_b_words[0];
            cb3_b1 = cb_desc->cb3_b_words[1];
        }
        const uint32_t qw = hix2_v6_decode_u24_step_generic(
            m_v, x_win, fw, phase, has_cb3, cb3_a0, cb3_a1, cb3_b0, cb3_b1);
        if (half == 0) q0_out = qw;
        else q1_out = qw;
    }
}

template <bool USE_SLC>
__device__ __forceinline__ void hix2_v6_decode_tile_coop_w32(
    G_CPTR(Hix2Hi2V6Desc) desc,
    G_CPTR(uint32_t) tile_ptr,
    int cid,
    uint32_t lane,
    uint32_t& q0_out,
    uint32_t& q1_out) {
    const bool has_cb3 = (desc->flags & HIX2_HI2V6_FLAG_HAS_CB3) != 0u;
    hix2_v6_decode_tile_coop_w32_fn<USE_SLC>(
        [&]() __attribute__((always_inline)) { return desc; },
        has_cb3, tile_ptr, cid, lane, q0_out, q1_out);
}

// Pre-loaded `w_lo` (and optional `w_hi`) variant of `hix2_v6_decode_tile_coop_w32_fn`
// for Batch-2/4 tile prefetching in non-SoA (`stride == 1`) decoders: caller pre-loads
// `w_lo` for CID 20 (words 0..25), CID 18 (!has_cb3, words 0..29), and CID 9/10/25/27
// (words 0..31), and when `HAS_WHI` is true also pre-loads `w_hi` for CID 10 (words 32..33),
// CID 25 (words 32..39), and CID 27 (words 32..41). Other CIDs fall back to `fn<USE_SLC>`.
template <bool USE_SLC, bool HAS_WHI, typename GetDesc>
__device__ __forceinline__ void hix2_v6_decode_tile_coop_w32_pre_impl(
    GetDesc&& get_desc,
    bool has_cb3,
    G_CPTR(uint32_t) tile_ptr,
    int cid,
    uint32_t lane,
    uint32_t w_lo,
    uint32_t w_hi,
    uint32_t& q0_out,
    uint32_t& q1_out) {
    uint32_t ln = lane;
    asm volatile("" : "+v"(ln));
    if (cid == 20) {
        hix2_v6_decode_cid20_pre(ln, w_lo, q0_out, q1_out);
        return;
    }
    if (cid == 18 && !has_cb3) {
        hix2_v6_decode_cid18_pre(ln, w_lo, q0_out, q1_out);
        return;
    }
    if (cid == 9) {
        hix2_v6_decode_cid9_pre(ln, w_lo, q0_out, q1_out);
        return;
    }
    if (cid == 10) {
        if constexpr (HAS_WHI) {
            hix2_v6_decode_cid10_pre_w(ln, w_lo, w_hi, q0_out, q1_out);
        } else {
            hix2_v6_decode_cid10_pre<USE_SLC>(tile_ptr, ln, w_lo, q0_out, q1_out);
        }
        return;
    }
    if (cid == 25 || cid == 27) {
        if constexpr (HAS_WHI) {
            hix2_v6_decode_cid25_27_pre_w(cid, ln, w_lo, w_hi, q0_out, q1_out);
        } else {
            hix2_v6_decode_cid25_27_pre<USE_SLC>(tile_ptr, cid, ln, w_lo, q0_out, q1_out);
        }
        return;
    }
    hix2_v6_decode_tile_coop_w32_fn<USE_SLC, true>(
        get_desc, has_cb3, tile_ptr, cid, lane, q0_out, q1_out);
}

template <bool USE_SLC, typename GetDesc>
__device__ __forceinline__ void hix2_v6_decode_tile_coop_w32_pre_fn(
    GetDesc&& get_desc,
    bool has_cb3,
    G_CPTR(uint32_t) tile_ptr,
    int cid,
    uint32_t lane,
    uint32_t w_lo,
    uint32_t& q0_out,
    uint32_t& q1_out) {
    hix2_v6_decode_tile_coop_w32_pre_impl<USE_SLC, false>(
        get_desc, has_cb3, tile_ptr, cid, lane, w_lo, 0u, q0_out, q1_out);
}

template <bool USE_SLC, typename GetDesc>
__device__ __forceinline__ void hix2_v6_decode_tile_coop_w32_pre_whi_fn(
    GetDesc&& get_desc,
    bool has_cb3,
    G_CPTR(uint32_t) tile_ptr,
    int cid,
    uint32_t lane,
    uint32_t w_lo,
    uint32_t w_hi,
    uint32_t& q0_out,
    uint32_t& q1_out) {
    hix2_v6_decode_tile_coop_w32_pre_impl<USE_SLC, true>(
        get_desc, has_cb3, tile_ptr, cid, lane, w_lo, w_hi, q0_out, q1_out);
}

// Precomputed lane-shuffle and bit-extract tables for fast paired CID 20 / CID 18
// decoding in non-SoA HI2 v6/v6.1 cooperative GEMV/GEMM loops.
struct Hix2V6Pre20_18 {
    uint32_t p9_addr;
    uint32_t p18_addr;
    uint32_t p_sh;

    __device__ __forceinline__ void init(uint32_t lane) {
        const uint32_t ln = lane & 31u;
        const uint32_t h = ln & 1u;

        int s0_9 = static_cast<int>(2u * ln + 1u) * 9 - 24;
        if (s0_9 < 0) s0_9 += 576;
        const uint32_t wi0_9 = static_cast<uint32_t>(s0_9 >> 5);
        const uint32_t sb0_9 = static_cast<uint32_t>(s0_9 & 31);
        const uint32_t wi1_9 = (wi0_9 + 1u < 18u) ? (wi0_9 + 1u) : 0u;
        const uint32_t lt9_9 = (sb0_9 < 9u) ? 1u : 0u;
        const uint32_t sh0_9 = lt9_9 ? (8u - sb0_9) : (40u - sb0_9);
        const uint32_t sh1_9 = 31u - sb0_9;
        p9_addr = ((wi0_9 << 2) & 0xFFu)
            | (((wi1_9 << 2) & 0xFFu) << 8)
            | (((18u + (ln >> 2)) << 2) << 16)
            | (((ln & 3u) * 2u) << 24);

        int s0_7 = static_cast<int>(2u * ln + 1u) * 7 - 24;
        if (s0_7 < 0) s0_7 += 448;
        const uint32_t wi0_7 = static_cast<uint32_t>(s0_7 >> 5);
        const uint32_t sb0_7 = static_cast<uint32_t>(s0_7 & 31);
        const uint32_t wi1_7 = (wi0_7 + 1u < 14u) ? (wi0_7 + 1u) : 0u;
        const uint32_t ge2_7 = (sb0_7 >= 2u) ? 1u : 0u;
        const uint32_t eq1_7 = (sb0_7 == 1u) ? 1u : 0u;
        const uint32_t sh_7 = ge2_7 ? (33u - sb0_7) : 0u;
        p18_addr = ((wi0_7 << 2) & 0xFFu)
            | (((wi1_7 << 2) & 0xFFu) << 8)
            | (((14u + (ln >> 1)) << 2) << 16)
            | ((h * 4u) << 24);

        p_sh = sh0_9 | (sh1_9 << 8) | (lt9_9 << 15) | (sh_7 << 16) | (ge2_7 << 21) | (eq1_7 << 22);
    }

    __device__ __forceinline__ void shfl_single(
        bool is20, uint32_t w_lo,
        uint32_t& wa_o, uint32_t& wb_o, uint32_t& fr_o) const {
        const uint32_t addr = is20 ? p9_addr : p18_addr;
        wa_o = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>(addr & 0xFFu), static_cast<int>(w_lo)));
        wb_o = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>((addr >> 8) & 0xFFu), static_cast<int>(w_lo)));
        fr_o = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>((addr >> 16) & 0xFFu), static_cast<int>(w_lo)));
    }

    __device__ __forceinline__ void shfl_pair(
        bool is20_a, uint32_t wa_lo,
        bool is20_b, uint32_t wb_lo,
        uint32_t& wa_0, uint32_t& wb_0, uint32_t& fr_0,
        uint32_t& wa_1, uint32_t& wb_1, uint32_t& fr_1) const {
        shfl_single(is20_a, wa_lo, wa_0, wb_0, fr_0);
        shfl_single(is20_b, wb_lo, wa_1, wb_1, fr_1);
    }

    __device__ __forceinline__ void decode_from_shfl_luts(
        bool is20, uint32_t wa, uint32_t wb, uint32_t f_raw,
        uint32_t k0, uint32_t k1,
        uint32_t l1, uint32_t l3, uint32_t l5, uint32_t l7,
        uint32_t a1, uint32_t b1,
        uint32_t& q0_out, uint32_t& q1_out) const {
        if (is20) {
            const uint32_t sh0 = p_sh & 31u;
            const uint32_t sh1 = (p_sh >> 8) & 31u;
            const uint32_t x1 = __builtin_amdgcn_alignbit(wa, wb, sh1) & 0xFFFFFFu;
            const uint32_t x0_ab = __builtin_amdgcn_alignbit(wa, wb, sh0);
            const uint32_t x0_sr = wa >> sh0;
            const uint32_t x0 = (((p_sh & (1u << 15)) != 0u) ? x0_sr : x0_ab) & 0xFFFFFFu;
            const uint32_t f_sh = f_raw >> (p9_addr >> 24);
            q0_out = hix2_v6_decode_cid20_k_luts_fw5(x0, (f_sh << 5) & 0x20202020u, k0, l1, l3, l5, l7);
            q1_out = hix2_v6_decode_cid20_k_luts_fw5(x1, (f_sh << 4) & 0x20202020u, k1, l1, l3, l5, l7);
        } else {
            const uint32_t sh7 = (p_sh >> 16) & 31u;
            const uint32_t ab = __builtin_amdgcn_alignbit(wa, wb, sh7);
            const uint32_t w31 = ((p_sh & (1u << 21)) != 0u) ? ab : wa;
            const uint32_t x0 = (w31 >> 7) & 0xFFFFFFu;
            const uint32_t x1 = w31 & 0xFFFFFFu;
            const uint32_t f_sh = f_raw >> (p18_addr >> 24);
            q0_out = hix2_v6_decode_cid18_k_luts_fw4(x0, (f_sh << 2) & 0x0C0C0C0Cu, k0, a1, b1);
            q1_out = hix2_v6_decode_cid18_k_luts_fw4(x1, f_sh & 0x0C0C0C0Cu, k1, a1, b1);
        }
    }
};
