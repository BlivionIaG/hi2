/* SPDX-License-Identifier: Apache-2.0 */
/* Attribution: FITQ 2.0 (Morrowmake/fitq, https://github.com/Morrowmake/fitq) */
/* Portable C99 / HIP / Metal-compatible FITQ 2.0 codec table, wrapping-u32
 * coarse/fine ring packer, tile unpacker, and FP32 dequant oracle covering
 * all 15 trellis codes (fq0p5..fq6) plus plain8. */

#ifndef HIX2_KIR_FITQ2_CODEC_H
#define HIX2_KIR_FITQ2_CODEC_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__HIPCC__)
#define HIX2_FQ2_HD __host__ __device__ __forceinline__
#elif defined(__GNUC__) || defined(__clang__)
#define HIX2_FQ2_HD static inline __attribute__((always_inline))
#else
#define HIX2_FQ2_HD static inline
#endif

/* Frozen FITQ shared odd 32-bit hash multipliers (K_FITQ10). */
static const uint32_t HIX2_FITQ2_K0[4] = {
    0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u
};
static const uint32_t HIX2_FITQ2_K1[4] = {
    0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u
};

/* Coarse family IDs matching upstream Morrowmake/fitq Fitq2CoarseMode. */
typedef enum Hix2Fitq2CoarseMode {
    HIX2_FQ2_MODE_Q2       = 1,   /* V=4 or V=8, c in 0..30 */
    HIX2_FQ2_MODE_Q3       = 2,   /* V=4, c in 0..45 */
    HIX2_FQ2_MODE_Q4       = 3,   /* V=4, c in 0..60 */
    HIX2_FQ2_MODE_U4_V8    = 16,  /* V=8, c in 0..15 */
    HIX2_FQ2_MODE_V16_TERN = 17,  /* V=16, c in 0..2 */
    HIX2_FQ2_MODE_V16_LIN  = 19,  /* V=16, c in 0..3 */
} Hix2Fitq2CoarseMode;

typedef enum Hix2Fitq2CodeId {
    HIX2_FQ2_FQ0P5  = 0,
    HIX2_FQ2_FQ0P75 = 1,
    HIX2_FQ2_FQ1    = 2,
    HIX2_FQ2_FQ1P25 = 3,
    HIX2_FQ2_FQ1P5  = 4,
    HIX2_FQ2_FQ1P75 = 5,
    HIX2_FQ2_FQ2    = 6,
    HIX2_FQ2_FQ2P5  = 7,
    HIX2_FQ2_FQ3    = 8,
    HIX2_FQ2_FQ3P5  = 9,
    HIX2_FQ2_FQ4    = 10,
    HIX2_FQ2_FQ4P5  = 11,
    HIX2_FQ2_FQ5    = 12,
    HIX2_FQ2_FQ5P5  = 13,
    HIX2_FQ2_FQ6    = 14,
    HIX2_FQ2_PLAIN8 = 15,
    HIX2_FQ2_NUM_PACKED = 15,
} Hix2Fitq2CodeId;

typedef struct Hix2Fitq2CodeSpec {
    const char *name;
    uint8_t quarter_bits; /* 4 * bpw */
    uint8_t mode;         /* Hix2Fitq2CoarseMode */
    uint8_t V;            /* 4, 8, or 16 */
    uint8_t L;            /* 24 or 32 */
    uint8_t kS_c;         /* coarse bits per step */
    uint8_t f_bits;       /* planar fine bits per lane (0..4) */
    uint8_t sc;           /* coarse multiplier */
    uint8_t delta;        /* fine multiplier */
    uint8_t max_c;        /* maximum coarse value */
    uint8_t W_c;          /* coarse u32 words per 256-value tile */
    uint8_t W_f;          /* fine u32 words per 256-value tile */
    uint8_t W;            /* total u32 words per 256-value tile */
    int32_t centre256;    /* exact centre = centre256 / 256.0 */
    uint32_t unit_bits;   /* canonical IEEE binary32 unit */
    uint16_t default_keep;
    uint16_t fast_keep;
} Hix2Fitq2CodeSpec;

static const Hix2Fitq2CodeSpec HIX2_FITQ2_SPECS[HIX2_FQ2_NUM_PACKED] = {
    { "fq0p5",  2,  HIX2_FQ2_MODE_V16_LIN,  16, 32, 8,  0, 1, 0,  3,  4,  0,  4,   384, 0x3F40BFF2u, 2048,  512 },
    { "fq0p75", 3,  HIX2_FQ2_MODE_V16_TERN, 16, 32, 12, 0, 1, 0,  2,  6,  0,  6,   256, 0x3FA43882u,  512,  256 },
    { "fq1",    4,  HIX2_FQ2_MODE_U4_V8,     8, 32, 8,  0, 1, 0, 15,  8,  0,  8,  1920, 0x3E56958Au, 1024,  512 },
    { "fq1p25", 5,  HIX2_FQ2_MODE_Q2,        8, 32, 10, 0, 1, 0, 30, 10,  0, 10,  3840, 0x3E18AD25u, 1024,  512 },
    { "fq1p5",  6,  HIX2_FQ2_MODE_Q2,        8, 32, 12, 0, 1, 0, 30, 12,  0, 12,  3840, 0x3E19EED5u,  512,  256 },
    { "fq1p75", 7,  HIX2_FQ2_MODE_Q2,        4, 32, 7,  0, 1, 0, 30, 14,  0, 14,  3840, 0x3E24ED9Bu, 2048, 1024 },
    { "fq2",    8,  HIX2_FQ2_MODE_Q3,        4, 32, 8,  0, 1, 0, 45, 16,  0, 16,  5760, 0x3E004030u, 1024,  512 },
    { "fq2p5",  10, HIX2_FQ2_MODE_Q3,        4, 32, 10, 0, 1, 0, 45, 20,  0, 20,  5760, 0x3E05617Au, 1024,  512 },
    { "fq3",    12, HIX2_FQ2_MODE_Q2,        4, 32, 8,  1, 1, 8, 30, 16,  8, 24,  4864, 0x3E18A01Cu, 1024,  512 },
    { "fq3p5",  14, HIX2_FQ2_MODE_Q2,        4, 24, 6,  2, 1, 4, 30, 12, 16, 28,  5376, 0x3E14F4B8u, 1024,  512 },
    { "fq4",    16, HIX2_FQ2_MODE_Q3,        4, 32, 8,  2, 1, 4, 45, 16, 16, 32,  7296, 0x3DF62ACFu, 1024,  512 },
    { "fq4p5",  18, HIX2_FQ2_MODE_Q3,        4, 32, 10, 2, 1, 4, 45, 20, 16, 36,  7296, 0x3DFCE181u, 1024,  512 },
    { "fq5",    20, HIX2_FQ2_MODE_Q3,        4, 32, 8,  3, 4, 7, 45, 16, 24, 40, 29312, 0x3D073D59u, 1024,  512 },
    { "fq5p5",  22, HIX2_FQ2_MODE_Q3,        4, 24, 6,  4, 3, 4, 45, 12, 32, 44, 24960, 0x3D1DDC2Bu, 1024,  512 },
    { "fq6",    24, HIX2_FQ2_MODE_Q4,        4, 32, 8,  4, 3, 4, 60, 16, 32, 48, 30720, 0x3D116618u, 1024,  512 },
};

HIX2_FQ2_HD uint32_t hix2_fitq2_nib(uint32_t u) {
    return (u & 0x0F0F0F0Fu) + ((u >> 4) & 0x0F0F0F0Fu);
}

/* Evaluates one packed 4-byte quad (byte e = lane 4*q + e) using wrapping u32 arithmetic. */
HIX2_FQ2_HD uint32_t hix2_fitq2_coarse_eval_q(uint32_t x, uint32_t ph, uint32_t mode, uint32_t q) {
    const uint32_t k0 = HIX2_FITQ2_K0[ph & 3u];
    const uint32_t k1 = HIX2_FITQ2_K1[ph & 3u];
    switch (mode) {
    case HIX2_FQ2_MODE_Q2: {
        const uint32_t A = x * ((q == 0u) ? k0 : k1);
        return A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
    }
    case HIX2_FQ2_MODE_Q3: {
        const uint32_t A = x * k0;
        const uint32_t B = x * k1;
        return (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
    }
    case HIX2_FQ2_MODE_Q4: {
        const uint32_t A = x * k0;
        const uint32_t B = x * k1;
        const uint32_t qA = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
        const uint32_t qB = B - 15u * ((B >> 4) & 0x0F0F0F0Fu);
        return qA + qB;
    }
    case HIX2_FQ2_MODE_U4_V8: {
        const uint32_t A = x * k0;
        return (q == 0u) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
    }
    case HIX2_FQ2_MODE_V16_TERN: {
        const uint32_t A = x * k0;
        const uint32_t S = A - ((A >> 1) & 0x55555555u);
        return (S >> (2u * q)) & 0x03030303u;
    }
    default: { /* HIX2_FQ2_MODE_V16_LIN */
        const uint32_t A = x * k0;
        return (A >> (2u * q)) & 0x03030303u;
    }
    }
}

HIX2_FQ2_HD uint32_t hix2_fitq2_extract_fine(const uint32_t *wf, uint32_t t, uint32_t f_bits) {
    switch (f_bits) {
    case 0u: return 0u;
    case 1u: return (wf[t >> 3] >> (t & 7u)) & 0x01010101u;
    case 2u: return (wf[t >> 2] >> (2u * (t & 3u))) & 0x03030303u;
    case 3u: {
        const uint32_t g = t >> 3;
        const uint32_t s = t & 7u;
        const uint32_t w0 = wf[3u * g];
        const uint32_t w1 = wf[3u * g + 1u];
        const uint32_t w2 = (s >= 4u) ? wf[3u * g + 2u] : 0u;
        switch (s) {
        case 0u: return w0 & 0x07070707u;
        case 1u: return (w0 >> 3) & 0x07070707u;
        case 2u: return w1 & 0x07070707u;
        case 3u: return (w1 >> 3) & 0x07070707u;
        case 4u: return w2 & 0x07070707u;
        case 5u: return (w2 >> 3) & 0x07070707u;
        case 6u: return ((w0 >> 6) & 0x03030303u) | ((w1 >> 4) & 0x04040404u);
        default: return ((w1 >> 7) & 0x01010101u) | ((w2 >> 5) & 0x06060606u);
        }
    }
    case 4u: return (wf[t >> 1] >> (4u * (t & 1u))) & 0x0F0F0F0Fu;
    default: return 0u;
    }
}

/* Decodes a single ring of n_steps (multiple of 4) into n_steps * V u8 code values. */
HIX2_FQ2_HD void hix2_fitq2_decode_ring(
    const Hix2Fitq2CodeSpec *sp,
    const uint32_t *words,
    uint32_t n_steps,
    uint8_t *q_out
) {
    const uint32_t w_c = (n_steps * (uint32_t)sp->kS_c + 31u) >> 5;
    const uint64_t mask_l = (sp->L == 32u) ? 0xFFFFFFFFull : ((1ull << sp->L) - 1ull);
    const uint32_t *wf = words + w_c;
    const uint32_t nq = (uint32_t)sp->V >> 2;
    for (uint32_t t = 0u; t < n_steps; ++t) {
        const uint32_t e = (t + 1u) * (uint32_t)sp->kS_c;
        const uint32_t w = (e - 1u) >> 5;
        const uint32_t pw = words[(w + w_c - 1u) % w_c];
        const uint32_t cw_in = words[w];
        const uint32_t shift = 32u * (w + 1u) - e;
        const uint32_t s = (uint32_t)(((((uint64_t)pw << 32) | (uint64_t)cw_in) >> shift) & mask_l);
        const uint32_t ph = t & 3u;
        const uint32_t fv = hix2_fitq2_extract_fine(wf, t, (uint32_t)sp->f_bits);
        for (uint32_t qi = 0u; qi < nq; ++qi) {
            const uint32_t cv = hix2_fitq2_coarse_eval_q(s, ph, (uint32_t)sp->mode, qi);
            const uint32_t r = (uint32_t)sp->sc * cv + (uint32_t)sp->delta * ((qi == 0u) ? fv : 0u);
            const uint32_t base = t * (uint32_t)sp->V + 4u * qi;
            q_out[base + 0u] = (uint8_t)(r & 0xFFu);
            q_out[base + 1u] = (uint8_t)((r >> 8) & 0xFFu);
            q_out[base + 2u] = (uint8_t)((r >> 16) & 0xFFu);
            q_out[base + 3u] = (uint8_t)((r >> 24) & 0xFFu);
        }
    }
}

HIX2_FQ2_HD void hix2_fitq2_decode_tile(
    const Hix2Fitq2CodeSpec *sp,
    const uint32_t *words,
    uint8_t q_out[256]
) {
    hix2_fitq2_decode_ring(sp, words, 256u / (uint32_t)sp->V, q_out);
}

/* Packs a validated tail-biting coarse ring + optional planar fine lanes into u32 words.
 * `fine_lanes[t]` stores 4-bit fine values in nibbles 0..3 (f0 | f1<<4 | f2<<8 | f3<<12).
 * Returns 0 on success, non-zero if ring is non-tail-biting or values are out of range. */
HIX2_FQ2_HD int hix2_fitq2_pack_ring(
    const Hix2Fitq2CodeSpec *sp,
    const uint32_t *states,
    const uint16_t *fine_lanes,
    uint32_t n_steps,
    uint32_t *words_out
) {
    const uint32_t L = (uint32_t)sp->L;
    const uint32_t kS = (uint32_t)sp->kS_c;
    const uint32_t fb = (uint32_t)sp->f_bits;
    if (n_steps < 4u || (n_steps & 3u) != 0u || n_steps * kS < L) return -1;

    const uint64_t mask_l = (L == 32u) ? 0xFFFFFFFFull : ((1ull << L) - 1ull);
    const uint32_t mask_s = (1u << kS) - 1u;
    const uint32_t mask_h = ((L - kS) == 32u) ? 0xFFFFFFFFu : ((1u << (L - kS)) - 1u);
    const uint32_t w_c = (n_steps * kS + 31u) >> 5;
    for (uint32_t i = 0u; i < w_c; ++i) words_out[i] = 0u;

    /* MSB-first coarse packing + tail-biting ring invariant check. */
    for (uint32_t t = 0u; t < n_steps; ++t) {
        const uint32_t cur = states[t];
        const uint32_t prev = states[(t + n_steps - 1u) % n_steps];
        if ((uint64_t)cur > mask_l) return -2;
        if ((cur >> kS) != (prev & mask_h)) return -3;
        const uint32_t sym = cur & mask_s;
        const uint32_t bit_pos = t * kS;
        const uint32_t w = bit_pos >> 5;
        const uint32_t off = bit_pos & 31u;
        const uint32_t rem = 32u - off;
        if (rem >= kS) {
            words_out[w] |= sym << (rem - kS);
        } else {
            words_out[w] |= sym >> (kS - rem);
            words_out[w + 1u] |= sym << (32u - (kS - rem));
        }
    }

    if (fb == 0u) return 0;
    if (fine_lanes == NULL) return -4;

    uint32_t *wf = words_out + w_c;
    const uint32_t lim = (1u << fb) - 1u;
    const uint32_t bad_mask = ~(lim | (lim << 4) | (lim << 8) | (lim << 12));
    if (fb == 1u) {
        const uint32_t ng = n_steps >> 3;
        const uint32_t rem = n_steps & 7u;
        for (uint32_t g = 0u; g < ng; ++g) {
            uint32_t acc = 0u;
            for (uint32_t s = 0u; s < 8u; ++s) {
                const uint32_t fp = fine_lanes[8u * g + s];
                if (fp & bad_mask) return -5;
                const uint32_t fw = (fp & 0xFu) | ((fp & 0xF0u) << 4) | ((fp & 0xF00u) << 8) | ((fp & 0xF000u) << 12);
                acc |= fw << s;
            }
            wf[g] = acc;
        }
        if (rem) {
            uint32_t acc = 0u;
            for (uint32_t s = 0u; s < rem; ++s) {
                const uint32_t fp = fine_lanes[8u * ng + s];
                if (fp & bad_mask) return -5;
                const uint32_t fw = (fp & 0xFu) | ((fp & 0xF0u) << 4) | ((fp & 0xF00u) << 8) | ((fp & 0xF000u) << 12);
                acc |= fw << s;
            }
            wf[ng] = acc;
        }
    } else if (fb == 2u) {
        const uint32_t ng = n_steps >> 2;
        for (uint32_t g = 0u; g < ng; ++g) {
            uint32_t acc = 0u;
            for (uint32_t s = 0u; s < 4u; ++s) {
                const uint32_t fp = fine_lanes[4u * g + s];
                if (fp & bad_mask) return -5;
                const uint32_t fw = (fp & 0xFu) | ((fp & 0xF0u) << 4) | ((fp & 0xF00u) << 8) | ((fp & 0xF000u) << 12);
                acc |= fw << (2u * s);
            }
            wf[g] = acc;
        }
    } else if (fb == 3u) {
        const uint32_t ng = n_steps >> 3;
        const uint32_t rem = n_steps & 7u;
        for (uint32_t g = 0u; g < ng; ++g) {
            uint32_t fw[8];
            for (uint32_t s = 0u; s < 8u; ++s) {
                const uint32_t fp = fine_lanes[8u * g + s];
                if (fp & bad_mask) return -5;
                fw[s] = (fp & 0xFu) | ((fp & 0xF0u) << 4) | ((fp & 0xF00u) << 8) | ((fp & 0xF000u) << 12);
            }
            wf[3u * g + 0u] = fw[0] | (fw[1] << 3) | ((fw[6] & 0x03030303u) << 6);
            wf[3u * g + 1u] = fw[2] | (fw[3] << 3) | ((fw[6] & 0x04040404u) << 4) | ((fw[7] & 0x01010101u) << 7);
            wf[3u * g + 2u] = fw[4] | (fw[5] << 3) | ((fw[7] & 0x06060606u) << 5);
        }
        if (rem) {
            uint32_t fw[4];
            for (uint32_t s = 0u; s < 4u; ++s) {
                const uint32_t fp = fine_lanes[8u * ng + s];
                if (fp & bad_mask) return -5;
                fw[s] = (fp & 0xFu) | ((fp & 0xF0u) << 4) | ((fp & 0xF00u) << 8) | ((fp & 0xF000u) << 12);
            }
            wf[3u * ng + 0u] = fw[0] | (fw[1] << 3);
            wf[3u * ng + 1u] = fw[2] | (fw[3] << 3);
        }
    } else if (fb == 4u) {
        const uint32_t ng = n_steps >> 1;
        for (uint32_t g = 0u; g < ng; ++g) {
            const uint32_t fp0 = fine_lanes[2u * g];
            const uint32_t fp1 = fine_lanes[2u * g + 1u];
            if ((fp0 | fp1) & bad_mask) return -5;
            const uint32_t fw0 = (fp0 & 0xFu) | ((fp0 & 0xF0u) << 4) | ((fp0 & 0xF00u) << 8) | ((fp0 & 0xF000u) << 12);
            const uint32_t fw1 = (fp1 & 0xFu) | ((fp1 & 0xF0u) << 4) | ((fp1 & 0xF00u) << 8) | ((fp1 & 0xF000u) << 12);
            wf[g] = fw0 | (fw1 << 4);
        }
    } else {
        return -6;
    }
    return 0;
}

/* Exact left-to-right FP32 dequant chain: ((fp32(q) - fp32(centre)) * fp32(unit)) * fp32(s_row). */
HIX2_FQ2_HD float hix2_fitq2_dequant_f32(uint8_t q, float centre, float unit, float s_row) {
    return (((float)q - centre) * unit) * s_row;
}

#ifdef __cplusplus
}
#endif

#endif /* HIX2_KIR_FITQ2_CODEC_H */
