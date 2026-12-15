#include "hix2_abi.h"
#include "hix2_hi2_v5.h"
#include "hix2_wmma.h"
#include "hix2_kir_quant.h"

static constexpr int kV5GemvThreads = 64;
static constexpr int kV5GemmBM = 32;
static constexpr int kV5GemmBN = 256;
static constexpr int kV5GemmBK = 128;
static constexpr int kV5GemmNT = 128;

// ---------------------------------------------------------------------------
// 1. Fused (Optional SwiGLU) + inv_col_scale + FWHT-{128,256,512} + INT8 Quant
// ---------------------------------------------------------------------------

template <int Mask>
__device__ __forceinline__ void hix2_v5_fwht_bfly8_step(float (&a)[8], uint32_t lane) {
    const bool hi = (lane & static_cast<uint32_t>(Mask)) != 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float p = hix2_shfl_xor_f32<Mask>(a[i]);
        a[i] = hi ? (p - a[i]) : (a[i] + p);
    }
}

// Dual-tile Wave32 FWHT-128: lanes 0..15 transform tile A, lanes 16..31 transform tile B.
// Bit-for-bit identical butterfly tree order to hix2_fwht128_wave32_regs.
__device__ __forceinline__ void hix2_v5_fwht128_dualtile_regs(float (&a)[8], uint32_t lane) {
    const float t0 = a[0] + a[1], t1 = a[0] - a[1];
    const float t2 = a[2] + a[3], t3 = a[2] - a[3];
    const float t4 = a[4] + a[5], t5 = a[4] - a[5];
    const float t6 = a[6] + a[7], t7 = a[6] - a[7];

    const float u0 = t0 + t2, u1 = t1 + t3;
    const float u2 = t0 - t2, u3 = t1 - t3;
    const float u4 = t4 + t6, u5 = t5 + t7;
    const float u6 = t4 - t6, u7 = t5 - t7;

    a[0] = u0 + u4; a[1] = u1 + u5; a[2] = u2 + u6; a[3] = u3 + u7;
    a[4] = u0 - u4; a[5] = u1 - u5; a[6] = u2 - u6; a[7] = u3 - u7;

    hix2_v5_fwht_bfly8_step<1>(a, lane);
    hix2_v5_fwht_bfly8_step<2>(a, lane);
    hix2_v5_fwht_bfly8_step<4>(a, lane);
    hix2_v5_fwht_bfly8_step<8>(a, lane);

    constexpr float inv_sqrt128 = 0.08838834764831845f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        a[i] *= inv_sqrt128;
    }
}

__device__ __forceinline__ void hix2_v5_unpack_h2x4(uint4 v, float (&f)[8]) {
    hix2_unpack_h2_word(v.x, f[0], f[1]);
    hix2_unpack_h2_word(v.y, f[2], f[3]);
    hix2_unpack_h2_word(v.z, f[4], f[5]);
    hix2_unpack_h2_word(v.w, f[6], f[7]);
}

__device__ __forceinline__ void hix2_v5_unpack_h2x2(uint2 v, float (&f)[4]) {
    hix2_unpack_h2_word(v.x, f[0], f[1]);
    hix2_unpack_h2_word(v.y, f[2], f[3]);
}

template <uint32_t SwMode>
__device__ __forceinline__ void hix2_v5_decode_4_elems(
    uint2 gv,
    uint2 uv,
    bool has_ics,
    uint2 iv,
    uint32_t base_c,
    uint32_t col_off,
    uint32_t seed,
    float gate_cap,
    float up_cap,
    float (&a)[4]) {
    if constexpr (SwMode == HIX2_ACT_SWIGLU_NONE) {
        hix2_v5_unpack_h2x2(gv, a);
    } else {
        float g[4], u[4];
        hix2_v5_unpack_h2x2(gv, g);
        hix2_v5_unpack_h2x2(uv, u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float sig = 1.0f / (1.0f + expf(-g[i]));
            if constexpr (SwMode == HIX2_ACT_SWIGLU_SOFTCAPPED) {
                a[i] = hix2_round_f16_f((tanhf(g[i] / gate_cap) * gate_cap) * sig *
                                        (tanhf(u[i] / up_cap) * up_cap));
            } else {
                float prod = (g[i] * sig) * u[i];
                asm volatile("" : "+v"(prod));
                a[i] = hix2_round_f16_f(prod);
            }
        }
    }
    if (has_ics) {
        float ic[4];
        hix2_v5_unpack_h2x2(iv, ic);
        #pragma unroll
        for (int i = 0; i < 4; ++i) a[i] *= ic[i];
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        a[i] *= hix2_rademacher_sign(seed, col_off + base_c + static_cast<uint32_t>(i));
    }
}

template <uint32_t SwMode>
__device__ __forceinline__ void hix2_v5_decode_8_elems(
    uint4 gv,
    uint4 uv,
    bool has_ics,
    uint4 iv,
    uint32_t base_c,
    uint32_t col_off,
    uint32_t seed,
    float gate_cap,
    float up_cap,
    float (&a)[8]) {
    if constexpr (SwMode == HIX2_ACT_SWIGLU_NONE) {
        hix2_v5_unpack_h2x4(gv, a);
    } else {
        float g[8], u[8];
        hix2_v5_unpack_h2x4(gv, g);
        hix2_v5_unpack_h2x4(uv, u);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float sig = 1.0f / (1.0f + expf(-g[i]));
            if constexpr (SwMode == HIX2_ACT_SWIGLU_SOFTCAPPED) {
                a[i] = hix2_round_f16_f((tanhf(g[i] / gate_cap) * gate_cap) * sig *
                                        (tanhf(u[i] / up_cap) * up_cap));
            } else {
                float prod = (g[i] * sig) * u[i];
                asm volatile("" : "+v"(prod));
                a[i] = hix2_round_f16_f(prod);
            }
        }
    }
    if (has_ics) {
        float ic[8];
        hix2_v5_unpack_h2x4(iv, ic);
        #pragma unroll
        for (int i = 0; i < 8; ++i) a[i] *= ic[i];
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        a[i] *= hix2_rademacher_sign(seed, col_off + base_c + static_cast<uint32_t>(i));
    }
}

template <uint32_t SwMode>
__device__ __forceinline__ void hix2_v5_load_4_elems_vec(
    uint64_t x_va,
    G_CPTR(uint16_t) ics,
    uint32_t xrow,
    uint32_t base_c,
    uint32_t k_cols,
    uint32_t col_off,
    uint32_t seed,
    float gate_cap,
    float up_cap,
    float (&a)[4]) {
    uint2 gv, uv = make_uint2(0u, 0u), iv = make_uint2(0u, 0u);
    if constexpr (SwMode == HIX2_ACT_SWIGLU_NONE) {
        G_CPTR(uint16_t) xp = reinterpret_cast<G_CPTR(uint16_t)>(x_va) + static_cast<uint64_t>(xrow) * k_cols;
        gv = *reinterpret_cast<G_CPTR(uint2)>(xp + base_c);
    } else {
        G_CPTR(uint16_t) gp = reinterpret_cast<G_CPTR(uint16_t)>(x_va) + static_cast<uint64_t>(xrow) * (2u * k_cols);
        G_CPTR(uint16_t) up = gp + k_cols;
        gv = *reinterpret_cast<G_CPTR(uint2)>(gp + base_c);
        uv = *reinterpret_cast<G_CPTR(uint2)>(up + base_c);
    }
    const bool has_ics = (ics != nullptr);
    if (has_ics) {
        iv = *reinterpret_cast<G_CPTR(uint2)>(ics + base_c);
    }
    hix2_v5_decode_4_elems<SwMode>(gv, uv, has_ics, iv, base_c, col_off, seed, gate_cap, up_cap, a);
}

__device__ __forceinline__ void hix2_v5_fwht_rot_256_512_vec(
    float (&a)[4],
    uint32_t wave,
    uint32_t lane,
    uint32_t rot_in,
    float (*lds_fwht)[8][128],
    uint32_t& lds_buf) {
    if (rot_in <= 1u) return;
    hix2_fwht128_wave32_regs(a, lane);
    if (rot_in >= 256u) {
        const uint32_t b0 = lds_buf;
        *reinterpret_cast<float4*>(&lds_fwht[b0][wave][lane * 4u]) = make_float4(a[0], a[1], a[2], a[3]);
        __syncthreads();
        const float4 pv4 = *reinterpret_cast<const float4*>(&lds_fwht[b0][wave ^ 1u][lane * 4u]);
        const float pv[4] = { pv4.x, pv4.y, pv4.z, pv4.w };
        const bool hi1 = (wave & 1u) != 0u;
        constexpr float inv_sqrt2 = 0.7071067811865475f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            a[i] = (hi1 ? (pv[i] - a[i]) : (a[i] + pv[i])) * inv_sqrt2;
        }
        if (rot_in == 512u) {
            const uint32_t b1 = b0 ^ 1u;
            *reinterpret_cast<float4*>(&lds_fwht[b1][wave][lane * 4u]) = make_float4(a[0], a[1], a[2], a[3]);
            __syncthreads();
            const float4 pv5 = *reinterpret_cast<const float4*>(&lds_fwht[b1][wave ^ 2u][lane * 4u]);
            const float pv2[4] = { pv5.x, pv5.y, pv5.z, pv5.w };
            const bool hi2 = (wave & 2u) != 0u;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                a[i] = (hi2 ? (pv2[i] - a[i]) : (a[i] + pv2[i])) * inv_sqrt2;
            }
        } else {
            lds_buf = b0 ^ 1u;
        }
    }
}

struct V5FwhtQuantSmem {
    union {
        alignas(16) float lds_fwht[2][8][128];
        float s_am[8];
    };
    alignas(16) float lds_extra[16][128];
};

template <uint32_t SwMode>
__device__ __forceinline__ void hix2_v5_fwht_quant_rot128_fast(
    uint64_t x_va,
    G_CPTR(uint16_t) ics,
    uint32_t xrow,
    uint32_t pid,
    uint32_t wave,
    uint32_t lane,
    uint32_t tiles,
    uint32_t k_cols,
    uint32_t col_off,
    uint32_t seed,
    float gate_cap,
    float up_cap,
    G_PTR(int8_t) row_out,
    G_PTR(float) sc_out,
    V5FwhtQuantSmem& smem) {
    const bool has_ics = (ics != nullptr);
    const uint32_t half_w = lane >> 4;
    const uint32_t lane16 = lane & 15u;
    const uint32_t reg_pair_tiles = (tiles >= 32u) ? 32u : ((tiles >= 16u) ? 16u : 0u);
    const uint32_t n_pairs = reg_pair_tiles >> 4;

    float regs[4][4];
    float am = 0.0f;

    if (n_pairs == 2u) {
        const uint32_t bc0 = (wave * 2u + half_w) * 128u + lane16 * 8u;
        const uint32_t bc1 = (16u + wave * 2u + half_w) * 128u + lane16 * 8u;
        if constexpr (SwMode == HIX2_ACT_SWIGLU_NONE) {
            G_CPTR(uint16_t) xp = reinterpret_cast<G_CPTR(uint16_t)>(x_va) + static_cast<uint64_t>(xrow) * k_cols;
            const uint4 xv0 = *reinterpret_cast<G_CPTR(uint4)>(xp + bc0);
            const uint4 xv1 = *reinterpret_cast<G_CPTR(uint4)>(xp + bc1);
            uint4 iv0 = make_uint4(0u, 0u, 0u, 0u), iv1 = make_uint4(0u, 0u, 0u, 0u);
            if (has_ics) {
                iv0 = *reinterpret_cast<G_CPTR(uint4)>(ics + bc0);
                iv1 = *reinterpret_cast<G_CPTR(uint4)>(ics + bc1);
            }
            float a0[8];
            hix2_v5_decode_8_elems<SwMode>(xv0, make_uint4(0u, 0u, 0u, 0u), has_ics, iv0, bc0, col_off, seed, gate_cap, up_cap, a0);
            hix2_v5_fwht128_dualtile_regs(a0, lane);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                regs[0][i] = a0[i];
                regs[1][i] = a0[i + 4];
                am = fmaxf(am, fmaxf(fabsf(a0[i]), fabsf(a0[i + 4])));
            }
            float a1[8];
            hix2_v5_decode_8_elems<SwMode>(xv1, make_uint4(0u, 0u, 0u, 0u), has_ics, iv1, bc1, col_off, seed, gate_cap, up_cap, a1);
            hix2_v5_fwht128_dualtile_regs(a1, lane);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                regs[2][i] = a1[i];
                regs[3][i] = a1[i + 4];
                am = fmaxf(am, fmaxf(fabsf(a1[i]), fabsf(a1[i + 4])));
            }
        } else {
            G_CPTR(uint16_t) gp = reinterpret_cast<G_CPTR(uint16_t)>(x_va) + static_cast<uint64_t>(xrow) * (2u * k_cols);
            G_CPTR(uint16_t) up = gp + k_cols;
            const uint4 gv0 = *reinterpret_cast<G_CPTR(uint4)>(gp + bc0);
            const uint4 uv0 = *reinterpret_cast<G_CPTR(uint4)>(up + bc0);
            uint4 iv0 = make_uint4(0u, 0u, 0u, 0u);
            if (has_ics) iv0 = *reinterpret_cast<G_CPTR(uint4)>(ics + bc0);
            float a0[8];
            hix2_v5_decode_8_elems<SwMode>(gv0, uv0, has_ics, iv0, bc0, col_off, seed, gate_cap, up_cap, a0);
            hix2_v5_fwht128_dualtile_regs(a0, lane);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                regs[0][i] = a0[i];
                regs[1][i] = a0[i + 4];
                am = fmaxf(am, fmaxf(fabsf(a0[i]), fabsf(a0[i + 4])));
            }
            const uint4 gv1 = *reinterpret_cast<G_CPTR(uint4)>(gp + bc1);
            const uint4 uv1 = *reinterpret_cast<G_CPTR(uint4)>(up + bc1);
            uint4 iv1 = make_uint4(0u, 0u, 0u, 0u);
            if (has_ics) iv1 = *reinterpret_cast<G_CPTR(uint4)>(ics + bc1);
            float a1[8];
            hix2_v5_decode_8_elems<SwMode>(gv1, uv1, has_ics, iv1, bc1, col_off, seed, gate_cap, up_cap, a1);
            hix2_v5_fwht128_dualtile_regs(a1, lane);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                regs[2][i] = a1[i];
                regs[3][i] = a1[i + 4];
                am = fmaxf(am, fmaxf(fabsf(a1[i]), fabsf(a1[i + 4])));
            }
        }
    } else if (n_pairs == 1u) {
        const uint32_t bc0 = (wave * 2u + half_w) * 128u + lane16 * 8u;
        uint4 xv0, uv0 = make_uint4(0u, 0u, 0u, 0u), iv0 = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (SwMode == HIX2_ACT_SWIGLU_NONE) {
            G_CPTR(uint16_t) xp = reinterpret_cast<G_CPTR(uint16_t)>(x_va) + static_cast<uint64_t>(xrow) * k_cols;
            xv0 = *reinterpret_cast<G_CPTR(uint4)>(xp + bc0);
        } else {
            G_CPTR(uint16_t) gp = reinterpret_cast<G_CPTR(uint16_t)>(x_va) + static_cast<uint64_t>(xrow) * (2u * k_cols);
            G_CPTR(uint16_t) up = gp + k_cols;
            xv0 = *reinterpret_cast<G_CPTR(uint4)>(gp + bc0);
            uv0 = *reinterpret_cast<G_CPTR(uint4)>(up + bc0);
        }
        if (has_ics) iv0 = *reinterpret_cast<G_CPTR(uint4)>(ics + bc0);
        float a0[8];
        hix2_v5_decode_8_elems<SwMode>(xv0, uv0, has_ics, iv0, bc0, col_off, seed, gate_cap, up_cap, a0);
        hix2_v5_fwht128_dualtile_regs(a0, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            regs[0][i] = a0[i];
            regs[1][i] = a0[i + 4];
            am = fmaxf(am, fmaxf(fabsf(a0[i]), fabsf(a0[i + 4])));
        }
    }

    // Remaining tiles inside regs (tiles 0..15 when n_pairs==0, or tiles 16..31 when n_pairs==1).
    const uint32_t reg_rem_start = (n_pairs == 1u) ? 16u : 0u;
    const uint32_t reg_slot_off = (n_pairs == 1u) ? 2u : 0u;
    if (n_pairs < 2u) {
        #pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t t = reg_rem_start + s * 8u + wave;
            if (t < tiles) {
                const uint32_t base_c = t * 128u + lane * 4u;
                float tmp[4];
                hix2_v5_load_4_elems_vec<SwMode>(
                    x_va, ics, xrow, base_c, k_cols, col_off, seed, gate_cap, up_cap, tmp);
                hix2_fwht128_wave32_regs(tmp, lane);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (s == 0u) regs[reg_slot_off + 0u][i] = tmp[i];
                    else         regs[reg_slot_off + 1u][i] = tmp[i];
                    am = fmaxf(am, fabsf(tmp[i]));
                }
            }
        }
    }

    // Extra tiles 32..tiles-1 (up to 16 tiles -> K <= 6144) stored in LDS for 1-pass quant.
    if (tiles > 32u) {
        #pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t t = 32u + s * 8u + wave;
            if (t < tiles) {
                const uint32_t base_c = t * 128u + lane * 4u;
                float tmp[4];
                hix2_v5_load_4_elems_vec<SwMode>(
                    x_va, ics, xrow, base_c, k_cols, col_off, seed, gate_cap, up_cap, tmp);
                hix2_fwht128_wave32_regs(tmp, lane);
                *reinterpret_cast<float4*>(&smem.lds_extra[t - 32u][lane * 4u]) =
                    make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(tmp[i]));
            }
        }
    }

    am = hix2_wave_max_f32(am);
    if (lane == 0u) smem.s_am[wave] = am;
    __syncthreads();

    float tok_am = smem.s_am[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) tok_am = fmaxf(tok_am, smem.s_am[i]);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;

    if (n_pairs >= 1u) {
        const uint32_t bc0 = (wave * 2u + half_w) * 128u + lane16 * 8u;
        const uint32_t p0_lo = hix2_v5_pack_i8x4(regs[0][0], regs[0][1], regs[0][2], regs[0][3], inv);
        const uint32_t p0_hi = hix2_v5_pack_i8x4(regs[1][0], regs[1][1], regs[1][2], regs[1][3], inv);
        *reinterpret_cast<G_PTR(uint2)>(row_out + bc0) = make_uint2(p0_lo, p0_hi);
    }
    if (n_pairs == 2u) {
        const uint32_t bc1 = (16u + wave * 2u + half_w) * 128u + lane16 * 8u;
        const uint32_t p1_lo = hix2_v5_pack_i8x4(regs[2][0], regs[2][1], regs[2][2], regs[2][3], inv);
        const uint32_t p1_hi = hix2_v5_pack_i8x4(regs[3][0], regs[3][1], regs[3][2], regs[3][3], inv);
        *reinterpret_cast<G_PTR(uint2)>(row_out + bc1) = make_uint2(p1_lo, p1_hi);
    }
    if (n_pairs < 2u) {
        #pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t t = reg_rem_start + s * 8u + wave;
            if (t < tiles) {
                const uint32_t base_c = t * 128u + lane * 4u;
                const uint32_t packed = (s == 0u)
                    ? hix2_v5_pack_i8x4(regs[reg_slot_off + 0u][0], regs[reg_slot_off + 0u][1],
                                        regs[reg_slot_off + 0u][2], regs[reg_slot_off + 0u][3], inv)
                    : hix2_v5_pack_i8x4(regs[reg_slot_off + 1u][0], regs[reg_slot_off + 1u][1],
                                        regs[reg_slot_off + 1u][2], regs[reg_slot_off + 1u][3], inv);
                *reinterpret_cast<G_PTR(uint32_t)>(row_out + base_c) = packed;
            }
        }
    }
    if (tiles > 32u) {
        #pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t t = 32u + s * 8u + wave;
            if (t < tiles) {
                const float4 v = *reinterpret_cast<const float4*>(&smem.lds_extra[t - 32u][lane * 4u]);
                const uint32_t base_c = t * 128u + lane * 4u;
                *reinterpret_cast<G_PTR(uint32_t)>(row_out + base_c) =
                    hix2_v5_pack_i8x4(v.x, v.y, v.z, v.w, inv);
            }
        }
    }
    if ((wave == 0u) && (lane == 0u)) sc_out[pid] = tok_am * (1.0f / 127.0f);
}

__device__ __forceinline__ void hix2_v5_load_4_elems_runtime(
    uint64_t x_va,
    G_CPTR(uint16_t) ics,
    uint32_t xrow,
    uint32_t base_c,
    uint32_t k_cols,
    uint32_t sw_mode,
    uint32_t col_off,
    uint32_t seed,
    float gate_cap,
    float up_cap,
    float (&a)[4]) {
    if (sw_mode == HIX2_ACT_SWIGLU_NONE) {
        hix2_v5_load_4_elems_vec<HIX2_ACT_SWIGLU_NONE>(
            x_va, ics, xrow, base_c, k_cols, col_off, seed, gate_cap, up_cap, a);
    } else if (sw_mode == HIX2_ACT_SWIGLU_PLAIN) {
        hix2_v5_load_4_elems_vec<HIX2_ACT_SWIGLU_PLAIN>(
            x_va, ics, xrow, base_c, k_cols, col_off, seed, gate_cap, up_cap, a);
    } else {
        hix2_v5_load_4_elems_vec<HIX2_ACT_SWIGLU_SOFTCAPPED>(
            x_va, ics, xrow, base_c, k_cols, col_off, seed, gate_cap, up_cap, a);
    }
}

__device__ __forceinline__ void hix2_v5_fwht_quant_general(
    uint64_t x_va,
    G_CPTR(uint16_t) ics,
    uint32_t xrow,
    uint32_t pid,
    uint32_t wave,
    uint32_t lane,
    uint32_t tiles,
    uint32_t k_cols,
    uint32_t rot_in,
    uint32_t sw_mode,
    uint32_t col_off,
    uint32_t seed,
    float gate_cap,
    float up_cap,
    G_PTR(int8_t) row_out,
    G_PTR(float) sc_out,
    V5FwhtQuantSmem& smem) {
    uint32_t lds_buf = 0u;
    float am = 0.0f;

    if (tiles <= 48u) {
        float regs[4][4];
        #pragma unroll
        for (uint32_t slot = 0u; slot < 4u; ++slot) {
            if (slot * 8u < tiles) {
                const uint32_t t = slot * 8u + wave;
                if (t < tiles) {
                    hix2_v5_load_4_elems_runtime(
                        x_va, ics, xrow, t * 128u + lane * 4u, k_cols, sw_mode,
                        col_off, seed, gate_cap, up_cap, regs[slot]);
                } else {
                    regs[slot][0] = 0.0f; regs[slot][1] = 0.0f;
                    regs[slot][2] = 0.0f; regs[slot][3] = 0.0f;
                }
                hix2_v5_fwht_rot_256_512_vec(regs[slot], wave, lane, rot_in, smem.lds_fwht, lds_buf);
                if (t < tiles) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(regs[slot][i]));
                }
            }
        }
        if (tiles > 32u) {
            #pragma unroll
            for (uint32_t slot = 4u; slot < 6u; ++slot) {
                if (slot * 8u < tiles) {
                    const uint32_t t = slot * 8u + wave;
                    float tmp[4];
                    if (t < tiles) {
                        hix2_v5_load_4_elems_runtime(
                            x_va, ics, xrow, t * 128u + lane * 4u, k_cols, sw_mode,
                            col_off, seed, gate_cap, up_cap, tmp);
                    } else {
                        tmp[0] = 0.0f; tmp[1] = 0.0f; tmp[2] = 0.0f; tmp[3] = 0.0f;
                    }
                    hix2_v5_fwht_rot_256_512_vec(tmp, wave, lane, rot_in, smem.lds_fwht, lds_buf);
                    if (t < tiles) {
                        *reinterpret_cast<float4*>(&smem.lds_extra[t - 32u][lane * 4u]) =
                            make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(tmp[i]));
                    }
                }
            }
        }
        am = hix2_wave_max_f32(am);
        if (lane == 0u) smem.s_am[wave] = am;
        __syncthreads();

        float tok_am = smem.s_am[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) tok_am = fmaxf(tok_am, smem.s_am[i]);
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;

        #pragma unroll
        for (uint32_t slot = 0u; slot < 4u; ++slot) {
            if (slot * 8u < tiles) {
                const uint32_t t = slot * 8u + wave;
                if (t < tiles) {
                    *reinterpret_cast<G_PTR(uint32_t)>(row_out + t * 128u + lane * 4u) =
                        hix2_v5_pack_i8x4(regs[slot][0], regs[slot][1], regs[slot][2], regs[slot][3], inv);
                }
            }
        }
        if (tiles > 32u) {
            #pragma unroll
            for (uint32_t slot = 4u; slot < 6u; ++slot) {
                if (slot * 8u < tiles) {
                    const uint32_t t = slot * 8u + wave;
                    if (t < tiles) {
                        const float4 v = *reinterpret_cast<const float4*>(&smem.lds_extra[t - 32u][lane * 4u]);
                        *reinterpret_cast<G_PTR(uint32_t)>(row_out + t * 128u + lane * 4u) =
                            hix2_v5_pack_i8x4(v.x, v.y, v.z, v.w, inv);
                    }
                }
            }
        }
        if ((wave == 0u) && (lane == 0u)) sc_out[pid] = tok_am * (1.0f / 127.0f);
    } else {
        #pragma nounroll
        for (uint32_t t_base = 0u; t_base < tiles; t_base += 8u) {
            const uint32_t t = t_base + wave;
            float tmp[4];
            if (t < tiles) {
                hix2_v5_load_4_elems_runtime(
                    x_va, ics, xrow, t * 128u + lane * 4u, k_cols, sw_mode,
                    col_off, seed, gate_cap, up_cap, tmp);
            } else {
                tmp[0] = 0.0f; tmp[1] = 0.0f; tmp[2] = 0.0f; tmp[3] = 0.0f;
            }
            hix2_v5_fwht_rot_256_512_vec(tmp, wave, lane, rot_in, smem.lds_fwht, lds_buf);
            if (t < tiles) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(tmp[i]));
            }
        }
        am = hix2_wave_max_f32(am);
        if (lane == 0u) smem.s_am[wave] = am;
        __syncthreads();

        float tok_am = smem.s_am[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) tok_am = fmaxf(tok_am, smem.s_am[i]);
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;

        #pragma nounroll
        for (uint32_t t_base = 0u; t_base < tiles; t_base += 8u) {
            const uint32_t t = t_base + wave;
            float tmp[4];
            if (t < tiles) {
                hix2_v5_load_4_elems_runtime(
                    x_va, ics, xrow, t * 128u + lane * 4u, k_cols, sw_mode,
                    col_off, seed, gate_cap, up_cap, tmp);
            } else {
                tmp[0] = 0.0f; tmp[1] = 0.0f; tmp[2] = 0.0f; tmp[3] = 0.0f;
            }
            hix2_v5_fwht_rot_256_512_vec(tmp, wave, lane, rot_in, smem.lds_fwht, lds_buf);
            if (t < tiles) {
                *reinterpret_cast<G_PTR(uint32_t)>(row_out + t * 128u + lane * 4u) =
                    hix2_v5_pack_i8x4(tmp[0], tmp[1], tmp[2], tmp[3], inv);
            }
        }
        if ((wave == 0u) && (lane == 0u)) sc_out[pid] = tok_am * (1.0f / 127.0f);
    }
}

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1151__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(64)))
#pragma clang diagnostic pop
#else
extern "C" __global__ __launch_bounds__(256)
#endif
void hix2_v5_fwht_quant_i8(Hix2FwhtQuantI8Args args) {
    const uint32_t pid = static_cast<uint32_t>(blockIdx.x);
    if (pid >= args.n_rows) return;

    __shared__ V5FwhtQuantSmem smem;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t xrow = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;

    G_CPTR(uint16_t) ics = reinterpret_cast<G_CPTR(uint16_t)>(args.inv_col_scale_va);
    uint32_t col_off = args.col_off;
    uint32_t rot_in = args.rot_in;
    if (args.experts_desc_va != 0ull) {
        const uint32_t eid = hix2_readfirst_u32(
            reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va)[pid]) % args.expert_mod;
        G_CPTR(Hix2Hi2V5Desc) desc = &reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(args.experts_desc_va)[eid];
        ics = reinterpret_cast<G_CPTR(uint16_t)>(desc->inv_col_scale_va);
        col_off = desc->col_off;
        rot_in = static_cast<uint32_t>(desc->rot_in);
    }

    const uint32_t tiles = args.k_cols >> 7;
    G_PTR(int8_t) row_out = reinterpret_cast<G_PTR(int8_t)>(args.out_i8_va) + static_cast<uint64_t>(pid) * args.k_cols;
    G_PTR(float) sc_out = reinterpret_cast<G_PTR(float)>(args.out_sc_va);

    if (rot_in == 128u && tiles <= 48u && args.swiglu_mode == HIX2_ACT_SWIGLU_NONE) {
        hix2_v5_fwht_quant_rot128_fast<HIX2_ACT_SWIGLU_NONE>(
            args.x_va, ics, xrow, pid, wave, lane, tiles, args.k_cols,
            col_off, args.seed, args.gate_cap, args.up_cap, row_out, sc_out, smem);
    } else if (rot_in == 128u && tiles <= 48u && args.swiglu_mode == HIX2_ACT_SWIGLU_PLAIN) {
        hix2_v5_fwht_quant_rot128_fast<HIX2_ACT_SWIGLU_PLAIN>(
            args.x_va, ics, xrow, pid, wave, lane, tiles, args.k_cols,
            col_off, args.seed, args.gate_cap, args.up_cap, row_out, sc_out, smem);
    } else {
        hix2_v5_fwht_quant_general(
            args.x_va, ics, xrow, pid, wave, lane, tiles, args.k_cols, rot_in, args.swiglu_mode,
            col_off, args.seed, args.gate_cap, args.up_cap, row_out, sc_out, smem);
    }
}

// Lean vectorized 4-element loader (unpacks 1 element at a time to minimize live VGPRs in multirow).
__device__ __forceinline__ void hix2_v5_load_4_elems_lean(
    uint64_t x_va,
    G_CPTR(uint16_t) ics,
    uint32_t xrow,
    uint32_t base_c,
    uint32_t k_cols,
    uint32_t sw_mode,
    uint32_t col_off,
    uint32_t seed,
    float gate_cap,
    float up_cap,
    float (&a)[4]) {
    uint2 iv = make_uint2(0u, 0u);
    const bool has_ics = (ics != nullptr);
    if (has_ics) {
        iv = *reinterpret_cast<G_CPTR(uint2)>(ics + base_c);
    }
    if (sw_mode == HIX2_ACT_SWIGLU_NONE) {
        G_CPTR(uint16_t) xp = reinterpret_cast<G_CPTR(uint16_t)>(x_va) + static_cast<uint64_t>(xrow) * k_cols;
        const uint2 xv = *reinterpret_cast<G_CPTR(uint2)>(xp + base_c);
        hix2_v5_unpack_h2x2(xv, a);
    } else {
        G_CPTR(uint16_t) gp = reinterpret_cast<G_CPTR(uint16_t)>(x_va) + static_cast<uint64_t>(xrow) * (2u * k_cols);
        G_CPTR(uint16_t) up = gp + k_cols;
        const uint2 gv = *reinterpret_cast<G_CPTR(uint2)>(gp + base_c);
        const uint2 uv = *reinterpret_cast<G_CPTR(uint2)>(up + base_c);
        const uint32_t gw[2] = { gv.x, gv.y };
        const uint32_t uw[2] = { uv.x, uv.y };
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            float g0, g1, u0, u1;
            hix2_unpack_h2_word(gw[p], g0, g1);
            hix2_unpack_h2_word(uw[p], u0, u1);
            const float gs[2] = { g0, g1 };
            const float us[2] = { u0, u1 };
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                const float g = gs[q];
                const float u = us[q];
                const float sig = 1.0f / (1.0f + expf(-g));
                if (sw_mode == HIX2_ACT_SWIGLU_SOFTCAPPED) {
                    a[p * 2 + q] = hix2_round_f16_f((tanhf(g / gate_cap) * gate_cap) * sig *
                                                    (tanhf(u / up_cap) * up_cap));
                } else {
                    float prod = (g * sig) * u;
                    asm volatile("" : "+v"(prod));
                    a[p * 2 + q] = hix2_round_f16_f(prod);
                }
            }
        }
    }
    if (has_ics) {
        float ic0, ic1, ic2, ic3;
        hix2_unpack_h2_word(iv.x, ic0, ic1);
        hix2_unpack_h2_word(iv.y, ic2, ic3);
        a[0] *= ic0; a[1] *= ic1; a[2] *= ic2; a[3] *= ic3;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        a[i] *= hix2_rademacher_sign(seed, col_off + base_c + static_cast<uint32_t>(i));
    }
}

// Multi-row small-K prefill FWHT+quant (K <= 512, tiles <= 4): packs rows_per_cta = 8 / tiles rows/CTA.
extern "C" __global__ __launch_bounds__(256)
void hix2_v5_fwht_quant_i8_multirow(Hix2FwhtQuantI8Args args) {
    const uint32_t tiles = args.k_cols >> 7;
    if (tiles == 0u || tiles > 4u) return;

    const uint32_t rows_per_cta = (tiles == 4u) ? 2u : ((tiles == 2u) ? 4u : ((tiles == 1u) ? 8u : 2u));
    const uint32_t row_base = static_cast<uint32_t>(blockIdx.x) * rows_per_cta;
    if (row_base >= args.n_rows) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    uint32_t local_row, t;
    if (tiles == 4u) {
        local_row = wave >> 2;
        t = wave & 3u;
    } else if (tiles == 2u) {
        local_row = wave >> 1;
        t = wave & 1u;
    } else if (tiles == 1u) {
        local_row = wave;
        t = 0u;
    } else {
        local_row = wave / 3u;
        t = wave - local_row * 3u;
    }
    const uint32_t pid = hix2_readfirst_u32(row_base + local_row);
    const bool active = (local_row < rows_per_cta) && (pid < args.n_rows);
    if (tiles == 1u && !active) return;

    __shared__ alignas(16) float lds_fwht[2][8][128];
    __shared__ float s_am[8];

    const uint32_t xrow = active ? ((args.x_src_div > 1u) ? (pid / args.x_src_div) : pid) : 0u;
    G_CPTR(uint16_t) ics = reinterpret_cast<G_CPTR(uint16_t)>(args.inv_col_scale_va);
    uint32_t col_off = args.col_off;
    uint32_t rot_in = args.rot_in;
    if (active && args.experts_desc_va != 0ull) {
        const uint32_t eid = hix2_readfirst_u32(
            reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va)[pid]) % args.expert_mod;
        G_CPTR(Hix2Hi2V5Desc) desc = &reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(args.experts_desc_va)[eid];
        ics = reinterpret_cast<G_CPTR(uint16_t)>(desc->inv_col_scale_va);
        col_off = desc->col_off;
        rot_in = static_cast<uint32_t>(desc->rot_in);
    }

    float a[4];
    if (active) {
        hix2_v5_load_4_elems_lean(
            args.x_va, ics, xrow, t * 128u + lane * 4u, args.k_cols, args.swiglu_mode,
            col_off, args.seed, args.gate_cap, args.up_cap, a);
    } else {
        a[0] = 0.0f; a[1] = 0.0f; a[2] = 0.0f; a[3] = 0.0f;
    }

    if (tiles == 1u) {
        if (rot_in > 1u) hix2_fwht128_wave32_regs(a, lane);
        float am = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(a[i]));
        const float tok_am = hix2_wave_max_f32(am);
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
        G_PTR(int8_t) row_out = reinterpret_cast<G_PTR(int8_t)>(args.out_i8_va) + static_cast<uint64_t>(pid) * 128u;
        *reinterpret_cast<G_PTR(uint32_t)>(row_out + lane * 4u) =
            hix2_v5_pack_i8x4(a[0], a[1], a[2], a[3], inv);
        if (lane == 0u) {
            reinterpret_cast<G_PTR(float)>(args.out_sc_va)[pid] = tok_am * (1.0f / 127.0f);
        }
        return;
    }

    if (rot_in <= 1u) {
        // No-op when rotation is disabled
    } else if (rot_in == 128u) {
        if (active) hix2_fwht128_wave32_regs(a, lane);
    } else {
        uint32_t lds_buf = 0u;
        hix2_v5_fwht_rot_256_512_vec(a, wave, lane, rot_in, lds_fwht, lds_buf);
    }

    float am = 0.0f;
    if (active) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            am = fmaxf(am, fabsf(a[i]));
        }
    }
    am = hix2_wave_max_f32(am);
    if (lane == 0u) s_am[wave] = am;
    __syncthreads();

    if (active) {
        const uint32_t base_w = local_row * tiles;
        float tok_am = s_am[base_w];
        if (tiles == 2u) {
            tok_am = fmaxf(tok_am, s_am[base_w + 1u]);
        } else if (tiles == 3u) {
            tok_am = fmaxf(tok_am, fmaxf(s_am[base_w + 1u], s_am[base_w + 2u]));
        } else {
            tok_am = fmaxf(fmaxf(tok_am, s_am[base_w + 1u]),
                           fmaxf(s_am[base_w + 2u], s_am[base_w + 3u]));
        }
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
        const uint32_t base_c = t * 128u + lane * 4u;
        G_PTR(int8_t) row_out = reinterpret_cast<G_PTR(int8_t)>(args.out_i8_va) + static_cast<uint64_t>(pid) * args.k_cols;
        *reinterpret_cast<G_PTR(uint32_t)>(row_out + base_c) =
            hix2_v5_pack_i8x4(a[0], a[1], a[2], a[3], inv);
        if (t == 0u && lane == 0u) {
            reinterpret_cast<G_PTR(float)>(args.out_sc_va)[pid] = tok_am * (1.0f / 127.0f);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Shared Output Unrotation (D_out * H_128): 0 LDS, supports in-place
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(64)
void hix2_v5_unrot_out_128(Hix2UnrotOut128Args args) {
    const uint32_t wave_idx = static_cast<uint32_t>(blockIdx.x) * 2u + (static_cast<uint32_t>(threadIdx.x) >> 5);
    const uint32_t tiles_per_tok = args.n_cols >> 7;
    if (wave_idx >= args.m_tokens * tiles_per_tok) return;

    const uint32_t m = ((tiles_per_tok & (tiles_per_tok - 1u)) == 0u)
        ? (wave_idx >> (static_cast<uint32_t>(__ffs(static_cast<int>(tiles_per_tok))) - 1u))
        : (wave_idx / tiles_per_tok);
    const uint32_t t = ((tiles_per_tok & (tiles_per_tok - 1u)) == 0u)
        ? (wave_idx & (tiles_per_tok - 1u))
        : (wave_idx % tiles_per_tok);
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
    const uint32_t tile_col = t * 128u + lane * 4u;
    const uint32_t stride = (args.out_stride != 0u) ? args.out_stride : args.n_cols;
    const uint64_t off = static_cast<uint64_t>(m) * stride + tile_col;
    hix2_kir::kir_unrot_out_128_tile<false>(
        args.in_va, args.out_va, nullptr, off, tile_col, args.row_off, args.seed, args.is_f32, lane);
}

#define v5_scale_to_f16 hix2_v5_scale_to_f16

// ---------------------------------------------------------------------------
// 3. Zero-LDS Decode GEMV A8 (R_GROUP=64 uniform blocks, sdot4, plain8 + 2/3/4b)
// ---------------------------------------------------------------------------

template <uint32_t V>
struct Hix2NmTag {
    static constexpr uint32_t value = V;
};

template <bool UseSlc, bool SplitK = false, uint32_t CtaSk = 1u, bool ConvSilu = false, typename ArgsT = Hix2V5GemvA8Args>
__device__ __forceinline__ void hix2_v5_gemv_a8_impl(const ArgsT& args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t sub_tid = (CtaSk > 1u) ? (tid & 63u) : tid;
    const uint32_t g = static_cast<uint32_t>(blockIdx.x);
    bool is_routed = false;
    if constexpr (!ConvSilu) {
        is_routed = (args.router_ids_va != 0ull);
    }
    if constexpr (SplitK) {
        if (is_routed) return;
    }
    constexpr bool HasSplitK = SplitK || (CtaSk > 1u);
    const uint32_t split_k = (CtaSk > 1u) ? CtaSk : (SplitK ? static_cast<uint32_t>(gridDim.z) : 1u);
    const uint32_t sk_idx = (CtaSk > 1u) ? (tid >> 6) : (SplitK ? static_cast<uint32_t>(blockIdx.z) : 0u);

    uint32_t m_base = 0u;
    uint32_t n_m = 1u;
    uint32_t pid = 0u;
    G_CPTR(Hix2Hi2V5Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(args.desc_va);

    if constexpr (!ConvSilu) {
        if (is_routed) {
            pid = static_cast<uint32_t>(blockIdx.y);
            if (pid >= args.m_tokens) return;
            const uint32_t eid = reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va)[pid] % args.expert_mod;
            desc = &desc[eid];
            m_base = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
            n_m = 1u;
        } else {
            m_base = static_cast<uint32_t>(blockIdx.y) * 4u;
            if (m_base >= args.m_tokens) return;
            const uint32_t rem_m = args.m_tokens - m_base;
            n_m = (rem_m < 4u) ? rem_m : 4u;
        }
    } else {
        m_base = static_cast<uint32_t>(blockIdx.y) * 4u;
        if (m_base >= args.m_tokens) return;
        const uint32_t rem_m = args.m_tokens - m_base;
        n_m = (rem_m < 4u) ? rem_m : 4u;
    }

    const uint32_t r_total = desc->r_total;
    const uint32_t row = g * 64u + sub_tid;
    if constexpr (CtaSk == 1u) {
        if (row >= r_total) return;
    }

    const uint32_t k_cols = desc->k_cols;
    const uint32_t nb = hix2_readfirst_u32(
        static_cast<uint32_t>(reinterpret_cast<G_CPTR(uint8_t)>(desc->block_nbits_va)[g]));
    const uint32_t blk_off = hix2_readfirst_u32(
        reinterpret_cast<G_CPTR(uint32_t)>(desc->block_off_va)[g]);
    G_CPTR(uint32_t) __restrict__ w_blk = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va) + blk_off;

    G_CPTR(int32_t) __restrict__ x_i8 = reinterpret_cast<G_CPTR(int32_t)>(
        reinterpret_cast<G_CPTR(int8_t)>(args.x_i8_va) + static_cast<uint64_t>(m_base) * k_cols);
    G_CPTR(float) __restrict__ x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);

    int32_t acc0 = 0;
    int32_t acc1 = 0;
    int32_t acc2 = 0;
    int32_t acc3 = 0;

    if (nb == 8u) {
        const uint32_t n_it = k_cols >> 4;
        const uint32_t lo = HasSplitK ? (n_it * sk_idx) / split_k : 0u;
        const uint32_t hi = HasSplitK ? (n_it * (sk_idx + 1u)) / split_k : n_it;
        G_CPTR(uint4) __restrict__ x_v4 = reinterpret_cast<G_CPTR(uint4)>(x_i8);
        if (n_m == 1u) {
            uint32_t wi = lo;
            for (; wi + 2u <= hi; wi += 2u) {
                const uint32_t bw0 = wi * 4u;
                const uint32_t bw1 = bw0 + 4u;
                const int32_t w0 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(bw0 + 0u) * 64u + sub_tid));
                const int32_t w1 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(bw0 + 1u) * 64u + sub_tid));
                const int32_t w2 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(bw0 + 2u) * 64u + sub_tid));
                const int32_t w3 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(bw0 + 3u) * 64u + sub_tid));
                const int32_t w4 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(bw1 + 0u) * 64u + sub_tid));
                const int32_t w5 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(bw1 + 1u) * 64u + sub_tid));
                const int32_t w6 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(bw1 + 2u) * 64u + sub_tid));
                const int32_t w7 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(bw1 + 3u) * 64u + sub_tid));
                const uint4 x0 = x_v4[wi];
                const uint4 x1 = x_v4[wi + 1u];
                acc0 = sdot4_i8(w0, static_cast<int32_t>(x0.x), acc0);
                acc0 = sdot4_i8(w1, static_cast<int32_t>(x0.y), acc0);
                acc0 = sdot4_i8(w2, static_cast<int32_t>(x0.z), acc0);
                acc0 = sdot4_i8(w3, static_cast<int32_t>(x0.w), acc0);
                acc0 = sdot4_i8(w4, static_cast<int32_t>(x1.x), acc0);
                acc0 = sdot4_i8(w5, static_cast<int32_t>(x1.y), acc0);
                acc0 = sdot4_i8(w6, static_cast<int32_t>(x1.z), acc0);
                acc0 = sdot4_i8(w7, static_cast<int32_t>(x1.w), acc0);
            }
            if (wi < hi) {
                const uint32_t base_w = wi * 4u;
                const int32_t w0 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(base_w + 0u) * 64u + sub_tid));
                const int32_t w1 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(base_w + 1u) * 64u + sub_tid));
                const int32_t w2 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(base_w + 2u) * 64u + sub_tid));
                const int32_t w3 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(base_w + 3u) * 64u + sub_tid));
                const uint4 x0 = x_v4[wi];
                acc0 = sdot4_i8(w0, static_cast<int32_t>(x0.x), acc0);
                acc0 = sdot4_i8(w1, static_cast<int32_t>(x0.y), acc0);
                acc0 = sdot4_i8(w2, static_cast<int32_t>(x0.z), acc0);
                acc0 = sdot4_i8(w3, static_cast<int32_t>(x0.w), acc0);
            }
        } else {
            auto run_nb8 = [&](auto nm_tag) {
                constexpr uint32_t kNm = decltype(nm_tag)::value;
                int32_t accs[kNm] = { 0 };
                if constexpr (kNm > 0u) accs[0] = acc0;
                if constexpr (kNm > 1u) accs[1] = acc1;
                if constexpr (kNm > 2u) accs[2] = acc2;
                if constexpr (kNm > 3u) accs[3] = acc3;
                for (uint32_t wi = lo; wi < hi; ++wi) {
                    const uint32_t base_w = wi * 4u;
                    const int32_t w0 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(base_w + 0u) * 64u + sub_tid));
                    const int32_t w1 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(base_w + 1u) * 64u + sub_tid));
                    const int32_t w2 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(base_w + 2u) * 64u + sub_tid));
                    const int32_t w3 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(base_w + 3u) * 64u + sub_tid));
                    uint4 xs[kNm];
                    #pragma unroll
                    for (uint32_t m = 0u; m < kNm; ++m) {
                        xs[m] = x_v4[m * n_it + wi];
                    }
                    #pragma unroll
                    for (uint32_t m = 0u; m < kNm; ++m) {
                        accs[m] = sdot4_i8(w0, static_cast<int32_t>(xs[m].x), accs[m]);
                        accs[m] = sdot4_i8(w1, static_cast<int32_t>(xs[m].y), accs[m]);
                        accs[m] = sdot4_i8(w2, static_cast<int32_t>(xs[m].z), accs[m]);
                        accs[m] = sdot4_i8(w3, static_cast<int32_t>(xs[m].w), accs[m]);
                    }
                }
                if constexpr (kNm > 0u) acc0 = accs[0];
                if constexpr (kNm > 1u) acc1 = accs[1];
                if constexpr (kNm > 2u) acc2 = accs[2];
                if constexpr (kNm > 3u) acc3 = accs[3];
            };
            if (n_m == 4u) {
                run_nb8(Hix2NmTag<4u>{});
            } else if (n_m == 2u) {
                run_nb8(Hix2NmTag<2u>{});
            } else {
                run_nb8(Hix2NmTag<3u>{});
            }
        }
    } else if (nb == 4u) {
        const uint32_t nw = k_cols >> 3;
        const uint32_t lo = HasSplitK ? (nw * sk_idx) / split_k : 0u;
        const uint32_t hi = HasSplitK ? (nw * (sk_idx + 1u)) / split_k : nw;
        const uint32_t cb0 = desc->cb4_i8[0];
        const uint32_t cb1 = desc->cb4_i8[1];
        const uint32_t cb2 = desc->cb4_i8[2];
        const uint32_t cb3 = desc->cb4_i8[3];
        G_CPTR(uint2) __restrict__ x_v2 = reinterpret_cast<G_CPTR(uint2)>(x_i8);
        auto run_nb4 = [&](auto nm_tag) {
            constexpr uint32_t kNm = decltype(nm_tag)::value;
            int32_t accs[kNm] = { 0 };
            if constexpr (kNm > 0u) accs[0] = acc0;
            if constexpr (kNm > 1u) accs[1] = acc1;
            if constexpr (kNm > 2u) accs[2] = acc2;
            if constexpr (kNm > 3u) accs[3] = acc3;
            uint32_t wi = lo;
            for (; wi + 4u <= hi; wi += 4u) {
                const uint32_t w0 = hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(wi + 0u) * 64u + sub_tid);
                const uint32_t w1 = hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(wi + 1u) * 64u + sub_tid);
                const uint32_t w2 = hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(wi + 2u) * 64u + sub_tid);
                const uint32_t w3 = hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(wi + 3u) * 64u + sub_tid);
                uint2 xs[kNm][4];
                #pragma unroll
                for (uint32_t m = 0u; m < kNm; ++m) {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        xs[m][j] = x_v2[m * nw + wi + j];
                    }
                }
                const uint32_t ws[4] = { w0, w1, w2, w3 };
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    uint32_t q0, q1;
                    hix2_v5_unpack_i4_2(ws[j], cb0, cb1, cb2, cb3, q0, q1);
                    #pragma unroll
                    for (uint32_t m = 0u; m < kNm; ++m) {
                        accs[m] = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xs[m][j].x), accs[m]);
                        accs[m] = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xs[m][j].y), accs[m]);
                    }
                }
            }
            for (; wi < hi; ++wi) {
                const uint32_t w = hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(wi) * 64u + sub_tid);
                uint32_t q0, q1;
                hix2_v5_unpack_i4_2(w, cb0, cb1, cb2, cb3, q0, q1);
                #pragma unroll
                for (uint32_t m = 0u; m < kNm; ++m) {
                    const uint2 xm = x_v2[m * nw + wi];
                    accs[m] = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xm.x), accs[m]);
                    accs[m] = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xm.y), accs[m]);
                }
            }
            if constexpr (kNm > 0u) acc0 = accs[0];
            if constexpr (kNm > 1u) acc1 = accs[1];
            if constexpr (kNm > 2u) acc2 = accs[2];
            if constexpr (kNm > 3u) acc3 = accs[3];
        };
        if (n_m == 1u) {
            run_nb4(Hix2NmTag<1u>{});
        } else if (n_m == 4u) {
            run_nb4(Hix2NmTag<4u>{});
        } else if (n_m == 2u) {
            run_nb4(Hix2NmTag<2u>{});
        } else {
            run_nb4(Hix2NmTag<3u>{});
        }
    } else if (nb == 3u) {
        const uint32_t ng = k_cols >> 5;
        const uint32_t lo = HasSplitK ? (ng * sk_idx) / split_k : 0u;
        const uint32_t hi = HasSplitK ? (ng * (sk_idx + 1u)) / split_k : ng;
        const uint32_t cb3_pos = desc->cb3_i8_pos;
        const uint32_t cb3_neg = desc->cb3_i8_neg;
        G_CPTR(uint4) __restrict__ x_v4 = reinterpret_cast<G_CPTR(uint4)>(x_i8);
        const uint32_t x4_stride = k_cols >> 4;
        for (uint32_t gi = lo; gi < hi; ++gi) {
            const uint32_t w0 = hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(gi * 3u + 0u) * 64u + sub_tid);
            const uint32_t w1 = hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(gi * 3u + 1u) * 64u + sub_tid);
            const uint32_t w2 = hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(gi * 3u + 2u) * 64u + sub_tid);
            uint32_t q[8];
            hix2_v5_unpack_i3_8(w0, w1, w2, cb3_pos, cb3_neg, q);
            const uint4 xa0 = x_v4[gi * 2u + 0u];
            const uint4 xb0 = x_v4[gi * 2u + 1u];
            acc0 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(xa0.x), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(xa0.y), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(xa0.z), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(xa0.w), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[4]), static_cast<int32_t>(xb0.x), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[5]), static_cast<int32_t>(xb0.y), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[6]), static_cast<int32_t>(xb0.z), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[7]), static_cast<int32_t>(xb0.w), acc0);
            if (n_m > 1u) {
                const uint4 xa1 = x_v4[1u * x4_stride + gi * 2u + 0u];
                const uint4 xb1 = x_v4[1u * x4_stride + gi * 2u + 1u];
                acc1 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(xa1.x), acc1);
                acc1 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(xa1.y), acc1);
                acc1 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(xa1.z), acc1);
                acc1 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(xa1.w), acc1);
                acc1 = sdot4_i8(static_cast<int32_t>(q[4]), static_cast<int32_t>(xb1.x), acc1);
                acc1 = sdot4_i8(static_cast<int32_t>(q[5]), static_cast<int32_t>(xb1.y), acc1);
                acc1 = sdot4_i8(static_cast<int32_t>(q[6]), static_cast<int32_t>(xb1.z), acc1);
                acc1 = sdot4_i8(static_cast<int32_t>(q[7]), static_cast<int32_t>(xb1.w), acc1);
            }
            if (n_m > 2u) {
                const uint4 xa2 = x_v4[2u * x4_stride + gi * 2u + 0u];
                const uint4 xb2 = x_v4[2u * x4_stride + gi * 2u + 1u];
                acc2 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(xa2.x), acc2);
                acc2 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(xa2.y), acc2);
                acc2 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(xa2.z), acc2);
                acc2 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(xa2.w), acc2);
                acc2 = sdot4_i8(static_cast<int32_t>(q[4]), static_cast<int32_t>(xb2.x), acc2);
                acc2 = sdot4_i8(static_cast<int32_t>(q[5]), static_cast<int32_t>(xb2.y), acc2);
                acc2 = sdot4_i8(static_cast<int32_t>(q[6]), static_cast<int32_t>(xb2.z), acc2);
                acc2 = sdot4_i8(static_cast<int32_t>(q[7]), static_cast<int32_t>(xb2.w), acc2);
            }
            if (n_m > 3u) {
                const uint4 xa3 = x_v4[3u * x4_stride + gi * 2u + 0u];
                const uint4 xb3 = x_v4[3u * x4_stride + gi * 2u + 1u];
                acc3 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(xa3.x), acc3);
                acc3 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(xa3.y), acc3);
                acc3 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(xa3.z), acc3);
                acc3 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(xa3.w), acc3);
                acc3 = sdot4_i8(static_cast<int32_t>(q[4]), static_cast<int32_t>(xb3.x), acc3);
                acc3 = sdot4_i8(static_cast<int32_t>(q[5]), static_cast<int32_t>(xb3.y), acc3);
                acc3 = sdot4_i8(static_cast<int32_t>(q[6]), static_cast<int32_t>(xb3.z), acc3);
                acc3 = sdot4_i8(static_cast<int32_t>(q[7]), static_cast<int32_t>(xb3.w), acc3);
            }
        }
    } else {
        const uint32_t nw = k_cols >> 4;
        const uint32_t lo = HasSplitK ? (nw * sk_idx) / split_k : 0u;
        const uint32_t hi = HasSplitK ? (nw * (sk_idx + 1u)) / split_k : nw;
        const uint32_t cb2_i8 = desc->cb2_i8;
        G_CPTR(uint4) __restrict__ x_v4 = reinterpret_cast<G_CPTR(uint4)>(x_i8);
        uint32_t wi = lo;
        for (; wi + 4u <= hi; wi += 4u) {
            const uint32_t w0 = hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(wi + 0u) * 64u + sub_tid);
            const uint32_t w1 = hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(wi + 1u) * 64u + sub_tid);
            const uint32_t w2 = hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(wi + 2u) * 64u + sub_tid);
            const uint32_t w3 = hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(wi + 3u) * 64u + sub_tid);
            const uint32_t ws[4] = { w0, w1, w2, w3 };
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                uint32_t q[4];
                hix2_v5_unpack_i2_4(ws[j], cb2_i8, q);
                const uint4 x0 = x_v4[wi + j];
                acc0 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(x0.x), acc0);
                acc0 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(x0.y), acc0);
                acc0 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(x0.z), acc0);
                acc0 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(x0.w), acc0);
                if (n_m > 1u) {
                    const uint4 x1 = x_v4[1u * nw + wi + j];
                    acc1 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(x1.x), acc1);
                    acc1 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(x1.y), acc1);
                    acc1 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(x1.z), acc1);
                    acc1 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(x1.w), acc1);
                }
                if (n_m > 2u) {
                    const uint4 x2 = x_v4[2u * nw + wi + j];
                    acc2 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(x2.x), acc2);
                    acc2 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(x2.y), acc2);
                    acc2 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(x2.z), acc2);
                    acc2 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(x2.w), acc2);
                }
                if (n_m > 3u) {
                    const uint4 x3 = x_v4[3u * nw + wi + j];
                    acc3 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(x3.x), acc3);
                    acc3 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(x3.y), acc3);
                    acc3 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(x3.z), acc3);
                    acc3 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(x3.w), acc3);
                }
            }
        }
        for (; wi < hi; ++wi) {
            const uint32_t w = hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(wi) * 64u + sub_tid);
            uint32_t q[4];
            hix2_v5_unpack_i2_4(w, cb2_i8, q);
            const uint4 x0 = x_v4[wi];
            acc0 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(x0.x), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(x0.y), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(x0.z), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(x0.w), acc0);
            if (n_m > 1u) {
                const uint4 x1 = x_v4[1u * nw + wi];
                acc1 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(x1.x), acc1);
                acc1 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(x1.y), acc1);
                acc1 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(x1.z), acc1);
                acc1 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(x1.w), acc1);
            }
            if (n_m > 2u) {
                const uint4 x2 = x_v4[2u * nw + wi];
                acc2 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(x2.x), acc2);
                acc2 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(x2.y), acc2);
                acc2 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(x2.z), acc2);
                acc2 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(x2.w), acc2);
            }
            if (n_m > 3u) {
                const uint4 x3 = x_v4[3u * nw + wi];
                acc3 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(x3.x), acc3);
                acc3 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(x3.y), acc3);
                acc3 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(x3.z), acc3);
                acc3 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(x3.w), acc3);
            }
        }
    }

    const uint64_t out_stride = static_cast<uint64_t>(args.out_stride);
    if constexpr (SplitK) {
        G_PTR(int32_t) __restrict__ part = reinterpret_cast<G_PTR(int32_t)>(args.out_va) +
                                           static_cast<uint64_t>(sk_idx) * args.m_tokens * out_stride;
        part[static_cast<uint64_t>(m_base + 0u) * out_stride + row] = acc0;
        if (n_m > 1u) part[static_cast<uint64_t>(m_base + 1u) * out_stride + row] = acc1;
        if (n_m > 2u) part[static_cast<uint64_t>(m_base + 2u) * out_stride + row] = acc2;
        if (n_m > 3u) part[static_cast<uint64_t>(m_base + 3u) * out_stride + row] = acc3;
        return;
    }
    if constexpr (CtaSk > 1u) {
        hix2_kir::kir_v5_cta_sk_reduce<CtaSk>(tid, sub_tid, sk_idx, n_m, acc0, acc1, acc2, acc3);
        if (sk_idx != 0u || row >= r_total) return;
    }

    const float rs = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va)[row];
    if constexpr (ConvSilu) {
        if (args.kernel_size != 4u) return;
        G_CPTR(uint16_t) cw = reinterpret_cast<G_CPTR(uint16_t)>(args.conv_w_va) + static_cast<uint64_t>(row) * 4u;
        const float w0 = hix2_h_bits2f(cw[0]);
        const float w1 = hix2_h_bits2f(cw[1]);
        const float w2 = hix2_h_bits2f(cw[2]);
        const float w3 = hix2_h_bits2f(cw[3]);
        G_PTR(uint16_t) __restrict__ out16 = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
        const int32_t accs[4] = { acc0, acc1, acc2, acc3 };
        if (args.batched_slots == 1u) {
            #pragma unroll
            for (uint32_t ti = 0u; ti < 4u; ++ti) {
                if (ti < n_m) {
                    const uint16_t x_b = v5_scale_to_f16(accs[ti], rs, x_sc[m_base + ti]);
                    G_PTR(uint16_t) st = reinterpret_cast<G_PTR(uint16_t)>(args.conv_state_vas[ti]) + static_cast<uint64_t>(row) * 3u;
                    const uint16_t h0 = st[0];
                    const uint16_t h1 = st[1];
                    const uint16_t h2 = st[2];
                    const float y = w0 * hix2_h_bits2f(h0) + w1 * hix2_h_bits2f(h1) +
                                    w2 * hix2_h_bits2f(h2) + w3 * hix2_h_bits2f(x_b);
                    const float act = y / (1.0f + expf(-y));
                    out16[(static_cast<uint64_t>(m_base) + ti) * out_stride + row] = hix2_f2h_bits(act);
                    if (args.update_state != 0u) {
                        st[0] = h1;
                        st[1] = h2;
                        st[2] = x_b;
                    }
                }
            }
        } else if (args.batched_slots == 2u) {
            G_CPTR(uint16_t) st_init = reinterpret_cast<G_CPTR(uint16_t)>(args.conv_state_vas[0]) + static_cast<uint64_t>(row) * 3u;
            uint16_t h0 = st_init[0];
            uint16_t h1 = st_init[1];
            uint16_t h2 = st_init[2];
            #pragma unroll
            for (uint32_t ti = 0u; ti < 4u; ++ti) {
                if (ti < n_m) {
                    const uint16_t x_b = v5_scale_to_f16(accs[ti], rs, x_sc[m_base + ti]);
                    const float y = w0 * hix2_h_bits2f(h0) + w1 * hix2_h_bits2f(h1) +
                                    w2 * hix2_h_bits2f(h2) + w3 * hix2_h_bits2f(x_b);
                    h0 = h1;
                    h1 = h2;
                    h2 = x_b;
                    const float act = y / (1.0f + expf(-y));
                    out16[(static_cast<uint64_t>(m_base) + ti) * out_stride + row] = hix2_f2h_bits(act);
                    if (args.update_state != 0u) {
                        G_PTR(uint16_t) st_w = reinterpret_cast<G_PTR(uint16_t)>(args.conv_state_vas[ti]) + static_cast<uint64_t>(row) * 3u;
                        st_w[0] = h0;
                        st_w[1] = h1;
                        st_w[2] = h2;
                    }
                }
            }
        } else {
            G_PTR(uint16_t) st = reinterpret_cast<G_PTR(uint16_t)>(args.conv_state_vas[0]) + static_cast<uint64_t>(row) * 3u;
            uint16_t h0 = st[0];
            uint16_t h1 = st[1];
            uint16_t h2 = st[2];
            #pragma unroll
            for (uint32_t ti = 0u; ti < 4u; ++ti) {
                if (ti < n_m) {
                    const uint16_t x_b = v5_scale_to_f16(accs[ti], rs, x_sc[m_base + ti]);
                    const float y = w0 * hix2_h_bits2f(h0) + w1 * hix2_h_bits2f(h1) +
                                    w2 * hix2_h_bits2f(h2) + w3 * hix2_h_bits2f(x_b);
                    h0 = h1;
                    h1 = h2;
                    h2 = x_b;
                    const float act = y / (1.0f + expf(-y));
                    out16[(static_cast<uint64_t>(m_base) + ti) * out_stride + row] = hix2_f2h_bits(act);
                }
            }
            if (args.update_state != 0u) {
                st[0] = h0;
                st[1] = h1;
                st[2] = h2;
            }
        }
        return;
    } else {
        const uint64_t out_row_base = is_routed ? static_cast<uint64_t>(pid) : static_cast<uint64_t>(m_base);

        if (args.out_f32 != 0u) {
            G_PTR(float) __restrict__ out32 = reinterpret_cast<G_PTR(float)>(args.out_va);
            out32[(out_row_base + 0ull) * out_stride + row] = static_cast<float>(acc0) * (rs * x_sc[m_base + 0u]);
            if (n_m > 1u) out32[(out_row_base + 1ull) * out_stride + row] = static_cast<float>(acc1) * (rs * x_sc[m_base + 1u]);
            if (n_m > 2u) out32[(out_row_base + 2ull) * out_stride + row] = static_cast<float>(acc2) * (rs * x_sc[m_base + 2u]);
            if (n_m > 3u) out32[(out_row_base + 3ull) * out_stride + row] = static_cast<float>(acc3) * (rs * x_sc[m_base + 3u]);
        } else {
            G_PTR(uint16_t) __restrict__ out16 = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
            const float xs0 = x_sc[m_base + 0u];
            out16[(out_row_base + 0ull) * out_stride + row] = v5_scale_to_f16(acc0, rs, xs0);
            if (n_m > 1u) out16[(out_row_base + 1ull) * out_stride + row] = v5_scale_to_f16(acc1, rs, x_sc[m_base + 1u]);
            if (n_m > 2u) out16[(out_row_base + 2ull) * out_stride + row] = v5_scale_to_f16(acc2, rs, x_sc[m_base + 2u]);
            if (n_m > 3u) out16[(out_row_base + 3ull) * out_stride + row] = v5_scale_to_f16(acc3, rs, x_sc[m_base + 3u]);
        }
    }
}


template <bool UseSlc, uint32_t CtaSk, bool ConvSilu, typename ArgsT>
__device__ __forceinline__ void hix2_v5_gemv_a8_multi8_impl(
    const ArgsT& args,
    G_CPTR(Hix2Hi2V5Desc) desc,
    uint32_t count,
    uint32_t x_lo,
    uint32_t x_hi,
    uint32_t op_lo,
    uint32_t op_hi) {
    if (count == 0u || count > 8u) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t sub_tid = (CtaSk > 1u) ? (tid & 63u) : tid;
    const uint32_t g = static_cast<uint32_t>(blockIdx.x);
    const uint32_t sk_idx = (CtaSk > 1u) ? (tid >> 6) : 0u;

    const uint32_t r_total = desc->r_total;
    const uint32_t row = g * 64u + sub_tid;
    if constexpr (CtaSk == 1u) {
        if (row >= r_total) return;
    }

    const uint32_t k_cols = desc->k_cols;
    const uint32_t nb = hix2_readfirst_u32(
        static_cast<uint32_t>(reinterpret_cast<G_CPTR(uint8_t)>(desc->block_nbits_va)[g]));
    const uint32_t blk_off = hix2_readfirst_u32(
        reinterpret_cast<G_CPTR(uint32_t)>(desc->block_off_va)[g]);
    G_CPTR(uint32_t) __restrict__ w_blk = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va) + blk_off;
    G_CPTR(int8_t) __restrict__ x_i8_base = reinterpret_cast<G_CPTR(int8_t)>(args.x_i8_va);
    G_CPTR(float) __restrict__ x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);

    auto get_xrow = [&](uint32_t m) __attribute__((always_inline)) -> uint32_t {
        return (((m < 4u) ? x_lo : x_hi) >> ((m & 3u) * 8u)) & 0xffu;
    };
    auto get_op = [&](uint32_t m) __attribute__((always_inline)) -> uint32_t {
        return (((m < 4u) ? op_lo : op_hi) >> ((m & 3u) * 8u)) & 0xffu;
    };

    int32_t acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };

    auto run_nb8 = [&]() {
        const uint32_t n_it = k_cols >> 4;
        const uint32_t lo = (CtaSk > 1u) ? (n_it * sk_idx) / CtaSk : 0u;
        const uint32_t hi = (CtaSk > 1u) ? (n_it * (sk_idx + 1u)) / CtaSk : n_it;
        G_CPTR(uint4) __restrict__ x_v4 = reinterpret_cast<G_CPTR(uint4)>(x_i8_base);
        for (uint32_t wi = lo; wi < hi; ++wi) {
            const uint32_t base_w = wi * 4u;
            const int32_t w0 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(base_w + 0u) * 64u + sub_tid));
            const int32_t w1 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(base_w + 1u) * 64u + sub_tid));
            const int32_t w2 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(base_w + 2u) * 64u + sub_tid));
            const int32_t w3 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(base_w + 3u) * 64u + sub_tid));
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < count) {
                    const uint4 xm = x_v4[get_xrow(m) * n_it + wi];
                    acc[m] = sdot4_i8(w0, static_cast<int32_t>(xm.x), acc[m]);
                    acc[m] = sdot4_i8(w1, static_cast<int32_t>(xm.y), acc[m]);
                    acc[m] = sdot4_i8(w2, static_cast<int32_t>(xm.z), acc[m]);
                    acc[m] = sdot4_i8(w3, static_cast<int32_t>(xm.w), acc[m]);
                }
            }
        }
    };

    auto run_nb4 = [&]() {
        const uint32_t nw = k_cols >> 3;
        const uint32_t lo = (CtaSk > 1u) ? (nw * sk_idx) / CtaSk : 0u;
        const uint32_t hi = (CtaSk > 1u) ? (nw * (sk_idx + 1u)) / CtaSk : nw;
        const uint32_t cb0 = desc->cb4_i8[0];
        const uint32_t cb1 = desc->cb4_i8[1];
        const uint32_t cb2 = desc->cb4_i8[2];
        const uint32_t cb3 = desc->cb4_i8[3];
        G_CPTR(uint2) __restrict__ x_v2 = reinterpret_cast<G_CPTR(uint2)>(x_i8_base);
        for (uint32_t wi = lo; wi < hi; ++wi) {
            const uint32_t w = hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(wi) * 64u + sub_tid);
            uint32_t q0, q1;
            hix2_v5_unpack_i4_2(w, cb0, cb1, cb2, cb3, q0, q1);
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < count) {
                    const uint2 xm = x_v2[get_xrow(m) * nw + wi];
                    acc[m] = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xm.x), acc[m]);
                    acc[m] = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xm.y), acc[m]);
                }
            }
        }
    };

    auto run_nb3 = [&]() {
        const uint32_t ng = k_cols >> 5;
        const uint32_t lo = (CtaSk > 1u) ? (ng * sk_idx) / CtaSk : 0u;
        const uint32_t hi = (CtaSk > 1u) ? (ng * (sk_idx + 1u)) / CtaSk : ng;
        const uint32_t cb3_pos = desc->cb3_i8_pos;
        const uint32_t cb3_neg = desc->cb3_i8_neg;
        G_CPTR(uint4) __restrict__ x_v4 = reinterpret_cast<G_CPTR(uint4)>(x_i8_base);
        const uint32_t x4_stride = k_cols >> 4;
        for (uint32_t gi = lo; gi < hi; ++gi) {
            const uint32_t w0 = hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(gi * 3u + 0u) * 64u + sub_tid);
            const uint32_t w1 = hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(gi * 3u + 1u) * 64u + sub_tid);
            const uint32_t w2 = hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(gi * 3u + 2u) * 64u + sub_tid);
            uint32_t q[8];
            hix2_v5_unpack_i3_8(w0, w1, w2, cb3_pos, cb3_neg, q);
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < count) {
                    const uint32_t base_m = get_xrow(m) * x4_stride + gi * 2u;
                    const uint4 xa = x_v4[base_m + 0u];
                    const uint4 xb = x_v4[base_m + 1u];
                    acc[m] = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(xa.x), acc[m]);
                    acc[m] = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(xa.y), acc[m]);
                    acc[m] = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(xa.z), acc[m]);
                    acc[m] = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(xa.w), acc[m]);
                    acc[m] = sdot4_i8(static_cast<int32_t>(q[4]), static_cast<int32_t>(xb.x), acc[m]);
                    acc[m] = sdot4_i8(static_cast<int32_t>(q[5]), static_cast<int32_t>(xb.y), acc[m]);
                    acc[m] = sdot4_i8(static_cast<int32_t>(q[6]), static_cast<int32_t>(xb.z), acc[m]);
                    acc[m] = sdot4_i8(static_cast<int32_t>(q[7]), static_cast<int32_t>(xb.w), acc[m]);
                }
            }
        }
    };

    auto run_nb2 = [&]() {
        const uint32_t nw = k_cols >> 4;
        const uint32_t lo = (CtaSk > 1u) ? (nw * sk_idx) / CtaSk : 0u;
        const uint32_t hi = (CtaSk > 1u) ? (nw * (sk_idx + 1u)) / CtaSk : nw;
        const uint32_t cb2_i8 = desc->cb2_i8;
        G_CPTR(uint4) __restrict__ x_v4 = reinterpret_cast<G_CPTR(uint4)>(x_i8_base);
        for (uint32_t wi = lo; wi < hi; ++wi) {
            const uint32_t w = hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(wi) * 64u + sub_tid);
            uint32_t q[4];
            hix2_v5_unpack_i2_4(w, cb2_i8, q);
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < count) {
                    const uint4 xm = x_v4[get_xrow(m) * nw + wi];
                    acc[m] = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(xm.x), acc[m]);
                    acc[m] = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(xm.y), acc[m]);
                    acc[m] = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(xm.z), acc[m]);
                    acc[m] = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(xm.w), acc[m]);
                }
            }
        }
    };

    if (nb == 8u) {
        run_nb8();
    } else if (nb == 4u) {
        run_nb4();
    } else if (nb == 3u) {
        run_nb3();
    } else {
        run_nb2();
    }

    if constexpr (CtaSk > 1u) {
        hix2_kir::kir_v5_cta_sk_reduce<CtaSk>(tid, sub_tid, sk_idx, count, acc);
        if (sk_idx != 0u || row >= r_total) return;
    }

    const float rs = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va)[row];
    const uint32_t out_stride = args.out_stride;
    if constexpr (ConvSilu) {
        if (args.kernel_size != 4u) return;
        G_CPTR(uint16_t) cw = reinterpret_cast<G_CPTR(uint16_t)>(args.conv_w_va) + static_cast<uint64_t>(row) * 4u;
        const float w0 = hix2_h_bits2f(cw[0]);
        const float w1 = hix2_h_bits2f(cw[1]);
        const float w2 = hix2_h_bits2f(cw[2]);
        const float w3 = hix2_h_bits2f(cw[3]);
        G_PTR(uint16_t) __restrict__ out16 = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
        G_PTR(uint16_t) st = reinterpret_cast<G_PTR(uint16_t)>(args.conv_state_vas[0]) + static_cast<uint64_t>(row) * 3u;
        uint16_t h0 = st[0];
        uint16_t h1 = st[1];
        uint16_t h2 = st[2];
        #pragma unroll
        for (uint32_t ti = 0u; ti < 8u; ++ti) {
            if (ti < count) {
                const uint32_t xi = get_xrow(ti);
                const uint32_t oi = get_op(ti);
                const uint16_t x_b = v5_scale_to_f16(acc[ti], rs, x_sc[xi]);
                const float y = w0 * hix2_h_bits2f(h0) + w1 * hix2_h_bits2f(h1) +
                                w2 * hix2_h_bits2f(h2) + w3 * hix2_h_bits2f(x_b);
                h0 = h1;
                h1 = h2;
                h2 = x_b;
                const float act = y / (1.0f + expf(-y));
                out16[static_cast<uint64_t>(oi) * out_stride + row] = hix2_f2h_bits(act);
            }
        }
        if (args.update_state != 0u) {
            st[0] = h0;
            st[1] = h1;
            st[2] = h2;
        }
    } else {
        if (args.out_f32 != 0u) {
            G_PTR(float) __restrict__ out32 = reinterpret_cast<G_PTR(float)>(args.out_va);
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < count) {
                    const uint32_t xi = get_xrow(m);
                    const uint32_t oi = get_op(m);
                    out32[static_cast<uint64_t>(oi) * out_stride + row] =
                        static_cast<float>(acc[m]) * (rs * x_sc[xi]);
                }
            }
        } else {
            G_PTR(uint16_t) __restrict__ out16 = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < count) {
                    const uint32_t xi = get_xrow(m);
                    const uint32_t oi = get_op(m);
                    out16[static_cast<uint64_t>(oi) * out_stride + row] =
                        v5_scale_to_f16(acc[m], rs, x_sc[xi]);
                }
            }
        }
    }
}

template <bool UseSlc, uint32_t CtaSk>
__device__ __forceinline__ void hix2_v5_gemv_a8_grouped_entry(const Hix2V5GemvA8GroupedArgs& args) {
    const uint32_t uid = static_cast<uint32_t>(blockIdx.y);
    const uint32_t num_uniq = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(args.num_uniq_va));
    if (uid >= num_uniq) return;

    G_CPTR(Hix2MoeUniqueGroup) grp = reinterpret_cast<G_CPTR(Hix2MoeUniqueGroup)>(args.groups_va) + uid;
    const uint32_t eid = hix2_readfirst_u32(grp->eid);
    const uint32_t count = hix2_readfirst_u32(grp->count);
    const uint32_t xr_lo = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(&grp->xrow[0]));
    const uint32_t xr_hi = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(&grp->xrow[4]));
    const uint32_t op_lo = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(&grp->out_pid[0]));
    const uint32_t op_hi = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(&grp->out_pid[4]));
    const uint32_t x_lo = (args.x_is_pid != 0u) ? op_lo : xr_lo;
    const uint32_t x_hi = (args.x_is_pid != 0u) ? op_hi : xr_hi;
    G_CPTR(Hix2Hi2V5Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(args.desc_va) + eid;
    hix2_v5_gemv_a8_multi8_impl<UseSlc, CtaSk, false, Hix2V5GemvA8GroupedArgs>(
        args, desc, count, x_lo, x_hi, op_lo, op_hi);
}


// ---------------------------------------------------------------------------
// 4. Zero-LUT Prefill GEMM A8: BM={16,32,64}, BN=256 (4x64B), BK=128, NT=128 (sdot4 / wmma)
//    Dense (cta_info_va==0) and Routed MoE (cta_info_va!=0) unified!
// ---------------------------------------------------------------------------
template <int BM>
__device__ __forceinline__ void v5_gemm_step_mma(
    const int8_t* lds_buf,
    int step,
    int nrg,
    uint32_t lane,
    const uint32_t (&q)[2][4],
#if defined(HIX2_RDNA3)
    hix2_i32x8 (&acc)[BM / 16][4]
#else
    int32_t (&acc)[BM][2]
#endif
) {
    const uint32_t ustep = static_cast<uint32_t>(step);
#if defined(HIX2_RDNA3)
    constexpr int kMTiles = BM / 16;
    const uint32_t l16 = lane & 15u;
    const uint32_t sw_col = (ustep ^ (l16 & 7u)) * 16u;
    hix2_i32x4 b0, b1, b2, b3;
    hix2_wmma_split32_i8(q[0], lane, b0, b1);
    hix2_wmma_split32_i8(q[1], lane, b2, b3);
    #pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
        if (kMTiles == 1 || mi * 2 < nrg) {
            const uint4 av = *reinterpret_cast<const uint4*>(
                lds_buf + (static_cast<uint32_t>(mi) * 16u + l16) * kV5GemmBK + sw_col);
            const hix2_i32x4 a_tile = {
                static_cast<int>(av.x), static_cast<int>(av.y),
                static_cast<int>(av.z), static_cast<int>(av.w)};
            acc[mi][0] = hix2_wmma_i32_s8(a_tile, b0, acc[mi][0]);
            acc[mi][1] = hix2_wmma_i32_s8(a_tile, b1, acc[mi][1]);
            acc[mi][2] = hix2_wmma_i32_s8(a_tile, b2, acc[mi][2]);
            acc[mi][3] = hix2_wmma_i32_s8(a_tile, b3, acc[mi][3]);
        }
    }
#else
    (void)lane;
    constexpr int kRGs = BM / 8;
    #pragma unroll
    for (int rg = 0; rg < kRGs; ++rg) {
        if (rg < nrg) {
            #pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                const int m = rg * 8 + mi;
                const uint4 av = *reinterpret_cast<const uint4*>(
                    lds_buf + m * kV5GemmBK + ustep * 16u);
                int32_t c0 = acc[m][0];
                int32_t c1 = acc[m][1];
                c0 = sdot4_i8(static_cast<int32_t>(q[0][0]), static_cast<int32_t>(av.x), c0);
                c0 = sdot4_i8(static_cast<int32_t>(q[0][1]), static_cast<int32_t>(av.y), c0);
                c0 = sdot4_i8(static_cast<int32_t>(q[0][2]), static_cast<int32_t>(av.z), c0);
                c0 = sdot4_i8(static_cast<int32_t>(q[0][3]), static_cast<int32_t>(av.w), c0);
                c1 = sdot4_i8(static_cast<int32_t>(q[1][0]), static_cast<int32_t>(av.x), c1);
                c1 = sdot4_i8(static_cast<int32_t>(q[1][1]), static_cast<int32_t>(av.y), c1);
                c1 = sdot4_i8(static_cast<int32_t>(q[1][2]), static_cast<int32_t>(av.z), c1);
                c1 = sdot4_i8(static_cast<int32_t>(q[1][3]), static_cast<int32_t>(av.w), c1);
                acc[m][0] = c0;
                acc[m][1] = c1;
            }
        }
    }
#endif
}

template <bool SPLIT_K, int BM = 32, bool USE_SLC = false>
__device__ __forceinline__ void v5_gemm_a8_impl(Hix2V5GemmA8Args args) {
    static_assert(BM == 16 || BM == 32 || BM == 64, "BM must be 16, 32, or 64");
    const bool is_routed = (args.cta_info_va != 0ull);
    uint32_t bx = static_cast<uint32_t>(blockIdx.x);
    uint32_t by = static_cast<uint32_t>(blockIdx.y);
#if defined(HIX2_RDNA3)
    if (!is_routed) {
        constexpr uint32_t kRastM = 4u;
        const uint32_t gx = static_cast<uint32_t>(gridDim.x);
        const uint32_t gy = static_cast<uint32_t>(gridDim.y);
        if (gx > kRastM && gy > 1u) {
            const uint32_t lin = by * gx + bx;
            const uint32_t per_grp = kRastM * gy;
            const uint32_t grp = lin / per_grp;
            const uint32_t in_grp = lin - grp * per_grp;
            const uint32_t m_grp = grp * kRastM;
            const uint32_t m_rem = gx - m_grp;
            const uint32_t m_width = (m_rem < kRastM) ? m_rem : kRastM;
            const uint32_t n_idx = in_grp / m_width;
            const uint32_t m_off = in_grp - n_idx * m_width;
            bx = m_grp + m_off;
            by = (grp & 1u) ? (gy - 1u - n_idx) : n_idx;
        }
    }
#endif

    int32_t ci_start = 0;
    int32_t ci_count = 0;
    G_CPTR(Hix2Hi2V5Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(args.descs_va);

    if (is_routed) {
        const uint32_t num_ctas = *reinterpret_cast<G_CPTR(uint32_t)>(args.num_ctas_va);
        if (bx >= num_ctas) return;
        const Hix2MoeCtaInfo ci = reinterpret_cast<G_CPTR(Hix2MoeCtaInfo)>(args.cta_info_va)[bx];
        if (ci.count <= 0 || ci.eid < 0) return;
        ci_start = ci.start;
        ci_count = ci.count;
        const uint32_t eid = static_cast<uint32_t>(ci.eid) % args.expert_mod;
        desc = &desc[eid];
    } else {
        const uint32_t m_start = bx * static_cast<uint32_t>(BM);
        if (m_start >= args.pairs) return;
        const uint32_t rem = args.pairs - m_start;
        ci_start = static_cast<int32_t>(m_start);
        ci_count = static_cast<int32_t>((rem < static_cast<uint32_t>(BM)) ? rem : static_cast<uint32_t>(BM));
    }

    const uint32_t r_total = desc->r_total;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t g_r = (r_total + 63u) >> 6;
    if (by * 4u >= g_r) return;

    const int tid = static_cast<int>(threadIdx.x);
    const uint32_t wave = static_cast<uint32_t>(tid) >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid) & 31u;
    const uint32_t g = by * 4u + wave;
    const bool wave_active = (g < g_r);

    constexpr int kCPR = kV5GemmBK / 16;          // 8 uint4s/row
    constexpr int kNS = (BM * kCPR) / kV5GemmNT;  // 1 (BM=16), 2 (BM=32), or 4 (BM=64)
    __shared__ __attribute__((aligned(16))) int8_t lds_a[2][BM * kV5GemmBK];
    __shared__ int32_t sh_id[BM];
    __shared__ int32_t sh_xrow[BM];
    __shared__ float sh_xsc[BM];

    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    if (tid < BM) {
        int32_t pid = -1;
        if (tid < ci_count) {
            pid = is_routed
                ? reinterpret_cast<G_CPTR(int32_t)>(args.sorted_ids_va)[ci_start + tid]
                : (ci_start + tid);
        }
        const bool ok = (pid >= 0 && static_cast<uint32_t>(pid) < args.pairs);
        const int32_t xrow = ok
            ? static_cast<int32_t>((args.x_src_div > 1u) ? (static_cast<uint32_t>(pid) / args.x_src_div) : static_cast<uint32_t>(pid))
            : -1;
        sh_id[tid] = ok ? pid : -1;
        sh_xrow[tid] = xrow;
        if constexpr (!SPLIT_K) {
            sh_xsc[tid] = ok ? x_sc[xrow] : 0.0f;
        }
    }
    __syncthreads();

    uint32_t nb = 8u;
    G_CPTR(uint32_t) w_blk = nullptr;
    if (wave_active) {
        nb = hix2_readfirst_u32(
            static_cast<uint32_t>(reinterpret_cast<G_CPTR(uint8_t)>(desc->block_nbits_va)[g]));
        const uint32_t blk_off = hix2_readfirst_u32(
            reinterpret_cast<G_CPTR(uint32_t)>(desc->block_off_va)[g]);
        w_blk = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va) + blk_off;
    }
    const uint32_t cb2_i8 = desc->cb2_i8;
    const uint32_t cb3_pos = desc->cb3_i8_pos;
    const uint32_t cb3_neg = desc->cb3_i8_neg;
    const uint32_t cb4_0 = desc->cb4_i8[0];
    const uint32_t cb4_1 = desc->cb4_i8[1];
    const uint32_t cb4_2 = desc->cb4_i8[2];
    const uint32_t cb4_3 = desc->cb4_i8[3];

    const int nrg = hix2_readfirst_u32(static_cast<uint32_t>((ci_count + 7) >> 3));
    const int nrows = (BM < (nrg * 8)) ? BM : (nrg * 8);
    const int nchunks = static_cast<int>(k_cols) / kV5GemmBK;
    int ck_start = 0;
    int ck_end = nchunks;
    if constexpr (SPLIT_K) {
        const uint32_t bz = static_cast<uint32_t>(blockIdx.z);
        const uint32_t sk = args.split_k;
        const int ck_per = (nchunks + static_cast<int>(sk) - 1) / static_cast<int>(sk);
        ck_start = static_cast<int>(bz) * ck_per;
        const int cand = ck_start + ck_per;
        ck_end = (cand < nchunks) ? cand : nchunks;
    }

#if defined(HIX2_RDNA3)
    constexpr int kMTiles = BM / 16;
    hix2_i32x8 acc[kMTiles][4];
    #pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) acc[mi][ni] = hix2_i32x8{0, 0, 0, 0, 0, 0, 0, 0};
    }
#else
    constexpr int kRGs = BM / 8;
    int32_t acc[BM][2];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        acc[m][0] = 0;
        acc[m][1] = 0;
    }
#endif

    G_CPTR(int8_t) x_i8 = reinterpret_cast<G_CPTR(int8_t)>(args.x_i8_va);
    const uint32_t k_i64 = k_cols;

    auto load_x_elem = [&](int ck_idx, int i) -> uint4 {
        const int64_t k0 = static_cast<int64_t>(ck_idx) * kV5GemmBK;
        const int idx = tid + i * kV5GemmNT;
        const int r = idx / kCPR;
        const int ch = idx - r * kCPR;
        const int xrow = sh_xrow[r];
        if (xrow >= 0 && r < nrows) {
            return *reinterpret_cast<G_CPTR(uint4)>(
                x_i8 + static_cast<int64_t>(xrow) * static_cast<int64_t>(k_i64) + k0 + ch * 16);
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_x_elem = [&](uint4 v, int buf_idx, int i) {
        const int idx = tid + i * kV5GemmNT;
        const int r = idx / kCPR;
        const int ch = idx - r * kCPR;
#if defined(HIX2_RDNA3)
        const int sw_ch = ch ^ (r & 7);
#else
        const int sw_ch = ch;
#endif
        *reinterpret_cast<uint4*>(lds_a[buf_idx] + r * kV5GemmBK + sw_ch * 16) = v;
    };
    auto load_and_store_x_tile = [&](int ck_idx, int buf_idx) {
        if constexpr (kNS == 1) {
            store_x_elem(load_x_elem(ck_idx, 0), buf_idx, 0);
        } else if constexpr (kNS == 2) {
            const uint4 v0 = load_x_elem(ck_idx, 0);
            const uint4 v1 = load_x_elem(ck_idx, 1);
            store_x_elem(v0, buf_idx, 0);
            store_x_elem(v1, buf_idx, 1);
        } else {
            static_assert(kNS == 4, "Expected kNS == 1, 2, or 4");
            const uint4 v0 = load_x_elem(ck_idx, 0);
            const uint4 v1 = load_x_elem(ck_idx, 1);
            const uint4 v2 = load_x_elem(ck_idx, 2);
            const uint4 v3 = load_x_elem(ck_idx, 3);
            store_x_elem(v0, buf_idx, 0);
            store_x_elem(v1, buf_idx, 1);
            store_x_elem(v2, buf_idx, 2);
            store_x_elem(v3, buf_idx, 3);
        }
    };

    if (ck_start < ck_end) {
        load_and_store_x_tile(ck_start, 0);
        __syncthreads();
    }

    for (int ck = ck_start; ck < ck_end; ++ck) {
        const int buf = (ck - ck_start) & 1;
        const bool has_next_ck = (ck + 1 < ck_end);
        uint4 next_x0 = make_uint4(0u, 0u, 0u, 0u);
        if (has_next_ck) {
            if constexpr (BM == 16) {
                next_x0 = load_x_elem(ck + 1, 0);
            } else {
                load_and_store_x_tile(ck + 1, buf ^ 1);
            }
        }

        if (wave_active) {
            uint32_t w1_r0_save = 0u, w2_r0_save = 0u;
            uint32_t w1_r1_save = 0u, w2_r1_save = 0u;
            uint32_t pf4_0 = 0u, pf4_1 = 0u, pf4_2 = 0u, pf4_3 = 0u;
            if (nb == 4u) {
                const uint64_t step0_off = static_cast<uint64_t>(ck * 8) * 2u * 64u;
                pf4_0 = hix2_load_u32_slc<USE_SLC>(w_blk + step0_off + 0u + lane);
                pf4_1 = hix2_load_u32_slc<USE_SLC>(w_blk + step0_off + 64u + lane);
                pf4_2 = hix2_load_u32_slc<USE_SLC>(w_blk + step0_off + 32u + lane);
                pf4_3 = hix2_load_u32_slc<USE_SLC>(w_blk + step0_off + 96u + lane);
#if defined(HIX2_RDNA3)
            } else if (nb == 3u) {
                const uint64_t goff = static_cast<uint64_t>(ck * 4) * 3u * 64u;
                pf4_0 = hix2_load_u32_slc<USE_SLC>(w_blk + goff + 0u + lane);
                pf4_1 = hix2_load_u32_slc<USE_SLC>(w_blk + goff + 64u + lane);
                pf4_2 = hix2_load_u32_slc<USE_SLC>(w_blk + goff + 128u + lane);
                pf4_3 = hix2_load_u32_slc<USE_SLC>(w_blk + goff + 32u + lane);
                w1_r1_save = hix2_load_u32_slc<USE_SLC>(w_blk + goff + 96u + lane);
                w2_r1_save = hix2_load_u32_slc<USE_SLC>(w_blk + goff + 160u + lane);
            } else if (nb == 2u) {
                const uint64_t step0_off = static_cast<uint64_t>(ck * 8) * 64u;
                pf4_0 = hix2_load_u32_slc<USE_SLC>(w_blk + step0_off + lane);
                pf4_1 = hix2_load_u32_slc<USE_SLC>(w_blk + step0_off + 32u + lane);
#endif
            }
            #pragma unroll 1
            for (int step = 0; step < 8; ++step) {
                uint32_t q[2][4];
                if (nb == 4u) {
                    const uint32_t w0_r0 = pf4_0;
                    const uint32_t w1_r0 = pf4_1;
                    const uint32_t w0_r1 = pf4_2;
                    const uint32_t w1_r1 = pf4_3;
                    hix2_v5_unpack_i4_2(w0_r0, cb4_0, cb4_1, cb4_2, cb4_3, q[0][0], q[0][1]);
                    hix2_v5_unpack_i4_2(w1_r0, cb4_0, cb4_1, cb4_2, cb4_3, q[0][2], q[0][3]);
                    hix2_v5_unpack_i4_2(w0_r1, cb4_0, cb4_1, cb4_2, cb4_3, q[1][0], q[1][1]);
                    hix2_v5_unpack_i4_2(w1_r1, cb4_0, cb4_1, cb4_2, cb4_3, q[1][2], q[1][3]);
                    if (step + 1 < 8) {
                        const uint64_t next_off = static_cast<uint64_t>(ck * 8 + step + 1) * 2u * 64u;
                        pf4_0 = hix2_load_u32_slc<USE_SLC>(w_blk + next_off + 0u + lane);
                        pf4_1 = hix2_load_u32_slc<USE_SLC>(w_blk + next_off + 64u + lane);
                        pf4_2 = hix2_load_u32_slc<USE_SLC>(w_blk + next_off + 32u + lane);
                        pf4_3 = hix2_load_u32_slc<USE_SLC>(w_blk + next_off + 96u + lane);
                    }
                } else if (nb == 8u) {
                    const uint64_t step_off = static_cast<uint64_t>(ck * 8 + step) * 4u * 64u;
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        q[0][s] = hix2_load_u32_slc<USE_SLC>(w_blk + step_off + static_cast<uint64_t>(s) * 64u + lane);
                        q[1][s] = hix2_load_u32_slc<USE_SLC>(w_blk + step_off + static_cast<uint64_t>(s) * 64u + 32u + lane);
                    }
                } else if (nb == 3u) {
#if defined(HIX2_RDNA3)
                    if ((step & 1) == 0) {
                        const uint32_t w0_r0 = pf4_0;
                        w1_r0_save = pf4_1;
                        w2_r0_save = pf4_2;
                        const uint32_t w0_r1 = pf4_3;
                        hix2_v5_unpack_i3_4_lo(w0_r0, w1_r0_save, cb3_pos, cb3_neg, q[0]);
                        hix2_v5_unpack_i3_4_lo(w0_r1, w1_r1_save, cb3_pos, cb3_neg, q[1]);
                    } else {
                        hix2_v5_unpack_i3_4_hi(w1_r0_save, w2_r0_save, cb3_pos, cb3_neg, q[0]);
                        hix2_v5_unpack_i3_4_hi(w1_r1_save, w2_r1_save, cb3_pos, cb3_neg, q[1]);
                        if (step + 1 < 8) {
                            const uint32_t g3 = static_cast<uint32_t>(ck * 4 + ((step + 1) >> 1));
                            const uint64_t goff = static_cast<uint64_t>(g3 * 3u) * 64u;
                            pf4_0 = hix2_load_u32_slc<USE_SLC>(w_blk + goff + 0u + lane);
                            pf4_1 = hix2_load_u32_slc<USE_SLC>(w_blk + goff + 64u + lane);
                            pf4_2 = hix2_load_u32_slc<USE_SLC>(w_blk + goff + 128u + lane);
                            pf4_3 = hix2_load_u32_slc<USE_SLC>(w_blk + goff + 32u + lane);
                            w1_r1_save = hix2_load_u32_slc<USE_SLC>(w_blk + goff + 96u + lane);
                            w2_r1_save = hix2_load_u32_slc<USE_SLC>(w_blk + goff + 160u + lane);
                        }
                    }
#else
                    if ((step & 1) == 0) {
                        const uint32_t g3 = static_cast<uint32_t>(ck * 4 + (step >> 1));
                        const uint64_t goff = static_cast<uint64_t>(g3 * 3u) * 64u;
                        const uint32_t w0_r0 = hix2_load_u32_slc<USE_SLC>(w_blk + goff + 0u + lane);
                        w1_r0_save = hix2_load_u32_slc<USE_SLC>(w_blk + goff + 64u + lane);
                        w2_r0_save = hix2_load_u32_slc<USE_SLC>(w_blk + goff + 128u + lane);
                        const uint32_t w0_r1 = hix2_load_u32_slc<USE_SLC>(w_blk + goff + 32u + lane);
                        w1_r1_save = hix2_load_u32_slc<USE_SLC>(w_blk + goff + 96u + lane);
                        w2_r1_save = hix2_load_u32_slc<USE_SLC>(w_blk + goff + 160u + lane);
                        hix2_v5_unpack_i3_4_lo(w0_r0, w1_r0_save, cb3_pos, cb3_neg, q[0]);
                        hix2_v5_unpack_i3_4_lo(w0_r1, w1_r1_save, cb3_pos, cb3_neg, q[1]);
                    } else {
                        hix2_v5_unpack_i3_4_hi(w1_r0_save, w2_r0_save, cb3_pos, cb3_neg, q[0]);
                        hix2_v5_unpack_i3_4_hi(w1_r1_save, w2_r1_save, cb3_pos, cb3_neg, q[1]);
                    }
#endif
                } else {
#if defined(HIX2_RDNA3)
                    const uint32_t w0_r0 = pf4_0;
                    const uint32_t w0_r1 = pf4_1;
                    hix2_v5_unpack_i2_4(w0_r0, cb2_i8, q[0]);
                    hix2_v5_unpack_i2_4(w0_r1, cb2_i8, q[1]);
                    if (step + 1 < 8) {
                        const uint64_t next_off = static_cast<uint64_t>(ck * 8 + step + 1) * 64u;
                        pf4_0 = hix2_load_u32_slc<USE_SLC>(w_blk + next_off + lane);
                        pf4_1 = hix2_load_u32_slc<USE_SLC>(w_blk + next_off + 32u + lane);
                    }
#else
                    const uint64_t step_off = static_cast<uint64_t>(ck * 8 + step) * 64u;
                    const uint32_t w0_r0 = hix2_load_u32_slc<USE_SLC>(w_blk + step_off + lane);
                    const uint32_t w0_r1 = hix2_load_u32_slc<USE_SLC>(w_blk + step_off + 32u + lane);
                    hix2_v5_unpack_i2_4(w0_r0, cb2_i8, q[0]);
                    hix2_v5_unpack_i2_4(w0_r1, cb2_i8, q[1]);
#endif
                }
                v5_gemm_step_mma<BM>(lds_a[buf], step, nrg, lane, q, acc);
            }
        }
        if (has_next_ck) {
            if constexpr (BM == 16) {
                store_x_elem(next_x0, buf ^ 1, 0);
            }
            __syncthreads();
        }
    }

    if (!wave_active) return;

    const int64_t out_stride = static_cast<int64_t>(args.out_stride);
#if defined(HIX2_RDNA3)
    const uint32_t col16 = static_cast<uint32_t>(hix2_wmma_col(static_cast<int>(lane)));
    uint32_t rows[4];
    bool valid[4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        rows[ni] = g * 64u + static_cast<uint32_t>(ni) * 16u + col16;
        valid[ni] = (rows[ni] < r_total);
    }

    if constexpr (SPLIT_K) {
        G_PTR(int32_t) part = reinterpret_cast<G_PTR(int32_t)>(args.out_va)
            + static_cast<int64_t>(blockIdx.z) * static_cast<int64_t>(args.pairs) * out_stride;
        #pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) {
            if (kMTiles == 1 || mi * 2 < nrg) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = mi * 16 + hix2_wmma_row(static_cast<int>(lane), i);
                    const int32_t pid = sh_id[m];
                    if (pid >= 0) {
                        const int64_t roff = static_cast<int64_t>(pid) * out_stride;
                        #pragma unroll
                        for (int ni = 0; ni < 4; ++ni) {
                            if (valid[ni]) part[roff + rows[ni]] = acc[mi][ni][i];
                        }
                    }
                }
            }
        }
    } else {
        G_CPTR(float) rsc = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
        float sc[4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            sc[ni] = valid[ni] ? rsc[rows[ni]] : 0.0f;
        }
        if (args.out_f32 != 0u) {
            G_PTR(float) out32 = reinterpret_cast<G_PTR(float)>(args.out_va);
            #pragma unroll
            for (int mi = 0; mi < kMTiles; ++mi) {
                if (kMTiles == 1 || mi * 2 < nrg) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int m = mi * 16 + hix2_wmma_row(static_cast<int>(lane), i);
                        const int32_t pid = sh_id[m];
                        if (pid >= 0) {
                            const float xm = sh_xsc[m];
                            const int64_t roff = static_cast<int64_t>(pid) * out_stride;
                            #pragma unroll
                            for (int ni = 0; ni < 4; ++ni) {
                                if (valid[ni]) out32[roff + rows[ni]] = static_cast<float>(acc[mi][ni][i]) * (sc[ni] * xm);
                            }
                        }
                    }
                }
            }
        } else {
            G_PTR(uint16_t) out16 = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
            #pragma unroll
            for (int mi = 0; mi < kMTiles; ++mi) {
                if (kMTiles == 1 || mi * 2 < nrg) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int m = mi * 16 + hix2_wmma_row(static_cast<int>(lane), i);
                        const int32_t pid = sh_id[m];
                        if (pid >= 0) {
                            const float xm = sh_xsc[m];
                            const int64_t roff = static_cast<int64_t>(pid) * out_stride;
                            #pragma unroll
                            for (int ni = 0; ni < 4; ++ni) {
                                if (valid[ni]) out16[roff + rows[ni]] = v5_scale_to_f16(acc[mi][ni][i], sc[ni], xm);
                            }
                        }
                    }
                }
            }
        }
    }
#else
    const uint32_t row0 = g * 64u + lane;
    const uint32_t row1 = g * 64u + 32u + lane;
    const bool valid0 = (row0 < r_total);
    const bool valid1 = (row1 < r_total);

    if constexpr (SPLIT_K) {
        G_PTR(int32_t) part = reinterpret_cast<G_PTR(int32_t)>(args.out_va)
            + static_cast<int64_t>(blockIdx.z) * static_cast<int64_t>(args.pairs) * out_stride;
        #pragma unroll
        for (int rg = 0; rg < kRGs; ++rg) {
            if (rg < nrg) {
                #pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    const int m = rg * 8 + mi;
                    const int32_t pid = sh_id[m];
                    if (pid >= 0) {
                        const int64_t roff = static_cast<int64_t>(pid) * out_stride;
                        if (valid0) part[roff + row0] = acc[m][0];
                        if (valid1) part[roff + row1] = acc[m][1];
                    }
                }
            }
        }
    } else {
        G_CPTR(float) rsc = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
        const float sc0 = valid0 ? rsc[row0] : 0.0f;
        const float sc1 = valid1 ? rsc[row1] : 0.0f;
        if (args.out_f32 != 0u) {
            G_PTR(float) out32 = reinterpret_cast<G_PTR(float)>(args.out_va);
            #pragma unroll
            for (int rg = 0; rg < kRGs; ++rg) {
                if (rg < nrg) {
                    #pragma unroll
                    for (int mi = 0; mi < 8; ++mi) {
                        const int m = rg * 8 + mi;
                        const int32_t pid = sh_id[m];
                        if (pid >= 0) {
                            const float xm = sh_xsc[m];
                            const int64_t roff = static_cast<int64_t>(pid) * out_stride;
                            if (valid0) out32[roff + row0] = static_cast<float>(acc[m][0]) * (sc0 * xm);
                            if (valid1) out32[roff + row1] = static_cast<float>(acc[m][1]) * (sc1 * xm);
                        }
                    }
                }
            }
        } else {
            G_PTR(uint16_t) out16 = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
            #pragma unroll
            for (int rg = 0; rg < kRGs; ++rg) {
                if (rg < nrg) {
                    #pragma unroll
                    for (int mi = 0; mi < 8; ++mi) {
                        const int m = rg * 8 + mi;
                        const int32_t pid = sh_id[m];
                        if (pid >= 0) {
                            const float xm = sh_xsc[m];
                            const int64_t roff = static_cast<int64_t>(pid) * out_stride;
                            if (valid0) out16[roff + row0] = v5_scale_to_f16(acc[m][0], sc0, xm);
                            if (valid1) out16[roff + row1] = v5_scale_to_f16(acc[m][1], sc1, xm);
                        }
                    }
                }
            }
        }
    }
#endif
}

#include "hi2_v5_gemm_emit.hip"
