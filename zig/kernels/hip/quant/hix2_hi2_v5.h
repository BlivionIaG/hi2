#pragma once

#include "hix2_fwht.h"

// ---------------------------------------------------------------------------
// HI2 v5.0 (hi2v5) Zero-LDS Register Unpack & Transform Primitives
// ---------------------------------------------------------------------------

__device__ __forceinline__ void hix2_v5_unpack_i2_4(
    const uint32_t w,
    const uint32_t cb2_i8,
    uint32_t (&q)[4]) {
    q[0] = hix2_v_perm_u32(cb2_i8, cb2_i8, w & 0x03030303u);
    q[1] = hix2_v_perm_u32(cb2_i8, cb2_i8, (w >> 2) & 0x03030303u);
    q[2] = hix2_v_perm_u32(cb2_i8, cb2_i8, (w >> 4) & 0x03030303u);
    q[3] = hix2_v_perm_u32(cb2_i8, cb2_i8, (w >> 6) & 0x03030303u);
}

__device__ __forceinline__ void hix2_v5_unpack_i3_8(
    const uint32_t w0,
    const uint32_t w1,
    const uint32_t w2,
    const uint32_t cb3_pos,
    const uint32_t cb3_neg,
    uint32_t (&q)[8]) {
    const uint32_t s0 = w0 & 0x07070707u;
    const uint32_t s1 = (w0 >> 3) & 0x07070707u;
    const uint32_t s2 = ((w0 >> 6) & 0x03030303u) | ((w1 & 0x01010101u) << 2);
    const uint32_t s3 = (w1 >> 1) & 0x07070707u;
    const uint32_t s4 = (w1 >> 4) & 0x07070707u;
    const uint32_t s5 = ((w1 >> 7) & 0x01010101u) | ((w2 & 0x03030303u) << 1);
    const uint32_t s6 = (w2 >> 2) & 0x07070707u;
    const uint32_t s7 = (w2 >> 5) & 0x07070707u;
    q[0] = hix2_v_perm_u32(cb3_neg, cb3_pos, s0);
    q[1] = hix2_v_perm_u32(cb3_neg, cb3_pos, s1);
    q[2] = hix2_v_perm_u32(cb3_neg, cb3_pos, s2);
    q[3] = hix2_v_perm_u32(cb3_neg, cb3_pos, s3);
    q[4] = hix2_v_perm_u32(cb3_neg, cb3_pos, s4);
    q[5] = hix2_v_perm_u32(cb3_neg, cb3_pos, s5);
    q[6] = hix2_v_perm_u32(cb3_neg, cb3_pos, s6);
    q[7] = hix2_v_perm_u32(cb3_neg, cb3_pos, s7);
}

__device__ __forceinline__ void hix2_v5_unpack_i3_4_lo(
    const uint32_t w0,
    const uint32_t w1,
    const uint32_t cb3_pos,
    const uint32_t cb3_neg,
    uint32_t (&q)[4]) {
    const uint32_t s0 = w0 & 0x07070707u;
    const uint32_t s1 = (w0 >> 3) & 0x07070707u;
    const uint32_t s2 = ((w0 >> 6) & 0x03030303u) | ((w1 & 0x01010101u) << 2);
    const uint32_t s3 = (w1 >> 1) & 0x07070707u;
    q[0] = hix2_v_perm_u32(cb3_neg, cb3_pos, s0);
    q[1] = hix2_v_perm_u32(cb3_neg, cb3_pos, s1);
    q[2] = hix2_v_perm_u32(cb3_neg, cb3_pos, s2);
    q[3] = hix2_v_perm_u32(cb3_neg, cb3_pos, s3);
}

__device__ __forceinline__ void hix2_v5_unpack_i3_4_hi(
    const uint32_t w1,
    const uint32_t w2,
    const uint32_t cb3_pos,
    const uint32_t cb3_neg,
    uint32_t (&q)[4]) {
    const uint32_t s4 = (w1 >> 4) & 0x07070707u;
    const uint32_t s5 = ((w1 >> 7) & 0x01010101u) | ((w2 & 0x03030303u) << 1);
    const uint32_t s6 = (w2 >> 2) & 0x07070707u;
    const uint32_t s7 = (w2 >> 5) & 0x07070707u;
    q[0] = hix2_v_perm_u32(cb3_neg, cb3_pos, s4);
    q[1] = hix2_v_perm_u32(cb3_neg, cb3_pos, s5);
    q[2] = hix2_v_perm_u32(cb3_neg, cb3_pos, s6);
    q[3] = hix2_v_perm_u32(cb3_neg, cb3_pos, s7);
}

__device__ __forceinline__ void hix2_v5_unpack_i4_2(
    const uint32_t w,
    const uint32_t cb0,
    const uint32_t cb1,
    const uint32_t cb2,
    const uint32_t cb3,
    uint32_t& q0,
    uint32_t& q1) {
    const uint32_t idx0 = w & 0x07070707u;
    const uint32_t lo0 = hix2_v_perm_u32(cb1, cb0, idx0);
    const uint32_t hi0 = hix2_v_perm_u32(cb3, cb2, idx0);
    const uint32_t sel0 = ((w >> 1) & 0x04040404u) | 0x03020100u;
    q0 = hix2_v_perm_u32(hi0, lo0, sel0);

    const uint32_t z1 = w >> 4;
    const uint32_t idx1 = z1 & 0x07070707u;
    const uint32_t lo1 = hix2_v_perm_u32(cb1, cb0, idx1);
    const uint32_t hi1 = hix2_v_perm_u32(cb3, cb2, idx1);
    const uint32_t sel1 = ((z1 >> 1) & 0x04040404u) | 0x03020100u;
    q1 = hix2_v_perm_u32(hi1, lo1, sel1);
}

__device__ __forceinline__ uint32_t hix2_v5_pack_i8x4(
    float v0, float v1, float v2, float v3, float inv) {
    return hix2_pack_i8x4_from_f(v0, v1, v2, v3, inv);
}

__device__ __forceinline__ uint16_t hix2_v5_scale_to_f16(
    int32_t acc,
    float rs,
    float xs) {
    float prod = static_cast<float>(acc) * (rs * xs);
    // Optimization barrier prevents LLVM from contracting acc1..3 / GEMM into
    // single-rounded v_fma_mixlo_f16 while leaving hoisted acc0 double-rounded
    // (v_mul_f32 + v_cvt_f16_f32), guaranteeing bitwise-identical chunked prefill.
    asm volatile("" : "+v"(prod));
    return hix2_f2h_bits(prod);
}

__device__ __forceinline__ void hix2_fwht_rot_in_256_512(
    float (&a)[4],
    uint32_t wave,
    uint32_t lane,
    uint32_t rot_in,
    float* lds_fwht_flat) {
    hix2_fwht128_wave32_regs(a, lane);
    if (rot_in >= 256u) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            lds_fwht_flat[wave * 128u + lane * 4u + static_cast<uint32_t>(i)] = a[i];
        }
        __syncthreads();
        const uint32_t p1 = wave ^ 1u;
        const bool hi1 = (wave & 1u) != 0u;
        constexpr float inv_sqrt2 = 0.7071067811865475f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float pv = lds_fwht_flat[p1 * 128u + lane * 4u + static_cast<uint32_t>(i)];
            a[i] = (hi1 ? (pv - a[i]) : (a[i] + pv)) * inv_sqrt2;
        }
    }
    if (rot_in == 512u) {
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            lds_fwht_flat[wave * 128u + lane * 4u + static_cast<uint32_t>(i)] = a[i];
        }
        __syncthreads();
        const uint32_t p2 = wave ^ 2u;
        const bool hi2 = (wave & 2u) != 0u;
        constexpr float inv_sqrt2 = 0.7071067811865475f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float pv = lds_fwht_flat[p2 * 128u + lane * 4u + static_cast<uint32_t>(i)];
            a[i] = (hi2 ? (pv - a[i]) : (a[i] + pv)) * inv_sqrt2;
        }
    }
    if (rot_in >= 256u) {
        __syncthreads();
    }
}

__device__ __forceinline__ void hix2_fwht_rot_in_256_512(
    float (&a)[4],
    uint32_t wave,
    uint32_t lane,
    uint32_t rot_in,
    float (*lds_fwht)[128]) {
    hix2_fwht_rot_in_256_512(a, wave, lane, rot_in, &lds_fwht[0][0]);
}

template <bool UseSlc>
__device__ __forceinline__ uint32_t hix2_load_u32_slc(
    G_CPTR(uint32_t) __restrict__ p) {
    if constexpr (UseSlc) {
        return __builtin_nontemporal_load(p);
    } else {
        return *p;
    }
}

__device__ __forceinline__ uint32_t hix2_load_u32_slc(
    G_CPTR(uint32_t) __restrict__ p,
    uint32_t use_slc) {
    return (use_slc != 0u) ? hix2_load_u32_slc<true>(p) : hix2_load_u32_slc<false>(p);
}

typedef uint32_t hix2_u32x4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ uint4 hix2_load_u4_slc(G_CPTR(uint4) __restrict__ p) {
    const hix2_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<G_CPTR(hix2_u32x4)>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ void hix2_v5_fwht_load_and_rot_tile(
    uint64_t x_va,
    G_CPTR(uint16_t) ics,
    uint32_t xrow,
    uint32_t t,
    uint32_t tiles,
    uint32_t wave,
    uint32_t lane,
    uint32_t k_cols,
    uint32_t rot_in,
    uint32_t sw_mode,
    uint32_t col_off,
    uint32_t seed,
    float gate_cap,
    float up_cap,
    float* lds_fwht_flat,
    float (&a)[4]) {
    if (t < tiles) {
        const uint32_t base_c = t * 128u + lane * 4u;
        if (sw_mode == HIX2_ACT_SWIGLU_NONE) {
            G_CPTR(uint16_t) xp = reinterpret_cast<G_CPTR(uint16_t)>(x_va) + static_cast<uint64_t>(xrow) * k_cols;
            const uint2 xv = *reinterpret_cast<G_CPTR(uint2)>(xp + base_c);
            hix2_unpack_h2_word(xv.x, a[0], a[1]);
            hix2_unpack_h2_word(xv.y, a[2], a[3]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t c = base_c + static_cast<uint32_t>(i);
                if (ics != nullptr) a[i] *= hix2_h_bits2f(ics[c]);
                a[i] *= hix2_rademacher_sign(seed, col_off + c);
            }
        } else {
            G_CPTR(uint16_t) gp = reinterpret_cast<G_CPTR(uint16_t)>(x_va) + static_cast<uint64_t>(xrow) * (2u * k_cols);
            G_CPTR(uint16_t) up = gp + k_cols;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t c = base_c + static_cast<uint32_t>(i);
                const float g = hix2_h_bits2f(gp[c]);
                const float u = hix2_h_bits2f(up[c]);
                const float sig = 1.0f / (1.0f + expf(-g));
                float v;
                if (sw_mode == HIX2_ACT_SWIGLU_SOFTCAPPED) {
                    v = hix2_round_f16_f((tanhf(g / gate_cap) * gate_cap) * sig *
                                         (tanhf(u / up_cap) * up_cap));
                } else {
                    float prod = (g * sig) * u;
                    // Prevent LLVM from fusing mul+cvt_f16 into single-rounded v_fma_mixlo_f16
                    // when sw_mode is specialized at compile time, keeping runtime-mode parity.
                    asm volatile("" : "+v"(prod));
                    v = hix2_round_f16_f(prod);
                }
                if (ics != nullptr) v *= hix2_h_bits2f(ics[c]);
                a[i] = v * hix2_rademacher_sign(seed, col_off + c);
            }
        }
    } else {
        a[0] = 0.0f;
        a[1] = 0.0f;
        a[2] = 0.0f;
        a[3] = 0.0f;
    }
    hix2_fwht_rot_in_256_512(a, wave, lane, rot_in, lds_fwht_flat);
}

template <bool CacheTiles = true>
__device__ __forceinline__ void hix2_v5_fwht_quant_row(
    uint64_t x_va,
    uint64_t inv_col_scale_va,
    uint64_t experts_desc_va,
    uint64_t router_ids_va,
    uint64_t out_i8_va,
    uint64_t out_sc_va,
    uint32_t pid,
    uint32_t x_src_div,
    uint32_t expert_mod,
    uint32_t k_cols,
    uint32_t rot_in,
    uint32_t sw_mode,
    uint32_t col_off,
    uint32_t seed,
    float gate_cap,
    float up_cap,
    float* lds_fwht_flat,
    float* s_am,
    float* lds_tiles = nullptr) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t xrow = (x_src_div > 1u) ? (pid / x_src_div) : pid;

    G_CPTR(uint16_t) ics = reinterpret_cast<G_CPTR(uint16_t)>(inv_col_scale_va);
    if (experts_desc_va != 0ull) {
        const uint32_t eid = reinterpret_cast<G_CPTR(uint32_t)>(router_ids_va)[pid] % expert_mod;
        G_CPTR(Hix2Hi2V5Desc) desc = &reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(experts_desc_va)[eid];
        ics = reinterpret_cast<G_CPTR(uint16_t)>(desc->inv_col_scale_va);
        col_off = desc->col_off;
        rot_in = static_cast<uint32_t>(desc->rot_in);
    }

    const uint32_t tiles = k_cols >> 7;
    auto load_and_rot_tile = [&](uint32_t t, float (&a)[4]) {
        hix2_v5_fwht_load_and_rot_tile(
            x_va, ics, xrow, t, tiles, wave, lane, k_cols, rot_in,
            sw_mode, col_off, seed, gate_cap, up_cap, lds_fwht_flat, a);
    };

    G_PTR(int8_t) row_out = reinterpret_cast<G_PTR(int8_t)>(out_i8_va) + static_cast<uint64_t>(pid) * k_cols;
    G_PTR(float) sc_out = reinterpret_cast<G_PTR(float)>(out_sc_va);

    float am = 0.0f;
    if (CacheTiles && tiles <= 32u) {
        float regs[4][4];
        #pragma unroll
        for (uint32_t slot = 0u; slot < 4u; ++slot) {
            if (slot * 8u < tiles) {
                const uint32_t t = slot * 8u + wave;
                load_and_rot_tile(t, regs[slot]);
                if (t < tiles) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        am = fmaxf(am, fabsf(regs[slot][i]));
                    }
                }
            }
        }
        am = hix2_wave_max_f32(am);
        if (lane == 0u) s_am[wave] = am;
        __syncthreads();

        float tok_am = s_am[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) tok_am = fmaxf(tok_am, s_am[i]);
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;

        #pragma unroll
        for (uint32_t slot = 0u; slot < 4u; ++slot) {
            if (slot * 8u < tiles) {
                const uint32_t t = slot * 8u + wave;
                if (t < tiles) {
                    const uint32_t base_c = t * 128u + lane * 4u;
                    *reinterpret_cast<G_PTR(uint32_t)>(row_out + base_c) =
                        hix2_v5_pack_i8x4(regs[slot][0], regs[slot][1], regs[slot][2], regs[slot][3], inv);
                }
            }
        }
        if (tid == 0u) sc_out[pid] = tok_am * (1.0f / 127.0f);
    } else if (lds_tiles != nullptr && tiles <= 32u && rot_in == 128u) {
        for (uint32_t t_base = 0u; t_base < tiles; t_base += 8u) {
            const uint32_t t = t_base + wave;
            float tmp[4];
            load_and_rot_tile(t, tmp);
            if (t < tiles) {
                *reinterpret_cast<float4*>(lds_tiles + t * 128u + lane * 4u) =
                    make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(tmp[i]));
            }
        }
        am = hix2_wave_max_f32(am);
        if (lane == 0u) s_am[wave] = am;
        __syncthreads();

        float tok_am = s_am[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) tok_am = fmaxf(tok_am, s_am[i]);
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;

        for (uint32_t t_base = 0u; t_base < tiles; t_base += 8u) {
            const uint32_t t = t_base + wave;
            if (t < tiles) {
                const float4 v = *reinterpret_cast<const float4*>(lds_tiles + t * 128u + lane * 4u);
                const uint32_t base_c = t * 128u + lane * 4u;
                *reinterpret_cast<G_PTR(uint32_t)>(row_out + base_c) =
                    hix2_v5_pack_i8x4(v.x, v.y, v.z, v.w, inv);
            }
        }
        if (tid == 0u) sc_out[pid] = tok_am * (1.0f / 127.0f);
    } else {
        for (uint32_t t_base = 0u; t_base < tiles; t_base += 8u) {
            const uint32_t t = t_base + wave;
            float tmp[4];
            load_and_rot_tile(t, tmp);
            if (t < tiles) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(tmp[i]));
            }
        }
        am = hix2_wave_max_f32(am);
        if (lane == 0u) s_am[wave] = am;
        __syncthreads();

        float tok_am = s_am[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) tok_am = fmaxf(tok_am, s_am[i]);
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;

        for (uint32_t t_base = 0u; t_base < tiles; t_base += 8u) {
            const uint32_t t = t_base + wave;
            float tmp[4];
            load_and_rot_tile(t, tmp);
            if (t < tiles) {
                const uint32_t base_c = t * 128u + lane * 4u;
                *reinterpret_cast<G_PTR(uint32_t)>(row_out + base_c) =
                    hix2_v5_pack_i8x4(tmp[0], tmp[1], tmp[2], tmp[3], inv);
            }
        }
        if (tid == 0u) sc_out[pid] = tok_am * (1.0f / 127.0f);
    }
}
