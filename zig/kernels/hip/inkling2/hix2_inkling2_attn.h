#pragma once

#include "hix2_abi.h"
#include "hix2_common.h"

__device__ __forceinline__ void hix2_inkling2_kv_prep_step(
    float x0,
    float h1,
    float h2,
    float h3,
    uint32_t pos,
    G_CPTR(float) w_ptr,
    G_CPTR(float) dyn_ptr,
    uint64_t d_off,
    G_CPTR(uint32_t) blk_tbl,
    uint32_t block_size,
    uint32_t window,
    uint32_t num_kv_heads,
    uint32_t kv_h,
    uint32_t head_dim,
    uint32_t channels,
    uint32_t ch,
    uint32_t d,
    uint32_t wave,
    uint32_t lane,
    uint32_t side,
    uint32_t is_dynamic,
    uint32_t kv_mode,
    float qk_clip,
    float rms_eps,
    G_PTR(uint8_t) kv_pool,
    float* lds_sq) {
    const float t1 = (pos >= 1u) ? h1 : 0.0f;
    const float t2 = (pos >= 2u) ? h2 : 0.0f;
    const float t3 = (pos >= 3u) ? h3 : 0.0f;

    float val;
    if (is_dynamic == 0u) {
        val = (x0 * w_ptr[ch * 4u + 3u] + t1 * w_ptr[ch * 4u + 2u] +
               t2 * w_ptr[ch * 4u + 1u] + t3 * w_ptr[ch * 4u + 0u] + x0) * rsqrtf(5.0f);
    } else {
        val = (x0 * (w_ptr[0u * channels + ch] + dyn_ptr[d_off + 0u]) +
               t1 * (w_ptr[1u * channels + ch] + dyn_ptr[d_off + 1u]) +
               t2 * (w_ptr[2u * channels + ch] + dyn_ptr[d_off + 2u]) +
               t3 * (w_ptr[3u * channels + ch] + dyn_ptr[d_off + 3u]) + x0) * (1.0f / 3.0f);
    }

    const float wsum = hix2_wave_sum_f32(val * val);
    __syncthreads();
    if (lane == 0u) lds_sq[wave] = wsum;
    __syncthreads();
    const float tot_sq = lds_sq[0] + lds_sq[1] + lds_sq[2] + lds_sq[3];
    const float mul = (side == 0u)
        ? fminf(1.0f, qk_clip / (sqrtf(tot_sq) + 1.0e-6f))
        : rsqrtf(tot_sq / static_cast<float>(head_dim) + rms_eps);
    const float norm_val = val * mul;

    const uint32_t eff_pos = (window > 0u) ? (pos & (window - 1u)) : pos;
    const uint32_t phys_blk = blk_tbl[eff_pos / block_size];
    const uint32_t slot = eff_pos % block_size;
    const uint64_t head_slot = ((static_cast<uint64_t>(phys_blk) * block_size + slot) * num_kv_heads + kv_h) * 2u + side;

    if (kv_mode == HIX2_KV_MODE_FP16) {
        reinterpret_cast<G_PTR(uint16_t)>(kv_pool)[head_slot * head_dim + d] = hix2_f2h_bits(norm_val);
    } else {
        const uint32_t rec_bytes_i8 = head_dim + 4u * (head_dim >> 5);
        G_PTR(uint8_t) rec = kv_pool + head_slot * rec_bytes_i8;
        hix2_kv_quant_group32_write(norm_val, wave, lane, head_dim, rec);
    }
}

__device__ __forceinline__ void hix2_inkling2_rel_attn_split_wave(
    G_CPTR(uint16_t) q_raw,
    G_CPTR(float) q_scale,
    G_CPTR(uint16_t) rel_raw,
    G_CPTR(float) rel_scale,
    G_CPTR(uint32_t) rel_proj_u32,
    G_CPTR(uint8_t) kv_pool,
    G_CPTR(uint32_t) blk_tbl,
    G_PTR(float) split_m,
    G_PTR(float) split_l,
    G_PTR(float) split_o,
    uint64_t split_slot,
    uint32_t tok_idx,
    uint32_t pos,
    uint32_t p_lo,
    uint32_t p_hi,
    uint32_t q_h,
    uint32_t num_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t d_rel,
    uint32_t rel_extent,
    uint32_t window,
    uint32_t kv_mode,
    uint32_t block_size,
    float qk_clip,
    float rel_clip,
    float log_alpha,
    float log_n_floor,
    uint32_t lane,
    uint32_t* rel_lds) {
    if (p_lo >= p_hi) {
        if (lane == 0u) {
            split_m[split_slot] = -1.0e30f;
            split_l[split_slot] = 0.0f;
        }
        for (int i = 0; i < 4; ++i) {
            split_o[split_slot * head_dim + lane * 4u + i] = 0.0f;
        }
        return;
    }

    const uint32_t groups = num_heads / num_kv_heads;
    const uint32_t kv_h = q_h / groups;
    const float tau = (window == 0u)
        ? (1.0f + log_alpha * logf(fmaxf(static_cast<float>(pos + 1u) / log_n_floor, 1.0f)))
        : 1.0f;

    const uint64_t q_off = (static_cast<uint64_t>(tok_idx) * num_heads + q_h) * head_dim + lane * 4u;
    const uint64_t qs_off = static_cast<uint64_t>(q_h) * head_dim + lane * 4u;
    float qf[4];
    float q_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        qf[i] = hix2_h_bits2f(q_raw[q_off + i]) * q_scale[qs_off + i];
        q_sq += qf[i] * qf[i];
    }
    const float q_clip_mul = fminf(1.0f, qk_clip / (sqrtf(hix2_wave_sum_f32(q_sq)) + 1.0e-6f));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float y = hix2_round_f16_f(qf[i] * q_clip_mul);
        if (window == 0u) y = hix2_round_f16_f(y * tau);
        qf[i] = y;
    }

    const uint64_t r_off = (static_cast<uint64_t>(tok_idx) * num_heads + q_h) * d_rel;
    const uint64_t rs_off = static_cast<uint64_t>(q_h) * d_rel;
    const float rv = (lane < d_rel) ? (hix2_h_bits2f(rel_raw[r_off + lane]) * rel_scale[rs_off + lane]) : 0.0f;
    const float r_clip_mul = fminf(1.0f, rel_clip / (sqrtf(hix2_wave_sum_f32(rv * rv)) + 1.0e-6f));
    float rv_norm = (lane < d_rel) ? hix2_round_f16_f(rv * r_clip_mul) : 0.0f;
    if (window == 0u && lane < d_rel) rv_norm = hix2_round_f16_f(rv_norm * tau);
    const float rv_hi = __shfl_xor(rv_norm, 1, HIX2_WAVE_SIZE);
    if ((lane & 1u) == 0u && (lane >> 1) < 8u) {
        rel_lds[lane >> 1] = hix2_pack_h2_bits(rv_norm, rv_hi);
    }
    __syncthreads();

    const float attn_scale = rsqrtf(static_cast<float>(head_dim));
    const uint32_t rec_bytes_i8 = head_dim + 4u * (head_dim >> 5);

    uint32_t q_p0 = 0u, q_p1 = 0u;
    int32_t q_i8x4 = 0;
    float q_sc_g = 0.0f;
    float q_fsum_g = 0.0f;
    if (kv_mode == HIX2_KV_MODE_FP16) {
        q_p0 = hix2_pack_h2_bits(qf[0], qf[1]);
        q_p1 = hix2_pack_h2_bits(qf[2], qf[3]);
    } else {
        const float amax = __builtin_bit_cast(float, hix2_group8_absmax_and_sum(qf[0], qf[1], qf[2], qf[3], q_fsum_g));
        q_sc_g = amax * (1.0f / 127.0f);
        const float q_inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        q_i8x4 = static_cast<int32_t>(hix2_pack_i8x4_from_f(qf[0], qf[1], qf[2], qf[3], q_inv));
    }

    float m_max = -1.0e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    const uint32_t g_idx = lane >> 3;
    const uint32_t sub_lane = lane & 7u;

    for (uint32_t p = p_lo; p < p_hi; ++p) {
        const uint32_t eff_p = (window > 0u) ? (p & (window - 1u)) : p;
        const uint32_t phys_blk = blk_tbl[eff_p / block_size];
        const uint32_t slot = eff_p % block_size;
        const uint64_t k_head_slot = ((static_cast<uint64_t>(phys_blk) * block_size + slot) * num_kv_heads + kv_h) * 2u;

        float dot_qk;
        if (kv_mode == HIX2_KV_MODE_FP16) {
            G_CPTR(uint32_t) k_u32 = reinterpret_cast<G_CPTR(uint32_t)>(
                reinterpret_cast<G_CPTR(uint16_t)>(kv_pool) + k_head_slot * head_dim);
            const uint32_t kp0 = k_u32[lane * 2u + 0u];
            const uint32_t kp1 = k_u32[lane * 2u + 1u];
            float d_part = 0.0f;
            d_part = hix2_dot2_u32(q_p0, kp0, d_part);
            d_part = hix2_dot2_u32(q_p1, kp1, d_part);
            dot_qk = hix2_wave_sum_f32(d_part);
        } else {
            G_CPTR(uint8_t) k_rec = kv_pool + k_head_slot * rec_bytes_i8;
            const int32_t k_i8x4 = reinterpret_cast<G_CPTR(int32_t)>(k_rec)[lane];
            const uint32_t k_meta = *reinterpret_cast<G_CPTR(uint32_t)>(k_rec + head_dim + g_idx * 4u);
            float k_sc, k_zp;
            hix2_unpack_h2_word(k_meta, k_sc, k_zp);
            int g_dot = sdot4_i8(q_i8x4, k_i8x4, 0);
            g_dot += __shfl_xor(g_dot, 4, HIX2_WAVE_SIZE);
            g_dot += __shfl_xor(g_dot, 2, HIX2_WAVE_SIZE);
            g_dot += __shfl_xor(g_dot, 1, HIX2_WAVE_SIZE);
            const float g_prod = (q_sc_g * k_sc) * static_cast<float>(g_dot);
            const float g_val = (sub_lane == 0u) ? fmaf(k_zp, q_fsum_g, g_prod) : 0.0f;
            dot_qk = hix2_wave_sum_f32(g_val);
        }

        float score = dot_qk * attn_scale;
        const uint32_t dist = pos - p;
        if (dist < rel_extent) {
            float rb_part = 0.0f;
            if (lane < (d_rel / 2u)) {
                const uint32_t r_w = rel_lds[lane];
                const uint32_t p_w = rel_proj_u32[static_cast<uint64_t>(dist) * (d_rel / 2u) + lane];
                rb_part = hix2_dot2_u32(r_w, p_w, 0.0f);
            }
            rb_part += __shfl_xor(rb_part, 1, HIX2_WAVE_SIZE);
            rb_part += __shfl_xor(rb_part, 2, HIX2_WAVE_SIZE);
            rb_part += __shfl_xor(rb_part, 4, HIX2_WAVE_SIZE);
            score += __shfl(rb_part, 0, HIX2_WAVE_SIZE);
        }

        const float new_m = fmaxf(m_max, score);
        const float alpha = (l_sum > 0.0f) ? hw_exp2_f32((m_max - new_m) * HIX2_LOG2E) : 0.0f;
        const float pv = hw_exp2_f32((score - new_m) * HIX2_LOG2E);
        l_sum = l_sum * alpha + pv;

        if (kv_mode == HIX2_KV_MODE_FP16) {
            G_CPTR(uint32_t) v_u32 = reinterpret_cast<G_CPTR(uint32_t)>(
                reinterpret_cast<G_CPTR(uint16_t)>(kv_pool) + (k_head_slot + 1u) * head_dim);
            const uint32_t vp0 = v_u32[lane * 2u + 0u];
            const uint32_t vp1 = v_u32[lane * 2u + 1u];
            o0 = fmaf(o0, alpha, pv * hix2_h_bits2f(static_cast<uint16_t>(vp0 & 0xFFFFu)));
            o1 = fmaf(o1, alpha, pv * hix2_h_bits2f(static_cast<uint16_t>(vp0 >> 16)));
            o2 = fmaf(o2, alpha, pv * hix2_h_bits2f(static_cast<uint16_t>(vp1 & 0xFFFFu)));
            o3 = fmaf(o3, alpha, pv * hix2_h_bits2f(static_cast<uint16_t>(vp1 >> 16)));
        } else {
            G_CPTR(uint8_t) v_rec = kv_pool + (k_head_slot + 1u) * rec_bytes_i8;
            const uint32_t v_i8x4 = reinterpret_cast<G_CPTR(uint32_t)>(v_rec)[lane];
            const uint32_t v_meta = *reinterpret_cast<G_CPTR(uint32_t)>(v_rec + head_dim + g_idx * 4u);
            float v_sc, v_zp;
            hix2_unpack_h2_word(v_meta, v_sc, v_zp);
            const float vv0 = static_cast<float>(static_cast<int8_t>(v_i8x4 & 0xFFu)) * v_sc + v_zp;
            const float vv1 = static_cast<float>(static_cast<int8_t>((v_i8x4 >> 8) & 0xFFu)) * v_sc + v_zp;
            const float vv2 = static_cast<float>(static_cast<int8_t>((v_i8x4 >> 16) & 0xFFu)) * v_sc + v_zp;
            const float vv3 = static_cast<float>(static_cast<int8_t>((v_i8x4 >> 24) & 0xFFu)) * v_sc + v_zp;
            o0 = fmaf(o0, alpha, pv * vv0);
            o1 = fmaf(o1, alpha, pv * vv1);
            o2 = fmaf(o2, alpha, pv * vv2);
            o3 = fmaf(o3, alpha, pv * vv3);
        }
        m_max = new_m;
    }

    if (lane == 0u) {
        split_m[split_slot] = m_max;
        split_l[split_slot] = l_sum;
    }
    const uint64_t out_base = split_slot * head_dim + lane * 4u;
    split_o[out_base + 0u] = o0;
    split_o[out_base + 1u] = o1;
    split_o[out_base + 2u] = o2;
    split_o[out_base + 3u] = o3;
}

__device__ __forceinline__ void hix2_inkling2_rel_attn_reduce(
    G_CPTR(float) split_m,
    G_CPTR(float) split_l,
    G_CPTR(float) split_o,
    G_CPTR(float) sinks,
    G_CPTR(uint16_t) gate_raw,
    G_PTR(uint16_t) out,
    uint64_t head_slot,
    uint32_t split_stride,
    uint32_t num_splits,
    uint32_t head_dim,
    uint32_t d) {
    float m_tot = sinks[head_slot];
    float l_tot = 1.0f;
    float o_tot = 0.0f;

    for (uint32_t s = 0u; s < num_splits; ++s) {
        const uint64_t ss = head_slot * split_stride + s;
        const float l_s = split_l[ss];
        if (l_s <= 0.0f) continue;
        const float m_s = split_m[ss];
        const float new_m = fmaxf(m_tot, m_s);
        const float a_tot = hw_exp2_f32((m_tot - new_m) * HIX2_LOG2E);
        const float a_s = hw_exp2_f32((m_s - new_m) * HIX2_LOG2E);
        l_tot = l_tot * a_tot + l_s * a_s;
        o_tot = o_tot * a_tot + split_o[ss * head_dim + d] * a_s;
        m_tot = new_m;
    }

    const uint64_t out_idx = head_slot * head_dim + d;
    const float g = 1.0f / (1.0f + hw_exp2_f32(-hix2_h_bits2f(gate_raw[out_idx]) * HIX2_LOG2E));
    out[out_idx] = hix2_f2h_bits((o_tot / l_tot) * g);
}
