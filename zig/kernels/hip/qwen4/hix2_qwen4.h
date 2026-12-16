#pragma once

#include "hix2_common.h"
#include "hix2_wmma.h"

__device__ __forceinline__ void hix2_apply_partial_neox_rope_128(
    uint32_t tid,
    uint32_t pos,
    uint32_t rotary_dim,
    float rope_theta,
    float& x0,
    float& x1) {
    const uint32_t half = rotary_dim >> 1;
    if (tid < half) {
        const float freq = exp2f((-2.0f * static_cast<float>(tid) / static_cast<float>(rotary_dim)) * log2f(rope_theta));
        const float ang = static_cast<float>(pos) * freq;
        float sn = 0.0f;
        float cs = 0.0f;
        sincosf(ang, &sn, &cs);
        const float a = x0;
        const float b = x1;
        x0 = a * cs - b * sn;
        x1 = a * sn + b * cs;
    }
}

__device__ __forceinline__ uint32_t hix2_qwen4_mrope_pos(
    uint32_t tid,
    uint32_t abs_pos,
    uint64_t mrope_pos_va,
    uint32_t mrope_len,
    int32_t rope_delta) {
    if (mrope_pos_va != 0ull && abs_pos < mrope_len) {
        const uint32_t mod3 = tid % 3u;
        const uint32_t axis = (mod3 == 1u && tid < 33u) ? 1u : ((mod3 == 2u && tid < 30u) ? 2u : 0u);
        return reinterpret_cast<G_CPTR(uint32_t)>(mrope_pos_va)[static_cast<uint64_t>(abs_pos) * 3ull + axis];
    }
    return static_cast<uint32_t>(static_cast<int32_t>(abs_pos) + rope_delta);
}

__device__ __forceinline__ void hix2_apply_partial_neox_mrope_128(
    uint32_t tid,
    uint32_t abs_pos,
    uint64_t mrope_pos_va,
    uint32_t mrope_len,
    int32_t rope_delta,
    uint32_t rotary_dim,
    float rope_theta,
    float& x0,
    float& x1) {
    const uint32_t half = rotary_dim >> 1;
    if (tid < half) {
        const uint32_t rope_pos = hix2_qwen4_mrope_pos(tid, abs_pos, mrope_pos_va, mrope_len, rope_delta);
        hix2_apply_partial_neox_rope_128(tid, rope_pos, rotary_dim, rope_theta, x0, x1);
    }
}

__device__ __forceinline__ uint32_t hix2_nonneg_f32_to_u32(float v) {
    return (v <= 0.0f) ? 0u : __builtin_bit_cast(uint32_t, v);
}

__device__ __forceinline__ float hix2_qwen4_qsa_qk_fp16_score_l2_w32(
    uint4 q4,
    uint4 k4,
    float attn_scale) {
    float dot = hix2_dot2_u32(q4.x, k4.x, 0.0f);
    dot = hix2_dot2_u32(q4.y, k4.y, dot);
    dot = hix2_dot2_u32(q4.z, k4.z, dot);
    dot = hix2_dot2_u32(q4.w, k4.w, dot);
    return (hix2_wave_sum_f32(dot) * attn_scale) * HIX2_LOG2E;
}

__device__ __forceinline__ void hix2_qwen4_qsa_online_accum_fp16_w32(
    float score_l2,
    uint4 v4,
    float& m_i_log2,
    float& l_i,
    float (&acc)[8]) {
    const float new_m = fmaxf(m_i_log2, score_l2);
    const float alpha = hw_exp2_f32(m_i_log2 - new_m);
    const float w = hw_exp2_f32(score_l2 - new_m);
    const uint32_t vw[4] = { v4.x, v4.y, v4.z, v4.w };
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float v0, v1;
        hix2_unpack_h2_word(vw[p], v0, v1);
        acc[2 * p + 0] = acc[2 * p + 0] * alpha + w * v0;
        acc[2 * p + 1] = acc[2 * p + 1] * alpha + w * v1;
    }
    l_i = l_i * alpha + w;
    m_i_log2 = new_m;
}

__device__ __forceinline__ float hix2_qwen4_qsa_qk_i8_score_l2_w32(
    uint4 q4,
    uint2 k8,
    uint32_t k_meta,
    float attn_scale) {
    float k_sc = 0.0f, k_zp = 0.0f;
    hix2_unpack_h2_word(k_meta, k_sc, k_zp);

    const uint32_t qw[4] = { q4.x, q4.y, q4.z, q4.w };
    const uint32_t kw[2] = { k8.x, k8.y };
    float qk_raw = 0.0f;
    float q_sum = 0.0f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float q0, q1;
        hix2_unpack_h2_word(qw[p], q0, q1);
        const uint32_t kb = (kw[p >> 1] >> ((p & 1) * 16)) & 0xFFFFu;
        const float k0 = static_cast<float>(static_cast<int8_t>(kb & 0xFFu));
        const float k1 = static_cast<float>(static_cast<int8_t>((kb >> 8) & 0xFFu));
        qk_raw += q0 * k0 + q1 * k1;
        q_sum += q0 + q1;
    }
    return (hix2_wave_sum_f32(k_sc * qk_raw + k_zp * q_sum) * attn_scale) * HIX2_LOG2E;
}

__device__ __forceinline__ void hix2_qwen4_qsa_online_accum_i8_w32(
    float score_l2,
    uint2 v8,
    uint32_t v_meta,
    float& m_i_log2,
    float& l_i,
    float (&acc)[8]) {
    float v_sc = 0.0f, v_zp = 0.0f;
    hix2_unpack_h2_word(v_meta, v_sc, v_zp);

    const float new_m = fmaxf(m_i_log2, score_l2);
    const float alpha = hw_exp2_f32(m_i_log2 - new_m);
    const float w = hw_exp2_f32(score_l2 - new_m);
    const float w_sc = w * v_sc;
    const float w_zp = w * v_zp;
    const uint32_t vw[2] = { v8.x, v8.y };
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const uint32_t vb = (vw[p >> 2] >> ((p & 3) * 8)) & 0xFFu;
        const float vi = static_cast<float>(static_cast<int8_t>(vb));
        acc[p] = fmaf(acc[p], alpha, fmaf(vi, w_sc, w_zp));
    }
    l_i = l_i * alpha + w;
    m_i_log2 = new_m;
}

template <bool SupportInt8 = true>
__device__ __forceinline__ void hix2_qwen4_qsa_attend_pos_w32(
    uint32_t kp,
    uint32_t kh,
    int lane,
    uint32_t block_size,
    bool blk16,
    bool is_fp16,
    float attn_scale,
    uint4 q4,
    uint64_t pool_recs,
    G_CPTR(uint32_t) blk_tbl,
    G_CPTR(uint8_t) kv_pool_bytes,
    float& m_i_log2,
    float& l_i,
    float (&acc)[8],
    uint64_t kv_res_va = 0ull) {
    uint32_t pb = blk_tbl[blk16 ? (kp >> 4) : (kp / block_size)];
    if (kv_res_va != 0ull) {
        const int32_t m = reinterpret_cast<G_CPTR(int32_t)>(kv_res_va)[pb];
        pb = (m >= 0) ? static_cast<uint32_t>(m) : 0u;
    }
    const uint32_t ps = blk16 ? (kp & 15u) : (kp % block_size);
    const uint64_t rec_idx = static_cast<uint64_t>(pb) * 2u * pool_recs +
                             static_cast<uint64_t>(kh) * block_size + ps;
    if (!SupportInt8 || is_fp16) {
        G_CPTR(uint16_t) k_src = reinterpret_cast<G_CPTR(uint16_t)>(kv_pool_bytes) + rec_idx * 256u;
        G_CPTR(uint16_t) v_src = k_src + pool_recs * 256u;
        const uint4 k4 = reinterpret_cast<G_CPTR(uint4)>(k_src)[lane];
        const float score_l2 = hix2_qwen4_qsa_qk_fp16_score_l2_w32(q4, k4, attn_scale);
        const uint4 v4 = reinterpret_cast<G_CPTR(uint4)>(v_src)[lane];
        hix2_qwen4_qsa_online_accum_fp16_w32(score_l2, v4, m_i_log2, l_i, acc);
    } else {
        constexpr uint64_t rec_bytes = 288ull; // 256B int8 + 8 * half2(scale, zero)
        const uint32_t grp = static_cast<uint32_t>(lane >> 2);
        G_CPTR(uint8_t) k_rec = kv_pool_bytes + rec_idx * rec_bytes;
        G_CPTR(uint8_t) v_rec = k_rec + pool_recs * rec_bytes;
        const uint2 k8 = reinterpret_cast<G_CPTR(uint2)>(k_rec)[lane];
        const uint32_t k_meta = *reinterpret_cast<G_CPTR(uint32_t)>(k_rec + 256u + grp * 4u);
        const float score_l2 = hix2_qwen4_qsa_qk_i8_score_l2_w32(q4, k8, k_meta, attn_scale);
        const uint2 v8 = reinterpret_cast<G_CPTR(uint2)>(v_rec)[lane];
        const uint32_t v_meta = *reinterpret_cast<G_CPTR(uint32_t)>(v_rec + 256u + grp * 4u);
        hix2_qwen4_qsa_online_accum_i8_w32(score_l2, v8, v_meta, m_i_log2, l_i, acc);
    }
}

__device__ __forceinline__ void hix2_qwen4_qsa_gate_store_w32(
    uint64_t gate_va,
    uint64_t out_va,
    uint64_t q_elem_off,
    int lane,
    float inv_l,
    const float (&acc)[8]) {
    const uint4 g4 = reinterpret_cast<G_CPTR(uint4)>(reinterpret_cast<G_CPTR(uint16_t)>(gate_va) + q_elem_off)[lane];
    const uint32_t gw[4] = { g4.x, g4.y, g4.z, g4.w };
    uint32_t ow[4];
    #pragma unroll
    for (int p_i = 0; p_i < 4; ++p_i) {
        float g0, g1;
        hix2_unpack_h2_word(gw[p_i], g0, g1);
        const float sig0 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g0 * HIX2_LOG2E));
        const float sig1 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g1 * HIX2_LOG2E));
        ow[p_i] = hix2_pack_h2_bits((acc[2 * p_i + 0] * inv_l) * sig0, (acc[2 * p_i + 1] * inv_l) * sig1);
    }
    reinterpret_cast<G_PTR(uint4)>(reinterpret_cast<G_PTR(uint16_t)>(out_va) + q_elem_off)[lane] =
        make_uint4(ow[0], ow[1], ow[2], ow[3]);
}

__device__ __forceinline__ v4u32 hix2_qwen4_i8x8_to_fp16x8(uint2 b8) {
    const v2h bias = {static_cast<__fp16>(1152.0f), static_cast<__fp16>(1152.0f)};
    auto cvt2 = [bias](uint32_t u, uint32_t sel) -> uint32_t {
        const v2h h2 = __builtin_bit_cast(v2h, __builtin_amdgcn_perm(0x64006400u, u, sel)) - bias;
        return __builtin_bit_cast(uint32_t, h2);
    };
    const uint32_t u0 = b8.x ^ 0x80808080u;
    const uint32_t u1 = b8.y ^ 0x80808080u;
    return v4u32{
        cvt2(u0, 0x05010500u),
        cvt2(u0, 0x05030502u),
        cvt2(u1, 0x05010500u),
        cvt2(u1, 0x05030502u)
    };
}

constexpr uint32_t kQsaTileT = 8u;

union alignas(16) QsaKvTileLds {
    struct {
        uint4 k[kQsaTileT][32]; // 4096 B
        uint4 v[kQsaTileT][32]; // 4096 B
    } fp16;
    struct {
        uint2 k_i8[kQsaTileT][32];     // 2048 B
        uint2 v_i8[kQsaTileT][32];     // 2048 B
        uint32_t k_meta[kQsaTileT][8]; // 256 B
        uint32_t v_meta[kQsaTileT][8]; // 256 B
    } i8;
};

template <bool IsSplit, bool IsFp16>
__device__ __forceinline__ void hix2_qwen4_qsa_attn_core_impl(
    uint32_t t,
    uint32_t kh,
    uint32_t sp,
    uint32_t num_splits,
    uint32_t pos_start,
    uint32_t seq_len_total,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t block_size,
    uint32_t compress_ratio,
    uint32_t max_sel_blocks,
    uint32_t use_sparse,
    float attn_scale,
    uint64_t q_va,
    uint64_t gate_va,
    uint64_t kv_pool_va,
    uint64_t block_table_va,
    uint64_t sel_blocks_va,
    uint64_t sel_counts_va,
    uint64_t out_va,
    uint64_t partial_ml_va,
    uint64_t partial_acc_va,
    QsaKvTileLds& s_kv,
    uint8_t (&s_valid)[kQsaTileT],
    uint64_t kv_res_va = 0ull) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = hix2_readfirst_u32(tid >> 5);
    const int lane = static_cast<int>(tid & 31u);
    const uint32_t p = pos_start + t;
    const uint32_t gqa_ratio = num_q_heads / num_kv_heads;
    const uint64_t pool_recs = static_cast<uint64_t>(num_kv_heads) * block_size;
    const bool blk16 = (block_size == 16u);

    G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(block_table_va);
    G_CPTR(uint8_t) kv_pool_bytes = reinterpret_cast<G_CPTR(uint8_t)>(kv_pool_va);

    const uint32_t causal_end = (p + 1u < seq_len_total) ? (p + 1u) : seq_len_total;
    const uint32_t R = compress_ratio;
    const bool r_pow2 = (R != 0u) && ((R & (R - 1u)) == 0u);
    const uint32_t r_shift = r_pow2 ? static_cast<uint32_t>(__builtin_ctz(R)) : 0u;
    const bool is_sp = (use_sparse != 0u);
    const uint32_t n_sel = is_sp ? reinterpret_cast<G_CPTR(uint32_t)>(sel_counts_va)[t] : 0u;
    G_CPTR(uint32_t) sb = is_sp
        ? (reinterpret_cast<G_CPTR(uint32_t)>(sel_blocks_va) + static_cast<uint64_t>(t) * max_sel_blocks)
        : nullptr;
    const uint32_t sel_items = n_sel * R;
    const uint32_t tail_start = (r_pow2 ? ((p + 1u) >> r_shift) : ((p + 1u) / R)) * R;
    const uint32_t tail_len = (causal_end > tail_start) ? (causal_end - tail_start) : 0u;
    const uint32_t total_items = is_sp ? (sel_items + tail_len) : causal_end;

    uint32_t start = 0u;
    uint32_t end = total_items;
    if constexpr (IsSplit) {
        const uint32_t chunk = (total_items + num_splits - 1u) / num_splits;
        start = sp * chunk;
        end = (start + chunk < total_items) ? (start + chunk) : total_items;
    }

    constexpr float kLn2 = 0.6931471805599453f;
    for (uint32_t g_base = 0u; g_base < gqa_ratio; g_base += kQsaTileT) {
        const uint32_t g = g_base + wave;
        const uint32_t h = kh * gqa_ratio + g;
        const bool active = (g < gqa_ratio) && (h < num_q_heads);

        uint4 q4 = make_uint4(0u, 0u, 0u, 0u);
        float q_sum = 0.0f;
        if (active) {
            const uint64_t q_off = (static_cast<uint64_t>(t) * num_q_heads + h) * 256u;
            q4 = reinterpret_cast<G_CPTR(uint4)>(reinterpret_cast<G_CPTR(uint16_t)>(q_va) + q_off)[lane];
            if constexpr (!IsFp16) {
                const uint32_t qw[4] = { q4.x, q4.y, q4.z, q4.w };
                #pragma unroll
                for (int p_i = 0; p_i < 4; ++p_i) {
                    float q0, q1;
                    hix2_unpack_h2_word(qw[p_i], q0, q1);
                    q_sum += q0 + q1;
                }
            }
        }
        float m_i_log2 = -1.0e30f;
        float l_i = 0.0f;
        float z_acc = 0.0f;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        if constexpr (!IsFp16) {
            auto load_tile_i8 = [&](uint32_t tile_base, bool& tok_ok, uint2& k8, uint2& v8, uint32_t& km, uint32_t& vm) {
                const uint32_t idx = tile_base + wave;
                tok_ok = (idx < end);
                uint32_t kp = 0u;
                if (tok_ok) {
                    if (!is_sp) {
                        kp = idx;
                    } else if (idx < sel_items) {
                        const uint32_t s_i = r_pow2 ? (idx >> r_shift) : (idx / R);
                        const uint32_t u = r_pow2 ? (idx & (R - 1u)) : (idx - s_i * R);
                        kp = sb[s_i] * R + u;
                        tok_ok = (kp <= p) && (kp < seq_len_total);
                    } else {
                        kp = tail_start + (idx - sel_items);
                    }
                }
                if (tok_ok) {
                    uint32_t pb = blk_tbl[blk16 ? (kp >> 4) : (kp / block_size)];
                    if (kv_res_va != 0ull) {
                        const int32_t m = reinterpret_cast<G_CPTR(int32_t)>(kv_res_va)[pb];
                        pb = (m >= 0) ? static_cast<uint32_t>(m) : 0u;
                    }
                    const uint32_t ps = blk16 ? (kp & 15u) : (kp % block_size);
                    const uint64_t rec_idx = static_cast<uint64_t>(pb) * 2u * pool_recs +
                                             static_cast<uint64_t>(kh) * block_size + ps;
                    constexpr uint64_t rec_bytes = 288ull;
                    G_CPTR(uint8_t) k_rec = kv_pool_bytes + rec_idx * rec_bytes;
                    G_CPTR(uint8_t) v_rec = k_rec + pool_recs * rec_bytes;
                    k8 = reinterpret_cast<G_CPTR(uint2)>(k_rec)[lane];
                    v8 = reinterpret_cast<G_CPTR(uint2)>(v_rec)[lane];
                    if (lane < 8) {
                        km = reinterpret_cast<G_CPTR(uint32_t)>(k_rec + 256u)[lane];
                        vm = reinterpret_cast<G_CPTR(uint32_t)>(v_rec + 256u)[lane];
                    }
                }
            };
            bool next_ok = false;
            uint2 next_k = make_uint2(0u, 0u);
            uint2 next_v = make_uint2(0u, 0u);
            uint32_t next_km = 0u;
            uint32_t next_vm = 0u;
            if (start < end) {
                load_tile_i8(start, next_ok, next_k, next_v, next_km, next_vm);
            }
            const uint32_t grp = static_cast<uint32_t>(lane >> 2);
            for (uint32_t base = start; base < end; base += kQsaTileT) {
                if (lane == 0) s_valid[wave] = next_ok ? 1u : 0u;
                if (next_ok) {
                    s_kv.i8.k_i8[wave][lane] = next_k;
                    s_kv.i8.v_i8[wave][lane] = next_v;
                    if (lane < 8) {
                        s_kv.i8.k_meta[wave][lane] = next_km;
                        s_kv.i8.v_meta[wave][lane] = next_vm;
                    }
                }
                __syncthreads();
                if (base + kQsaTileT < end) {
                    load_tile_i8(base + kQsaTileT, next_ok, next_k, next_v, next_km, next_vm);
                }
                const uint32_t rem = end - base;
                const uint32_t tile_n = (rem < kQsaTileT) ? rem : kQsaTileT;
                if (active) {
                    float scores[kQsaTileT];
                    float m_tile = m_i_log2;
                    #pragma unroll
                    for (uint32_t ti = 0u; ti < kQsaTileT; ++ti) {
                        scores[ti] = -1.0e30f;
                        if (ti < tile_n && s_valid[ti] != 0u) {
                            const v4u32 k_f = hix2_qwen4_i8x8_to_fp16x8(s_kv.i8.k_i8[ti][lane]);
                            float qk_raw = hix2_dot2_u32(q4.x, k_f[0], 0.0f);
                            qk_raw = hix2_dot2_u32(q4.y, k_f[1], qk_raw);
                            qk_raw = hix2_dot2_u32(q4.z, k_f[2], qk_raw);
                            qk_raw = hix2_dot2_u32(q4.w, k_f[3], qk_raw);
                            float k_sc = 0.0f, k_zp = 0.0f;
                            hix2_unpack_h2_word(s_kv.i8.k_meta[ti][grp], k_sc, k_zp);
                            const float sc = (hix2_wave_sum_f32(fmaf(k_sc, qk_raw, k_zp * q_sum)) * attn_scale) * HIX2_LOG2E;
                            scores[ti] = sc;
                            m_tile = fmaxf(m_tile, sc);
                        }
                    }
                    if (m_tile > -1.0e29f) {
                        const float alpha = (m_i_log2 > -1.0e29f) ? hw_exp2_f32(m_i_log2 - m_tile) : 0.0f;
                        l_i *= alpha;
                        z_acc *= alpha;
                        #pragma unroll
                        for (int p_i = 0; p_i < 8; ++p_i) acc[p_i] *= alpha;
                        m_i_log2 = m_tile;
                        #pragma unroll
                        for (uint32_t ti = 0u; ti < kQsaTileT; ++ti) {
                            if (ti < tile_n && s_valid[ti] != 0u) {
                                const float w = hw_exp2_f32(scores[ti] - m_tile);
                                l_i += w;
                                float v_sc = 0.0f, v_zp = 0.0f;
                                hix2_unpack_h2_word(s_kv.i8.v_meta[ti][grp], v_sc, v_zp);
                                const float w_sc = w * v_sc;
                                z_acc = fmaf(w, v_zp, z_acc);
                                const v4u32 v_f = hix2_qwen4_i8x8_to_fp16x8(s_kv.i8.v_i8[ti][lane]);
                                #pragma unroll
                                for (int p_i = 0; p_i < 4; ++p_i) {
                                    float v0, v1;
                                    hix2_unpack_h2_word(v_f[p_i], v0, v1);
                                    acc[2 * p_i + 0] = fmaf(w_sc, v0, acc[2 * p_i + 0]);
                                    acc[2 * p_i + 1] = fmaf(w_sc, v1, acc[2 * p_i + 1]);
                                }
                            }
                        }
                    }
                }
                __syncthreads();
            }
        } else {
            for (uint32_t base = start; base < end; base += kQsaTileT) {
                const uint32_t idx = base + wave;
                bool tok_ok = (idx < end);
                uint32_t kp = 0u;
                if (tok_ok) {
                    if (!is_sp) {
                        kp = idx;
                    } else if (idx < sel_items) {
                        const uint32_t s_i = r_pow2 ? (idx >> r_shift) : (idx / R);
                        const uint32_t u = r_pow2 ? (idx & (R - 1u)) : (idx - s_i * R);
                        kp = sb[s_i] * R + u;
                        tok_ok = (kp <= p) && (kp < seq_len_total);
                    } else {
                        kp = tail_start + (idx - sel_items);
                    }
                }
                if (lane == 0) s_valid[wave] = tok_ok ? 1u : 0u;
                if (tok_ok) {
                    uint32_t pb = blk_tbl[blk16 ? (kp >> 4) : (kp / block_size)];
                    if (kv_res_va != 0ull) {
                        const int32_t m = reinterpret_cast<G_CPTR(int32_t)>(kv_res_va)[pb];
                        pb = (m >= 0) ? static_cast<uint32_t>(m) : 0u;
                    }
                    const uint32_t ps = blk16 ? (kp & 15u) : (kp % block_size);
                    const uint64_t rec_idx = static_cast<uint64_t>(pb) * 2u * pool_recs +
                                             static_cast<uint64_t>(kh) * block_size + ps;
                    G_CPTR(uint16_t) k_src = reinterpret_cast<G_CPTR(uint16_t)>(kv_pool_bytes) + rec_idx * 256u;
                    G_CPTR(uint16_t) v_src = k_src + pool_recs * 256u;
                    s_kv.fp16.k[wave][lane] = reinterpret_cast<G_CPTR(uint4)>(k_src)[lane];
                    s_kv.fp16.v[wave][lane] = reinterpret_cast<G_CPTR(uint4)>(v_src)[lane];
                }
                __syncthreads();

                const uint32_t rem = end - base;
                const uint32_t tile_n = (rem < kQsaTileT) ? rem : kQsaTileT;
                if (active) {
                    float scores[kQsaTileT];
                    float m_tile = m_i_log2;
                    #pragma unroll
                    for (uint32_t ti = 0u; ti < kQsaTileT; ++ti) {
                        scores[ti] = -1.0e30f;
                        if (ti < tile_n && s_valid[ti] != 0u) {
                            const float sc = hix2_qwen4_qsa_qk_fp16_score_l2_w32(
                                q4, s_kv.fp16.k[ti][lane], attn_scale);
                            scores[ti] = sc;
                            m_tile = fmaxf(m_tile, sc);
                        }
                    }
                    if (m_tile > -1.0e29f) {
                        const float alpha = (m_i_log2 > -1.0e29f) ? hw_exp2_f32(m_i_log2 - m_tile) : 0.0f;
                        l_i *= alpha;
                        #pragma unroll
                        for (int p_i = 0; p_i < 8; ++p_i) acc[p_i] *= alpha;
                        m_i_log2 = m_tile;
                        #pragma unroll
                        for (uint32_t ti = 0u; ti < kQsaTileT; ++ti) {
                            if (ti < tile_n && s_valid[ti] != 0u) {
                                const float w = hw_exp2_f32(scores[ti] - m_tile);
                                l_i += w;
                                const uint4 v4 = s_kv.fp16.v[ti][lane];
                                const uint32_t vw[4] = { v4.x, v4.y, v4.z, v4.w };
                                #pragma unroll
                                for (int p_i = 0; p_i < 4; ++p_i) {
                                    float v0, v1;
                                    hix2_unpack_h2_word(vw[p_i], v0, v1);
                                    acc[2 * p_i + 0] = fmaf(w, v0, acc[2 * p_i + 0]);
                                    acc[2 * p_i + 1] = fmaf(w, v1, acc[2 * p_i + 1]);
                                }
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }

        if (active) {
            if constexpr (!IsFp16) {
                #pragma unroll
                for (int p_i = 0; p_i < 8; ++p_i) acc[p_i] += z_acc;
            }
            if constexpr (!IsSplit) {
                const uint64_t q_off = (static_cast<uint64_t>(t) * num_q_heads + h) * 256u;
                const float inv_l = (l_i > 0.0f) ? __builtin_amdgcn_rcpf(l_i) : 0.0f;
                hix2_qwen4_qsa_gate_store_w32(gate_va, out_va, q_off, lane, inv_l, acc);
            } else {
                const uint64_t hs_idx = (static_cast<uint64_t>(t) * num_q_heads + h) * num_splits + sp;
                if (lane == 0) {
                    G_PTR(float) ml = reinterpret_cast<G_PTR(float)>(partial_ml_va) + hs_idx * 2u;
                    ml[0] = (l_i > 0.0f) ? (m_i_log2 * kLn2) : -1.0e30f;
                    ml[1] = l_i;
                }
                G_PTR(f32x4) pacc4 = reinterpret_cast<G_PTR(f32x4)>(
                    partial_acc_va + (hs_idx * 256u + static_cast<uint64_t>(lane) * 8u) * 4ull);
                pacc4[0] = f32x4{acc[0], acc[1], acc[2], acc[3]};
                pacc4[1] = f32x4{acc[4], acc[5], acc[6], acc[7]};
            }
        }
    }
}

template <bool IsSplit>
__device__ __forceinline__ void hix2_qwen4_qsa_attn_core(
    uint32_t t,
    uint32_t kh,
    uint32_t sp,
    uint32_t num_splits,
    uint32_t pos_start,
    uint32_t seq_len_total,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t block_size,
    uint32_t compress_ratio,
    uint32_t max_sel_blocks,
    uint32_t use_sparse,
    float attn_scale,
    uint32_t kv_mode,
    uint64_t q_va,
    uint64_t gate_va,
    uint64_t kv_pool_va,
    uint64_t block_table_va,
    uint64_t sel_blocks_va,
    uint64_t sel_counts_va,
    uint64_t out_va,
    uint64_t partial_ml_va,
    uint64_t partial_acc_va,
    uint64_t kv_res_va = 0ull) {
    __shared__ QsaKvTileLds s_kv;
    __shared__ uint8_t s_valid[kQsaTileT];

    if (kv_mode == HIX2_KV_MODE_FP16) {
        hix2_qwen4_qsa_attn_core_impl<IsSplit, true>(
            t, kh, sp, num_splits, pos_start, seq_len_total, num_q_heads, num_kv_heads,
            block_size, compress_ratio, max_sel_blocks, use_sparse, attn_scale,
            q_va, gate_va, kv_pool_va, block_table_va, sel_blocks_va, sel_counts_va,
            out_va, partial_ml_va, partial_acc_va, s_kv, s_valid, kv_res_va);
    } else {
        hix2_qwen4_qsa_attn_core_impl<IsSplit, false>(
            t, kh, sp, num_splits, pos_start, seq_len_total, num_q_heads, num_kv_heads,
            block_size, compress_ratio, max_sel_blocks, use_sparse, attn_scale,
            q_va, gate_va, kv_pool_va, block_table_va, sel_blocks_va, sel_counts_va,
            out_va, partial_ml_va, partial_acc_va, s_kv, s_valid, kv_res_va);
    }
}

__device__ __forceinline__ void hix2_qwen4_idx_score_blocks_256(
    G_CPTR(uint16_t) q_idx,
    G_CPTR(uint16_t) k_comp,
    G_PTR(uint32_t) scores_u32,
    uint32_t n_vis,
    uint32_t idx_n_heads,
    float idx_scale,
    uint32_t tid,
    uint4* s_q) {
    if (idx_n_heads <= 4u) {
        const uint32_t total_q4 = idx_n_heads * 16u;
        G_CPTR(uint4) q4_src = reinterpret_cast<G_CPTR(uint4)>(q_idx);
        for (uint32_t idx = tid; idx < total_q4; idx += 256u) {
            s_q[idx] = q4_src[idx];
        }
        __syncthreads();

        const uint32_t sub = tid >> 4;
        const uint32_t slane = tid & 15u;
        for (uint32_t b = sub; b < n_vis; b += 16u) {
            const uint4 kv = reinterpret_cast<G_CPTR(uint4)>(k_comp + static_cast<uint64_t>(b) * 128u)[slane];
            float sum_relu = 0.0f;
            for (uint32_t h = 0u; h < idx_n_heads; ++h) {
                const uint4 qv = s_q[h * 16u + slane];
                float dot = hix2_dot2_u32(qv.x, kv.x, 0.0f);
                dot = hix2_dot2_u32(qv.y, kv.y, dot);
                dot = hix2_dot2_u32(qv.z, kv.z, dot);
                dot = hix2_dot2_u32(qv.w, kv.w, dot);
                dot += hix2_shfl_xor_f32<8>(dot);
                dot += hix2_shfl_xor_f32<4>(dot);
                dot += hix2_shfl_xor_f32<2>(dot);
                dot += hix2_shfl_xor_f32<1>(dot);
                if (dot > 0.0f) sum_relu += dot;
            }
            if (slane == 0u) {
                scores_u32[b] = hix2_nonneg_f32_to_u32(sum_relu * idx_scale);
            }
        }
    } else {
        for (uint32_t b = tid; b < n_vis; b += 256u) {
            G_CPTR(uint4) kb4 = reinterpret_cast<G_CPTR(uint4)>(k_comp + static_cast<uint64_t>(b) * 128u);
            float sum_relu = 0.0f;
            for (uint32_t h = 0u; h < idx_n_heads; ++h) {
                G_CPTR(uint4) qh4 = reinterpret_cast<G_CPTR(uint4)>(q_idx + static_cast<uint64_t>(h) * 128u);
                float dot = 0.0f;
                #pragma unroll 2
                for (uint32_t d = 0u; d < 16u; ++d) {
                    const uint4 qv = qh4[d];
                    const uint4 kv = kb4[d];
                    dot = hix2_dot2_u32(qv.x, kv.x, dot);
                    dot = hix2_dot2_u32(qv.y, kv.y, dot);
                    dot = hix2_dot2_u32(qv.z, kv.z, dot);
                    dot = hix2_dot2_u32(qv.w, kv.w, dot);
                }
                if (dot > 0.0f) sum_relu += dot;
            }
            scores_u32[b] = hix2_nonneg_f32_to_u32(sum_relu * idx_scale);
        }
    }
    __syncthreads();
}

template <bool UseRegFastPath = true, typename IdPtr, typename WtPtr>
__device__ __forceinline__ void hix2_qwen4_router_select_wave0_ptrs(
    IdPtr out_ids,
    WtPtr out_wts,
    uint32_t ne,
    uint32_t top_k,
    uint32_t norm_topk_prob,
    uint32_t lane,
    float* s_logits) {
    if constexpr (UseRegFastPath) {
        if (ne <= 256u) {
            const uint32_t n_chunks = (ne + 31u) >> 5;
            float p_reg[8];
            float max_v = -1.0e30f;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t e = j * 32u + lane;
                const float v = (j < n_chunks && e < ne) ? s_logits[e] : -1.0e30f;
                p_reg[j] = v;
                max_v = fmaxf(max_v, v);
            }
            max_v = hix2_wave_max_f32(max_v);

            float sum_exp = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t e = j * 32u + lane;
                const float ex = (j < n_chunks && e < ne) ? expf(p_reg[j] - max_v) : 0.0f;
                p_reg[j] = ex;
                sum_exp += ex;
            }
            sum_exp = hix2_wave_sum_f32(sum_exp);
            const float inv_exp = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                p_reg[j] *= inv_exp;
            }

            uint32_t used_mask = 0u;
            float sum_w = 0.0f;
            for (uint32_t k = 0u; k < top_k; ++k) {
                float bv = -1.0e30f;
                uint32_t be = 0xFFFFFFFFu;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t e = j * 32u + lane;
                    if (j < n_chunks && e < ne && ((used_mask >> j) & 1u) == 0u) {
                        const float p = p_reg[j];
                        if (p > bv || (p == bv && e < be)) {
                            bv = p;
                            be = e;
                        }
                    }
                }
                hix2_argmax_step<16>(bv, be);
                hix2_argmax_step<8>(bv, be);
                hix2_argmax_step<4>(bv, be);
                hix2_argmax_step<2>(bv, be);
                hix2_argmax_step<1>(bv, be);
                if ((be & 31u) == lane && (be >> 5) < 16u) {
                    used_mask |= (1u << (be >> 5));
                }
                if (lane == 0u) {
                    out_ids[k] = be;
                    out_wts[k] = bv;
                    sum_w += bv;
                }
            }
            if (lane == 0u && norm_topk_prob != 0u) {
                const float inv = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
                for (uint32_t k = 0u; k < top_k; ++k) {
                    out_wts[k] *= inv;
                }
            }
            return;
        }
    }

    const uint32_t n_chunks = (ne + 31u) >> 5;
    float max_v = -1.0e30f;
    for (uint32_t j = 0u; j < n_chunks; ++j) {
        const uint32_t e = j * 32u + lane;
        if (e < ne) max_v = fmaxf(max_v, s_logits[e]);
    }
    max_v = hix2_wave_max_f32(max_v);

    float sum_exp = 0.0f;
    for (uint32_t j = 0u; j < n_chunks; ++j) {
        const uint32_t e = j * 32u + lane;
        if (e < ne) {
            const float ex = expf(s_logits[e] - max_v);
            s_logits[e] = ex;
            sum_exp += ex;
        }
    }
    sum_exp = hix2_wave_sum_f32(sum_exp);
    const float inv_exp = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    for (uint32_t j = 0u; j < n_chunks; ++j) {
        const uint32_t e = j * 32u + lane;
        if (e < ne) s_logits[e] *= inv_exp;
    }

    uint32_t used_mask = 0u;
    float sum_w = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        float bv = -1.0e30f;
        uint32_t be = 0xFFFFFFFFu;
        for (uint32_t j = 0u; j < n_chunks; ++j) {
            const uint32_t e = j * 32u + lane;
            if (e < ne && ((used_mask >> j) & 1u) == 0u) {
                const float p = s_logits[e];
                if (p > bv || (p == bv && e < be)) {
                    bv = p;
                    be = e;
                }
            }
        }
        hix2_argmax_step<16>(bv, be);
        hix2_argmax_step<8>(bv, be);
        hix2_argmax_step<4>(bv, be);
        hix2_argmax_step<2>(bv, be);
        hix2_argmax_step<1>(bv, be);
        if ((be & 31u) == lane && (be >> 5) < 16u) {
            used_mask |= (1u << (be >> 5));
        }
        if (lane == 0u) {
            out_ids[k] = be;
            const float w_sel = s_logits[be];
            out_wts[k] = w_sel;
            sum_w += w_sel;
        }
    }
    if (lane == 0u && norm_topk_prob != 0u) {
        const float inv = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            out_wts[k] *= inv;
        }
    }
}

template <bool UseRegFastPath = true>
__device__ __forceinline__ void hix2_qwen4_router_select_wave0(
    uint64_t out_ids_va,
    uint64_t out_wts_va,
    uint32_t ne,
    uint32_t top_k,
    uint32_t norm_topk_prob,
    uint32_t lane,
    float* s_logits) {
    hix2_qwen4_router_select_wave0_ptrs<UseRegFastPath>(
        reinterpret_cast<G_PTR(uint32_t)>(out_ids_va),
        reinterpret_cast<G_PTR(float)>(out_wts_va),
        ne, top_k, norm_topk_prob, lane, s_logits);
}

__device__ __forceinline__ uint16_t hix2_qwen4_gdn_norm_gate_elem(
    float yv,
    float inv_rms_y,
    float nw,
    float zv,
    uint32_t output_gate_type) {
    // CRITICAL: GDN RMSNormGated uses plain weight (NO +1), gated by output_gate_type.
    const float normed = (yv * inv_rms_y) * nw;
    const float sig_z = 1.0f / (1.0f + expf(-zv));
    const float gate = (output_gate_type == HIX2_QWEN4_OUTPUT_GATE_SILU) ? (zv * sig_z) : sig_z;
    return hix2_f2h_bits(normed * gate);
}

__device__ __forceinline__ void hix2_qwen4_ple_gate_stream(
    G_CPTR(uint16_t) h_in,
    G_CPTR(uint16_t) key,
    G_CPTR(uint16_t) val,
    G_CPTR(uint16_t) wk,
    G_CPTR(uint16_t) wq,
    G_CPTR(uint16_t) wc,
    G_PTR(uint16_t) gated_out,
    G_PTR(uint16_t) conv_in_out,
    uint32_t H,
    float eps,
    uint32_t tid,
    float* lds_red) {
    const uint64_t align_mask =
        reinterpret_cast<uint64_t>(h_in) | reinterpret_cast<uint64_t>(key) |
        reinterpret_cast<uint64_t>(val) | reinterpret_cast<uint64_t>(wk) |
        reinterpret_cast<uint64_t>(wq) | reinterpret_cast<uint64_t>(wc) |
        reinterpret_cast<uint64_t>(gated_out) | reinterpret_cast<uint64_t>(conv_in_out);
    if (H <= 2048u && (H & 7u) == 0u && (align_mask & 15ull) == 0ull) {
        const uint32_t nv4 = H >> 3;
        const bool active = tid < nv4;
        float kv[8], qv[8];
        float sq_k = 0.0f, sq_q = 0.0f;
        if (active) {
            const uint4 k4 = reinterpret_cast<G_CPTR(uint4)>(key)[tid];
            const uint4 q4 = reinterpret_cast<G_CPTR(uint4)>(h_in)[tid];
            const uint32_t kw[4] = { k4.x, k4.y, k4.z, k4.w };
            const uint32_t qw[4] = { q4.x, q4.y, q4.z, q4.w };
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                hix2_unpack_h2_word(kw[i], kv[2 * i], kv[2 * i + 1]);
                hix2_unpack_h2_word(qw[i], qv[2 * i], qv[2 * i + 1]);
                sq_k += kv[2 * i] * kv[2 * i] + kv[2 * i + 1] * kv[2 * i + 1];
                sq_q += qv[2 * i] * qv[2 * i] + qv[2 * i + 1] * qv[2 * i + 1];
            }
        }
        const float inv_H = 1.0f / static_cast<float>(H);
        const float inv_k = rsqrtf(hix2_block_sum_256_f32(sq_k, lds_red) * inv_H + eps);
        const float inv_q = rsqrtf(hix2_block_sum_256_f32(sq_q, lds_red) * inv_H + eps);

        float dot_kq = 0.0f;
        if (active) {
            const uint4 wk4 = reinterpret_cast<G_CPTR(uint4)>(wk)[tid];
            const uint4 wq4 = reinterpret_cast<G_CPTR(uint4)>(wq)[tid];
            const uint32_t wkw[4] = { wk4.x, wk4.y, wk4.z, wk4.w };
            const uint32_t wqw[4] = { wq4.x, wq4.y, wq4.z, wq4.w };
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float wk0, wk1, wq0, wq1;
                hix2_unpack_h2_word(wkw[i], wk0, wk1);
                hix2_unpack_h2_word(wqw[i], wq0, wq1);
                const float kn0 = hix2_round_f16_f((kv[2 * i] * inv_k) * (1.0f + wk0));
                const float kn1 = hix2_round_f16_f((kv[2 * i + 1] * inv_k) * (1.0f + wk1));
                const float qn0 = hix2_round_f16_f((qv[2 * i] * inv_q) * (1.0f + wq0));
                const float qn1 = hix2_round_f16_f((qv[2 * i + 1] * inv_q) * (1.0f + wq1));
                dot_kq += kn0 * qn0 + kn1 * qn1;
            }
        }
        const float d = hix2_block_sum_256_f32(dot_kq, lds_red) * rsqrtf(static_cast<float>(H));
        const float sgn = (d > 0.0f) ? 1.0f : ((d < 0.0f) ? -1.0f : 0.0f);
        const float mag = sqrtf(fmaxf(fabsf(d), 1.0e-6f));
        const float g = 1.0f / (1.0f + hw_exp2_f32(-(sgn * mag) * HIX2_LOG2E));

        float gf[8];
        float sq_c = 0.0f;
        if (active) {
            const uint4 v4 = reinterpret_cast<G_CPTR(uint4)>(val)[tid];
            const uint32_t vw[4] = { v4.x, v4.y, v4.z, v4.w };
            uint32_t gw[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float v0, v1;
                hix2_unpack_h2_word(vw[i], v0, v1);
                gw[i] = hix2_pack_h2_bits(g * v0, g * v1);
                hix2_unpack_h2_word(gw[i], gf[2 * i], gf[2 * i + 1]);
                sq_c += gf[2 * i] * gf[2 * i] + gf[2 * i + 1] * gf[2 * i + 1];
            }
            reinterpret_cast<G_PTR(uint4)>(gated_out)[tid] = make_uint4(gw[0], gw[1], gw[2], gw[3]);
        }
        const float inv_c = rsqrtf(hix2_block_sum_256_f32(sq_c, lds_red) * inv_H + eps);
        if (active) {
            const uint4 wc4 = reinterpret_cast<G_CPTR(uint4)>(wc)[tid];
            const uint32_t wcw[4] = { wc4.x, wc4.y, wc4.z, wc4.w };
            uint32_t cw[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float w0, w1;
                hix2_unpack_h2_word(wcw[i], w0, w1);
                cw[i] = hix2_pack_h2_bits(
                    (gf[2 * i] * inv_c) * (1.0f + w0),
                    (gf[2 * i + 1] * inv_c) * (1.0f + w1));
            }
            reinterpret_cast<G_PTR(uint4)>(conv_in_out)[tid] = make_uint4(cw[0], cw[1], cw[2], cw[3]);
        }
        return;
    }

    float sq_k = 0.0f;
    float sq_q = 0.0f;
    for (uint32_t i = tid; i < H; i += 256u) {
        const float kv = hix2_h_bits2f(key[i]);
        const float qv = hix2_h_bits2f(h_in[i]);
        sq_k += kv * kv;
        sq_q += qv * qv;
    }
    const float inv_k = rsqrtf(hix2_block_sum_256_f32(sq_k, lds_red) / static_cast<float>(H) + eps);
    const float inv_q = rsqrtf(hix2_block_sum_256_f32(sq_q, lds_red) / static_cast<float>(H) + eps);

    float dot_kq = 0.0f;
    for (uint32_t i = tid; i < H; i += 256u) {
        const float kn = hix2_round_f16_f((hix2_h_bits2f(key[i]) * inv_k) * (1.0f + hix2_h_bits2f(wk[i])));
        const float qn = hix2_round_f16_f((hix2_h_bits2f(h_in[i]) * inv_q) * (1.0f + hix2_h_bits2f(wq[i])));
        dot_kq += kn * qn;
    }
    const float d = hix2_block_sum_256_f32(dot_kq, lds_red) * rsqrtf(static_cast<float>(H));
    const float sgn = (d > 0.0f) ? 1.0f : ((d < 0.0f) ? -1.0f : 0.0f);
    const float g = 1.0f / (1.0f + hw_exp2_f32(-(sgn * sqrtf(fmaxf(fabsf(d), 1.0e-6f))) * HIX2_LOG2E));

    float sq_c = 0.0f;
    for (uint32_t i = tid; i < H; i += 256u) {
        const uint16_t gb = hix2_f2h_bits(g * hix2_h_bits2f(val[i]));
        gated_out[i] = gb;
        const float gf = hix2_h_bits2f(gb);
        sq_c += gf * gf;
    }
    const float inv_c = rsqrtf(hix2_block_sum_256_f32(sq_c, lds_red) / static_cast<float>(H) + eps);
    for (uint32_t i = tid; i < H; i += 256u) {
        const float gf = hix2_h_bits2f(gated_out[i]);
        conv_in_out[i] = hix2_f2h_bits((gf * inv_c) * (1.0f + hix2_h_bits2f(wc[i])));
    }
}

__device__ __forceinline__ void hix2_qwen4_ple_gate_conv_add_stream(
    G_PTR(uint16_t) __restrict__ h_io,
    G_CPTR(uint16_t) __restrict__ key,
    G_CPTR(uint16_t) __restrict__ val,
    G_CPTR(uint16_t) __restrict__ wk,
    G_CPTR(uint16_t) __restrict__ wq,
    G_CPTR(uint16_t) __restrict__ wc,
    G_CPTR(uint16_t) __restrict__ conv_w_base,
    G_PTR(uint16_t) __restrict__ conv_st_base,
    uint16_t* s_gated,
    uint16_t* s_conv_in,
    uint32_t H,
    uint32_t K,
    uint32_t dil,
    float eps,
    uint32_t tid,
    float* lds_red) {
    const uint32_t nv4 = H >> 3;
    const bool active = tid < nv4;
    float kv[8], qv[8];
    float sq_k = 0.0f, sq_q = 0.0f;
    if (active) {
        const uint4 k4 = reinterpret_cast<G_CPTR(uint4)>(key)[tid];
        const uint4 q4 = reinterpret_cast<G_CPTR(uint4)>(h_io)[tid];
        const uint32_t kw[4] = { k4.x, k4.y, k4.z, k4.w };
        const uint32_t qw[4] = { q4.x, q4.y, q4.z, q4.w };
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            hix2_unpack_h2_word(kw[i], kv[2 * i], kv[2 * i + 1]);
            hix2_unpack_h2_word(qw[i], qv[2 * i], qv[2 * i + 1]);
            sq_k += kv[2 * i] * kv[2 * i] + kv[2 * i + 1] * kv[2 * i + 1];
            sq_q += qv[2 * i] * qv[2 * i] + qv[2 * i + 1] * qv[2 * i + 1];
        }
    }
    const float inv_H = 1.0f / static_cast<float>(H);
    const float inv_k = rsqrtf(hix2_block_sum_256_f32(sq_k, lds_red) * inv_H + eps);
    const float inv_q = rsqrtf(hix2_block_sum_256_f32(sq_q, lds_red) * inv_H + eps);

    float dot_kq = 0.0f;
    if (active) {
        const uint4 wk4 = reinterpret_cast<G_CPTR(uint4)>(wk)[tid];
        const uint4 wq4 = reinterpret_cast<G_CPTR(uint4)>(wq)[tid];
        const uint32_t wkw[4] = { wk4.x, wk4.y, wk4.z, wk4.w };
        const uint32_t wqw[4] = { wq4.x, wq4.y, wq4.z, wq4.w };
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float wk0, wk1, wq0, wq1;
            hix2_unpack_h2_word(wkw[i], wk0, wk1);
            hix2_unpack_h2_word(wqw[i], wq0, wq1);
            const float kn0 = hix2_round_f16_f((kv[2 * i] * inv_k) * (1.0f + wk0));
            const float kn1 = hix2_round_f16_f((kv[2 * i + 1] * inv_k) * (1.0f + wk1));
            const float qn0 = hix2_round_f16_f((qv[2 * i] * inv_q) * (1.0f + wq0));
            const float qn1 = hix2_round_f16_f((qv[2 * i + 1] * inv_q) * (1.0f + wq1));
            dot_kq += kn0 * qn0 + kn1 * qn1;
        }
    }
    const float d = hix2_block_sum_256_f32(dot_kq, lds_red) * rsqrtf(static_cast<float>(H));
    const float sgn = (d > 0.0f) ? 1.0f : ((d < 0.0f) ? -1.0f : 0.0f);
    const float mag = sqrtf(fmaxf(fabsf(d), 1.0e-6f));
    const float g = 1.0f / (1.0f + hw_exp2_f32(-(sgn * mag) * HIX2_LOG2E));

    float gf[8];
    float sq_c = 0.0f;
    if (active) {
        const uint4 v4 = reinterpret_cast<G_CPTR(uint4)>(val)[tid];
        const uint32_t vw[4] = { v4.x, v4.y, v4.z, v4.w };
        uint32_t gw[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v0, v1;
            hix2_unpack_h2_word(vw[i], v0, v1);
            gw[i] = hix2_pack_h2_bits(g * v0, g * v1);
            hix2_unpack_h2_word(gw[i], gf[2 * i], gf[2 * i + 1]);
            sq_c += gf[2 * i] * gf[2 * i] + gf[2 * i + 1] * gf[2 * i + 1];
        }
        reinterpret_cast<uint4*>(s_gated)[tid] = make_uint4(gw[0], gw[1], gw[2], gw[3]);
    }
    const float inv_c = rsqrtf(hix2_block_sum_256_f32(sq_c, lds_red) * inv_H + eps);
    if (active) {
        const uint4 wc4 = reinterpret_cast<G_CPTR(uint4)>(wc)[tid];
        const uint32_t wcw[4] = { wc4.x, wc4.y, wc4.z, wc4.w };
        uint32_t cw[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float w0, w1;
            hix2_unpack_h2_word(wcw[i], w0, w1);
            cw[i] = hix2_pack_h2_bits(
                (gf[2 * i] * inv_c) * (1.0f + w0),
                (gf[2 * i + 1] * inv_c) * (1.0f + w1));
        }
        reinterpret_cast<uint4*>(s_conv_in)[tid] = make_uint4(cw[0], cw[1], cw[2], cw[3]);
    }
    __syncthreads();

    const bool cw_aligned = ((reinterpret_cast<uint64_t>(conv_w_base) & 7ull) == 0ull);
    #pragma nounroll
    for (uint32_t c = tid; c < H; c += 256u) {
        G_CPTR(uint16_t) __restrict__ conv_w = conv_w_base + static_cast<uint64_t>(c) * 4u;
        G_PTR(uint16_t) __restrict__ conv_st = conv_st_base + static_cast<uint64_t>(c) * 3u;
        const uint16_t ci_u16 = s_conv_in[c];
        const float ci_f = hix2_h_bits2f(ci_u16);
        const uint16_t h0 = conv_st[0];
        const uint16_t h1 = conv_st[1];
        const uint16_t h2 = conv_st[2];
        uint16_t cw0, cw1, cw2, cw3;
        if (cw_aligned) {
            const uint2 w2 = *reinterpret_cast<G_CPTR(uint2)>(conv_w);
            cw0 = static_cast<uint16_t>(w2.x & 0xFFFFu);
            cw1 = static_cast<uint16_t>(w2.x >> 16);
            cw2 = static_cast<uint16_t>(w2.y & 0xFFFFu);
            cw3 = static_cast<uint16_t>(w2.y >> 16);
        } else {
            cw0 = conv_w[0];
            cw1 = conv_w[1];
            cw2 = conv_w[2];
            cw3 = conv_w[3];
        }
        float y = 0.0f;
        y += hix2_h_bits2f(cw0) * hix2_h_bits2f(h0);
        y += hix2_h_bits2f(cw1) * hix2_h_bits2f(h1);
        y += hix2_h_bits2f(cw2) * hix2_h_bits2f(h2);
        y += hix2_h_bits2f(cw3) * ci_f;
        conv_st[0] = h1;
        conv_st[1] = h2;
        conv_st[2] = ci_u16;
        const float yr = hix2_round_f16_f(y);
        const float act = yr / (1.0f + expf(-yr));
        h_io[c] = hix2_f2h_bits(hix2_h_bits2f(h_io[c]) + hix2_h_bits2f(s_gated[c]) + act);
    }
}

// ---------------------------------------------------------------------------
// Q-Tiled QSA FlashAttention Prefill (BR=4, BC=32, D=256, GQA=8, FP16 & INT8)
// ---------------------------------------------------------------------------
template <int M>
__device__ __forceinline__ float hix2_qwen4_dpp_row_xor(float v) {
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x160 + M, 0xF, 0xF, false));
}

template <int N>
__device__ __forceinline__ uint32_t hix2_qwen4_dpp_row_share(uint32_t v) {
    return static_cast<uint32_t>(__builtin_amdgcn_update_dpp(0, static_cast<int>(v), 0x150 + N, 0xF, 0xF, false));
}

__device__ __forceinline__ uint2 hix2_qwen4_i8x4_to_fp16x4(uint32_t b4) {
    const v2h bias = {static_cast<__fp16>(1152.0f), static_cast<__fp16>(1152.0f)};
    const uint32_t u = b4 ^ 0x80808080u;
    const v2h h0 = __builtin_bit_cast(v2h, __builtin_amdgcn_perm(0x64006400u, u, 0x05010500u)) - bias;
    const v2h h1 = __builtin_bit_cast(v2h, __builtin_amdgcn_perm(0x64006400u, u, 0x05030502u)) - bias;
    return make_uint2(__builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1));
}

__device__ __forceinline__ void hix2_qwen4_dequant_i8x4_to_fp16x4_hilo(
    uint32_t b4, uint32_t meta, uint2& hi_out, uint2& lo_out) {
    float sc = 0.0f, zp = 0.0f;
    hix2_unpack_h2_word(meta, sc, zp);
    const v2h bias = {static_cast<__fp16>(1152.0f), static_cast<__fp16>(1152.0f)};
    auto dec2 = [sc, zp, bias](uint32_t u, uint32_t sel, uint32_t& hi_w, uint32_t& lo_w) {
        const v2h q_h2 = __builtin_bit_cast(v2h, __builtin_amdgcn_perm(0x64006400u, u, sel)) - bias;
        const float f0 = fmaf(static_cast<float>(q_h2[0]), sc, zp);
        const float f1 = fmaf(static_cast<float>(q_h2[1]), sc, zp);
        const uint32_t hi = hix2_pack_h2_bits(f0, f1);
        float hi0 = 0.0f, hi1 = 0.0f;
        hix2_unpack_h2_word(hi, hi0, hi1);
        hi_w = hi;
        lo_w = hix2_pack_h2_bits(f0 - hi0, f1 - hi1);
    };
    const uint32_t u0 = b4 ^ 0x80808080u;
    uint32_t h0, h1, l0, l1;
    dec2(u0, 0x05010500u, h0, l0);
    dec2(u0, 0x05030502u, h1, l1);
    hi_out = make_uint2(h0, h1);
    lo_out = make_uint2(l0, l1);
}

__device__ __forceinline__ v4u32 hix2_qwen4_dequant_i8x8_to_fp16x8(uint2 b8, uint32_t meta) {
    float sc = 0.0f, zp = 0.0f;
    hix2_unpack_h2_word(meta, sc, zp);
    const v2h bias = {static_cast<__fp16>(1152.0f), static_cast<__fp16>(1152.0f)};
    auto dec2 = [sc, zp, bias](uint32_t u, uint32_t sel) -> uint32_t {
        const v2h q_h2 = __builtin_bit_cast(v2h, __builtin_amdgcn_perm(0x64006400u, u, sel)) - bias;
        const float f0 = fmaf(static_cast<float>(q_h2[0]), sc, zp);
        const float f1 = fmaf(static_cast<float>(q_h2[1]), sc, zp);
        return hix2_pack_h2_bits(f0, f1);
    };
    const uint32_t u0 = b8.x ^ 0x80808080u;
    const uint32_t u1 = b8.y ^ 0x80808080u;
    return v4u32{
        dec2(u0, 0x05010500u),
        dec2(u0, 0x05030502u),
        dec2(u1, 0x05010500u),
        dec2(u1, 0x05030502u)
    };
}

__device__ __forceinline__ void hix2_qwen4_dequant_i8x8_to_fp16x8_hilo(
    uint2 b8, uint32_t meta, v4u32& hi_out, v4u32& lo_out) {
    float sc = 0.0f, zp = 0.0f;
    hix2_unpack_h2_word(meta, sc, zp);
    const v2h bias = {static_cast<__fp16>(1152.0f), static_cast<__fp16>(1152.0f)};
    auto dec2 = [sc, zp, bias](uint32_t u, uint32_t sel, uint32_t& hi_w, uint32_t& lo_w) {
        const v2h q_h2 = __builtin_bit_cast(v2h, __builtin_amdgcn_perm(0x64006400u, u, sel)) - bias;
        const float f0 = fmaf(static_cast<float>(q_h2[0]), sc, zp);
        const float f1 = fmaf(static_cast<float>(q_h2[1]), sc, zp);
        const uint32_t hi = hix2_pack_h2_bits(f0, f1);
        float hi0 = 0.0f, hi1 = 0.0f;
        hix2_unpack_h2_word(hi, hi0, hi1);
        hi_w = hi;
        lo_w = hix2_pack_h2_bits(f0 - hi0, f1 - hi1);
    };
    const uint32_t u0 = b8.x ^ 0x80808080u;
    const uint32_t u1 = b8.y ^ 0x80808080u;
    uint32_t h0, h1, h2, h3, l0, l1, l2, l3;
    dec2(u0, 0x05010500u, h0, l0);
    dec2(u0, 0x05030502u, h1, l1);
    dec2(u1, 0x05010500u, h2, l2);
    dec2(u1, 0x05030502u, h3, l3);
    hi_out = v4u32{h0, h1, h2, h3};
    lo_out = v4u32{l0, l1, l2, l3};
}

template <uint32_t NWaves>
__device__ __forceinline__ uint32_t hix2_qwen4_block_exc_scan_u32(
    uint32_t val,
    uint32_t tid,
    uint32_t* s_wave_scratch,
    uint32_t* out_total) {
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    uint32_t w_inc = val;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up = static_cast<uint32_t>(__shfl_up(static_cast<int>(w_inc), off, HIX2_WAVE_SIZE));
        if (lane >= static_cast<uint32_t>(off)) w_inc += up;
    }
    if (lane == 31u) s_wave_scratch[wave] = w_inc;
    __syncthreads();
    uint32_t base = 0u;
    uint32_t total = 0u;
    #pragma unroll
    for (uint32_t w = 0u; w < NWaves; ++w) {
        const uint32_t wt = s_wave_scratch[w];
        if (w < wave) base += wt;
        total += wt;
    }
    __syncthreads();
    if (out_total != nullptr) *out_total = total;
    return base + w_inc - val;
}

struct alignas(16) QsaPrefillLds {
    static constexpr uint32_t kBR = 4u;
    static constexpr uint32_t kBC = 32u;
    static constexpr uint32_t kG = 8u;
    static constexpr uint32_t kD = 256u;
    static constexpr uint32_t kRows = kBR * kG;
    static constexpr uint32_t kQKStride = 264u;
    static constexpr uint32_t kKHalfStride = 136u;
    static constexpr uint32_t kWinBlks = 4096u;
    static constexpr uint32_t kStepBlks = 256u;
    static constexpr uint32_t kCompCap = 264u;
#if defined(HIX2_RDNA3)
    static constexpr uint32_t kWaves = 4u;
    static constexpr uint32_t kVtStride = 40u;
    static constexpr uint32_t kPStride = 40u;
#else
    static constexpr uint32_t kWaves = 8u;
    static constexpr uint32_t kVHalfStride = 136u;
    static constexpr uint32_t kKI8StrideU32 = 68u;
    static constexpr uint32_t kVI8StrideU32 = 20u;
#endif
    alignas(16) uint16_t sQ[kRows * kQKStride];
#if defined(HIX2_RDNA3)
    union {
        struct {
            alignas(16) uint16_t sK_half[kBC * kKHalfStride];
            alignas(16) uint32_t s_k_meta[kBC][4];
        };
        struct {
            alignas(16) uint16_t sP[kRows * kPStride];
            alignas(16) uint16_t sP_lo[kRows * kPStride];
            alignas(16) uint16_t sVt_64[64u * kVtStride];
        };
        struct {
            alignas(16) uint16_t sP_i8[kRows * kPStride];
            alignas(16) uint16_t sP_i8_lo[kRows * kPStride];
            alignas(16) uint16_t sVt_32[32u * kVtStride];
            alignas(16) uint16_t sVt_32_lo[32u * kVtStride];
        };
    } sKV;
    float s_mx[kRows][2];
    float s_lsum[kRows][2];
#else
    union {
        struct {
            alignas(16) uint16_t sK_half[kBC * kKHalfStride];
            alignas(16) uint32_t s_k_meta[kBC][4];
        };
        alignas(16) uint32_t sV_half[16u * kVHalfStride];
        struct {
            alignas(16) uint32_t sK_i8[kBC * kKI8StrideU32];
            alignas(16) uint32_t s_k_meta_i8[kBC][8];
        };
        struct {
            alignas(16) uint32_t sV_i8[128u * kVI8StrideU32];
            alignas(16) uint32_t s_v_meta_i8[kBC][8];
        };
    } sKV;
#endif
    alignas(16) float s_q_sum[kRows][8];
    alignas(16) uint32_t s_blk_mask_u32[kWinBlks / 8u];
    uint32_t s_comp_blk[kCompCap];
    uint32_t s_kp[kBC];
    uint8_t s_km[kBC];
    uint32_t s_wave_scan[kWaves];
    uint32_t s_tail_sel_u32;
    struct {
        uint64_t q_va;
        uint64_t gate_va;
        uint64_t kv_pool_va;
        uint64_t block_table_va;
        uint64_t sel_blocks_va;
        uint64_t sel_counts_va;
        uint64_t out_va;
        uint64_t partial_ml_va;
        uint64_t partial_acc_va;
        uint32_t t0;
        uint32_t kh;
        uint32_t sp;
        uint32_t num_splits;
        uint32_t m_tokens;
        uint32_t pos_start;
        uint32_t seq_len_total;
        uint32_t num_q_heads;
        uint32_t num_kv_heads;
        uint32_t block_size;
        uint32_t compress_ratio;
        uint32_t max_sel_blocks;
        uint32_t use_sparse;
        float attn_scale;
        uint64_t kv_res_va;
    } params;
    struct {
        uint32_t sp_phase;
        uint32_t win_lo;
        uint32_t win_len;
        uint32_t s_off;
        uint32_t sp_pos;
        uint32_t n_buf;
        uint32_t tile_idx;
        uint32_t tail_bi;
        uint32_t tail_ri;
        uint32_t tail_kp;
    } sp_st;
};

__device__ __forceinline__ uint32_t hix2_qwen4_qsa_resolve_rec_idx(
    const QsaPrefillLds& s_lds,
    uint32_t kp) {
    const uint32_t block_size = s_lds.params.block_size;
    const bool blk16 = (block_size == 16u);
    G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(s_lds.params.block_table_va);
    uint32_t pb = blk_tbl[blk16 ? (kp >> 4) : (kp / block_size)];
    if (s_lds.params.kv_res_va != 0ull) {
        const int32_t m = reinterpret_cast<G_CPTR(int32_t)>(s_lds.params.kv_res_va)[pb];
        pb = (m >= 0) ? static_cast<uint32_t>(m) : 0u;
    }
    const uint32_t ps = blk16 ? (kp & 15u) : (kp % block_size);
    const uint64_t pool_recs = static_cast<uint64_t>(s_lds.params.num_kv_heads) * block_size;
    return static_cast<uint32_t>(
        static_cast<uint64_t>(pb) * 2u * pool_recs +
        static_cast<uint64_t>(s_lds.params.kh) * block_size + ps);
}

template <bool IsSplit>
__device__ __forceinline__ uint32_t hix2_qwen4_qsa_next_sparse_tile(
    QsaPrefillLds& s_lds,
    uint32_t tid) {
    constexpr uint32_t kBR = QsaPrefillLds::kBR;
    constexpr uint32_t kBC = QsaPrefillLds::kBC;
    constexpr uint32_t kWinBlks = QsaPrefillLds::kWinBlks;
    constexpr uint32_t kStepBlks = QsaPrefillLds::kStepBlks;
    constexpr uint32_t kWaves = QsaPrefillLds::kWaves;
#if defined(HIX2_RDNA3)
    constexpr uint32_t kThreads = 128u;
#else
    constexpr uint32_t kThreads = 256u;
#endif
    constexpr uint32_t kBlksPerThr = kStepBlks / kThreads;

    const uint32_t t0 = s_lds.params.t0;
    const uint32_t m_tokens = s_lds.params.m_tokens;
    const uint32_t ntok = (m_tokens - t0 < kBR) ? (m_tokens - t0) : kBR;
    const uint32_t pos_start = s_lds.params.pos_start;
    const uint32_t seq_len_total = s_lds.params.seq_len_total;
    const uint32_t p_first = pos_start + t0;
    const uint32_t p_last = p_first + ntok - 1u;
    const uint32_t hi_all = (p_last + 1u < seq_len_total) ? (p_last + 1u) : seq_len_total;
    const uint32_t R = (s_lds.params.compress_ratio > 0u) ? s_lds.params.compress_ratio : 1u;
    const bool r_pow2 = (R & (R - 1u)) == 0u;
    const uint32_t r_shift = r_pow2 ? static_cast<uint32_t>(__builtin_ctz(R)) : 0u;
    const uint32_t n_vis_tot = seq_len_total / R;
    const uint32_t n_vis_q0 = r_pow2 ? ((p_first + 1u) >> r_shift) : ((p_first + 1u) / R);
    const uint32_t n_vis_first = (n_vis_q0 < n_vis_tot) ? n_vis_q0 : n_vis_tot;
    const uint32_t bc_blks = (R <= kBC) ? (kBC / R) : 1u;
    const uint32_t max_sel_blocks = s_lds.params.max_sel_blocks;
    const uint32_t num_splits = s_lds.params.num_splits;
    const uint32_t sp = s_lds.params.sp;
    const uint64_t sel_blocks_va = s_lds.params.sel_blocks_va;
    const uint64_t sel_counts_va = s_lds.params.sel_counts_va;

    auto& s_blk_mask_u32 = s_lds.s_blk_mask_u32;
    auto& s_comp_blk = s_lds.s_comp_blk;
    auto& s_kp = s_lds.s_kp;
    auto& s_km = s_lds.s_km;
    auto& s_wave_scan = s_lds.s_wave_scan;
    auto& s_tail_sel_u32 = s_lds.s_tail_sel_u32;

    uint32_t sp_phase = s_lds.sp_st.sp_phase;
    uint32_t win_lo = s_lds.sp_st.win_lo;
    uint32_t win_len = s_lds.sp_st.win_len;
    uint32_t s_off = s_lds.sp_st.s_off;
    uint32_t sp_pos = s_lds.sp_st.sp_pos;
    uint32_t n_buf = s_lds.sp_st.n_buf;
    uint32_t tile_idx = s_lds.sp_st.tile_idx;
    uint32_t tail_bi = s_lds.sp_st.tail_bi;
    uint32_t tail_ri = s_lds.sp_st.tail_ri;
    uint32_t tail_kp = s_lds.sp_st.tail_kp;

    uint32_t out_cnt = 0u;
    while (sp_phase < 4u) {
        if (sp_phase == 0u) {
            if (win_lo >= n_vis_first) {
                sp_phase = 3u;
                continue;
            }
            const uint32_t win_rem = n_vis_first - win_lo;
            win_len = (win_rem < kWinBlks) ? win_rem : kWinBlks;
            const uint32_t win_u32 = (win_len + 7u) >> 3;
            for (uint32_t i = tid; i < win_u32; i += kThreads) {
                s_blk_mask_u32[i] = 0u;
            }
            __syncthreads();
            for (uint32_t tq = 0u; tq < ntok; ++tq) {
                const uint32_t t_abs = t0 + tq;
                const uint32_t n_sel_tq = reinterpret_cast<G_CPTR(uint32_t)>(sel_counts_va)[t_abs];
                G_CPTR(uint32_t) sb_tq = reinterpret_cast<G_CPTR(uint32_t)>(sel_blocks_va) +
                                         static_cast<uint64_t>(t_abs) * max_sel_blocks;
                for (uint32_t i = tid; i < n_sel_tq; i += kThreads) {
                    const uint32_t b = sb_tq[i];
                    if (b >= win_lo && b < win_lo + win_len) {
                        const uint32_t loc = b - win_lo;
                        atomicOr(&s_blk_mask_u32[loc >> 3], (1u << tq) << ((loc & 7u) * 4u));
                    } else if (win_lo == 0u && b >= n_vis_first && (b - n_vis_first) < 4u) {
                        atomicOr(&s_tail_sel_u32, (1u << tq) << ((b - n_vis_first) * 8u));
                    }
                }
            }
            __syncthreads();
            s_off = 0u;
            sp_phase = 1u;
        } else if (sp_phase == 1u) {
            if (s_off >= win_len) {
                win_lo += kWinBlks;
                sp_phase = (win_lo < n_vis_first) ? 0u : 3u;
                continue;
            }
            const uint32_t b_base = s_off + tid * kBlksPerThr;
            uint32_t local_cnt = 0u;
            uint32_t p0 = 0u;
            uint32_t p1 = 0u;
            #pragma unroll
            for (uint32_t k = 0u; k < kBlksPerThr; ++k) {
                const uint32_t b_loc = b_base + k;
                if (b_loc < win_len) {
                    const uint32_t m = (s_blk_mask_u32[b_loc >> 3] >> ((b_loc & 7u) * 4u)) & 0xFu;
                    if (m != 0u) {
                        const uint32_t val = ((win_lo + b_loc) << 8) | m;
                        if (local_cnt == 0u) p0 = val;
                        else p1 = val;
                        ++local_cnt;
                    }
                }
            }
            uint32_t step_tot = 0u;
            const uint32_t pos_out = hix2_qwen4_block_exc_scan_u32<kWaves>(
                local_cnt, tid, s_wave_scan, &step_tot);
            if (local_cnt > 0u) s_comp_blk[n_buf + pos_out] = p0;
            if constexpr (kBlksPerThr > 1u) {
                if (local_cnt > 1u) s_comp_blk[n_buf + pos_out + 1u] = p1;
            }
            n_buf += step_tot;
            if (step_tot > 0u) __syncthreads();
            s_off += kStepBlks;
            sp_pos = 0u;
            sp_phase = (R * bc_blks == kBC) ? 2u : 1u;
            if (R * bc_blks != kBC && s_off >= win_len) {
                sp_phase = 3u;
            }
        } else if (sp_phase == 2u) {
            if (sp_pos + bc_blks <= n_buf) {
                const bool take = !IsSplit || ((tile_idx % num_splits) == sp);
                if (take) {
                    if (tid < kBC) {
                        const uint32_t bi = tid / R;
                        const uint32_t ri = tid - bi * R;
                        const uint32_t entry = s_comp_blk[sp_pos + bi];
                        s_kp[tid] = hix2_qwen4_qsa_resolve_rec_idx(s_lds, (entry >> 8) * R + ri);
                        s_km[tid] = static_cast<uint8_t>(entry & 0xFFu);
                    }
                }
                sp_pos += bc_blks;
                ++tile_idx;
                if (take) {
                    out_cnt = kBC;
                    break;
                }
            } else {
                const uint32_t rem_b = n_buf - sp_pos;
                if (sp_pos > 0u) {
                    uint32_t tmp_b = 0u;
                    if (tid < rem_b) tmp_b = s_comp_blk[sp_pos + tid];
                    __syncthreads();
                    if (tid < rem_b) s_comp_blk[tid] = tmp_b;
                    n_buf = rem_b;
                    __syncthreads();
                }
                sp_phase = 1u;
            }
        } else {
            uint32_t k_cnt = 0u;
            while (tail_bi < n_buf && k_cnt < kBC) {
                const uint32_t entry = s_comp_blk[tail_bi];
                const uint32_t b_id = entry >> 8;
                const uint8_t b_mask = static_cast<uint8_t>(entry & 0xFFu);
                if (tid == 0u) {
                    s_kp[k_cnt] = hix2_qwen4_qsa_resolve_rec_idx(s_lds, b_id * R + tail_ri);
                    s_km[k_cnt] = b_mask;
                }
                ++k_cnt;
                ++tail_ri;
                if (tail_ri == R) {
                    tail_ri = 0u;
                    ++tail_bi;
                }
            }
            while (tail_kp < hi_all && k_cnt < kBC) {
                const uint32_t kp = tail_kp++;
                uint8_t m_kp = 0u;
                const uint32_t b_kp = r_pow2 ? (kp >> r_shift) : (kp / R);
                const uint32_t b_off = b_kp - n_vis_first;
                for (uint32_t tq = 0u; tq < ntok; ++tq) {
                    const uint32_t p_tq = pos_start + t0 + tq;
                    const uint32_t causal_end_tq = (p_tq + 1u < seq_len_total) ? (p_tq + 1u) : seq_len_total;
                    const uint32_t tail_start_tq = (r_pow2 ? ((p_tq + 1u) >> r_shift) : ((p_tq + 1u) / R)) * R;
                    const bool in_sel = (b_off < 4u) && (((s_tail_sel_u32 >> (b_off * 8u + tq)) & 1u) != 0u);
                    if (kp < causal_end_tq && (kp >= tail_start_tq || in_sel)) {
                        m_kp |= static_cast<uint8_t>(1u << tq);
                    }
                }
                if (m_kp != 0u) {
                    if (tid == 0u) {
                        s_kp[k_cnt] = hix2_qwen4_qsa_resolve_rec_idx(s_lds, kp);
                        s_km[k_cnt] = m_kp;
                    }
                    ++k_cnt;
                }
            }
            if (tail_bi >= n_buf && tail_kp >= hi_all) sp_phase = 4u;
            if (k_cnt > 0u) {
                const bool take = !IsSplit || ((tile_idx % num_splits) == sp);
                ++tile_idx;
                if (take) {
                    out_cnt = k_cnt;
                    break;
                }
            }
        }
    }

    __syncthreads();
    if (tid == 0u) {
        s_lds.sp_st.sp_phase = sp_phase;
        s_lds.sp_st.win_lo = win_lo;
        s_lds.sp_st.win_len = win_len;
        s_lds.sp_st.s_off = s_off;
        s_lds.sp_st.sp_pos = sp_pos;
        s_lds.sp_st.n_buf = n_buf;
        s_lds.sp_st.tile_idx = tile_idx;
        s_lds.sp_st.tail_bi = tail_bi;
        s_lds.sp_st.tail_ri = tail_ri;
        s_lds.sp_st.tail_kp = tail_kp;
    }
    __syncthreads();
    return out_cnt;
}

template <bool IsSplit, bool IsFp16>
__device__ __forceinline__ void hix2_qwen4_qsa_attn_prefill_core_impl(
    QsaPrefillLds& s_lds) {
    constexpr bool is_fp16 = IsFp16;
    constexpr uint32_t kBR = QsaPrefillLds::kBR;
    constexpr uint32_t kBC = QsaPrefillLds::kBC;
    constexpr uint32_t kG = QsaPrefillLds::kG;
    constexpr uint32_t kD = QsaPrefillLds::kD;
    constexpr uint32_t kRows = QsaPrefillLds::kRows;
    constexpr uint32_t kQKStride = QsaPrefillLds::kQKStride;
    constexpr uint32_t kKHalfStride = QsaPrefillLds::kKHalfStride;
    constexpr float kLn2 = 0.6931471805599453f;
#if defined(HIX2_RDNA3)
    constexpr uint32_t kThreads = 128u;
    constexpr uint32_t kVtStride = QsaPrefillLds::kVtStride;
    constexpr uint32_t kPStride = QsaPrefillLds::kPStride;
    auto& sKV = s_lds.sKV;
    auto& s_mx = s_lds.s_mx;
    auto& s_lsum = s_lds.s_lsum;
#else
    constexpr uint32_t kThreads = 256u;
    constexpr uint32_t kVHalfStride = QsaPrefillLds::kVHalfStride;
    auto& sKV = s_lds.sKV;
#endif
    auto& sQ = s_lds.sQ;
    auto& s_q_sum = s_lds.s_q_sum;
    auto& s_kp = s_lds.s_kp;
    auto& s_km = s_lds.s_km;
    auto& s_tail_sel_u32 = s_lds.s_tail_sel_u32;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t ntok = (s_lds.params.m_tokens - s_lds.params.t0 < kBR)
        ? (s_lds.params.m_tokens - s_lds.params.t0) : kBR;
    const uint64_t pool_recs = static_cast<uint64_t>(s_lds.params.num_kv_heads) * s_lds.params.block_size;
    const float attn_scale_l2 = s_lds.params.attn_scale * HIX2_LOG2E;
    G_CPTR(uint8_t) kv_pool_bytes = reinterpret_cast<G_CPTR(uint8_t)>(s_lds.params.kv_pool_va);

    // 1. Load Q[ntok][8][256] into sQ[32][264]
    {
        const uint32_t t0 = s_lds.params.t0;
        const uint32_t kh = s_lds.params.kh;
        const uint32_t num_q_heads = s_lds.params.num_q_heads;
        G_CPTR(uint16_t) q_base = reinterpret_cast<G_CPTR(uint16_t)>(s_lds.params.q_va);
        for (uint32_t idx = tid; idx < kRows * 32u; idx += kThreads) {
            const uint32_t r = idx >> 5;
            const uint32_t c = idx & 31u;
            const uint32_t tq = r >> 3;
            const uint32_t g = r & 7u;
            const uint32_t h = kh * kG + g;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (tq < ntok) {
                qv = reinterpret_cast<G_CPTR(uint4)>(
                    q_base + (static_cast<uint64_t>(t0 + tq) * num_q_heads + h) * kD)[c];
            }
            *reinterpret_cast<uint4*>(&sQ[r * kQKStride + c * 8u]) = qv;
        }
    }

    if (!is_fp16) {
        __syncthreads();
        for (uint32_t idx = tid; idx < kRows * 8u; idx += kThreads) {
            const uint32_t r = idx >> 3;
            const uint32_t g = idx & 7u;
            float qsum = 0.0f;
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint4 qv = *reinterpret_cast<const uint4*>(&sQ[r * kQKStride + g * 32u + u * 8u]);
                const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float f0 = 0.0f, f1 = 0.0f;
                    hix2_unpack_h2_word(qw[p], f0, f1);
                    qsum += f0 + f1;
                }
            }
            s_q_sum[r][g] = qsum;
        }
    }

#if defined(HIX2_RDNA3)
    const uint32_t wg_m = wave >> 1;
    const uint32_t wg_kn = wave & 1u;
    const uint32_t lane_rc = lane & 15u;
    const uint32_t col = static_cast<uint32_t>(hix2_wmma_col(static_cast<int>(lane)));
    const uint32_t tp = tid >> 4;
    const uint32_t cc = tid & 15u;
    hix2_f32x8 o_acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    hix2_f32x8 o_acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    hix2_f32x8 o_acc2 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    hix2_f32x8 o_acc3 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    hix2_f32x8 o_acc4 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    hix2_f32x8 o_acc5 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    hix2_f32x8 o_acc6 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    hix2_f32x8 o_acc7 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m_run[8], l_run[8];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        m_run[ni] = -INFINITY;
        l_run[ni] = 0.0f;
    }
#else
    const uint32_t rg = tid >> 4;
    const uint32_t kg = tid & 15u;
    const uint32_t m_v = tid >> 4;
    f32x4 o0_q0 = {0.f, 0.f, 0.f, 0.f};
    f32x4 o0_q1 = {0.f, 0.f, 0.f, 0.f};
    f32x4 o0_q2 = {0.f, 0.f, 0.f, 0.f};
    f32x4 o0_q3 = {0.f, 0.f, 0.f, 0.f};
    f32x4 o1_q0 = {0.f, 0.f, 0.f, 0.f};
    f32x4 o1_q1 = {0.f, 0.f, 0.f, 0.f};
    f32x4 o1_q2 = {0.f, 0.f, 0.f, 0.f};
    f32x4 o1_q3 = {0.f, 0.f, 0.f, 0.f};
    float m_run[2] = {-INFINITY, -INFINITY};
    float l_run[2] = {0.0f, 0.0f};
#endif

    uint32_t dense_tile = 0u;
    uint32_t dense_hi = 0u;
    if (s_lds.params.use_sparse == 0u) {
        const uint32_t p_first = s_lds.params.pos_start + s_lds.params.t0;
        const uint32_t hi_all = (p_first + ntok < s_lds.params.seq_len_total)
            ? (p_first + ntok) : s_lds.params.seq_len_total;
        const uint32_t n_tiles_dense = (hi_all + kBC - 1u) / kBC;
        dense_tile = IsSplit ? ((s_lds.params.sp * n_tiles_dense) / s_lds.params.num_splits) : 0u;
        dense_hi = IsSplit ? (((s_lds.params.sp + 1u) * n_tiles_dense) / s_lds.params.num_splits) : n_tiles_dense;
    } else {
        if (tid == 0u) s_tail_sel_u32 = 0u;
        __syncthreads();
        const uint32_t p_first = s_lds.params.pos_start + s_lds.params.t0;
        const uint32_t R = (s_lds.params.compress_ratio > 0u) ? s_lds.params.compress_ratio : 1u;
        const uint32_t n_vis_tot = s_lds.params.seq_len_total / R;
        const uint32_t n_vis_q0 = (p_first + 1u) / R;
        const uint32_t n_vis_first = (n_vis_q0 < n_vis_tot) ? n_vis_q0 : n_vis_tot;
        if (n_vis_first == 0u) {
            const uint32_t t0 = s_lds.params.t0;
            const uint32_t max_sel_blocks = s_lds.params.max_sel_blocks;
            for (uint32_t tq = 0u; tq < ntok; ++tq) {
                const uint32_t t_abs = t0 + tq;
                const uint32_t n_sel_tq = reinterpret_cast<G_CPTR(uint32_t)>(s_lds.params.sel_counts_va)[t_abs];
                G_CPTR(uint32_t) sb_tq = reinterpret_cast<G_CPTR(uint32_t)>(s_lds.params.sel_blocks_va) +
                                         static_cast<uint64_t>(t_abs) * max_sel_blocks;
                for (uint32_t i = tid; i < n_sel_tq; i += kThreads) {
                    const uint32_t b = sb_tq[i];
                    if (b < 4u) {
                        atomicOr(&s_tail_sel_u32, (1u << tq) << (b * 8u));
                    }
                }
            }
            __syncthreads();
            if (tid == 0u) s_lds.sp_st.sp_phase = 3u;
            __syncthreads();
        }
    }

    while (true) {
        uint32_t tile_n = 0u;
        if (s_lds.params.use_sparse == 0u) {
            if (dense_tile < dense_hi) {
                const uint32_t t0 = s_lds.params.t0;
                const uint32_t pos_start = s_lds.params.pos_start;
                const uint32_t seq_len_total = s_lds.params.seq_len_total;
                const uint32_t p_first = pos_start + t0;
                const uint32_t hi_all = (p_first + ntok < seq_len_total) ? (p_first + ntok) : seq_len_total;
                const uint8_t full_mask = static_cast<uint8_t>((1u << ntok) - 1u);
                const uint32_t n0 = dense_tile * kBC;
                const uint32_t rem = hi_all - n0;
                tile_n = (rem < kBC) ? rem : kBC;
                if (tid < tile_n) {
                    const uint32_t kp = n0 + tid;
                    s_kp[tid] = hix2_qwen4_qsa_resolve_rec_idx(s_lds, kp);
                    uint8_t m_kp = 0u;
                    if (n0 + kBC - 1u <= p_first && n0 + kBC <= seq_len_total) {
                        m_kp = full_mask;
                    } else {
                        for (uint32_t tq = 0u; tq < ntok; ++tq) {
                            const uint32_t p_tq = pos_start + t0 + tq;
                            if (kp <= p_tq && kp < seq_len_total) m_kp |= static_cast<uint8_t>(1u << tq);
                        }
                    }
                    s_km[tid] = m_kp;
                }
                ++dense_tile;
            }
        } else {
            tile_n = hix2_qwen4_qsa_next_sparse_tile<IsSplit>(s_lds, tid);
        }
        if (tile_n == 0u) break;
        __syncthreads();

#if defined(HIX2_RDNA3)
        // QK^T in two 128-dim halves (sK_half[32 * 136], zero sK_lo)
        hix2_f32x8 s_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const uint32_t q_row = wg_m * 16u + lane_rc;
        const uint32_t k_row = wg_kn * 16u + lane_rc;
        const uint32_t key_j = wg_kn * 16u + col;
        #pragma nounroll
        for (uint32_t d_half = 0u; d_half < 2u; ++d_half) {
            const uint32_t key = tid >> 2;
            const uint32_t grp_loc = tid & 3u;
            if (key < tile_n) {
                const uint64_t rec_idx = static_cast<uint64_t>(s_kp[key]);
                if (is_fp16) {
                    G_CPTR(uint4) k4 = reinterpret_cast<G_CPTR(uint4)>(
                        kv_pool_bytes + rec_idx * 512ull + d_half * 256ull + grp_loc * 64ull);
                    uint4* dst = reinterpret_cast<uint4*>(&sKV.sK_half[key * kKHalfStride + grp_loc * 32u]);
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) dst[u] = k4[u];
                } else {
                    G_CPTR(uint8_t) k_rec = kv_pool_bytes + rec_idx * 288ull;
                    const uint32_t grp = d_half * 4u + grp_loc;
                    sKV.s_k_meta[key][grp_loc] = *reinterpret_cast<G_CPTR(uint32_t)>(k_rec + 256u + grp * 4u);
                    G_CPTR(uint2) k2 = reinterpret_cast<G_CPTR(uint2)>(k_rec + grp * 32u);
                    v4u32* dst = reinterpret_cast<v4u32*>(&sKV.sK_half[key * kKHalfStride + grp_loc * 32u]);
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) dst[u] = hix2_qwen4_i8x8_to_fp16x8(k2[u]);
                }
            } else {
                uint4* dst = reinterpret_cast<uint4*>(&sKV.sK_half[key * kKHalfStride + grp_loc * 32u]);
                #pragma unroll
                for (int u = 0; u < 4; ++u) dst[u] = make_uint4(0u, 0u, 0u, 0u);
                if (!is_fp16) sKV.s_k_meta[key][grp_loc] = 0u;
            }
            __syncthreads();

            if (is_fp16) {
                #pragma nounroll
                for (uint32_t kt = 0u; kt < 8u; ++kt) {
                    const v4u32 q_lo = *reinterpret_cast<const v4u32*>(&sQ[q_row * kQKStride + d_half * 128u + kt * 16u]);
                    const v4u32 q_hi = *reinterpret_cast<const v4u32*>(&sQ[q_row * kQKStride + d_half * 128u + kt * 16u + 8u]);
                    const v4u32 k_lo = *reinterpret_cast<const v4u32*>(&sKV.sK_half[k_row * kKHalfStride + kt * 16u]);
                    const v4u32 k_hi = *reinterpret_cast<const v4u32*>(&sKV.sK_half[k_row * kKHalfStride + kt * 16u + 8u]);
                    s_acc = hix2_wmma_f32_f16(
                        hix2_wmma_pack_f16x16(q_lo, q_hi),
                        hix2_wmma_pack_f16x16(k_lo, k_hi),
                        s_acc);
                    __builtin_amdgcn_sched_barrier(0);
                }
            } else {
                #pragma nounroll
                for (uint32_t g_loc = 0u; g_loc < 4u; ++g_loc) {
                    hix2_f32x8 g_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    #pragma unroll
                    for (uint32_t u = 0u; u < 2u; ++u) {
                        const uint32_t kt = g_loc * 2u + u;
                        const v4u32 q_lo = *reinterpret_cast<const v4u32*>(&sQ[q_row * kQKStride + d_half * 128u + kt * 16u]);
                        const v4u32 q_hi = *reinterpret_cast<const v4u32*>(&sQ[q_row * kQKStride + d_half * 128u + kt * 16u + 8u]);
                        const v4u32 k_lo = *reinterpret_cast<const v4u32*>(&sKV.sK_half[k_row * kKHalfStride + kt * 16u]);
                        const v4u32 k_hi = *reinterpret_cast<const v4u32*>(&sKV.sK_half[k_row * kKHalfStride + kt * 16u + 8u]);
                        g_acc = hix2_wmma_f32_f16(
                            hix2_wmma_pack_f16x16(q_lo, q_hi),
                            hix2_wmma_pack_f16x16(k_lo, k_hi),
                            g_acc);
                    }
                    float k_sc = 0.0f, k_zp = 0.0f;
                    hix2_unpack_h2_word(sKV.s_k_meta[key_j][g_loc], k_sc, k_zp);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t rr = wg_m * 16u + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
                        const float qs = s_q_sum[rr][d_half * 4u + g_loc];
                        s_acc[i] = fmaf(g_acc[i], k_sc, fmaf(qs, k_zp, s_acc[i]));
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
            __syncthreads();
        }

        const uint8_t key_mask = (key_j < tile_n) ? s_km[key_j] : 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t rr = wg_m * 16u + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
            const uint32_t tq = rr >> 3;
            const bool vis = ((key_mask >> tq) & 1u) != 0u;
            const float sv = vis ? (s_acc[i] * attn_scale_l2) : -INFINITY;
            s_acc[i] = sv;
            float mx = sv;
            mx = fmaxf(mx, hix2_qwen4_dpp_row_xor<1>(mx));
            mx = fmaxf(mx, hix2_qwen4_dpp_row_xor<2>(mx));
            mx = fmaxf(mx, hix2_qwen4_dpp_row_xor<4>(mx));
            mx = fmaxf(mx, hix2_qwen4_dpp_row_xor<8>(mx));
            if (lane_rc == 0u) s_mx[rr][wg_kn] = mx;
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t rr = wg_m * 16u + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
            const float mx = fmaxf(s_mx[rr][0], s_mx[rr][1]);
            float p = 0.0f;
            if (mx > -INFINITY) {
                const float m_new = fmaxf(m_run[i], mx);
                const float o_scale = (m_run[i] == -INFINITY) ? 0.0f : hw_exp2_f32(m_run[i] - m_new);
                m_run[i] = m_new;
                l_run[i] *= o_scale;
                p = (s_acc[i] == -INFINITY) ? 0.0f : hw_exp2_f32(s_acc[i] - m_new);
                o_acc0[i] *= o_scale;
                o_acc1[i] *= o_scale;
                o_acc2[i] *= o_scale;
                o_acc3[i] *= o_scale;
                o_acc4[i] *= o_scale;
                o_acc5[i] *= o_scale;
                o_acc6[i] *= o_scale;
                o_acc7[i] *= o_scale;
            }
            const uint16_t p_hi = hix2_f2h_bits(p);
            if (is_fp16) {
                sKV.sP[rr * kPStride + key_j] = p_hi;
            } else {
                sKV.sP_i8[rr * kPStride + key_j] = p_hi;
                sKV.sP_i8_lo[rr * kPStride + key_j] = hix2_f2h_bits(p - hix2_h_bits2f(p_hi));
            }
            float ls = p;
            ls += hix2_qwen4_dpp_row_xor<1>(ls);
            ls += hix2_qwen4_dpp_row_xor<2>(ls);
            ls += hix2_qwen4_dpp_row_xor<4>(ls);
            ls += hix2_qwen4_dpp_row_xor<8>(ls);
            if (lane_rc == 0u) s_lsum[rr][wg_kn] = ls;
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t rr = wg_m * 16u + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
            l_run[i] += s_lsum[rr][0] + s_lsum[rr][1];
        }

        if (is_fp16) {
            // FP16 PV: 4 chunks of 64 dims (both wg_kn=0 and wg_kn=1 active in every chunk)
            #pragma nounroll
            for (uint32_t chunk64 = 0u; chunk64 < 4u; ++chunk64) {
                auto load_v_qtr = [&](uint32_t kidx) -> uint2 {
                    if (kidx >= tile_n) return make_uint2(0u, 0u);
                    const uint64_t rec_idx = static_cast<uint64_t>(s_kp[kidx]) + pool_recs;
                    G_CPTR(uint2) vp = reinterpret_cast<G_CPTR(uint2)>(kv_pool_bytes + rec_idx * 512ull + chunk64 * 128ull);
                    return vp[cc];
                };
                const uint32_t ka = ((tp & 3u) * 2u) + ((tp >> 2) * 16u);
                const uint2 va0 = load_v_qtr(ka);
                const uint2 va1 = load_v_qtr(ka + 1u);
                const uint2 vb0 = load_v_qtr(ka + 8u);
                const uint2 vb1 = load_v_qtr(ka + 9u);
                const uint32_t va0w[2] = {va0.x, va0.y};
                const uint32_t va1w[2] = {va1.x, va1.y};
                const uint32_t vb0w[2] = {vb0.x, vb0.y};
                const uint32_t vb1w[2] = {vb1.x, vb1.y};
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint32_t d0 = cc * 4u + static_cast<uint32_t>(j) * 2u;
                    *reinterpret_cast<uint32_t*>(&sKV.sVt_64[d0 * kVtStride + ka]) =
                        __builtin_amdgcn_perm(va1w[j], va0w[j], 0x05040100u);
                    *reinterpret_cast<uint32_t*>(&sKV.sVt_64[(d0 + 1u) * kVtStride + ka]) =
                        __builtin_amdgcn_perm(va1w[j], va0w[j], 0x07060302u);
                    *reinterpret_cast<uint32_t*>(&sKV.sVt_64[d0 * kVtStride + ka + 8u]) =
                        __builtin_amdgcn_perm(vb1w[j], vb0w[j], 0x05040100u);
                    *reinterpret_cast<uint32_t*>(&sKV.sVt_64[(d0 + 1u) * kVtStride + ka + 8u]) =
                        __builtin_amdgcn_perm(vb1w[j], vb0w[j], 0x07060302u);
                }
                __syncthreads();

                hix2_f32x8 loc_acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
                hix2_f32x8 loc_acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (uint32_t ki = 0u; ki < 2u; ++ki) {
                    const v4u32 p_lo = *reinterpret_cast<const v4u32*>(&sKV.sP[q_row * kPStride + ki * 16u]);
                    const v4u32 p_hi = *reinterpret_cast<const v4u32*>(&sKV.sP[q_row * kPStride + ki * 16u + 8u]);
                    const hix2_f16x16 p_frag = hix2_wmma_pack_f16x16(p_lo, p_hi);
                    const uint32_t d_row0 = wg_kn * 32u + lane_rc;
                    const v4u32 v0_lo = *reinterpret_cast<const v4u32*>(&sKV.sVt_64[d_row0 * kVtStride + ki * 16u]);
                    const v4u32 v0_hi = *reinterpret_cast<const v4u32*>(&sKV.sVt_64[d_row0 * kVtStride + ki * 16u + 8u]);
                    loc_acc0 = hix2_wmma_f32_f16(
                        p_frag, hix2_wmma_pack_f16x16(v0_lo, v0_hi), loc_acc0);
                    const uint32_t d_row1 = wg_kn * 32u + 16u + lane_rc;
                    const v4u32 v1_lo = *reinterpret_cast<const v4u32*>(&sKV.sVt_64[d_row1 * kVtStride + ki * 16u]);
                    const v4u32 v1_hi = *reinterpret_cast<const v4u32*>(&sKV.sVt_64[d_row1 * kVtStride + ki * 16u + 8u]);
                    loc_acc1 = hix2_wmma_f32_f16(
                        p_frag, hix2_wmma_pack_f16x16(v1_lo, v1_hi), loc_acc1);
                    __builtin_amdgcn_sched_barrier(0);
                }
                switch (chunk64) {
                    case 0u: o_acc0 += loc_acc0; o_acc1 += loc_acc1; break;
                    case 1u: o_acc2 += loc_acc0; o_acc3 += loc_acc1; break;
                    case 2u: o_acc4 += loc_acc0; o_acc5 += loc_acc1; break;
                    default: o_acc6 += loc_acc0; o_acc7 += loc_acc1; break;
                }
                __syncthreads();
            }
        } else {
            // INT8 PV: 8 groups of 32 dims (both wg_kn=0 and wg_kn=1 active in every group)
            const uint32_t k_pair = tid >> 3;
            const uint32_t seg = tid & 7u;
            #pragma nounroll
            for (uint32_t g = 0u; g < 8u; ++g) {
                auto load_v_grp = [&](uint32_t kidx, uint2& lo_out) -> uint2 {
                    if (kidx >= tile_n) {
                        lo_out = make_uint2(0u, 0u);
                        return make_uint2(0u, 0u);
                    }
                    const uint64_t rec_idx = static_cast<uint64_t>(s_kp[kidx]) + pool_recs;
                    G_CPTR(uint8_t) v_rec = kv_pool_bytes + rec_idx * 288ull;
                    const uint32_t b4 = reinterpret_cast<G_CPTR(uint32_t)>(v_rec + g * 32u)[seg];
                    const uint32_t m = *reinterpret_cast<G_CPTR(uint32_t)>(v_rec + 256u + g * 4u);
                    uint2 hi_v;
                    hix2_qwen4_dequant_i8x4_to_fp16x4_hilo(b4, m, hi_v, lo_out);
                    return hi_v;
                };
                uint2 v0_lo, v1_lo;
                const uint2 v0 = load_v_grp(2u * k_pair, v0_lo);
                const uint2 v1 = load_v_grp(2u * k_pair + 1u, v1_lo);
                const uint32_t v0w[2] = {v0.x, v0.y};
                const uint32_t v1w[2] = {v1.x, v1.y};
                const uint32_t v0lw[2] = {v0_lo.x, v0_lo.y};
                const uint32_t v1lw[2] = {v1_lo.x, v1_lo.y};
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint32_t d0 = seg * 4u + static_cast<uint32_t>(j) * 2u;
                    *reinterpret_cast<uint32_t*>(&sKV.sVt_32[d0 * kVtStride + 2u * k_pair]) =
                        __builtin_amdgcn_perm(v1w[j], v0w[j], 0x05040100u);
                    *reinterpret_cast<uint32_t*>(&sKV.sVt_32[(d0 + 1u) * kVtStride + 2u * k_pair]) =
                        __builtin_amdgcn_perm(v1w[j], v0w[j], 0x07060302u);
                    *reinterpret_cast<uint32_t*>(&sKV.sVt_32_lo[d0 * kVtStride + 2u * k_pair]) =
                        __builtin_amdgcn_perm(v1lw[j], v0lw[j], 0x05040100u);
                    *reinterpret_cast<uint32_t*>(&sKV.sVt_32_lo[(d0 + 1u) * kVtStride + 2u * k_pair]) =
                        __builtin_amdgcn_perm(v1lw[j], v0lw[j], 0x07060302u);
                }
                __syncthreads();

                hix2_f32x8 loc_acc = {0, 0, 0, 0, 0, 0, 0, 0};
                const uint32_t d_row = wg_kn * 16u + lane_rc;
                #pragma unroll
                for (uint32_t ki = 0u; ki < 2u; ++ki) {
                    const v4u32 v_lo = *reinterpret_cast<const v4u32*>(&sKV.sVt_32[d_row * kVtStride + ki * 16u]);
                    const v4u32 v_hi = *reinterpret_cast<const v4u32*>(&sKV.sVt_32[d_row * kVtStride + ki * 16u + 8u]);
                    const hix2_f16x16 v_frag = hix2_wmma_pack_f16x16(v_lo, v_hi);
                    const v4u32 p_lo = *reinterpret_cast<const v4u32*>(&sKV.sP_i8[q_row * kPStride + ki * 16u]);
                    const v4u32 p_hi = *reinterpret_cast<const v4u32*>(&sKV.sP_i8[q_row * kPStride + ki * 16u + 8u]);
                    loc_acc = hix2_wmma_f32_f16(hix2_wmma_pack_f16x16(p_lo, p_hi), v_frag, loc_acc);
                    const v4u32 plo_lo = *reinterpret_cast<const v4u32*>(&sKV.sP_i8_lo[q_row * kPStride + ki * 16u]);
                    const v4u32 plo_hi = *reinterpret_cast<const v4u32*>(&sKV.sP_i8_lo[q_row * kPStride + ki * 16u + 8u]);
                    loc_acc = hix2_wmma_f32_f16(hix2_wmma_pack_f16x16(plo_lo, plo_hi), v_frag, loc_acc);
                }
                #pragma unroll
                for (uint32_t ki = 0u; ki < 2u; ++ki) {
                    const v4u32 p_lo = *reinterpret_cast<const v4u32*>(&sKV.sP_i8[q_row * kPStride + ki * 16u]);
                    const v4u32 p_hi = *reinterpret_cast<const v4u32*>(&sKV.sP_i8[q_row * kPStride + ki * 16u + 8u]);
                    const v4u32 vlo_lo = *reinterpret_cast<const v4u32*>(&sKV.sVt_32_lo[d_row * kVtStride + ki * 16u]);
                    const v4u32 vlo_hi = *reinterpret_cast<const v4u32*>(&sKV.sVt_32_lo[d_row * kVtStride + ki * 16u + 8u]);
                    loc_acc = hix2_wmma_f32_f16(
                        hix2_wmma_pack_f16x16(p_lo, p_hi),
                        hix2_wmma_pack_f16x16(vlo_lo, vlo_hi),
                        loc_acc);
                }
                switch (g) {
                    case 0u: o_acc0 += loc_acc; break;
                    case 1u: o_acc1 += loc_acc; break;
                    case 2u: o_acc2 += loc_acc; break;
                    case 3u: o_acc3 += loc_acc; break;
                    case 4u: o_acc4 += loc_acc; break;
                    case 5u: o_acc5 += loc_acc; break;
                    case 6u: o_acc6 += loc_acc; break;
                    default: o_acc7 += loc_acc; break;
                }
                __syncthreads();
            }
        }
#else
        // RDNA2 (256 threads)
        float sacc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
        uint4 v0_u4 = make_uint4(0u, 0u, 0u, 0u);
        uint4 v1_u4 = make_uint4(0u, 0u, 0u, 0u);
        uint32_t v_meta_val = 0u;
        const uint32_t k_pair = tid >> 4;
        const uint32_t seg16 = tid & 15u;
        const uint32_t v_key0 = k_pair;
        const uint32_t v_key1 = k_pair + 16u;

        if (is_fp16) {
            #pragma nounroll
            for (uint32_t d_half = 0u; d_half < 2u; ++d_half) {
                const uint32_t key = tid >> 3;
                const uint32_t seg = tid & 7u;
                if (key < tile_n) {
                    const uint64_t rec_idx = static_cast<uint64_t>(s_kp[key]);
                    G_CPTR(uint4) k4 = reinterpret_cast<G_CPTR(uint4)>(
                        kv_pool_bytes + rec_idx * 512ull + d_half * 256ull + seg * 32ull);
                    uint4* dst = reinterpret_cast<uint4*>(&sKV.sK_half[key * kKHalfStride + seg * 16u]);
                    dst[0] = k4[0];
                    dst[1] = k4[1];
                } else {
                    uint4* dst = reinterpret_cast<uint4*>(&sKV.sK_half[key * kKHalfStride + seg * 16u]);
                    dst[0] = make_uint4(0u, 0u, 0u, 0u);
                    dst[1] = make_uint4(0u, 0u, 0u, 0u);
                }
                __syncthreads();

                #pragma nounroll
                for (uint32_t dch = 0u; dch < 16u; ++dch) {
                    const uint4 k0 = *reinterpret_cast<const uint4*>(&sKV.sK_half[kg * kKHalfStride + dch * 8u]);
                    const uint4 k1 = *reinterpret_cast<const uint4*>(&sKV.sK_half[(kg + 16u) * kKHalfStride + dch * 8u]);
                    const uint4 q0 = *reinterpret_cast<const uint4*>(&sQ[(2u * rg) * kQKStride + d_half * 128u + dch * 8u]);
                    const uint4 q1 = *reinterpret_cast<const uint4*>(&sQ[(2u * rg + 1u) * kQKStride + d_half * 128u + dch * 8u]);
                    sacc[0][0] = hix2_dot2_u32(q0.x, k0.x, sacc[0][0]);
                    sacc[0][0] = hix2_dot2_u32(q0.y, k0.y, sacc[0][0]);
                    sacc[0][0] = hix2_dot2_u32(q0.z, k0.z, sacc[0][0]);
                    sacc[0][0] = hix2_dot2_u32(q0.w, k0.w, sacc[0][0]);
                    sacc[0][1] = hix2_dot2_u32(q0.x, k1.x, sacc[0][1]);
                    sacc[0][1] = hix2_dot2_u32(q0.y, k1.y, sacc[0][1]);
                    sacc[0][1] = hix2_dot2_u32(q0.z, k1.z, sacc[0][1]);
                    sacc[0][1] = hix2_dot2_u32(q0.w, k1.w, sacc[0][1]);
                    sacc[1][0] = hix2_dot2_u32(q1.x, k0.x, sacc[1][0]);
                    sacc[1][0] = hix2_dot2_u32(q1.y, k0.y, sacc[1][0]);
                    sacc[1][0] = hix2_dot2_u32(q1.z, k0.z, sacc[1][0]);
                    sacc[1][0] = hix2_dot2_u32(q1.w, k0.w, sacc[1][0]);
                    sacc[1][1] = hix2_dot2_u32(q1.x, k1.x, sacc[1][1]);
                    sacc[1][1] = hix2_dot2_u32(q1.y, k1.y, sacc[1][1]);
                    sacc[1][1] = hix2_dot2_u32(q1.z, k1.z, sacc[1][1]);
                    sacc[1][1] = hix2_dot2_u32(q1.w, k1.w, sacc[1][1]);
                    __builtin_amdgcn_sched_barrier(0);
                }
                __syncthreads();
            }
        } else {
            // INT8: Joint coalesced K + V uint4 global load (V stays in registers across QK^T)
            const uint32_t key = tid >> 3;
            const uint32_t seg = tid & 7u;
            uint4 k0_u4 = make_uint4(0u, 0u, 0u, 0u);
            uint4 k1_u4 = make_uint4(0u, 0u, 0u, 0u);
            uint32_t k_meta_val = 0u;
            if (key < tile_n) {
                const uint64_t k_rec_idx = static_cast<uint64_t>(s_kp[key]);
                G_CPTR(uint8_t) k_rec = kv_pool_bytes + k_rec_idx * 288ull;
                G_CPTR(uint4) k4 = reinterpret_cast<G_CPTR(uint4)>(k_rec + seg * 32u);
                k0_u4 = k4[0];
                k1_u4 = k4[1];
                k_meta_val = *reinterpret_cast<G_CPTR(uint32_t)>(k_rec + 256u + seg * 4u);
            }
            {
                const uint32_t meta_g = seg16 & 7u;
                if (v_key0 < tile_n) {
                    const uint64_t v_rec0_idx = static_cast<uint64_t>(s_kp[v_key0]) + pool_recs;
                    G_CPTR(uint8_t) v_rec0 = kv_pool_bytes + v_rec0_idx * 288ull;
                    v0_u4 = reinterpret_cast<G_CPTR(uint4)>(v_rec0)[seg16];
                    if (seg16 < 8u) {
                        v_meta_val = *reinterpret_cast<G_CPTR(uint32_t)>(v_rec0 + 256u + meta_g * 4u);
                    }
                }
                if (v_key1 < tile_n) {
                    const uint64_t v_rec1_idx = static_cast<uint64_t>(s_kp[v_key1]) + pool_recs;
                    G_CPTR(uint8_t) v_rec1 = kv_pool_bytes + v_rec1_idx * 288ull;
                    v1_u4 = reinterpret_cast<G_CPTR(uint4)>(v_rec1)[seg16];
                    if (seg16 >= 8u) {
                        v_meta_val = *reinterpret_cast<G_CPTR(uint32_t)>(v_rec1 + 256u + meta_g * 4u);
                    }
                }
            }
            *reinterpret_cast<uint4*>(&sKV.sK_i8[key * QsaPrefillLds::kKI8StrideU32 + seg * 8u]) = k0_u4;
            *reinterpret_cast<uint4*>(&sKV.sK_i8[key * QsaPrefillLds::kKI8StrideU32 + seg * 8u + 4u]) = k1_u4;
            sKV.s_k_meta_i8[key][seg] = k_meta_val;
            __syncthreads();

            #pragma nounroll
            for (uint32_t g = 0u; g < 8u; ++g) {
                float gdot[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
                #pragma nounroll
                for (uint32_t half_g = 0u; half_g < 2u; ++half_g) {
                    const uint4 k0_a = *reinterpret_cast<const uint4*>(
                        &sKV.sK_i8[kg * QsaPrefillLds::kKI8StrideU32 + g * 8u + half_g * 4u]);
                    const uint4 k1_a = *reinterpret_cast<const uint4*>(
                        &sKV.sK_i8[(kg + 16u) * QsaPrefillLds::kKI8StrideU32 + g * 8u + half_g * 4u]);
                    const v4u32 k0_f0 = hix2_qwen4_i8x8_to_fp16x8(make_uint2(k0_a.x, k0_a.y));
                    const v4u32 k0_f1 = hix2_qwen4_i8x8_to_fp16x8(make_uint2(k0_a.z, k0_a.w));
                    const v4u32 k1_f0 = hix2_qwen4_i8x8_to_fp16x8(make_uint2(k1_a.x, k1_a.y));
                    const v4u32 k1_f1 = hix2_qwen4_i8x8_to_fp16x8(make_uint2(k1_a.z, k1_a.w));
                    const uint4 q0_0 = *reinterpret_cast<const uint4*>(
                        &sQ[(2u * rg) * kQKStride + g * 32u + half_g * 16u]);
                    const uint4 q0_1 = *reinterpret_cast<const uint4*>(
                        &sQ[(2u * rg) * kQKStride + g * 32u + half_g * 16u + 8u]);
                    const uint4 q1_0 = *reinterpret_cast<const uint4*>(
                        &sQ[(2u * rg + 1u) * kQKStride + g * 32u + half_g * 16u]);
                    const uint4 q1_1 = *reinterpret_cast<const uint4*>(
                        &sQ[(2u * rg + 1u) * kQKStride + g * 32u + half_g * 16u + 8u]);
                    gdot[0][0] = hix2_dot2_u32(q0_0.x, k0_f0[0], gdot[0][0]);
                    gdot[0][0] = hix2_dot2_u32(q0_0.y, k0_f0[1], gdot[0][0]);
                    gdot[0][0] = hix2_dot2_u32(q0_0.z, k0_f0[2], gdot[0][0]);
                    gdot[0][0] = hix2_dot2_u32(q0_0.w, k0_f0[3], gdot[0][0]);
                    gdot[0][0] = hix2_dot2_u32(q0_1.x, k0_f1[0], gdot[0][0]);
                    gdot[0][0] = hix2_dot2_u32(q0_1.y, k0_f1[1], gdot[0][0]);
                    gdot[0][0] = hix2_dot2_u32(q0_1.z, k0_f1[2], gdot[0][0]);
                    gdot[0][0] = hix2_dot2_u32(q0_1.w, k0_f1[3], gdot[0][0]);
                    gdot[0][1] = hix2_dot2_u32(q0_0.x, k1_f0[0], gdot[0][1]);
                    gdot[0][1] = hix2_dot2_u32(q0_0.y, k1_f0[1], gdot[0][1]);
                    gdot[0][1] = hix2_dot2_u32(q0_0.z, k1_f0[2], gdot[0][1]);
                    gdot[0][1] = hix2_dot2_u32(q0_0.w, k1_f0[3], gdot[0][1]);
                    gdot[0][1] = hix2_dot2_u32(q0_1.x, k1_f1[0], gdot[0][1]);
                    gdot[0][1] = hix2_dot2_u32(q0_1.y, k1_f1[1], gdot[0][1]);
                    gdot[0][1] = hix2_dot2_u32(q0_1.z, k1_f1[2], gdot[0][1]);
                    gdot[0][1] = hix2_dot2_u32(q0_1.w, k1_f1[3], gdot[0][1]);
                    gdot[1][0] = hix2_dot2_u32(q1_0.x, k0_f0[0], gdot[1][0]);
                    gdot[1][0] = hix2_dot2_u32(q1_0.y, k0_f0[1], gdot[1][0]);
                    gdot[1][0] = hix2_dot2_u32(q1_0.z, k0_f0[2], gdot[1][0]);
                    gdot[1][0] = hix2_dot2_u32(q1_0.w, k0_f0[3], gdot[1][0]);
                    gdot[1][0] = hix2_dot2_u32(q1_1.x, k0_f1[0], gdot[1][0]);
                    gdot[1][0] = hix2_dot2_u32(q1_1.y, k0_f1[1], gdot[1][0]);
                    gdot[1][0] = hix2_dot2_u32(q1_1.z, k0_f1[2], gdot[1][0]);
                    gdot[1][0] = hix2_dot2_u32(q1_1.w, k0_f1[3], gdot[1][0]);
                    gdot[1][1] = hix2_dot2_u32(q1_0.x, k1_f0[0], gdot[1][1]);
                    gdot[1][1] = hix2_dot2_u32(q1_0.y, k1_f0[1], gdot[1][1]);
                    gdot[1][1] = hix2_dot2_u32(q1_0.z, k1_f0[2], gdot[1][1]);
                    gdot[1][1] = hix2_dot2_u32(q1_0.w, k1_f0[3], gdot[1][1]);
                    gdot[1][1] = hix2_dot2_u32(q1_1.x, k1_f1[0], gdot[1][1]);
                    gdot[1][1] = hix2_dot2_u32(q1_1.y, k1_f1[1], gdot[1][1]);
                    gdot[1][1] = hix2_dot2_u32(q1_1.z, k1_f1[2], gdot[1][1]);
                    gdot[1][1] = hix2_dot2_u32(q1_1.w, k1_f1[3], gdot[1][1]);
                }
                float sc0 = 0.0f, zp0 = 0.0f, sc1 = 0.0f, zp1 = 0.0f;
                hix2_unpack_h2_word(sKV.s_k_meta_i8[kg][g], sc0, zp0);
                hix2_unpack_h2_word(sKV.s_k_meta_i8[kg + 16u][g], sc1, zp1);
                const float qs0 = s_q_sum[2u * rg][g];
                const float qs1 = s_q_sum[2u * rg + 1u][g];
                sacc[0][0] = fmaf(gdot[0][0], sc0, fmaf(qs0, zp0, sacc[0][0]));
                sacc[0][1] = fmaf(gdot[0][1], sc1, fmaf(qs0, zp1, sacc[0][1]));
                sacc[1][0] = fmaf(gdot[1][0], sc0, fmaf(qs1, zp0, sacc[1][0]));
                sacc[1][1] = fmaf(gdot[1][1], sc1, fmaf(qs1, zp1, sacc[1][1]));
                __builtin_amdgcn_sched_barrier(0);
            }
            __syncthreads();
        }

        // Online softmax in registers (DPP over 16 lanes)
        uint32_t pk[2] = {0u, 0u};
        uint32_t pk_lo[2] = {0u, 0u};
        float p_f32[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
        const uint8_t km0 = (kg < tile_n) ? s_km[kg] : 0u;
        const uint8_t km1 = (kg + 16u < tile_n) ? s_km[kg + 16u] : 0u;
        const uint32_t tq = (2u * rg) >> 3;
        const bool vis0 = ((km0 >> tq) & 1u) != 0u;
        const bool vis1 = ((km1 >> tq) & 1u) != 0u;
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const float s0 = vis0 ? (sacc[ri][0] * attn_scale_l2) : -INFINITY;
            const float s1 = vis1 ? (sacc[ri][1] * attn_scale_l2) : -INFINITY;
            float mx = fmaxf(s0, s1);
            mx = fmaxf(mx, hix2_qwen4_dpp_row_xor<1>(mx));
            mx = fmaxf(mx, hix2_qwen4_dpp_row_xor<2>(mx));
            mx = fmaxf(mx, hix2_qwen4_dpp_row_xor<4>(mx));
            mx = fmaxf(mx, hix2_qwen4_dpp_row_xor<8>(mx));
            float p0 = 0.0f, p1 = 0.0f;
            if (mx > -INFINITY) {
                const float m_new = fmaxf(m_run[ri], mx);
                const float o_scale = (m_run[ri] == -INFINITY) ? 0.0f : hw_exp2_f32(m_run[ri] - m_new);
                m_run[ri] = m_new;
                p0 = (s0 == -INFINITY) ? 0.0f : hw_exp2_f32(s0 - m_new);
                p1 = (s1 == -INFINITY) ? 0.0f : hw_exp2_f32(s1 - m_new);
                l_run[ri] = l_run[ri] * o_scale + (p0 + p1);
                if (ri == 0) {
                    o0_q0 *= o_scale; o0_q1 *= o_scale; o0_q2 *= o_scale; o0_q3 *= o_scale;
                } else {
                    o1_q0 *= o_scale; o1_q1 *= o_scale; o1_q2 *= o_scale; o1_q3 *= o_scale;
                }
            }
            if (is_fp16) {
                const uint32_t p_hi = hix2_pack_h2_bits(p0, p1);
                float p0_hi = 0.0f, p1_hi = 0.0f;
                hix2_unpack_h2_word(p_hi, p0_hi, p1_hi);
                pk[ri] = p_hi;
                pk_lo[ri] = hix2_pack_h2_bits(p0 - p0_hi, p1 - p1_hi);
            } else {
                p_f32[ri][0] = p0;
                p_f32[ri][1] = p1;
            }
        }

        if (is_fp16) {
            auto load_v_half_f16 = [&](uint32_t kidx, uint32_t half_d) -> v4u32 {
                if (kidx >= tile_n) return v4u32{0u, 0u, 0u, 0u};
                const uint64_t rec_idx = static_cast<uint64_t>(s_kp[kidx]) + pool_recs;
                G_CPTR(v4u32) vp = reinterpret_cast<G_CPTR(v4u32)>(kv_pool_bytes + rec_idx * 512ull);
                return vp[half_d * 16u + kg];
            };
            #pragma nounroll
            for (uint32_t half_d = 0u; half_d < 2u; ++half_d) {
                const v4u32 va = load_v_half_f16(m_v, half_d);
                const v4u32 vb = load_v_half_f16(m_v + 16u, half_d);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sKV.sV_half[m_v * kVHalfStride + kg * 8u + 2u * static_cast<uint32_t>(j)] =
                        __builtin_amdgcn_perm(vb[j], va[j], 0x05040100u);
                    sKV.sV_half[m_v * kVHalfStride + kg * 8u + 2u * static_cast<uint32_t>(j) + 1u] =
                        __builtin_amdgcn_perm(vb[j], va[j], 0x07060302u);
                }
                __syncthreads();

                f32x4 h0a = {0, 0, 0, 0}, h0b = {0, 0, 0, 0};
                f32x4 h1a = {0, 0, 0, 0}, h1b = {0, 0, 0, 0};
                #define QSA_PV_HALF_STEP(m_idx) \
                    do { \
                        const uint4 va0_m = *reinterpret_cast<const uint4*>(&sKV.sV_half[(m_idx) * kVHalfStride + kg * 4u]); \
                        const uint4 va1_m = *reinterpret_cast<const uint4*>(&sKV.sV_half[(m_idx) * kVHalfStride + 64u + kg * 4u]); \
                        const uint32_t pwd0 = hix2_qwen4_dpp_row_share<(m_idx)>(pk[0]); \
                        const uint32_t pwd1 = hix2_qwen4_dpp_row_share<(m_idx)>(pk[1]); \
                        const uint32_t pwd0_lo = hix2_qwen4_dpp_row_share<(m_idx)>(pk_lo[0]); \
                        const uint32_t pwd1_lo = hix2_qwen4_dpp_row_share<(m_idx)>(pk_lo[1]); \
                        h0a[0] = hix2_dot2_u32(pwd0, va0_m.x, h0a[0]); \
                        h0a[1] = hix2_dot2_u32(pwd0, va0_m.y, h0a[1]); \
                        h0a[2] = hix2_dot2_u32(pwd0, va0_m.z, h0a[2]); \
                        h0a[3] = hix2_dot2_u32(pwd0, va0_m.w, h0a[3]); \
                        h0b[0] = hix2_dot2_u32(pwd0, va1_m.x, h0b[0]); \
                        h0b[1] = hix2_dot2_u32(pwd0, va1_m.y, h0b[1]); \
                        h0b[2] = hix2_dot2_u32(pwd0, va1_m.z, h0b[2]); \
                        h0b[3] = hix2_dot2_u32(pwd0, va1_m.w, h0b[3]); \
                        h0a[0] = hix2_dot2_u32(pwd0_lo, va0_m.x, h0a[0]); \
                        h0a[1] = hix2_dot2_u32(pwd0_lo, va0_m.y, h0a[1]); \
                        h0a[2] = hix2_dot2_u32(pwd0_lo, va0_m.z, h0a[2]); \
                        h0a[3] = hix2_dot2_u32(pwd0_lo, va0_m.w, h0a[3]); \
                        h0b[0] = hix2_dot2_u32(pwd0_lo, va1_m.x, h0b[0]); \
                        h0b[1] = hix2_dot2_u32(pwd0_lo, va1_m.y, h0b[1]); \
                        h0b[2] = hix2_dot2_u32(pwd0_lo, va1_m.z, h0b[2]); \
                        h0b[3] = hix2_dot2_u32(pwd0_lo, va1_m.w, h0b[3]); \
                        h1a[0] = hix2_dot2_u32(pwd1, va0_m.x, h1a[0]); \
                        h1a[1] = hix2_dot2_u32(pwd1, va0_m.y, h1a[1]); \
                        h1a[2] = hix2_dot2_u32(pwd1, va0_m.z, h1a[2]); \
                        h1a[3] = hix2_dot2_u32(pwd1, va0_m.w, h1a[3]); \
                        h1b[0] = hix2_dot2_u32(pwd1, va1_m.x, h1b[0]); \
                        h1b[1] = hix2_dot2_u32(pwd1, va1_m.y, h1b[1]); \
                        h1b[2] = hix2_dot2_u32(pwd1, va1_m.z, h1b[2]); \
                        h1b[3] = hix2_dot2_u32(pwd1, va1_m.w, h1b[3]); \
                        h1a[0] = hix2_dot2_u32(pwd1_lo, va0_m.x, h1a[0]); \
                        h1a[1] = hix2_dot2_u32(pwd1_lo, va0_m.y, h1a[1]); \
                        h1a[2] = hix2_dot2_u32(pwd1_lo, va0_m.z, h1a[2]); \
                        h1a[3] = hix2_dot2_u32(pwd1_lo, va0_m.w, h1a[3]); \
                        h1b[0] = hix2_dot2_u32(pwd1_lo, va1_m.x, h1b[0]); \
                        h1b[1] = hix2_dot2_u32(pwd1_lo, va1_m.y, h1b[1]); \
                        h1b[2] = hix2_dot2_u32(pwd1_lo, va1_m.z, h1b[2]); \
                        h1b[3] = hix2_dot2_u32(pwd1_lo, va1_m.w, h1b[3]); \
                        __builtin_amdgcn_sched_barrier(0); \
                    } while (0)

                #pragma nounroll
                for (uint32_t m_grp = 0u; m_grp < 4u; ++m_grp) {
                    switch (m_grp) {
                        case 0u: QSA_PV_HALF_STEP(0);  QSA_PV_HALF_STEP(1);  QSA_PV_HALF_STEP(2);  QSA_PV_HALF_STEP(3);  break;
                        case 1u: QSA_PV_HALF_STEP(4);  QSA_PV_HALF_STEP(5);  QSA_PV_HALF_STEP(6);  QSA_PV_HALF_STEP(7);  break;
                        case 2u: QSA_PV_HALF_STEP(8);  QSA_PV_HALF_STEP(9);  QSA_PV_HALF_STEP(10); QSA_PV_HALF_STEP(11); break;
                        default: QSA_PV_HALF_STEP(12); QSA_PV_HALF_STEP(13); QSA_PV_HALF_STEP(14); QSA_PV_HALF_STEP(15); break;
                    }
                }
                #undef QSA_PV_HALF_STEP
                if (half_d == 0u) {
                    o0_q0 += h0a; o0_q1 += h0b;
                    o1_q0 += h1a; o1_q1 += h1b;
                } else {
                    o0_q2 += h0a; o0_q3 += h0b;
                    o1_q2 += h1a; o1_q3 += h1b;
                }
                __syncthreads();
            }
        } else {
            const uint32_t v0w[4] = {v0_u4.x, v0_u4.y, v0_u4.z, v0_u4.w};
            const uint32_t v1w[4] = {v1_u4.x, v1_u4.y, v1_u4.z, v1_u4.w};
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t dp = seg16 * 8u + 2u * j;
                sKV.sV_i8[dp * QsaPrefillLds::kVI8StrideU32 + k_pair] =
                    __builtin_amdgcn_perm(v1w[j], v0w[j], 0x05010400u);
                sKV.sV_i8[(dp + 1u) * QsaPrefillLds::kVI8StrideU32 + k_pair] =
                    __builtin_amdgcn_perm(v1w[j], v0w[j], 0x07030602u);
            }
            sKV.s_v_meta_i8[(seg16 < 8u) ? v_key0 : v_key1][seg16 & 7u] = v_meta_val;
            __syncthreads();

            #pragma nounroll
            for (uint32_t g = 0u; g < 8u; ++g) {
                float sc0 = 0.0f, zp0 = 0.0f, sc1 = 0.0f, zp1 = 0.0f;
                hix2_unpack_h2_word(sKV.s_v_meta_i8[kg][g], sc0, zp0);
                hix2_unpack_h2_word(sKV.s_v_meta_i8[kg + 16u][g], sc1, zp1);

                const uint32_t ps0_a = __float_as_uint(p_f32[0][0] * sc0);
                const uint32_t ps0_b = __float_as_uint(p_f32[0][1] * sc1);
                const uint32_t ps1_a = __float_as_uint(p_f32[1][0] * sc0);
                const uint32_t ps1_b = __float_as_uint(p_f32[1][1] * sc1);

                float z0 = p_f32[0][0] * zp0 + p_f32[0][1] * zp1;
                z0 += hix2_qwen4_dpp_row_xor<1>(z0);
                z0 += hix2_qwen4_dpp_row_xor<2>(z0);
                z0 += hix2_qwen4_dpp_row_xor<4>(z0);
                z0 += hix2_qwen4_dpp_row_xor<8>(z0);

                float z1 = p_f32[1][0] * zp0 + p_f32[1][1] * zp1;
                z1 += hix2_qwen4_dpp_row_xor<1>(z1);
                z1 += hix2_qwen4_dpp_row_xor<2>(z1);
                z1 += hix2_qwen4_dpp_row_xor<4>(z1);
                z1 += hix2_qwen4_dpp_row_xor<8>(z1);

                float g_acc0[2] = {0.0f, 0.0f};
                float g_acc1[2] = {0.0f, 0.0f};
                const uint32_t d_pair = g * 16u + kg;
                #define QSA_PV_I8_STEP(m_idx, v_word) \
                    do { \
                        const uint2 vi = hix2_qwen4_i8x4_to_fp16x4(v_word); \
                        const float fa0 = __uint_as_float(hix2_qwen4_dpp_row_share<(m_idx)>(ps0_a)); \
                        const float fb0 = __uint_as_float(hix2_qwen4_dpp_row_share<(m_idx)>(ps0_b)); \
                        const float fa1 = __uint_as_float(hix2_qwen4_dpp_row_share<(m_idx)>(ps1_a)); \
                        const float fb1 = __uint_as_float(hix2_qwen4_dpp_row_share<(m_idx)>(ps1_b)); \
                        float v0a = 0.0f, v0b = 0.0f, v1a = 0.0f, v1b = 0.0f; \
                        hix2_unpack_h2_word(vi.x, v0a, v0b); \
                        hix2_unpack_h2_word(vi.y, v1a, v1b); \
                        g_acc0[0] = fmaf(fa0, v0a, g_acc0[0]); \
                        g_acc0[0] = fmaf(fb0, v0b, g_acc0[0]); \
                        g_acc0[1] = fmaf(fa0, v1a, g_acc0[1]); \
                        g_acc0[1] = fmaf(fb0, v1b, g_acc0[1]); \
                        g_acc1[0] = fmaf(fa1, v0a, g_acc1[0]); \
                        g_acc1[0] = fmaf(fb1, v0b, g_acc1[0]); \
                        g_acc1[1] = fmaf(fa1, v1a, g_acc1[1]); \
                        g_acc1[1] = fmaf(fb1, v1b, g_acc1[1]); \
                        __builtin_amdgcn_sched_barrier(0); \
                    } while (0)

                #pragma nounroll
                for (uint32_t m_grp = 0u; m_grp < 4u; ++m_grp) {
                    const uint4 vp = *reinterpret_cast<const uint4*>(
                        &sKV.sV_i8[d_pair * QsaPrefillLds::kVI8StrideU32 + m_grp * 4u]);
                    switch (m_grp) {
                        case 0u: QSA_PV_I8_STEP(0, vp.x);  QSA_PV_I8_STEP(1, vp.y);  QSA_PV_I8_STEP(2, vp.z);  QSA_PV_I8_STEP(3, vp.w);  break;
                        case 1u: QSA_PV_I8_STEP(4, vp.x);  QSA_PV_I8_STEP(5, vp.y);  QSA_PV_I8_STEP(6, vp.z);  QSA_PV_I8_STEP(7, vp.w);  break;
                        case 2u: QSA_PV_I8_STEP(8, vp.x);  QSA_PV_I8_STEP(9, vp.y);  QSA_PV_I8_STEP(10, vp.z); QSA_PV_I8_STEP(11, vp.w); break;
                        default: QSA_PV_I8_STEP(12, vp.x); QSA_PV_I8_STEP(13, vp.y); QSA_PV_I8_STEP(14, vp.z); QSA_PV_I8_STEP(15, vp.w); break;
                    }
                }
                #undef QSA_PV_I8_STEP
                const float r0a = g_acc0[0] + z0;
                const float r0b = g_acc0[1] + z0;
                const float r1a = g_acc1[0] + z1;
                const float r1b = g_acc1[1] + z1;
                switch (g) {
                    case 0u: o0_q0[0] += r0a; o0_q0[1] += r0b; o1_q0[0] += r1a; o1_q0[1] += r1b; break;
                    case 1u: o0_q0[2] += r0a; o0_q0[3] += r0b; o1_q0[2] += r1a; o1_q0[3] += r1b; break;
                    case 2u: o0_q1[0] += r0a; o0_q1[1] += r0b; o1_q1[0] += r1a; o1_q1[1] += r1b; break;
                    case 3u: o0_q1[2] += r0a; o0_q1[3] += r0b; o1_q1[2] += r1a; o1_q1[3] += r1b; break;
                    case 4u: o0_q2[0] += r0a; o0_q2[1] += r0b; o1_q2[0] += r1a; o1_q2[1] += r1b; break;
                    case 5u: o0_q2[2] += r0a; o0_q2[3] += r0b; o1_q2[2] += r1a; o1_q2[3] += r1b; break;
                    case 6u: o0_q3[0] += r0a; o0_q3[1] += r0b; o1_q3[0] += r1a; o1_q3[1] += r1b; break;
                    default: o0_q3[2] += r0a; o0_q3[3] += r0b; o1_q3[2] += r1a; o1_q3[3] += r1b; break;
                }
            }
            __syncthreads();
        }
#endif
    }

    // Epilogue: store final output (gated FP16) or split partials (ml + FP32 acc)
    const uint32_t t0 = s_lds.params.t0;
    const uint32_t kh = s_lds.params.kh;
    const uint32_t sp = s_lds.params.sp;
    const uint32_t num_splits = s_lds.params.num_splits;
    const uint32_t num_q_heads = s_lds.params.num_q_heads;
    const uint64_t gate_va = s_lds.params.gate_va;
    const uint64_t out_va = s_lds.params.out_va;
    const uint64_t partial_ml_va = s_lds.params.partial_ml_va;
    const uint64_t partial_acc_va = s_lds.params.partial_acc_va;
#if defined(HIX2_RDNA3)
    const uint32_t d_col = col;
    if constexpr (!IsSplit) {
        G_CPTR(uint16_t) gate_base = reinterpret_cast<G_CPTR(uint16_t)>(gate_va);
        G_PTR(uint16_t) out_base = reinterpret_cast<G_PTR(uint16_t)>(out_va);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float l_tot = l_run[i];
            l_tot += hix2_qwen4_dpp_row_xor<1>(l_tot);
            l_tot += hix2_qwen4_dpp_row_xor<2>(l_tot);
            l_tot += hix2_qwen4_dpp_row_xor<4>(l_tot);
            l_tot += hix2_qwen4_dpp_row_xor<8>(l_tot);
            const uint32_t rr = wg_m * 16u + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
            const uint32_t tq = rr >> 3;
            if (tq >= ntok) continue;
            const uint32_t h = kh * kG + (rr & 7u);
            const float inv_l = (l_tot > 0.0f) ? __builtin_amdgcn_rcpf(l_tot) : 0.0f;
            const uint64_t q_off = (static_cast<uint64_t>(t0 + tq) * num_q_heads + h) * kD;
            auto store_gated = [&](uint32_t u_ni, float o_val) {
                const uint32_t d = is_fp16
                    ? ((u_ni >> 1) * 64u + wg_kn * 32u + (u_ni & 1u) * 16u + d_col)
                    : (u_ni * 32u + wg_kn * 16u + d_col);
                const float g0 = hix2_h_bits2f(gate_base[q_off + d]);
                const float sig0 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g0 * HIX2_LOG2E));
                out_base[q_off + d] = hix2_f2h_bits((o_val * inv_l) * sig0);
            };
            store_gated(0u, o_acc0[i]); store_gated(1u, o_acc1[i]);
            store_gated(2u, o_acc2[i]); store_gated(3u, o_acc3[i]);
            store_gated(4u, o_acc4[i]); store_gated(5u, o_acc5[i]);
            store_gated(6u, o_acc6[i]); store_gated(7u, o_acc7[i]);
        }
    } else {
        G_PTR(float) ml_base = reinterpret_cast<G_PTR(float)>(partial_ml_va);
        G_PTR(float) acc_base = reinterpret_cast<G_PTR(float)>(partial_acc_va);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float l_tot = l_run[i];
            l_tot += hix2_qwen4_dpp_row_xor<1>(l_tot);
            l_tot += hix2_qwen4_dpp_row_xor<2>(l_tot);
            l_tot += hix2_qwen4_dpp_row_xor<4>(l_tot);
            l_tot += hix2_qwen4_dpp_row_xor<8>(l_tot);
            const uint32_t rr = wg_m * 16u + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
            const uint32_t tq = rr >> 3;
            if (tq >= ntok) continue;
            const uint32_t h = kh * kG + (rr & 7u);
            const uint64_t hs_idx = (static_cast<uint64_t>(t0 + tq) * num_q_heads + h) * num_splits + sp;
            if (wg_kn == 0u && d_col == 0u) {
                ml_base[hs_idx * 2u + 0u] = (l_tot > 0.0f) ? (m_run[i] * kLn2) : -1.0e30f;
                ml_base[hs_idx * 2u + 1u] = l_tot;
            }
            G_PTR(float) dst = acc_base + hs_idx * kD;
            auto store_part = [&](uint32_t u_ni, float o_val) {
                const uint32_t d = is_fp16
                    ? ((u_ni >> 1) * 64u + wg_kn * 32u + (u_ni & 1u) * 16u + d_col)
                    : (u_ni * 32u + wg_kn * 16u + d_col);
                dst[d] = o_val;
            };
            store_part(0u, o_acc0[i]); store_part(1u, o_acc1[i]);
            store_part(2u, o_acc2[i]); store_part(3u, o_acc3[i]);
            store_part(4u, o_acc4[i]); store_part(5u, o_acc5[i]);
            store_part(6u, o_acc6[i]); store_part(7u, o_acc7[i]);
        }
    }
#else
    #pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        const uint32_t rr = 2u * rg + static_cast<uint32_t>(ri);
        const uint32_t tq = rr >> 3;
        if (tq >= ntok) continue;
        float l_tot = l_run[ri];
        l_tot += hix2_qwen4_dpp_row_xor<1>(l_tot);
        l_tot += hix2_qwen4_dpp_row_xor<2>(l_tot);
        l_tot += hix2_qwen4_dpp_row_xor<4>(l_tot);
        l_tot += hix2_qwen4_dpp_row_xor<8>(l_tot);
        const uint32_t h = kh * kG + (rr & 7u);
        const f32x4 o_c0 = (ri == 0) ? o0_q0 : o1_q0;
        const f32x4 o_c1 = (ri == 0) ? o0_q1 : o1_q1;
        const f32x4 o_c2 = (ri == 0) ? o0_q2 : o1_q2;
        const f32x4 o_c3 = (ri == 0) ? o0_q3 : o1_q3;
        if constexpr (!IsSplit) {
            const float inv_l = (l_tot > 0.0f) ? __builtin_amdgcn_rcpf(l_tot) : 0.0f;
            const uint64_t q_off = (static_cast<uint64_t>(t0 + tq) * num_q_heads + h) * kD;
            if (is_fp16) {
                auto store_gated_vec = [&](uint32_t off, f32x4 ov) {
                    const uint2 g2 = *reinterpret_cast<G_CPTR(uint2)>(
                        reinterpret_cast<G_CPTR(uint16_t)>(gate_va) + q_off + off);
                    float g0, g1, g2f, g3;
                    hix2_unpack_h2_word(g2.x, g0, g1);
                    hix2_unpack_h2_word(g2.y, g2f, g3);
                    const float s0 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g0 * HIX2_LOG2E));
                    const float s1 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g1 * HIX2_LOG2E));
                    const float s2 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g2f * HIX2_LOG2E));
                    const float s3 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g3 * HIX2_LOG2E));
                    const uint2 o2 = make_uint2(
                        hix2_pack_h2_bits((ov[0] * inv_l) * s0, (ov[1] * inv_l) * s1),
                        hix2_pack_h2_bits((ov[2] * inv_l) * s2, (ov[3] * inv_l) * s3));
                    *reinterpret_cast<G_PTR(uint2)>(
                        reinterpret_cast<G_PTR(uint16_t)>(out_va) + q_off + off) = o2;
                };
                store_gated_vec(kg * 4u, o_c0);
                store_gated_vec(64u + kg * 4u, o_c1);
                store_gated_vec(128u + kg * 4u, o_c2);
                store_gated_vec(192u + kg * 4u, o_c3);
            } else {
                auto store_gated_pair = [&](uint32_t off, float v0, float v1) {
                    const uint32_t g2 = *reinterpret_cast<G_CPTR(uint32_t)>(
                        reinterpret_cast<G_CPTR(uint16_t)>(gate_va) + q_off + off);
                    float g0 = 0.0f, g1 = 0.0f;
                    hix2_unpack_h2_word(g2, g0, g1);
                    const float s0 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g0 * HIX2_LOG2E));
                    const float s1 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g1 * HIX2_LOG2E));
                    *reinterpret_cast<G_PTR(uint32_t)>(
                        reinterpret_cast<G_PTR(uint16_t)>(out_va) + q_off + off) =
                        hix2_pack_h2_bits((v0 * inv_l) * s0, (v1 * inv_l) * s1);
                };
                store_gated_pair(2u * kg, o_c0[0], o_c0[1]);
                store_gated_pair(32u + 2u * kg, o_c0[2], o_c0[3]);
                store_gated_pair(64u + 2u * kg, o_c1[0], o_c1[1]);
                store_gated_pair(96u + 2u * kg, o_c1[2], o_c1[3]);
                store_gated_pair(128u + 2u * kg, o_c2[0], o_c2[1]);
                store_gated_pair(160u + 2u * kg, o_c2[2], o_c2[3]);
                store_gated_pair(192u + 2u * kg, o_c3[0], o_c3[1]);
                store_gated_pair(224u + 2u * kg, o_c3[2], o_c3[3]);
            }
        } else {
            const uint64_t hs_idx = (static_cast<uint64_t>(t0 + tq) * num_q_heads + h) * num_splits + sp;
            if (kg == 0u) {
                G_PTR(float) ml = reinterpret_cast<G_PTR(float)>(partial_ml_va) + hs_idx * 2u;
                ml[0] = (l_tot > 0.0f) ? (m_run[ri] * kLn2) : -1.0e30f;
                ml[1] = l_tot;
            }
            G_PTR(float) acc_dst = reinterpret_cast<G_PTR(float)>(partial_acc_va) + hs_idx * kD;
            if (is_fp16) {
                *reinterpret_cast<G_PTR(f32x4)>(acc_dst + kg * 4u) = o_c0;
                *reinterpret_cast<G_PTR(f32x4)>(acc_dst + 64u + kg * 4u) = o_c1;
                *reinterpret_cast<G_PTR(f32x4)>(acc_dst + 128u + kg * 4u) = o_c2;
                *reinterpret_cast<G_PTR(f32x4)>(acc_dst + 192u + kg * 4u) = o_c3;
            } else {
                *reinterpret_cast<G_PTR(float2)>(acc_dst + 2u * kg) = make_float2(o_c0[0], o_c0[1]);
                *reinterpret_cast<G_PTR(float2)>(acc_dst + 32u + 2u * kg) = make_float2(o_c0[2], o_c0[3]);
                *reinterpret_cast<G_PTR(float2)>(acc_dst + 64u + 2u * kg) = make_float2(o_c1[0], o_c1[1]);
                *reinterpret_cast<G_PTR(float2)>(acc_dst + 96u + 2u * kg) = make_float2(o_c1[2], o_c1[3]);
                *reinterpret_cast<G_PTR(float2)>(acc_dst + 128u + 2u * kg) = make_float2(o_c2[0], o_c2[1]);
                *reinterpret_cast<G_PTR(float2)>(acc_dst + 160u + 2u * kg) = make_float2(o_c2[2], o_c2[3]);
                *reinterpret_cast<G_PTR(float2)>(acc_dst + 192u + 2u * kg) = make_float2(o_c3[0], o_c3[1]);
                *reinterpret_cast<G_PTR(float2)>(acc_dst + 224u + 2u * kg) = make_float2(o_c3[2], o_c3[3]);
            }
        }
    }
#endif
}

template <bool IsSplit>
__device__ __forceinline__ void hix2_qwen4_qsa_attn_prefill_impl(
    uint32_t t0,
    uint32_t kh,
    uint32_t sp,
    uint32_t num_splits,
    uint32_t m_tokens,
    uint32_t pos_start,
    uint32_t seq_len_total,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t block_size,
    uint32_t compress_ratio,
    uint32_t max_sel_blocks,
    uint32_t use_sparse,
    float attn_scale,
    uint32_t kv_mode,
    uint64_t q_va,
    uint64_t gate_va,
    uint64_t kv_pool_va,
    uint64_t block_table_va,
    uint64_t sel_blocks_va,
    uint64_t sel_counts_va,
    uint64_t out_va,
    uint64_t partial_ml_va,
    uint64_t partial_acc_va,
    uint64_t kv_res_va = 0ull) {
    __shared__ QsaPrefillLds s_lds;
    if (static_cast<uint32_t>(threadIdx.x) == 0u) {
        const uint32_t ntok = (m_tokens - t0 < QsaPrefillLds::kBR) ? (m_tokens - t0) : QsaPrefillLds::kBR;
        const uint32_t p_first = pos_start + t0;
        const uint32_t R = (compress_ratio > 0u) ? compress_ratio : 1u;
        const uint32_t n_vis_tot = seq_len_total / R;
        const uint32_t n_vis_q0 = (p_first + 1u) / R;
        const uint32_t n_vis_first = (n_vis_q0 < n_vis_tot) ? n_vis_q0 : n_vis_tot;
        (void)ntok;
        s_lds.params = {
            q_va, gate_va, kv_pool_va, block_table_va, sel_blocks_va, sel_counts_va,
            out_va, partial_ml_va, partial_acc_va,
            t0, kh, sp, num_splits, m_tokens, pos_start, seq_len_total,
            num_q_heads, num_kv_heads, block_size, compress_ratio, max_sel_blocks,
            use_sparse, attn_scale, kv_res_va,
        };
        s_lds.sp_st = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, n_vis_first * R };
    }
    __syncthreads();
    if (kv_mode == HIX2_KV_MODE_FP16) {
        hix2_qwen4_qsa_attn_prefill_core_impl<IsSplit, true>(s_lds);
    } else {
        hix2_qwen4_qsa_attn_prefill_core_impl<IsSplit, false>(s_lds);
    }
}

// Q-tiled Indexer Scoring GEMM: BM=32 query tokens x BN=64 compressed blocks (D=128)
__device__ __forceinline__ void hix2_qwen4_idx_score_gemm_impl(
    uint64_t q_idx_va,
    uint64_t k_comp_va,
    uint64_t scores_scratch_va,
    uint32_t m_tokens,
    uint32_t pos_start,
    uint32_t seq_len_total,
    uint32_t idx_n_heads,
    uint32_t compress_ratio,
    uint32_t max_sel_blocks,
    float idx_scale) {
    constexpr uint32_t kBM = 32u;
    constexpr uint32_t kBN = 64u;
    constexpr uint32_t kID = 128u;
    constexpr uint32_t kStride = 136u;
#if defined(HIX2_RDNA3)
    constexpr uint32_t kThreads = 128u;
#else
    constexpr uint32_t kThreads = 256u;
#endif

    const uint32_t b0 = static_cast<uint32_t>(blockIdx.x) * kBN;
    const uint32_t t0 = static_cast<uint32_t>(blockIdx.y) * kBM;
    if (t0 >= m_tokens) return;

    const uint32_t ntok = (m_tokens - t0 < kBM) ? (m_tokens - t0) : kBM;
    const uint32_t R = (compress_ratio > 0u) ? compress_ratio : 1u;
    const uint32_t n_vis_tot = seq_len_total / R;
    const uint32_t p_last = pos_start + t0 + ntok - 1u;
    const uint32_t n_vis_tile = ((p_last + 1u) / R < n_vis_tot) ? ((p_last + 1u) / R) : n_vis_tot;
    if (b0 >= n_vis_tile || n_vis_tile <= max_sel_blocks) return;

    __shared__ __attribute__((aligned(16))) uint16_t sK[kBN * kStride];
    __shared__ __attribute__((aligned(16))) uint16_t sQ[kBM * kStride];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    G_CPTR(uint16_t) k_comp = reinterpret_cast<G_CPTR(uint16_t)>(k_comp_va);
    G_CPTR(uint16_t) q_idx = reinterpret_cast<G_CPTR(uint16_t)>(q_idx_va);

    // Load K_comp[b0 .. b0+63][0..127] once into sK
    for (uint32_t idx = tid; idx < kBN * 16u; idx += kThreads) {
        const uint32_t kb = idx >> 4;
        const uint32_t c = idx & 15u;
        const uint32_t b = b0 + kb;
        uint4 kv = make_uint4(0u, 0u, 0u, 0u);
        if (b < n_vis_tile) {
            kv = reinterpret_cast<G_CPTR(uint4)>(k_comp + static_cast<uint64_t>(b) * kID)[c];
        }
        *reinterpret_cast<uint4*>(&sK[kb * kStride + c * 8u]) = kv;
    }

#if defined(HIX2_RDNA3)
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t lane_rc = lane & 15u;
    const uint32_t col = static_cast<uint32_t>(hix2_wmma_col(static_cast<int>(lane)));
    const uint32_t k_row = wave * 16u + lane_rc;
    hix2_f32x8 sum_relu[2] = {
        {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
        {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
    };

    #pragma nounroll
    for (uint32_t h = 0u; h < idx_n_heads; ++h) {
        for (uint32_t idx = tid; idx < kBM * 16u; idx += kThreads) {
            const uint32_t tq = idx >> 4;
            const uint32_t c = idx & 15u;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (tq < ntok) {
                qv = reinterpret_cast<G_CPTR(uint4)>(
                    q_idx + (static_cast<uint64_t>(t0 + tq) * idx_n_heads + h) * kID)[c];
            }
            *reinterpret_cast<uint4*>(&sQ[tq * kStride + c * 8u]) = qv;
        }
        __syncthreads();

        hix2_f32x8 s_acc[2] = {
            {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
            {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
        };
        #pragma nounroll
        for (uint32_t kt = 0u; kt < 8u; ++kt) {
            const v4u32 k_lo = *reinterpret_cast<const v4u32*>(&sK[k_row * kStride + kt * 16u]);
            const v4u32 k_hi = *reinterpret_cast<const v4u32*>(&sK[k_row * kStride + kt * 16u + 8u]);
            const hix2_f16x16 k_frag = hix2_wmma_pack_f16x16(k_lo, k_hi);
            #pragma unroll
            for (uint32_t mt = 0u; mt < 2u; ++mt) {
                const v4u32 q_lo = *reinterpret_cast<const v4u32*>(&sQ[(mt * 16u + lane_rc) * kStride + kt * 16u]);
                const v4u32 q_hi = *reinterpret_cast<const v4u32*>(&sQ[(mt * 16u + lane_rc) * kStride + kt * 16u + 8u]);
                s_acc[mt] = hix2_wmma_f32_f16(hix2_wmma_pack_f16x16(q_lo, q_hi), k_frag, s_acc[mt]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        #pragma unroll
        for (uint32_t mt = 0u; mt < 2u; ++mt) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (s_acc[mt][i] > 0.0f) sum_relu[mt][i] += s_acc[mt][i];
            }
        }
        __syncthreads();
    }

    const uint32_t scratch_stride = seq_len_total / R + 1u;
    const uint32_t b = b0 + wave * 16u + col;
    G_PTR(uint32_t) scores_base = reinterpret_cast<G_PTR(uint32_t)>(scores_scratch_va);
    #pragma unroll
    for (uint32_t mt = 0u; mt < 2u; ++mt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t tq = mt * 16u + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
            if (tq >= ntok) continue;
            const uint32_t p = pos_start + t0 + tq;
            const uint32_t n_vis_q = (p + 1u) / R;
            const uint32_t n_vis = (n_vis_q < n_vis_tot) ? n_vis_q : n_vis_tot;
            if (b < n_vis) {
                scores_base[static_cast<uint64_t>(t0 + tq) * scratch_stride + b] =
                    hix2_nonneg_f32_to_u32(sum_relu[mt][i] * idx_scale);
            }
        }
    }
#else
    const uint32_t rg = tid >> 4; // 0..15 token in half-tile
    const uint32_t kg = tid & 15u; // 0..15 key offset in 16-key chunks
    float sum_relu[2][4] = {
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
    };

    #pragma nounroll
    for (uint32_t h = 0u; h < idx_n_heads; ++h) {
        for (uint32_t idx = tid; idx < kBM * 16u; idx += kThreads) {
            const uint32_t tq = idx >> 4;
            const uint32_t c = idx & 15u;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (tq < ntok) {
                qv = reinterpret_cast<G_CPTR(uint4)>(
                    q_idx + (static_cast<uint64_t>(t0 + tq) * idx_n_heads + h) * kID)[c];
            }
            *reinterpret_cast<uint4*>(&sQ[tq * kStride + c * 8u]) = qv;
        }
        __syncthreads();

        float dot[2][4] = {
            {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f},
        };
        if (rg < ntok) {
            const bool has_row1 = (rg + 16u) < ntok;
            #pragma unroll 2
            for (uint32_t dch = 0u; dch < 16u; ++dch) {
                const uint4 qv0 = *reinterpret_cast<const uint4*>(&sQ[rg * kStride + dch * 8u]);
                const uint4 qv1 = has_row1
                    ? *reinterpret_cast<const uint4*>(&sQ[(rg + 16u) * kStride + dch * 8u])
                    : make_uint4(0u, 0u, 0u, 0u);
                #pragma unroll
                for (uint32_t u = 0u; u < 4u; ++u) {
                    const uint4 kv = *reinterpret_cast<const uint4*>(&sK[(kg + 16u * u) * kStride + dch * 8u]);
                    dot[0][u] = hix2_dot2_u32(qv0.x, kv.x, dot[0][u]);
                    dot[0][u] = hix2_dot2_u32(qv0.y, kv.y, dot[0][u]);
                    dot[0][u] = hix2_dot2_u32(qv0.z, kv.z, dot[0][u]);
                    dot[0][u] = hix2_dot2_u32(qv0.w, kv.w, dot[0][u]);
                    if (has_row1) {
                        dot[1][u] = hix2_dot2_u32(qv1.x, kv.x, dot[1][u]);
                        dot[1][u] = hix2_dot2_u32(qv1.y, kv.y, dot[1][u]);
                        dot[1][u] = hix2_dot2_u32(qv1.z, kv.z, dot[1][u]);
                        dot[1][u] = hix2_dot2_u32(qv1.w, kv.w, dot[1][u]);
                    }
                }
            }
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                if (dot[0][u] > 0.0f) sum_relu[0][u] += dot[0][u];
                if (dot[1][u] > 0.0f) sum_relu[1][u] += dot[1][u];
            }
        }
        __syncthreads();
    }

    const uint32_t scratch_stride = seq_len_total / R + 1u;
    #pragma unroll
    for (uint32_t mt = 0u; mt < 2u; ++mt) {
        const uint32_t tq = rg + mt * 16u;
        if (tq < ntok) {
            const uint32_t p = pos_start + t0 + tq;
            const uint32_t n_vis_q = (p + 1u) / R;
            const uint32_t n_vis = (n_vis_q < n_vis_tot) ? n_vis_q : n_vis_tot;
            G_PTR(uint32_t) row_scores = reinterpret_cast<G_PTR(uint32_t)>(scores_scratch_va) +
                                         static_cast<uint64_t>(t0 + tq) * scratch_stride;
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint32_t b = b0 + kg + 16u * u;
                if (b < n_vis) {
                    row_scores[b] = hix2_nonneg_f32_to_u32(sum_relu[mt][u] * idx_scale);
                }
            }
        }
    }
#endif
}
