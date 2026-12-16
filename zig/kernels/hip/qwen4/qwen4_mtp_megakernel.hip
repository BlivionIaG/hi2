// Persistent greedy chained MTP draft monokernel for Qwen4 (m=1, 1 layer).
// Replaces ~140 AQL dispatches + ~100 full-GPU drains + P2P sync launches per
// k=5 draft chain with a single persistent monokernel launch (up to 144 CTAs).

#include "hix2_qwen4_verify_helpers.h"
#include "hix2_qwen4_phase_hc.h"

namespace {

static constexpr uint32_t kMtpFcLdsU4Cap = 1600u;   // (1 + 4) * (2560 / 8)
static constexpr uint32_t kMtpHcLdsU4Cap = 1280u;   // 4 * (2560 / 8)
static constexpr uint32_t kMtpMoeGuU4Cap = 512u;    // <= 4096 FP16 elems
// Free word in the 1024 B barrier_ctr region (striped sync uses words 0..128).
static constexpr uint32_t kMtpRouterCtrWord = 192u;
using mtp_u32x2 = uint32_t __attribute__((ext_vector_type(2)));
using mtp_u32x4 = uint32_t __attribute__((ext_vector_type(4)));

struct MtpMegaMeta {
    uint64_t state_va;
    uint64_t last_s_slot_va;
    uint64_t kv_bt_va;
    uint64_t idx_k_ring_va;
    uint64_t idx_ring_save_va;
    uint64_t idx_k_comp_va;
    uint32_t pos_start;
    uint32_t n_steps;
    uint32_t eff_budget;
    uint32_t max_sel_blocks;
    uint32_t step_idx;
    uint32_t phase;
    uint32_t step_gen;
    uint32_t timed_out;
    uint32_t tok_cur;
    uint32_t win_tok;
    uint32_t best_idx;
    float best_v;
    float sg_val;
    uint32_t qsa_did_split;
    uint32_t qsa_n_splits;
    uint32_t cta;
    uint32_t mega_ctas;
    uint32_t ar_ret_ph;
    uint32_t advance;
    uint32_t rids[16];
    float rwts[16];
    float red[16];
};

__shared__ MtpMegaMeta s_meta;

__shared__ union {
    struct {
        alignas(16) uint4 x4[kMtpFcLdsU4Cap];
    } fc;
    struct {
        alignas(16) uint4 x4[kMtpHcLdsU4Cap];
        float red[16];
    } hc;
    struct {
        alignas(16) uint4 s_q[64];
        uint32_t s_hist[256];
        uint32_t s_prefix_ok;
        uint32_t s_thresh;
        uint32_t s_gt_count;
    } qsa_topk;
    struct {
        QsaKvTileLds kv;
        uint8_t valid[kQsaTileT];
    } qsa_attn;
    struct {
        uint32_t sx_u32[2048];
        float s_logits[512];
        uint32_t s_done;
    } router;
    struct {
        alignas(16) uint4 gu4[kMtpMoeGuU4Cap];
    } moe_dn;
    struct {
        alignas(16) float s_f[4096];
        alignas(16) uint32_t s_x_u32[1024];
        float s_am[8];
        float s_val[8];
        uint32_t s_idx[8];
    } lm;
} s_u;

__device__ __forceinline__ G_CPTR(Hix2Qwen4MtpMegaState) mtp_st(uint64_t state_va) {
    return reinterpret_cast<G_CPTR(Hix2Qwen4MtpMegaState)>(hix2_uniform_u64<true>(state_va));
}

// Striped sync (>96 CTAs) uses per-group counters/barrier-word offsets that are
// incompatible with the non-striped counter protocol used by mega_p2p_sync_fused
// (TP allreduce) and its trailing hix2_mega_barrier_sync. TP kernels therefore
// stay on the non-striped grid barrier at any CTA count.
template <bool InvVec = true, bool InvSmem = true, bool UseStriped = true>
__device__ __forceinline__ bool mtp_grid_sync(uint64_t state_va) {
    if constexpr (UseStriped) {
        hix2_mega_grid_sync_striped<Hix2Qwen4MtpMegaState, InvVec, InvSmem, 0u, false, false>(state_va, &s_meta.step_gen);
    } else {
        hix2_mega_grid_sync<Hix2Qwen4MtpMegaState, InvVec, InvSmem, 0u, false, false>(state_va, &s_meta.step_gen);
    }
    return hix2_mega_sync_aborted(s_meta.step_gen);
}

__device__ __forceinline__ float mtp_silu_f32(float x) {
    return x / (1.0f + hw_exp2_f32(-x * HIX2_LOG2E));
}

__device__ __forceinline__ uint32_t mtp_dec_u8_pair_f16(uint32_t w_u8_4, uint32_t sel) {
    constexpr uint32_t neg1152 = 0xE480E480u;
    const __half2 h = __hadd2(
        __builtin_bit_cast(__half2, hix2_v_perm_u32(0x64646464u, w_u8_4, sel)),
        __builtin_bit_cast(__half2, neg1152));
    return __builtin_bit_cast(uint32_t, h);
}

__device__ __forceinline__ float mtp_dot_w8_u4_x2(uint4 w4, uint4 xa, uint4 xb, float acc) {
    acc = hix2_dot2_u32(xa.x, mtp_dec_u8_pair_f16(w4.x, 0x04010400u), acc);
    acc = hix2_dot2_u32(xa.y, mtp_dec_u8_pair_f16(w4.x, 0x04030402u), acc);
    acc = hix2_dot2_u32(xa.z, mtp_dec_u8_pair_f16(w4.y, 0x04010400u), acc);
    acc = hix2_dot2_u32(xa.w, mtp_dec_u8_pair_f16(w4.y, 0x04030402u), acc);
    acc = hix2_dot2_u32(xb.x, mtp_dec_u8_pair_f16(w4.z, 0x04010400u), acc);
    acc = hix2_dot2_u32(xb.y, mtp_dec_u8_pair_f16(w4.z, 0x04030402u), acc);
    acc = hix2_dot2_u32(xb.z, mtp_dec_u8_pair_f16(w4.w, 0x04010400u), acc);
    acc = hix2_dot2_u32(xb.w, mtp_dec_u8_pair_f16(w4.w, 0x04030402u), acc);
    return acc;
}

__device__ __forceinline__ float mtp_block_sum_256(float v, float* lds_red) {
    return hix2_block_sum_256_f32(v, lds_red);
}

__device__ __forceinline__ void mtp_phase_embed_and_hid_norm(
    G_CPTR(Hix2Qwen4MtpMegaState) st,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid) {
    const uint32_t s = s_meta.step_idx;
    const uint32_t H = st->hidden_size;
    const uint32_t HC = st->hc_count;
    const uint32_t HCH = H * HC;
    const float eps = st->rms_eps;
    const bool advance = (s_meta.advance != 0u);
    const uint64_t hid_in_va = advance
        ? (st->s_va + static_cast<uint64_t>((s * HCH) * 2u))
        : ((s == 0u) ? s_meta.last_s_slot_va : st->s_va);

    if (!advance && s == 0u && (mega_ctas <= 2u ? (cta == 0u) : (cta == 2u))) {
        const uint32_t ring_words = (st->idx_compress_ratio * st->idx_head_dim) >> 1;
        G_CPTR(uint32_t) src_r = reinterpret_cast<G_CPTR(uint32_t)>(s_meta.idx_k_ring_va);
        G_PTR(uint32_t) dst_r = reinterpret_cast<G_PTR(uint32_t)>(s_meta.idx_ring_save_va);
        for (uint32_t i = tid; i < ring_words; i += 256u) dst_r[i] = src_r[i];
    }

    if (cta == 0u) {
        const uint32_t tok = s_meta.tok_cur;
        if (tok < st->vocab_size) {
            const float sc = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(st->embed_row_scale_va)[tok]);
            G_CPTR(int8_t) q_row = reinterpret_cast<G_CPTR(int8_t)>(st->embed_row_i8_va) + static_cast<uint64_t>(tok) * H;
            G_CPTR(uint16_t) w_ptr = reinterpret_cast<G_CPTR(uint16_t)>(st->pre_fc_norm_emb_va);
            G_PTR(uint16_t) out_row = reinterpret_cast<G_PTR(uint16_t)>(st->norm_emb_va);
            const bool vec_ok = ((H & 7u) == 0u) && ((reinterpret_cast<uint64_t>(q_row) & 7ull) == 0ull) &&
                                (((st->pre_fc_norm_emb_va | st->norm_emb_va) & 15ull) == 0ull);
            float ss = 0.0f;
            if (vec_ok) {
                G_CPTR(uint2) q2 = reinterpret_cast<G_CPTR(uint2)>(q_row);
                const uint32_t nv = H >> 3;
                for (uint32_t i = tid; i < nv; i += 256u) {
                    const uint2 qv = q2[i];
                    const uint32_t qw[2] = { qv.x, qv.y };
                    #pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const int8_t qi = static_cast<int8_t>((qw[w] >> (b * 8)) & 0xFFu);
                            const float x = hix2_h_bits2f(hix2_f2h_bits(static_cast<float>(qi) * sc));
                            ss += x * x;
                        }
                    }
                }
            } else {
                for (uint32_t i = tid; i < H; i += 256u) {
                    const float x = hix2_h_bits2f(hix2_f2h_bits(static_cast<float>(q_row[i]) * sc));
                    ss += x * x;
                }
            }
            const float inv_rms = rsqrtf(mtp_block_sum_256(ss, s_meta.red) / static_cast<float>(H) + eps);
            if (vec_ok) {
                G_CPTR(uint2) q2 = reinterpret_cast<G_CPTR(uint2)>(q_row);
                G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(w_ptr);
                G_PTR(uint4) o4 = reinterpret_cast<G_PTR(uint4)>(out_row);
                const uint32_t nv = H >> 3;
                for (uint32_t i = tid; i < nv; i += 256u) {
                    const uint2 qv = q2[i];
                    const uint4 wv = w4[i];
                    const uint32_t qw[2] = { qv.x, qv.y };
                    const uint32_t ww[4] = { wv.x, wv.y, wv.z, wv.w };
                    uint32_t ow[4];
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const uint32_t qw_word = qw[p >> 1];
                        const int shift0 = (p & 1) * 16;
                        const int8_t q0 = static_cast<int8_t>((qw_word >> shift0) & 0xFFu);
                        const int8_t q1 = static_cast<int8_t>((qw_word >> (shift0 + 8)) & 0xFFu);
                        const float x0 = hix2_h_bits2f(hix2_f2h_bits(static_cast<float>(q0) * sc));
                        const float x1 = hix2_h_bits2f(hix2_f2h_bits(static_cast<float>(q1) * sc));
                        float w0, w1;
                        hix2_unpack_h2_word(ww[p], w0, w1);
                        ow[p] = hix2_pack_h2_bits((x0 * inv_rms) * (1.0f + w0), (x1 * inv_rms) * (1.0f + w1));
                    }
                    o4[i] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
                }
            } else {
                for (uint32_t i = tid; i < H; i += 256u) {
                    const float x = hix2_h_bits2f(hix2_f2h_bits(static_cast<float>(q_row[i]) * sc));
                    const float w = hix2_h_bits2f(w_ptr[i]);
                    out_row[i] = hix2_f2h_bits((x * inv_rms) * (1.0f + w));
                }
            }
        }
        if (mega_ctas == 1u) __syncthreads();
    }

    if (mega_ctas == 1u || cta == 1u) {
        G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(hid_in_va);
        G_CPTR(uint16_t) w_ptr = reinterpret_cast<G_CPTR(uint16_t)>(st->pre_fc_norm_hid_va);
        G_PTR(uint16_t) out_row = reinterpret_cast<G_PTR(uint16_t)>(st->norm_hid_va);
        const bool vec_ok = ((HCH & 7u) == 0u) && (((hid_in_va | st->pre_fc_norm_hid_va | st->norm_hid_va) & 15ull) == 0ull);
        float ss = 0.0f;
        if (vec_ok) {
            G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(x_row);
            const uint32_t nv4 = HCH >> 3;
            for (uint32_t i = tid; i < nv4; i += 256u) {
                const uint4 xv = x4[i];
                const uint32_t xw[4] = { xv.x, xv.y, xv.z, xv.w };
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float a, b;
                    hix2_unpack_h2_word(xw[p], a, b);
                    ss += a * a + b * b;
                }
            }
        } else {
            for (uint32_t i = tid; i < HCH; i += 256u) {
                const float x = hix2_h_bits2f(x_row[i]);
                ss += x * x;
            }
        }
        const float inv_rms = rsqrtf(mtp_block_sum_256(ss, s_meta.red) / static_cast<float>(HCH) + eps);
        if (vec_ok) {
            G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(x_row);
            G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(w_ptr);
            G_PTR(uint4) o4 = reinterpret_cast<G_PTR(uint4)>(out_row);
            const uint32_t nv4 = HCH >> 3;
            for (uint32_t i = tid; i < nv4; i += 256u) {
                const uint4 xv = x4[i];
                const uint4 wv = w4[i];
                const uint32_t xw[4] = { xv.x, xv.y, xv.z, xv.w };
                const uint32_t ww[4] = { wv.x, wv.y, wv.z, wv.w };
                uint32_t ow[4];
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float x0, x1, w0, w1;
                    hix2_unpack_h2_word(xw[p], x0, x1);
                    hix2_unpack_h2_word(ww[p], w0, w1);
                    ow[p] = hix2_pack_h2_bits((x0 * inv_rms) * (1.0f + w0), (x1 * inv_rms) * (1.0f + w1));
                }
                o4[i] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
            }
        } else {
            for (uint32_t i = tid; i < HCH; i += 256u) {
                const float x = hix2_h_bits2f(x_row[i]);
                const float w = hix2_h_bits2f(w_ptr[i]);
                out_row[i] = hix2_f2h_bits((x * inv_rms) * (1.0f + w));
            }
        }
    }
}

__device__ __forceinline__ void mtp_phase_fc_fuse(
    G_CPTR(Hix2Qwen4MtpMegaState) st,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t global_wave = cta * 8u + wave;
    const uint32_t total_waves = mega_ctas * 8u;
    const uint32_t H = st->hidden_size;
    const uint32_t HC = st->hc_count;
    const uint32_t nv4_h = H >> 3;
    const uint32_t nw4_h = H >> 4;
    const bool vec_ok = ((H & 15u) == 0u) && (HC <= 4u) &&
        (((st->norm_emb_va | st->norm_hid_va | st->fc_emb_u8_va | st->fc_hid_u8_va | st->s_va) & 15ull) == 0ull);
    const bool use_lds = vec_ok && ((1u + HC) * nv4_h <= kMtpFcLdsU4Cap);

    if (use_lds) {
        G_CPTR(uint4) emb4 = reinterpret_cast<G_CPTR(uint4)>(st->norm_emb_va);
        G_CPTR(uint4) hid4 = reinterpret_cast<G_CPTR(uint4)>(st->norm_hid_va);
        for (uint32_t i = tid; i < nv4_h; i += 256u) s_u.fc.x4[i] = emb4[i];
        const uint32_t tot_hid4 = HC * nv4_h;
        for (uint32_t i = tid; i < tot_hid4; i += 256u) s_u.fc.x4[nv4_h + i] = hid4[i];
        __syncthreads();

        G_CPTR(float) e_sc = reinterpret_cast<G_CPTR(float)>(st->fc_emb_sc_va);
        G_CPTR(float) h_sc = reinterpret_cast<G_CPTR(float)>(st->fc_hid_sc_va);
        G_PTR(uint16_t) s_out = reinterpret_cast<G_PTR(uint16_t)>(st->s_va);
        for (uint32_t row = global_wave; row < H; row += total_waves) {
            G_CPTR(uint4) we4 = reinterpret_cast<G_CPTR(uint4)>(st->fc_emb_u8_va + static_cast<uint64_t>(row) * H);
            G_CPTR(uint4) wh4 = reinterpret_cast<G_CPTR(uint4)>(st->fc_hid_u8_va + static_cast<uint64_t>(row) * H);
            float acc_e = 0.0f;
            for (uint32_t kw = lane; kw < nw4_h; kw += 32u) {
                acc_e = mtp_dot_w8_u4_x2(
                    hix2_load_u4_slc(we4 + kw),
                    s_u.fc.x4[kw * 2u + 0u],
                    s_u.fc.x4[kw * 2u + 1u],
                    acc_e);
            }
            const float emb_f16 = hix2_round_f16_f(hix2_wave_sum_f32(acc_e) * e_sc[row]);

            float acc_h[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            for (uint32_t kw = lane; kw < nw4_h; kw += 32u) {
                const uint4 wvh = hix2_load_u4_slc(wh4 + kw);
                #pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    if (c < HC) {
                        const uint4 xha = s_u.fc.x4[(1u + c) * nv4_h + kw * 2u + 0u];
                        const uint4 xhb = s_u.fc.x4[(1u + c) * nv4_h + kw * 2u + 1u];
                        acc_h[c] = mtp_dot_w8_u4_x2(wvh, xha, xhb, acc_h[c]);
                    }
                }
            }
            hix2_wave_sum4_f32(acc_h[0], acc_h[1], acc_h[2], acc_h[3]);
            if (lane == 0u) {
                const float hsc = h_sc[row];
                for (uint32_t c = 0u; c < HC; ++c) {
                    const float hid_f16 = hix2_round_f16_f(acc_h[c] * hsc);
                    s_out[static_cast<uint64_t>(c) * H + row] = hix2_f2h_bits(hid_f16 + emb_f16);
                }
            }
        }
        return;
    }

    G_CPTR(uint16_t) emb = reinterpret_cast<G_CPTR(uint16_t)>(st->norm_emb_va);
    G_CPTR(uint16_t) hid = reinterpret_cast<G_CPTR(uint16_t)>(st->norm_hid_va);
    G_CPTR(uint8_t) we = reinterpret_cast<G_CPTR(uint8_t)>(st->fc_emb_u8_va);
    G_CPTR(float) e_sc = reinterpret_cast<G_CPTR(float)>(st->fc_emb_sc_va);
    G_CPTR(uint8_t) wh = reinterpret_cast<G_CPTR(uint8_t)>(st->fc_hid_u8_va);
    G_CPTR(float) h_sc = reinterpret_cast<G_CPTR(float)>(st->fc_hid_sc_va);
    G_PTR(uint16_t) s_out = reinterpret_cast<G_PTR(uint16_t)>(st->s_va);
    for (uint32_t row = global_wave; row < H; row += total_waves) {
        G_CPTR(uint8_t) wer = we + static_cast<uint64_t>(row) * H;
        G_CPTR(uint8_t) whr = wh + static_cast<uint64_t>(row) * H;
        float acc_e = 0.0f;
        for (uint32_t k = lane; k < H; k += 32u) {
            acc_e += hix2_h_bits2f(emb[k]) * static_cast<float>(static_cast<int32_t>(wer[k]) - 128);
        }
        const float emb_f16 = hix2_round_f16_f(hix2_wave_sum_f32(acc_e) * e_sc[row]);
        const float hsc = h_sc[row];
        for (uint32_t c = 0u; c < HC; ++c) {
            float acc_h = 0.0f;
            G_CPTR(uint16_t) hc_row = hid + static_cast<uint64_t>(c) * H;
            for (uint32_t k = lane; k < H; k += 32u) {
                acc_h += hix2_h_bits2f(hc_row[k]) * static_cast<float>(static_cast<int32_t>(whr[k]) - 128);
            }
            const float hid_f16 = hix2_round_f16_f(hix2_wave_sum_f32(acc_h) * hsc);
            if (lane == 0u) s_out[static_cast<uint64_t>(c) * H + row] = hix2_f2h_bits(hid_f16 + emb_f16);
        }
    }
}

__device__ __forceinline__ void mtp_phase_hc_norm_only(
    G_CPTR(Hix2Qwen4MtpMegaState) st,
    uint64_t norm_va,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid) {
    hix2_qwen4_hc_norm_f16<Hix2Qwen4MtpMegaState, false, true>(
        st, norm_va, 1u, cta, tid, mega_ctas, s_meta.red);
}

__device__ __forceinline__ void mtp_phase_hc_combine_norm(
    G_CPTR(Hix2Qwen4MtpMegaState) st,
    uint64_t next_norm_va,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid) {
    hix2_qwen4_hc_combine_norm_core<Hix2Qwen4MtpMegaState, true, true, true, false>(
        st, s_meta.red, s_u.hc.x4, 1u, next_norm_va, 0ull, 1u, 0.0f,
        cta, tid, mega_ctas);
}

__device__ __forceinline__ void mtp_phase_hc_down(
    G_CPTR(Hix2Qwen4MtpMegaState) st,
    uint64_t down_va,
    uint64_t inj_va,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g_wave = cta * 8u + wave;
    const uint32_t g_waves = mega_ctas * 8u;
    const uint32_t H = st->hidden_size;
    const uint32_t HC = st->hc_count;
    const uint32_t HCH = HC * H;
    const uint32_t R_hc = st->hc_lowrank;
    const float inv_hc = st->inv_hc;
    const uint32_t inj_rows = (inj_va != 0ull) ? HC : 0u;
    const uint32_t tot_rows = R_hc + inj_rows;
    const uint32_t nv4 = HCH >> 3;
    const bool can_v4 = ((HCH & 7u) == 0u) && (((st->s_hat_va | down_va) & 15ull) == 0ull) &&
                        (inj_va == 0ull || (inj_va & 15ull) == 0ull);
    const bool use_lds = can_v4 && (nv4 <= kMtpHcLdsU4Cap);
    G_PTR(uint16_t) u_out = reinterpret_cast<G_PTR(uint16_t)>(st->hc_u_va);
    G_PTR(uint16_t) inj_out = reinterpret_cast<G_PTR(uint16_t)>(st->hc_inj_va);

    if (use_lds) {
        G_CPTR(uint4) sh4 = reinterpret_cast<G_CPTR(uint4)>(st->s_hat_va);
        for (uint32_t i = tid; i < nv4; i += 256u) s_u.hc.x4[i] = sh4[i];
        __syncthreads();
        for (uint32_t r = g_wave; r < tot_rows; r += g_waves) {
            const bool is_inj = (r >= R_hc);
            const uint32_t wr = is_inj ? (r - R_hc) : r;
            G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(
                (is_inj ? inj_va : down_va) + static_cast<uint64_t>(wr) * HCH * 2ull);
            float acc = 0.0f;
            for (uint32_t p = lane; p < nv4; p += 32u) {
                const uint4 xv = s_u.hc.x4[p];
                const uint4 wv = hix2_load_u4_slc(&w4[p]);
                acc = hix2_dot2_u32(xv.x, wv.x, acc);
                acc = hix2_dot2_u32(xv.y, wv.y, acc);
                acc = hix2_dot2_u32(xv.z, wv.z, acc);
                acc = hix2_dot2_u32(xv.w, wv.w, acc);
            }
            acc = hix2_wave_sum_f32(acc);
            if (lane == 0u) {
                const float g_f16 = hix2_round_f16_f(acc);
                if (is_inj) inj_out[wr] = hix2_f2h_bits(g_f16);
                else u_out[wr] = hix2_f2h_bits(mtp_silu_f32(g_f16 * inv_hc));
            }
        }
    } else {
        G_CPTR(uint16_t) x_p = reinterpret_cast<G_CPTR(uint16_t)>(st->s_hat_va);
        for (uint32_t r = g_wave; r < tot_rows; r += g_waves) {
            const bool is_inj = (r >= R_hc);
            const uint32_t wr = is_inj ? (r - R_hc) : r;
            G_CPTR(uint16_t) w_p = reinterpret_cast<G_CPTR(uint16_t)>(is_inj ? inj_va : down_va) +
                                   static_cast<uint64_t>(wr) * HCH;
            float acc = 0.0f;
            for (uint32_t k = lane; k < HCH; k += 32u) acc += hix2_h_bits2f(x_p[k]) * hix2_h_bits2f(w_p[k]);
            acc = hix2_wave_sum_f32(acc);
            if (lane == 0u) {
                const float g_f16 = hix2_round_f16_f(acc);
                if (is_inj) inj_out[wr] = hix2_f2h_bits(g_f16);
                else u_out[wr] = hix2_f2h_bits(mtp_silu_f32(g_f16 * inv_hc));
            }
        }
    }
}

__device__ __forceinline__ void mtp_phase_hc_up(
    G_CPTR(Hix2Qwen4MtpMegaState) st,
    uint64_t up_va,
    uint64_t out_va,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g_wave = cta * 8u + wave;
    const uint32_t g_waves = mega_ctas * 8u;
    const uint32_t H = st->hidden_size;
    const uint32_t HC = st->hc_count;
    const uint32_t R_hc = st->hc_lowrank;
    const float inv_hc = st->inv_hc;
    const uint32_t rv4 = R_hc >> 3;
    const bool can_v4 = ((R_hc & 7u) == 0u) && (((st->hc_u_va | up_va) & 15ull) == 0ull);
    const bool use_lds = can_v4 && (rv4 <= kMtpHcLdsU4Cap);
    G_CPTR(uint16_t) s_hat = reinterpret_cast<G_CPTR(uint16_t)>(st->s_hat_va);
    G_PTR(uint16_t) dst = reinterpret_cast<G_PTR(uint16_t)>(out_va);

    if (use_lds) {
        G_CPTR(uint4) u4 = reinterpret_cast<G_CPTR(uint4)>(st->hc_u_va);
        for (uint32_t i = tid; i < rv4; i += 256u) s_u.hc.x4[i] = u4[i];
        __syncthreads();
        for (uint32_t row = g_wave; row < H; row += g_waves) {
            float mix_acc = 0.0f;
            for (uint32_t c = 0u; c < HC; ++c) {
                G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(
                    up_va + (static_cast<uint64_t>(c) * H + row) * R_hc * 2ull);
                float dg = 0.0f;
                for (uint32_t p = lane; p < rv4; p += 32u) {
                    const uint4 xv = s_u.hc.x4[p];
                    const uint4 wv = hix2_load_u4_slc(&w4[p]);
                    dg = hix2_dot2_u32(xv.x, wv.x, dg);
                    dg = hix2_dot2_u32(xv.y, wv.y, dg);
                    dg = hix2_dot2_u32(xv.z, wv.z, dg);
                    dg = hix2_dot2_u32(xv.w, wv.w, dg);
                }
                dg = hix2_wave_sum_f32(dg);
                if (lane == 0u) {
                    const float gl = hix2_round_f16_f(dg);
                    const float sig = 1.0f / (1.0f + hw_exp2_f32(-gl * HIX2_LOG2E));
                    mix_acc += sig * hix2_h_bits2f(s_hat[static_cast<uint64_t>(c) * H + row]);
                }
            }
            if (lane == 0u) dst[row] = hix2_f2h_bits(mix_acc * inv_hc);
        }
    } else {
        G_CPTR(uint16_t) u_p = reinterpret_cast<G_CPTR(uint16_t)>(st->hc_u_va);
        for (uint32_t row = g_wave; row < H; row += g_waves) {
            float mix_acc = 0.0f;
            for (uint32_t c = 0u; c < HC; ++c) {
                G_CPTR(uint16_t) w_p = reinterpret_cast<G_CPTR(uint16_t)>(up_va) +
                                       (static_cast<uint64_t>(c) * H + row) * R_hc;
                float dg = 0.0f;
                for (uint32_t k = lane; k < R_hc; k += 32u) dg += hix2_h_bits2f(u_p[k]) * hix2_h_bits2f(w_p[k]);
                dg = hix2_wave_sum_f32(dg);
                if (lane == 0u) {
                    const float gl = hix2_round_f16_f(dg);
                    const float sig = 1.0f / (1.0f + hw_exp2_f32(-gl * HIX2_LOG2E));
                    mix_acc += sig * hix2_h_bits2f(s_hat[static_cast<uint64_t>(c) * H + row]);
                }
            }
            if (lane == 0u) dst[row] = hix2_f2h_bits(mix_acc * inv_hc);
        }
    }
}

__device__ __forceinline__ void mtp_dense_w8_stage_and_gemv(
    uint64_t x_va,
    uint32_t k_cols,
    uint64_t w_u8_va,
    uint64_t w_sc_va,
    uint64_t out_va,
    uint32_t n_rows,
    uint32_t g_wave,
    uint32_t g_waves,
    uint32_t tid,
    uint32_t lane) {
    const uint32_t xv4 = k_cols >> 3;
    const uint32_t kw4 = k_cols >> 4;
    const bool use_lds = ((k_cols & 15u) == 0u) && (((x_va | w_u8_va) & 15ull) == 0ull) && (xv4 <= kMtpFcLdsU4Cap);
    if (use_lds) {
        G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(x_va);
        for (uint32_t i = tid; i < xv4; i += 256u) s_u.fc.x4[i] = x4[i];
        __syncthreads();
        G_CPTR(float) sc_p = reinterpret_cast<G_CPTR(float)>(w_sc_va);
        G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(out_va);
        for (uint32_t r = g_wave; r < n_rows; r += g_waves) {
            G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(w_u8_va + static_cast<uint64_t>(r) * k_cols);
            float acc = 0.0f;
            for (uint32_t kw = lane; kw < kw4; kw += 32u) {
                acc = mtp_dot_w8_u4_x2(hix2_load_u4_slc(w4 + kw), s_u.fc.x4[kw * 2u + 0u], s_u.fc.x4[kw * 2u + 1u], acc);
            }
            acc = hix2_wave_sum_f32(acc) * sc_p[r];
            if (lane == 0u) out_p[r] = hix2_f2h_bits(acc);
        }
        return;
    }
    G_CPTR(uint16_t) xp = reinterpret_cast<G_CPTR(uint16_t)>(x_va);
    G_CPTR(uint8_t) wp = reinterpret_cast<G_CPTR(uint8_t)>(w_u8_va);
    G_CPTR(float) scp = reinterpret_cast<G_CPTR(float)>(w_sc_va);
    G_PTR(uint16_t) op = reinterpret_cast<G_PTR(uint16_t)>(out_va);
    for (uint32_t r = g_wave; r < n_rows; r += g_waves) {
        G_CPTR(uint8_t) wr = wp + static_cast<uint64_t>(r) * k_cols;
        float acc = 0.0f;
        for (uint32_t k = lane; k < k_cols; k += 32u) {
            acc += hix2_h_bits2f(xp[k]) * static_cast<float>(static_cast<int32_t>(wr[k]) - 128);
        }
        acc = hix2_wave_sum_f32(acc) * scp[r];
        if (lane == 0u) op[r] = hix2_f2h_bits(acc);
    }
}

__device__ __forceinline__ void mtp_phase_qkv_idx_proj(
    G_CPTR(Hix2Qwen4MtpMegaState) st,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g_wave = cta * 8u + wave;
    const uint32_t g_waves = mega_ctas * 8u;
    const uint32_t H = st->hidden_size;
    const uint32_t D = st->head_dim;
    const uint32_t Nq = 2u * st->num_q_heads * D;
    const uint32_t Nk = st->num_kv_heads * D;
    const uint32_t Nv = Nk;
    const uint32_t Nidx = (st->idx_n_heads + 1u) * st->idx_head_dim;
    const uint32_t tot_rows = Nq + Nk + Nv + Nidx;

    const uint32_t xv4 = H >> 3;
    const uint32_t kw4 = H >> 4;
    const bool use_lds = ((H & 15u) == 0u) && (xv4 <= kMtpFcLdsU4Cap) &&
        (((st->blk_in_va | st->q_u8_va | st->k_u8_va | st->v_u8_va | st->idx_qk_u8_va) & 15ull) == 0ull);
    if (use_lds) {
        G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(st->blk_in_va);
        for (uint32_t i = tid; i < xv4; i += 256u) s_u.fc.x4[i] = x4[i];
        __syncthreads();
    }

    for (uint32_t gr = g_wave; gr < tot_rows; gr += g_waves) {
        uint64_t wu8 = 0ull, wsc = 0ull, ova = 0ull;
        uint32_t lr = gr;
        if (gr < Nq) {
            wu8 = st->q_u8_va; wsc = st->q_sc_va; ova = st->qsa_q_gate_va;
        } else if (gr < Nq + Nk) {
            lr = gr - Nq;
            wu8 = st->k_u8_va; wsc = st->k_sc_va; ova = st->qsa_k_va;
        } else if (gr < Nq + Nk + Nv) {
            lr = gr - (Nq + Nk);
            wu8 = st->v_u8_va; wsc = st->v_sc_va; ova = st->qsa_v_va;
        } else {
            lr = gr - (Nq + Nk + Nv);
            wu8 = st->idx_qk_u8_va; wsc = st->idx_qk_sc_va; ova = st->qsa_idx_qk_va;
        }
        float acc = 0.0f;
        if (use_lds) {
            G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(wu8 + static_cast<uint64_t>(lr) * H);
            for (uint32_t kw = lane; kw < kw4; kw += 32u) {
                acc = mtp_dot_w8_u4_x2(hix2_load_u4_slc(w4 + kw), s_u.fc.x4[kw * 2u], s_u.fc.x4[kw * 2u + 1u], acc);
            }
        } else {
            G_CPTR(uint16_t) xp = reinterpret_cast<G_CPTR(uint16_t)>(st->blk_in_va);
            G_CPTR(uint8_t) wr = reinterpret_cast<G_CPTR(uint8_t)>(wu8 + static_cast<uint64_t>(lr) * H);
            for (uint32_t k = lane; k < H; k += 32u) {
                acc += hix2_h_bits2f(xp[k]) * static_cast<float>(static_cast<int32_t>(wr[k]) - 128);
            }
        }
        acc = hix2_wave_sum_f32(acc) * reinterpret_cast<G_CPTR(float)>(wsc)[lr];
        if (lane == 0u) reinterpret_cast<G_PTR(uint16_t)>(ova)[lr] = hix2_f2h_bits(acc);
    }
}

__device__ __forceinline__ void mtp_phase_qsa_prep(
    G_CPTR(Hix2Qwen4MtpMegaState) st,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid) {
    const uint32_t pos_s = s_meta.pos_start + s_meta.step_idx;
    const uint32_t hwave = tid >> 5;
    const uint32_t hlane = tid & 31u;
    const bool is_low_half = (tid < 128u);
    const uint32_t R = st->idx_compress_ratio;
    const uint32_t i_h = st->idx_n_heads;
    const uint32_t h_q = st->num_q_heads;
    const uint32_t h_kv = st->num_kv_heads;
    const uint32_t rot_dim = st->rotary_dim;
    const uint32_t blk_sz = st->block_size;
    const float rope_theta = st->rope_theta;
    const float eps = st->rms_eps;
    const uint32_t kv_mode = st->kv_mode;

    const uint32_t n_idx_items = i_h + 1u;
    const uint32_t n_qsa_items = h_q + h_kv;
    const uint32_t tot_items = n_idx_items + n_qsa_items;

    const uint32_t half_r = rot_dim >> 1;
    const bool a0_idx = is_low_half && ((tid < half_r) || (tid >= rot_dim));
    const bool a1_idx = is_low_half && (tid < half_r);
    const uint32_t i0_idx = tid;
    const uint32_t i1_idx = tid + half_r;
    const uint32_t i0_qsa = (tid < half_r) ? tid : (half_r + tid);
    const uint32_t i1_qsa = (tid < half_r) ? (tid + half_r) : (128u + tid);

    for (uint32_t th = cta; th < tot_items; th += mega_ctas) {
        if (th < n_idx_items) {
            if (th < i_h) {
                G_CPTR(uint16_t) q_ptr = reinterpret_cast<G_CPTR(uint16_t)>(st->qsa_idx_qk_va) + static_cast<uint64_t>(th) * 128u;
                G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(st->idx_q_ln_va);
                G_PTR(uint16_t) q_out = reinterpret_cast<G_PTR(uint16_t)>(st->qsa_idx_q_va) + static_cast<uint64_t>(th) * 128u;
                const float x0 = a0_idx ? hix2_h_bits2f(q_ptr[i0_idx]) : 0.0f;
                const float x1 = a1_idx ? hix2_h_bits2f(q_ptr[i1_idx]) : 0.0f;
                const float inv_rms = rsqrtf(mtp_block_sum_256(x0 * x0 + x1 * x1, s_meta.red) / 128.0f + eps);
                if (is_low_half) {
                    float r0 = a0_idx ? hix2_round_f16_f((x0 * inv_rms) * (1.0f + hix2_h_bits2f(nw[i0_idx]))) : 0.0f;
                    float r1 = a1_idx ? hix2_round_f16_f((x1 * inv_rms) * (1.0f + hix2_h_bits2f(nw[i1_idx]))) : 0.0f;
                    hix2_apply_partial_neox_rope_128(tid, pos_s, rot_dim, rope_theta, r0, r1);
                    if (a0_idx) q_out[i0_idx] = hix2_f2h_bits(r0);
                    if (a1_idx) q_out[i1_idx] = hix2_f2h_bits(r1);
                }
            } else if ((pos_s % R) == (R - 1u)) {
                const uint32_t blk = pos_s / R;
                const uint32_t blk_start_pos = blk * R;
                G_CPTR(uint16_t) qk_k = reinterpret_cast<G_CPTR(uint16_t)>(st->qsa_idx_qk_va) + static_cast<uint64_t>(i_h) * 128u;
                G_CPTR(uint16_t) ring_base = reinterpret_cast<G_CPTR(uint16_t)>(s_meta.idx_k_ring_va);
                G_CPTR(uint16_t) kw = reinterpret_cast<G_CPTR(uint16_t)>(st->idx_k_ln_va);
                G_PTR(uint16_t) k_comp = reinterpret_cast<G_PTR(uint16_t)>(s_meta.idx_k_comp_va) + static_cast<uint64_t>(blk) * 128u;
                float mean0 = 0.0f, mean1 = 0.0f;
                for (uint32_t u = 0u; u < R; ++u) {
                    const uint32_t pu = blk_start_pos + u;
                    G_CPTR(uint16_t) row = (pu >= pos_s) ? qk_k : (ring_base + static_cast<uint64_t>(u) * 128u);
                    if (a0_idx) mean0 += hix2_h_bits2f(row[i0_idx]);
                    if (a1_idx) mean1 += hix2_h_bits2f(row[i1_idx]);
                }
                const float k0 = a0_idx ? hix2_round_f16_f(mean0 / static_cast<float>(R)) : 0.0f;
                const float k1 = a1_idx ? hix2_round_f16_f(mean1 / static_cast<float>(R)) : 0.0f;
                const float inv_rms = rsqrtf(mtp_block_sum_256(k0 * k0 + k1 * k1, s_meta.red) / 128.0f + eps);
                if (is_low_half) {
                    float r0 = a0_idx ? hix2_round_f16_f((k0 * inv_rms) * (1.0f + hix2_h_bits2f(kw[i0_idx]))) : 0.0f;
                    float r1 = a1_idx ? hix2_round_f16_f((k1 * inv_rms) * (1.0f + hix2_h_bits2f(kw[i1_idx]))) : 0.0f;
                    hix2_apply_partial_neox_rope_128(tid, blk_start_pos, rot_dim, rope_theta, r0, r1);
                    if (a0_idx) k_comp[i0_idx] = hix2_f2h_bits(r0);
                    if (a1_idx) k_comp[i1_idx] = hix2_f2h_bits(r1);
                }
            }
        } else {
            const uint32_t by = th - n_idx_items;
            const bool is_q = (by < h_q);
            float x0 = 0.0f, x1 = 0.0f;
            uint16_t nw0 = 0u, nw1 = 0u;
            if (is_low_half) {
                if (is_q) {
                    const uint32_t h = by;
                    G_CPTR(uint16_t) q_ptr = reinterpret_cast<G_CPTR(uint16_t)>(st->qsa_q_gate_va) + static_cast<uint64_t>(h) * 512u;
                    G_CPTR(uint16_t) g_ptr = q_ptr + 256u;
                    G_PTR(uint16_t) g_out = reinterpret_cast<G_PTR(uint16_t)>(st->qsa_gate_va) + static_cast<uint64_t>(h) * 256u;
                    g_out[tid] = g_ptr[tid];
                    g_out[tid + 128u] = g_ptr[tid + 128u];
                    x0 = hix2_h_bits2f(q_ptr[i0_qsa]);
                    x1 = hix2_h_bits2f(q_ptr[i1_qsa]);
                    G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(st->q_norm_va);
                    nw0 = nw[i0_qsa];
                    nw1 = nw[i1_qsa];
                } else {
                    const uint32_t kh = by - h_q;
                    G_CPTR(uint16_t) k_ptr = reinterpret_cast<G_CPTR(uint16_t)>(st->qsa_k_va) + static_cast<uint64_t>(kh) * 256u;
                    x0 = hix2_h_bits2f(k_ptr[i0_qsa]);
                    x1 = hix2_h_bits2f(k_ptr[i1_qsa]);
                    G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(st->k_norm_va);
                    nw0 = nw[i0_qsa];
                    nw1 = nw[i1_qsa];
                }
            }
            const float inv_rms = rsqrtf(mtp_block_sum_256(x0 * x0 + x1 * x1, s_meta.red) / 256.0f + eps);
            if (is_low_half) {
                float r0 = hix2_round_f16_f((x0 * inv_rms) * (1.0f + hix2_h_bits2f(nw0)));
                float r1 = hix2_round_f16_f((x1 * inv_rms) * (1.0f + hix2_h_bits2f(nw1)));
                hix2_apply_partial_neox_rope_128(tid, pos_s, rot_dim, rope_theta, r0, r1);
                if (is_q) {
                    const uint32_t h = by;
                    G_PTR(uint16_t) q_out = reinterpret_cast<G_PTR(uint16_t)>(st->qsa_q_va) + static_cast<uint64_t>(h) * 256u;
                    q_out[i0_qsa] = hix2_f2h_bits(r0);
                    q_out[i1_qsa] = hix2_f2h_bits(r1);
                } else {
                    const uint32_t kh = by - h_q;
                    G_CPTR(uint16_t) v_ptr = reinterpret_cast<G_CPTR(uint16_t)>(st->qsa_v_va) + static_cast<uint64_t>(kh) * 256u;
                    const uint32_t blk = reinterpret_cast<G_CPTR(uint32_t)>(s_meta.kv_bt_va)[pos_s / blk_sz];
                    const uint32_t slot = pos_s % blk_sz;
                    const uint64_t pool_recs = static_cast<uint64_t>(h_kv) * blk_sz;
                    if (kv_mode == HIX2_KV_MODE_FP16) {
                        const uint64_t pool_stride = pool_recs * 256u;
                        const uint64_t dst_off = static_cast<uint64_t>(blk) * 2u * pool_stride +
                                                 (static_cast<uint64_t>(kh) * blk_sz + slot) * 256u;
                        G_PTR(uint16_t) k_dst = reinterpret_cast<G_PTR(uint16_t)>(st->kv_pool_va) + dst_off;
                        G_PTR(uint16_t) v_dst = k_dst + pool_stride;
                        k_dst[i0_qsa] = hix2_f2h_bits(r0);
                        k_dst[i1_qsa] = hix2_f2h_bits(r1);
                        v_dst[tid] = v_ptr[tid];
                        v_dst[tid + 128u] = v_ptr[tid + 128u];
                    } else {
                        constexpr uint64_t rec_bytes = 288ull;
                        const uint64_t intra_rec = static_cast<uint64_t>(kh) * blk_sz + slot;
                        const uint64_t k_rec_idx = static_cast<uint64_t>(blk) * 2u * pool_recs + intra_rec;
                        G_PTR(uint8_t) k_rec = reinterpret_cast<G_PTR(uint8_t)>(st->kv_pool_va) + k_rec_idx * rec_bytes;
                        G_PTR(uint8_t) v_rec = k_rec + pool_recs * rec_bytes;
                        hix2_kv_quant_group32_dual_write(r0, i0_qsa >> 5, i0_qsa & 31u, 256u, k_rec, nullptr);
                        hix2_kv_quant_group32_dual_write(r1, i1_qsa >> 5, i1_qsa & 31u, 256u, k_rec, nullptr);
                        const float v0 = hix2_h_bits2f(v_ptr[tid]);
                        const float v1 = hix2_h_bits2f(v_ptr[tid + 128u]);
                        hix2_kv_quant_group32_dual_write(v0, hwave, hlane, 256u, v_rec, nullptr);
                        hix2_kv_quant_group32_dual_write(v1, hwave + 4u, hlane, 256u, v_rec, nullptr);
                    }
                }
            }
        }
        if (th + mega_ctas < tot_items) __syncthreads();
    }
}

__device__ __forceinline__ void mtp_phase_qsa_ring_and_score(
    G_CPTR(Hix2Qwen4MtpMegaState) st,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid) {
    const uint32_t pos_s = s_meta.pos_start + s_meta.step_idx;
    const uint32_t seq_len_s = pos_s + 1u;
    const uint32_t R = st->idx_compress_ratio;

    if (cta == 0u && tid < 128u) {
        const uint32_t tail_start = (seq_len_s / R) * R;
        if (pos_s >= tail_start && pos_s < seq_len_s) {
            G_CPTR(uint16_t) qk_k = reinterpret_cast<G_CPTR(uint16_t)>(st->qsa_idx_qk_va) + static_cast<uint64_t>(st->idx_n_heads) * 128u;
            G_PTR(uint16_t) ring_base = reinterpret_cast<G_PTR(uint16_t)>(s_meta.idx_k_ring_va);
            ring_base[static_cast<uint64_t>(pos_s % R) * 128u + tid] = qk_k[tid];
        }
    }

    const bool need_scores = (s_meta.advance == 0u) || (s_meta.step_idx + 1u == s_meta.n_steps);
    if (seq_len_s > s_meta.eff_budget && need_scores) {
        const uint32_t i_h = st->idx_n_heads;
        const uint32_t n_vis = seq_len_s / R;
        const float idx_scale = st->qsa_idx_scale;
        if (n_vis > s_meta.max_sel_blocks) {
            if (i_h <= 4u) {
                const uint32_t total_q4 = i_h * 16u;
                G_CPTR(uint4) q4_src = reinterpret_cast<G_CPTR(uint4)>(st->qsa_idx_q_va);
                for (uint32_t i = tid; i < total_q4; i += 256u) s_u.qsa_topk.s_q[i] = q4_src[i];
                __syncthreads();
                const uint32_t sub = tid >> 4;
                const uint32_t slane = tid & 15u;
                G_CPTR(uint16_t) k_comp = reinterpret_cast<G_CPTR(uint16_t)>(s_meta.idx_k_comp_va);
                G_PTR(uint32_t) scores_u32 = reinterpret_cast<G_PTR(uint32_t)>(st->qsa_scores_va);
                for (uint32_t b = cta * 16u + sub; b < n_vis; b += mega_ctas * 16u) {
                    const uint4 kv = reinterpret_cast<G_CPTR(uint4)>(k_comp + static_cast<uint64_t>(b) * 128u)[slane];
                    float sum_relu = 0.0f;
                    for (uint32_t h = 0u; h < i_h; ++h) {
                        const uint4 qv = s_u.qsa_topk.s_q[h * 16u + slane];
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
                    if (slane == 0u) scores_u32[b] = hix2_nonneg_f32_to_u32(sum_relu * idx_scale);
                }
            } else {
                G_CPTR(uint16_t) k_comp = reinterpret_cast<G_CPTR(uint16_t)>(s_meta.idx_k_comp_va);
                G_PTR(uint32_t) scores_u32 = reinterpret_cast<G_PTR(uint32_t)>(st->qsa_scores_va);
                for (uint32_t b = cta * 256u + tid; b < n_vis; b += mega_ctas * 256u) {
                    G_CPTR(uint4) kb4 = reinterpret_cast<G_CPTR(uint4)>(k_comp + static_cast<uint64_t>(b) * 128u);
                    float sum_relu = 0.0f;
                    for (uint32_t h = 0u; h < i_h; ++h) {
                        G_CPTR(uint4) qh4 = reinterpret_cast<G_CPTR(uint4)>(st->qsa_idx_q_va + static_cast<uint64_t>(h) * 256ull);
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
        }
    }
}

__device__ __forceinline__ void mtp_phase_qsa_topk_select(
    G_CPTR(Hix2Qwen4MtpMegaState) st,
    uint32_t cta,
    uint32_t tid) {
    if (cta != 0u) return;
    const uint32_t seq_len_s = s_meta.pos_start + s_meta.step_idx + 1u;
    const uint32_t n_vis = seq_len_s / st->idx_compress_ratio;
    G_PTR(uint32_t) sel_blocks = reinterpret_cast<G_PTR(uint32_t)>(st->qsa_sel_blocks_va);
    G_PTR(uint32_t) sel_counts = reinterpret_cast<G_PTR(uint32_t)>(st->qsa_sel_counts_va);
    if (n_vis <= s_meta.max_sel_blocks) {
        for (uint32_t b = tid; b < n_vis; b += 256u) sel_blocks[b] = b;
        if (tid == 0u) sel_counts[0] = n_vis;
    } else {
        hix2_radix_topk_compact_u32_256(
            reinterpret_cast<G_CPTR(uint32_t)>(st->qsa_scores_va),
            n_vis, s_meta.max_sel_blocks, tid, sel_blocks, sel_counts,
            s_u.qsa_topk.s_hist, &s_u.qsa_topk.s_prefix_ok, &s_u.qsa_topk.s_thresh, &s_u.qsa_topk.s_gt_count);
    }
}

__device__ __forceinline__ void mtp_phase_qsa_attn_map(
    G_CPTR(Hix2Qwen4MtpMegaState) st,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t global_wave = cta * 8u + wave;
    const uint32_t total_waves = mega_ctas * 8u;
    const uint32_t pos_s = s_meta.pos_start + s_meta.step_idx;
    const uint32_t seq_len_s = pos_s + 1u;
    const bool is_sp = (seq_len_s > s_meta.eff_budget);
    const uint32_t span = is_sp ? s_meta.eff_budget : seq_len_s;

    bool did_split = false;
    uint32_t n_splits = 1u;
    if (span >= 128u) {
        const uint32_t raw_sp = span / 64u;
        n_splits = (raw_sp < 2u) ? 2u : ((raw_sp > 32u) ? 32u : raw_sp);
        did_split = true;
    }
    if (tid == 0u) {
        s_meta.qsa_did_split = did_split ? 1u : 0u;
        s_meta.qsa_n_splits = n_splits;
    }

    const uint32_t h_q = st->num_q_heads;
    const uint32_t h_kv = st->num_kv_heads;
    const uint32_t blk_sz = st->block_size;
    const uint32_t R = st->idx_compress_ratio;
    const float attn_scale = st->qsa_attn_scale;
    const uint32_t gqa_ratio = h_q / h_kv;
    const uint64_t pool_recs = static_cast<uint64_t>(h_kv) * blk_sz;
    const bool blk16 = (blk_sz == 16u);
    const bool is_fp16 = (st->kv_mode == HIX2_KV_MODE_FP16);
    constexpr float kLn2 = 0.6931471805599453f;
    G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(s_meta.kv_bt_va);
    G_CPTR(uint8_t) kv_pool = reinterpret_cast<G_CPTR(uint8_t)>(st->kv_pool_va);
    G_CPTR(uint32_t) sb = reinterpret_cast<G_CPTR(uint32_t)>(st->qsa_sel_blocks_va);
    const uint32_t n_sel = is_sp ? reinterpret_cast<G_CPTR(uint32_t)>(st->qsa_sel_counts_va)[0] : 0u;
    const uint32_t sel_items = n_sel * R;
    const uint32_t tail_start = (seq_len_s / R) * R;
    const uint32_t tail_len = (seq_len_s > tail_start) ? (seq_len_s - tail_start) : 0u;
    const uint32_t total_items = is_sp ? (sel_items + tail_len) : seq_len_s;

    const uint32_t total_work = did_split ? (h_q * n_splits) : h_q;
    const uint32_t chunk = did_split ? ((total_items + n_splits - 1u) / n_splits) : total_items;

    for (uint32_t wid = global_wave; wid < total_work; wid += total_waves) {
        const uint32_t sp = did_split ? (wid / h_q) : 0u;
        const uint32_t h = did_split ? (wid - sp * h_q) : wid;
        const uint32_t kh = h / gqa_ratio;
        const uint32_t start = did_split ? (sp * chunk) : 0u;
        const uint32_t end = did_split ? (((start + chunk) < total_items) ? (start + chunk) : total_items) : total_items;
        const uint4 q4 = reinterpret_cast<G_CPTR(uint4)>(st->qsa_q_va + static_cast<uint64_t>(h) * 512ull)[lane];
        float m_i_log2 = -1.0e30f;
        float l_i = 0.0f;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        uint32_t si = (is_sp && start < sel_items) ? (start / R) : 0u;
        uint32_t u = (is_sp && start < sel_items) ? (start - si * R) : 0u;
        uint32_t cur_sb_base = (is_sp && start < sel_items) ? (sb[si] * R) : 0u;
        for (uint32_t idx = start; idx < end; ++idx) {
            uint32_t kp;
            if (!is_sp) {
                kp = idx;
            } else if (idx < sel_items) {
                kp = cur_sb_base + u;
                if (++u == R) {
                    u = 0u;
                    ++si;
                    if (idx + 1u < end && idx + 1u < sel_items) cur_sb_base = sb[si] * R;
                }
                if (kp > pos_s || kp >= seq_len_s) continue;
            } else {
                kp = tail_start + (idx - sel_items);
            }
            if (is_fp16) {
                hix2_qwen4_qsa_attend_pos_w32<false>(
                    kp, kh, static_cast<int>(lane), blk_sz, blk16, true, attn_scale, q4,
                    pool_recs, blk_tbl, kv_pool, m_i_log2, l_i, acc, 0ull);
            } else {
                hix2_qwen4_qsa_attend_pos_w32<true>(
                    kp, kh, static_cast<int>(lane), blk_sz, blk16, false, attn_scale, q4,
                    pool_recs, blk_tbl, kv_pool, m_i_log2, l_i, acc, 0ull);
            }
        }
        if (did_split) {
            const uint64_t hs_idx = static_cast<uint64_t>(h) * n_splits + sp;
            if (lane == 0u) {
                G_PTR(float) ml = reinterpret_cast<G_PTR(float)>(st->qsa_split_ml_va) + hs_idx * 2u;
                ml[0] = (l_i > 0.0f) ? (m_i_log2 * kLn2) : -1.0e30f;
                ml[1] = l_i;
            }
            G_PTR(f32x4) pacc4 = reinterpret_cast<G_PTR(f32x4)>(st->qsa_split_acc_va + (hs_idx * 256u + static_cast<uint64_t>(lane) * 8u) * 4ull);
            pacc4[0] = f32x4{acc[0], acc[1], acc[2], acc[3]};
            pacc4[1] = f32x4{acc[4], acc[5], acc[6], acc[7]};
        } else {
            const float inv_l = (l_i > 0.0f) ? __builtin_amdgcn_rcpf(l_i) : 0.0f;
            hix2_qwen4_qsa_gate_store_w32(
                st->qsa_gate_va, st->qsa_attn_out_va, static_cast<uint64_t>(h) * 256ull,
                static_cast<int>(lane), inv_l, acc);
        }
    }
}

__device__ __forceinline__ void mtp_phase_qsa_attn_reduce(
    G_CPTR(Hix2Qwen4MtpMegaState) st,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t global_wave = cta * 8u + wave;
    const uint32_t total_waves = mega_ctas * 8u;
    const uint32_t h_q = st->num_q_heads;
    const uint32_t n_splits = s_meta.qsa_n_splits;
    for (uint32_t h = global_wave; h < h_q; h += total_waves) {
        const uint64_t base_hs = static_cast<uint64_t>(h) * n_splits;
        G_CPTR(float) ml_base = reinterpret_cast<G_CPTR(float)>(st->qsa_split_ml_va) + base_hs * 2u;
        float g_m = -1.0e30f;
        for (uint32_t sp = 0u; sp < n_splits; ++sp) {
            const float m_s = ml_base[sp * 2u];
            const float l_s = ml_base[sp * 2u + 1u];
            if (l_s > 0.0f && m_s > g_m) g_m = m_s;
        }
        float tot_l = 0.0f;
        float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (uint32_t sp = 0u; sp < n_splits; ++sp) {
            const float m_s = ml_base[sp * 2u];
            const float l_s = ml_base[sp * 2u + 1u];
            if (l_s > 0.0f) {
                const float w = hw_exp2_f32((m_s - g_m) * HIX2_LOG2E);
                tot_l += w * l_s;
                G_CPTR(f32x4) pa4 = reinterpret_cast<G_CPTR(f32x4)>(
                    st->qsa_split_acc_va + ((base_hs + sp) * 256u + static_cast<uint64_t>(lane) * 8u) * 4ull);
                const f32x4 v0 = pa4[0];
                const f32x4 v1 = pa4[1];
                a[0] += w * v0[0]; a[1] += w * v0[1]; a[2] += w * v0[2]; a[3] += w * v0[3];
                a[4] += w * v1[0]; a[5] += w * v1[1]; a[6] += w * v1[2]; a[7] += w * v1[3];
            }
        }
        const float inv_l = (tot_l > 0.0f) ? __builtin_amdgcn_rcpf(tot_l) : 0.0f;
        hix2_qwen4_qsa_gate_store_w32(
            st->qsa_gate_va, st->qsa_attn_out_va, static_cast<uint64_t>(h) * 256ull,
            static_cast<int>(lane), inv_l, a);
    }
}

__device__ __forceinline__ void mtp_phase_router_and_sh_gu(
    G_CPTR(Hix2Qwen4MtpMegaState) st,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t H = st->hidden_size;
    const uint32_t ne = st->n_routed_experts;
    const uint32_t sh_rows = st->sh_inter_local;

    // Router logits for all ne experts are split across CTAs 0..R-1 when there
    // are enough experts, CTAs, and gu_va capacity (ne*4 B). gu_va is dead
    // after phase 17 of the previous step and is not written until phase 16, so
    // it safely stages the logits. Tiny synthetic models (ne<=32), mega_ctas==1,
    // or tight gu_va keep the serial CTA-0 path.
    uint32_t R = 1u;
    if (mega_ctas > 1u && ne > 32u &&
        static_cast<uint64_t>(st->top_k) * 4ull * static_cast<uint64_t>(st->inter_local) >=
            static_cast<uint64_t>(ne) * 4ull) {
        const uint32_t tasks = ne + sh_rows;
        const float inv_tasks = __builtin_amdgcn_rcpf(static_cast<float>(tasks));
        uint32_t r = static_cast<uint32_t>(static_cast<float>(mega_ctas * ne) * inv_tasks + 0.5f);
        const uint32_t r_ne = (ne + 7u) >> 3;
        if (r > 64u) r = 64u;
        if (r > r_ne) r = r_ne;
        if (r >= mega_ctas) r = mega_ctas - 1u;
        if (r > 1u) R = r;
    }
    R = hix2_uniform_u32<true>(R);

    if (cta < R) {
        const uint32_t h_words = H >> 1;
        G_CPTR(uint32_t) x_row = reinterpret_cast<G_CPTR(uint32_t)>(st->blk_in_va);
        for (uint32_t w = tid; w < h_words; w += 256u) s_u.router.sx_u32[w] = x_row[w];
        __syncthreads();
        G_CPTR(uint32_t) gw_base = reinterpret_cast<G_CPTR(uint32_t)>(st->moe_gate_va);
        const bool can_v4 = ((H & 7u) == 0u) && ((st->moe_gate_va & 15ull) == 0ull);
        const uint32_t h_v4 = h_words >> 2;
        G_PTR(float) logits_g = reinterpret_cast<G_PTR(float)>(st->gu_va);
        for (uint32_t e = cta * 8u + wave; e < ne; e += R * 8u) {
            G_CPTR(uint32_t) gw = gw_base + static_cast<uint64_t>(e) * h_words;
            float acc = 0.0f;
            if (can_v4) {
                G_CPTR(uint4) gw4 = reinterpret_cast<G_CPTR(uint4)>(gw);
                const uint4* sx4 = reinterpret_cast<const uint4*>(s_u.router.sx_u32);
                for (uint32_t v = lane; v < h_v4; v += 32u) {
                    const uint4 xq = sx4[v];
                    const uint4 gq = gw4[v];
                    acc = hix2_dot2_u32(xq.x, gq.x, acc);
                    acc = hix2_dot2_u32(xq.y, gq.y, acc);
                    acc = hix2_dot2_u32(xq.z, gq.z, acc);
                    acc = hix2_dot2_u32(xq.w, gq.w, acc);
                }
            } else {
                for (uint32_t w = lane; w < h_words; w += 32u) acc = hix2_dot2_u32(s_u.router.sx_u32[w], gw[w], acc);
            }
            acc = hix2_wave_sum_f32(acc);
            if (lane == 0u) {
                if (R > 1u) logits_g[e] = acc;
                else s_u.router.s_logits[e] = acc;
            }
        }
        if (R > 1u) {
            asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
            __syncthreads();
            G_PTR(uint32_t) rc = reinterpret_cast<G_PTR(uint32_t)>(st->barrier_ctr_va) + kMtpRouterCtrWord;
            if (tid == 0u) __atomic_fetch_add(rc, 1u, __ATOMIC_RELEASE);
            if (cta != 0u) return;
            if (tid == 0u) {
                G_PTR(uint32_t) gen_p = reinterpret_cast<G_PTR(uint32_t)>(st->barrier_gen_va);
                uint32_t spins = 0u;
                while (hix2_load_u32_glc(rc) < R) {
                    ++spins;
                    if ((spins & 0xFFu) == 0u &&
                        hix2_load_u32_glc(gen_p + HIX2_MEGA_ABORT_WORD_OFF) != 0u) break;
                    if (spins >= HIX2_MEGA_BARRIER_MAX_SPINS) {
                        hix2_store_u32_glc(gen_p + HIX2_MEGA_ABORT_WORD_OFF, 1u);
                        break;
                    }
                    __builtin_amdgcn_s_sleep(0);
                }
                __atomic_thread_fence(__ATOMIC_ACQUIRE);
                s_u.router.s_done = (hix2_load_u32_glc(rc) >= R) ? 1u : 0u;
                if (s_u.router.s_done != 0u) hix2_store_u32_glc(rc, 0u);
                asm volatile("buffer_gl1_inv\n\ts_waitcnt vmcnt(0)" ::: "memory");
            }
            __syncthreads();
            if (s_u.router.s_done == 0u) return;
            asm volatile("buffer_gl0_inv\n\ts_dcache_inv\n\ts_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
            for (uint32_t e = tid; e < ne; e += 256u) s_u.router.s_logits[e] = logits_g[e];
            __syncthreads();
            if (wave == 0u) {
                hix2_qwen4_router_select_wave0(
                    st->rids_va, st->rwts_va, ne, st->top_k, st->norm_topk_prob, lane, s_u.router.s_logits);
            }
            return;
        }
        __syncthreads();
        if (wave == 0u) {
            hix2_qwen4_router_select_wave0(
                st->rids_va, st->rwts_va, ne, st->top_k, st->norm_topk_prob, lane, s_u.router.s_logits);
        }
        if (mega_ctas > 1u) return;
        __syncthreads();
    }

    const uint32_t sh_cta = (R == 1u && mega_ctas == 1u) ? 0u : (cta - R);
    const uint32_t sh_ctas = (R == 1u && mega_ctas == 1u) ? 1u : (mega_ctas - R);
    const uint32_t sh_wave = sh_cta * 8u + wave;
    const uint32_t sh_waves = sh_ctas * 8u;
    const uint32_t n_rows = sh_rows;
    const uint32_t xv4 = H >> 3;
    const uint32_t kw4 = H >> 4;
    const bool use_lds = ((H & 15u) == 0u) && (xv4 <= kMtpFcLdsU4Cap) &&
        (((st->blk_in_va | st->sh_gate_u8_va | st->sh_up_u8_va) & 15ull) == 0ull);
    if (use_lds) {
        G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(st->blk_in_va);
        for (uint32_t i = tid; i < xv4; i += 256u) s_u.fc.x4[i] = x4[i];
        __syncthreads();
    }
    G_CPTR(float) g_sc = reinterpret_cast<G_CPTR(float)>(st->sh_gate_sc_va);
    G_CPTR(float) u_sc = reinterpret_cast<G_CPTR(float)>(st->sh_up_sc_va);
    G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(st->sh_gu_va);
    for (uint32_t row = sh_wave; row < n_rows; row += sh_waves) {
        float acc_g = 0.0f, acc_u = 0.0f;
        if (use_lds) {
            G_CPTR(uint4) wg4 = reinterpret_cast<G_CPTR(uint4)>(st->sh_gate_u8_va + static_cast<uint64_t>(row) * H);
            G_CPTR(uint4) wu4 = reinterpret_cast<G_CPTR(uint4)>(st->sh_up_u8_va + static_cast<uint64_t>(row) * H);
            for (uint32_t kw = lane; kw < kw4; kw += 32u) {
                const uint4 xa = s_u.fc.x4[kw * 2u + 0u];
                const uint4 xb = s_u.fc.x4[kw * 2u + 1u];
                acc_g = mtp_dot_w8_u4_x2(hix2_load_u4_slc(wg4 + kw), xa, xb, acc_g);
                acc_u = mtp_dot_w8_u4_x2(hix2_load_u4_slc(wu4 + kw), xa, xb, acc_u);
            }
        } else {
            G_CPTR(uint16_t) xp = reinterpret_cast<G_CPTR(uint16_t)>(st->blk_in_va);
            G_CPTR(uint8_t) wgr = reinterpret_cast<G_CPTR(uint8_t)>(st->sh_gate_u8_va + static_cast<uint64_t>(row) * H);
            G_CPTR(uint8_t) wur = reinterpret_cast<G_CPTR(uint8_t)>(st->sh_up_u8_va + static_cast<uint64_t>(row) * H);
            for (uint32_t k = lane; k < H; k += 32u) {
                const float xv = hix2_h_bits2f(xp[k]);
                acc_g += xv * static_cast<float>(static_cast<int32_t>(wgr[k]) - 128);
                acc_u += xv * static_cast<float>(static_cast<int32_t>(wur[k]) - 128);
            }
        }
        hix2_wave_sum2_f32(acc_g, acc_u);
        if (lane == 0u) out_p[row] = hix2_f2h_bits(mtp_silu_f32(acc_g * g_sc[row]) * (acc_u * u_sc[row]));
    }
}

__device__ __forceinline__ void mtp_phase_moe_gu_and_sh_down(
    G_CPTR(Hix2Qwen4MtpMegaState) st,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g_wave = cta * 8u + wave;
    const uint32_t g_waves = mega_ctas * 8u;
    const uint32_t H = st->hidden_size;
    const uint32_t top_k = st->top_k;
    const uint32_t inter = st->inter_local;
    const uint32_t sh_inter = st->sh_inter_local;

    if (tid < top_k) s_meta.rids[tid] = reinterpret_cast<G_CPTR(uint32_t)>(st->rids_va)[tid];

    const uint32_t xv4 = H >> 3;
    const uint32_t shv4 = sh_inter >> 3;
    const bool can_lds = ((H & 15u) == 0u) && ((sh_inter & 15u) == 0u) &&
        ((xv4 + shv4) <= kMtpFcLdsU4Cap) &&
        (((st->blk_in_va | st->sh_gu_va | st->exp_w13_u8_va | st->sh_down_u8_va) & 15ull) == 0ull);
    if (can_lds) {
        G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(st->blk_in_va);
        G_CPTR(uint4) sg4 = reinterpret_cast<G_CPTR(uint4)>(st->sh_gu_va);
        for (uint32_t i = tid; i < xv4; i += 256u) s_u.fc.x4[i] = x4[i];
        for (uint32_t i = tid; i < shv4; i += 256u) s_u.fc.x4[xv4 + i] = sg4[i];
    }
    __syncthreads();

    const uint32_t n_moe = top_k * inter;
    const uint32_t tot_work = n_moe + H;
    const uint32_t kw4_h = H >> 4;
    const uint32_t kw4_sh = sh_inter >> 4;
    G_PTR(uint16_t) gu_out = reinterpret_cast<G_PTR(uint16_t)>(st->gu_va);
    G_PTR(uint16_t) sh_out = reinterpret_cast<G_PTR(uint16_t)>(st->sh_out_va);

    for (uint32_t wi = g_wave; wi < tot_work; wi += g_waves) {
        if (wi < n_moe) {
            const uint32_t pair = wi / inter;
            const uint32_t row = wi - pair * inter;
            const uint32_t eid = s_meta.rids[pair];
            const uint64_t exp_base = static_cast<uint64_t>(eid) * (2ull * inter) * H;
            G_CPTR(float) sc_base = reinterpret_cast<G_CPTR(float)>(st->exp_w13_sc_va) + static_cast<uint64_t>(eid) * (2ull * inter);
            const float sc_g = sc_base[row];
            const float sc_u = sc_base[inter + row];
            float acc_g = 0.0f, acc_u = 0.0f;
            if (can_lds) {
                G_CPTR(uint4) wg4 = reinterpret_cast<G_CPTR(uint4)>(st->exp_w13_u8_va + exp_base + static_cast<uint64_t>(row) * H);
                G_CPTR(uint4) wu4 = reinterpret_cast<G_CPTR(uint4)>(st->exp_w13_u8_va + exp_base + static_cast<uint64_t>(inter + row) * H);
                for (uint32_t kw = lane; kw < kw4_h; kw += 32u) {
                    const uint4 xa = s_u.fc.x4[kw * 2u + 0u];
                    const uint4 xb = s_u.fc.x4[kw * 2u + 1u];
                    acc_g = mtp_dot_w8_u4_x2(hix2_load_u4_slc(wg4 + kw), xa, xb, acc_g);
                    acc_u = mtp_dot_w8_u4_x2(hix2_load_u4_slc(wu4 + kw), xa, xb, acc_u);
                }
            } else {
                G_CPTR(uint16_t) xp = reinterpret_cast<G_CPTR(uint16_t)>(st->blk_in_va);
                G_CPTR(uint8_t) wgr = reinterpret_cast<G_CPTR(uint8_t)>(st->exp_w13_u8_va + exp_base + static_cast<uint64_t>(row) * H);
                G_CPTR(uint8_t) wur = reinterpret_cast<G_CPTR(uint8_t)>(st->exp_w13_u8_va + exp_base + static_cast<uint64_t>(inter + row) * H);
                for (uint32_t k = lane; k < H; k += 32u) {
                    const float xv = hix2_h_bits2f(xp[k]);
                    acc_g += xv * static_cast<float>(static_cast<int32_t>(wgr[k]) - 128);
                    acc_u += xv * static_cast<float>(static_cast<int32_t>(wur[k]) - 128);
                }
            }
            hix2_wave_sum2_f32(acc_g, acc_u);
            if (lane == 0u) gu_out[wi] = hix2_f2h_bits(mtp_silu_f32(acc_g * sc_g) * (acc_u * sc_u));
        } else {
            const uint32_t r = wi - n_moe;
            float acc = 0.0f;
            if (can_lds) {
                G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(st->sh_down_u8_va + static_cast<uint64_t>(r) * sh_inter);
                for (uint32_t kw = lane; kw < kw4_sh; kw += 32u) {
                    acc = mtp_dot_w8_u4_x2(
                        hix2_load_u4_slc(w4 + kw),
                        s_u.fc.x4[xv4 + kw * 2u + 0u],
                        s_u.fc.x4[xv4 + kw * 2u + 1u],
                        acc);
                }
            } else {
                G_CPTR(uint16_t) xp = reinterpret_cast<G_CPTR(uint16_t)>(st->sh_gu_va);
                G_CPTR(uint8_t) wr = reinterpret_cast<G_CPTR(uint8_t)>(st->sh_down_u8_va + static_cast<uint64_t>(r) * sh_inter);
                for (uint32_t k = lane; k < sh_inter; k += 32u) {
                    acc += hix2_h_bits2f(xp[k]) * static_cast<float>(static_cast<int32_t>(wr[k]) - 128);
                }
            }
            acc = hix2_wave_sum_f32(acc) * reinterpret_cast<G_CPTR(float)>(st->sh_down_sc_va)[r];
            if (lane == 0u) sh_out[r] = hix2_f2h_bits(acc);
        }
    }
}

__device__ __forceinline__ void mtp_phase_moe_down_combine(
    G_CPTR(Hix2Qwen4MtpMegaState) st,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g_wave = cta * 8u + wave;
    const uint32_t g_waves = mega_ctas * 8u;
    const uint32_t H = st->hidden_size;
    const uint32_t top_k = st->top_k;
    const uint32_t inter = st->inter_local;

    if (tid < top_k) {
        s_meta.rids[tid] = reinterpret_cast<G_CPTR(uint32_t)>(st->rids_va)[tid];
        s_meta.rwts[tid] = reinterpret_cast<G_CPTR(float)>(st->rwts_va)[tid];
    }

    float sg_dot = 0.0f;
    if ((H & 7u) == 0u && (((st->blk_in_va | st->sh_gate_w_va) & 15ull) == 0ull)) {
        G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(st->blk_in_va);
        G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(st->sh_gate_w_va);
        const uint32_t nv4 = H >> 3;
        for (uint32_t i = tid; i < nv4; i += 256u) {
            const uint4 xv = x4[i];
            const uint4 wv = w4[i];
            sg_dot = hix2_dot2_u32(xv.x, wv.x, sg_dot);
            sg_dot = hix2_dot2_u32(xv.y, wv.y, sg_dot);
            sg_dot = hix2_dot2_u32(xv.z, wv.z, sg_dot);
            sg_dot = hix2_dot2_u32(xv.w, wv.w, sg_dot);
        }
    } else {
        G_CPTR(uint16_t) x_p = reinterpret_cast<G_CPTR(uint16_t)>(st->blk_in_va);
        G_CPTR(uint16_t) w_p = reinterpret_cast<G_CPTR(uint16_t)>(st->sh_gate_w_va);
        for (uint32_t i = tid; i < H; i += 256u) sg_dot += hix2_h_bits2f(x_p[i]) * hix2_h_bits2f(w_p[i]);
    }
    const float sg_tot = mtp_block_sum_256(sg_dot, s_meta.red);
    if (tid == 0u) s_meta.sg_val = 1.0f / (1.0f + hw_exp2_f32(-sg_tot * HIX2_LOG2E));

    const uint32_t gu_v4 = (top_k * inter) >> 3;
    const bool use_lds = ((inter & 15u) == 0u) && (gu_v4 <= kMtpMoeGuU4Cap) &&
        (((st->gu_va | st->exp_w2_u8_va) & 15ull) == 0ull);
    if (use_lds) {
        G_CPTR(uint4) g4 = reinterpret_cast<G_CPTR(uint4)>(st->gu_va);
        for (uint32_t i = tid; i < gu_v4; i += 256u) s_u.moe_dn.gu4[i] = g4[i];
    }
    __syncthreads();

    const float sg = s_meta.sg_val;
    G_CPTR(uint16_t) sh_out = reinterpret_cast<G_CPTR(uint16_t)>(st->sh_out_va);
    G_PTR(uint16_t) sub_out = reinterpret_cast<G_PTR(uint16_t)>(st->sub_out_va);
    const uint32_t inter_v4 = inter >> 3;
    const uint32_t kw4_i = inter >> 4;

    for (uint32_t row = g_wave; row < H; row += g_waves) {
        float sum = sg * hix2_h_bits2f(sh_out[row]);
        for (uint32_t k = 0u; k < top_k; ++k) {
            const uint32_t eid = s_meta.rids[k];
            const float sc = reinterpret_cast<G_CPTR(float)>(st->exp_w2_sc_va)[static_cast<uint64_t>(eid) * H + row];
            float acc = 0.0f;
            if (use_lds) {
                G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(
                    st->exp_w2_u8_va + (static_cast<uint64_t>(eid) * H + row) * inter);
                const uint32_t base_v4 = k * inter_v4;
                for (uint32_t kw = lane; kw < kw4_i; kw += 32u) {
                    acc = mtp_dot_w8_u4_x2(
                        hix2_load_u4_slc(w4 + kw),
                        s_u.moe_dn.gu4[base_v4 + kw * 2u + 0u],
                        s_u.moe_dn.gu4[base_v4 + kw * 2u + 1u],
                        acc);
                }
            } else {
                G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(st->gu_va) + static_cast<uint64_t>(k) * inter;
                G_CPTR(uint8_t) w_row = reinterpret_cast<G_CPTR(uint8_t)>(st->exp_w2_u8_va) +
                                        (static_cast<uint64_t>(eid) * H + row) * inter;
                for (uint32_t j = lane; j < inter; j += 32u) {
                    acc += hix2_h_bits2f(x_row[j]) * static_cast<float>(static_cast<int32_t>(w_row[j]) - 128);
                }
            }
            const float r_f16 = hix2_round_f16_f(hix2_wave_sum_f32(acc) * sc);
            sum += s_meta.rwts[k] * r_f16;
        }
        if (lane == 0u) sub_out[row] = hix2_f2h_bits(sum);
    }
}

__device__ __forceinline__ void mtp_phase_q4_lm_part(
    G_CPTR(Hix2Qwen4MtpMegaState) st,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t H = st->hidden_size;
    const uint32_t tiles = H >> 7;
    G_CPTR(uint16_t) x_ptr = reinterpret_cast<G_CPTR(uint16_t)>(st->final_h_va);
    const uint32_t col_off = st->q4_col_off;
    const uint32_t rot_in = st->q4_rot_in;

    float am = 0.0f;
    for (uint32_t t = wave; t < tiles; t += 8u) {
        float regs[4];
        const uint32_t base_c = t * 128u + lane * 4u;
        const uint2 xv = *reinterpret_cast<G_CPTR(uint2)>(x_ptr + base_c);
        hix2_unpack_h2_word(xv.x, regs[0], regs[1]);
        hix2_unpack_h2_word(xv.y, regs[2], regs[3]);
        if (rot_in == 128u) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                regs[i] *= hix2_rademacher_sign(HIX2_SEED_COL, col_off + base_c + static_cast<uint32_t>(i));
            }
            hix2_fwht128_wave32_regs(regs, lane);
        }
        *reinterpret_cast<float4*>(&s_u.lm.s_f[base_c]) = make_float4(regs[0], regs[1], regs[2], regs[3]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(regs[i]));
    }
    am = hix2_wave_max_f32(am);
    if (lane == 0u) s_u.lm.s_am[wave] = am;
    __syncthreads();
    float tok_am = s_u.lm.s_am[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) tok_am = fmaxf(tok_am, s_u.lm.s_am[i]);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
    const float x_sc = tok_am * (1.0f / 127.0f);

    for (uint32_t t = wave; t < tiles; t += 8u) {
        const float4 fv = *reinterpret_cast<const float4*>(&s_u.lm.s_f[t * 128u + lane * 4u]);
        s_u.lm.s_x_u32[t * 32u + lane] = hix2_pack_i8x4_from_f(fv.x, fv.y, fv.z, fv.w, inv);
    }
    __syncthreads();

    constexpr uint32_t cb0 = 0xFBFAF9F8u;
    constexpr uint32_t cb1 = 0xFFFEFDFCu;
    constexpr uint32_t cb2 = 0x03020100u;
    constexpr uint32_t cb3 = 0x07060504u;
    const uint32_t k_u2 = H >> 4;
    const uint32_t n_groups = H >> 7;
    const uint32_t vocab_loc = st->vocab_local;
    G_CPTR(uint2) w_base = reinterpret_cast<G_CPTR(uint2)>(st->lm_q4_w_va);
    G_CPTR(uint16_t) sc_base = reinterpret_cast<G_CPTR(uint16_t)>(st->lm_q4_sc_va);
    const uint32_t global_wave = cta * 8u + wave;
    const uint32_t total_waves = mega_ctas * 8u;
    float best_val = -1.0e30f;
    uint32_t best_idx = 0xFFFFFFFFu;

    auto accum_group = [&](uint32_t w0, uint32_t w1, uint4 xv, float g_sc, float& acc) __attribute__((always_inline)) {
        uint32_t q0, q1, q2, q3;
        hix2_v5_unpack_i4_2(w0, cb0, cb1, cb2, cb3, q0, q1);
        hix2_v5_unpack_i4_2(w1, cb0, cb1, cb2, cb3, q2, q3);
        int32_t d = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xv.x), 0);
        d = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xv.y), d);
        d = sdot4_i8(static_cast<int32_t>(q2), static_cast<int32_t>(xv.z), d);
        d = sdot4_i8(static_cast<int32_t>(q3), static_cast<int32_t>(xv.w), d);
        acc += static_cast<float>(d) * g_sc;
    };
    auto finish_row = [&](uint32_t row, float row_acc) __attribute__((always_inline)) {
        float logit = hix2_wave_sum_f32(row_acc) * x_sc;
        if (isnan(logit)) logit = -1.0e30f;
        if (lane == 0u) {
            if (logit > best_val || (logit == best_val && row < best_idx)) {
                best_val = logit;
                best_idx = row;
            }
        }
    };

    const bool use_u4_w = ((k_u2 & 1u) == 0u) && ((st->lm_q4_w_va & 15ull) == 0ull);
    if (use_u4_w) {
        // Adjacent 16-element weight groups share one 128-element scale and one 16-byte uint4 load.
        // 2x-p unroll issues two 16B nontemporal loads per iteration while keeping VGPRs <= 90.
        const uint32_t n_pairs = k_u2 >> 1;
        G_CPTR(mtp_u32x4) w4_base = reinterpret_cast<G_CPTR(mtp_u32x4)>(w_base);
        #pragma nounroll
        for (uint32_t row = global_wave; row < vocab_loc; row += total_waves) {
            G_CPTR(mtp_u32x4) w4_r = w4_base + static_cast<uint64_t>(row) * n_pairs;
            G_CPTR(uint16_t) sc_r = sc_base + static_cast<uint64_t>(row) * n_groups;
            const uint32_t sc_lane = (lane < n_groups) ? static_cast<uint32_t>(sc_r[lane]) : 0u;
            float row_acc = 0.0f;
            #pragma nounroll
            for (uint32_t p_base = 0u; p_base < n_pairs; p_base += 32u) {
                const uint32_t p0 = p_base + lane;
                // Wave-uniform __shfl BEFORE p0 < n_pairs so tail lanes (16..19 when n_pairs=80) stay active.
                const uint16_t gs_b = static_cast<uint16_t>(__shfl(static_cast<int>(sc_lane), static_cast<int>(p0 >> 2), 32));
                if (p0 < n_pairs) {
                    const mtp_u32x4 wv0 = __builtin_nontemporal_load(w4_r + p0);
                    const uint32_t idx0 = 2u * p0;
                    const float gs = hix2_h_bits2f(gs_b);
                    const uint4 xv0 = *reinterpret_cast<const uint4*>(&s_u.lm.s_x_u32[idx0 * 4u]);
                    accum_group(wv0[0], wv0[1], xv0, gs, row_acc);
                    const uint4 xv1 = *reinterpret_cast<const uint4*>(&s_u.lm.s_x_u32[(idx0 + 1u) * 4u]);
                    accum_group(wv0[2], wv0[3], xv1, gs, row_acc);
                }
            }
            finish_row(row, row_acc);
        }
    } else {
        for (uint32_t row = global_wave; row < vocab_loc; row += total_waves) {
            G_CPTR(uint2) w_row = w_base + static_cast<uint64_t>(row) * k_u2;
            G_CPTR(uint16_t) sc_row = sc_base + static_cast<uint64_t>(row) * n_groups;
            const uint32_t sc_lane = (lane < n_groups) ? static_cast<uint32_t>(sc_row[lane]) : 0u;
            float row_acc = 0.0f;
            #pragma nounroll
            for (uint32_t k_base = 0u; k_base < k_u2; k_base += 64u) {
                const uint32_t idx0 = k_base + lane;
                const uint32_t idx1 = k_base + 32u + lane;
                if (idx1 < k_u2) {
                    const mtp_u32x2 wv0 = __builtin_nontemporal_load(reinterpret_cast<G_CPTR(mtp_u32x2)>(w_row + idx0));
                    const mtp_u32x2 wv1 = __builtin_nontemporal_load(reinterpret_cast<G_CPTR(mtp_u32x2)>(w_row + idx1));
                    {
                        const uint4 xv = *reinterpret_cast<const uint4*>(&s_u.lm.s_x_u32[idx0 * 4u]);
                        uint32_t q0, q1, q2, q3;
                        hix2_v5_unpack_i4_2(wv0[0], cb0, cb1, cb2, cb3, q0, q1);
                        hix2_v5_unpack_i4_2(wv0[1], cb0, cb1, cb2, cb3, q2, q3);
                        int32_t d = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xv.x), 0);
                        d = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xv.y), d);
                        d = sdot4_i8(static_cast<int32_t>(q2), static_cast<int32_t>(xv.z), d);
                        d = sdot4_i8(static_cast<int32_t>(q3), static_cast<int32_t>(xv.w), d);
                        const uint16_t g_bits = static_cast<uint16_t>(__shfl(static_cast<int>(sc_lane), static_cast<int>(idx0 >> 3), 32));
                        row_acc += static_cast<float>(d) * hix2_h_bits2f(g_bits);
                    }
                    {
                        const uint4 xv = *reinterpret_cast<const uint4*>(&s_u.lm.s_x_u32[idx1 * 4u]);
                        uint32_t q0, q1, q2, q3;
                        hix2_v5_unpack_i4_2(wv1[0], cb0, cb1, cb2, cb3, q0, q1);
                        hix2_v5_unpack_i4_2(wv1[1], cb0, cb1, cb2, cb3, q2, q3);
                        int32_t d = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xv.x), 0);
                        d = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xv.y), d);
                        d = sdot4_i8(static_cast<int32_t>(q2), static_cast<int32_t>(xv.z), d);
                        d = sdot4_i8(static_cast<int32_t>(q3), static_cast<int32_t>(xv.w), d);
                        const uint16_t g_bits = static_cast<uint16_t>(__shfl(static_cast<int>(sc_lane), static_cast<int>(idx1 >> 3), 32));
                        row_acc += static_cast<float>(d) * hix2_h_bits2f(g_bits);
                    }
                } else if (idx0 < k_u2) {
                    const mtp_u32x2 wv = __builtin_nontemporal_load(reinterpret_cast<G_CPTR(mtp_u32x2)>(w_row + idx0));
                    const uint4 xv = *reinterpret_cast<const uint4*>(&s_u.lm.s_x_u32[idx0 * 4u]);
                    uint32_t q0, q1, q2, q3;
                    hix2_v5_unpack_i4_2(wv[0], cb0, cb1, cb2, cb3, q0, q1);
                    hix2_v5_unpack_i4_2(wv[1], cb0, cb1, cb2, cb3, q2, q3);
                    int32_t d = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xv.x), 0);
                    d = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xv.y), d);
                    d = sdot4_i8(static_cast<int32_t>(q2), static_cast<int32_t>(xv.z), d);
                    d = sdot4_i8(static_cast<int32_t>(q3), static_cast<int32_t>(xv.w), d);
                    const uint16_t g_bits = static_cast<uint16_t>(__shfl(static_cast<int>(sc_lane), static_cast<int>(idx0 >> 3), 32));
                    row_acc += static_cast<float>(d) * hix2_h_bits2f(g_bits);
                }
            }
            float logit = hix2_wave_sum_f32(row_acc) * x_sc;
            if (isnan(logit)) logit = -1.0e30f;
            if (lane == 0u) {
                if (logit > best_val || (logit == best_val && row < best_idx)) {
                    best_val = logit;
                    best_idx = row;
                }
            }
        }
    }
    if (lane == 0u) {
        s_u.lm.s_val[wave] = best_val;
        s_u.lm.s_idx[wave] = best_idx;
    }
    __syncthreads();
    if (tid == 0u) {
        float c_val = s_u.lm.s_val[0];
        uint32_t c_idx = s_u.lm.s_idx[0];
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (s_u.lm.s_val[w] > c_val || (s_u.lm.s_val[w] == c_val && s_u.lm.s_idx[w] < c_idx)) {
                c_val = s_u.lm.s_val[w];
                c_idx = s_u.lm.s_idx[w];
            }
        }
        reinterpret_cast<G_PTR(float)>(st->q4_part_val_va)[cta] = c_val;
        reinterpret_cast<G_PTR(uint32_t)>(st->q4_part_idx_va)[cta] = c_idx;
    }
}

template <bool IS_TP>
__device__ __forceinline__ void mtp_phase_q4_lm_final(
    G_CPTR(Hix2Qwen4MtpMegaState) st,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t step_idx = s_meta.step_idx;
    const uint32_t n_steps = s_meta.n_steps;

    if (step_idx + 1u == n_steps && (mega_ctas == 1u || cta > 0u)) {
        const uint32_t words = (st->hidden_size * st->hc_count) >> 1;
        const uint32_t c_off = (mega_ctas > 1u) ? (cta - 1u) : 0u;
        const uint32_t c_str = (mega_ctas > 1u) ? (mega_ctas - 1u) : 1u;
        G_CPTR(uint32_t) src_s = reinterpret_cast<G_CPTR(uint32_t)>(st->s_va);
        G_PTR(uint32_t) dst_s = reinterpret_cast<G_PTR(uint32_t)>(s_meta.last_s_slot_va);
        for (uint32_t i = c_off * 256u + tid; i < words; i += c_str * 256u) dst_s[i] = src_s[i];
    }
    if (cta == 0u) {
        G_CPTR(float) pv = reinterpret_cast<G_CPTR(float)>(st->q4_part_val_va);
        G_CPTR(uint32_t) pi = reinterpret_cast<G_CPTR(uint32_t)>(st->q4_part_idx_va);
        float b_v = -1.0e30f;
        uint32_t b_i = 0xFFFFFFFFu;
        if (tid < mega_ctas) {
            b_v = pv[tid];
            b_i = pi[tid];
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(b_v, off, 32);
            const uint32_t oi = __shfl_xor(b_i, off, 32);
            if (ov > b_v || (ov == b_v && oi < b_i)) {
                b_v = ov;
                b_i = oi;
            }
        }
        if (lane == 0u) {
            s_u.lm.s_val[wave] = b_v;
            s_u.lm.s_idx[wave] = b_i;
        }
        __syncthreads();
        if (tid == 0u) {
            float gv = s_u.lm.s_val[0];
            uint32_t gi = s_u.lm.s_idx[0];
            for (uint32_t w = 1u; w < 8u; ++w) {
                if (s_u.lm.s_val[w] > gv || (s_u.lm.s_val[w] == gv && s_u.lm.s_idx[w] < gi)) {
                    gv = s_u.lm.s_val[w];
                    gi = s_u.lm.s_idx[w];
                }
            }
            s_meta.best_v = gv;
            if constexpr (IS_TP) s_meta.best_idx = (gi != 0xFFFFFFFFu) ? (gi + st->vocab_start) : gi;
            else s_meta.win_tok = gi;
        }
        __syncthreads();
        if constexpr (IS_TP) {
            if (st->p2p_state_va != 0ull) {
                (void)hix2_p2p_argmax_m_cta0(
                    reinterpret_cast<G_CPTR(Hix2P2pState)>(st->p2p_state_va),
                    &s_meta.best_v, &s_meta.best_idx, 1u, tid, &s_meta.timed_out, &s_meta.win_tok);
                __syncthreads();
            } else if (tid == 0u) {
                s_meta.win_tok = s_meta.best_idx;
            }
        }
        if (tid == 0u) {
            if (s_meta.advance == 0u) {
                reinterpret_cast<G_PTR(uint32_t)>(st->tok_ids_va)[step_idx + 1u] = s_meta.win_tok;
            }
            if (st->out_tok_host_va != 0ull) {
                reinterpret_cast<G_PTR(uint32_t)>(st->out_tok_host_va)[step_idx] = s_meta.win_tok;
            }
            s_meta.tok_cur = s_meta.win_tok;
        }
    }
}

// `args.pad` selects the kernel mode:
//   0 = chained greedy drafting (inputs: `d0`, hidden in `last_s_slot_va`),
//   1 = post-verify tail advance (inputs: tokens in `args.idx_ring_save_va` as a pinned
//       u32 array and target hidden rows `[n_steps, HCH]` in `st->s_va`; ring save is
//       skipped because the host restored `idx_k_ring` before launch).
template <bool IS_TP>
__device__ __forceinline__ void mtp_draft_mega_body(Hix2Qwen4MtpMegaStepArgs args) {
    if (args.n_steps == 0u) return;
    {
        const uint32_t tid0 = hix2_phase_u32(static_cast<uint32_t>(threadIdx.x));
        const uint32_t cta0 = hix2_uniform_u32<true>(static_cast<uint32_t>(blockIdx.x));
        const uint32_t mega_ctas0 = hix2_uniform_u32<true>(mtp_st(args.state_va)->mega_ctas);
        if (cta0 >= mega_ctas0) return;

        if (tid0 == 0u) {
            s_meta.state_va = args.state_va;
            s_meta.last_s_slot_va = args.last_s_slot_va;
            s_meta.kv_bt_va = args.kv_bt_va;
            s_meta.idx_k_ring_va = args.idx_k_ring_va;
            s_meta.idx_ring_save_va = args.idx_ring_save_va;
            s_meta.idx_k_comp_va = args.idx_k_comp_va;
            s_meta.pos_start = args.pos_start;
            s_meta.n_steps = args.n_steps;
            s_meta.eff_budget = args.eff_budget;
            s_meta.max_sel_blocks = args.max_sel_blocks;
            s_meta.step_idx = 0u;
            s_meta.phase = 0u;
            s_meta.step_gen = hix2_load_u32_glc(reinterpret_cast<G_CPTR(uint32_t)>(mtp_st(args.state_va)->barrier_gen_va));
            if (cta0 == 0u) {
                hix2_store_u32_glc(
                    reinterpret_cast<G_PTR(uint32_t)>(mtp_st(args.state_va)->barrier_ctr_va) + kMtpRouterCtrWord,
                    0u);
            }
            s_meta.timed_out = 0u;
            s_meta.tok_cur = args.d0;
            s_meta.cta = cta0;
            s_meta.mega_ctas = mega_ctas0;
            s_meta.ar_ret_ph = 0u;
            s_meta.advance = args.pad;
        }
    }
    __syncthreads();

#define MTP_PHASE_CTA_TID \
    const uint32_t cta = hix2_uniform_u32<true>(s_meta.cta); \
    const uint32_t mega_ctas = hix2_uniform_u32<true>(s_meta.mega_ctas); \
    const uint32_t tid = hix2_phase_u32(static_cast<uint32_t>(threadIdx.x))

    while (true) {
        const uint32_t ph = hix2_uniform_u32<false>(s_meta.phase);
        if (ph >= 99u) break;
        const uint64_t state_va = hix2_uniform_u64<true>(s_meta.state_va);
        G_CPTR(Hix2Qwen4MtpMegaState) st = mtp_st(state_va);
        uint32_t next_ph = ph + 1u;
        bool need_grid_sync = true;
        bool inv_smem = false;

        switch (ph) {
        case 0u: {
            MTP_PHASE_CTA_TID;
            mtp_phase_embed_and_hid_norm(st, cta, mega_ctas, tid);
            break;
        }
        case 1u: {
            MTP_PHASE_CTA_TID;
            mtp_phase_fc_fuse(st, cta, mega_ctas, tid);
            break;
        }
        case 2u: {
            MTP_PHASE_CTA_TID;
            mtp_phase_hc_norm_only(st, st->attn_hc_norm_va, cta, mega_ctas, tid);
            break;
        }
        case 3u:
        case 13u:
        case 19u: {
            MTP_PHASE_CTA_TID;
            const uint64_t down_va = (ph == 3u) ? st->attn_hc_down_va : ((ph == 13u) ? st->mlp_hc_down_va : st->final_hc_down_va);
            const uint64_t inj_va = (ph == 3u) ? st->attn_hc_inj_va : ((ph == 13u) ? st->mlp_hc_inj_va : 0ull);
            mtp_phase_hc_down(st, down_va, inj_va, cta, mega_ctas, tid);
            break;
        }
        case 4u:
        case 14u:
        case 20u: {
            MTP_PHASE_CTA_TID;
            const uint64_t up_va = (ph == 4u) ? st->attn_hc_up_va : ((ph == 14u) ? st->mlp_hc_up_va : st->final_hc_up_va);
            const uint64_t out_va = (ph == 20u) ? st->final_h_va : st->blk_in_va;
            mtp_phase_hc_up(st, up_va, out_va, cta, mega_ctas, tid);
            break;
        }
        case 5u: {
            MTP_PHASE_CTA_TID;
            mtp_phase_qkv_idx_proj(st, cta, mega_ctas, tid);
            break;
        }
        case 6u: {
            MTP_PHASE_CTA_TID;
            mtp_phase_qsa_prep(st, cta, mega_ctas, tid);
            break;
        }
        case 7u: {
            MTP_PHASE_CTA_TID;
            mtp_phase_qsa_ring_and_score(st, cta, mega_ctas, tid);
            const uint32_t step_cur = hix2_uniform_u32<false>(s_meta.step_idx);
            const uint32_t n_steps = hix2_uniform_u32<false>(s_meta.n_steps);
            const uint32_t advance = hix2_uniform_u32<false>(s_meta.advance);
            if (advance != 0u && step_cur + 1u < n_steps) {
                // No cross-CTA reads between here and phase 6 of the next token; the
                // next phase-0 grid sync flushes the cta0 ring write before any read.
                __syncthreads();
                if (cta == 0u && tid == 0u) {
                    const uint32_t next_step = s_meta.step_idx + 1u;
                    s_meta.tok_cur = reinterpret_cast<G_CPTR(uint32_t)>(s_meta.idx_ring_save_va)[next_step];
                }
                if (tid == 0u) s_meta.step_idx += 1u;
                next_ph = 0u;
                need_grid_sync = false;
            } else if ((s_meta.pos_start + step_cur + 1u) <= s_meta.eff_budget) {
                next_ph = 9u;
                need_grid_sync = false;
            }
            break;
        }
        case 8u: {
            MTP_PHASE_CTA_TID;
            mtp_phase_qsa_topk_select(st, cta, tid);
            inv_smem = true;
            break;
        }
        case 9u: {
            MTP_PHASE_CTA_TID;
            mtp_phase_qsa_attn_map(st, cta, mega_ctas, tid);
            if (s_meta.qsa_did_split == 0u) next_ph = 11u;
            break;
        }
        case 10u: {
            MTP_PHASE_CTA_TID;
            mtp_phase_qsa_attn_reduce(st, cta, mega_ctas, tid);
            break;
        }
        case 11u: {
            MTP_PHASE_CTA_TID;
            const uint32_t wave = tid >> 5;
            const uint32_t lane = tid & 31u;
            mtp_dense_w8_stage_and_gemv(
                st->qsa_attn_out_va, st->num_q_heads * st->head_dim,
                st->o_u8_va, st->o_sc_va, st->sub_out_va, st->hidden_size,
                cta * 8u + wave, mega_ctas * 8u, tid, lane);
            if constexpr (IS_TP) {
                if (tid == 0u) s_meta.ar_ret_ph = 12u;
                next_ph = 23u;
            }
            break;
        }
        case 12u:
        case 18u: {
            MTP_PHASE_CTA_TID;
            const uint64_t norm_va = (ph == 12u) ? st->mlp_hc_norm_va : st->final_hc_norm_va;
            mtp_phase_hc_combine_norm(st, norm_va, cta, mega_ctas, tid);
            break;
        }
        case 15u: {
            MTP_PHASE_CTA_TID;
            mtp_phase_router_and_sh_gu(st, cta, mega_ctas, tid);
            break;
        }
        case 16u: {
            MTP_PHASE_CTA_TID;
            mtp_phase_moe_gu_and_sh_down(st, cta, mega_ctas, tid);
            break;
        }
        case 17u: {
            MTP_PHASE_CTA_TID;
            mtp_phase_moe_down_combine(st, cta, mega_ctas, tid);
            if constexpr (IS_TP) {
                if (tid == 0u) s_meta.ar_ret_ph = 18u;
                next_ph = 23u;
            }
            break;
        }
        case 21u: {
            MTP_PHASE_CTA_TID;
            mtp_phase_q4_lm_part(st, cta, mega_ctas, tid);
            break;
        }
        case 22u: {
            MTP_PHASE_CTA_TID;
            mtp_phase_q4_lm_final<IS_TP>(st, cta, mega_ctas, tid);
            const uint32_t step_cur = hix2_uniform_u32<false>(s_meta.step_idx);
            const uint32_t n_steps = hix2_uniform_u32<false>(s_meta.n_steps);
            if (step_cur + 1u < n_steps) {
                if (mtp_grid_sync<true, true, !IS_TP>(state_va)) return;
                if (cta != 0u && tid == 0u) {
                    s_meta.tok_cur = reinterpret_cast<G_CPTR(uint32_t)>(st->tok_ids_va)[step_cur + 1u];
                }
                if (tid == 0u) s_meta.step_idx = step_cur + 1u;
                next_ph = 0u;
                need_grid_sync = false;
            } else {
                next_ph = 99u;
                need_grid_sync = false;
            }
            break;
        }
        case 23u: {
            if constexpr (IS_TP) {
                const uint32_t mega_ctas = hix2_uniform_u32<true>(s_meta.mega_ctas);
                if (mega_p2p_allreduce_sub_out_ex<true>(
                        st->p2p_state_va,
                        reinterpret_cast<G_PTR(uint32_t)>(hix2_uniform_u64<false>(st->barrier_ctr_va)),
                        reinterpret_cast<G_PTR(uint32_t)>(hix2_uniform_u64<false>(st->barrier_gen_va)),
                        mega_ctas, &s_meta.step_gen, st->sub_out_va, st->hidden_size)) {
                    return;
                }
                next_ph = hix2_uniform_u32<false>(s_meta.ar_ret_ph);
                need_grid_sync = false;
            }
            break;
        }
        default:
            break;
        }

        if (need_grid_sync) {
            if (inv_smem) {
                if (mtp_grid_sync<true, true, !IS_TP>(state_va)) return;
            } else {
                if (mtp_grid_sync<true, false, !IS_TP>(state_va)) return;
            }
        }

        const uint32_t tid_end = hix2_phase_u32(static_cast<uint32_t>(threadIdx.x));
        if (tid_end == 0u) s_meta.phase = next_ph;
        __syncthreads();
        if (next_ph >= 99u) {
            asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
            break;
        }
    }
#undef MTP_PHASE_CTA_TID
}

}  // namespace

extern "C" __global__ __launch_bounds__(256)
__attribute__((amdgpu_waves_per_eu(8, 16)))
void hix2_qwen4_mtp_draft_mega(Hix2Qwen4MtpMegaStepArgs args) {
    mtp_draft_mega_body<false>(args);
}

extern "C" __global__ __launch_bounds__(256)
__attribute__((amdgpu_waves_per_eu(8, 16)))
void hix2_qwen4_mtp_draft_mega_tp(Hix2Qwen4MtpMegaStepArgs args) {
    mtp_draft_mega_body<true>(args);
}
