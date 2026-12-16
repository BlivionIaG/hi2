// Qwen4 dedicated high-VGPR MoE verification monokernel for M = 1..HIX2_QWEN4_VERIFY_MAX_M.
// Runs phases M2 (routed + shared gate/up) -> M3+M4 (SwiGLU + FWHT-128 + INT8 quant)
// -> M5 (routed + shared down) -> M6+M7 (unrot + combine + P2P AR + HC combine/norm)
// with up to 192 VGPRs so batched HI2 v6/v6.1 decoding runs Hix2V6Pre20_18 unrolled
// with register accumulators, shared-LDS input staging, and zero VGPR spills.

#define HIX2_V6_GENERIC_LANE_NOUNROLL 1
#include "hix2_qwen4_verify_helpers.h"
#include "hix2_qwen4_phase_hc.h"

namespace {

static constexpr uint32_t kMoeMaxM = HIX2_QWEN4_VERIFY_MAX_M;
static constexpr uint32_t kMoeMaxUniq = HIX2_QWEN4_VERIFY_MAX_UNIQ_EXPERTS;
static constexpr uint32_t kMoeMaxPairs = kMoeMaxM * 16u;
static constexpr uint32_t kMoeChunkCap = 160u;

struct MoeVerifyMeta {
    uint64_t state_va;
    uint64_t next_norm_va;
    uint32_t layer_idx;
    uint32_t m_tokens;
    uint32_t flags;
    uint32_t cta;
    uint32_t phase;
    uint32_t gemv_pass;
    uint32_t p_ostride;
    uint32_t p_pass_flags;
    uint64_t p_desc_va;
    uint64_t p_xi8_va;
    uint64_t p_xsc_va;
    uint64_t p_out_va;
    uint64_t p_ooff;
    uint32_t p_sub_cta;
    uint32_t p_sub_n_ctas;
    uint32_t router_ids[kMoeMaxPairs];
    float router_wts[kMoeMaxPairs];
    uint32_t uniq_eids[kMoeMaxUniq];
    uint32_t uniq_masks[kMoeMaxUniq];
    uint16_t uniq_pairs[kMoeMaxUniq * kMoeMaxM];
    uint8_t ep_pids[kMoeMaxPairs];
    uint8_t pid_to_ep[kMoeMaxPairs];
    uint8_t tok_ep_cnt[kMoeMaxM];
    uint8_t tok_ep_k[kMoeMaxM][16];
    uint32_t ep_cnt;
    uint32_t n_uniq;
    uint32_t step_gen;
};

__shared__ MoeVerifyMeta s_meta;

__shared__ union {
    struct {
        alignas(16) uint32_t x_u32[kMoeMaxM][kMoeChunkCap * 4u];
        uint32_t xrows[kMoeMaxM];
        uint32_t orows[kMoeMaxM];
    } gemv;
    struct {
        union {
            float lds_fwht[8 * 128];
            alignas(16) float lds_tiles[4096];
        };
        float s_am[8];
    } fwht;
    struct {
        alignas(16) uint4 s_x4[1536];
        float lds_red[64];
        float s_alpha[kMoeMaxM];
    } hc;
} s_moe;

__device__ __forceinline__ uint32_t moe_resolve_x_row(
    bool is_grouped,
    bool is_m2,
    bool pair_q,
    uint32_t tok,
    uint32_t pid) {
    if (!is_grouped) return tok;
    return (!is_m2 || pair_q) ? pid : tok;
}

template <bool USE_SLC>
__device__ __forceinline__ void moe_decode_pair_20_18(
    const Hix2V6Pre20_18& pre,
    uint32_t lane,
    bool is20_a, bool is20_b,
    uint32_t wa_a, uint32_t wb_a, uint32_t fr_a,
    uint32_t wa_b, uint32_t wb_b, uint32_t fr_b,
    uint32_t& qa0, uint32_t& qa1, uint32_t& qb0, uint32_t& qb1) {
    (void)USE_SLC;
    const bool h_lane = (lane & 1u) != 0u;
    const uint32_t k0 = h_lane ? 0xBE79B1u : 0x9C08B7u;
    const uint32_t k1 = h_lane ? 0x93FDEDu : 0x21C301u;
    auto decode_tile_luts = [&](bool is20, uint32_t wa, uint32_t wb, uint32_t fr,
                                uint32_t& q0, uint32_t& q1) __attribute__((always_inline)) {
        const uint32_t vz = hix2_v6_vz_from_v(wa);
        if (is20) {
            const uint32_t l1 = kHix2V6Cid20Lut[1] ^ vz;
            const uint32_t l3 = kHix2V6Cid20Lut[3] ^ vz;
            const uint32_t l5 = kHix2V6Cid20Lut[5] ^ vz;
            const uint32_t l7 = kHix2V6Cid20Lut[7] ^ vz;
            pre.decode_from_shfl_luts(true, wa, wb, fr, k0, k1, l1, l3, l5, l7, 0u, 0u, q0, q1);
        } else {
            const uint32_t a1 = kHix2V6Cid18Lut[1] ^ vz;
            const uint32_t b1 = kHix2V6Cid18Lut[3] ^ vz;
            pre.decode_from_shfl_luts(false, wa, wb, fr, k0, k1, 0u, 0u, 0u, 0u, a1, b1, q0, q1);
        }
    };
    decode_tile_luts(is20_a, wa_a, wb_a, fr_a, qa0, qa1);
    decode_tile_luts(is20_b, wa_b, wb_b, fr_b, qb0, qb1);
}

// Grouped / dense HI2 v6/v6.1 non-SoA GEMV engine with CTA-cached LDS input staging.
// When `is_grouped == true`, processes `[0 .. s_meta.n_uniq)` experts from `desc_base_va`.
// When `is_grouped == false`, treats `desc_base_va` as a single dense desc over `m_tokens`.
__device__ __forceinline__ void moe_verify_non_soa_gemv(
    uint32_t m_tokens,
    uint32_t cta,
    uint32_t n_ctas,
    uint32_t tid,
    uint32_t wave,
    uint32_t lane) {
    const uint32_t pflags = hix2_uniform_u32<true>(s_meta.p_pass_flags);
    const bool is_grouped = (pflags & 1u) != 0u;
    const bool is_m2 = (pflags & 2u) != 0u;
    const bool pair_q = (pflags & 4u) != 0u;
    const uint32_t n_u = is_grouped ? hix2_uniform_u32<false>(s_meta.n_uniq) : 1u;
    if (n_u == 0u) return;

    uint32_t r_total = 0u, k_cols = 0u, n_rt = 0u, n_kt = 0u;
    {
        G_CPTR(Hix2Hi2V6Desc) desc0 = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(hix2_uniform_u64<true>(s_meta.p_desc_va));
        r_total = hix2_uniform_u32<false>(desc0->r_total);
        k_cols = hix2_uniform_u32<false>(desc0->k_cols);
        n_rt = hix2_uniform_u32<false>((r_total + 15u) >> 4);
        n_kt = hix2_uniform_u32<false>(k_cols >> 4);
    }
    if (n_rt == 0u || n_kt == 0u) return;

    const bool single_chunk = (n_kt <= kMoeChunkCap);
    const uint32_t ep_cnt_u = hix2_uniform_u32<false>(s_meta.ep_cnt);
    const bool stage_all_ep = is_grouped && (!is_m2 || pair_q) && single_chunk &&
        (ep_cnt_u > 0u) && (ep_cnt_u <= 32u) &&
        (ep_cnt_u * n_kt <= kMoeMaxM * kMoeChunkCap);
    const bool stage_all = single_chunk && (!is_grouped || (is_m2 && !pair_q));
    const bool stage_all_any = stage_all || stage_all_ep;
    uint32_t x_row_u32 = stage_all_any ? (n_kt * 4u) : (kMoeChunkCap * 4u);
    asm volatile("" : "+v"(x_row_u32));
    uint32_t* const x_lds_base = &s_moe.gemv.x_u32[0][0];

    if (stage_all_any) {
        G_CPTR(int8_t) x_i8_base = reinterpret_cast<G_CPTR(int8_t)>(hix2_uniform_u64<true>(s_meta.p_xi8_va));
        const uint32_t n_stage_rows = stage_all ? m_tokens : ep_cnt_u;
        const uint32_t tot_x = n_stage_rows * n_kt;
        for (uint32_t idx = tid; idx < tot_x; idx += kQwen4MegaThreads) {
            const uint32_t row = idx / n_kt;
            const uint32_t t_loc = idx - row * n_kt;
            const uint32_t src_row = stage_all ? row : static_cast<uint32_t>(s_meta.ep_pids[row]);
            const uint4 xv = *reinterpret_cast<G_CPTR(uint4)>(
                x_i8_base + static_cast<uint64_t>(src_row) * k_cols + static_cast<uint64_t>(t_loc) * 16ull);
            *reinterpret_cast<uint4*>(&x_lds_base[row * x_row_u32 + t_loc * 4u]) = xv;
        }
        __syncthreads();
    }

    const uint32_t steps_per_exp = hix2_uniform_u32<false>((n_rt + 7u) >> 3);
    const uint32_t div_val = stage_all_any ? n_rt : steps_per_exp;
    uint32_t g_beg = 0u, g_end = 0u, g_step = 1u;
    if (stage_all_any) {
        g_beg = cta * 8u + wave;
        g_end = hix2_uniform_u32<false>(n_u * n_rt);
        g_step = hix2_uniform_u32<false>(n_ctas * 8u);
    } else {
        const uint32_t tot_steps = hix2_uniform_u32<false>(n_u * steps_per_exp);
        const uint32_t base_cnt = tot_steps / n_ctas;
        const uint32_t rem = tot_steps - base_cnt * n_ctas;
        g_beg = (cta < rem)
            ? (cta * (base_cnt + 1u))
            : (rem * (base_cnt + 1u) + (cta - rem) * base_cnt);
        g_end = g_beg + ((cta < rem) ? (base_cnt + 1u) : base_cnt);
        if (g_beg >= g_end) return;
    }

    Hix2V6Pre20_18 pre;
    pre.init(lane);
    const uint32_t lane26 = (lane < 26u) ? lane : 0u;
    const uint32_t lane30 = (lane < 30u) ? lane : 0u;
    uint32_t cached_u = 0xFFFFFFFFu;

    for (uint32_t g = g_beg; g < g_end; g += g_step) {
        const uint32_t u = hix2_uniform_u32<false>(g / div_val);
        const uint32_t rem_g = g - u * div_val;
        const uint32_t rt = stage_all_any ? hix2_uniform_u32<false>(rem_g) : (rem_g * 8u + wave);
        const bool active_rt = (rt < n_rt);

        uint32_t eid = 0u;
        uint32_t m_act = m_tokens;
        uint32_t tok_pack = 0u;
        uint32_t slot_pack = 0u;
        if (stage_all_any) {
            if (is_grouped) {
                eid = hix2_uniform_u32<false>(s_meta.uniq_eids[u]);
                uint32_t m_rem = hix2_uniform_u32<false>(s_meta.uniq_masks[u]);
                uint32_t cnt = 0u;
                while (m_rem != 0u && cnt < kMoeMaxM) {
                    const uint32_t tk = static_cast<uint32_t>(__ffs(static_cast<int>(m_rem)) - 1);
                    m_rem &= (m_rem - 1u);
                    tok_pack |= (tk << (cnt * 4u));
                    const uint32_t lds_slot = stage_all_ep
                        ? static_cast<uint32_t>(s_meta.pid_to_ep[s_meta.uniq_pairs[u * kMoeMaxM + tk]])
                        : tk;
                    slot_pack |= (lds_slot << (cnt * 5u));
                    ++cnt;
                }
                m_act = cnt;
            } else {
                tok_pack = 0x543210u;
                slot_pack = 0u | (1u << 5) | (2u << 10) | (3u << 15) | (4u << 20) | (5u << 25);
            }
        } else {
            if (is_grouped) {
                eid = hix2_uniform_u32<false>(s_meta.uniq_eids[u]);
                m_act = static_cast<uint32_t>(__popc(hix2_uniform_u32<false>(s_meta.uniq_masks[u])));
                if (m_act > kMoeMaxM) m_act = kMoeMaxM;
            }
            if (!single_chunk || cached_u != u) {
                if (cached_u != 0xFFFFFFFFu) __syncthreads();
                if (is_grouped) {
                    if (tid == 0u) {
                        uint32_t cnt = 0u;
                        uint32_t m_rem = s_meta.uniq_masks[u];
                        while (m_rem != 0u && cnt < kMoeMaxM) {
                            const uint32_t tk = static_cast<uint32_t>(__ffs(static_cast<int>(m_rem)) - 1);
                            m_rem &= (m_rem - 1u);
                            const uint32_t pid = static_cast<uint32_t>(s_meta.uniq_pairs[u * kMoeMaxM + tk]);
                            s_moe.gemv.xrows[cnt] = moe_resolve_x_row(true, is_m2, pair_q, tk, pid);
                            s_moe.gemv.orows[cnt] = pid;
                            ++cnt;
                        }
                    }
                } else {
                    if (tid < m_tokens) {
                        s_moe.gemv.xrows[tid] = tid;
                        s_moe.gemv.orows[tid] = tid;
                    }
                }
                if (single_chunk) __syncthreads();
            }
        }
        if (m_act == 0u) continue;

        G_CPTR(Hix2Hi2V6Desc) desc = is_grouped
            ? reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(qdesc_at<true>(hix2_uniform_u64<true>(s_meta.p_desc_va), eid))
            : reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(hix2_uniform_u64<true>(s_meta.p_desc_va));
        const bool has_cb3 = (hix2_uniform_u32<false>(desc->flags) & HIX2_HI2V6_FLAG_HAS_CB3) != 0u;
        const uint32_t blk_k_s = hix2_uniform_u32<false>(desc->blk_k);
        const bool has_bs = (desc->blk_scale_va != 0ull && blk_k_s >= HIX2_HI2V6_TILE_W);
        const bool blk_per_kt = has_bs && (blk_k_s != k_cols);
        const int tiles_per_blk = blk_per_kt ? static_cast<int>(blk_k_s >> 4) : 0;
        const int n_blk_k = (blk_per_kt && tiles_per_blk > 0)
            ? ((static_cast<int>(n_kt) + tiles_per_blk - 1) / tiles_per_blk)
            : 0;
        G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);

        float f_acc[kMoeMaxM];
        #pragma unroll
        for (int m = 0; m < static_cast<int>(kMoeMaxM); ++m) f_acc[m] = 0.0f;

        for (uint32_t kt_chunk = 0u; kt_chunk < n_kt; kt_chunk += kMoeChunkCap) {
            const uint32_t rem_chunk = n_kt - kt_chunk;
            const uint32_t chunk_tiles = (rem_chunk < kMoeChunkCap) ? rem_chunk : kMoeChunkCap;

            if (!stage_all_any && (!single_chunk || cached_u != u)) {
                if (!single_chunk && kt_chunk > 0u) __syncthreads();
                G_CPTR(int8_t) x_i8_base = reinterpret_cast<G_CPTR(int8_t)>(hix2_uniform_u64<true>(s_meta.p_xi8_va));
                const uint32_t tot_x = m_act * chunk_tiles;
                for (uint32_t idx = tid; idx < tot_x; idx += kQwen4MegaThreads) {
                    const uint32_t tok = idx / chunk_tiles;
                    const uint32_t t_loc = idx - tok * chunk_tiles;
                    const uint4 xv = *reinterpret_cast<G_CPTR(uint4)>(
                        x_i8_base + static_cast<uint64_t>(s_moe.gemv.xrows[tok]) * k_cols +
                        static_cast<uint64_t>(kt_chunk + t_loc) * 16ull);
                    *reinterpret_cast<uint4*>(&s_moe.gemv.x_u32[tok][t_loc * 4u]) = xv;
                }
                __syncthreads();
                cached_u = u;
            }

            if (active_rt) {
                for (uint32_t sub_k = 0u; sub_k < chunk_tiles; sub_k += 32u) {
                    const int w_kt = static_cast<int>(kt_chunk + sub_k);
                    const uint32_t rem_sub = chunk_tiles - sub_k;
                    const int w_cnt = static_cast<int>((rem_sub < 32u) ? rem_sub : 32u);

                    uint32_t toff_lane = 0u;
                    uint32_t tcid_lane = 0u;
                    if (static_cast<int>(lane) < w_cnt) {
                        const int tid_tile = static_cast<int>(rt) * static_cast<int>(n_kt) + w_kt + static_cast<int>(lane);
                        toff_lane = reinterpret_cast<G_CPTR(uint32_t)>(desc->tile_off_va)[tid_tile];
                        tcid_lane = static_cast<uint32_t>(reinterpret_cast<G_CPTR(uint8_t)>(desc->tile_cid_va)[tid_tile]);
                    }

                    const uint32_t fast_mask = hix2_readfirst_u32(__ballot(tcid_lane == 20u || (tcid_lane == 18u && !has_cb3)));
                    const uint32_t is20_mask = hix2_readfirst_u32(__ballot(tcid_lane == 20u));
                    const uint32_t x_w_base = sub_k * 4u + (lane & 1u) * 2u;
                    const uint32_t w_mask = (w_cnt >= 32) ? 0xFFFFFFFFu : ((1u << w_cnt) - 1u);
                    const bool seg2_aligned = ((w_kt & 1) == 0) && ((w_cnt & 1) == 0) &&
                        (!blk_per_kt || ((tiles_per_blk & 1) == 0));
                    const bool all_fast = seg2_aligned && ((fast_mask & w_mask) == w_mask);
                    uint32_t slot_pack_v = slot_pack;
                    uint32_t tok_pack_v = tok_pack;
                    asm volatile("" : "+v"(slot_pack_v), "+v"(tok_pack_v));
                    (void)tok_pack_v;

                    auto dot_tile_lds = [&](uint32_t x_off, uint32_t q0, uint32_t q1, int32_t (&ia)[kMoeMaxM]) __attribute__((always_inline)) {
                        auto run_m = [&](int m_i) __attribute__((always_inline)) {
                            const uint32_t lds_slot = stage_all_any
                                ? ((slot_pack_v >> (m_i * 5)) & 0x1Fu)
                                : static_cast<uint32_t>(m_i);
                            const uint2 xv = *reinterpret_cast<const uint2*>(&x_lds_base[lds_slot * x_row_u32 + x_off]);
                            ia[m_i] = hix2_v6_sdot4(q0, xv.x, ia[m_i]);
                            ia[m_i] = hix2_v6_sdot4(q1, xv.y, ia[m_i]);
                        };
                        run_m(0);
                        if (m_act >= 2u) run_m(1);
                        if (m_act >= 3u) run_m(2);
                        if (m_act >= 4u) run_m(3);
                        if (m_act >= 5u) run_m(4);
                        if (m_act >= 6u) run_m(5);
                    };

                    auto load_b2_20_18 = [&](int kb_s, uint32_t& o0, uint32_t& o1) __attribute__((always_inline)) {
                        uint32_t b_t0 = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute((kb_s + 0) << 2, static_cast<int>(toff_lane)));
                        uint32_t b_t1 = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute((kb_s + 1) << 2, static_cast<int>(toff_lane)));
                        asm volatile("" : "+v"(b_t0), "+v"(b_t1));
                        const size_t to0 = static_cast<size_t>(hix2_readfirst_u32(b_t0));
                        const size_t to1 = static_cast<size_t>(hix2_readfirst_u32(b_t1));
                        const uint32_t idx0 = (((is20_mask >> kb_s) & 1u) != 0u) ? lane26 : lane30;
                        const uint32_t idx1 = (((is20_mask >> (kb_s + 1)) & 1u) != 0u) ? lane26 : lane30;
                        o0 = (codes + to0)[idx0];
                        o1 = (codes + to1)[idx1];
                    };

                    uint32_t pw0 = 0u, pw1 = 0u;
                    if (all_fast) load_b2_20_18(0, pw0, pw1);

                    int pos = 0;
                    #pragma nounroll
                    while (pos < w_cnt) {
                        int seg_end = w_cnt;
                        int blk_idx = 0;
                        if (blk_per_kt) {
                            blk_idx = hix2_v6_div_blk(w_kt + pos, tiles_per_blk);
                            const int blk_lim = (blk_idx + 1) * tiles_per_blk - w_kt;
                            if (blk_lim < seg_end) seg_end = blk_lim;
                        }
                        uint16_t bs_bits = 0u;
                        if (blk_per_kt && ((lane & 1u) == 0u)) {
                            const uint32_t r = lane >> 1;
                            bs_bits = reinterpret_cast<G_CPTR(uint16_t)>(desc->blk_scale_va)[(static_cast<size_t>(rt) * 16 + r) * n_blk_k + blk_idx];
                        }

                        int32_t i_acc[kMoeMaxM];
                        #pragma unroll
                        for (int m = 0; m < static_cast<int>(kMoeMaxM); ++m) i_acc[m] = 0;

                        if (all_fast) {
                            #pragma nounroll
                            for (int kb = pos; kb < seg_end; kb += 2) {
                                const bool is20_0 = ((is20_mask >> kb) & 1u) != 0u;
                                const bool is20_1 = ((is20_mask >> (kb + 1)) & 1u) != 0u;
                                uint32_t wa0, wb0, fr0, wa1, wb1, fr1;
                                pre.shfl_pair(is20_0, pw0, is20_1, pw1, wa0, wb0, fr0, wa1, wb1, fr1);
                                uint32_t q00, q01, q10, q11;
                                moe_decode_pair_20_18<false>(pre, lane, is20_0, is20_1, wa0, wb0, fr0, wa1, wb1, fr1, q00, q01, q10, q11);
                                if (kb + 2 < w_cnt) {
                                    load_b2_20_18(kb + 2, pw0, pw1);
                                }
                                uint32_t x_off0 = x_w_base + static_cast<uint32_t>(kb) * 4u;
                                asm volatile("" : "+v"(x_off0), "+v"(q00), "+v"(q01), "+v"(q10), "+v"(q11));
                                dot_tile_lds(x_off0, q00, q01, i_acc);
                                uint32_t x_off1 = x_off0 + 4u;
                                asm volatile("" : "+v"(x_off1), "+v"(i_acc[0]));
                                dot_tile_lds(x_off1, q10, q11, i_acc);
                            }
                        } else {
                            #pragma nounroll
                            for (int kb = pos; kb < seg_end; ++kb) {
                                const uint32_t toff = hix2_readfirst_u32(hix2_v6_shfl_u32(toff_lane, static_cast<uint32_t>(kb)));
                                const int cid_t = static_cast<int>(hix2_readfirst_u32(hix2_v6_shfl_u32(tcid_lane, static_cast<uint32_t>(kb))));
                                uint32_t q0 = 0u, q1 = 0u;
                                hix2_v6_decode_tile_coop_w32_fn<false>(
                                    [&]() __attribute__((always_inline)) { return desc; },
                                    has_cb3, codes + toff, cid_t, lane, q0, q1);
                                const uint32_t x_off = x_w_base + static_cast<uint32_t>(kb) * 4u;
                                dot_tile_lds(x_off, q0, q1, i_acc);
                            }
                        }

                        #pragma unroll
                        for (int m = 0; m < static_cast<int>(kMoeMaxM); ++m) {
                            if (m < static_cast<int>(m_act)) {
                                i_acc[m] += hix2_shfl_xor_i32<1>(i_acc[m]);
                            }
                        }
                        if ((lane & 1u) == 0u) {
                            const float bs = blk_per_kt ? hix2_h_bits2f(bs_bits) : 1.0f;
                            #pragma unroll
                            for (int m = 0; m < static_cast<int>(kMoeMaxM); ++m) {
                                if (m < static_cast<int>(m_act)) {
                                    f_acc[m] += static_cast<float>(i_acc[m]) * bs;
                                }
                            }
                        }
                        pos = seg_end;
                    }
                }
            }
        } // end kt_chunk

        if (active_rt && ((lane & 1u) == 0u)) {
            const uint32_t row = rt * 16u + (lane >> 1);
            if (row < r_total) {
                const bool apply_rs = ((desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u) || (desc->rot_out <= 1u);
                const float rs = apply_rs ? reinterpret_cast<G_CPTR(float)>(desc->row_scale_va)[row] : 1.0f;
                const bool single_blk = has_bs && !blk_per_kt;
                const float bs = single_blk ? hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(desc->blk_scale_va)[row]) : 1.0f;
                const float sc_rb = rs * bs;
                G_CPTR(float) x_sc_ptr = reinterpret_cast<G_CPTR(float)>(hix2_uniform_u64<true>(s_meta.p_xsc_va));
                const uint64_t out_va = hix2_uniform_u64<true>(s_meta.p_out_va);
                const uint64_t out_off = hix2_uniform_u64<true>(s_meta.p_ooff);
                const uint32_t out_stride = hix2_uniform_u32<true>(s_meta.p_ostride);
                #pragma unroll
                for (int m = 0; m < static_cast<int>(kMoeMaxM); ++m) {
                    if (m < static_cast<int>(m_act)) {
                        const uint32_t tk = stage_all_any ? ((tok_pack >> (m * 4)) & 0xFu) : 0u;
                        const uint32_t pid_tk = is_grouped
                            ? static_cast<uint32_t>(s_meta.uniq_pairs[u * kMoeMaxM + tk])
                            : tk;
                        const uint32_t xrow = stage_all_ep ? pid_tk : (stage_all ? tk : s_moe.gemv.xrows[m]);
                        const uint32_t orow = stage_all_any ? pid_tk : s_moe.gemv.orows[m];
                        const float prod = f_acc[m] * (sc_rb * x_sc_ptr[xrow]);
                        const uint64_t dst = static_cast<uint64_t>(orow) * out_stride + out_off + row;
                        reinterpret_cast<G_PTR(uint16_t)>(out_va)[dst] = hix2_f2h_bits(prod);
                    }
                }
            }
        }
    }
}

__device__ __forceinline__ void moe_verify_plain8_dense(
    uint64_t desc0_va,
    uint64_t desc1_va,
    uint64_t xi8_0_va,
    uint64_t xsc_0_va,
    uint64_t xi8_1_va,
    uint64_t xsc_1_va,
    uint64_t out_va,
    uint64_t out1_off,
    uint32_t out_stride,
    uint32_t m_tokens,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t wave,
    uint32_t lane) {
    const uint32_t u0 = qdesc_work_groups<true>(desc0_va);
    const uint32_t u1 = (desc1_va != 0ull) ? qdesc_work_groups<true>(desc1_va) : 0u;
    const uint32_t tot_rt = u0 + u1;
    const uint32_t tot_waves = mega_ctas * static_cast<uint32_t>(kQwen4MegaWaves);
    const uint32_t g_wave = cta * static_cast<uint32_t>(kQwen4MegaWaves) + wave;
    const uint32_t tot_slices = tot_rt * 8u;

    for (uint32_t sl = g_wave; sl < tot_slices; sl += tot_waves) {
        const uint32_t task_i = sl >> 3;
        const uint32_t slice_idx = sl & 7u;
        const bool is_second = (task_i >= u0);
        const uint32_t rt_idx = is_second ? (task_i - u0) : task_i;
        G_CPTR(Hix2Hi2V6Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(is_second ? desc1_va : desc0_va);
        const uint32_t r_total = desc->r_total;
        const uint32_t row0 = rt_idx * 16u + slice_idx * 2u;
        if (row0 >= r_total) continue;
        const uint32_t row1 = row0 + 1u;
        const bool has_r1 = (row1 < r_total);
        const uint32_t k_cols = desc->k_cols;
        const uint32_t n_kt = k_cols >> 4;
        G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
        G_CPTR(uint32_t) base = codes + (static_cast<size_t>(rt_idx) * 64u + slice_idx * 8u) * n_kt;
        const uint64_t bs_va = desc->blk_scale_va;
        const bool blk_per_kt = (bs_va != 0ull) && (desc->blk_k < k_cols);
        const int tiles_per_blk = blk_per_kt ? static_cast<int>(desc->blk_k >> 4) : 0;
        const int n_blk_k = (blk_per_kt && tiles_per_blk > 0) ? static_cast<int>(n_kt / static_cast<uint32_t>(tiles_per_blk)) : 0;
        G_CPTR(uint16_t) bs_p0 = blk_per_kt ? (reinterpret_cast<G_CPTR(uint16_t)>(bs_va) + static_cast<uint64_t>(row0) * n_blk_k) : nullptr;
        G_CPTR(uint16_t) bs_p1 = (blk_per_kt && has_r1) ? (reinterpret_cast<G_CPTR(uint16_t)>(bs_va) + static_cast<uint64_t>(row1) * n_blk_k) : nullptr;
        G_CPTR(uint4) x_g4 = reinterpret_cast<G_CPTR(uint4)>(is_second ? xi8_1_va : xi8_0_va);
        float a0 = 0.f, b0 = 0.f, a1 = 0.f, b1 = 0.f, a2 = 0.f, b2 = 0.f;
        float a3 = 0.f, b3 = 0.f, a4 = 0.f, b4 = 0.f, a5 = 0.f, b5 = 0.f;
        #pragma nounroll
        for (uint32_t kt = lane; kt < n_kt; kt += 32u) {
            const uint32_t q00 = hix2_load_u32_slc<true>(base + 0u * n_kt + kt);
            const uint32_t q01 = hix2_load_u32_slc<true>(base + 1u * n_kt + kt);
            const uint32_t q02 = hix2_load_u32_slc<true>(base + 2u * n_kt + kt);
            const uint32_t q03 = hix2_load_u32_slc<true>(base + 3u * n_kt + kt);
            const uint32_t q10 = hix2_load_u32_slc<true>(base + 4u * n_kt + kt);
            const uint32_t q11 = hix2_load_u32_slc<true>(base + 5u * n_kt + kt);
            const uint32_t q12 = hix2_load_u32_slc<true>(base + 6u * n_kt + kt);
            const uint32_t q13 = hix2_load_u32_slc<true>(base + 7u * n_kt + kt);
            float bs0 = 1.0f, bs1 = 1.0f;
            if (blk_per_kt) {
                const int bidx = hix2_v6_div_blk(static_cast<int>(kt), tiles_per_blk);
                bs0 = hix2_h_bits2f(bs_p0[bidx]);
                if (has_r1) bs1 = hix2_h_bits2f(bs_p1[bidx]);
            }
            auto accum_tok = [&](uint32_t tok, float& ra, float& rb) __attribute__((always_inline)) {
                const uint4 xv = x_g4[tok * n_kt + kt];
                int32_t d0 = 0, d1 = 0;
                d0 = hix2_v6_sdot4(q00, xv.x, d0); d1 = hix2_v6_sdot4(q10, xv.x, d1);
                d0 = hix2_v6_sdot4(q01, xv.y, d0); d1 = hix2_v6_sdot4(q11, xv.y, d1);
                d0 = hix2_v6_sdot4(q02, xv.z, d0); d1 = hix2_v6_sdot4(q12, xv.z, d1);
                d0 = hix2_v6_sdot4(q03, xv.w, d0); d1 = hix2_v6_sdot4(q13, xv.w, d1);
                ra += blk_per_kt ? (static_cast<float>(d0) * bs0) : static_cast<float>(d0);
                rb += blk_per_kt ? (static_cast<float>(d1) * bs1) : static_cast<float>(d1);
            };
            accum_tok(0u, a0, b0);
            if (m_tokens >= 2u) accum_tok(1u, a1, b1);
            if (m_tokens >= 3u) accum_tok(2u, a2, b2);
            if (m_tokens >= 4u) accum_tok(3u, a3, b3);
            if (m_tokens >= 5u) accum_tok(4u, a4, b4);
            if (m_tokens >= 6u) accum_tok(5u, a5, b5);
        }
        a0 = hix2_wave_sum_f32(a0); b0 = hix2_wave_sum_f32(b0);
        if (m_tokens >= 2u) { a1 = hix2_wave_sum_f32(a1); b1 = hix2_wave_sum_f32(b1); }
        if (m_tokens >= 3u) { a2 = hix2_wave_sum_f32(a2); b2 = hix2_wave_sum_f32(b2); }
        if (m_tokens >= 4u) { a3 = hix2_wave_sum_f32(a3); b3 = hix2_wave_sum_f32(b3); }
        if (m_tokens >= 5u) { a4 = hix2_wave_sum_f32(a4); b4 = hix2_wave_sum_f32(b4); }
        if (m_tokens >= 6u) { a5 = hix2_wave_sum_f32(a5); b5 = hix2_wave_sum_f32(b5); }
        if (lane < 2u) {
            const uint32_t row = (lane == 0u) ? row0 : row1;
            if (row < r_total) {
                const bool apply_rs = ((desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u) || (desc->rot_out <= 1u);
                const float rs = apply_rs ? reinterpret_cast<G_CPTR(float)>(desc->row_scale_va)[row] : 1.0f;
                const bool single_blk = (bs_va != 0ull) && (desc->blk_k >= k_cols);
                const float bs = single_blk ? hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(bs_va)[row]) : 1.0f;
                const float sc_rb = rs * bs;
                G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(is_second ? xsc_1_va : xsc_0_va);
                const uint64_t ooff = is_second ? out1_off : 0ull;
                auto store_r = [&](uint32_t k, float ra, float rb) __attribute__((always_inline)) {
                    const float acc_val = (lane == 0u) ? ra : rb;
                    const float prod = acc_val * (sc_rb * x_sc[k]);
                    const uint64_t dst = static_cast<uint64_t>(k) * out_stride + ooff + row;
                    reinterpret_cast<G_PTR(uint16_t)>(out_va)[dst] = hix2_f2h_bits(prod);
                };
                store_r(0u, a0, b0);
                if (m_tokens >= 2u) store_r(1u, a1, b1);
                if (m_tokens >= 3u) store_r(2u, a2, b2);
                if (m_tokens >= 4u) store_r(3u, a3, b3);
                if (m_tokens >= 5u) store_r(4u, a4, b4);
                if (m_tokens >= 6u) store_r(5u, a5, b5);
            }
        }
    }
}

__device__ __forceinline__ void moe_verify_hc_combine_norm(
    G_CPTR(Hix2Qwen4VerifyState) st,
    uint32_t m_tokens,
    uint64_t next_norm_va,
    uint32_t cta,
    uint32_t tid,
    uint32_t mega_ctas) {
    hix2_qwen4_hc_combine_norm_core<Hix2Qwen4VerifyState, true, true, false, true>(
        st, s_moe.hc.lds_red, s_moe.hc.s_x4,
        m_tokens, next_norm_va, 0ull, 1u, 0.0f,
        cta, tid, mega_ctas);
}

template <bool IS_M2>
__device__ __forceinline__ bool moe_run_gemv_phase() {
    #pragma nounroll
    for (;;) {
        {
            G_CPTR(Hix2Qwen4VerifyState) st = reinterpret_cast<G_CPTR(Hix2Qwen4VerifyState)>(hix2_uniform_u64<true>(s_meta.state_va));
            G_CPTR(Hix2Qwen4MegaLayerDesc) lay = reinterpret_cast<G_CPTR(Hix2Qwen4MegaLayerDesc)>(st->layers_va) + hix2_uniform_u32<true>(s_meta.layer_idx);
            const uint32_t cta = hix2_uniform_u32<true>(s_meta.cta);
            const uint32_t m_tokens = hix2_uniform_u32<true>(s_meta.m_tokens);
            const uint32_t tid = hix2_phase_u32(static_cast<uint32_t>(threadIdx.x));
            const uint32_t wave = hix2_uniform_u32<false>(tid >> 5);
            const uint32_t lane = tid & 31u;
            const uint32_t n_ctas = hix2_uniform_u32<false>(static_cast<uint32_t>(gridDim.x));
            const uint32_t H = hix2_uniform_u32<false>(st->hidden_size);
            const uint32_t inter = hix2_uniform_u32<false>(qdesc_r_total<true>(lay->moe_w13_descs_va) >> 1);
            const uint32_t sh_inter = hix2_uniform_u32<false>(qdesc_r_total<true>(lay->moe_sh_gate_descs_va));
            const bool pair_q = (hix2_uniform_u32<false>(lay->w13_needs_pair_quant) != 0u);
            const bool sh_up_matched = qquant_matches<true>(lay->moe_sh_gate_descs_va, lay->moe_sh_up_descs_va);
            const uint64_t sh_up_i8_va = sh_up_matched ? st->sh_x_i8_va : st->aux_x_i8_0_va;
            const uint64_t sh_up_sc_va = sh_up_matched ? st->sh_x_sc_va : st->aux_x_sc_0_va;
            const bool sh_p8 = IS_M2
                ? (qdesc_v6_is_plain8_soa(lay->moe_sh_gate_descs_va) && qdesc_v6_is_plain8_soa(lay->moe_sh_up_descs_va))
                : qdesc_v6_is_plain8_soa(lay->moe_sh_down_descs_va);
            const uint32_t ps_raw = hix2_uniform_u32<false>(s_meta.gemv_pass);
            if (ps_raw == 0u && sh_p8) {
                moe_verify_plain8_dense(
                    IS_M2 ? lay->moe_sh_gate_descs_va : lay->moe_sh_down_descs_va,
                    IS_M2 ? lay->moe_sh_up_descs_va : 0ull,
                    st->sh_x_i8_va, st->sh_x_sc_va,
                    IS_M2 ? sh_up_i8_va : 0ull, IS_M2 ? sh_up_sc_va : 0ull,
                    IS_M2 ? st->sh_gu_va : st->sh_out_va,
                    IS_M2 ? sh_inter : 0ull,
                    IS_M2 ? (2u * sh_inter) : H,
                    m_tokens, cta, n_ctas, wave, lane);
                __syncthreads();
            }
            const uint32_t n_uniq_u = hix2_uniform_u32<false>(s_meta.n_uniq);
            const bool cta_split = (!sh_p8) && (n_ctas >= 16u) && (n_uniq_u > 0u);
            uint32_t ps = ps_raw;
            uint32_t sub_cta = cta;
            uint32_t sub_n_ctas = n_ctas;
            if (cta_split) {
                // Disjoint CTA sub-ranges: shared expert pass(es) and routed pass
                // execute simultaneously with one final barrier.
                // Proportional split: shared work is 1/(n_uniq+1) of total rows,
                // so both sides finish in the same number of passes.
                const uint32_t sh_groups = n_uniq_u + 1u;
                const uint32_t sh_cap = IS_M2 ? (n_ctas >> 3) : (n_ctas >> 2);
                const uint32_t sh_want = IS_M2
                    ? ((n_ctas + sh_groups) / (2u * sh_groups))
                    : ((n_ctas + (sh_groups >> 1)) / sh_groups);
                const uint32_t sh_want_c = (sh_want < 1u) ? 1u : sh_want;
                const uint32_t sh_ctas = (sh_want_c < sh_cap) ? sh_want_c : sh_cap;
                if constexpr (IS_M2) {
                    const uint32_t sh_tot = 2u * sh_ctas;
                    if (cta < sh_ctas) {
                        ps = 0u;
                        sub_cta = cta;
                        sub_n_ctas = sh_ctas;
                    } else if (cta < sh_tot) {
                        ps = 1u;
                        sub_cta = cta - sh_ctas;
                        sub_n_ctas = sh_ctas;
                    } else {
                        ps = 2u;
                        sub_cta = cta - sh_tot;
                        sub_n_ctas = n_ctas - sh_tot;
                    }
                } else {
                    if (cta < sh_ctas) {
                        ps = 0u;
                        sub_cta = cta;
                        sub_n_ctas = sh_ctas;
                    } else {
                        ps = 1u;
                        sub_cta = cta - sh_ctas;
                        sub_n_ctas = n_ctas - sh_ctas;
                    }
                }
            }
            const uint32_t n_passes = sh_p8 ? 1u : (IS_M2 ? 3u : 2u);
            const bool is_routed = sh_p8 || (ps + 1u == n_passes);
            const bool has_more_passes = (!cta_split) && (ps + 1u < n_passes);
            const bool eff_pair_q = is_routed && (!IS_M2 || pair_q);
            const uint64_t p_desc = IS_M2
                ? (is_routed ? lay->moe_w13_descs_va : ((ps == 0u) ? lay->moe_sh_gate_descs_va : lay->moe_sh_up_descs_va))
                : (is_routed ? lay->moe_w2_descs_va : lay->moe_sh_down_descs_va);
            const uint64_t p_xi8 = is_routed ? st->x_i8_va : ((IS_M2 && ps == 1u) ? sh_up_i8_va : st->sh_x_i8_va);
            const uint64_t p_xsc = is_routed ? st->x_sc_va : ((IS_M2 && ps == 1u) ? sh_up_sc_va : st->sh_x_sc_va);
            const uint64_t p_out = IS_M2 ? (is_routed ? st->gu_va : st->sh_gu_va) : (is_routed ? st->r_out_va : st->sh_out_va);
            const uint64_t p_ooff = (IS_M2 && !is_routed && ps == 1u) ? static_cast<uint64_t>(sh_inter) : 0ull;
            const uint32_t p_ostride = IS_M2 ? (is_routed ? (2u * inter) : (2u * sh_inter)) : H;
            if (tid == 0u) {
                s_meta.p_desc_va = p_desc;
                s_meta.p_xi8_va = p_xi8;
                s_meta.p_xsc_va = p_xsc;
                s_meta.p_out_va = p_out;
                s_meta.p_ooff = p_ooff;
                s_meta.p_ostride = p_ostride;
                s_meta.p_pass_flags =
                    (is_routed ? 1u : 0u) |
                    (IS_M2 ? 2u : 0u) |
                    (eff_pair_q ? 4u : 0u) |
                    (has_more_passes ? 8u : 0u);
                s_meta.p_sub_cta = sub_cta;
                s_meta.p_sub_n_ctas = sub_n_ctas;
            }
            __syncthreads();
        }
        {
            const uint32_t sub_cta = hix2_uniform_u32<true>(s_meta.p_sub_cta);
            const uint32_t m_tokens = hix2_uniform_u32<true>(s_meta.m_tokens);
            const uint32_t tid = hix2_phase_u32(static_cast<uint32_t>(threadIdx.x));
            const uint32_t wave = hix2_uniform_u32<false>(tid >> 5);
            const uint32_t lane = tid & 31u;
            const uint32_t sub_n_ctas = hix2_uniform_u32<false>(s_meta.p_sub_n_ctas);
            moe_verify_non_soa_gemv(m_tokens, sub_cta, sub_n_ctas, tid, wave, lane);
        }
        if ((hix2_uniform_u32<true>(s_meta.p_pass_flags) & 8u) != 0u) {
            if (hix2_phase_u32(static_cast<uint32_t>(threadIdx.x)) == 0u) {
                s_meta.gemv_pass = s_meta.gemv_pass + 1u;
            }
            __syncthreads();
            continue;
        }
        G_CPTR(Hix2Qwen4VerifyState) st = reinterpret_cast<G_CPTR(Hix2Qwen4VerifyState)>(hix2_uniform_u64<true>(s_meta.state_va));
        const uint32_t n_ctas = hix2_uniform_u32<false>(static_cast<uint32_t>(gridDim.x));
        G_PTR(uint32_t) b_ctr = reinterpret_cast<G_PTR(uint32_t)>(hix2_uniform_u64<false>(st->barrier_ctr_va) + kHix2Qwen4VerifyMoeBarrierOff);
        G_PTR(uint32_t) b_gen = reinterpret_cast<G_PTR(uint32_t)>(hix2_uniform_u64<false>(st->barrier_gen_va) + kHix2Qwen4VerifyMoeBarrierOff);
        hix2_mega_barrier_sync<true, false>(b_ctr, b_gen, n_ctas, &s_meta.step_gen);
        if (hix2_phase_u32(static_cast<uint32_t>(threadIdx.x)) == 0u) {
            s_meta.gemv_pass = 0u;
        }
        __syncthreads();
        return !hix2_mega_sync_aborted(s_meta.step_gen);
    }
}

template <bool IS_TP, bool EnableProfile = false>
__device__ __forceinline__ void moe_verify_layer_body(Hix2Qwen4VerifyMoeLayerArgs args) {
    {
        G_CPTR(Hix2Qwen4VerifyState) st = reinterpret_cast<G_CPTR(Hix2Qwen4VerifyState)>(hix2_uniform_u64<true>(args.state_va));
        const uint32_t raw_tid = hix2_phase_u32(static_cast<uint32_t>(threadIdx.x));
        if (raw_tid == 0u) {
            uint32_t raw_m = args.m_tokens;
            if (raw_m == 0u) {
                raw_m = hix2_load_u32_glc(&reinterpret_cast<G_CPTR(Hix2Qwen4VerifyStepCache)>(
                    st->barrier_gen_va + kHix2Qwen4VerifyStepCacheOff)->m_tokens);
            }
            const uint32_t cm = (raw_m < 1u) ? 1u : ((raw_m > kMoeMaxM) ? kMoeMaxM : raw_m);
            s_meta.state_va = args.state_va;
            s_meta.next_norm_va = args.next_norm_va;
            s_meta.layer_idx = args.layer_idx;
            s_meta.m_tokens = cm;
            s_meta.flags = args.flags;
            s_meta.cta = static_cast<uint32_t>(blockIdx.x);
            s_meta.phase = 0u;
            s_meta.gemv_pass = 0u;
        }
        __syncthreads();
        const uint32_t clamped_m = hix2_uniform_u32<false>(s_meta.m_tokens);

        G_CPTR(uint32_t) b_gen = reinterpret_cast<G_CPTR(uint32_t)>(hix2_uniform_u64<false>(st->barrier_gen_va) + kHix2Qwen4VerifyMoeBarrierOff);
        const uint32_t top_k = hix2_uniform_u32<false>(st->top_k);
        const uint32_t n_exp = hix2_uniform_u32<false>(st->n_routed_experts);
        const uint32_t pairs = hix2_uniform_u32<false>(clamped_m * top_k);
        const bool is_moe_ep = IS_TP && ((hix2_uniform_u32<false>(st->is_v6) & HIX2_QWEN4_MEGA_MOE_EP_BIT) != 0u);
        const uint32_t ep_w = is_moe_ep ? hix2_uniform_u32<false>(st->tp_world) : 1u;
        const uint32_t ep_r = is_moe_ep ? hix2_uniform_u32<false>(st->tp_rank) : 0u;

        if (raw_tid == 0u) {
            s_meta.step_gen = hix2_load_u32_glc(b_gen);
            const uint32_t nu = reinterpret_cast<G_CPTR(uint32_t)>(st->moe_uniq_cnt_va)[0];
            s_meta.n_uniq = (nu <= kMoeMaxUniq) ? nu : kMoeMaxUniq;
        }
        if (raw_tid < pairs) {
            s_meta.router_ids[raw_tid] = reinterpret_cast<G_CPTR(uint32_t)>(st->router_ids_va)[raw_tid];
            s_meta.router_wts[raw_tid] = reinterpret_cast<G_CPTR(float)>(st->router_wts_va)[raw_tid];
        }
        __syncthreads();

        const uint32_t n_u = hix2_uniform_u32<false>(s_meta.n_uniq);
        if (raw_tid < n_u) {
            s_meta.uniq_eids[raw_tid] = reinterpret_cast<G_CPTR(uint32_t)>(st->moe_uniq_eids_va)[raw_tid];
            s_meta.uniq_masks[raw_tid] = reinterpret_cast<G_CPTR(uint32_t)>(st->moe_uniq_masks_va)[raw_tid];
        }
        const uint32_t up_tot = n_u * kMoeMaxM;
        for (uint32_t i = raw_tid; i < up_tot; i += kQwen4MegaThreads) {
            s_meta.uniq_pairs[i] = reinterpret_cast<G_CPTR(uint16_t)>(st->moe_uniq_pairs_va)[i];
        }
        if (raw_tid == 0u) {
            uint32_t cnt = 0u;
            for (uint32_t t = 0u; t < clamped_m; ++t) {
                uint32_t tcnt = 0u;
                for (uint32_t k = 0u; k < top_k; ++k) {
                    const uint32_t p = t * top_k + k;
                    if (!is_moe_ep || (((s_meta.router_ids[p] % n_exp) % ep_w) == ep_r)) {
                        s_meta.ep_pids[cnt] = static_cast<uint8_t>(p);
                        s_meta.pid_to_ep[p] = static_cast<uint8_t>(cnt);
                        s_meta.tok_ep_k[t][tcnt++] = static_cast<uint8_t>(k);
                        ++cnt;
                    }
                }
                s_meta.tok_ep_cnt[t] = static_cast<uint8_t>(tcnt);
            }
            s_meta.ep_cnt = cnt;
        }
        __syncthreads();
    }

    if (!moe_run_gemv_phase<true>()) return;

    {
        // Phase M3+M4 (unrot w13/sh + SwiGLU + FWHT-128 + INT8 quant)
            G_CPTR(Hix2Qwen4VerifyState) st = reinterpret_cast<G_CPTR(Hix2Qwen4VerifyState)>(hix2_uniform_u64<true>(s_meta.state_va));
            G_CPTR(Hix2Qwen4MegaLayerDesc) lay = reinterpret_cast<G_CPTR(Hix2Qwen4MegaLayerDesc)>(st->layers_va) + hix2_uniform_u32<true>(s_meta.layer_idx);
            const uint32_t cta = hix2_uniform_u32<true>(s_meta.cta);
            const uint32_t m_tokens = hix2_uniform_u32<true>(s_meta.m_tokens);
            const uint32_t tid = hix2_phase_u32(static_cast<uint32_t>(threadIdx.x));
            hix2_qwen4_prof_mark<EnableProfile, Hix2Qwen4VerifyState>(st, 12u, cta, tid);
            const uint32_t wave = hix2_uniform_u32<false>(tid >> 5);
            const uint32_t lane = tid & 31u;
            const uint32_t mega_ctas = hix2_uniform_u32<false>(static_cast<uint32_t>(gridDim.x));
            const uint32_t total_waves = hix2_uniform_u32<false>(mega_ctas * static_cast<uint32_t>(kQwen4MegaWaves));
            const uint32_t global_wave = hix2_uniform_u32<false>(cta * static_cast<uint32_t>(kQwen4MegaWaves) + wave);
            const uint32_t top_k = hix2_uniform_u32<false>(st->top_k);
            const uint32_t n_exp = hix2_uniform_u32<false>(st->n_routed_experts);
            const uint32_t inter = hix2_uniform_u32<false>(qdesc_r_total<true>(lay->moe_w13_descs_va) >> 1);
            const uint32_t sh_inter = hix2_uniform_u32<false>(qdesc_r_total<true>(lay->moe_sh_gate_descs_va));
            const uint32_t pairs = hix2_uniform_u32<false>(m_tokens * top_k);
            const bool is_moe_ep = IS_TP && ((hix2_uniform_u32<false>(st->is_v6) & HIX2_QWEN4_MEGA_MOE_EP_BIT) != 0u);
            const uint32_t ep_w = is_moe_ep ? hix2_uniform_u32<false>(st->tp_world) : 1u;
            const uint32_t ep_r = is_moe_ep ? hix2_uniform_u32<false>(st->tp_rank) : 0u;
            const uint64_t sh_up_out_va = st->sh_gu_va + static_cast<uint64_t>(sh_inter) * 2ull;
            G_PTR(uint32_t) b_ctr = reinterpret_cast<G_PTR(uint32_t)>(hix2_uniform_u64<false>(st->barrier_ctr_va) + kHix2Qwen4VerifyMoeBarrierOff);
            G_PTR(uint32_t) b_gen = reinterpret_cast<G_PTR(uint32_t)>(hix2_uniform_u64<false>(st->barrier_gen_va) + kHix2Qwen4VerifyMoeBarrierOff);

            const bool rw13 = (qdesc_rot_out<true>(lay->moe_w13_descs_va) > 1u);
            const bool rshg = (qdesc_rot_out<true>(lay->moe_sh_gate_descs_va) > 1u);
            const bool rshu = (qdesc_rot_out<true>(lay->moe_sh_up_descs_va) > 1u);
            const bool fuse_m3_m4 = ((inter & 127u) == 0u) && (inter <= 4096u) &&
                (qdesc_rot_in<true>(lay->moe_w2_descs_va) == 128u) &&
                ((sh_inter & 127u) == 0u) && (sh_inter <= 4096u) &&
                (qdesc_rot_in<true>(lay->moe_sh_down_descs_va) == 128u);

            if (!fuse_m3_m4 && (rw13 || rshg || rshu)) {
                if (rw13) {
                    const uint32_t tiles_p = inter >> 7;
                    const uint32_t tot_t = pairs * tiles_p;
                    for (uint32_t wt = global_wave; wt < tot_t; wt += total_waves) {
                        const uint32_t p = wt / tiles_p;
                        const uint32_t t = wt - p * tiles_p;
                        const uint32_t tile_col = t * 128u + lane * 4u;
                        const uint32_t geid = s_meta.router_ids[p] % n_exp;
                        if (is_moe_ep && ((geid % ep_w) != ep_r)) continue;
                        const uint32_t eid = is_moe_ep ? (geid / ep_w) : geid;
                        const uint64_t de_va = qdesc_at<true>(lay->moe_w13_descs_va, eid);
                        const uint32_t r_seed = qdesc_row_seed<true>(de_va);
                        const uint32_t base_off = IS_TP
                            ? ((tile_col >= inter) ? (st->global_intermediate_size + lay->moe_w13_part_off - inter) : lay->moe_w13_part_off)
                            : qdesc_row_off<true>(de_va);
                        G_CPTR(float) prs = qdesc_needs_post_rs<true>(de_va)
                            ? reinterpret_cast<G_CPTR(float)>(qdesc_row_scale_va<true>(de_va))
                            : nullptr;
                        const uint64_t off = static_cast<uint64_t>(p) * (2u * inter) + tile_col;
                        const uint2 iv = *reinterpret_cast<G_CPTR(uint2)>(reinterpret_cast<G_CPTR(uint16_t)>(st->gu_va) + off);
                        const uint16_t* ih = reinterpret_cast<const uint16_t*>(&iv);
                        float a[4];
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) a[i] = hix2_h_bits2f(ih[i]);
                        hix2_fwht128_wave32_regs(a, lane);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            float u = a[i] * hix2_rademacher_sign(r_seed, base_off + tile_col + static_cast<uint32_t>(i));
                            if (prs != nullptr) u = hix2_round_f16_f(u) * prs[tile_col + static_cast<uint32_t>(i)];
                            a[i] = u;
                        }
                        *reinterpret_cast<G_PTR(uint2)>(reinterpret_cast<G_PTR(uint16_t)>(st->gu_va) + off) =
                            make_uint2(hix2_pack_h2_bits(a[0], a[1]), hix2_pack_h2_bits(a[2], a[3]));
                    }
                }
                if (rshg) {
                    qwen4_unrot128_rows(
                        st->sh_gu_va, m_tokens, sh_inter, 2u * sh_inter,
                        qdesc_row_off<true>(lay->moe_sh_gate_descs_va),
                        qdesc_row_seed<true>(lay->moe_sh_gate_descs_va),
                        qdesc_needs_post_rs<true>(lay->moe_sh_gate_descs_va) ? qdesc_row_scale_va<true>(lay->moe_sh_gate_descs_va) : 0ull,
                        0u, false, global_wave, total_waves, lane);
                }
                if (rshu) {
                    qwen4_unrot128_rows(
                        sh_up_out_va, m_tokens, sh_inter, 2u * sh_inter,
                        qdesc_row_off<true>(lay->moe_sh_up_descs_va),
                        qdesc_row_seed<true>(lay->moe_sh_up_descs_va),
                        qdesc_needs_post_rs<true>(lay->moe_sh_up_descs_va) ? qdesc_row_scale_va<true>(lay->moe_sh_up_descs_va) : 0ull,
                        0u, false, global_wave, total_waves, lane);
                }
                hix2_mega_barrier_sync<true, false>(b_ctr, b_gen, mega_ctas, &s_meta.step_gen);
                if (hix2_mega_sync_aborted(s_meta.step_gen)) {
                    return;
                }
            }

            const uint32_t tot_m4 = pairs + m_tokens;
            for (uint32_t tk = cta; tk < tot_m4; tk += mega_ctas) {
                bool do_row = true;
                uint64_t row_in_va = 0ull, g_prs_va = 0ull, u_prs_va = 0ull, de_va = 0ull;
                uint64_t out_i8_va = 0ull, out_sc_va = 0ull;
                uint32_t row_in_stride = 0u, row_idx = 0u, row_k = 0u;
                uint32_t g_roff = 0u, g_rseed = 0u, u_roff = 0u, u_rseed = 0u;
                bool g_rot = false, u_rot = false;
                if (tk < pairs) {
                    const uint32_t geid = s_meta.router_ids[tk] % n_exp;
                    if (!is_moe_ep || ((geid % ep_w) == ep_r)) {
                        const uint32_t eid = is_moe_ep ? (geid / ep_w) : geid;
                        de_va = qdesc_at<true>(lay->moe_w2_descs_va, eid);
                        row_in_va = st->gu_va;
                        row_in_stride = 2u * inter;
                        row_idx = tk;
                        out_i8_va = st->x_i8_va;
                        out_sc_va = st->x_sc_va;
                        row_k = inter;
                        if (fuse_m3_m4 && rw13) {
                            const uint64_t de13_va = qdesc_at<true>(lay->moe_w13_descs_va, eid);
                            const uint32_t r_seed = qdesc_row_seed<true>(de13_va);
                            const uint64_t prs_13 = qdesc_needs_post_rs<true>(de13_va) ? qdesc_row_scale_va<true>(de13_va) : 0ull;
                            g_rot = true;
                            u_rot = true;
                            g_roff = IS_TP ? lay->moe_w13_part_off : qdesc_row_off<true>(de13_va);
                            u_roff = IS_TP ? (st->global_intermediate_size + lay->moe_w13_part_off) : (g_roff + inter);
                            g_rseed = r_seed;
                            u_rseed = r_seed;
                            g_prs_va = prs_13;
                            u_prs_va = (prs_13 != 0ull) ? (prs_13 + static_cast<uint64_t>(inter) * 4ull) : 0ull;
                        }
                    } else {
                        do_row = false;
                    }
                } else {
                    const uint32_t t = tk - pairs;
                    de_va = lay->moe_sh_down_descs_va;
                    row_in_va = st->sh_gu_va;
                    row_in_stride = 2u * sh_inter;
                    row_idx = t;
                    out_i8_va = st->sh_x_i8_va;
                    out_sc_va = st->sh_x_sc_va;
                    row_k = sh_inter;
                    if (fuse_m3_m4) {
                        g_rot = rshg;
                        u_rot = rshu;
                        g_roff = rshg ? qdesc_row_off<true>(lay->moe_sh_gate_descs_va) : 0u;
                        g_rseed = rshg ? qdesc_row_seed<true>(lay->moe_sh_gate_descs_va) : 0u;
                        g_prs_va = (rshg && qdesc_needs_post_rs<true>(lay->moe_sh_gate_descs_va))
                            ? qdesc_row_scale_va<true>(lay->moe_sh_gate_descs_va) : 0ull;
                        u_roff = rshu ? qdesc_row_off<true>(lay->moe_sh_up_descs_va) : 0u;
                        u_rseed = rshu ? qdesc_row_seed<true>(lay->moe_sh_up_descs_va) : 0u;
                        u_prs_va = (rshu && qdesc_needs_post_rs<true>(lay->moe_sh_up_descs_va))
                            ? qdesc_row_scale_va<true>(lay->moe_sh_up_descs_va) : 0ull;
                    }
                }
                if (do_row) {
                    if (fuse_m3_m4) {
                        qwen4_verify_moe_fused_m3_m4_row<true, IS_TP>(
                            row_in_va, row_in_stride, row_idx,
                            g_rot, g_roff, g_rseed, g_prs_va,
                            u_rot, u_roff, u_rseed, u_prs_va,
                            0ull, out_i8_va, out_sc_va, row_idx, row_k,
                            qdesc_col_off<true>(de_va), qdesc_col_seed<true>(de_va),
                            s_moe.fwht.lds_tiles, s_moe.fwht.s_am);
                    } else {
                        qwen4_fwht_quant_row_offset<true>(
                            row_in_va, row_in_stride, row_idx, row_idx,
                            0ull, out_i8_va, out_sc_va, row_k,
                            qdesc_rot_in<true>(de_va), HIX2_ACT_SWIGLU_PLAIN,
                            qdesc_col_off<true>(de_va), qdesc_col_seed<true>(de_va),
                            s_moe.fwht.lds_fwht, s_moe.fwht.s_am, s_moe.fwht.lds_tiles);
                    }
                }
                if (tk + mega_ctas < tot_m4) __syncthreads();
            }
            hix2_mega_barrier_sync<true, false>(b_ctr, b_gen, mega_ctas, &s_meta.step_gen);
            if (hix2_mega_sync_aborted(s_meta.step_gen)) return;
            hix2_qwen4_prof_mark<EnableProfile, Hix2Qwen4VerifyState>(st, 13u, cta, tid);
    }

    if (!moe_run_gemv_phase<false>()) return;

    {
            // Phase M6+M7 (unrot w2/sh_down + sh_gate + moe_comb + P2P AR + HC combine/norm)
            G_CPTR(Hix2Qwen4VerifyState) st = reinterpret_cast<G_CPTR(Hix2Qwen4VerifyState)>(hix2_uniform_u64<true>(s_meta.state_va));
            G_CPTR(Hix2Qwen4MegaLayerDesc) lay = reinterpret_cast<G_CPTR(Hix2Qwen4MegaLayerDesc)>(st->layers_va) + hix2_uniform_u32<true>(s_meta.layer_idx);
            const uint32_t cta = hix2_uniform_u32<true>(s_meta.cta);
            const uint32_t m_tokens = hix2_uniform_u32<true>(s_meta.m_tokens);
            const uint32_t tid = hix2_phase_u32(static_cast<uint32_t>(threadIdx.x));
            hix2_qwen4_prof_mark<EnableProfile, Hix2Qwen4VerifyState>(st, 14u, cta, tid);
            const uint32_t wave = hix2_uniform_u32<false>(tid >> 5);
            const uint32_t lane = tid & 31u;
            const uint32_t mega_ctas = hix2_uniform_u32<false>(static_cast<uint32_t>(gridDim.x));
            const uint32_t total_waves = hix2_uniform_u32<false>(mega_ctas * static_cast<uint32_t>(kQwen4MegaWaves));
            const uint32_t global_wave = hix2_uniform_u32<false>(cta * static_cast<uint32_t>(kQwen4MegaWaves) + wave);
            const uint32_t H = hix2_uniform_u32<false>(st->hidden_size);
            const uint32_t top_k = hix2_uniform_u32<false>(st->top_k);
            const uint32_t n_exp = hix2_uniform_u32<false>(st->n_routed_experts);
            const uint32_t pairs = hix2_uniform_u32<false>(m_tokens * top_k);
            const bool is_moe_ep = IS_TP && ((hix2_uniform_u32<false>(st->is_v6) & HIX2_QWEN4_MEGA_MOE_EP_BIT) != 0u);
            const uint32_t ep_w = is_moe_ep ? hix2_uniform_u32<false>(st->tp_world) : 1u;
            const uint32_t ep_r = is_moe_ep ? hix2_uniform_u32<false>(st->tp_rank) : 0u;
            G_PTR(uint32_t) b_ctr = reinterpret_cast<G_PTR(uint32_t)>(hix2_uniform_u64<false>(st->barrier_ctr_va) + kHix2Qwen4VerifyMoeBarrierOff);
            G_PTR(uint32_t) b_gen = reinterpret_cast<G_PTR(uint32_t)>(hix2_uniform_u64<false>(st->barrier_gen_va) + kHix2Qwen4VerifyMoeBarrierOff);

            const bool rw2 = (qdesc_rot_out<true>(lay->moe_w2_descs_va) > 1u);
            const bool rshd = (qdesc_rot_out<true>(lay->moe_sh_down_descs_va) > 1u);
            const bool fuse_m6_m7 = (rw2 || rshd) && ((H & 127u) == 0u) &&
                (top_k <= 16u) && (m_tokens <= kMoeMaxM) &&
                (((st->sh_out_va | st->r_out_va | st->sub_out_va) & 15ull) == 0ull);
            if (!fuse_m6_m7 && (rw2 || rshd)) {
                const uint32_t tiles_p = H >> 7;
                const uint32_t n_act_p = rw2 ? (is_moe_ep ? hix2_uniform_u32<false>(s_meta.ep_cnt) : pairs) : 0u;
                const uint32_t tot_rw2 = n_act_p * tiles_p;
                const uint32_t tot_rshd = rshd ? (m_tokens * tiles_p) : 0u;
                const uint32_t tot_u = tot_rw2 + tot_rshd;
                for (uint32_t wt = global_wave; wt < tot_u; wt += total_waves) {
                    uint32_t t = 0u, row_idx = 0u;
                    uint64_t row_va = 0ull, de_va = 0ull;
                    if (wt < tot_rw2) {
                        const uint32_t idx = wt / tiles_p;
                        t = wt - idx * tiles_p;
                        const uint32_t p = is_moe_ep ? static_cast<uint32_t>(s_meta.ep_pids[idx]) : idx;
                        const uint32_t geid = s_meta.router_ids[p] % n_exp;
                        const uint32_t eid = is_moe_ep ? (geid / ep_w) : geid;
                        de_va = qdesc_at<true>(lay->moe_w2_descs_va, eid);
                        row_va = st->r_out_va;
                        row_idx = p;
                    } else {
                        const uint32_t rwt = wt - tot_rw2;
                        row_idx = rwt / tiles_p;
                        t = rwt - row_idx * tiles_p;
                        de_va = lay->moe_sh_down_descs_va;
                        row_va = st->sh_out_va;
                    }
                    const uint32_t tile_col = t * 128u + lane * 4u;
                    const uint32_t r_off = qdesc_row_off<true>(de_va);
                    const uint32_t r_seed = qdesc_row_seed<true>(de_va);
                    G_CPTR(float) prs = qdesc_needs_post_rs<true>(de_va)
                        ? reinterpret_cast<G_CPTR(float)>(qdesc_row_scale_va<true>(de_va))
                        : nullptr;
                    const uint64_t off = static_cast<uint64_t>(row_idx) * H + tile_col;
                    const uint2 iv = *reinterpret_cast<G_CPTR(uint2)>(reinterpret_cast<G_CPTR(uint16_t)>(row_va) + off);
                    const uint16_t* ih = reinterpret_cast<const uint16_t*>(&iv);
                    float a[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) a[i] = hix2_h_bits2f(ih[i]);
                    hix2_fwht128_wave32_regs(a, lane);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float u = a[i] * hix2_rademacher_sign(r_seed, r_off + tile_col + static_cast<uint32_t>(i));
                        if (prs != nullptr) u = hix2_round_f16_f(u) * prs[tile_col + static_cast<uint32_t>(i)];
                        a[i] = u;
                    }
                    *reinterpret_cast<G_PTR(uint2)>(reinterpret_cast<G_PTR(uint16_t)>(row_va) + off) =
                        make_uint2(hix2_pack_h2_bits(a[0], a[1]), hix2_pack_h2_bits(a[2], a[3]));
                }
                hix2_mega_barrier_sync<true, false>(b_ctr, b_gen, mega_ctas, &s_meta.step_gen);
                if (hix2_mega_sync_aborted(s_meta.step_gen)) {
                    return;
                }
            }

            // Compute shared expert sigmoid gate alpha[0..m_tokens-1]
            {
                const bool can_sg_v4 = ((H & 7u) == 0u) && (((st->blk_in_va | lay->moe_sh_gate_w_va) & 15ull) == 0ull);
                G_CPTR(uint16_t) sg_w = reinterpret_cast<G_CPTR(uint16_t)>(lay->moe_sh_gate_w_va);
                if (can_sg_v4 && m_tokens <= kMoeMaxM) {
                    G_CPTR(uint4) w_u4 = reinterpret_cast<G_CPTR(uint4)>(sg_w);
                    G_CPTR(uint4) x_u4 = reinterpret_cast<G_CPTR(uint4)>(st->blk_in_va);
                    const uint32_t n_v4 = H >> 3;
                    float d[kMoeMaxM];
                    #pragma unroll
                    for (uint32_t m = 0u; m < kMoeMaxM; ++m) d[m] = 0.0f;
                    for (uint32_t p = tid; p < n_v4; p += 256u) {
                        const uint4 wv = hix2_load_u4_slc(&w_u4[p]);
                        auto acc_t = [&](uint32_t tok, float& acc) __attribute__((always_inline)) {
                            const uint4 xv = x_u4[static_cast<uint64_t>(tok) * n_v4 + p];
                            acc = hix2_dot2_u32(xv.x, wv.x, acc);
                            acc = hix2_dot2_u32(xv.y, wv.y, acc);
                            acc = hix2_dot2_u32(xv.z, wv.z, acc);
                            acc = hix2_dot2_u32(xv.w, wv.w, acc);
                        };
                        acc_t(0u, d[0]);
                        if (m_tokens >= 2u) acc_t(1u, d[1]);
                        if (m_tokens >= 3u) acc_t(2u, d[2]);
                        if (m_tokens >= 4u) acc_t(3u, d[3]);
                        if (m_tokens >= 5u) acc_t(4u, d[4]);
                        if (m_tokens >= 6u) acc_t(5u, d[5]);
                    }
                    #pragma unroll
                    for (uint32_t m = 0u; m < kMoeMaxM; ++m) {
                        if (m < m_tokens) {
                            d[m] = hix2_wave_sum_f32(d[m]);
                            if (lane == 0u) s_moe.hc.lds_red[m * 8u + wave] = d[m];
                        }
                    }
                    __syncthreads();
                    if (tid < m_tokens) {
                        float sg_tot = 0.0f;
                        #pragma unroll
                        for (int w = 0; w < 8; ++w) sg_tot += s_moe.hc.lds_red[tid * 8u + static_cast<uint32_t>(w)];
                        s_moe.hc.s_alpha[tid] = 1.0f / (1.0f + hw_exp2_f32(-sg_tot * HIX2_LOG2E));
                    }
                    __syncthreads();
                } else {
                    for (uint32_t t = 0u; t < m_tokens; ++t) {
                        G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(st->blk_in_va) + static_cast<uint64_t>(t) * H;
                        float sg_dot = 0.0f;
                        for (uint32_t i = tid; i < H; i += 256u) {
                            sg_dot += hix2_h_bits2f(x_row[i]) * hix2_h_bits2f(sg_w[i]);
                        }
                        sg_dot = hix2_wave_sum_f32(sg_dot);
                        if (lane == 0u) s_moe.hc.lds_red[wave] = sg_dot;
                        __syncthreads();
                        if (tid == 0u) {
                            float sg_tot = 0.0f;
                            #pragma unroll
                            for (int w = 0; w < 8; ++w) sg_tot += s_moe.hc.lds_red[w];
                            s_moe.hc.s_alpha[t] = 1.0f / (1.0f + hw_exp2_f32(-sg_tot * HIX2_LOG2E));
                        }
                        __syncthreads();
                    }
                }
            }

            // Combine routed + shared outputs -> sub_out_va, then P2P AR + HC combine/norm.
            const uint32_t flags_u = hix2_uniform_u32<false>(s_meta.flags);
            const uint32_t nu4 = H >> 3;
            const bool can_comb_u4 = (top_k <= 16u) && ((H & 7u) == 0u) &&
                (((st->sh_out_va | st->r_out_va | st->sub_out_va) & 15ull) == 0ull);
            G_CPTR(uint16_t) routed = reinterpret_cast<G_CPTR(uint16_t)>(st->r_out_va);
            G_CPTR(uint16_t) shared = reinterpret_cast<G_CPTR(uint16_t)>(st->sh_out_va);
            G_PTR(uint16_t) sub = reinterpret_cast<G_PTR(uint16_t)>(st->sub_out_va);
            G_CPTR(Hix2P2pState) p2p_ps = nullptr;
            uint32_t p2p_seq = 0u;
            bool fused_push = false;
            if constexpr (IS_TP) {
                if ((flags_u & 1u) == 0u && can_comb_u4 && st->p2p_state_va != 0ull) {
                    G_CPTR(Hix2P2pState) ps = reinterpret_cast<G_CPTR(Hix2P2pState)>(
                        hix2_uniform_u64<false>(st->p2p_state_va));
                    if (ps->world > 1u) {
                        p2p_ps = ps;
                        p2p_seq = hix2_p2p_next_seq(ps);
                        fused_push = true;
                    }
                }
            }
            if (fuse_m6_m7) {
                // Fused M6+M7: unrot sh_out/r_out per 128-tile and combine directly into
                // sub_out_va (+ P2P peer stage pushes), skipping the M6 VRAM round-trip/barrier.
                const uint32_t tiles_h = H >> 7;
                const uint32_t tot_tiles = m_tokens * tiles_h;
                const uint32_t wave_id = wave * mega_ctas + cta;
                uint32_t push_world = 1u;
                uint32_t push_rank = 0u;
                uint64_t push_slot_off = 0ull;
                if (fused_push) {
                    push_world = p2p_ps->world;
                    push_rank = p2p_ps->rank;
                    const uint32_t slot = p2p_seq & 1u;
                    push_slot_off = (static_cast<uint64_t>(slot) * push_world + push_rank) *
                        (p2p_ps->max_bytes >> 1);
                }
                for (uint32_t wt = wave_id; wt < tot_tiles; wt += total_waves) {
                    const uint32_t t = wt / tiles_h;
                    const uint32_t tile = wt - t * tiles_h;
                    const uint32_t tile_col = tile * 128u + lane * 4u;
                    const uint64_t row_off = static_cast<uint64_t>(t) * H + tile_col;
                    const float sg = s_moe.hc.s_alpha[t];
                    const uint2 sv = *reinterpret_cast<G_CPTR(uint2)>(shared + row_off);
                    float a[4];
                    hix2_unpack_h2_word(sv.x, a[0], a[1]);
                    hix2_unpack_h2_word(sv.y, a[2], a[3]);
                    if (rshd) {
                        const uint64_t de = lay->moe_sh_down_descs_va;
                        const uint32_t r_off = qdesc_row_off<true>(de);
                        const uint32_t r_seed = qdesc_row_seed<true>(de);
                        G_CPTR(float) prs = qdesc_needs_post_rs<true>(de)
                            ? reinterpret_cast<G_CPTR(float)>(qdesc_row_scale_va<true>(de))
                            : nullptr;
                        hix2_fwht128_wave32_regs(a, lane);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            float u = a[i] * hix2_rademacher_sign(r_seed, r_off + tile_col + static_cast<uint32_t>(i));
                            if (prs != nullptr) u = hix2_round_f16_f(u) * prs[tile_col + static_cast<uint32_t>(i)];
                            a[i] = hix2_round_f16_f(u);
                        }
                    }
                    float acc0 = sg * a[0], acc1 = sg * a[1], acc2 = sg * a[2], acc3 = sg * a[3];
                    for (uint32_t k = 0u; k < top_k; ++k) {
                        const uint32_t p = t * top_k + k;
                        const uint32_t geid = s_meta.router_ids[p] % n_exp;
                        if (is_moe_ep && ((geid % ep_w) != ep_r)) continue;
                        const uint32_t eid = is_moe_ep ? (geid / ep_w) : geid;
                        const uint2 rv = *reinterpret_cast<G_CPTR(uint2)>(
                            routed + static_cast<uint64_t>(p) * H + tile_col);
                        float r[4];
                        hix2_unpack_h2_word(rv.x, r[0], r[1]);
                        hix2_unpack_h2_word(rv.y, r[2], r[3]);
                        if (rw2) {
                            const uint64_t de = qdesc_at<true>(lay->moe_w2_descs_va, eid);
                            const uint32_t r_off = qdesc_row_off<true>(de);
                            const uint32_t r_seed = qdesc_row_seed<true>(de);
                            G_CPTR(float) prs = qdesc_needs_post_rs<true>(de)
                                ? reinterpret_cast<G_CPTR(float)>(qdesc_row_scale_va<true>(de))
                                : nullptr;
                            hix2_fwht128_wave32_regs(r, lane);
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                float u = r[i] * hix2_rademacher_sign(r_seed, r_off + tile_col + static_cast<uint32_t>(i));
                                if (prs != nullptr) u = hix2_round_f16_f(u) * prs[tile_col + static_cast<uint32_t>(i)];
                                r[i] = hix2_round_f16_f(u);
                            }
                        }
                        const float w = s_meta.router_wts[p];
                        acc0 += w * r[0]; acc1 += w * r[1];
                        acc2 += w * r[2]; acc3 += w * r[3];
                    }
                    const uint2 out_v = make_uint2(
                        hix2_pack_h2_bits(acc0, acc1),
                        hix2_pack_h2_bits(acc2, acc3));
                    *reinterpret_cast<G_PTR(uint2)>(sub + row_off) = out_v;
                    if (fused_push) {
                        for (uint32_t k = 1u; k < push_world; ++k) {
                            const uint32_t j = (push_rank + k < push_world) ? (push_rank + k) : (push_rank + k - push_world);
                            G_PTR(uint16_t) peer16 = reinterpret_cast<G_PTR(uint16_t)>(p2p_ps->peer_stage_va[j]) + push_slot_off;
                            *reinterpret_cast<G_PTR(uint2)>(peer16 + row_off) = out_v;
                        }
                    }
                }
                if (fused_push) {
                    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
                }
            } else if (can_comb_u4) {
                const uint32_t tot_mu4 = hix2_uniform_u32<false>(m_tokens * nu4);
                uint32_t push_world = 1u;
                uint32_t push_rank = 0u;
                uint64_t push_dst_off4 = 0ull;
                if (fused_push) {
                    push_world = p2p_ps->world;
                    push_rank = p2p_ps->rank;
                    const uint32_t slot = p2p_seq & 1u;
                    const uint64_t max_u4 = p2p_ps->max_bytes >> 4;
                    push_dst_off4 = (static_cast<uint64_t>(slot) * push_world + push_rank) * max_u4;
                }
                for (uint32_t gv = cta * kQwen4MegaThreads + tid; gv < tot_mu4; gv += mega_ctas * kQwen4MegaThreads) {
                    const uint32_t t = gv / nu4;
                    const uint32_t iu4 = gv - t * nu4;
                    const float sg = s_moe.hc.s_alpha[t];
                    G_CPTR(uint4) sh4 = reinterpret_cast<G_CPTR(uint4)>(shared + static_cast<uint64_t>(t) * H);
                    G_CPTR(uint4) rt4 = reinterpret_cast<G_CPTR(uint4)>(routed + static_cast<uint64_t>(t) * top_k * H);
                    const uint4 sv = sh4[iu4];
                    float a0, b0, a1, b1, a2, b2, a3, b3;
                    hix2_unpack_h2_word(sv.x, a0, b0);
                    hix2_unpack_h2_word(sv.y, a1, b1);
                    hix2_unpack_h2_word(sv.z, a2, b2);
                    hix2_unpack_h2_word(sv.w, a3, b3);
                    float acc0 = sg * a0, acc1 = sg * b0, acc2 = sg * a1, acc3 = sg * b1;
                    float acc4 = sg * a2, acc5 = sg * b2, acc6 = sg * a3, acc7 = sg * b3;
                    if (is_moe_ep) {
                        const uint32_t loc_cnt = static_cast<uint32_t>(s_meta.tok_ep_cnt[t]);
                        for (uint32_t j = 0u; j < loc_cnt; ++j) {
                            const uint32_t k = static_cast<uint32_t>(s_meta.tok_ep_k[t][j]);
                            const float w = s_meta.router_wts[t * top_k + k];
                            const uint4 rv = rt4[static_cast<uint64_t>(k) * nu4 + iu4];
                            hix2_unpack_h2_word(rv.x, a0, b0);
                            hix2_unpack_h2_word(rv.y, a1, b1);
                            hix2_unpack_h2_word(rv.z, a2, b2);
                            hix2_unpack_h2_word(rv.w, a3, b3);
                            acc0 += w * a0; acc1 += w * b0;
                            acc2 += w * a1; acc3 += w * b1;
                            acc4 += w * a2; acc5 += w * b2;
                            acc6 += w * a3; acc7 += w * b3;
                        }
                    } else {
                        for (uint32_t k = 0u; k < top_k; ++k) {
                            const float w = s_meta.router_wts[t * top_k + k];
                            const uint4 rv = rt4[static_cast<uint64_t>(k) * nu4 + iu4];
                            hix2_unpack_h2_word(rv.x, a0, b0);
                            hix2_unpack_h2_word(rv.y, a1, b1);
                            hix2_unpack_h2_word(rv.z, a2, b2);
                            hix2_unpack_h2_word(rv.w, a3, b3);
                            acc0 += w * a0; acc1 += w * b0;
                            acc2 += w * a1; acc3 += w * b1;
                            acc4 += w * a2; acc5 += w * b2;
                            acc6 += w * a3; acc7 += w * b3;
                        }
                    }
                    const uint4 out_v = make_uint4(
                        hix2_pack_h2_bits(acc0, acc1),
                        hix2_pack_h2_bits(acc2, acc3),
                        hix2_pack_h2_bits(acc4, acc5),
                        hix2_pack_h2_bits(acc6, acc7));
                    reinterpret_cast<G_PTR(uint4)>(sub)[gv] = out_v;
                    if (fused_push) {
                        for (uint32_t k = 1u; k < push_world; ++k) {
                            const uint32_t j = (push_rank + k < push_world) ? (push_rank + k) : (push_rank + k - push_world);
                            reinterpret_cast<G_PTR(uint4)>(p2p_ps->peer_stage_va[j])[push_dst_off4 + gv] = out_v;
                        }
                    }
                }
                if (fused_push) {
                    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
                }
            } else {
                const uint32_t tot_elem = hix2_uniform_u32<false>(m_tokens * H);
                for (uint32_t g = cta * kQwen4MegaThreads + tid; g < tot_elem; g += mega_ctas * kQwen4MegaThreads) {
                    const uint32_t t = g / H;
                    const uint32_t i = g - t * H;
                    const float sg = s_moe.hc.s_alpha[t];
                    float acc = sg * hix2_h_bits2f(shared[static_cast<uint64_t>(t) * H + i]);
                    for (uint32_t k = 0u; k < top_k; ++k) {
                        if (is_moe_ep && (((s_meta.router_ids[t * top_k + k] % n_exp) % ep_w) != ep_r)) continue;
                        acc += s_meta.router_wts[t * top_k + k] * hix2_h_bits2f(routed[(static_cast<uint64_t>(t) * top_k + k) * H + i]);
                    }
                    sub[g] = hix2_f2h_bits(acc);
                }
            }

            if ((flags_u & 1u) == 0u) {
                if (fused_push) {
                    if (mega_p2p_allreduce_sub_out_after_push_ex<true>(
                        p2p_ps, p2p_seq, b_ctr, b_gen, mega_ctas, &s_meta.step_gen,
                        st->sub_out_va, m_tokens * H)) {
                        return;
                    }
                } else {
                    hix2_mega_barrier_sync<true, false>(b_ctr, b_gen, mega_ctas, &s_meta.step_gen);
                    if (hix2_mega_sync_aborted(s_meta.step_gen)) {
                        return;
                    }
                    if constexpr (IS_TP) {
                        if (mega_p2p_allreduce_sub_out_ex<true>(
                            st->p2p_state_va, b_ctr, b_gen, mega_ctas, &s_meta.step_gen,
                            st->sub_out_va, m_tokens * H)) {
                            return;
                        }
                    }
                }
                moe_verify_hc_combine_norm(st, m_tokens, hix2_uniform_u64<false>(s_meta.next_norm_va), cta, tid, mega_ctas);
            }
            hix2_qwen4_prof_mark<EnableProfile, Hix2Qwen4VerifyState>(st, 15u, cta, tid);
    }
}

} // namespace

HIX2_QWEN4_MOE_VERIFY_KERNEL(hix2_qwen4_verify_moe_layer_v6, Hix2Qwen4VerifyMoeLayerArgs, args) {
    moe_verify_layer_body<false>(args);
}

HIX2_QWEN4_MOE_VERIFY_KERNEL(hix2_qwen4_verify_moe_layer_v6_tp, Hix2Qwen4VerifyMoeLayerArgs, args) {
    moe_verify_layer_body<true>(args);
}

HIX2_QWEN4_MOE_VERIFY_KERNEL(hix2_qwen4_verify_moe_layer_v6_prof, Hix2Qwen4VerifyMoeLayerArgs, args) {
    moe_verify_layer_body<false, true>(args);
}

HIX2_QWEN4_MOE_VERIFY_KERNEL(hix2_qwen4_verify_moe_layer_v6_tp_prof, Hix2Qwen4VerifyMoeLayerArgs, args) {
    moe_verify_layer_body<true, true>(args);
}

