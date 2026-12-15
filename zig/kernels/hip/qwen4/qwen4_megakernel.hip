#include "hix2_qwen4_verify_helpers.h"
#include "hix2_qwen4_phase_hc.h"
#include "hix2_qwen4_phase_quant.h"
#include "hix2_mega_sample.h"
#include "hix2_qsa_kvstream.h"

static constexpr int kMegaThreads = 256;
static constexpr int kMegaWaves = 8;

#ifdef HIX2_QWEN4_SHARED_INCLUDE
static constexpr uint32_t kMaxM = HIX2_QWEN4_VERIFY_MAX_M;
static constexpr uint32_t kMaxUniqExperts = HIX2_QWEN4_VERIFY_MAX_UNIQ_EXPERTS;
static constexpr uint32_t kMaxRouterPairs = kMaxM * 16u;
#else
static constexpr uint32_t kMaxM = 1u;
static constexpr uint32_t kMaxUniqExperts = 16u;
static constexpr uint32_t kMaxRouterPairs = 16u;
#endif

#define L_PTR(T) T*
#define L_CPTR(T) const T*

#define uniform_u32 hix2_uniform_u32<false>
#define uniform_u64 hix2_uniform_u64<false>
#define phase_u32 hix2_phase_u32
#define block_sum_256 hix2_block_sum_256_f32
#define v5_scale_to_f16 hix2_v5_scale_to_f16
#define apply_partial_neox_rope_128 hix2_apply_partial_neox_rope_128
#define nonneg_f32_to_u32 hix2_nonneg_f32_to_u32

namespace {

template <bool C, typename T, typename F>
struct Hix2SelectType {
    using type = T;
};

template <typename T, typename F>
struct Hix2SelectType<false, T, F> {
    using type = F;
};

template <bool IsVerify>
struct MegaStateTraits;

template <>
struct MegaStateTraits<false> {
    using State = Hix2Qwen4MegaState;
    using Packet = Hix2Qwen4StepPacket;
    static __device__ __forceinline__ uint64_t logits_va(G_CPTR(State) st) { return st->logits_va; }
    static __device__ __forceinline__ uint64_t sls_base_va(G_CPTR(State) st, uint32_t) { return st->slot_layer_states_va; }
    static __device__ __forceinline__ uint32_t qsa_score_stride(G_CPTR(State) st) { return st->max_seq_len + 1u; }
    static __device__ __forceinline__ uint64_t profile_va(G_CPTR(State) st) { return st->profile_va; }
};

template <>
struct MegaStateTraits<true> {
    using State = Hix2Qwen4VerifyState;
    using Packet = Hix2Qwen4VerifyStepPacket;
    static __device__ __forceinline__ uint64_t logits_va(G_CPTR(State) st) { return st->verify_logits_va; }
    static __device__ __forceinline__ uint64_t sls_base_va(G_CPTR(State) st, uint32_t bank) { return st->slot_layer_states_va[bank]; }
    static __device__ __forceinline__ uint32_t qsa_score_stride(G_CPTR(State) st) { return st->qsa_score_stride; }
    static __device__ __forceinline__ uint64_t profile_va(G_CPTR(State) st) { return st->step_pkt_va + 256ull; }
};

__shared__ union {
    float red[8];
    struct {
        union {
            float lds_fwht[8 * 128];
            alignas(16) float lds_tiles[4096];
        };
        float s_am[8];
        float gdn_s_red[2][4];
        alignas(16) int32_t s_xi8[1024];
    } fwht;
    struct {
        alignas(16) uint4 s_x4[1536];
        alignas(16) uint16_t s_u16[1024];
        float lds_red[32];
    } hc;
    union {
        struct {
#ifdef HIX2_QWEN4_SHARED_INCLUDE
            struct {
                uint64_t desc_va;
                uint64_t out_va;
                uint64_t out_off;
                uint64_t x_sc_va;
                uint64_t x_i8_va;
                uint64_t xr_pack;
                uint64_t orr_pack;
                uint32_t rt;
                uint32_t out_stride;
                uint32_t m_act;
                uint32_t out_f32;
            } m_slot[8];
#endif
            union {
                struct {
#ifdef HIX2_QWEN4_SHARED_INCLUDE
                    alignas(16) uint4 x_i8[832];
#else
                    alignas(16) uint4 x_i8[896];
#endif
                    union {
                        int32_t i[kMaxM][192];
                        float f[kMaxM][192];
                        int32_t sk_i[256];
#ifdef HIX2_QWEN4_SHARED_INCLUDE
                        struct {
                            float f[kMaxM][16];
                            alignas(16) uint4 tile[kMegaWaves][4][32];
                        } v6;
#endif
                    } s_red;
                };
#ifdef HIX2_QWEN4_SHARED_INCLUDE
                struct {
                    alignas(16) uint4 x_i8[1472];
                    float f[kMaxM][16];
                    alignas(16) float tile_f32[kMegaWaves][kMaxM][32];
                } v6_non_soa;
#endif
            };
        };
        alignas(16) uint4 x_i8_full[1024];
    } sk;
    struct {
        alignas(16) float lds_tiles[1024];
        float s_am[8];
        alignas(16) int32_t s_xi8[256];
        int32_t s_red[256];
    } m5_lds;
    struct {
#ifdef HIX2_QWEN4_SHARED_INCLUDE
        uint4 xs4[1920];
#else
        uint4 xs4[1024];
        float pair_red[kMaxM][8];
#endif
        float split_red[24];
    } gemv;
    struct {
        float red[8];
        alignas(16) uint16_t gated[2048];
        alignas(16) uint16_t conv_in[2048];
    } ple;
    struct {
        float s_q[kMaxM][128];
        float s_k[kMaxM][128];
        float s_v[kMaxM][64];
        float s_red[2][4];
        float s_decay[kMaxM];
        float s_beta[kMaxM];
        uint64_t s_next_va[kMaxM];
    } gdn_rec;
    struct {
        float s_red[2][4];
        alignas(16) uint16_t idx_ring[16][128];
    } qsa_prep;
    struct {
        alignas(16) uint4 s_q[64];
        uint32_t s_hist[256];
        uint32_t s_prefix_ok;
        uint32_t s_thresh;
        uint32_t s_gt_count;
    } topk;
    struct {
        float s_red[2][4];
    } qsa_attn;
    Hix2QsaKvResolveSmem<kMegaThreads, 2048> kv_stream;
    union {
        uint32_t sx_u32[kMaxM > 1u ? 4096u : 2048u];
        struct {
            float s_logits[kMaxM][512];
#ifdef HIX2_QWEN4_SHARED_INCLUDE
            uint32_t uniq_eids[kMaxUniqExperts];
            uint32_t uniq_masks[kMaxUniqExperts];
            uint16_t uniq_pairs[kMaxUniqExperts * HIX2_QWEN4_VERIFY_MAX_M];
            uint8_t uniq_map[512];
#endif
        };
    } router;
    struct {
        float lds_red[48];
        float s_alpha[16];
        uint32_t ep_cnt;
        uint8_t ep_pids[kMaxRouterPairs];
        uint8_t tok_ep_cnt[kMaxM];
        uint8_t tok_ep_k[kMaxM][16];
    } moe_comb;
    struct {
        alignas(16) uint4 x_i8[512];
        alignas(16) float unrot[kMaxM][2][128];
        float val[kMaxM][kMegaWaves];
        uint32_t idx[kMaxM][kMegaWaves];
        float tp_val[kMaxM];
        uint32_t tp_in_idx[kMaxM];
        uint32_t tp_out_idx[kMaxM];
        uint32_t timed_out;
    } lm;
    Hix2SampleSmem sample;
} smem;

template <bool IsVerify>
static __device__ __forceinline__ void qwen4_mega_qsa_kv_resolve_cta0(
    G_CPTR(Hix2Qwen4MegaLayerDesc) lay,
    uint64_t bt_va,
    uint64_t sb_va,
    uint64_t sc_va,
    uint32_t pos_base,
    uint32_t m_tokens,
    uint32_t use_sparse,
    uint32_t compress_ratio,
    uint32_t block_size,
    uint32_t max_sel_blocks) {
    uint64_t lay_u = reinterpret_cast<uint64_t>(lay);
    asm volatile("" : "+s"(lay_u));
    G_CPTR(Hix2Qwen4MegaLayerDesc) lay_v = reinterpret_cast<G_CPTR(Hix2Qwen4MegaLayerDesc)>(lay_u);
    const Hix2Qwen4QsaKvResolveItem item = {
        bt_va,
        sb_va,
        sc_va,
        pos_base,
        m_tokens,
        use_sparse,
        0u,
    };
    hix2_qsa_kv_resolve_items_core<kMegaThreads, 2048, true, !IsVerify>(
        nullptr,
        1u,
        item,
        reinterpret_cast<G_PTR(int32_t)>(lay_v->qsa_kv_res_va),
        reinterpret_cast<G_PTR(int32_t)>(lay_v->qsa_kv_slot_block_va),
        reinterpret_cast<G_PTR(int32_t)>(lay_v->qsa_kv_slot_state_va),
        reinterpret_cast<G_PTR(int32_t)>(lay_v->qsa_kv_ctl_va),
        reinterpret_cast<G_PTR(int32_t)>(lay_v->qsa_kv_miss_block_va),
        reinterpret_cast<G_PTR(int32_t)>(lay_v->qsa_kv_miss_slot_va),
        lay_v->qsa_kv_n_blocks,
        lay_v->qsa_kv_n_slots,
        compress_ratio,
        block_size,
        max_sel_blocks,
        smem.kv_stream);
}

static __device__ __forceinline__ void qwen4_mega_qsa_kv_copy_misses(
    G_CPTR(Hix2Qwen4MegaLayerDesc) lay,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid,
    uint32_t bbytes) {
    uint64_t lay_u = reinterpret_cast<uint64_t>(lay);
    asm volatile("" : "+s"(lay_u));
    G_CPTR(Hix2Qwen4MegaLayerDesc) lay_v = reinterpret_cast<G_CPTR(Hix2Qwen4MegaLayerDesc)>(lay_u);
    hix2_qsa_kv_copy_misses_grid<kMegaThreads, 2>(
        cta,
        mega_ctas,
        tid,
        lay_v->qsa_kv_ctl_va,
        lay_v->qsa_kv_miss_block_va,
        lay_v->qsa_kv_miss_slot_va,
        lay_v->qsa_kv_host_pool_va,
        lay_v->qsa_kv_pool_va,
        bbytes,
        lay_v->qsa_kv_n_blocks,
        lay_v->qsa_kv_n_slots);
}

template <bool IsVerify>
__device__ __forceinline__ G_CPTR(typename MegaStateTraits<IsVerify>::State) uniform_st_t(uint64_t state_va) {
    return reinterpret_cast<G_CPTR(typename MegaStateTraits<IsVerify>::State)>(hix2_uniform_u64<false>(state_va));
}

__device__ __forceinline__ G_CPTR(Hix2Qwen4MegaState) uniform_st(uint64_t state_va) {
    return reinterpret_cast<G_CPTR(Hix2Qwen4MegaState)>(hix2_uniform_u64<false>(state_va));
}

__device__ __forceinline__ uint32_t unpack10(uint64_t packed, uint32_t k) {
    return qwen4_unpack10(packed, k);
}

template <bool IsVerify, bool IS_TP>
__device__ __forceinline__ bool mega_p2p_allreduce_sub_out(
    uint64_t state_va,
    uint32_t* s_step_gen,
    uint64_t p2p_state_va,
    uint64_t buf_va,
    uint32_t n_elems) {
    G_CPTR(typename MegaStateTraits<IsVerify>::State) st_l = uniform_st_t<IsVerify>(state_va);
    return mega_p2p_allreduce_sub_out_ex<IS_TP>(
        p2p_state_va,
        reinterpret_cast<G_PTR(uint32_t)>(hix2_uniform_u64<false>(st_l->barrier_ctr_va)),
        reinterpret_cast<G_PTR(uint32_t)>(hix2_uniform_u64<false>(st_l->barrier_gen_va)),
        uniform_u32(st_l->mega_ctas),
        s_step_gen,
        buf_va,
        n_elems);
}

template <bool IsVerify, bool IS_TP>
__device__ __forceinline__ bool mega_p2p_allgather_f16(
    uint64_t state_va,
    uint32_t* s_step_gen,
    uint64_t p2p_state_va,
    uint64_t src_shard_va,
    uint64_t dst_full_va,
    uint32_t m_tokens,
    uint32_t local_cols) {
    if constexpr (!IS_TP) {
        (void)state_va; (void)s_step_gen; (void)p2p_state_va;
        (void)src_shard_va; (void)dst_full_va; (void)m_tokens; (void)local_cols;
        return false;
    } else {
        if (p2p_state_va == 0ull) return false;
        G_CPTR(Hix2P2pState) ps = reinterpret_cast<G_CPTR(Hix2P2pState)>(hix2_uniform_u64<false>(p2p_state_va));
        const uint32_t world = ps->world;
        if (world <= 1u) return false;
        const uint32_t mega_ctas = uniform_u32(uniform_st_t<IsVerify>(state_va)->mega_ctas);
        const uint32_t cta = uniform_u32(static_cast<uint32_t>(blockIdx.x));
        const uint32_t tid = phase_u32(static_cast<uint32_t>(threadIdx.x));
        const uint32_t seq = hix2_p2p_next_seq(ps);
        const uint32_t gid = cta * static_cast<uint32_t>(kMegaThreads) + tid;
        G_CPTR(uint16_t) src_p = reinterpret_cast<G_CPTR(uint16_t)>(src_shard_va);
        G_PTR(uint16_t) dst_p = reinterpret_cast<G_PTR(uint16_t)>(dst_full_va);
        const uint32_t push_elems = uniform_u32(m_tokens * local_cols);
        const bool aligned_u4 = (((src_shard_va | dst_full_va) & 15ull) == 0ull) && ((local_cols & 7u) == 0u);
        const uint32_t push_ctas_raw = aligned_u4
            ? (((push_elems >> 3) + static_cast<uint32_t>(kMegaThreads) - 1u) / static_cast<uint32_t>(kMegaThreads))
            : mega_ctas;
        const uint32_t push_ctas = (push_ctas_raw > 0u && push_ctas_raw < mega_ctas) ? push_ctas_raw : mega_ctas;
        if (cta < push_ctas) {
            hix2_p2p_push_f16(ps, seq, src_p, push_elems, gid, push_ctas * static_cast<uint32_t>(kMegaThreads));
        }
        G_CPTR(typename MegaStateTraits<IsVerify>::State) st_l = uniform_st_t<IsVerify>(state_va);
        G_PTR(uint32_t) ctr = reinterpret_cast<G_PTR(uint32_t)>(hix2_uniform_u64<false>(st_l->barrier_ctr_va));
        G_PTR(uint32_t) gen = reinterpret_cast<G_PTR(uint32_t)>(hix2_uniform_u64<false>(st_l->barrier_gen_va));
        if (mega_p2p_sync_fused(ctr, gen, mega_ctas, s_step_gen, ps, seq)) {
            return true;
        }
        if (aligned_u4 && m_tokens > 0u && local_cols >= 8u) {
            const uint32_t loc_v4 = local_cols >> 3;
            const uint32_t m_loc_v4 = m_tokens * loc_v4;
            const uint32_t tot_v4 = world * m_loc_v4;
            const uint32_t ag_ctas_raw = (tot_v4 + static_cast<uint32_t>(kMegaThreads) - 1u) / static_cast<uint32_t>(kMegaThreads);
            const uint32_t ag_ctas = (ag_ctas_raw > 0u && ag_ctas_raw < mega_ctas) ? ag_ctas_raw : mega_ctas;
            if (cta < ag_ctas) {
                const uint32_t rank = ps->rank;
                const uint32_t slot = seq & 1u;
                const uint64_t max_u4 = ps->max_bytes >> 4;
                G_CPTR(uint4) mine4 = reinterpret_cast<G_CPTR(uint4)>(ps->peer_stage_va[rank]) +
                                      (static_cast<uint64_t>(slot) * world) * max_u4;
                G_CPTR(uint4) self4 = reinterpret_cast<G_CPTR(uint4)>(src_p);
                G_PTR(uint4) dst4 = reinterpret_cast<G_PTR(uint4)>(dst_p);
                const uint32_t full_v4 = world * loc_v4;
                const uint32_t ag_stride = ag_ctas * static_cast<uint32_t>(kMegaThreads);
                for (uint32_t idx = gid; idx < tot_v4; idx += ag_stride) {
                    uint32_t j, t, c4;
                    if constexpr (IsVerify) {
                        // Division-free index decomposition (world<=8, m_tokens<=6): avoids 64-bit udiv SGPR bloat in verify slices.
                        uint32_t rem = idx;
                        j = 0u;
                        while (rem >= m_loc_v4) { rem -= m_loc_v4; ++j; }
                        t = 0u;
                        while (rem >= loc_v4) { rem -= loc_v4; ++t; }
                        c4 = rem;
                    } else {
                        j = idx / m_loc_v4;
                        const uint32_t rem = idx - j * m_loc_v4;
                        t = rem / loc_v4;
                        c4 = rem - t * loc_v4;
                    }
                    G_CPTR(uint4) src_j = (j == rank) ? self4 : (mine4 + static_cast<uint64_t>(j) * max_u4);
                    dst4[static_cast<uint64_t>(t) * full_v4 + static_cast<uint64_t>(j) * loc_v4 + c4] =
                        src_j[static_cast<uint64_t>(t) * loc_v4 + c4];
                }
            }
        } else {
            hix2_p2p_gather_f16(ps, seq, src_p, dst_p, m_tokens, local_cols, gid, mega_ctas * static_cast<uint32_t>(kMegaThreads));
        }
        hix2_mega_barrier_sync<true, false>(ctr, gen, mega_ctas, s_step_gen);
        return hix2_mega_sync_aborted(*s_step_gen);
    }
}

__device__ __forceinline__ float block_sum_128_half(
    float v,
    uint32_t half,
    uint32_t wave_in_half,
    uint32_t lane,
    L_PTR(float) lds_red_4) {
    (void)half;
    return hix2_block_sum_128_f32(v, static_cast<int>(wave_in_half), static_cast<int>(lane), lds_red_4);
}

__device__ __forceinline__ void dense_gemv_f16_lds(
    L_CPTR(uint4) xs4,
    uint64_t w_va,
    uint64_t out_f16_va,
    uint32_t n_rows,
    uint32_t k_cols,
    uint32_t global_wave,
    uint32_t total_waves,
    uint32_t lane) {
    G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(out_f16_va);
    if ((k_cols & 7u) == 0u && (w_va & 15ull) == 0ull) {
        const uint32_t n_v4 = uniform_u32(k_cols >> 3);
        #pragma nounroll
        for (uint32_t r = global_wave; r < n_rows; r = uniform_u32(r + total_waves)) {
            G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(w_va) + static_cast<uint64_t>(r) * n_v4;
            float s0 = 0.0f;
            float s1 = 0.0f;
            uint32_t p = 0u;
            for (; p + 64u <= n_v4; p += 64u) {
                const uint4 xv0 = xs4[p + lane];
                const uint4 xv1 = xs4[p + lane + 32u];
                const uint4 wv0 = hix2_load_u4_slc(&w4[p + lane]);
                const uint4 wv1 = hix2_load_u4_slc(&w4[p + lane + 32u]);
                s0 = hix2_dot2_u32(xv0.x, wv0.x, s0);
                s0 = hix2_dot2_u32(xv0.y, wv0.y, s0);
                s0 = hix2_dot2_u32(xv0.z, wv0.z, s0);
                s0 = hix2_dot2_u32(xv0.w, wv0.w, s0);
                s1 = hix2_dot2_u32(xv1.x, wv1.x, s1);
                s1 = hix2_dot2_u32(xv1.y, wv1.y, s1);
                s1 = hix2_dot2_u32(xv1.z, wv1.z, s1);
                s1 = hix2_dot2_u32(xv1.w, wv1.w, s1);
            }
            for (; p + lane < n_v4; p += 32u) {
                const uint4 xv = xs4[p + lane];
                const uint4 wv = hix2_load_u4_slc(&w4[p + lane]);
                s0 = hix2_dot2_u32(xv.x, wv.x, s0);
                s0 = hix2_dot2_u32(xv.y, wv.y, s0);
                s0 = hix2_dot2_u32(xv.z, wv.z, s0);
                s0 = hix2_dot2_u32(xv.w, wv.w, s0);
            }
            const float acc = hix2_wave_sum_f32(s0 + s1);
            if (lane == 0u) out_p[r] = hix2_f2h_bits(acc);
        }
        return;
    }
    L_CPTR(uint32_t) x32 = reinterpret_cast<L_CPTR(uint32_t)>(xs4);
    const uint32_t n_pairs = uniform_u32(k_cols >> 1);
    #pragma nounroll
    for (uint32_t r = global_wave; r < n_rows; r = uniform_u32(r + total_waves)) {
        G_CPTR(uint32_t) w32 = reinterpret_cast<G_CPTR(uint32_t)>(w_va) + static_cast<uint64_t>(r) * n_pairs;
        float acc = 0.0f;
        for (uint32_t p = lane; p < n_pairs; p += 32u) {
            acc = hix2_dot2_u32(x32[p], w32[p], acc);
        }
        acc = hix2_wave_sum_f32(acc);
        if (lane == 0u) out_p[r] = hix2_f2h_bits(acc);
    }
}

template <bool InvVec = true, bool InvSmem = true, bool IsIdleSync = false, bool IsVerify = false, bool DisableStriped = false>
__device__ __forceinline__ void mega_grid_sync(
    uint64_t state_va,
    L_PTR(uint32_t) lds_step_gen) {
    using StateT = typename MegaStateTraits<IsVerify>::State;
    if constexpr (DisableStriped) {
        hix2_mega_grid_sync<StateT, InvVec, InvSmem, 0u, false, IsIdleSync>(state_va, lds_step_gen);
    } else {
        hix2_mega_grid_sync_striped<StateT, InvVec, InvSmem, 0u, false, IsIdleSync>(state_va, lds_step_gen);
    }
}

template <bool V>
struct Hix2BoolTag {
    static constexpr bool value = V;
};

__device__ __forceinline__ float qwen4_exp_f32(float x) {
    return hw_exp2_f32(x * HIX2_LOG2E);
}

__device__ __forceinline__ float qwen4_sigmoid_f32(float x) {
    return 1.0f / (1.0f + hw_exp2_f32(-x * HIX2_LOG2E));
}

__device__ __forceinline__ float qwen4_tanh_f32(float x) {
    if (x > 10.0f) return 1.0f;
    if (x < -10.0f) return -1.0f;
    const float e2x = hw_exp2_f32(2.0f * x * HIX2_LOG2E);
    return (e2x - 1.0f) / (e2x + 1.0f);
}

__device__ __forceinline__ float qwen4_softplus_f32(float x) {
    if (x > 20.0f) return x;
    return __builtin_amdgcn_logf(1.0f + hw_exp2_f32(x * HIX2_LOG2E)) / HIX2_LOG2E;
}

template <bool IS_V6 = false>
__device__ __forceinline__ void dense_gemm_f16_lds_m(
    uint64_t x_va,
    uint64_t w_va,
    uint64_t out_f16_va,
    uint32_t m_tokens,
    uint32_t n_rows,
    uint32_t k_cols,
    uint32_t out_stride_elems,
    uint32_t out_tok_off,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid,
    uint32_t global_wave,
    uint32_t total_waves,
    uint32_t lane,
    L_PTR(uint4) xs4,
    uint64_t w_va2 = 0ull,
    uint64_t out_f16_va2 = 0ull,
    uint32_t n_rows2 = 0u,
    uint32_t out_stride_elems2 = 0u,
    bool allow_fast = true) {
    (void)cta;
    (void)mega_ctas;
    m_tokens = uniform_u32(m_tokens);
    global_wave = uniform_u32(global_wave);
    total_waves = uniform_u32(total_waves);
    const uint32_t n_v4 = uniform_u32(k_cols >> 3);
    const uint32_t total_rows = uniform_u32(n_rows + n_rows2);
#ifdef HIX2_QWEN4_SHARED_INCLUDE
    constexpr uint32_t xs4_cap = IS_V6 ? 1920u : 1024u;
#else
    constexpr uint32_t xs4_cap = 1024u;
#endif
    if (allow_fast && (k_cols & 7u) == 0u && ((x_va | w_va | w_va2) & 15ull) == 0ull && m_tokens * n_v4 <= xs4_cap) {
        G_CPTR(uint4) x4_src = reinterpret_cast<G_CPTR(uint4)>(x_va);
        for (uint32_t t = 0u; t < m_tokens; ++t) {
            for (uint32_t p = tid; p < n_v4; p += static_cast<uint32_t>(kMegaThreads)) {
                xs4[t * n_v4 + p] = x4_src[static_cast<uint64_t>(t) * n_v4 + p];
            }
        }
        __syncthreads();
        for (uint32_t rr = global_wave; rr < total_rows; rr = uniform_u32(rr + total_waves)) {
            const bool second = (rr >= n_rows);
            const uint32_t r = second ? (rr - n_rows) : rr;
            G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(second ? w_va2 : w_va) + static_cast<uint64_t>(r) * n_v4;
            G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(second ? out_f16_va2 : out_f16_va);
            const uint32_t r_stride = second ? out_stride_elems2 : out_stride_elems;
            const uint32_t r_tok_off = second ? 0u : out_tok_off;
            // Match dense_gemv_f16_lds / hix2_dense_gemv_f16 2-accumulator (p+=64, s+b) order
            // for bit-exact verify-vs-decode parity on FP16 projections (gdn_ab, qsa_idx_qk).
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f;
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f, b5 = 0.0f;
            auto step_p = [&](uint32_t idx, float& a0, float& a1, float& a2, float& a3, float& a4, float& a5) __attribute__((always_inline)) {
                const uint4 wv = hix2_load_u4_slc(&w4[idx]);
                const uint4 xv0 = xs4[idx];
                a0 = hix2_dot2_u32(xv0.x, wv.x, a0);
                a0 = hix2_dot2_u32(xv0.y, wv.y, a0);
                a0 = hix2_dot2_u32(xv0.z, wv.z, a0);
                a0 = hix2_dot2_u32(xv0.w, wv.w, a0);
                if (m_tokens > 1u) {
                    const uint4 xv1 = xs4[n_v4 + idx];
                    a1 = hix2_dot2_u32(xv1.x, wv.x, a1);
                    a1 = hix2_dot2_u32(xv1.y, wv.y, a1);
                    a1 = hix2_dot2_u32(xv1.z, wv.z, a1);
                    a1 = hix2_dot2_u32(xv1.w, wv.w, a1);
                }
                if (m_tokens > 2u) {
                    const uint4 xv2 = xs4[2u * n_v4 + idx];
                    a2 = hix2_dot2_u32(xv2.x, wv.x, a2);
                    a2 = hix2_dot2_u32(xv2.y, wv.y, a2);
                    a2 = hix2_dot2_u32(xv2.z, wv.z, a2);
                    a2 = hix2_dot2_u32(xv2.w, wv.w, a2);
                }
                if (m_tokens > 3u) {
                    const uint4 xv3 = xs4[3u * n_v4 + idx];
                    a3 = hix2_dot2_u32(xv3.x, wv.x, a3);
                    a3 = hix2_dot2_u32(xv3.y, wv.y, a3);
                    a3 = hix2_dot2_u32(xv3.z, wv.z, a3);
                    a3 = hix2_dot2_u32(xv3.w, wv.w, a3);
                }
                if (m_tokens > 4u) {
                    const uint4 xv4 = xs4[4u * n_v4 + idx];
                    a4 = hix2_dot2_u32(xv4.x, wv.x, a4);
                    a4 = hix2_dot2_u32(xv4.y, wv.y, a4);
                    a4 = hix2_dot2_u32(xv4.z, wv.z, a4);
                    a4 = hix2_dot2_u32(xv4.w, wv.w, a4);
                }
                if (m_tokens > 5u) {
                    const uint4 xv5 = xs4[5u * n_v4 + idx];
                    a5 = hix2_dot2_u32(xv5.x, wv.x, a5);
                    a5 = hix2_dot2_u32(xv5.y, wv.y, a5);
                    a5 = hix2_dot2_u32(xv5.z, wv.z, a5);
                    a5 = hix2_dot2_u32(xv5.w, wv.w, a5);
                }
            };
            uint32_t p = 0u;
            const uint32_t n_v4_64 = uniform_u32(n_v4 & ~63u);
            for (; p < n_v4_64; p += 64u) {
                step_p(p + lane, s0, s1, s2, s3, s4, s5);
                step_p(p + lane + 32u, b0, b1, b2, b3, b4, b5);
            }
            const uint32_t n_v4_32 = uniform_u32((n_v4 + 31u) & ~31u);
            for (; p < n_v4_32; p += 32u) {
                if (p + lane < n_v4) step_p(p + lane, s0, s1, s2, s3, s4, s5);
            }
            s0 = hix2_wave_sum_f32(s0 + b0);
            if (m_tokens > 1u) s1 = hix2_wave_sum_f32(s1 + b1);
            if (m_tokens > 2u) s2 = hix2_wave_sum_f32(s2 + b2);
            if (m_tokens > 3u) s3 = hix2_wave_sum_f32(s3 + b3);
            if (m_tokens > 4u) s4 = hix2_wave_sum_f32(s4 + b4);
            if (m_tokens > 5u) s5 = hix2_wave_sum_f32(s5 + b5);
            if (lane == 0u) {
                out_p[r_tok_off + r] = hix2_f2h_bits(s0);
                if (m_tokens > 1u) out_p[static_cast<uint64_t>(1u) * r_stride + r_tok_off + r] = hix2_f2h_bits(s1);
                if (m_tokens > 2u) out_p[static_cast<uint64_t>(2u) * r_stride + r_tok_off + r] = hix2_f2h_bits(s2);
                if (m_tokens > 3u) out_p[static_cast<uint64_t>(3u) * r_stride + r_tok_off + r] = hix2_f2h_bits(s3);
                if (m_tokens > 4u) out_p[static_cast<uint64_t>(4u) * r_stride + r_tok_off + r] = hix2_f2h_bits(s4);
                if (m_tokens > 5u) out_p[static_cast<uint64_t>(5u) * r_stride + r_tok_off + r] = hix2_f2h_bits(s5);
            }
        }
        __syncthreads();
        return;
    }
    if (((k_cols & 7u) == 0u) && (((x_va | w_va | w_va2) & 15ull) == 0ull) && (n_v4 <= xs4_cap)) {
        for (uint32_t t = 0u; t < m_tokens; ++t) {
            G_CPTR(uint4) x4t = reinterpret_cast<G_CPTR(uint4)>(x_va) + static_cast<uint64_t>(t) * n_v4;
            for (uint32_t p = tid; p < n_v4; p += static_cast<uint32_t>(kMegaThreads)) {
                xs4[p] = x4t[p];
            }
            __syncthreads();
            for (uint32_t rr = global_wave; rr < total_rows; rr = uniform_u32(rr + total_waves)) {
                const bool second = (rr >= n_rows);
                const uint32_t r = second ? (rr - n_rows) : rr;
                G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(second ? w_va2 : w_va) + static_cast<uint64_t>(r) * n_v4;
                G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(second ? out_f16_va2 : out_f16_va);
                const uint32_t r_stride = second ? out_stride_elems2 : out_stride_elems;
                const uint32_t r_tok_off = second ? 0u : out_tok_off;
                float s0 = 0.0f, s1 = 0.0f;
                uint32_t p = 0u;
                for (; p + 64u <= n_v4; p += 64u) {
                    const uint4 xv0 = xs4[p + lane];
                    const uint4 xv1 = xs4[p + lane + 32u];
                    const uint4 wv0 = hix2_load_u4_slc(&w4[p + lane]);
                    const uint4 wv1 = hix2_load_u4_slc(&w4[p + lane + 32u]);
                    s0 = hix2_dot2_u32(xv0.x, wv0.x, s0);
                    s0 = hix2_dot2_u32(xv0.y, wv0.y, s0);
                    s0 = hix2_dot2_u32(xv0.z, wv0.z, s0);
                    s0 = hix2_dot2_u32(xv0.w, wv0.w, s0);
                    s1 = hix2_dot2_u32(xv1.x, wv1.x, s1);
                    s1 = hix2_dot2_u32(xv1.y, wv1.y, s1);
                    s1 = hix2_dot2_u32(xv1.z, wv1.z, s1);
                    s1 = hix2_dot2_u32(xv1.w, wv1.w, s1);
                }
                if (p + lane < n_v4) {
                    const uint4 xv = xs4[p + lane];
                    const uint4 wv = hix2_load_u4_slc(&w4[p + lane]);
                    s0 = hix2_dot2_u32(xv.x, wv.x, s0);
                    s0 = hix2_dot2_u32(xv.y, wv.y, s0);
                    s0 = hix2_dot2_u32(xv.z, wv.z, s0);
                    s0 = hix2_dot2_u32(xv.w, wv.w, s0);
                }
                const float acc = hix2_wave_sum_f32(s0 + s1);
                if (lane == 0u) out_p[static_cast<uint64_t>(t) * r_stride + r_tok_off + r] = hix2_f2h_bits(acc);
            }
            __syncthreads();
        }
        return;
    }
    for (uint32_t t = 0u; t < m_tokens; ++t) {
        G_CPTR(uint16_t) xt = reinterpret_cast<G_CPTR(uint16_t)>(x_va) + static_cast<uint64_t>(t) * k_cols;
        L_PTR(uint16_t) xs16 = reinterpret_cast<L_PTR(uint16_t)>(xs4);
        for (uint32_t c = tid; c < k_cols; c += static_cast<uint32_t>(kMegaThreads)) {
            xs16[c] = xt[c];
        }
        __syncthreads();
        const uint32_t n_pairs = uniform_u32(k_cols >> 1);
        L_CPTR(uint32_t) x32 = reinterpret_cast<L_CPTR(uint32_t)>(xs4);
        for (uint32_t rr = global_wave; rr < total_rows; rr = uniform_u32(rr + total_waves)) {
            const bool second = (rr >= n_rows);
            const uint32_t r = second ? (rr - n_rows) : rr;
            G_CPTR(uint16_t) w_r = reinterpret_cast<G_CPTR(uint16_t)>(second ? w_va2 : w_va) + static_cast<uint64_t>(r) * k_cols;
            G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(second ? out_f16_va2 : out_f16_va);
            const uint32_t r_stride = second ? out_stride_elems2 : out_stride_elems;
            const uint32_t r_tok_off = second ? 0u : out_tok_off;
            float s = 0.0f;
            for (uint32_t p = lane; p < n_pairs; p += 32u) {
                const uint32_t xw = x32[p];
                const uint32_t ww = static_cast<uint32_t>(w_r[2u * p]) | (static_cast<uint32_t>(w_r[2u * p + 1u]) << 16);
                s = hix2_dot2_u32(xw, ww, s);
            }
            if ((k_cols & 1u) != 0u && lane == 0u) {
                s += hix2_h_bits2f(xs16[k_cols - 1u]) * hix2_h_bits2f(w_r[k_cols - 1u]);
            }
            const float acc = hix2_wave_sum_f32(s);
            if (lane == 0u) out_p[static_cast<uint64_t>(t) * r_stride + r_tok_off + r] = hix2_f2h_bits(acc);
        }
        __syncthreads();
    }
}

template <bool IS_V6 = false>
__device__ __forceinline__ void qwen4_fwht_quant_desc(
    uint64_t x_va,
    uint64_t desc_va,
    uint64_t out_i8_va,
    uint64_t out_sc_va,
    L_PTR(float) lds_fwht_flat,
    L_PTR(float) s_am,
    L_PTR(float) lds_tiles = nullptr) {
    hix2_qwen4_fwht_quant_row_seed(
        x_va,
        qdesc_inv_col_scale_va<IS_V6>(desc_va),
        0ull, 0ull,
        out_i8_va, out_sc_va,
        0u, 1u, 1u,
        qdesc_k_cols<IS_V6>(desc_va),
        qdesc_rot_in<IS_V6>(desc_va),
        HIX2_ACT_SWIGLU_NONE,
        qdesc_col_off<IS_V6>(desc_va),
        qdesc_col_seed<IS_V6>(desc_va),
        lds_fwht_flat, s_am, lds_tiles);
}

template <bool IS_V6 = false>
__device__ __forceinline__ float qwen4_fwht_quant_to_lds(
    uint64_t x_va,
    uint64_t desc_va,
    L_PTR(float) lds_tiles,
    L_PTR(float) s_am,
    L_PTR(int32_t) s_xi8) {
    const uint32_t tid = phase_u32(static_cast<uint32_t>(threadIdx.x));
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t k_cols = qdesc_k_cols<IS_V6>(desc_va);
    const uint32_t tiles = k_cols >> 7;
    const uint32_t col_off = qdesc_col_off<IS_V6>(desc_va);
    const uint32_t col_seed = qdesc_col_seed<IS_V6>(desc_va);
    G_CPTR(uint16_t) ics = reinterpret_cast<G_CPTR(uint16_t)>(qdesc_inv_col_scale_va<IS_V6>(desc_va));
    G_CPTR(uint16_t) x_p = reinterpret_cast<G_CPTR(uint16_t)>(x_va);

    float am = 0.0f;
    for (uint32_t t_base = 0u; t_base < tiles; t_base += 8u) {
        const uint32_t t = t_base + wave;
        if (t < tiles) {
            const uint32_t base_c = t * 128u + lane * 4u;
            const uint2 xv = *reinterpret_cast<G_CPTR(uint2)>(x_p + base_c);
            const uint16_t* xh = reinterpret_cast<const uint16_t*>(&xv);
            float tmp[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t c = base_c + static_cast<uint32_t>(i);
                float v = hix2_h_bits2f(xh[i]);
                if (!IS_V6 && ics != nullptr) v *= hix2_h_bits2f(ics[c]);
                tmp[i] = v * hix2_rademacher_sign(col_seed, col_off + c);
            }
            hix2_fwht128_wave32_regs(tmp, lane);
            *reinterpret_cast<float4*>(lds_tiles + base_c) = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(tmp[i]));
        }
    }
    return hix2_qwen4_fwht_pack_lds<false>(am, lds_tiles, s_am, s_xi8, k_cols, wave, lane);
}

template <bool IS_V6 = false>
__device__ __forceinline__ float qwen4_swiglu_fwht_quant_to_lds(
    uint64_t x_va,
    uint32_t x_row,
    uint64_t desc_va,
    L_PTR(float) lds_tiles,
    L_PTR(float) s_am,
    L_PTR(int32_t) s_xi8) {
    const uint32_t tid = phase_u32(static_cast<uint32_t>(threadIdx.x));
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t k_cols = qdesc_k_cols<IS_V6>(desc_va);
    const uint32_t tiles = k_cols >> 7;
    const uint32_t col_off = qdesc_col_off<IS_V6>(desc_va);
    const uint32_t col_seed = qdesc_col_seed<IS_V6>(desc_va);
    G_CPTR(uint16_t) ics = reinterpret_cast<G_CPTR(uint16_t)>(qdesc_inv_col_scale_va<IS_V6>(desc_va));

    float am = 0.0f;
    if (wave < tiles) {
        const uint32_t base_c = wave * 128u + lane * 4u;
        G_CPTR(uint16_t) gp = reinterpret_cast<G_CPTR(uint16_t)>(x_va) + static_cast<uint64_t>(x_row) * (2u * k_cols);
        G_CPTR(uint16_t) up = gp + k_cols;
        const uint2 gv = *reinterpret_cast<G_CPTR(uint2)>(gp + base_c);
        const uint2 uv = *reinterpret_cast<G_CPTR(uint2)>(up + base_c);
        const uint16_t* gh = reinterpret_cast<const uint16_t*>(&gv);
        const uint16_t* uh = reinterpret_cast<const uint16_t*>(&uv);
        float tmp[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t c = base_c + static_cast<uint32_t>(i);
            const float g = hix2_h_bits2f(gh[i]);
            const float u = hix2_h_bits2f(uh[i]);
            const float sig = 1.0f / (1.0f + expf(-g));
            float sw = (g * sig) * u;
            asm volatile("" : "+v"(sw));
            float v = hix2_round_f16_f(sw);
            if (!IS_V6 && ics != nullptr) v *= hix2_h_bits2f(ics[c]);
            tmp[i] = v * hix2_rademacher_sign(col_seed, col_off + c);
        }
        hix2_fwht128_wave32_regs(tmp, lane);
        *reinterpret_cast<float4*>(lds_tiles + base_c) = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(tmp[i]));
    }
    return hix2_qwen4_fwht_pack_lds<true>(am, lds_tiles, s_am, s_xi8, k_cols, wave, lane);
}

template <bool XInLds = false>
__device__ __forceinline__ int32_t qwen4_v5_dot_block64_range(
    G_CPTR(Hix2Hi2V5Desc) desc,
    uint32_t g,
    typename Hix2SelectType<XInLds, L_CPTR(int32_t), G_CPTR(int32_t)>::type x_i8,
    uint32_t sub_tid,
    uint32_t split_idx,
    uint32_t n_splits) {
    using XPtr4 = typename Hix2SelectType<XInLds, L_CPTR(uint4), G_CPTR(uint4)>::type;
    using XPtr2 = typename Hix2SelectType<XInLds, L_CPTR(uint2), G_CPTR(uint2)>::type;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t nb = hix2_readfirst_u32(
        static_cast<uint32_t>(reinterpret_cast<G_CPTR(uint8_t)>(desc->block_nbits_va)[g]));
    const uint32_t blk_off = hix2_readfirst_u32(
        reinterpret_cast<G_CPTR(uint32_t)>(desc->block_off_va)[g]);
#if defined(HIX2_RDNA2)
    G_CPTR(uint32_t) w_blk = reinterpret_cast<G_CPTR(uint32_t)>(
        uniform_u64(reinterpret_cast<uint64_t>(reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va) + blk_off)));
#else
    G_CPTR(uint32_t) w_blk = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va) + blk_off;
#endif

    int32_t acc0 = 0;
    if (nb == 8u) {
        const uint32_t n_it = k_cols >> 4;
        if constexpr (!XInLds) {
            using CPtr4 = const __attribute__((address_space(4))) uint4*;
            const uint32_t lo_u = uniform_u32((n_splits <= 1u) ? 0u : (n_it * split_idx) / n_splits);
            const uint32_t hi_u = uniform_u32((n_splits <= 1u) ? n_it : (n_it * (split_idx + 1u)) / n_splits);
            const uint32_t cnt = uniform_u32(hi_u - lo_u);
            uint32_t pairs = uniform_u32(cnt >> 1);
            CPtr4 x_cur = reinterpret_cast<CPtr4>(uniform_u64(reinterpret_cast<uint64_t>(x_i8))) + lo_u;
            G_CPTR(uint32_t) w_cur = w_blk + static_cast<uint64_t>(lo_u) * 256u + sub_tid;
            for (; pairs > 0u; --pairs) {
                const int32_t w0 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_cur + 0u));
                const int32_t w1 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_cur + 64u));
                const int32_t w2 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_cur + 128u));
                const int32_t w3 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_cur + 192u));
                const uint4 x0 = x_cur[0];
                const uint4 x1 = x_cur[1];
                const int32_t w4 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_cur + 256u));
                const int32_t w5 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_cur + 320u));
                const int32_t w6 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_cur + 384u));
                const int32_t w7 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_cur + 448u));
                acc0 = sdot4_i8(w0, static_cast<int32_t>(x0.x), acc0);
                acc0 = sdot4_i8(w1, static_cast<int32_t>(x0.y), acc0);
                acc0 = sdot4_i8(w2, static_cast<int32_t>(x0.z), acc0);
                acc0 = sdot4_i8(w3, static_cast<int32_t>(x0.w), acc0);
                acc0 = sdot4_i8(w4, static_cast<int32_t>(x1.x), acc0);
                acc0 = sdot4_i8(w5, static_cast<int32_t>(x1.y), acc0);
                acc0 = sdot4_i8(w6, static_cast<int32_t>(x1.z), acc0);
                acc0 = sdot4_i8(w7, static_cast<int32_t>(x1.w), acc0);

                w_cur += 512u;
                x_cur += 2u;
            }
            if ((cnt & 1u) != 0u) {
                const int32_t w0 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_cur + 0u));
                const int32_t w1 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_cur + 64u));
                const int32_t w2 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_cur + 128u));
                const int32_t w3 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_cur + 192u));
                const uint4 x0 = x_cur[0];
                acc0 = sdot4_i8(w0, static_cast<int32_t>(x0.x), acc0);
                acc0 = sdot4_i8(w1, static_cast<int32_t>(x0.y), acc0);
                acc0 = sdot4_i8(w2, static_cast<int32_t>(x0.z), acc0);
                acc0 = sdot4_i8(w3, static_cast<int32_t>(x0.w), acc0);
            }
        } else {
            const uint32_t lo = (n_splits <= 1u) ? 0u : (n_it * split_idx) / n_splits;
            const uint32_t hi = (n_splits <= 1u) ? n_it : (n_it * (split_idx + 1u)) / n_splits;
            XPtr4 x_v4 = reinterpret_cast<XPtr4>(x_i8);
            uint32_t wi = lo;
            for (; wi + 2u <= hi; wi += 2u) {
                const uint32_t bw0 = wi * 4u;
                const uint32_t bw1 = bw0 + 4u;
                const int32_t w0 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(bw0 + 0u) * 64u + sub_tid));
                const int32_t w1 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(bw0 + 1u) * 64u + sub_tid));
                const int32_t w2 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(bw0 + 2u) * 64u + sub_tid));
                const int32_t w3 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(bw0 + 3u) * 64u + sub_tid));
                const int32_t w4 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(bw1 + 0u) * 64u + sub_tid));
                const int32_t w5 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(bw1 + 1u) * 64u + sub_tid));
                const int32_t w6 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(bw1 + 2u) * 64u + sub_tid));
                const int32_t w7 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(bw1 + 3u) * 64u + sub_tid));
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
                const int32_t w0 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(base_w + 0u) * 64u + sub_tid));
                const int32_t w1 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(base_w + 1u) * 64u + sub_tid));
                const int32_t w2 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(base_w + 2u) * 64u + sub_tid));
                const int32_t w3 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(base_w + 3u) * 64u + sub_tid));
                const uint4 x0 = x_v4[wi];
                acc0 = sdot4_i8(w0, static_cast<int32_t>(x0.x), acc0);
                acc0 = sdot4_i8(w1, static_cast<int32_t>(x0.y), acc0);
                acc0 = sdot4_i8(w2, static_cast<int32_t>(x0.z), acc0);
                acc0 = sdot4_i8(w3, static_cast<int32_t>(x0.w), acc0);
            }
        }
    } else if (nb == 4u) {
        const uint32_t nw = k_cols >> 3;
        const uint32_t lo = (n_splits <= 1u) ? 0u : (nw * split_idx) / n_splits;
        const uint32_t hi = (n_splits <= 1u) ? nw : (nw * (split_idx + 1u)) / n_splits;
        const uint32_t cb0 = hix2_readfirst_u32(desc->cb4_i8[0]);
        const uint32_t cb1 = hix2_readfirst_u32(desc->cb4_i8[1]);
        const uint32_t cb2 = hix2_readfirst_u32(desc->cb4_i8[2]);
        const uint32_t cb3 = hix2_readfirst_u32(desc->cb4_i8[3]);
        XPtr2 x_v2 = reinterpret_cast<XPtr2>(x_i8);
        uint32_t wi = lo;
        for (; wi + 4u <= hi; wi += 4u) {
            const uint32_t w0 = hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(wi + 0u) * 64u + sub_tid);
            const uint32_t w1 = hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(wi + 1u) * 64u + sub_tid);
            const uint32_t w2 = hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(wi + 2u) * 64u + sub_tid);
            const uint32_t w3 = hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(wi + 3u) * 64u + sub_tid);
            const uint2 x0 = x_v2[wi + 0u];
            const uint2 x1 = x_v2[wi + 1u];
            const uint2 x2 = x_v2[wi + 2u];
            const uint2 x3 = x_v2[wi + 3u];
            const uint32_t ws[4] = { w0, w1, w2, w3 };
            const uint2 xs[4] = { x0, x1, x2, x3 };
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                uint32_t q0, q1;
                hix2_v5_unpack_i4_2(ws[j], cb0, cb1, cb2, cb3, q0, q1);
                acc0 = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xs[j].x), acc0);
                acc0 = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xs[j].y), acc0);
            }
        }
        for (; wi < hi; ++wi) {
            const uint32_t w = hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(wi) * 64u + sub_tid);
            uint32_t q0, q1;
            hix2_v5_unpack_i4_2(w, cb0, cb1, cb2, cb3, q0, q1);
            const uint2 x0 = x_v2[wi];
            acc0 = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(x0.x), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(x0.y), acc0);
        }
    } else if (nb == 3u) {
        const uint32_t ng = k_cols >> 5;
        const uint32_t lo = (n_splits <= 1u) ? 0u : (ng * split_idx) / n_splits;
        const uint32_t hi = (n_splits <= 1u) ? ng : (ng * (split_idx + 1u)) / n_splits;
        const uint32_t cb3_pos = desc->cb3_i8_pos;
        const uint32_t cb3_neg = desc->cb3_i8_neg;
        XPtr4 x_v4 = reinterpret_cast<XPtr4>(x_i8);
        for (uint32_t gi = lo; gi < hi; ++gi) {
            const uint32_t w0 = hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(gi * 3u + 0u) * 64u + sub_tid);
            const uint32_t w1 = hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(gi * 3u + 1u) * 64u + sub_tid);
            const uint32_t w2 = hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(gi * 3u + 2u) * 64u + sub_tid);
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
        }
    } else {
        const uint32_t nw = k_cols >> 4;
        const uint32_t lo = (n_splits <= 1u) ? 0u : (nw * split_idx) / n_splits;
        const uint32_t hi = (n_splits <= 1u) ? nw : (nw * (split_idx + 1u)) / n_splits;
        const uint32_t cb2_i8 = desc->cb2_i8;
        XPtr4 x_v4 = reinterpret_cast<XPtr4>(x_i8);
        uint32_t wi = lo;
        for (; wi + 4u <= hi; wi += 4u) {
            const uint32_t w0 = hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(wi + 0u) * 64u + sub_tid);
            const uint32_t w1 = hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(wi + 1u) * 64u + sub_tid);
            const uint32_t w2 = hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(wi + 2u) * 64u + sub_tid);
            const uint32_t w3 = hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(wi + 3u) * 64u + sub_tid);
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
            }
        }
        for (; wi < hi; ++wi) {
            const uint32_t w = hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(wi) * 64u + sub_tid);
            uint32_t q[4];
            hix2_v5_unpack_i2_4(w, cb2_i8, q);
            const uint4 x0 = x_v4[wi];
            acc0 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(x0.x), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(x0.y), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(x0.z), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(x0.w), acc0);
        }
    }
    return acc0;
}

__device__ __forceinline__ float qwen4_v5_gemv_block64(
    uint64_t x_i8_va,
    uint64_t x_sc_va,
    uint64_t desc_va,
    uint32_t g,
    uint32_t sub_tid,
    uint32_t m_base,
    uint32_t& out_row,
    bool& out_valid) {
    G_CPTR(Hix2Hi2V5Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va);
    const uint32_t r_total = desc->r_total;
    const uint32_t row = g * 64u + sub_tid;
    out_row = row;
    out_valid = (row < r_total);
    if (!out_valid) return 0.0f;

    const uint32_t k_cols = desc->k_cols;
    G_CPTR(int32_t) x_i8 = reinterpret_cast<G_CPTR(int32_t)>(
        reinterpret_cast<G_CPTR(int8_t)>(x_i8_va) + static_cast<uint64_t>(m_base) * k_cols);
    const int32_t acc0 = qwen4_v5_dot_block64_range(desc, g, x_i8, sub_tid, 0u, 1u);
    const float rs = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va)[row];
    const float xs = reinterpret_cast<G_CPTR(float)>(x_sc_va)[m_base];
    float prod = static_cast<float>(acc0) * (rs * xs);
    asm volatile("" : "+v"(prod));
    return prod;
}

__device__ __forceinline__ void qwen4_v5_gemv_f16_store(
    uint64_t x_i8_va,
    uint64_t x_sc_va,
    uint64_t desc_va,
    uint64_t out_f16_va,
    uint32_t g,
    uint32_t sub_tid,
    uint32_t m_base,
    uint64_t out_row_off_elems) {
    uint32_t row = 0u;
    bool valid = false;
    const float prod = qwen4_v5_gemv_block64(x_i8_va, x_sc_va, desc_va, g, sub_tid, m_base, row, valid);
    if (valid) {
        reinterpret_cast<G_PTR(uint16_t)>(out_f16_va)[out_row_off_elems + row] = hix2_f2h_bits(prod);
    }
}

template <uint32_t Splits, typename BodyFn>
__device__ __forceinline__ void qwen4_v5_gemv_sk_dispatch(
    uint32_t tot,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid,
    L_PTR(int32_t) s_red,
    BodyFn&& resolve_work) {
    if constexpr (Splits <= 1u) {
        const uint32_t sub_id = tid >> 6;
        const uint32_t sub_tid = tid & 63u;
        for (uint32_t gi = sub_id * mega_ctas + cta; gi < tot; gi += mega_ctas * 4u) {
            uint64_t x_i8_va = 0ull, x_sc_va = 0ull, desc_va = 0ull, out_va = 0ull, out_off = 0ull;
            uint32_t g = 0u, m_base = 0u;
            resolve_work(gi, x_i8_va, x_sc_va, desc_va, out_va, g, m_base, out_off);
            qwen4_v5_gemv_f16_store(x_i8_va, x_sc_va, desc_va, out_va, g, sub_tid, m_base, out_off);
        }
    } else if constexpr (Splits == 2u) {
        const uint32_t sub_id = tid >> 7;
        const uint32_t sk = (tid >> 6) & 1u;
        const uint32_t sub_tid = tid & 63u;
        const uint32_t sub_off = sub_id * mega_ctas;
        for (uint32_t gi0 = cta; gi0 < tot; gi0 += mega_ctas * 2u) {
            const uint32_t gi = gi0 + sub_off;
            uint64_t x_i8_va = 0ull, x_sc_va = 0ull, desc_va = 0ull, out_va = 0ull, out_off = 0ull;
            uint32_t g = 0u, m_base = 0u, row = 0u;
            bool valid = false;
            G_CPTR(Hix2Hi2V5Desc) desc = nullptr;
            int32_t part = 0;
            if (gi < tot) {
                resolve_work(gi, x_i8_va, x_sc_va, desc_va, out_va, g, m_base, out_off);
                desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va);
                row = g * 64u + sub_tid;
                valid = (row < desc->r_total);
                if (valid) {
                    G_CPTR(int32_t) x_i8 = reinterpret_cast<G_CPTR(int32_t)>(
                        reinterpret_cast<G_CPTR(int8_t)>(x_i8_va) + static_cast<uint64_t>(m_base) * desc->k_cols);
                    part = qwen4_v5_dot_block64_range(desc, g, x_i8, sub_tid, sk, 2u);
                }
            }
            s_red[tid] = part;
            __syncthreads();
            if (sk == 0u && valid) {
                const int32_t acc = s_red[tid] + s_red[tid + 64u];
                const float rs = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va)[row];
                const float xs = reinterpret_cast<G_CPTR(float)>(x_sc_va)[m_base];
                reinterpret_cast<G_PTR(uint16_t)>(out_va)[out_off + row] = hix2_v5_scale_to_f16(acc, rs, xs);
            }
            if (gi0 + mega_ctas * 2u < tot) __syncthreads();
        }
    } else {
        const uint32_t sk = tid >> 6;
        const uint32_t sub_tid = tid & 63u;
        for (uint32_t gi = cta; gi < tot; gi += mega_ctas) {
            uint64_t x_i8_va = 0ull, x_sc_va = 0ull, desc_va = 0ull, out_va = 0ull, out_off = 0ull;
            uint32_t g = 0u, m_base = 0u, row = 0u;
            bool valid = false;
            G_CPTR(Hix2Hi2V5Desc) desc = nullptr;
            int32_t part = 0;
            resolve_work(gi, x_i8_va, x_sc_va, desc_va, out_va, g, m_base, out_off);
            desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va);
            row = g * 64u + sub_tid;
            valid = (row < desc->r_total);
            if (valid) {
                G_CPTR(int32_t) x_i8 = reinterpret_cast<G_CPTR(int32_t)>(
                    reinterpret_cast<G_CPTR(int8_t)>(x_i8_va) + static_cast<uint64_t>(m_base) * desc->k_cols);
                part = qwen4_v5_dot_block64_range(desc, g, x_i8, sub_tid, sk, 4u);
            }
            s_red[tid] = part;
            __syncthreads();
            if (sk == 0u && valid) {
                const int32_t acc = s_red[sub_tid] + s_red[64u + sub_tid] + s_red[128u + sub_tid] + s_red[192u + sub_tid];
                const float rs = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va)[row];
                const float xs = reinterpret_cast<G_CPTR(float)>(x_sc_va)[m_base];
                reinterpret_cast<G_PTR(uint16_t)>(out_va)[out_off + row] = hix2_v5_scale_to_f16(acc, rs, xs);
            }
            if (gi + mega_ctas < tot) __syncthreads();
        }
    }
}

__device__ __forceinline__ void qwen4_v5_unrot128(
    uint64_t va,
    uint32_t n_cols,
    uint32_t row_off,
    bool is_f32,
    uint32_t global_wave,
    uint32_t total_waves,
    uint32_t lane) {
    qwen4_unrot128_rows(va, 1u, n_cols, n_cols, row_off, HIX2_SEED_ROW, 0ull, 0u, is_f32, global_wave, total_waves, lane);
}

__device__ __forceinline__ bool v5_quant_matches(uint64_t a_va, uint64_t b_va) {
    return qquant_matches<false>(a_va, b_va);
}

// ---------------------------------------------------------------------------
// HI2 v6 / v6.1 Wave32 Engine (M=1 and M=1..6 weight-reused)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float qwen4_v6_gemv_half_accum(
    bool allow_lds,
    G_CPTR(Hix2Hi2V6Desc) desc,
    uint32_t rt,
    int half,
    int kt_start,
    int kt_stride,
    int n_kt,
    G_CPTR(uint32_t) x_i8_x4,
    L_CPTR(int32_t) x_lds_x4,
    uint32_t lane) {
    float4 fa0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 fa1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const uint64_t bs_va = desc->blk_scale_va;
    const bool blk_per_kt = (bs_va != 0ull) && (desc->blk_k < desc->k_cols);
    const int tiles_per_blk = blk_per_kt ? static_cast<int>(desc->blk_k >> 4) : 0;
    const int n_blk_k = (blk_per_kt && tiles_per_blk > 0) ? (n_kt / tiles_per_blk) : 0;
    G_CPTR(uint16_t) blk_row_base = blk_per_kt
        ? (reinterpret_cast<G_CPTR(uint16_t)>(bs_va) + static_cast<uint64_t>(rt * 16u + static_cast<uint32_t>(half) * 8u) * static_cast<uint64_t>(n_blk_k))
        : nullptr;
    for (int kt = kt_start; kt < n_kt; kt += kt_stride) {
        uint4 xv;
        if (allow_lds) {
            xv = *reinterpret_cast<L_CPTR(uint4)>(x_lds_x4 + kt * 4);
            asm volatile("" : "+v"(xv.x));
        } else {
            xv = *reinterpret_cast<G_CPTR(uint4)>(x_i8_x4 + kt * 4);
        }
        G_CPTR(uint16_t) blk_kt = blk_per_kt ? (blk_row_base + hix2_v6_div_blk(kt, tiles_per_blk)) : nullptr;
        int slice_arg = half;
        asm volatile("" : "+s"(slice_arg));
        hix2_v6_visit_slice_soa<8, false, true>(
            desc, static_cast<int>(rt), kt, n_kt, slice_arg,
            [&](int r_sub, uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3) {
                int32_t d = 0;
                d = hix2_v6_sdot4(q0, xv.x, d);
                d = hix2_v6_sdot4(q1, xv.y, d);
                d = hix2_v6_sdot4(q2, xv.z, d);
                d = hix2_v6_sdot4(q3, xv.w, d);
                float df = static_cast<float>(d);
                if (blk_per_kt) {
                    const float bs = hix2_h_bits2f(blk_kt[static_cast<uint64_t>(r_sub) * static_cast<uint64_t>(n_blk_k)]);
                    df *= bs;
                }
                if (r_sub == 0) fa0.x += df;
                else if (r_sub == 1) fa0.y += df;
                else if (r_sub == 2) fa0.z += df;
                else if (r_sub == 3) fa0.w += df;
                else if (r_sub == 4) fa1.x += df;
                else if (r_sub == 5) fa1.y += df;
                else if (r_sub == 6) fa1.z += df;
                else fa1.w += df;
            });
    }
    uint32_t l_out = lane;
    asm volatile("" : "+v"(l_out));
    float my_row = 0.0f;
    const float v0 = hix2_wave_sum_f32(fa0.x); if (l_out == 0u) my_row = v0;
    const float v1 = hix2_wave_sum_f32(fa0.y); if (l_out == 1u) my_row = v1;
    const float v2 = hix2_wave_sum_f32(fa0.z); if (l_out == 2u) my_row = v2;
    const float v3 = hix2_wave_sum_f32(fa0.w); if (l_out == 3u) my_row = v3;
    const float v4 = hix2_wave_sum_f32(fa1.x); if (l_out == 4u) my_row = v4;
    const float v5 = hix2_wave_sum_f32(fa1.y); if (l_out == 5u) my_row = v5;
    const float v6 = hix2_wave_sum_f32(fa1.z); if (l_out == 6u) my_row = v6;
    const float v7 = hix2_wave_sum_f32(fa1.w); if (l_out == 7u) my_row = v7;
    return my_row;
}

using Qwen4V6Pre20_18 = Hix2V6Pre20_18;

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1151__)
static constexpr int kQwen4V6CoopBatch4 = 2;
static constexpr int kQwen4V6CoopBatch2 = 1;
#else
static constexpr int kQwen4V6CoopBatch4 = 4;
static constexpr int kQwen4V6CoopBatch2 = 2;
#endif

template <int BATCH_W, typename GetDesc, typename StepTileFn, typename FlushBlkFn, typename FlushTailFn>
__device__ __forceinline__ void qwen4_v6_run_coop_kt(
    GetDesc&& get_desc,
    G_CPTR(Hix2Hi2V6Desc) desc,
    uint32_t rt,
    int sk_part,
    int s_splits,
    int n_kt,
    uint32_t lane,
    StepTileFn&& step_tile,
    FlushBlkFn&& flush_blk,
    FlushTailFn&& flush_tail) {
    static_assert(BATCH_W == 1 || BATCH_W == 2 || BATCH_W == 4, "BATCH_W must be 1, 2 or 4");
    G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
    uint32_t kt_cfg = static_cast<uint32_t>(s_splits) << 4;
    uint32_t blk_rem = 0x7FFFFFFFu;
    int kt = sk_part;
    {
        const uint64_t bs_va = desc->blk_scale_va;
        const uint32_t blk_k = desc->blk_k;
        const uint32_t k_cols = desc->k_cols;
        const bool init_blk = (bs_va != 0ull) && (blk_k < k_cols) && (blk_k >= 16u);
        const int init_tpb = init_blk ? static_cast<int>(blk_k >> 4) : 0;
        const int init_nbk = (init_blk && init_tpb > 0) ? hix2_v6_div_blk(n_kt + init_tpb - 1, init_tpb) : 0;
        const bool init_split_blk = init_blk && (init_nbk >= s_splits);
        const bool init_cb3 = (desc->flags & HIX2_HI2V6_FLAG_HAS_CB3) != 0u;
        kt_cfg |= (init_split_blk ? 1u : static_cast<uint32_t>(s_splits))
            | (static_cast<uint32_t>(init_tpb & 0xFF) << 8)
            | (static_cast<uint32_t>(init_nbk & 0x3FFF) << 16)
            | (init_cb3 ? (1u << 30) : 0u);
        if (init_blk) blk_rem = init_split_blk ? static_cast<uint32_t>(init_tpb) : 1u;
        if (init_split_blk) kt = sk_part * init_tpb;
    }
    asm volatile("" : "+v"(kt_cfg));
    asm volatile("" : "+v"(blk_rem));

    uint32_t v_off32 = 0u;
    uint32_t v_cid32 = 0u;
    uint32_t meta_st = 0u; // [7:0] meta_idx, [15:8] meta_lim
    asm volatile("" : "+v"(meta_st));

    #pragma nounroll
    while (kt < n_kt) {
        const int kt_inc = static_cast<int>(kt_cfg & 0xFu);
        const int sp = static_cast<int>((kt_cfg >> 4) & 0xFu);
        const int tpb = static_cast<int>((kt_cfg >> 8) & 0xFFu);
        const bool has_cb3_b = (kt_cfg & (1u << 30)) != 0u;
        int meta_idx = static_cast<int>(meta_st & 0xFFu);
        int meta_lim = static_cast<int>((meta_st >> 8) & 0xFFu);

        if (meta_idx >= meta_lim) {
            int kt_ln = kt + static_cast<int>(lane) * kt_inc;
            if (kt_inc == 1 && tpb > 0) {
                if (tpb <= 32 && ((tpb & (tpb - 1)) == 0)) {
                    const int sh = __ffs(tpb) - 1;
                    meta_lim = 32;
                    const int blk_i = static_cast<int>(lane) >> sh;
                    const int in_blk = static_cast<int>(lane) & (tpb - 1);
                    kt_ln = kt + blk_i * (sp * tpb) + in_blk;
                } else {
                    const int rb = static_cast<int>(blk_rem);
                    meta_lim = (rb < 32) ? rb : 32;
                    kt_ln = kt + static_cast<int>(lane);
                }
            } else {
                meta_lim = 32;
            }
            meta_idx = 0;
            const bool load_ok = (static_cast<int>(lane) < meta_lim) && (kt_ln < n_kt);
            const int tid_tile = static_cast<int>(rt) * n_kt + kt_ln;
            G_CPTR(Hix2Hi2V6Desc) md = get_desc();
            G_CPTR(uint32_t) tile_off = reinterpret_cast<G_CPTR(uint32_t)>(md->tile_off_va);
            G_CPTR(uint8_t) tile_cid = reinterpret_cast<G_CPTR(uint8_t)>(md->tile_cid_va);
            v_off32 = load_ok ? tile_off[tid_tile] : 0u;
            v_cid32 = load_ok ? static_cast<uint32_t>(tile_cid[tid_tile]) : 0u;
        }

        int b_cnt = 1;
        if constexpr (BATCH_W == 1) {
            const uint32_t mlane = static_cast<uint32_t>(meta_idx);
            const uint32_t toff = hix2_readfirst_u32(hix2_v6_shfl_u32(v_off32, mlane));
            const int cid_t = static_cast<int>(hix2_readfirst_u32(hix2_v6_shfl_u32(v_cid32, mlane)));
            uint32_t q0 = 0u, q1 = 0u;
            hix2_v6_decode_tile_coop_w32_fn<false>(
                get_desc, has_cb3_b, codes + toff, cid_t, lane, q0, q1);
            step_tile(kt, q0, q1);
        } else {
            int seg_cnt = meta_lim - meta_idx;
            if (static_cast<int>(blk_rem) < seg_cnt) seg_cnt = static_cast<int>(blk_rem);
            if (kt_inc == 1 && (n_kt - kt) < seg_cnt) seg_cnt = n_kt - kt;
            const uint32_t seg_mask = (seg_cnt >= 32) ? 0xFFFFFFFFu : ((seg_cnt > 0) ? ((1u << seg_cnt) - 1u) : 0u);
            const uint32_t fast_mask = __ballot((v_cid32 == 20u) || (v_cid32 == 18u && !has_cb3_b));
            const uint32_t is20_mask = __ballot(v_cid32 == 20u);
            const uint32_t fast_sub = (fast_mask >> meta_idx) & seg_mask;
            const uint32_t is20_sub = (is20_mask >> meta_idx) & seg_mask;
            const bool all_fast_seg = (BATCH_W == 4) && (seg_cnt >= 2) && ((seg_cnt & 1) == 0) && (fast_sub == seg_mask);

            if constexpr (BATCH_W == 4) {
                if (all_fast_seg) {
                    b_cnt = seg_cnt;
                    Qwen4V6Pre20_18 pre;
                    pre.init(lane);
                    const bool h_lane = (lane & 1u) != 0u;
                    const bool alt_20_18 = (is20_sub == (0x55555555u & seg_mask));

                    auto load_b2_fast = [&](int kb_s, bool f0, bool f1, uint32_t& o0, uint32_t& o1) __attribute__((always_inline)) {
                        uint32_t b_t0 = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute((meta_idx + kb_s + 0) << 2, static_cast<int>(v_off32)));
                        uint32_t b_t1 = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute((meta_idx + kb_s + 1) << 2, static_cast<int>(v_off32)));
                        asm volatile("" : "+v"(b_t0), "+v"(b_t1));
                        const size_t to0 = static_cast<size_t>(hix2_readfirst_u32(b_t0));
                        const size_t to1 = static_cast<size_t>(hix2_readfirst_u32(b_t1));
                        const uint32_t ln0 = (lane < (f0 ? 26u : 30u)) ? lane : 0u;
                        const uint32_t ln1 = (lane < (f1 ? 26u : 30u)) ? lane : 0u;
                        o0 = (codes + to0)[ln0];
                        o1 = (codes + to1)[ln1];
                    };

                    auto decode_one_fast = [&](bool f, uint32_t wa, uint32_t wb, uint32_t fr,
                                               uint32_t& q0, uint32_t& q1) __attribute__((always_inline)) {
                        const uint32_t vz = hix2_v6_vz_from_v(wa);
                        const uint32_t k0 = h_lane ? 0xBE79B1u : 0x9C08B7u;
                        const uint32_t k1 = h_lane ? 0x93FDEDu : 0x21C301u;
                        if (f) {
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

                    uint32_t pw0 = 0u, pw1 = 0u;
                    const bool init_f0 = alt_20_18 ? true : ((is20_sub & 1u) != 0u);
                    const bool init_f1 = alt_20_18 ? false : ((is20_sub & 2u) != 0u);
                    load_b2_fast(0, init_f0, init_f1, pw0, pw1);

                    #pragma nounroll
                    for (int kb = 0; kb < seg_cnt; kb += 2) {
                        const bool f0 = alt_20_18 ? true : (((is20_sub >> kb) & 1u) != 0u);
                        const bool f1 = alt_20_18 ? false : (((is20_sub >> (kb + 1)) & 1u) != 0u);
                        uint32_t wa0, wb0, fr0, wa1, wb1, fr1;
                        pre.shfl_pair(f0, pw0, f1, pw1, wa0, wb0, fr0, wa1, wb1, fr1);
                        uint32_t q00, q01, q10, q11;
                        decode_one_fast(f0, wa0, wb0, fr0, q00, q01);
                        decode_one_fast(f1, wa1, wb1, fr1, q10, q11);
                        if (kb + 2 < seg_cnt) {
                            const bool nf0 = alt_20_18 ? true : (((is20_sub >> (kb + 2)) & 1u) != 0u);
                            const bool nf1 = alt_20_18 ? false : (((is20_sub >> (kb + 3)) & 1u) != 0u);
                            load_b2_fast(kb + 2, nf0, nf1, pw0, pw1);
                        }
                        asm volatile("" : "+v"(q00), "+v"(q01), "+v"(q10), "+v"(q11));
                        step_tile(kt + kb * kt_inc, q00, q01);
                        step_tile(kt + (kb + 1) * kt_inc, q10, q11);
                    }
                }
            }
            if (!all_fast_seg) {
                if (kt_inc == 1) {
                    const int rem_kt = n_kt - kt;
                    b_cnt = (rem_kt < BATCH_W) ? rem_kt : BATCH_W;
                } else {
                    if (kt + kt_inc < n_kt) b_cnt = 2;
                    if constexpr (BATCH_W == 4) {
                        if (kt + 2 * kt_inc < n_kt) b_cnt = 3;
                        if (kt + 3 * kt_inc < n_kt) b_cnt = 4;
                    }
                }
                if (seg_cnt < b_cnt) b_cnt = seg_cnt;

                auto issue_wlo = [&](int t) __attribute__((always_inline)) -> uint32_t {
                    const uint32_t mlane = static_cast<uint32_t>(meta_idx + t);
                    const uint32_t toff_o = hix2_readfirst_u32(hix2_v6_shfl_u32(v_off32, mlane));
                    const int cid_o = static_cast<int>(hix2_readfirst_u32(hix2_v6_shfl_u32(v_cid32, mlane)));
                    const uint32_t nw_p = (cid_o == 20) ? 26u
                        : ((cid_o == 18 && !has_cb3_b) ? 30u
                        : ((static_cast<uint32_t>(cid_o) < 32u &&
                            ((((1u << 9) | (1u << 10) | (1u << 25) | (1u << 27)) >> static_cast<uint32_t>(cid_o)) & 1u) != 0u) ? 32u : 0u));
                    return (lane < nw_p) ? hix2_v6_load_u32<false>(codes + toff_o + lane) : 0u;
                };
                const uint32_t w0 = issue_wlo(0);
                const uint32_t w1 = (b_cnt > 1) ? issue_wlo(1) : 0u;
                uint32_t w2 = 0u, w3 = 0u;
                if constexpr (BATCH_W == 4) {
                    if (b_cnt > 2) w2 = issue_wlo(2);
                    if (b_cnt > 3) w3 = issue_wlo(3);
                }

                #pragma nounroll
                for (int t = 0; t < b_cnt; ++t) {
                    const uint32_t mlane = static_cast<uint32_t>(meta_idx + t);
                    const uint32_t toff = hix2_readfirst_u32(hix2_v6_shfl_u32(v_off32, mlane));
                    const int cid_t = static_cast<int>(hix2_readfirst_u32(hix2_v6_shfl_u32(v_cid32, mlane)));
                    const uint32_t w_lo = (BATCH_W == 2)
                        ? ((t == 0) ? w0 : w1)
                        : ((t == 0) ? w0 : ((t == 1) ? w1 : ((t == 2) ? w2 : w3)));
                    uint32_t q0 = 0u, q1 = 0u;
                    hix2_v6_decode_tile_coop_w32_pre_fn<false>(
                        get_desc, has_cb3_b, codes + toff, cid_t, lane, w_lo, q0, q1);
                    step_tile(kt + t * kt_inc, q0, q1);
                }
            }
        }

        const int last_kt = kt + (b_cnt - 1) * kt_inc;
        kt += b_cnt * kt_inc;
        meta_idx += b_cnt;
        meta_st = static_cast<uint32_t>(meta_idx) | (static_cast<uint32_t>(meta_lim) << 8);
        if (tpb > 0) {
            blk_rem -= static_cast<uint32_t>(b_cnt);
            if (blk_rem == 0u || kt >= n_kt) {
                const int nbk = static_cast<int>((kt_cfg >> 16) & 0x3FFFu);
                const int blk_idx = hix2_v6_div_blk(last_kt, tpb);
                G_CPTR(Hix2Hi2V6Desc) bs_desc = get_desc();
                G_CPTR(uint16_t) bs_row = reinterpret_cast<G_CPTR(uint16_t)>(bs_desc->blk_scale_va)
                    + static_cast<uint64_t>(rt * 16u + (lane >> 1)) * static_cast<uint64_t>(nbk);
                flush_blk(hix2_h_bits2f(bs_row[blk_idx]));
                blk_rem = (kt_inc == 1) ? static_cast<uint32_t>(tpb) : 1u;
                if (kt_inc == 1 && sp > 1) kt += (sp - 1) * tpb;
            }
        } else if (kt >= n_kt) {
            flush_tail();
        }
    }
}

#ifndef HIX2_QWEN4_SHARED_INCLUDE
__shared__ struct {
    uint64_t desc_va;
    uint64_t out_va;
    uint64_t out_off;
    uint64_t x_i8_va;
    float x_sc;
    uint32_t rt_f32;
} s_v6_slot[8];

__device__ __forceinline__ float qwen4_v6_gemv_coop_accum(
    bool allow_lds,
    G_CPTR(Hix2Hi2V6Desc) desc,
    uint32_t rt,
    int sk_part,
    int s_splits,
    int n_kt,
    uint64_t x_i8_va,
    uint32_t vw,
    uint32_t lane) {
    float acc = 0.0f;
    int32_t iacc = 0;
    qwen4_v6_run_coop_kt<kQwen4V6CoopBatch4>(
        [&]() __attribute__((always_inline)) {
            return reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(s_v6_slot[vw].desc_va);
        },
        desc, rt, sk_part, s_splits, n_kt, lane,
        [&](int kt_cur, uint32_t q0, uint32_t q1) __attribute__((always_inline)) {
            const int x_off = kt_cur * 4 + static_cast<int>(lane & 1u) * 2;
            uint2 xv;
            if (allow_lds) {
                xv = *reinterpret_cast<L_CPTR(uint2)>(smem.fwht.s_xi8 + x_off);
                asm volatile("" : "+v"(xv.x));
            } else {
                xv = *reinterpret_cast<G_CPTR(uint2)>(
                    reinterpret_cast<G_CPTR(uint32_t)>(x_i8_va) + x_off);
            }
            iacc = hix2_v6_sdot4(q0, xv.x, iacc);
            iacc = hix2_v6_sdot4(q1, xv.y, iacc);
        },
        [&](float bs) __attribute__((always_inline)) {
            acc += static_cast<float>(iacc) * bs;
            iacc = 0;
        },
        [&]() __attribute__((always_inline)) {
            acc += static_cast<float>(iacc);
        });
    acc += hix2_shfl_xor_f32<1>(acc);
    return acc;
}

__device__ __forceinline__ void qwen4_v6_gemv_sk_task(
    bool active_task,
    uint32_t split_cfg,
    G_CPTR(Hix2Hi2V6Desc) desc,
    uint32_t rt,
    uint64_t x_i8_va,
    L_CPTR(int32_t) x_lds_x4,
    float x_sc_val,
    uint64_t out_va,
    uint64_t out_off,
    bool out_f32,
    uint32_t wave,
    uint32_t lane) {
    uint32_t vw = wave;
    asm volatile("" : "+v"(vw));
    uint32_t sc = split_cfg;
    asm volatile("" : "+s"(sc));
    uint32_t ln_t = lane;
    asm volatile("" : "+v"(ln_t));
    const uint32_t half = wave & 1u;
    const bool allow_lds = (sc & 0x100u) != 0u;
    if (ln_t == 0u) {
        s_v6_slot[vw].desc_va = reinterpret_cast<uint64_t>(desc);
        s_v6_slot[vw].out_va = out_va;
        s_v6_slot[vw].out_off = out_off;
        s_v6_slot[vw].x_i8_va = x_i8_va;
        s_v6_slot[vw].x_sc = x_sc_val;
        s_v6_slot[vw].rt_f32 = (active_task ? (rt & 0x3FFFFFFFu) : 0x3FFFFFFFu)
            | (out_f32 ? 0x80000000u : 0u) | (allow_lds ? 0x40000000u : 0u);
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    const uint32_t s_splits = sc & 0xFu;
    uint32_t v_sp = (sc >> 4) & 0xFu;
    asm volatile("" : "+v"(v_sp));
    const bool all_non_soa = (sc & 0x200u) != 0u;
    const bool need_cta_sync = (sc & 0x400u) != 0u;
    const uint32_t n_rt = active_task ? ((desc->r_total + 15u) >> 4) : 0u;
    const bool task_is_soa = !active_task || ((desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u);
    const uint32_t eff_splits = (!task_is_soa && !all_non_soa) ? (s_splits * 2u) : s_splits;
    const uint32_t eff_sk = task_is_soa ? v_sp : (vw & (eff_splits - 1u));
    float my_row = 0.0f;
    if (active_task && rt < n_rt) {
        const uint32_t n_kt = desc->k_cols >> 4;
        if (task_is_soa) {
            G_CPTR(uint32_t) xp = reinterpret_cast<G_CPTR(uint32_t)>(x_i8_va);
            const int kt_start = static_cast<int>((s_splits > 1u) ? (v_sp * 32u + ln_t) : ln_t);
            const int kt_stride = static_cast<int>(s_splits * 32u);
            my_row = qwen4_v6_gemv_half_accum(
                allow_lds, desc, rt, static_cast<int>(half), kt_start, kt_stride, static_cast<int>(n_kt),
                xp, x_lds_x4, ln_t);
        } else {
            my_row = qwen4_v6_gemv_coop_accum(
                allow_lds, desc, rt, static_cast<int>(eff_sk), static_cast<int>(eff_splits),
                static_cast<int>(n_kt), x_i8_va, vw, ln_t);
        }
    }
    const uint32_t lds_base = ((s_splits == 2u) ? (vw >> 2) : 0u) * 64u;
    if (need_cta_sync) {
        if (task_is_soa) {
            if (s_splits > 1u && ln_t < 8u) {
                smem.sk.s_red.f[0][lds_base + v_sp * 16u + half * 8u + ln_t] = my_row;
            }
        } else {
            if (eff_splits > 1u && (ln_t & 1u) == 0u) {
                smem.sk.s_red.f[0][64u + vw * 16u + (ln_t >> 1)] = my_row;
            }
        }
        __syncthreads();
    }
    if (task_is_soa) {
        if (ln_t >= 8u) return;
        if (s_splits > 1u) {
            if (v_sp != 0u) return;
            float sum = smem.sk.s_red.f[0][lds_base + half * 8u + ln_t] +
                        smem.sk.s_red.f[0][lds_base + 16u + half * 8u + ln_t];
            if (s_splits == 4u) {
                sum += smem.sk.s_red.f[0][lds_base + 32u + half * 8u + ln_t] +
                       smem.sk.s_red.f[0][lds_base + 48u + half * 8u + ln_t];
            }
            my_row = sum;
        }
    } else {
        if ((ln_t & 1u) != 0u) return;
        if (eff_splits > 1u) {
            if (eff_sk != 0u) return;
            float sum = my_row;
            for (uint32_t sp = 1u; sp < eff_splits; ++sp) {
                sum += smem.sk.s_red.f[0][64u + (vw + sp) * 16u + (ln_t >> 1)];
            }
            my_row = sum;
        }
    }
    const uint32_t rt_f32 = s_v6_slot[vw].rt_f32;
    const uint32_t r_rt = rt_f32 & 0x3FFFFFFFu;
    if (r_rt != 0x3FFFFFFFu) {
        G_CPTR(Hix2Hi2V6Desc) r_desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(s_v6_slot[vw].desc_va);
        const uint32_t r_nrt = (r_desc->r_total + 15u) >> 4;
        if (r_rt < r_nrt) {
            const uint32_t row = r_rt * 16u + (task_is_soa ? (half * 8u + ln_t) : (ln_t >> 1));
            if (row < r_desc->r_total) {
                const bool apply_rs = ((r_desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u) || (r_desc->rot_out <= 1u);
                const float rs = apply_rs ? reinterpret_cast<G_CPTR(float)>(r_desc->row_scale_va)[row] : 1.0f;
                const bool s_blk = (r_desc->blk_scale_va != 0ull) && (r_desc->blk_k >= r_desc->k_cols);
                const float bs = s_blk ? hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(r_desc->blk_scale_va)[row]) : 1.0f;
                float prod = my_row * (s_v6_slot[vw].x_sc * rs * bs);
                asm volatile("" : "+v"(prod));
                const uint64_t r_out = s_v6_slot[vw].out_va;
                const uint64_t r_off = s_v6_slot[vw].out_off + row;
                if ((rt_f32 & 0x80000000u) != 0u) {
                    reinterpret_cast<G_PTR(float)>(r_out)[r_off] = prod;
                } else {
                    reinterpret_cast<G_PTR(uint16_t)>(r_out)[r_off] = hix2_f2h_bits(prod);
                }
            }
        }
    }
}

template <typename Fn>
__device__ __forceinline__ void qwen4_v6_gemv_sk_dispatch(
    uint32_t v6_flags,
    L_CPTR(int32_t) lds_x_i8,
    float lds_x_sc,
    uint32_t tot_rt,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid,
    uint32_t wave,
    uint32_t lane,
    Fn&& resolve_task) {
    (void)tid;
    const bool allow_lds = ((v6_flags & 1u) != 0u);
    const bool all_non_soa = ((v6_flags & 16u) != 0u);
    const bool any_non_soa = ((v6_flags & 32u) != 0u);
    uint32_t s_splits = 4u, n_tasks = tot_rt, tasks_per_cta = 1u;
    if (all_non_soa) {
        if (tot_rt <= mega_ctas) { s_splits = 8u; n_tasks = tot_rt; tasks_per_cta = 1u; }
        else if (tot_rt <= uniform_u32(mega_ctas * 2u)) { s_splits = 4u; n_tasks = uniform_u32((tot_rt + 1u) >> 1); tasks_per_cta = 2u; }
        else if (tot_rt <= uniform_u32(mega_ctas * 4u)) { s_splits = 2u; n_tasks = uniform_u32((tot_rt + 3u) >> 2); tasks_per_cta = 4u; }
        else { s_splits = 1u; n_tasks = uniform_u32((tot_rt + 7u) >> 3); tasks_per_cta = 8u; }
    } else {
        if (tot_rt <= mega_ctas) { s_splits = 4u; n_tasks = tot_rt; tasks_per_cta = 1u; }
        else if (tot_rt <= uniform_u32(mega_ctas * 2u)) { s_splits = 2u; n_tasks = uniform_u32((tot_rt + 1u) >> 1); tasks_per_cta = 2u; }
        else { s_splits = 1u; n_tasks = uniform_u32((tot_rt + 3u) >> 2); tasks_per_cta = 4u; }
    }
    const uint32_t wave_off = (tasks_per_cta == 8u) ? wave
        : ((tasks_per_cta == 4u) ? (wave >> 1) : ((tasks_per_cta == 2u) ? (wave >> 2) : 0u));
    const uint32_t sk_part = all_non_soa
        ? (wave & (s_splits - 1u))
        : ((s_splits == 4u) ? (wave >> 1) : ((s_splits == 2u) ? ((wave >> 1) & 1u) : 0u));
    const bool need_cta_sync = (s_splits > 1u) || (any_non_soa && !all_non_soa);
    const uint32_t split_cfg = s_splits | (sk_part << 4)
        | (allow_lds ? 0x100u : 0u) | (all_non_soa ? 0x200u : 0u) | (need_cta_sync ? 0x400u : 0u)
        | (wave_off << 12) | (tasks_per_cta << 16);
    for (uint32_t gt = cta; gt < n_tasks; gt += mega_ctas) {
        const uint32_t task_i = gt * ((split_cfg >> 16) & 0xFu) + ((split_cfg >> 12) & 7u);
        const bool active_task = (task_i < tot_rt);
        uint64_t desc_va = 0ull, x_i8_va = 0ull, x_sc_va = 0ull, out_va = 0ull, out_off = 0ull;
        uint32_t x_row = 0u, rt_idx = 0u;
        bool out_f32 = false;
        G_CPTR(Hix2Hi2V6Desc) desc = nullptr;
        float x_sc = 0.0f;
        uint64_t xi_va = 0ull;
        if (active_task) {
            resolve_task(task_i, desc_va, x_i8_va, x_sc_va, x_row, out_va, out_off, out_f32, rt_idx);
            desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(desc_va);
            x_sc = ((split_cfg & 0x100u) != 0u) ? lds_x_sc : reinterpret_cast<G_CPTR(float)>(x_sc_va)[x_row];
            xi_va = ((split_cfg & 0x100u) != 0u) ? 0ull : (x_i8_va + static_cast<uint64_t>(x_row) * desc->k_cols);
        }
        qwen4_v6_gemv_sk_task(
            active_task, split_cfg, desc, rt_idx, xi_va, lds_x_i8, x_sc, out_va, out_off, out_f32, wave, lane);
        if ((split_cfg & 0x400u) != 0u && gt + mega_ctas < n_tasks) __syncthreads();
    }
}
#endif

#ifdef HIX2_QWEN4_SHARED_INCLUDE
struct V6Reduced6 {
    float v0, v1, v2, v3, v4, v5;
};

__device__ __forceinline__ float qwen4_v6_gemm_coop_1_fn(
    bool allow_lds,
    G_CPTR(Hix2Hi2V6Desc) desc,
    uint32_t rt,
    uint64_t x_i8_va,
    uint64_t xr_pack,
    int sk_part,
    int s_splits,
    int n_kt,
    uint32_t vw,
    uint32_t lane) {
    (void)vw;
    float f0 = 0.0f;
    int32_t i0 = 0;
    const uint32_t k_cols = static_cast<uint32_t>(n_kt) << 4;
    const uint32_t xr = unpack10(xr_pack, 0u);
    const uint32_t x_row_off = xr * k_cols + (lane & 1u) * 8u;
    G_CPTR(int8_t) x_i8_base = allow_lds ? nullptr : (reinterpret_cast<G_CPTR(int8_t)>(x_i8_va) + x_row_off);

    qwen4_v6_run_coop_kt<kQwen4V6CoopBatch4>(
        [&]() __attribute__((always_inline)) {
            return desc;
        },
        desc, rt, sk_part, s_splits, n_kt, lane,
        [&](int kt_cur, uint32_t q0, uint32_t q1) __attribute__((always_inline)) {
            const uint32_t kt_b = static_cast<uint32_t>(kt_cur) * 16u;
            uint2 xv;
            if (allow_lds) {
                xv = *reinterpret_cast<L_CPTR(uint2)>(reinterpret_cast<L_CPTR(int8_t)>(smem.sk.x_i8) + (x_row_off + kt_b));
                asm volatile("" : "+v"(xv.x));
            } else {
                xv = *reinterpret_cast<G_CPTR(uint2)>(x_i8_base + kt_b);
            }
            i0 = hix2_v6_sdot4(q0, xv.x, i0);
            i0 = hix2_v6_sdot4(q1, xv.y, i0);
        },
        [&](float bs) __attribute__((always_inline)) {
            f0 += static_cast<float>(i0) * bs;
            i0 = 0;
        },
        [&]() __attribute__((always_inline)) {
            f0 += static_cast<float>(i0);
        });

    return f0 + hix2_shfl_xor_f32<1>(f0);
}

__device__ __forceinline__ L_PTR(float) qwen4_v6_non_soa_tile_ptr(
    bool all_non_soa,
    uint32_t wave_idx) {
    return all_non_soa
        ? &smem.sk.v6_non_soa.tile_f32[wave_idx][0][0]
        : reinterpret_cast<L_PTR(float)>(&smem.sk.s_red.v6.tile[wave_idx][0][0]);
}

__device__ __forceinline__ V6Reduced6 qwen4_v6_gemm_coop_m_fn(
    bool allow_lds,
    bool all_non_soa,
    G_CPTR(Hix2Hi2V6Desc) desc,
    uint32_t rt,
    uint32_t m_act,
    int sk_part,
    int s_splits,
    int n_kt,
    uint32_t vw,
    uint32_t lane) {
    // Spill f0..f5 to fixed-offset wave-private LDS (v6_non_soa.tile_f32 when all_non_soa,
    // or s_red.v6.tile[vw] when mixed with SoA) so BATCH_W=2 prefetch fits <= 128 VGPRs.
    {
        L_PTR(float) f_lds = qwen4_v6_non_soa_tile_ptr(all_non_soa, vw);
        f_lds[0u * 32u + lane] = 0.0f;
        f_lds[1u * 32u + lane] = 0.0f;
        if (m_act >= 3u) f_lds[2u * 32u + lane] = 0.0f;
        if (m_act >= 4u) f_lds[3u * 32u + lane] = 0.0f;
        if (m_act >= 5u) f_lds[4u * 32u + lane] = 0.0f;
        if (m_act >= 6u) f_lds[5u * 32u + lane] = 0.0f;
    }

    int32_t i0 = 0, i1 = 0, i2 = 0, i3 = 0, i4 = 0, i5 = 0;
    const uint32_t k_cols = static_cast<uint32_t>(n_kt) << 4;
    const uint64_t l_xrp = smem.sk.m_slot[vw].xr_pack;
    const uint32_t l_m = smem.sk.m_slot[vw].m_act;
    const uint32_t half_off = (lane & 1u) * 8u;
    G_CPTR(int8_t) x_i8_base = reinterpret_cast<G_CPTR(int8_t)>(smem.sk.m_slot[vw].x_i8_va) + half_off;
    L_CPTR(int8_t) x_lds_base = reinterpret_cast<L_CPTR(int8_t)>(smem.sk.x_i8) + half_off;

    qwen4_v6_run_coop_kt<kQwen4V6CoopBatch2>(
        [&]() __attribute__((always_inline)) {
            return reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(smem.sk.m_slot[vw].desc_va);
        },
        desc, rt, sk_part, s_splits, n_kt, lane,
        [&](int kt_cur, uint32_t q0, uint32_t q1) __attribute__((always_inline)) {
            const uint32_t kt_b = static_cast<uint32_t>(kt_cur) * 16u;
            auto do_tok = [&](uint32_t xr, int32_t& acc_i) __attribute__((always_inline)) {
                const uint32_t byte_off = xr * k_cols + kt_b;
                uint2 xv;
                if (allow_lds) {
                    xv = *reinterpret_cast<L_CPTR(uint2)>(x_lds_base + byte_off);
                    asm volatile("" : "+v"(xv.x));
                } else {
                    xv = *reinterpret_cast<G_CPTR(uint2)>(x_i8_base + byte_off);
                }
                acc_i = hix2_v6_sdot4(q0, xv.x, acc_i);
                acc_i = hix2_v6_sdot4(q1, xv.y, acc_i);
            };
            do_tok(unpack10(l_xrp, 0u), i0);
            do_tok(unpack10(l_xrp, 1u), i1);
            if (l_m >= 3u) do_tok(unpack10(l_xrp, 2u), i2);
            if (l_m >= 4u) do_tok(unpack10(l_xrp, 3u), i3);
            if (l_m >= 5u) do_tok(unpack10(l_xrp, 4u), i4);
            if (l_m >= 6u) do_tok(unpack10(l_xrp, 5u), i5);
        },
        [&](float bs) __attribute__((always_inline)) {
            L_PTR(float) fl = qwen4_v6_non_soa_tile_ptr(all_non_soa, vw);
            fl[0u * 32u + lane] += static_cast<float>(i0) * bs;
            fl[1u * 32u + lane] += static_cast<float>(i1) * bs;
            if (l_m >= 3u) fl[2u * 32u + lane] += static_cast<float>(i2) * bs;
            if (l_m >= 4u) fl[3u * 32u + lane] += static_cast<float>(i3) * bs;
            if (l_m >= 5u) fl[4u * 32u + lane] += static_cast<float>(i4) * bs;
            if (l_m >= 6u) fl[5u * 32u + lane] += static_cast<float>(i5) * bs;
            i0 = 0; i1 = 0; i2 = 0; i3 = 0; i4 = 0; i5 = 0;
        },
        [&]() __attribute__((always_inline)) {
            L_PTR(float) fl = qwen4_v6_non_soa_tile_ptr(all_non_soa, vw);
            fl[0u * 32u + lane] += static_cast<float>(i0);
            fl[1u * 32u + lane] += static_cast<float>(i1);
            if (l_m >= 3u) fl[2u * 32u + lane] += static_cast<float>(i2);
            if (l_m >= 4u) fl[3u * 32u + lane] += static_cast<float>(i3);
            if (l_m >= 5u) fl[4u * 32u + lane] += static_cast<float>(i4);
            if (l_m >= 6u) fl[5u * 32u + lane] += static_cast<float>(i5);
        });

    L_CPTR(float) f_lds = qwen4_v6_non_soa_tile_ptr(all_non_soa, vw);

    const uint32_t m_end = smem.sk.m_slot[vw].m_act;
    V6Reduced6 out = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    {
        const float f0 = f_lds[0u * 32u + lane];
        out.v0 = f0 + hix2_shfl_xor_f32<1>(f0);
    }
    if (m_end >= 2u) {
        const float f1 = f_lds[1u * 32u + lane];
        out.v1 = f1 + hix2_shfl_xor_f32<1>(f1);
    }
    if (m_end >= 3u) {
        const float f2 = f_lds[2u * 32u + lane];
        out.v2 = f2 + hix2_shfl_xor_f32<1>(f2);
    }
    if (m_end >= 4u) {
        const float f3 = f_lds[3u * 32u + lane];
        out.v3 = f3 + hix2_shfl_xor_f32<1>(f3);
    }
    if (m_end >= 5u) {
        const float f4 = f_lds[4u * 32u + lane];
        out.v4 = f4 + hix2_shfl_xor_f32<1>(f4);
    }
    if (m_end >= 6u) {
        const float f5 = f_lds[5u * 32u + lane];
        out.v5 = f5 + hix2_shfl_xor_f32<1>(f5);
    }
    return out;
}

__device__ __forceinline__ V6Reduced6 qwen4_v6_gemm_rt_m_fn(
    uint32_t wave,
    int kt_start,
    int kt_stride,
    int n_kt,
    uint32_t lane) {
    float4 m0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 m1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 m2 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 m3 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 m4 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 m5 = make_float4(0.f, 0.f, 0.f, 0.f);

    for (int kt = kt_start; kt < n_kt; kt += kt_stride) {
        G_CPTR(Hix2Hi2V6Desc) cur_desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(
            hix2_uniform_u64<false>(smem.sk.m_slot[wave].desc_va));
        const int cur_rt = static_cast<int>(hix2_readfirst_u32(smem.sk.m_slot[wave].rt));
        int slice_arg = static_cast<int>(wave & 3u);
        asm volatile("" : "+s"(slice_arg));
        hix2_v6_visit_slice_soa<4, false, true>(
            cur_desc, cur_rt, kt, n_kt, slice_arg,
            [&](int r_sub, uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3) {
                smem.sk.s_red.v6.tile[wave][r_sub][lane] = make_uint4(q0, q1, q2, q3);
            });
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        const uint4 w0 = smem.sk.s_red.v6.tile[wave][0][lane];
        const uint4 w1 = smem.sk.s_red.v6.tile[wave][1][lane];
        const uint4 w2 = smem.sk.s_red.v6.tile[wave][2][lane];
        const uint4 w3 = smem.sk.s_red.v6.tile[wave][3][lane];
        G_CPTR(Hix2Hi2V6Desc) l_desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(smem.sk.m_slot[wave].desc_va);
        const uint32_t l_rt = smem.sk.m_slot[wave].rt;
        const uint32_t k_cols = l_desc->k_cols;
        const uint64_t bs_va = l_desc->blk_scale_va;
        const bool blk_per_kt = (bs_va != 0ull) && (l_desc->blk_k < k_cols);
        float bs0 = 1.0f, bs1 = 1.0f, bs2 = 1.0f, bs3 = 1.0f;
        if (blk_per_kt) {
            const int tiles_per_blk = static_cast<int>(l_desc->blk_k >> 4);
            const int n_blk_k = (tiles_per_blk > 0) ? (n_kt / tiles_per_blk) : 0;
            const uint32_t l_q = wave & 3u;
            G_CPTR(uint16_t) blk_kt = reinterpret_cast<G_CPTR(uint16_t)>(bs_va)
                + static_cast<uint64_t>(l_rt * 16u + l_q * 4u) * static_cast<uint64_t>(n_blk_k)
                + hix2_v6_div_blk(kt, tiles_per_blk);
            bs0 = hix2_h_bits2f(blk_kt[0]);
            bs1 = hix2_h_bits2f(blk_kt[static_cast<uint64_t>(n_blk_k)]);
            bs2 = hix2_h_bits2f(blk_kt[2ull * static_cast<uint64_t>(n_blk_k)]);
            bs3 = hix2_h_bits2f(blk_kt[3ull * static_cast<uint64_t>(n_blk_k)]);
        }
        const uint32_t kt_b = static_cast<uint32_t>(kt) * 16u;
        const bool l_lds = ((smem.sk.m_slot[wave].out_f32 & 2u) != 0u);
        const uint64_t l_xrp = smem.sk.m_slot[wave].xr_pack;
        const uint32_t l_m = smem.sk.m_slot[wave].m_act;
        G_CPTR(int8_t) x_i8_base = reinterpret_cast<G_CPTR(int8_t)>(smem.sk.m_slot[wave].x_i8_va);
        L_CPTR(int8_t) x_lds_base = reinterpret_cast<L_CPTR(int8_t)>(smem.sk.x_i8);
        auto do_tok = [&](uint32_t xr, float4& acc_m) __attribute__((always_inline)) {
            const uint32_t byte_off = xr * k_cols + kt_b;
            uint4 xv;
            if (l_lds) {
                xv = *reinterpret_cast<L_CPTR(uint4)>(x_lds_base + byte_off);
                asm volatile("" : "+v"(xv.x));
            } else {
                xv = *reinterpret_cast<G_CPTR(uint4)>(x_i8_base + byte_off);
            }
            auto dot_one = [&](const uint4& wv, float bs, float& dst) __attribute__((always_inline)) {
                int32_t d = 0;
                d = hix2_v6_sdot4(wv.x, xv.x, d);
                d = hix2_v6_sdot4(wv.y, xv.y, d);
                d = hix2_v6_sdot4(wv.z, xv.z, d);
                d = hix2_v6_sdot4(wv.w, xv.w, d);
                dst += blk_per_kt ? (static_cast<float>(d) * bs) : static_cast<float>(d);
            };
            dot_one(w0, bs0, acc_m.x);
            dot_one(w1, bs1, acc_m.y);
            dot_one(w2, bs2, acc_m.z);
            dot_one(w3, bs3, acc_m.w);
        };
        do_tok(unpack10(l_xrp, 0u), m0);
        if (l_m >= 2u) do_tok(unpack10(l_xrp, 1u), m1);
        if (l_m >= 3u) do_tok(unpack10(l_xrp, 2u), m2);
        if (l_m >= 4u) do_tok(unpack10(l_xrp, 3u), m3);
        if (l_m >= 5u) do_tok(unpack10(l_xrp, 4u), m4);
        if (l_m >= 6u) do_tok(unpack10(l_xrp, 5u), m5);
    }
    uint32_t l_out = lane;
    asm volatile("" : "+v"(l_out));
    auto red4 = [&](const float4& v) __attribute__((always_inline)) -> float {
        const float r0 = hix2_wave_sum_f32(v.x);
        const float r1 = hix2_wave_sum_f32(v.y);
        const float r2 = hix2_wave_sum_f32(v.z);
        const float r3 = hix2_wave_sum_f32(v.w);
        if (l_out == 0u) return r0;
        if (l_out == 1u) return r1;
        if (l_out == 2u) return r2;
        if (l_out == 3u) return r3;
        return 0.0f;
    };
    const uint32_t m_end = smem.sk.m_slot[wave].m_act;
    V6Reduced6 out = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    out.v0 = red4(m0);
    if (m_end >= 2u) out.v1 = red4(m1);
    if (m_end >= 3u) out.v2 = red4(m2);
    if (m_end >= 4u) out.v3 = red4(m3);
    if (m_end >= 5u) out.v4 = red4(m4);
    if (m_end >= 6u) out.v5 = red4(m5);
    return out;
}

__device__ __forceinline__ void qwen4_v6_gemm_task_m(
    bool active_task,
    uint32_t split_cfg,
    uint32_t m_act,
    G_CPTR(Hix2Hi2V6Desc) desc,
    uint32_t rt,
    uint32_t wave,
    uint64_t x_i8_va,
    uint64_t x_sc_va,
    uint64_t xr_pack,
    uint64_t orr_pack,
    uint64_t out_va,
    uint64_t out_off,
    uint32_t out_stride,
    bool out_f32,
    uint32_t lane) {
    uint32_t vw = wave;
    asm volatile("" : "+v"(vw));
    uint32_t sc = split_cfg;
    asm volatile("" : "+s"(sc));
    uint32_t ln_t = lane;
    asm volatile("" : "+v"(ln_t));
    if (ln_t == 0u) {
        smem.sk.m_slot[vw].desc_va = reinterpret_cast<uint64_t>(desc);
        smem.sk.m_slot[vw].out_va = out_va;
        smem.sk.m_slot[vw].out_off = out_off;
        smem.sk.m_slot[vw].x_sc_va = x_sc_va;
        smem.sk.m_slot[vw].x_i8_va = x_i8_va;
        smem.sk.m_slot[vw].xr_pack = xr_pack;
        smem.sk.m_slot[vw].orr_pack = orr_pack;
        smem.sk.m_slot[vw].rt = active_task ? rt : 0xFFFFFFFFu;
        smem.sk.m_slot[vw].out_stride = out_stride;
        smem.sk.m_slot[vw].m_act = active_task ? m_act : 0u;
        smem.sk.m_slot[vw].out_f32 = (out_f32 ? 1u : 0u) | (((sc & 0x100u) != 0u) ? 2u : 0u);
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    uint32_t v_sp = (sc >> 4) & 0xFu;
    asm volatile("" : "+v"(v_sp));
    const uint32_t n_rt = active_task ? ((desc->r_total + 15u) >> 4) : 0u;
    const bool task_is_soa = !active_task || ((desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u);

    V6Reduced6 red = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (active_task && rt < n_rt) {
        const uint32_t n_kt = desc->k_cols >> 4;
        const uint32_t s_splits = sc & 0xFu;
        if (task_is_soa) {
            const int kt_start = static_cast<int>(v_sp * 32u + ln_t);
            const int kt_stride = static_cast<int>(s_splits * 32u);
            red = qwen4_v6_gemm_rt_m_fn(
                wave, kt_start, kt_stride, static_cast<int>(n_kt), ln_t);
        } else {
            const bool allow_lds = (sc & 0x100u) != 0u;
            const bool all_non_soa = (sc & 0x200u) != 0u;
            const uint32_t eff_splits = !all_non_soa ? (s_splits * 4u) : s_splits;
            const uint32_t eff_sk = vw & (eff_splits - 1u);
            if (m_act == 1u) {
                red.v0 = qwen4_v6_gemm_coop_1_fn(
                    allow_lds, desc, rt, x_i8_va, xr_pack,
                    static_cast<int>(eff_sk), static_cast<int>(eff_splits),
                    static_cast<int>(n_kt), vw, ln_t);
            } else {
                red = qwen4_v6_gemm_coop_m_fn(
                    allow_lds, all_non_soa, desc, rt, m_act,
                    static_cast<int>(eff_sk), static_cast<int>(eff_splits),
                    static_cast<int>(n_kt), vw, ln_t);
            }
        }
    }
    if ((sc & 0x400u) != 0u) {
        const uint32_t s_splits_p = sc & 0xFu;
        const bool all_non_soa_p = (sc & 0x200u) != 0u;
        const uint32_t eff_splits_p = (!task_is_soa && !all_non_soa_p) ? (s_splits_p * 4u) : s_splits_p;
        const uint32_t eff_sk_p = task_is_soa ? v_sp : (vw & (eff_splits_p - 1u));
        const uint32_t m_s = smem.sk.m_slot[vw].m_act;
        if (task_is_soa) {
            if (s_splits_p > 1u && v_sp != 0u && ln_t < 4u && m_s > 0u) {
                const uint32_t slot = (wave & 3u) * 4u + ln_t;
                smem.sk.s_red.v6.f[0][slot] = red.v0;
                if (m_s >= 2u) smem.sk.s_red.v6.f[1][slot] = red.v1;
                if (m_s >= 3u) smem.sk.s_red.v6.f[2][slot] = red.v2;
                if (m_s >= 4u) smem.sk.s_red.v6.f[3][slot] = red.v3;
                if (m_s >= 5u) smem.sk.s_red.v6.f[4][slot] = red.v4;
                if (m_s >= 6u) smem.sk.s_red.v6.f[5][slot] = red.v5;
            }
        } else {
            if (eff_splits_p > 1u && eff_sk_p != 0u && (ln_t & 1u) == 0u && m_s > 0u) {
                L_PTR(float) dst_tile = qwen4_v6_non_soa_tile_ptr(all_non_soa_p, vw);
                const uint32_t r = ln_t >> 1;
                dst_tile[0u * 16u + r] = red.v0;
                if (m_s >= 2u) dst_tile[1u * 16u + r] = red.v1;
                if (m_s >= 3u) dst_tile[2u * 16u + r] = red.v2;
                if (m_s >= 4u) dst_tile[3u * 16u + r] = red.v3;
                if (m_s >= 5u) dst_tile[4u * 16u + r] = red.v4;
                if (m_s >= 6u) dst_tile[5u * 16u + r] = red.v5;
            }
        }
        __syncthreads();
        if (task_is_soa) {
            if (s_splits_p > 1u) {
                if (v_sp != 0u) return;
                if (ln_t < 4u && m_s > 0u) {
                    const uint32_t slot = (wave & 3u) * 4u + ln_t;
                    red.v0 += smem.sk.s_red.v6.f[0][slot];
                    if (m_s >= 2u) red.v1 += smem.sk.s_red.v6.f[1][slot];
                    if (m_s >= 3u) red.v2 += smem.sk.s_red.v6.f[2][slot];
                    if (m_s >= 4u) red.v3 += smem.sk.s_red.v6.f[3][slot];
                    if (m_s >= 5u) red.v4 += smem.sk.s_red.v6.f[4][slot];
                    if (m_s >= 6u) red.v5 += smem.sk.s_red.v6.f[5][slot];
                }
            }
        } else {
            if (eff_splits_p > 1u) {
                if (eff_sk_p != 0u) return;
                if ((ln_t & 1u) == 0u && m_s > 0u) {
                    const uint32_t r = ln_t >> 1;
                    for (uint32_t sp = 1u; sp < eff_splits_p; ++sp) {
                        L_CPTR(float) src_tile = qwen4_v6_non_soa_tile_ptr(all_non_soa_p, vw + sp);
                        red.v0 += src_tile[0u * 16u + r];
                        if (m_s >= 2u) red.v1 += src_tile[1u * 16u + r];
                        if (m_s >= 3u) red.v2 += src_tile[2u * 16u + r];
                        if (m_s >= 4u) red.v3 += src_tile[3u * 16u + r];
                        if (m_s >= 5u) red.v4 += src_tile[4u * 16u + r];
                        if (m_s >= 6u) red.v5 += src_tile[5u * 16u + r];
                    }
                }
            }
        }
    }
    const uint32_t r_rt = smem.sk.m_slot[vw].rt;
    if (r_rt == 0xFFFFFFFFu) return;
    if (task_is_soa ? (ln_t >= 4u) : ((ln_t & 1u) != 0u)) return;
    G_CPTR(Hix2Hi2V6Desc) r_desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(smem.sk.m_slot[vw].desc_va);
    const uint32_t row = r_rt * 16u + (task_is_soa ? ((wave & 3u) * 4u + ln_t) : (ln_t >> 1));
    if (row >= r_desc->r_total) return;

    const bool apply_rs = ((r_desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u) || (r_desc->rot_out <= 1u);
    const float rs = apply_rs ? reinterpret_cast<G_CPTR(float)>(r_desc->row_scale_va)[row] : 1.0f;
    const bool single_blk = (r_desc->blk_scale_va != 0ull) && (r_desc->blk_k >= r_desc->k_cols);
    const float bs = single_blk ? hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(r_desc->blk_scale_va)[row]) : 1.0f;
    const float sc_rb = rs * bs;
    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(smem.sk.m_slot[vw].x_sc_va);
    const uint64_t r_xrp = smem.sk.m_slot[vw].xr_pack;
    const uint64_t r_orp = smem.sk.m_slot[vw].orr_pack;
    const uint64_t r_out = smem.sk.m_slot[vw].out_va;
    const uint64_t r_off = smem.sk.m_slot[vw].out_off;
    const uint32_t r_stride = smem.sk.m_slot[vw].out_stride;
    const uint32_t r_m = smem.sk.m_slot[vw].m_act;
    const bool r_f32 = ((smem.sk.m_slot[vw].out_f32 & 1u) != 0u);
    auto store_tok = [&](uint32_t k, float acc_val) __attribute__((always_inline)) {
        const uint32_t xr = unpack10(r_xrp, k);
        const uint32_t orr = unpack10(r_orp, k);
        float prod = acc_val * (sc_rb * x_sc[xr]);
        asm volatile("" : "+v"(prod));
        const uint64_t dst = static_cast<uint64_t>(orr) * r_stride + r_off + row;
        if (r_f32) {
            reinterpret_cast<G_PTR(float)>(r_out)[dst] = prod;
        } else {
            reinterpret_cast<G_PTR(uint16_t)>(r_out)[dst] = hix2_f2h_bits(prod);
        }
    };
    store_tok(0u, red.v0);
    if (r_m >= 2u) store_tok(1u, red.v1);
    if (r_m >= 3u) store_tok(2u, red.v2);
    if (r_m >= 4u) store_tok(3u, red.v3);
    if (r_m >= 5u) store_tok(4u, red.v4);
    if (r_m >= 6u) store_tok(5u, red.v5);
}

template <typename Fn>
__device__ __forceinline__ void qwen4_v6_gemm_sk_dispatch(
    uint32_t v6_flags,
    uint32_t tot_rt,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t wave,
    uint32_t lane,
    Fn&& resolve_task) {
    const bool allow_lds = ((v6_flags & 2u) != 0u);
    const bool all_non_soa = ((v6_flags & 16u) != 0u);
    const bool any_non_soa = ((v6_flags & 32u) != 0u);
    uint32_t s_splits = 2u, n_iters = tot_rt, tasks_per_cta = 1u;
    if (all_non_soa) {
        if (tot_rt <= mega_ctas) { s_splits = 8u; n_iters = tot_rt; tasks_per_cta = 1u; }
        else if (tot_rt <= uniform_u32(mega_ctas * 2u)) { s_splits = 4u; n_iters = uniform_u32((tot_rt + 1u) >> 1); tasks_per_cta = 2u; }
        else if (tot_rt <= uniform_u32(mega_ctas * 4u)) { s_splits = 2u; n_iters = uniform_u32((tot_rt + 3u) >> 2); tasks_per_cta = 4u; }
        else { s_splits = 1u; n_iters = uniform_u32((tot_rt + 7u) >> 3); tasks_per_cta = 8u; }
    } else {
        if (tot_rt > mega_ctas) { s_splits = 1u; n_iters = uniform_u32((tot_rt + 1u) >> 1); tasks_per_cta = 2u; }
    }
    const uint32_t wave_off = (tasks_per_cta == 8u) ? wave
        : ((tasks_per_cta == 4u) ? (wave >> 1) : ((tasks_per_cta == 2u) ? (wave >> 2) : 0u));
    const uint32_t sk_part = all_non_soa ? (wave & (s_splits - 1u)) : ((s_splits == 2u) ? (wave >> 2) : 0u);
    const bool need_cta_sync = (s_splits > 1u) || (any_non_soa && !all_non_soa);
    const uint32_t split_cfg = s_splits | (sk_part << 4)
        | (allow_lds ? 0x100u : 0u) | (all_non_soa ? 0x200u : 0u) | (need_cta_sync ? 0x400u : 0u)
        | (wave_off << 12) | (tasks_per_cta << 16);
    for (uint32_t gt = cta; gt < n_iters; gt += mega_ctas) {
        const uint32_t task_i = gt * ((split_cfg >> 16) & 0xFu) + ((split_cfg >> 12) & 7u);
        const bool active_task = (task_i < tot_rt);
        uint64_t desc_va = 0ull, x_i8_va = 0ull, x_sc_va = 0ull, out_va = 0ull, out_off = 0ull;
        uint32_t rt_idx = 0u, out_stride = 0u, m_act = 1u;
        uint64_t xr_pack = 0ull, orr_pack = 0ull;
        bool out_f32 = false;
        if (active_task) {
            resolve_task(task_i, desc_va, x_i8_va, x_sc_va, out_va, out_stride, out_off, out_f32, rt_idx, m_act, xr_pack, orr_pack);
        }
        G_CPTR(Hix2Hi2V6Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(desc_va);
        qwen4_v6_gemm_task_m(
            active_task, split_cfg, m_act, desc, rt_idx, wave,
            x_i8_va, x_sc_va, xr_pack, orr_pack, out_va, out_off, out_stride, out_f32, lane);
        if ((split_cfg & 0x400u) != 0u && gt + mega_ctas < n_iters) __syncthreads();
    }
}

template <typename Fn>
__device__ __forceinline__ void qwen4_v6_gemm_plain8_wave_m_dispatch(
    bool allow_lds,
    uint32_t tot_rt,
    uint32_t task_off,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t wave,
    uint32_t lane,
    Fn&& resolve_task) {
    const uint32_t tot_waves = mega_ctas * static_cast<uint32_t>(kMegaWaves);
    const uint32_t g_wave = cta * static_cast<uint32_t>(kMegaWaves) + wave;
    const uint32_t tot_slices = tot_rt * 8u;
    for (uint32_t sl = g_wave; sl < tot_slices; sl += tot_waves) {
        const uint32_t task_i = task_off + (sl >> 3);
        const uint32_t slice_idx = sl & 7u;
        uint64_t desc_va = 0ull, xi8 = 0ull, xsc = 0ull, ova = 0ull, ooff = 0ull;
        uint32_t rt_idx = 0u, ostride = 0u, m_act = 1u;
        uint64_t xrp = 0ull, orp = 0ull;
        bool f32 = false;
        resolve_task(task_i, desc_va, xi8, xsc, ova, ostride, ooff, f32, rt_idx, m_act, xrp, orp);
        if (m_act == 0u) continue;
        G_CPTR(Hix2Hi2V6Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(desc_va);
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
        G_CPTR(uint4) x_g4 = reinterpret_cast<G_CPTR(uint4)>(xi8);
        const uint32_t x_off0 = unpack10(xrp, 0u) * n_kt;
        const uint32_t x_off1 = (m_act >= 2u) ? (unpack10(xrp, 1u) * n_kt) : 0u;
        const uint32_t x_off2 = (m_act >= 3u) ? (unpack10(xrp, 2u) * n_kt) : 0u;
        const uint32_t x_off3 = (m_act >= 4u) ? (unpack10(xrp, 3u) * n_kt) : 0u;
        const uint32_t x_off4 = (m_act >= 5u) ? (unpack10(xrp, 4u) * n_kt) : 0u;
        const uint32_t x_off5 = (m_act >= 6u) ? (unpack10(xrp, 5u) * n_kt) : 0u;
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
            auto accum_tok = [&](uint32_t xo, float& ra, float& rb) __attribute__((always_inline)) {
                uint4 xv;
                if (allow_lds) {
                    xv = smem.sk.x_i8[xo + kt];
                    asm volatile("" : "+v"(xv.x));
                } else {
                    xv = x_g4[xo + kt];
                }
                int32_t d0 = 0, d1 = 0;
                d0 = hix2_v6_sdot4(q00, xv.x, d0); d1 = hix2_v6_sdot4(q10, xv.x, d1);
                d0 = hix2_v6_sdot4(q01, xv.y, d0); d1 = hix2_v6_sdot4(q11, xv.y, d1);
                d0 = hix2_v6_sdot4(q02, xv.z, d0); d1 = hix2_v6_sdot4(q12, xv.z, d1);
                d0 = hix2_v6_sdot4(q03, xv.w, d0); d1 = hix2_v6_sdot4(q13, xv.w, d1);
                ra += blk_per_kt ? (static_cast<float>(d0) * bs0) : static_cast<float>(d0);
                rb += blk_per_kt ? (static_cast<float>(d1) * bs1) : static_cast<float>(d1);
            };
            accum_tok(x_off0, a0, b0);
            if (m_act >= 2u) accum_tok(x_off1, a1, b1);
            if (m_act >= 3u) accum_tok(x_off2, a2, b2);
            if (m_act >= 4u) accum_tok(x_off3, a3, b3);
            if (m_act >= 5u) accum_tok(x_off4, a4, b4);
            if (m_act >= 6u) accum_tok(x_off5, a5, b5);
        }
        a0 = hix2_wave_sum_f32(a0); b0 = hix2_wave_sum_f32(b0);
        if (m_act >= 2u) { a1 = hix2_wave_sum_f32(a1); b1 = hix2_wave_sum_f32(b1); }
        if (m_act >= 3u) { a2 = hix2_wave_sum_f32(a2); b2 = hix2_wave_sum_f32(b2); }
        if (m_act >= 4u) { a3 = hix2_wave_sum_f32(a3); b3 = hix2_wave_sum_f32(b3); }
        if (m_act >= 5u) { a4 = hix2_wave_sum_f32(a4); b4 = hix2_wave_sum_f32(b4); }
        if (m_act >= 6u) { a5 = hix2_wave_sum_f32(a5); b5 = hix2_wave_sum_f32(b5); }
        if (lane < 2u) {
            const uint32_t row = (lane == 0u) ? row0 : row1;
            if (row < r_total) {
                const bool apply_rs = ((desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u) || (desc->rot_out <= 1u);
                const float rs = apply_rs ? reinterpret_cast<G_CPTR(float)>(desc->row_scale_va)[row] : 1.0f;
                const bool single_blk = (bs_va != 0ull) && (desc->blk_k >= k_cols);
                const float bs = single_blk ? hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(bs_va)[row]) : 1.0f;
                const float sc_rb = rs * bs;
                G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(xsc);
                auto store_r = [&](uint32_t k, float ra, float rb) __attribute__((always_inline)) {
                    const uint32_t xr = unpack10(xrp, k);
                    const uint32_t orr = unpack10(orp, k);
                    const float acc_val = (lane == 0u) ? ra : rb;
                    float prod = acc_val * (sc_rb * x_sc[xr]);
                    asm volatile("" : "+v"(prod));
                    const uint64_t dst = static_cast<uint64_t>(orr) * ostride + ooff + row;
                    if (f32) {
                        reinterpret_cast<G_PTR(float)>(ova)[dst] = prod;
                    } else {
                        reinterpret_cast<G_PTR(uint16_t)>(ova)[dst] = hix2_f2h_bits(prod);
                    }
                };
                store_r(0u, a0, b0);
                if (m_act >= 2u) store_r(1u, a1, b1);
                if (m_act >= 3u) store_r(2u, a2, b2);
                if (m_act >= 4u) store_r(3u, a3, b3);
                if (m_act >= 5u) store_r(4u, a4, b4);
                if (m_act >= 6u) store_r(5u, a5, b5);
            }
        }
    }
}
#endif

#ifdef HIX2_QWEN4_SHARED_INCLUDE
// ---------------------------------------------------------------------------
// HI2 v5 Multi-Row (M <= 6) Weight-Reused Dot Engine (0 alloca, packed indices)
// ---------------------------------------------------------------------------
struct V5DotAcc6 {
    int32_t c0, c1, c2, c3, c4, c5;
};

__device__ __forceinline__ V5DotAcc6 qwen4_v5_dot_block64_range_m(
    bool allow_lds,
    uint32_t m_act,
    G_CPTR(Hix2Hi2V5Desc) desc,
    uint32_t g,
    uint64_t x_i8_va,
    uint64_t xr_pack,
    uint32_t row_in_blk,
    uint32_t split_idx,
    uint32_t n_splits) {
    V5DotAcc6 out = {0, 0, 0, 0, 0, 0};
    if (row_in_blk >= 64u || g * 64u + row_in_blk >= desc->r_total) return out;
    const uint32_t k_cols = desc->k_cols;
    G_CPTR(uint32_t) boff = reinterpret_cast<G_CPTR(uint32_t)>(desc->block_off_va);
    G_CPTR(uint8_t) bnb = reinterpret_cast<G_CPTR(uint8_t)>(desc->block_nbits_va);
    const uint32_t nb = hix2_readfirst_u32(static_cast<uint32_t>(bnb[g]));
    const uint32_t g_base = hix2_readfirst_u32(boff[g]);
    G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va) + g_base;

    auto load_x4 = [&](uint32_t m_idx, uint32_t v4_idx) __attribute__((always_inline)) -> uint4 {
        const uint32_t xr = unpack10(xr_pack, m_idx);
        const uint32_t off = xr * (k_cols >> 4) + v4_idx;
        uint4 v;
        if (allow_lds) {
            v = reinterpret_cast<L_CPTR(uint4)>(smem.sk.x_i8)[off];
            asm volatile("" : "+v"(v.x));
        } else {
            v = reinterpret_cast<G_CPTR(uint4)>(x_i8_va)[off];
        }
        return v;
    };
    auto load_x2 = [&](uint32_t m_idx, uint32_t v2_idx) __attribute__((always_inline)) -> uint2 {
        const uint32_t xr = unpack10(xr_pack, m_idx);
        const uint32_t off = xr * (k_cols >> 3) + v2_idx;
        uint2 v;
        if (allow_lds) {
            v = reinterpret_cast<L_CPTR(uint2)>(smem.sk.x_i8)[off];
            asm volatile("" : "+v"(v.x));
        } else {
            v = reinterpret_cast<G_CPTR(uint2)>(x_i8_va)[off];
        }
        return v;
    };
    auto acc_step4 = [&](uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3, uint32_t v4_idx) __attribute__((always_inline)) {
        auto run_one = [&](uint32_t m_idx, int32_t& dst) __attribute__((always_inline)) {
            const uint4 xv = load_x4(m_idx, v4_idx);
            int32_t d = dst;
            d = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xv.x), d);
            d = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xv.y), d);
            d = sdot4_i8(static_cast<int32_t>(q2), static_cast<int32_t>(xv.z), d);
            d = sdot4_i8(static_cast<int32_t>(q3), static_cast<int32_t>(xv.w), d);
            dst = d;
        };
        run_one(0u, out.c0);
        if (m_act >= 2u) run_one(1u, out.c1);
        if (m_act >= 3u) run_one(2u, out.c2);
        if (m_act >= 4u) run_one(3u, out.c3);
        if (m_act >= 5u) run_one(4u, out.c4);
        if (m_act >= 6u) run_one(5u, out.c5);
    };
    auto acc_step2 = [&](uint32_t q0, uint32_t q1, uint32_t v2_idx) __attribute__((always_inline)) {
        auto run_one = [&](uint32_t m_idx, int32_t& dst) __attribute__((always_inline)) {
            const uint2 xv = load_x2(m_idx, v2_idx);
            int32_t d = dst;
            d = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xv.x), d);
            d = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xv.y), d);
            dst = d;
        };
        run_one(0u, out.c0);
        if (m_act >= 2u) run_one(1u, out.c1);
        if (m_act >= 3u) run_one(2u, out.c2);
        if (m_act >= 4u) run_one(3u, out.c3);
        if (m_act >= 5u) run_one(4u, out.c4);
        if (m_act >= 6u) run_one(5u, out.c5);
    };

    if (nb == 2u) {
        const uint32_t nw = k_cols >> 4;
        const uint32_t lo = (n_splits <= 1u) ? 0u : (nw * split_idx) / n_splits;
        const uint32_t hi = (n_splits <= 1u) ? nw : (nw * (split_idx + 1u)) / n_splits;
        const uint32_t cb2 = desc->cb2_i8;
        G_CPTR(uint32_t) cp = codes + row_in_blk;
        for (uint32_t wi = lo; wi < hi; ++wi) {
            const uint32_t w = hix2_load_u32_slc<true>(&cp[static_cast<uint64_t>(wi) * 64u]);
            uint32_t q[4];
            hix2_v5_unpack_i2_4(w, cb2, q);
            acc_step4(q[0], q[1], q[2], q[3], wi);
        }
    } else if (nb == 3u) {
        const uint32_t ng = k_cols >> 5;
        const uint32_t lo = (n_splits <= 1u) ? 0u : (ng * split_idx) / n_splits;
        const uint32_t hi = (n_splits <= 1u) ? ng : (ng * (split_idx + 1u)) / n_splits;
        const uint32_t cb3_p = desc->cb3_i8_pos;
        const uint32_t cb3_n = desc->cb3_i8_neg;
        G_CPTR(uint32_t) cp = codes + row_in_blk;
        for (uint32_t gi = lo; gi < hi; ++gi) {
            const uint32_t w0 = hix2_load_u32_slc<true>(&cp[static_cast<uint64_t>(gi * 3u + 0u) * 64u]);
            const uint32_t w1 = hix2_load_u32_slc<true>(&cp[static_cast<uint64_t>(gi * 3u + 1u) * 64u]);
            const uint32_t w2 = hix2_load_u32_slc<true>(&cp[static_cast<uint64_t>(gi * 3u + 2u) * 64u]);
            uint32_t q[8];
            hix2_v5_unpack_i3_8(w0, w1, w2, cb3_p, cb3_n, q);
            acc_step4(q[0], q[1], q[2], q[3], gi * 2u + 0u);
            acc_step4(q[4], q[5], q[6], q[7], gi * 2u + 1u);
        }
    } else if (nb == 4u) {
        const uint32_t nw = k_cols >> 3;
        const uint32_t lo = (n_splits <= 1u) ? 0u : (nw * split_idx) / n_splits;
        const uint32_t hi = (n_splits <= 1u) ? nw : (nw * (split_idx + 1u)) / n_splits;
        const uint32_t cb0 = hix2_readfirst_u32(desc->cb4_i8[0]);
        const uint32_t cb1 = hix2_readfirst_u32(desc->cb4_i8[1]);
        const uint32_t cb2 = hix2_readfirst_u32(desc->cb4_i8[2]);
        const uint32_t cb3 = hix2_readfirst_u32(desc->cb4_i8[3]);
        G_CPTR(uint32_t) cp = codes + row_in_blk;
        for (uint32_t wi = lo; wi < hi; ++wi) {
            const uint32_t w = hix2_load_u32_slc<true>(&cp[static_cast<uint64_t>(wi) * 64u]);
            uint32_t q0, q1;
            hix2_v5_unpack_i4_2(w, cb0, cb1, cb2, cb3, q0, q1);
            acc_step2(q0, q1, wi);
        }
    } else {
        const uint32_t n_it = k_cols >> 4;
        const uint32_t lo = (n_splits <= 1u) ? 0u : (n_it * split_idx) / n_splits;
        const uint32_t hi = (n_splits <= 1u) ? n_it : (n_it * (split_idx + 1u)) / n_splits;
        G_CPTR(uint32_t) cp = codes + row_in_blk;
        for (uint32_t wi = lo; wi < hi; ++wi) {
            const uint32_t bw = wi * 4u;
            const uint32_t q0 = hix2_load_u32_slc<true>(&cp[static_cast<uint64_t>(bw + 0u) * 64u]);
            const uint32_t q1 = hix2_load_u32_slc<true>(&cp[static_cast<uint64_t>(bw + 1u) * 64u]);
            const uint32_t q2 = hix2_load_u32_slc<true>(&cp[static_cast<uint64_t>(bw + 2u) * 64u]);
            const uint32_t q3 = hix2_load_u32_slc<true>(&cp[static_cast<uint64_t>(bw + 3u) * 64u]);
            acc_step4(q0, q1, q2, q3, wi);
        }
    }
    return out;
}

__device__ __forceinline__ void qwen4_v5_gemm_task_m(
    bool active_task,
    bool allow_lds,
    uint32_t m_act,
    G_CPTR(Hix2Hi2V5Desc) desc,
    uint32_t g,
    uint32_t tid,
    uint32_t sk_part,
    uint32_t s_splits,
    uint32_t lds_slot_base,
    uint64_t x_i8_va,
    uint64_t x_sc_va,
    uint64_t xr_pack,
    uint64_t orr_pack,
    uint64_t out_va,
    uint64_t out_off,
    uint32_t out_stride,
    bool out_f32) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_in_blk = tid & 63u;
    if (lane == 0u) {
        smem.sk.m_slot[wave].desc_va = reinterpret_cast<uint64_t>(desc);
        smem.sk.m_slot[wave].out_va = out_va;
        smem.sk.m_slot[wave].out_off = out_off;
        smem.sk.m_slot[wave].x_sc_va = x_sc_va;
        smem.sk.m_slot[wave].xr_pack = xr_pack;
        smem.sk.m_slot[wave].orr_pack = orr_pack;
        smem.sk.m_slot[wave].rt = active_task ? g : 0xFFFFFFFFu;
        smem.sk.m_slot[wave].out_stride = out_stride;
        smem.sk.m_slot[wave].m_act = active_task ? m_act : 0u;
        smem.sk.m_slot[wave].out_f32 = out_f32 ? 1u : 0u;
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

    V5DotAcc6 acc = {0, 0, 0, 0, 0, 0};
    if (active_task) {
        acc = qwen4_v5_dot_block64_range_m(allow_lds, m_act, desc, g, x_i8_va, xr_pack, row_in_blk, sk_part, s_splits);
    }
    if (s_splits > 1u) {
        const uint32_t m_s = smem.sk.m_slot[wave].m_act;
        if (sk_part != 0u && m_s > 0u) {
            const uint32_t slot = lds_slot_base + (sk_part - 1u) * 64u + row_in_blk;
            smem.sk.s_red.i[0][slot] = acc.c0;
            if (m_s >= 2u) smem.sk.s_red.i[1][slot] = acc.c1;
            if (m_s >= 3u) smem.sk.s_red.i[2][slot] = acc.c2;
            if (m_s >= 4u) smem.sk.s_red.i[3][slot] = acc.c3;
            if (m_s >= 5u) smem.sk.s_red.i[4][slot] = acc.c4;
            if (m_s >= 6u) smem.sk.s_red.i[5][slot] = acc.c5;
        }
        __syncthreads();
        if (sk_part != 0u) return;
        if (m_s > 0u) {
            for (uint32_t sp = 1u; sp < s_splits; ++sp) {
                const uint32_t slot = lds_slot_base + (sp - 1u) * 64u + row_in_blk;
                acc.c0 += smem.sk.s_red.i[0][slot];
                if (m_s >= 2u) acc.c1 += smem.sk.s_red.i[1][slot];
                if (m_s >= 3u) acc.c2 += smem.sk.s_red.i[2][slot];
                if (m_s >= 4u) acc.c3 += smem.sk.s_red.i[3][slot];
                if (m_s >= 5u) acc.c4 += smem.sk.s_red.i[4][slot];
                if (m_s >= 6u) acc.c5 += smem.sk.s_red.i[5][slot];
            }
        }
    }
    const uint32_t r_g = smem.sk.m_slot[wave].rt;
    if (r_g == 0xFFFFFFFFu) return;
    G_CPTR(Hix2Hi2V5Desc) r_desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(smem.sk.m_slot[wave].desc_va);
    const uint32_t row = r_g * 64u + row_in_blk;
    if (row >= r_desc->r_total) return;
    const float rs = reinterpret_cast<G_CPTR(float)>(r_desc->row_scale_va)[row];
    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(smem.sk.m_slot[wave].x_sc_va);
    const uint64_t r_xrp = smem.sk.m_slot[wave].xr_pack;
    const uint64_t r_orp = smem.sk.m_slot[wave].orr_pack;
    const uint64_t r_out = smem.sk.m_slot[wave].out_va;
    const uint64_t r_off = smem.sk.m_slot[wave].out_off;
    const uint32_t r_stride = smem.sk.m_slot[wave].out_stride;
    const uint32_t r_m = smem.sk.m_slot[wave].m_act;
    const bool r_f32 = ((smem.sk.m_slot[wave].out_f32 & 1u) != 0u);
    auto store_tok = [&](uint32_t k, int32_t a_val) __attribute__((always_inline)) {
        const uint32_t xr = unpack10(r_xrp, k);
        const uint32_t orr = unpack10(r_orp, k);
        float prod = static_cast<float>(a_val) * (rs * x_sc[xr]);
        asm volatile("" : "+v"(prod));
        const uint64_t dst = static_cast<uint64_t>(orr) * r_stride + r_off + row;
        if (r_f32) {
            reinterpret_cast<G_PTR(float)>(r_out)[dst] = prod;
        } else {
            reinterpret_cast<G_PTR(uint16_t)>(r_out)[dst] = hix2_f2h_bits(prod);
        }
    };
    store_tok(0u, acc.c0);
    if (r_m >= 2u) store_tok(1u, acc.c1);
    if (r_m >= 3u) store_tok(2u, acc.c2);
    if (r_m >= 4u) store_tok(3u, acc.c3);
    if (r_m >= 5u) store_tok(4u, acc.c4);
    if (r_m >= 6u) store_tok(5u, acc.c5);
}

template <typename Fn>
__device__ __forceinline__ void qwen4_v5_gemm_sk_dispatch(
    bool allow_lds,
    uint32_t tot,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid,
    Fn&& resolve_task) {
    const uint32_t n4 = uniform_u32((tot + 3u) >> 2);
    const uint32_t n2 = uniform_u32((tot + 1u) >> 1);
    const uint32_t sub_id = tid >> 6;
    uint32_t n_iters = tot;
    uint32_t s_splits = 4u;
    if (n4 >= mega_ctas) {
        n_iters = n4; s_splits = 1u;
    } else if (n2 >= mega_ctas) {
        n_iters = n2; s_splits = 2u;
    }
    for (uint32_t gt = cta; gt < n_iters; gt += mega_ctas) {
        const uint32_t task_i = (s_splits == 1u) ? (gt * 4u + sub_id) : ((s_splits == 2u) ? (gt * 2u + (sub_id >> 1)) : gt);
        const bool active_task = (task_i < tot);
        const uint32_t sk_part = (s_splits == 1u) ? 0u : ((s_splits == 2u) ? (sub_id & 1u) : sub_id);
        const uint32_t slot_base = (s_splits == 2u) ? ((sub_id >> 1) * 64u) : 0u;
        uint64_t desc_va = 0ull, x_i8_va = 0ull, x_sc_va = 0ull, out_va = 0ull, out_off = 0ull;
        uint32_t g = 0u, out_stride = 0u, m_act = 1u;
        uint64_t xr_pack = 0ull, orr_pack = 0ull;
        bool out_f32 = false;
        if (active_task) {
            resolve_task(task_i, desc_va, x_i8_va, x_sc_va, out_va, out_stride, out_off, out_f32, g, m_act, xr_pack, orr_pack);
        }
        G_CPTR(Hix2Hi2V5Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va);
        qwen4_v5_gemm_task_m(
            active_task, allow_lds, m_act, desc, g, tid, sk_part, s_splits, slot_base,
            x_i8_va, x_sc_va, xr_pack, orr_pack, out_va, out_off, out_stride, out_f32);
        if (s_splits > 1u && gt + mega_ctas < n_iters) __syncthreads();
    }
}
#endif

__device__ __forceinline__ float hc_dot2_u4(uint4 a, uint4 b, float s) {
    s = hix2_dot2_u32(a.x, b.x, s);
    s = hix2_dot2_u32(a.y, b.y, s);
    s = hix2_dot2_u32(a.z, b.z, s);
    return hix2_dot2_u32(a.w, b.w, s);
}

__device__ __forceinline__ int32_t hc_wave_sum_i32(int32_t v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    return v + __shfl_xor(v, 1, 32);
}

// Reduce-scatter up to 6 int32 accumulators across a 32-lane wave in 8 shuffles.
// Result for token t in [0..m-1] lands in lane ((t&1)<<4)|((t&2)<<2)|(t&4),
// where ((lane & 3u) == 0u) and t_mine = ((lane>>4)&1)|((lane>>2)&2)|(lane&4).
__device__ __forceinline__ int32_t hc_wave_reduce6_scatter_i32(
    uint32_t eff_m,
    uint32_t lane,
    int32_t d0, int32_t d1, int32_t d2, int32_t d3, int32_t d4, int32_t d5) {
    const bool hi16 = (lane & 16u) != 0u;
    const bool hi8 = (lane & 8u) != 0u;
    const bool hi4 = (lane & 4u) != 0u;
    const int32_t p01 = (hi16 ? d1 : d0) + __shfl_xor(hi16 ? d0 : d1, 16, 32);
    int32_t p23 = 0;
    if (eff_m > 2u) p23 = (hi16 ? d3 : d2) + __shfl_xor(hi16 ? d2 : d3, 16, 32);
    int32_t p45 = 0;
    if (eff_m > 4u) p45 = (hi16 ? d5 : d4) + __shfl_xor(hi16 ? d4 : d5, 16, 32);
    const int32_t q03 = (eff_m > 2u)
        ? ((hi8 ? p23 : p01) + __shfl_xor(hi8 ? p01 : p23, 8, 32))
        : (p01 + __shfl_xor(p01, 8, 32));
    if (eff_m > 4u) p45 += __shfl_xor(p45, 8, 32);
    int32_t r_all = (eff_m > 4u)
        ? ((hi4 ? p45 : q03) + __shfl_xor(hi4 ? q03 : p45, 4, 32))
        : (q03 + __shfl_xor(q03, 4, 32));
    r_all += __shfl_xor(r_all, 2, 32);
    return r_all + __shfl_xor(r_all, 1, 32);
}

// Returns true when explicit pre-sharded HC weights are configured for TP.
template <bool IS_TP, typename StateT>
__device__ __forceinline__ bool qwen4_hc_is_presharded(
    G_CPTR(StateT) st,
    uint32_t H,
    uint32_t R_hc) {
    if constexpr (!IS_TP) {
        (void)st; (void)H; (void)R_hc;
        return false;
    } else {
        return (uniform_u32(st->hc_r_local) < R_hc) && (uniform_u32(st->hc_h_local) < H);
    }
}

template <bool IsVerify, bool IS_TP, uint32_t HcKind = 0u>
__device__ __forceinline__ void qwen4_hc_sublayer_in_unified(
    uint64_t state_va,
    L_PTR(uint32_t) lds_step_gen,
    uint32_t m_tokens,
    uint64_t norm_va,
    uint64_t down_va,
    uint64_t up_va,
    uint64_t inj_va,
    uint64_t out_va,
    bool skip_hc_norm,
    G_CPTR(Hix2Qwen4MegaLayerDesc) lay = nullptr) {
    using StateT = typename MegaStateTraits<IsVerify>::State;

    // 1. Optional hc_norm over (t, c) in [m_tokens * HC]
    if (!skip_hc_norm) {
        G_CPTR(StateT) st = uniform_st_t<IsVerify>(state_va);
        const uint32_t cta = uniform_u32(static_cast<uint32_t>(blockIdx.x));
        const uint32_t tid = phase_u32(static_cast<uint32_t>(threadIdx.x));
        const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
        hix2_qwen4_hc_norm_f16<StateT, true>(st, norm_va, m_tokens, cta, tid, mega_ctas, smem.hc.lds_red);
        mega_grid_sync<true, false, false, IsVerify, IS_TP>(state_va, lds_step_gen);
    }

    // 2. hc_down_silu_inj: s_hat[m, HCH] -> hc_u[m, R_hc] (+ optional hc_inj[m, HC])
    state_va = hix2_uniform_u64<true>(state_va);
    {
        G_CPTR(StateT) st = uniform_st_t<IsVerify>(state_va);
        const uint32_t cta = uniform_u32(static_cast<uint32_t>(blockIdx.x));
        const uint32_t tid = phase_u32(static_cast<uint32_t>(threadIdx.x));
        const uint32_t wave = tid >> 5;
        const uint32_t lane = tid & 31u;
        const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
        const uint32_t H = uniform_u32(st->hidden_size);
        const uint32_t HC = uniform_u32(st->hc_count);
        const uint32_t HCH = uniform_u32(HC * H);
        const uint32_t R_hc = uniform_u32(st->hc_lowrank);
        const float inv_hc = st->inv_hc;
        const uint32_t g_waves = mega_ctas * static_cast<uint32_t>(kMegaWaves);
        const uint32_t g_wave = cta * static_cast<uint32_t>(kMegaWaves) + wave;
        const uint32_t eff_m = IsVerify ? m_tokens : 1u;
        const bool do_shard = qwen4_hc_is_presharded<IS_TP>(st, H, R_hc);
        const uint32_t R_loc = do_shard ? uniform_u32(st->hc_r_local) : R_hc;
        const uint32_t inj_rows = (inj_va != 0ull) ? HC : 0u;
        const uint32_t n_down_rows = R_loc + inj_rows;
        const uint32_t hch_v4 = HCH >> 3;
        const uint64_t hc_u_dst_va = do_shard ? st->hc_u_shard_va : st->hc_u_va;
        const bool has_down_i8 = (HcKind != 0u) &&
            (((HcKind == 1u) ? lay->attn_hc_down_i8_va : lay->mlp_hc_down_i8_va) != 0ull) &&
            (((HcKind == 1u) ? lay->attn_hc_down_sc_va : lay->mlp_hc_down_sc_va) != 0ull) &&
            ((((HcKind == 1u) ? lay->attn_hc_down_i8_va : lay->mlp_hc_down_i8_va) & 15ull) == 0ull);
        const bool use_down_i8 = has_down_i8 && (H > 1024u) &&
                                 (st->n_routed_experts >= 64u || H > 2560u) &&
                                 ((HCH & 15u) == 0u) && (st->top_k * 2u >= HC) &&
                                 (IsVerify || ((HCH >> 4) <= 1536u)) &&
                                 (st->aux_x_sc_0_va != 0ull) && ((st->r_out_va & 15ull) == 0ull) &&
                                 ((st->s_hat_va & 15ull) == 0ull) &&
                                 ((hc_u_dst_va & 15ull) == 0ull) && (inj_va == 0ull || (inj_va & 15ull) == 0ull);
        const bool use_down_v4 = ((HCH & 7u) == 0u) && (((st->s_hat_va | down_va | hc_u_dst_va) & 15ull) == 0ull) &&
                                 (inj_va == 0ull || (inj_va & 15ull) == 0ull);
        if (use_down_i8) {
            const uint32_t hch_i8_v4 = HCH >> 4;
            auto quant_s_hat_row = [&](uint32_t t) __attribute__((always_inline)) {
                G_CPTR(uint4) s4 = reinterpret_cast<G_CPTR(uint4)>(st->s_hat_va) + static_cast<uint64_t>(t) * hch_v4;
                const bool cache_s_hat = (hch_v4 <= 1536u);
                float am = 0.0f;
                for (uint32_t p = tid; p < hch_v4; p += static_cast<uint32_t>(kMegaThreads)) {
                    const uint4 v = s4[p];
                    if (cache_s_hat) smem.hc.s_x4[p] = v;
                    const uint32_t ws[4] = { v.x, v.y, v.z, v.w };
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float a, b;
                        hix2_unpack_h2_word(ws[k], a, b);
                        am = fmaxf(am, fmaxf(fabsf(a), fabsf(b)));
                    }
                }
                am = hix2_wave_max_f32(am);
                if (lane == 0u) smem.hc.lds_red[wave] = am;
                __syncthreads();
                float tok_am = smem.hc.lds_red[0];
                #pragma unroll
                for (int w = 1; w < 8; ++w) tok_am = fmaxf(tok_am, smem.hc.lds_red[w]);
                const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
                if (tid == 0u) {
                    reinterpret_cast<G_PTR(float)>(st->aux_x_sc_0_va)[t] = tok_am * (1.0f / 127.0f);
                }
                G_PTR(uint2) out2 = reinterpret_cast<G_PTR(uint2)>(st->r_out_va) + static_cast<uint64_t>(t) * hch_v4;
                auto quant_loop = [&](auto load_v4) __attribute__((always_inline)) {
                    for (uint32_t p = tid; p < hch_v4; p += static_cast<uint32_t>(kMegaThreads)) {
                        const uint4 v = load_v4(p);
                        float a0, a1, a2, a3, a4, a5, a6, a7;
                        hix2_unpack_h2_word(v.x, a0, a1);
                        hix2_unpack_h2_word(v.y, a2, a3);
                        hix2_unpack_h2_word(v.z, a4, a5);
                        hix2_unpack_h2_word(v.w, a6, a7);
                        out2[p] = make_uint2(
                            hix2_pack_i8x4_from_f(a0, a1, a2, a3, inv),
                            hix2_pack_i8x4_from_f(a4, a5, a6, a7, inv));
                    }
                };
                if (cache_s_hat) {
                    quant_loop([&](uint32_t p) __attribute__((always_inline)) -> uint4 {
                        return smem.hc.s_x4[p];
                    });
                } else {
                    quant_loop([&](uint32_t p) __attribute__((always_inline)) -> uint4 {
                        return s4[p];
                    });
                }
            };
            auto run_hc_inj_f16 = [&](uint32_t c_start, uint32_t c_stride) __attribute__((always_inline)) {
                const uint32_t tot_inj = eff_m * HC;
                for (uint32_t tc = c_start; tc < tot_inj; tc += c_stride) {
                    const uint32_t t = tc / HC;
                    const uint32_t r = tc - t * HC;
                    G_CPTR(uint4) s4 = reinterpret_cast<G_CPTR(uint4)>(st->s_hat_va) + static_cast<uint64_t>(t) * hch_v4;
                    G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(inj_va) + static_cast<uint64_t>(r) * hch_v4;
                    float acc = 0.0f;
                    for (uint32_t p = tid; p < hch_v4; p += static_cast<uint32_t>(kMegaThreads)) {
                        acc = hc_dot2_u4(s4[p], hix2_load_u4_slc(&w4[p]), acc);
                    }
                    acc = block_sum_256(acc, smem.hc.lds_red);
                    if (tid == 0u) {
                        reinterpret_cast<G_PTR(uint16_t)>(st->hc_inj_va)[static_cast<uint64_t>(t) * HC + r] =
                            hix2_f2h_bits(hix2_round_f16_f(acc));
                    }
                    if (tc + c_stride < tot_inj) __syncthreads();
                }
            };
            const bool overlap_inj = (mega_ctas > eff_m);
            if (overlap_inj) {
                if (cta < eff_m) {
                    quant_s_hat_row(cta);
                }
            } else {
                for (uint32_t t = cta; t < eff_m; t += mega_ctas) {
                    quant_s_hat_row(t);
                    __syncthreads();
                }
            }
            if ((inj_va != 0ull) && (!overlap_inj || (cta >= eff_m))) {
                run_hc_inj_f16(
                    overlap_inj ? (cta - eff_m) : cta,
                    overlap_inj ? (mega_ctas - eff_m) : mega_ctas);
            }
            mega_grid_sync<true, false, false, IsVerify, IS_TP>(state_va, lds_step_gen);

            const bool full_lds = (!IsVerify) || (eff_m * hch_i8_v4 <= 1536u);
            if (full_lds) {
                G_CPTR(uint4) sh_i8_src = reinterpret_cast<G_CPTR(uint4)>(st->r_out_va);
                for (uint32_t p = tid; p < eff_m * hch_i8_v4; p += static_cast<uint32_t>(kMegaThreads)) {
                    smem.hc.s_x4[p] = sh_i8_src[p];
                }
                __syncthreads();
            }
            G_CPTR(uint4) d_i8_u4 = reinterpret_cast<G_CPTR(uint4)>(
                (HcKind == 1u) ? lay->attn_hc_down_i8_va : lay->mlp_hc_down_i8_va);
            G_CPTR(float) d_sc_p = reinterpret_cast<G_CPTR(float)>(
                (HcKind == 1u) ? lay->attn_hc_down_sc_va : lay->mlp_hc_down_sc_va);
            G_CPTR(float) x_sc_p = reinterpret_cast<G_CPTR(float)>(st->aux_x_sc_0_va);
            G_PTR(uint16_t) u_dst_p = reinterpret_cast<G_PTR(uint16_t)>(hc_u_dst_va);
            L_PTR(int32_t) red_i32 = reinterpret_cast<L_PTR(int32_t)>(smem.hc.s_u16);

            auto store_down_u = [&](uint32_t r_out, uint32_t t, int32_t tot) __attribute__((always_inline)) {
                const float gemv_f16 = hix2_round_f16_f(static_cast<float>(tot) * (d_sc_p[r_out] * x_sc_p[t]));
                const float y = gemv_f16 * inv_hc;
                u_dst_p[static_cast<uint64_t>(t) * R_loc + r_out] =
                    hix2_f2h_bits(y / (1.0f + hw_exp2_f32(-y * HIX2_LOG2E)));
            };

            const uint32_t t_mine_d = ((lane >> 4) & 1u) | ((lane >> 2) & 2u) | (lane & 4u);
            const bool is_t_lane_d = ((lane & 3u) == 0u) && (t_mine_d < eff_m);
            uint32_t r_base = 0u;
            #pragma nounroll
            while (r_base + mega_ctas * 2u <= R_loc) {
                const uint32_t rows_cta = (IsVerify && !full_lds)
                    ? ((r_base + mega_ctas * 2u < R_loc) ? 4u : 2u)
                    : ((r_base + mega_ctas * 4u <= R_loc) ? 4u : 2u);
                const uint32_t w_per_row = (rows_cta == 4u) ? 2u : 4u;
                const uint32_t row_in_cta = (rows_cta == 4u) ? (wave >> 1) : (wave >> 2);
                const uint32_t sub_w = (rows_cta == 4u) ? (wave & 1u) : (wave & 3u);
                const uint32_t r = r_base + row_in_cta * mega_ctas + cta;
                const bool r_valid = (r < R_loc);
                G_CPTR(uint4) w_row = d_i8_u4 + static_cast<uint64_t>(r) * hch_i8_v4;
                int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0;
                const uint32_t p_step = w_per_row * 32u;
                const uint32_t p_start = sub_w * 32u + lane;
                if (full_lds) {
                    for (uint32_t p = p_start; p < hch_i8_v4; p += p_step) {
                        const uint4 wv = hix2_load_u4_slc(&w_row[p]);
                        uint32_t xoff = p;
                        auto dot_l = [&](int32_t& acc) __attribute__((always_inline)) {
                            const uint4 xv = smem.hc.s_x4[xoff];
                            acc = hix2_v6_sdot4(wv.x, xv.x, acc);
                            acc = hix2_v6_sdot4(wv.y, xv.y, acc);
                            acc = hix2_v6_sdot4(wv.z, xv.z, acc);
                            acc = hix2_v6_sdot4(wv.w, xv.w, acc);
                            xoff += hch_i8_v4;
                        };
                        dot_l(a0);
                        if (eff_m > 1u) dot_l(a1);
                        if (eff_m > 2u) dot_l(a2);
                        if (eff_m > 3u) dot_l(a3);
                        if (eff_m > 4u) dot_l(a4);
                        if (eff_m > 5u) dot_l(a5);
                    }
                } else {
                    if constexpr (IsVerify) {
                        const uint64_t sh_i8_va_ldg = hix2_uniform_u64<true>(st->r_out_va);
                        #pragma nounroll
                        for (uint32_t k0 = 0u; k0 < hch_i8_v4; k0 += 256u) {
                            const uint32_t k_len = (k0 + 256u <= hch_i8_v4) ? 256u : (hch_i8_v4 - k0);
                            #pragma nounroll
                            for (uint32_t t = 0u; t < eff_m; ++t) {
                                G_CPTR(uint4) src_t = reinterpret_cast<G_CPTR(uint4)>(sh_i8_va_ldg) + static_cast<uint64_t>(t) * hch_i8_v4 + k0;
                                L_PTR(uint4) dst_t = smem.hc.s_x4 + t * 256u;
                                for (uint32_t pk = tid; pk < k_len; pk += static_cast<uint32_t>(kMegaThreads)) {
                                    dst_t[pk] = src_t[pk];
                                }
                            }
                            uint4 wv_cur = (r_valid && p_start < k_len) ? hix2_load_u4_slc(&w_row[k0 + p_start]) : make_uint4(0u, 0u, 0u, 0u);
                            __syncthreads();
                            if (r_valid) {
                                for (uint32_t pk = p_start; pk < k_len; pk += p_step) {
                                    uint4 wv_nxt = (pk + p_step < k_len) ? hix2_load_u4_slc(&w_row[k0 + pk + p_step]) : make_uint4(0u, 0u, 0u, 0u);
                                    auto dot_c = [&](uint32_t t, int32_t& acc) __attribute__((always_inline)) {
                                        const uint4 xv = smem.hc.s_x4[t * 256u + pk];
                                        acc = hix2_v6_sdot4(wv_cur.x, xv.x, acc);
                                        acc = hix2_v6_sdot4(wv_cur.y, xv.y, acc);
                                        acc = hix2_v6_sdot4(wv_cur.z, xv.z, acc);
                                        acc = hix2_v6_sdot4(wv_cur.w, xv.w, acc);
                                    };
                                    dot_c(0u, a0);
                                    if (eff_m > 1u) dot_c(1u, a1);
                                    if (eff_m > 2u) dot_c(2u, a2);
                                    if (eff_m > 3u) dot_c(3u, a3);
                                    if (eff_m > 4u) dot_c(4u, a4);
                                    if (eff_m > 5u) dot_c(5u, a5);
                                    wv_cur = wv_nxt;
                                }
                            }
                            if (k0 + 256u < hch_i8_v4) __syncthreads();
                        }
                    }
                }
                const int32_t r_d = hc_wave_reduce6_scatter_i32(eff_m, lane, a0, a1, a2, a3, a4, a5);
                if (is_t_lane_d && r_valid) {
                    red_i32[(row_in_cta * w_per_row + sub_w) * 6u + t_mine_d] = r_d;
                }
                __syncthreads();
                const uint32_t out_r = r_base + wave * mega_ctas + cta;
                if (wave < rows_cta && out_r < R_loc && lane < eff_m) {
                    int32_t tot = 0;
                    const uint32_t b_idx = (wave * w_per_row) * 6u + lane;
                    for (uint32_t sw = 0u; sw < w_per_row; ++sw) {
                        tot += red_i32[b_idx + sw * 6u];
                    }
                    store_down_u(out_r, lane, tot);
                }
                r_base = uniform_u32(r_base + rows_cta * mega_ctas);
                if (r_base < R_loc) __syncthreads();
            }
            #pragma nounroll
            for (uint32_t r = r_base + cta; r < R_loc; r = uniform_u32(r + mega_ctas)) {
                G_CPTR(uint4) w_row = d_i8_u4 + static_cast<uint64_t>(r) * hch_i8_v4;
                int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0;
                if (full_lds) {
                    for (uint32_t p = tid; p < hch_i8_v4; p += static_cast<uint32_t>(kMegaThreads)) {
                        const uint4 wv = hix2_load_u4_slc(&w_row[p]);
                        uint32_t xoff = p;
                        auto dot_tl = [&](int32_t& acc) __attribute__((always_inline)) {
                            const uint4 xv = smem.hc.s_x4[xoff];
                            acc = hix2_v6_sdot4(wv.x, xv.x, acc);
                            acc = hix2_v6_sdot4(wv.y, xv.y, acc);
                            acc = hix2_v6_sdot4(wv.z, xv.z, acc);
                            acc = hix2_v6_sdot4(wv.w, xv.w, acc);
                            xoff += hch_i8_v4;
                        };
                        dot_tl(a0);
                        if (eff_m > 1u) dot_tl(a1);
                        if (eff_m > 2u) dot_tl(a2);
                        if (eff_m > 3u) dot_tl(a3);
                        if (eff_m > 4u) dot_tl(a4);
                        if (eff_m > 5u) dot_tl(a5);
                    }
                } else {
                    const uint64_t sh_i8_va_ldg = hix2_uniform_u64<true>(st->r_out_va);
                    for (uint32_t p = tid; p < hch_i8_v4; p += static_cast<uint32_t>(kMegaThreads)) {
                        const uint4 wv = hix2_load_u4_slc(&w_row[p]);
                        G_CPTR(uint4) xg = reinterpret_cast<G_CPTR(uint4)>(sh_i8_va_ldg) + p;
                        auto dot_tg = [&](int32_t& acc) __attribute__((always_inline)) {
                            const uint4 xv = xg[0];
                            acc = hix2_v6_sdot4(wv.x, xv.x, acc);
                            acc = hix2_v6_sdot4(wv.y, xv.y, acc);
                            acc = hix2_v6_sdot4(wv.z, xv.z, acc);
                            acc = hix2_v6_sdot4(wv.w, xv.w, acc);
                            xg += hch_i8_v4;
                        };
                        dot_tg(a0);
                        if (eff_m > 1u) dot_tg(a1);
                        if (eff_m > 2u) dot_tg(a2);
                        if (eff_m > 3u) dot_tg(a3);
                        if (eff_m > 4u) dot_tg(a4);
                        if (eff_m > 5u) dot_tg(a5);
                    }
                }
                const int32_t r_d = hc_wave_reduce6_scatter_i32(eff_m, lane, a0, a1, a2, a3, a4, a5);
                if (is_t_lane_d) {
                    red_i32[wave * 6u + t_mine_d] = r_d;
                }
                __syncthreads();
                if (wave == 0u && lane < eff_m) {
                    int32_t tot = 0;
                    #pragma unroll
                    for (uint32_t w = 0u; w < 8u; ++w) {
                        tot += red_i32[w * 6u + lane];
                    }
                    store_down_u(r, lane, tot);
                }
                if (r + mega_ctas < R_loc) __syncthreads();
            }
        } else if (use_down_v4) {
            const uint32_t n_pairs = uniform_u32((n_down_rows + 1u) >> 1);
            bool down_handled = false;
            if constexpr (IsVerify) {
                if (eff_m > 1u && eff_m <= 6u) {
                    down_handled = true;
                    const uint64_t s_hat_va_u = uniform_u64(st->s_hat_va);
                    const uint32_t hch_v4_u = uniform_u32(hch_v4);
                    L_PTR(float) red_f = reinterpret_cast<L_PTR(float)>(smem.hc.s_x4);
                    auto write_down_row = [&](uint32_t r, uint32_t t, float sum_val) __attribute__((always_inline)) {
                        const float gemv_f16 = hix2_round_f16_f(sum_val);
                        if (r < R_loc) {
                            const float y = gemv_f16 * inv_hc;
                            reinterpret_cast<G_PTR(uint16_t)>(hc_u_dst_va)[static_cast<uint64_t>(t) * R_loc + r] =
                                hix2_f2h_bits(y / (1.0f + hw_exp2_f32(-y * HIX2_LOG2E)));
                        } else {
                            reinterpret_cast<G_PTR(uint16_t)>(st->hc_inj_va)[static_cast<uint64_t>(t) * HC + (r - R_loc)] =
                                hix2_f2h_bits(gemv_f16);
                        }
                    };
                    #pragma nounroll
                    for (uint32_t pr = cta; pr < n_pairs; pr += mega_ctas) {
                        const uint32_t half = tid >> 7;
                        const uint32_t hwave = (tid >> 5) & 3u;
                        const uint32_t hlane = tid & 31u;
                        const uint32_t r = pr * 2u + half;
                        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f, acc4 = 0.0f, acc5 = 0.0f;
                        if (r < n_down_rows) {
                            G_CPTR(uint4) w4 = (r < R_loc)
                                ? (reinterpret_cast<G_CPTR(uint4)>(down_va) + static_cast<uint64_t>(r) * hch_v4_u)
                                : (reinterpret_cast<G_CPTR(uint4)>(inj_va) + static_cast<uint64_t>(r - R_loc) * hch_v4_u);
                            G_CPTR(uint4) s4_u = reinterpret_cast<G_CPTR(uint4)>(s_hat_va_u);
                            #pragma nounroll
                            for (uint32_t p = (tid & 127u); p < hch_v4_u; p += 128u) {
                                const uint4 wv = hix2_load_u4_slc(&w4[p]);
                                G_CPTR(uint4) x4 = s4_u + p;
                                asm volatile("" : "+v"(x4));
                                acc0 = hc_dot2_u4(x4[0], wv, acc0);
                                x4 += hch_v4_u;
                                if (eff_m > 1u) { acc1 = hc_dot2_u4(x4[0], wv, acc1); x4 += hch_v4_u; }
                                if (eff_m > 2u) { acc2 = hc_dot2_u4(x4[0], wv, acc2); x4 += hch_v4_u; }
                                if (eff_m > 3u) { acc3 = hc_dot2_u4(x4[0], wv, acc3); x4 += hch_v4_u; }
                                if (eff_m > 4u) { acc4 = hc_dot2_u4(x4[0], wv, acc4); x4 += hch_v4_u; }
                                if (eff_m > 5u) { acc5 = hc_dot2_u4(x4[0], wv, acc5); x4 += hch_v4_u; }
                            }
                        }
                        acc0 = hix2_wave_sum_f32(acc0);
                        if (eff_m > 1u) acc1 = hix2_wave_sum_f32(acc1);
                        if (eff_m > 2u) acc2 = hix2_wave_sum_f32(acc2);
                        if (eff_m > 3u) acc3 = hix2_wave_sum_f32(acc3);
                        if (eff_m > 4u) acc4 = hix2_wave_sum_f32(acc4);
                        if (eff_m > 5u) acc5 = hix2_wave_sum_f32(acc5);
                        if (hlane == 0u) {
                            L_PTR(float) dst_f = red_f + (half * 4u + hwave) * 6u;
                            dst_f[0] = acc0;
                            if (eff_m > 1u) dst_f[1] = acc1;
                            if (eff_m > 2u) dst_f[2] = acc2;
                            if (eff_m > 3u) dst_f[3] = acc3;
                            if (eff_m > 4u) dst_f[4] = acc4;
                            if (eff_m > 5u) dst_f[5] = acc5;
                        }
                        __syncthreads();
                        if ((tid & 127u) == 0u && r < n_down_rows) {
                            L_CPTR(float) src_h = red_f + half * 24u;
                            // Keep epilogue in a non-unrolled loop so LLVM does not hoist
                            // 6x precomputed 64-bit output pointers (+12..16 SGPRs) across the dot loop.
                            #pragma nounroll
                            for (uint32_t t = 0u; t < eff_m; ++t) {
                                write_down_row(r, t, src_h[t] + src_h[t + 6u] + src_h[t + 12u] + src_h[t + 18u]);
                            }
                        }
                        if (pr + mega_ctas < n_pairs) __syncthreads();
                    }
                }
            }
            if (!down_handled) {
            const uint32_t lds_v4 = (hch_v4 < 1536u) ? hch_v4 : 1536u;
            for (uint32_t t = 0u; t < eff_m; ++t) {
                if (t > 0u) __syncthreads();
                G_CPTR(uint4) s4 = reinterpret_cast<G_CPTR(uint4)>(st->s_hat_va) + static_cast<uint64_t>(t) * hch_v4;
                for (uint32_t p = tid; p < lds_v4; p += static_cast<uint32_t>(kMegaThreads)) {
                    smem.hc.s_x4[p] = s4[p];
                }
                __syncthreads();
                G_PTR(uint16_t) hc_u_p = reinterpret_cast<G_PTR(uint16_t)>(hc_u_dst_va) + static_cast<uint64_t>(t) * R_loc;
                G_PTR(uint16_t) hc_inj_p = reinterpret_cast<G_PTR(uint16_t)>(st->hc_inj_va) + static_cast<uint64_t>(t) * HC;
                for (uint32_t pr = cta; pr < n_pairs; pr += mega_ctas) {
                    const uint32_t half = tid >> 7;
                    const uint32_t hwave = (tid >> 5) & 3u;
                    const uint32_t hlane = tid & 31u;
                    const uint32_t r = pr * 2u + half;
                    float acc = 0.0f;
                    if (r < n_down_rows) {
                        G_CPTR(uint4) w4 = (r < R_loc)
                            ? (reinterpret_cast<G_CPTR(uint4)>(down_va) + static_cast<uint64_t>(r) * hch_v4)
                            : (reinterpret_cast<G_CPTR(uint4)>(inj_va) + static_cast<uint64_t>(r - R_loc) * hch_v4);
                        uint32_t p = (tid & 127u);
                        for (; p < lds_v4; p += 128u) {
                            const uint4 xv = smem.hc.s_x4[p];
                            const uint4 wv = hix2_load_u4_slc(&w4[p]);
                            acc = hix2_dot2_u32(xv.x, wv.x, acc);
                            acc = hix2_dot2_u32(xv.y, wv.y, acc);
                            acc = hix2_dot2_u32(xv.z, wv.z, acc);
                            acc = hix2_dot2_u32(xv.w, wv.w, acc);
                        }
                        for (; p < hch_v4; p += 128u) {
                            const uint4 xv = s4[p];
                            const uint4 wv = hix2_load_u4_slc(&w4[p]);
                            acc = hix2_dot2_u32(xv.x, wv.x, acc);
                            acc = hix2_dot2_u32(xv.y, wv.y, acc);
                            acc = hix2_dot2_u32(xv.z, wv.z, acc);
                            acc = hix2_dot2_u32(xv.w, wv.w, acc);
                        }
                    }
                    acc = block_sum_128_half(acc, half, hwave, hlane, &smem.hc.lds_red[half * 4u]);
                    if ((tid & 127u) == 0u && r < n_down_rows) {
                        const float gemv_f16 = hix2_round_f16_f(acc);
                        if (r < R_loc) {
                            const float y = gemv_f16 * inv_hc;
                            hc_u_p[r] = hix2_f2h_bits(y / (1.0f + hw_exp2_f32(-y * HIX2_LOG2E)));
                        } else {
                            hc_inj_p[r - R_loc] = hix2_f2h_bits(gemv_f16);
                        }
                    }
                    if (pr + mega_ctas < n_pairs) __syncthreads();
                }
            }
            }
        } else {
            for (uint32_t t = 0u; t < eff_m; ++t) {
                G_CPTR(uint16_t) s_t = reinterpret_cast<G_CPTR(uint16_t)>(st->s_hat_va) + static_cast<uint64_t>(t) * HCH;
                G_PTR(uint16_t) hc_u_t = reinterpret_cast<G_PTR(uint16_t)>(hc_u_dst_va) + static_cast<uint64_t>(t) * R_loc;
                G_PTR(uint16_t) hc_inj_t = reinterpret_cast<G_PTR(uint16_t)>(st->hc_inj_va) + static_cast<uint64_t>(t) * HC;
                for (uint32_t r = g_wave; r < n_down_rows; r = uniform_u32(r + g_waves)) {
                    G_CPTR(uint16_t) w_p = (r < R_loc)
                        ? (reinterpret_cast<G_CPTR(uint16_t)>(down_va) + static_cast<uint64_t>(r) * HCH)
                        : (reinterpret_cast<G_CPTR(uint16_t)>(inj_va) + static_cast<uint64_t>(r - R_loc) * HCH);
                    float acc = 0.0f;
                    for (uint32_t c = lane; c < HCH; c += 32u) {
                        acc += hix2_h_bits2f(s_t[c]) * hix2_h_bits2f(w_p[c]);
                    }
                    acc = hix2_wave_sum_f32(acc);
                    if (lane == 0u) {
                        const float gemv_f16 = hix2_round_f16_f(acc);
                        if (r < R_loc) {
                            const float y = gemv_f16 * inv_hc;
                            hc_u_t[r] = hix2_f2h_bits(y / (1.0f + hw_exp2_f32(-y * HIX2_LOG2E)));
                        } else {
                            hc_inj_t[r - R_loc] = hix2_f2h_bits(gemv_f16);
                        }
                    }
                }
            }
        }
        mega_grid_sync<true, false, false, IsVerify, IS_TP>(state_va, lds_step_gen);
        if (do_shard) {
            if (mega_p2p_allgather_f16<IsVerify, IS_TP>(
                    state_va, lds_step_gen, st->p2p_state_va,
                    st->hc_u_shard_va, st->hc_u_va, eff_m, R_loc)) {
                return;
            }
        }
    }

    // 3. hc_up_gate_mix across (t, i) streaming up_w ONCE for m_tokens
    state_va = hix2_uniform_u64<true>(state_va);
    {
        G_CPTR(StateT) st = uniform_st_t<IsVerify>(state_va);
        const uint32_t cta = uniform_u32(static_cast<uint32_t>(blockIdx.x));
        const uint32_t tid = phase_u32(static_cast<uint32_t>(threadIdx.x));
        const uint32_t wave = tid >> 5;
        const uint32_t lane = tid & 31u;
        const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
        const uint32_t H = uniform_u32(st->hidden_size);
        const uint32_t HC = uniform_u32(st->hc_count);
        const uint32_t R_hc = uniform_u32(st->hc_lowrank);
        const float inv_hc = st->inv_hc;
        const uint32_t g_waves = mega_ctas * static_cast<uint32_t>(kMegaWaves);
        const uint32_t g_wave = cta * static_cast<uint32_t>(kMegaWaves) + wave;
        const uint32_t eff_m = IsVerify ? m_tokens : 1u;
        const bool do_shard = qwen4_hc_is_presharded<IS_TP>(st, H, R_hc);
        const uint32_t H_loc = do_shard ? uniform_u32(st->hc_h_local) : H;
        const uint32_t h_off = do_shard ? uniform_u32(st->hc_h_off) : 0u;
        const uint32_t r_v4 = R_hc >> 3;
        const uint64_t up_out_va = do_shard ? st->hc_out_shard_va : out_va;
        uint64_t up_i8_va = 0ull;
        uint64_t up_sc_va = 0ull;
        if constexpr (HcKind != 0u) {
            up_i8_va = (HcKind == 1u) ? lay->attn_hc_up_i8_va : lay->mlp_hc_up_i8_va;
            up_sc_va = (HcKind == 1u) ? lay->attn_hc_up_sc_va : lay->mlp_hc_up_sc_va;
        }
        const bool use_up_i8 = (HcKind != 0u) && (H > 1024u) &&
                               (st->n_routed_experts >= 64u || H > 2560u) &&
                               (up_i8_va != 0ull) && (up_sc_va != 0ull) &&
                               (HC == 4u) && ((R_hc & 15u) == 0u) && (R_hc <= 512u) && (eff_m <= 6u) &&
                               ((st->hc_u_va & 15ull) == 0ull) && ((up_i8_va & 15ull) == 0ull) &&
                               ((up_sc_va & 15ull) == 0ull);
        const bool can_ugm_v4 = ((R_hc & 7u) == 0u) && (r_v4 <= 1536u) &&
                                ((st->hc_u_va & 15ull) == 0ull) && ((up_va & 15ull) == 0ull);
        if (use_up_i8) {
            const uint32_t r_i8_v4 = R_hc >> 4;
            if (wave < eff_m) {
                G_CPTR(uint4) hu4 = reinterpret_cast<G_CPTR(uint4)>(st->hc_u_va) + static_cast<uint64_t>(wave) * r_v4;
                float am = 0.0f;
                for (uint32_t p = lane; p < r_v4; p += 32u) {
                    const uint4 v = hu4[p];
                    const uint32_t ws[4] = { v.x, v.y, v.z, v.w };
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float a, b;
                        hix2_unpack_h2_word(ws[k], a, b);
                        am = fmaxf(am, fmaxf(fabsf(a), fabsf(b)));
                    }
                }
                const float tok_am = hix2_wave_max_f32(am);
                const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
                if (lane == 0u) smem.hc.lds_red[wave] = tok_am * (1.0f / 127.0f);
                L_PTR(uint2) dst2 = reinterpret_cast<L_PTR(uint2)>(smem.hc.s_x4) + wave * r_v4;
                for (uint32_t p = lane; p < r_v4; p += 32u) {
                    const uint4 v = hu4[p];
                    float a0, a1, a2, a3, a4, a5, a6, a7;
                    hix2_unpack_h2_word(v.x, a0, a1);
                    hix2_unpack_h2_word(v.y, a2, a3);
                    hix2_unpack_h2_word(v.z, a4, a5);
                    hix2_unpack_h2_word(v.w, a6, a7);
                    dst2[p] = make_uint2(
                        hix2_pack_i8x4_from_f(a0, a1, a2, a3, inv),
                        hix2_pack_i8x4_from_f(a4, a5, a6, a7, inv));
                }
            }
            __syncthreads();
            G_CPTR(uint4) up_u4 = reinterpret_cast<G_CPTR(uint4)>(up_i8_va);
            G_CPTR(float) up_sc_p = reinterpret_cast<G_CPTR(float)>(up_sc_va);
            G_CPTR(uint16_t) s_hat_base = reinterpret_cast<G_CPTR(uint16_t)>(st->s_hat_va);
            G_PTR(uint16_t) out_base = reinterpret_cast<G_PTR(uint16_t)>(up_out_va);
            if constexpr (IsVerify) {
                // 2-channel half-wave: lanes 0..15 handle channel c, lanes 16..31 handle c+1.
                // Covers any r_i8_v4 <= 32 (R_hc <= 512) with p0=ll and p1=ll+16.
                const uint32_t half = lane >> 4;
                const uint32_t ll = lane & 15u;
                const uint32_t p0 = ll;
                const uint32_t p1 = ll + 16u;
                const uint32_t b1 = (ll >> 1) & 1u;
                const uint32_t b2 = (ll >> 2) & 1u;
                const uint32_t b3 = (ll >> 3) & 1u;
                const uint32_t t_mine16 = b1 ? (4u + b3) : (b2 * 2u + b3);
                const bool is_t_lane16 = ((ll & 1u) == 0u) && ((ll & 6u) != 6u) && (t_mine16 < eff_m);
                const uint32_t ch_stride_u4 = H_loc * r_i8_v4;
                const uint32_t lane_off0 = (half != 0u ? ch_stride_u4 : 0u) + p0;
                const uint32_t lane_off1 = lane_off0 + 16u;
                const bool p0_ok = (p0 < r_i8_v4);
                const bool p1_ok = (p1 < r_i8_v4);
                uint4 wv0_cur = make_uint4(0u, 0u, 0u, 0u);
                uint4 wv1_cur = make_uint4(0u, 0u, 0u, 0u);
                if (g_wave < H_loc) {
                    const uint64_t base0 = static_cast<uint64_t>(g_wave) * r_i8_v4;
                    if (p0_ok) wv0_cur = hix2_load_u4_slc(&up_u4[base0 + lane_off0]);
                    if (p1_ok) wv1_cur = hix2_load_u4_slc(&up_u4[base0 + lane_off1]);
                }
                #pragma nounroll
                for (uint32_t i = g_wave; i < H_loc; i += g_waves) {
                    float sh_pre = 0.0f;
                    if (lane < eff_m * 4u) {
                        const uint32_t pt = lane >> 2;
                        const uint32_t pc = lane & 3u;
                        sh_pre = hix2_h_bits2f(s_hat_base[(static_cast<uint64_t>(pt) * 4u + pc) * H + h_off + i]);
                    }
                    float sc_pre = 0.0f;
                    if (lane < 4u) {
                        sc_pre = up_sc_p[static_cast<uint64_t>(lane) * H_loc + i];
                    }
                    float o_lane = 0.0f;
                    const bool has_next_i = (i + g_waves < H_loc);
                    #pragma nounroll
                    for (uint32_t c = 0u; c < 4u; c += 2u) {
                        uint4 wv0_nxt = make_uint4(0u, 0u, 0u, 0u);
                        uint4 wv1_nxt = make_uint4(0u, 0u, 0u, 0u);
                        const uint32_t c_nxt = c + 2u;
                        const bool same_i = (c_nxt < 4u);
                        if (same_i || has_next_i) {
                            const uint64_t nbase =
                                static_cast<uint64_t>(same_i ? (2u * H_loc + i) : (i + g_waves)) * r_i8_v4;
                            if (p0_ok) wv0_nxt = hix2_load_u4_slc(&up_u4[nbase + lane_off0]);
                            if (p1_ok) wv1_nxt = hix2_load_u4_slc(&up_u4[nbase + lane_off1]);
                        }
                        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0, d4 = 0, d5 = 0;
                        auto dot_p = [&](const uint4 wv, uint32_t p) __attribute__((always_inline)) {
                            uint32_t xoff = p;
                            {
                                const uint4 xv = smem.hc.s_x4[xoff];
                                d0 = hix2_v6_sdot4(wv.x, xv.x, d0);
                                d0 = hix2_v6_sdot4(wv.y, xv.y, d0);
                                d0 = hix2_v6_sdot4(wv.z, xv.z, d0);
                                d0 = hix2_v6_sdot4(wv.w, xv.w, d0);
                            }
                            if (eff_m > 1u) {
                                xoff += r_i8_v4;
                                const uint4 xv = smem.hc.s_x4[xoff];
                                d1 = hix2_v6_sdot4(wv.x, xv.x, d1);
                                d1 = hix2_v6_sdot4(wv.y, xv.y, d1);
                                d1 = hix2_v6_sdot4(wv.z, xv.z, d1);
                                d1 = hix2_v6_sdot4(wv.w, xv.w, d1);
                            }
                            if (eff_m > 2u) {
                                xoff += r_i8_v4;
                                const uint4 xv = smem.hc.s_x4[xoff];
                                d2 = hix2_v6_sdot4(wv.x, xv.x, d2);
                                d2 = hix2_v6_sdot4(wv.y, xv.y, d2);
                                d2 = hix2_v6_sdot4(wv.z, xv.z, d2);
                                d2 = hix2_v6_sdot4(wv.w, xv.w, d2);
                            }
                            if (eff_m > 3u) {
                                xoff += r_i8_v4;
                                const uint4 xv = smem.hc.s_x4[xoff];
                                d3 = hix2_v6_sdot4(wv.x, xv.x, d3);
                                d3 = hix2_v6_sdot4(wv.y, xv.y, d3);
                                d3 = hix2_v6_sdot4(wv.z, xv.z, d3);
                                d3 = hix2_v6_sdot4(wv.w, xv.w, d3);
                            }
                            if (eff_m > 4u) {
                                xoff += r_i8_v4;
                                const uint4 xv = smem.hc.s_x4[xoff];
                                d4 = hix2_v6_sdot4(wv.x, xv.x, d4);
                                d4 = hix2_v6_sdot4(wv.y, xv.y, d4);
                                d4 = hix2_v6_sdot4(wv.z, xv.z, d4);
                                d4 = hix2_v6_sdot4(wv.w, xv.w, d4);
                            }
                            if (eff_m > 5u) {
                                xoff += r_i8_v4;
                                const uint4 xv = smem.hc.s_x4[xoff];
                                d5 = hix2_v6_sdot4(wv.x, xv.x, d5);
                                d5 = hix2_v6_sdot4(wv.y, xv.y, d5);
                                d5 = hix2_v6_sdot4(wv.z, xv.z, d5);
                                d5 = hix2_v6_sdot4(wv.w, xv.w, d5);
                            }
                        };
                        if (p0_ok) dot_p(wv0_cur, p0);
                        if (p1_ok) dot_p(wv1_cur, p1);
                        // 16-lane reduce-scatter (xor 8,4,2,1): token t lands in ll with
                        // b21=0: t=b2*2+b3; b1=1,b2=0: t=4+b3 (integer sums are exact).
                        const bool hi8 = (ll & 8u) != 0u;
                        const bool hi4 = (ll & 4u) != 0u;
                        const bool hi2 = (ll & 2u) != 0u;
                        const int32_t p01 = (hi8 ? d1 : d0) + __shfl_xor(hi8 ? d0 : d1, 8, 32);
                        int32_t p23 = 0;
                        if (eff_m > 2u) p23 = (hi8 ? d3 : d2) + __shfl_xor(hi8 ? d2 : d3, 8, 32);
                        int32_t p45 = 0;
                        if (eff_m > 4u) p45 = (hi8 ? d5 : d4) + __shfl_xor(hi8 ? d4 : d5, 8, 32);
                        int32_t q02 = (eff_m > 2u)
                            ? ((hi4 ? p23 : p01) + __shfl_xor(hi4 ? p01 : p23, 4, 32))
                            : (p01 + __shfl_xor(p01, 4, 32));
                        if (eff_m > 4u) p45 += __shfl_xor(p45, 4, 32);
                        int32_t r_all = (eff_m > 4u)
                            ? ((hi2 ? p45 : q02) + __shfl_xor(hi2 ? q02 : p45, 2, 32))
                            : (q02 + __shfl_xor(q02, 2, 32));
                        r_all += __shfl_xor(r_all, 1, 32);
                        const float w_sc = __shfl(sc_pre, static_cast<int>(c + half), 32);
                        const float sh_v = __shfl(sh_pre, static_cast<int>(t_mine16 * 4u + c + half), 32);
                        float sig_own = 0.0f;
                        if (is_t_lane16) {
                            const float gl = hix2_round_f16_f(static_cast<float>(r_all) * (smem.hc.lds_red[t_mine16] * w_sc));
                            sig_own = 1.0f / (1.0f + hw_exp2_f32(-gl * HIX2_LOG2E));
                        }
                        const float sig_other = __shfl_xor(sig_own, 16, 32);
                        const float sh_other = __shfl_xor(sh_v, 16, 32);
                        if (is_t_lane16 && half == 0u) {
                            o_lane += sig_own * sh_v;
                            o_lane += sig_other * sh_other;
                        }
                        wv0_cur = wv0_nxt;
                        wv1_cur = wv1_nxt;
                    }
                    if (is_t_lane16 && half == 0u) {
                        out_base[static_cast<uint64_t>(t_mine16) * H_loc + i] = hix2_f2h_bits(o_lane * inv_hc);
                    }
                }
            } else {
                uint4 wv_cur = make_uint4(0u, 0u, 0u, 0u);
                if (g_wave < H_loc && lane < r_i8_v4) {
                    wv_cur = hix2_load_u4_slc(&up_u4[static_cast<uint64_t>(g_wave) * r_i8_v4 + lane]);
                }
                const uint32_t t_mine = ((lane >> 4) & 1u) | ((lane >> 2) & 2u) | (lane & 4u);
                const bool is_t_lane = ((lane & 3u) == 0u) && (t_mine < eff_m);
                #pragma nounroll
                for (uint32_t i = g_wave; i < H_loc; i += g_waves) {
                    float sh_pre = 0.0f;
                    if (lane < eff_m * 4u) {
                        const uint32_t pt = lane >> 2;
                        const uint32_t pc = lane & 3u;
                        sh_pre = hix2_h_bits2f(s_hat_base[(static_cast<uint64_t>(pt) * 4u + pc) * H + h_off + i]);
                    }
                    float sc_pre = 0.0f;
                    if (lane < 4u) {
                        sc_pre = up_sc_p[static_cast<uint64_t>(lane) * H_loc + i];
                    }
                    float o_lane = 0.0f;
                    #pragma nounroll
                    for (uint32_t c = 0u; c < 4u; ++c) {
                        uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
                        if (lane < r_i8_v4) {
                            if (c + 1u < 4u) {
                                wv_nxt = hix2_load_u4_slc(&up_u4[(static_cast<uint64_t>(c + 1u) * H_loc + i) * r_i8_v4 + lane]);
                            } else if (i + g_waves < H_loc) {
                                wv_nxt = hix2_load_u4_slc(&up_u4[static_cast<uint64_t>(i + g_waves) * r_i8_v4 + lane]);
                            }
                        }
                        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0, d4 = 0, d5 = 0;
                        if (lane < r_i8_v4) {
                            uint32_t xoff = lane;
                            auto dot_u = [&](int32_t& acc) __attribute__((always_inline)) {
                                const uint4 xv = smem.hc.s_x4[xoff];
                                acc = hix2_v6_sdot4(wv_cur.x, xv.x, acc);
                                acc = hix2_v6_sdot4(wv_cur.y, xv.y, acc);
                                acc = hix2_v6_sdot4(wv_cur.z, xv.z, acc);
                                acc = hix2_v6_sdot4(wv_cur.w, xv.w, acc);
                                xoff += r_i8_v4;
                            };
                            dot_u(d0);
                            if (eff_m > 1u) dot_u(d1);
                            if (eff_m > 2u) dot_u(d2);
                            if (eff_m > 3u) dot_u(d3);
                            if (eff_m > 4u) dot_u(d4);
                            if (eff_m > 5u) dot_u(d5);
                        }
                        const int32_t r_all = hc_wave_reduce6_scatter_i32(eff_m, lane, d0, d1, d2, d3, d4, d5);
                        const float w_sc = __shfl(sc_pre, static_cast<int>(c), 32);
                        const float sh_v = __shfl(sh_pre, static_cast<int>((t_mine & 7u) * 4u + c), 32);
                        if (is_t_lane) {
                            const float gl = hix2_round_f16_f(static_cast<float>(r_all) * (smem.hc.lds_red[t_mine] * w_sc));
                            const float sig = 1.0f / (1.0f + hw_exp2_f32(-gl * HIX2_LOG2E));
                            o_lane += sig * sh_v;
                        }
                        wv_cur = wv_nxt;
                    }
                    if (is_t_lane) {
                        out_base[static_cast<uint64_t>(t_mine) * H_loc + i] = hix2_f2h_bits(o_lane * inv_hc);
                    }
                }
            }
        } else if (can_ugm_v4 && HC == 4u) {
            G_CPTR(uint4) hu4 = reinterpret_cast<G_CPTR(uint4)>(st->hc_u_va);
            const bool all_in_lds = (eff_m * r_v4 <= 1536u);
            if (all_in_lds) {
                for (uint32_t p = tid; p < eff_m * r_v4; p += static_cast<uint32_t>(kMegaThreads)) {
                    smem.hc.s_x4[p] = hu4[p];
                }
                __syncthreads();
            }
            G_CPTR(uint16_t) s_hat_base = reinterpret_cast<G_CPTR(uint16_t)>(st->s_hat_va);
            G_CPTR(uint4) up_u4 = reinterpret_cast<G_CPTR(uint4)>(up_va);
            G_PTR(uint16_t) out_base = reinterpret_cast<G_PTR(uint16_t)>(up_out_va);
            bool up_handled = false;
            if constexpr (IsVerify) {
                if (r_v4 == 4u && eff_m <= 6u) {
                    up_handled = true;
                    const uint32_t i_step = mega_ctas * 64u;
                    const uint32_t lane_mod = tid & 3u;
                    const uint32_t col_in_cta = tid >> 2;
                    const uint32_t p = lane_mod;
                    const uint4 xv0 = smem.hc.s_x4[p];
                    const uint4 xv1 = (m_tokens > 1u) ? smem.hc.s_x4[4u + p] : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 xv2 = (m_tokens > 2u) ? smem.hc.s_x4[8u + p] : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 xv3 = (m_tokens > 3u) ? smem.hc.s_x4[12u + p] : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 xv4 = (m_tokens > 4u) ? smem.hc.s_x4[16u + p] : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 xv5 = (m_tokens > 5u) ? smem.hc.s_x4[20u + p] : make_uint4(0u, 0u, 0u, 0u);
                    for (uint32_t i = cta * 64u + col_in_cta; i < H_loc; i += i_step) {
                        auto accum_chan = [&](uint32_t c_ch, float& d0, float& d1, float& d2, float& d3, float& d4, float& d5) __attribute__((always_inline)) {
                            const uint4 wv = hix2_load_u4_slc(&up_u4[(static_cast<uint64_t>(c_ch) * H_loc + i) * 4u + p]);
                            d0 = hc_dot2_u4(xv0, wv, d0);
                            if (m_tokens > 1u) d1 = hc_dot2_u4(xv1, wv, d1);
                            if (m_tokens > 2u) d2 = hc_dot2_u4(xv2, wv, d2);
                            if (m_tokens > 3u) d3 = hc_dot2_u4(xv3, wv, d3);
                            if (m_tokens > 4u) d4 = hc_dot2_u4(xv4, wv, d4);
                            if (m_tokens > 5u) d5 = hc_dot2_u4(xv5, wv, d5);
                        };
                        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f, o4 = 0.0f, o5 = 0.0f;
                        uint32_t sh_tok_stride_v = 4u * H;
                        asm volatile("" : "+v"(sh_tok_stride_v));
                        // Keep loop rolled and step s_hat in VGPRs so LLVM does not hoist
                        // 24 (4*t+c_ch)*2*H SGPR multiplies above the 96-SGPR 2-CTA occupancy cap.
                        #pragma nounroll
                        for (uint32_t c_ch = 0u; c_ch < 4u; ++c_ch) {
                            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, d4 = 0.0f, d5 = 0.0f;
                            accum_chan(c_ch, d0, d1, d2, d3, d4, d5);
                            // Match hix2_wave_sum4_f32 reduction order (xor 2 before xor 1) for bit-exact parity.
                            d0 += __shfl_xor(d0, 2, 32); d0 += __shfl_xor(d0, 1, 32);
                            if (m_tokens > 1u) { d1 += __shfl_xor(d1, 2, 32); d1 += __shfl_xor(d1, 1, 32); }
                            if (m_tokens > 2u) { d2 += __shfl_xor(d2, 2, 32); d2 += __shfl_xor(d2, 1, 32); }
                            if (m_tokens > 3u) { d3 += __shfl_xor(d3, 2, 32); d3 += __shfl_xor(d3, 1, 32); }
                            if (m_tokens > 4u) { d4 += __shfl_xor(d4, 2, 32); d4 += __shfl_xor(d4, 1, 32); }
                            if (m_tokens > 5u) { d5 += __shfl_xor(d5, 2, 32); d5 += __shfl_xor(d5, 1, 32); }
                            G_CPTR(uint16_t) sh_p = s_hat_base + (static_cast<uint64_t>(c_ch) * H + h_off + i);
                            auto mix_step = [&](float d) __attribute__((always_inline)) -> float {
                                const float gl = hix2_round_f16_f(d);
                                const float sig = 1.0f / (1.0f + hw_exp2_f32(-gl * HIX2_LOG2E));
                                const float sh = hix2_h_bits2f(*sh_p);
                                sh_p += sh_tok_stride_v;
                                return sig * sh;
                            };
                            o0 += mix_step(d0);
                            if (m_tokens > 1u) o1 += mix_step(d1);
                            if (m_tokens > 2u) o2 += mix_step(d2);
                            if (m_tokens > 3u) o3 += mix_step(d3);
                            if (m_tokens > 4u) o4 += mix_step(d4);
                            if (m_tokens > 5u) o5 += mix_step(d5);
                        }
                        if (lane_mod == 0u) {
                            G_PTR(uint16_t) op = out_base + i;
                            uint32_t hl_v = H_loc;
                            asm volatile("" : "+v"(hl_v));
                            *op = hix2_f2h_bits(o0 * inv_hc); op += hl_v;
                            if (m_tokens > 1u) { *op = hix2_f2h_bits(o1 * inv_hc); op += hl_v; }
                            if (m_tokens > 2u) { *op = hix2_f2h_bits(o2 * inv_hc); op += hl_v; }
                            if (m_tokens > 3u) { *op = hix2_f2h_bits(o3 * inv_hc); op += hl_v; }
                            if (m_tokens > 4u) { *op = hix2_f2h_bits(o4 * inv_hc); op += hl_v; }
                            if (m_tokens > 5u) { *op = hix2_f2h_bits(o5 * inv_hc); }
                        }
                    }
                } else if (all_in_lds && eff_m > 1u && eff_m <= 6u) {
                    up_handled = true;
                    #pragma nounroll
                    for (uint32_t i = g_wave; i < H_loc; i += g_waves) {
                        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f, o4 = 0.0f, o5 = 0.0f;
                        #pragma nounroll
                        for (uint32_t c = 0u; c < 4u; ++c) {
                            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, d4 = 0.0f, d5 = 0.0f;
                            G_CPTR(uint4) w_row = up_u4 + (static_cast<uint64_t>(c) * H_loc + i) * r_v4;
                            #pragma nounroll
                            for (uint32_t p = lane; p < r_v4; p += 32u) {
                                const uint4 wv = hix2_load_u4_slc(&w_row[p]);
                                uint32_t xoff = p;
                                auto dot_u = [&](float& acc) __attribute__((always_inline)) {
                                    acc = hc_dot2_u4(smem.hc.s_x4[xoff], wv, acc);
                                    xoff += r_v4;
                                };
                                dot_u(d0);
                                if (eff_m > 1u) dot_u(d1);
                                if (eff_m > 2u) dot_u(d2);
                                if (eff_m > 3u) dot_u(d3);
                                if (eff_m > 4u) dot_u(d4);
                                if (eff_m > 5u) dot_u(d5);
                            }
                            d0 = hix2_wave_sum_f32(d0);
                            if (eff_m > 1u) d1 = hix2_wave_sum_f32(d1);
                            if (eff_m > 2u) d2 = hix2_wave_sum_f32(d2);
                            if (eff_m > 3u) d3 = hix2_wave_sum_f32(d3);
                            if (eff_m > 4u) d4 = hix2_wave_sum_f32(d4);
                            if (eff_m > 5u) d5 = hix2_wave_sum_f32(d5);
                            if (lane == 0u) {
                                auto mix_c = [&](uint32_t t, float d) __attribute__((always_inline)) -> float {
                                    const float gl = hix2_round_f16_f(d);
                                    const float sig = 1.0f / (1.0f + hw_exp2_f32(-gl * HIX2_LOG2E));
                                    const float sh = hix2_h_bits2f(s_hat_base[(static_cast<uint64_t>(t) * 4u + c) * H + h_off + i]);
                                    return sig * sh;
                                };
                                o0 += mix_c(0u, d0);
                                if (eff_m > 1u) o1 += mix_c(1u, d1);
                                if (eff_m > 2u) o2 += mix_c(2u, d2);
                                if (eff_m > 3u) o3 += mix_c(3u, d3);
                                if (eff_m > 4u) o4 += mix_c(4u, d4);
                                if (eff_m > 5u) o5 += mix_c(5u, d5);
                            }
                        }
                        if (lane == 0u) {
                            out_base[i] = hix2_f2h_bits(o0 * inv_hc);
                            if (eff_m > 1u) out_base[static_cast<uint64_t>(1u) * H_loc + i] = hix2_f2h_bits(o1 * inv_hc);
                            if (eff_m > 2u) out_base[static_cast<uint64_t>(2u) * H_loc + i] = hix2_f2h_bits(o2 * inv_hc);
                            if (eff_m > 3u) out_base[static_cast<uint64_t>(3u) * H_loc + i] = hix2_f2h_bits(o3 * inv_hc);
                            if (eff_m > 4u) out_base[static_cast<uint64_t>(4u) * H_loc + i] = hix2_f2h_bits(o4 * inv_hc);
                            if (eff_m > 5u) out_base[static_cast<uint64_t>(5u) * H_loc + i] = hix2_f2h_bits(o5 * inv_hc);
                        }
                    }
                }
            }
            if (!up_handled) {
                for (uint32_t t = 0u; t < eff_m; ++t) {
                    if (!all_in_lds) {
                        if (t > 0u) __syncthreads();
                        for (uint32_t p = tid; p < r_v4; p += static_cast<uint32_t>(kMegaThreads)) {
                            smem.hc.s_x4[p] = hu4[static_cast<uint64_t>(t) * r_v4 + p];
                        }
                        __syncthreads();
                    }
                    const uint32_t lds_base_t = all_in_lds ? (t * r_v4) : 0u;
                    G_CPTR(uint16_t) s_hat_t = s_hat_base + static_cast<uint64_t>(t) * (HC * H) + h_off;
                    G_PTR(uint16_t) out_t = out_base + static_cast<uint64_t>(t) * H_loc;
                    for (uint32_t i = g_wave; i < H_loc; i += g_waves) {
                        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                        for (uint32_t p = lane; p < r_v4; p += 32u) {
                            const uint4 xv = smem.hc.s_x4[lds_base_t + p];
                            const uint4 wv0 = hix2_load_u4_slc(&up_u4[(0ull * H_loc + i) * r_v4 + p]);
                            const uint4 wv1 = hix2_load_u4_slc(&up_u4[(1ull * H_loc + i) * r_v4 + p]);
                            const uint4 wv2 = hix2_load_u4_slc(&up_u4[(2ull * H_loc + i) * r_v4 + p]);
                            const uint4 wv3 = hix2_load_u4_slc(&up_u4[(3ull * H_loc + i) * r_v4 + p]);
                            d0 = hix2_dot2_u32(xv.x, wv0.x, d0); d0 = hix2_dot2_u32(xv.y, wv0.y, d0);
                            d0 = hix2_dot2_u32(xv.z, wv0.z, d0); d0 = hix2_dot2_u32(xv.w, wv0.w, d0);
                            d1 = hix2_dot2_u32(xv.x, wv1.x, d1); d1 = hix2_dot2_u32(xv.y, wv1.y, d1);
                            d1 = hix2_dot2_u32(xv.z, wv1.z, d1); d1 = hix2_dot2_u32(xv.w, wv1.w, d1);
                            d2 = hix2_dot2_u32(xv.x, wv2.x, d2); d2 = hix2_dot2_u32(xv.y, wv2.y, d2);
                            d2 = hix2_dot2_u32(xv.z, wv2.z, d2); d2 = hix2_dot2_u32(xv.w, wv2.w, d2);
                            d3 = hix2_dot2_u32(xv.x, wv3.x, d3); d3 = hix2_dot2_u32(xv.y, wv3.y, d3);
                            d3 = hix2_dot2_u32(xv.z, wv3.z, d3); d3 = hix2_dot2_u32(xv.w, wv3.w, d3);
                        }
                        hix2_wave_sum4_f32(d0, d1, d2, d3);
                        if (lane == 0u) {
                            const float ds[4] = { d0, d1, d2, d3 };
                            float tv[4];
                            #pragma unroll
                            for (uint32_t c = 0u; c < 4u; ++c) {
                                const float gl = hix2_round_f16_f(ds[c]);
                                const float sig = 1.0f / (1.0f + hw_exp2_f32(-gl * HIX2_LOG2E));
                                tv[c] = sig * hix2_h_bits2f(s_hat_t[static_cast<uint64_t>(c) * H + i]);
                            }
                            const float sum_q = (((tv[0] + tv[1]) + tv[2]) + tv[3]);
                            out_t[i] = hix2_f2h_bits(sum_q * inv_hc);
                        }
                    }
                }
            }
        } else {
            for (uint32_t t = 0u; t < eff_m; ++t) {
                G_CPTR(uint16_t) s_hat_t = reinterpret_cast<G_CPTR(uint16_t)>(st->s_hat_va) + static_cast<uint64_t>(t) * (HC * H) + h_off;
                G_CPTR(uint16_t) hc_u_t = reinterpret_cast<G_CPTR(uint16_t)>(st->hc_u_va) + static_cast<uint64_t>(t) * R_hc;
                G_CPTR(uint16_t) up_w = reinterpret_cast<G_CPTR(uint16_t)>(up_va);
                G_PTR(uint16_t) out_t = reinterpret_cast<G_PTR(uint16_t)>(up_out_va) + static_cast<uint64_t>(t) * H_loc;
                const uint32_t gid = cta * static_cast<uint32_t>(kMegaThreads) + tid;
                const uint32_t gstride = mega_ctas * static_cast<uint32_t>(kMegaThreads);
                for (uint32_t i = gid; i < H_loc; i += gstride) {
                    float out_acc = 0.0f;
                    for (uint32_t c = 0u; c < HC; ++c) {
                        G_CPTR(uint16_t) w_ci = up_w + (static_cast<uint64_t>(c) * H_loc + i) * R_hc;
                        float dot = 0.0f;
                        for (uint32_t r = 0u; r < R_hc; ++r) {
                            dot += hix2_h_bits2f(hc_u_t[r]) * hix2_h_bits2f(w_ci[r]);
                        }
                        const float gl = hix2_round_f16_f(dot);
                        const float sig = 1.0f / (1.0f + hw_exp2_f32(-gl * HIX2_LOG2E));
                        out_acc += sig * hix2_h_bits2f(s_hat_t[static_cast<uint64_t>(c) * H + i]);
                    }
                    out_t[i] = hix2_f2h_bits(out_acc * inv_hc);
                }
            }
        }
        mega_grid_sync<true, false, false, IsVerify, IS_TP>(state_va, lds_step_gen);
        if (do_shard) {
            if (mega_p2p_allgather_f16<IsVerify, IS_TP>(
                    state_va, lds_step_gen, st->p2p_state_va,
                    st->hc_out_shard_va, out_va, eff_m, H_loc)) {
                return;
            }
        }
    }
}

template <bool IsVerify, bool IS_V6, bool IS_TP = false>
__device__ __forceinline__ void qwen4_hc_combine_norm_unified(
    uint64_t state_va,
    L_PTR(uint32_t) lds_step_gen,
    uint32_t m_tokens,
    uint64_t next_norm_va,
    uint64_t attn_desc_va,
    uint32_t attn_grid_sk,
    float attn_x_sc) {
    using StateT = typename MegaStateTraits<IsVerify>::State;
    G_CPTR(StateT) st = uniform_st_t<IsVerify>(state_va);
    const uint32_t cta = uniform_u32(static_cast<uint32_t>(blockIdx.x));
    const uint32_t tid = phase_u32(static_cast<uint32_t>(threadIdx.x));
    const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
    hix2_qwen4_hc_combine_norm_core<StateT, IsVerify, IS_V6, false, true>(
        st, smem.hc.lds_red, smem.hc.s_x4,
        m_tokens, next_norm_va, attn_desc_va, attn_grid_sk, attn_x_sc,
        cta, tid, mega_ctas);
    mega_grid_sync<true, false, false, IsVerify, IS_TP>(state_va, lds_step_gen);
}

__device__ __forceinline__ uint32_t qwen4_dense1_grid_splits(
    uint32_t mega_ctas,
    uint32_t out_cols,
    uint64_t desc_va,
    uint32_t vocab_size,
    uint64_t logits_va) {
    G_CPTR(Hix2Hi2V5Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va);
    const uint32_t gr = (out_cols + 63u) >> 6;
    if (static_cast<uint32_t>(desc->rot_out) > 1u ||
        out_cols > 2048u || (out_cols & 7u) != 0u || (logits_va & 15ull) != 0ull || gr == 0u) {
        return 1u;
    }
    uint32_t s_grid = (mega_ctas * 4u) / gr;
    if (s_grid > 24u) s_grid = 24u;
    if (s_grid <= 1u || desc->k_cols < s_grid * 32u || vocab_size < s_grid * out_cols) {
        return 1u;
    }
    return s_grid;
}

__device__ __forceinline__ void qwen4_reduce_grid_sk_to_f16(
    uint64_t logits_va,
    G_CPTR(float) row_scale_p,
    float x_sc,
    uint64_t out_va,
    uint32_t out_cols,
    uint32_t s_grid,
    uint32_t cta,
    uint32_t tid,
    uint32_t mega_ctas) {
    G_CPTR(int32_t) part_p = reinterpret_cast<G_CPTR(int32_t)>(logits_va);
    G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(out_va);
    const uint32_t gid = cta * static_cast<uint32_t>(kMegaThreads) + tid;
    const uint32_t gstride = mega_ctas * static_cast<uint32_t>(kMegaThreads);
    for (uint32_t i = gid; i < out_cols; i += gstride) {
        int32_t acc = 0;
        for (uint32_t sg = 0u; sg < s_grid; ++sg) {
            acc += part_p[static_cast<uint64_t>(sg) * out_cols + i];
        }
        float prod = static_cast<float>(acc) * (row_scale_p[i] * x_sc);
        asm volatile("" : "+v"(prod));
        out_p[i] = hix2_f2h_bits(prod);
    }
}

template <bool ReduceToOut = false, bool DisableStriped = false>
__device__ __forceinline__ uint32_t qwen4_v5_dense_1_or_grid_sk(
    uint64_t state_va,
    L_PTR(uint32_t) lds_step_gen,
    uint64_t x_va,
    uint64_t desc_va,
    uint64_t out_va,
    uint32_t out_cols,
    L_PTR(float) lds_fwht_flat,
    L_PTR(float) s_am,
    L_PTR(float) lds_tiles,
    bool skip_fwht = false) {
    G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
    const uint32_t cta = uniform_u32(static_cast<uint32_t>(blockIdx.x));
    const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
    const uint32_t tid = phase_u32(static_cast<uint32_t>(threadIdx.x));
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t sub_id = tid >> 6;
    const uint32_t sub_tid = tid & 63u;
    const uint32_t global_wave = uniform_u32(cta * kMegaWaves + wave);
    const uint32_t total_waves = uniform_u32(mega_ctas * kMegaWaves);

    if (!skip_fwht && cta == 0u) {
        qwen4_fwht_quant_desc(x_va, desc_va, st->x_i8_va, st->x_sc_va, lds_fwht_flat, s_am, lds_tiles);
    }
    mega_grid_sync<true, true, false, false, DisableStriped>(state_va, lds_step_gen);

    const uint32_t gr = (out_cols + 63u) >> 6;
    const uint32_t s_grid = uniform_u32(
        qwen4_dense1_grid_splits(mega_ctas, out_cols, desc_va, st->vocab_size, st->logits_va));
    if (s_grid > 1u) {
        G_CPTR(Hix2Hi2V5Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va);
        G_CPTR(int32_t) x_i8 = reinterpret_cast<G_CPTR(int32_t)>(st->x_i8_va);
        G_PTR(int32_t) part_p = reinterpret_cast<G_PTR(int32_t)>(st->logits_va);
        const uint32_t tot_sk = uniform_u32(gr * s_grid);
        for (uint32_t gi = cta * 4u + sub_id; gi < tot_sk; gi += mega_ctas * 4u) {
            const uint32_t sk = gi / gr;
            const uint32_t g = gi - sk * gr;
            const uint32_t row = g * 64u + sub_tid;
            if (row < desc->r_total && row < out_cols) {
                part_p[static_cast<uint64_t>(sk) * out_cols + row] =
                    qwen4_v5_dot_block64_range(desc, g, x_i8, sub_tid, sk, s_grid);
            }
        }
        mega_grid_sync<true, false, false, false, DisableStriped>(state_va, lds_step_gen);
        if constexpr (ReduceToOut) {
            const float x_sc = hix2_load_f32_glc(reinterpret_cast<G_CPTR(float)>(st->x_sc_va));
            qwen4_reduce_grid_sk_to_f16(
                st->logits_va, reinterpret_cast<G_CPTR(float)>(desc->row_scale_va), x_sc,
                out_va, out_cols, s_grid, cta, tid, mega_ctas);
            mega_grid_sync<true, false, false, false, DisableStriped>(state_va, lds_step_gen);
            return 1u;
        }
        return s_grid;
    }

    for (uint32_t g = cta * 4u + sub_id; g < gr; g += mega_ctas * 4u) {
        qwen4_v5_gemv_f16_store(st->x_i8_va, st->x_sc_va, desc_va, out_va, g, sub_tid, 0u, 0ull);
    }
    mega_grid_sync<true, false, false, false, DisableStriped>(state_va, lds_step_gen);

    const uint32_t rot_out = static_cast<uint32_t>(reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va)->rot_out);
    if (rot_out > 1u) {
        const uint32_t row_off = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va)->row_off;
        qwen4_v5_unrot128(out_va, out_cols, row_off, false, global_wave, total_waves, lane);
        mega_grid_sync<true, false, false, false, DisableStriped>(state_va, lds_step_gen);
    }
    return 1u;
}

template <bool ReduceToOut = false, bool DisableStriped = false>
__device__ __forceinline__ uint32_t qwen4_v5_dense_1_or_grid_sk_lds(
    uint64_t state_va,
    L_PTR(uint32_t) lds_step_gen,
    L_CPTR(int32_t) s_xi8,
    float local_x_sc,
    uint64_t desc_va,
    uint64_t out_va,
    uint32_t out_cols) {
    G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
    const uint32_t cta = uniform_u32(static_cast<uint32_t>(blockIdx.x));
    const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
    const uint32_t tid = phase_u32(static_cast<uint32_t>(threadIdx.x));
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t sub_id = tid >> 6;
    const uint32_t sub_tid = tid & 63u;
    const uint32_t global_wave = uniform_u32(cta * kMegaWaves + wave);
    const uint32_t total_waves = uniform_u32(mega_ctas * kMegaWaves);

    const uint32_t gr = (out_cols + 63u) >> 6;
    const uint32_t s_grid = uniform_u32(
        qwen4_dense1_grid_splits(mega_ctas, out_cols, desc_va, st->vocab_size, st->logits_va));
    G_CPTR(Hix2Hi2V5Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va);
    if (s_grid > 1u) {
        G_PTR(int32_t) part_p = reinterpret_cast<G_PTR(int32_t)>(st->logits_va);
        const uint32_t tot_sk = uniform_u32(gr * s_grid);
        for (uint32_t gi = cta * 4u + sub_id; gi < tot_sk; gi += mega_ctas * 4u) {
            const uint32_t sk = gi / gr;
            const uint32_t g = gi - sk * gr;
            const uint32_t row = g * 64u + sub_tid;
            if (row < desc->r_total && row < out_cols) {
                part_p[static_cast<uint64_t>(sk) * out_cols + row] =
                    qwen4_v5_dot_block64_range<true>(desc, g, s_xi8, sub_tid, sk, s_grid);
            }
        }
        mega_grid_sync<true, false, false, false, DisableStriped>(state_va, lds_step_gen);
        if constexpr (ReduceToOut) {
            qwen4_reduce_grid_sk_to_f16(
                st->logits_va, reinterpret_cast<G_CPTR(float)>(desc->row_scale_va), local_x_sc,
                out_va, out_cols, s_grid, cta, tid, mega_ctas);
            mega_grid_sync<true, false, false, false, DisableStriped>(state_va, lds_step_gen);
            return 1u;
        }
        return s_grid;
    }

    const uint32_t r_total = desc->r_total;
    G_CPTR(float) row_scale_p = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
    G_PTR(uint16_t) out_f16 = reinterpret_cast<G_PTR(uint16_t)>(out_va);
    for (uint32_t g = cta * 4u + sub_id; g < gr; g += mega_ctas * 4u) {
        const uint32_t row = g * 64u + sub_tid;
        if (row < r_total) {
            const int32_t acc0 = qwen4_v5_dot_block64_range<true>(desc, g, s_xi8, sub_tid, 0u, 1u);
            float prod = static_cast<float>(acc0) * (row_scale_p[row] * local_x_sc);
            asm volatile("" : "+v"(prod));
            out_f16[row] = hix2_f2h_bits(prod);
        }
    }
    mega_grid_sync<true, false, false, false, DisableStriped>(state_va, lds_step_gen);

    const uint32_t rot_out = static_cast<uint32_t>(desc->rot_out);
    if (rot_out > 1u) {
        qwen4_v5_unrot128(out_va, out_cols, desc->row_off, false, global_wave, total_waves, lane);
        mega_grid_sync<true, false, false, false, DisableStriped>(state_va, lds_step_gen);
    }
    return 1u;
}

__device__ __forceinline__ void qwen4_router_select_wave0(
    uint64_t out_ids_va,
    uint64_t out_wts_va,
    uint32_t ne,
    uint32_t top_k,
    uint32_t norm_topk_prob,
    uint32_t lane,
    L_PTR(float) s_logits) {
#if defined(HIX2_RDNA2)
    hix2_qwen4_router_select_wave0<false>(out_ids_va, out_wts_va, ne, top_k, norm_topk_prob, lane, s_logits);
#else
    hix2_qwen4_router_select_wave0<true>(out_ids_va, out_wts_va, ne, top_k, norm_topk_prob, lane, s_logits);
#endif
}

__device__ __forceinline__ void qwen4_router_select_wave0_lds(
    L_PTR(uint32_t) out_ids,
    L_PTR(float) out_wts,
    uint32_t ne,
    uint32_t top_k,
    uint32_t norm_topk_prob,
    uint32_t lane,
    L_PTR(float) s_logits) {
#if defined(HIX2_RDNA2)
    hix2_qwen4_router_select_wave0_ptrs<false>(out_ids, out_wts, ne, top_k, norm_topk_prob, lane, s_logits);
#else
    hix2_qwen4_router_select_wave0_ptrs<true>(out_ids, out_wts, ne, top_k, norm_topk_prob, lane, s_logits);
#endif
}

__device__ __forceinline__ void qwen4_router_topk8_cta0(
    uint64_t x_va,
    uint64_t gate_w_va,
    uint64_t out_ids_va,
    uint64_t out_wts_va,
    uint32_t H,
    uint32_t ne,
    uint32_t top_k,
    uint32_t norm_topk_prob,
    L_PTR(uint32_t) sx_u32,
    L_PTR(float) s_logits) {
    const uint32_t tid = phase_u32(static_cast<uint32_t>(threadIdx.x));
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t h_words = H >> 1;

    G_CPTR(uint32_t) x_row = reinterpret_cast<G_CPTR(uint32_t)>(x_va);
    for (uint32_t w = tid; w < h_words; w += 256u) {
        sx_u32[w] = x_row[w];
    }
    __syncthreads();

    G_CPTR(uint32_t) gw_base = reinterpret_cast<G_CPTR(uint32_t)>(gate_w_va);
    const bool can_v4 = ((H & 7u) == 0u) && ((gate_w_va & 15ull) == 0ull);
    const uint32_t h_v4 = h_words >> 2;
    for (uint32_t e = wave; e < ne; e += 8u) {
        G_CPTR(uint32_t) gw = gw_base + static_cast<uint64_t>(e) * h_words;
        float acc = 0.0f;
        if (can_v4) {
            G_CPTR(uint4) gw4 = reinterpret_cast<G_CPTR(uint4)>(gw);
            L_CPTR(uint4) sx4 = reinterpret_cast<L_CPTR(uint4)>(sx_u32);
            for (uint32_t v = lane; v < h_v4; v += 32u) {
                const uint4 xq = sx4[v];
                const uint4 gq = gw4[v];
                acc = hix2_dot2_u32(xq.x, gq.x, acc);
                acc = hix2_dot2_u32(xq.y, gq.y, acc);
                acc = hix2_dot2_u32(xq.z, gq.z, acc);
                acc = hix2_dot2_u32(xq.w, gq.w, acc);
            }
        } else {
            for (uint32_t w = lane; w < h_words; w += 32u) {
                acc = hix2_dot2_u32(sx_u32[w], gw[w], acc);
            }
        }
        acc = hix2_wave_sum_f32(acc);
        if (lane == 0u) s_logits[e] = acc;
    }
    __syncthreads();

    if (wave == 0u) {
        qwen4_router_select_wave0(out_ids_va, out_wts_va, ne, top_k, norm_topk_prob, lane, s_logits);
    }
}

__device__ __forceinline__ void qwen4_qsa_idx_topk_select_cta0(
    uint64_t scores_scratch_va,
    uint64_t sel_blocks_va,
    uint64_t sel_counts_va,
    uint32_t n_vis,
    uint32_t max_sel,
    L_PTR(uint32_t) s_hist,
    L_PTR(uint32_t) s_prefix_ok,
    L_PTR(uint32_t) s_thresh,
    L_PTR(uint32_t) s_gt_count) {
    hix2_radix_topk_compact_u32_256(
        reinterpret_cast<G_CPTR(uint32_t)>(scores_scratch_va), n_vis, max_sel,
        phase_u32(static_cast<uint32_t>(threadIdx.x)),
        reinterpret_cast<G_PTR(uint32_t)>(sel_blocks_va),
        reinterpret_cast<G_PTR(uint32_t)>(sel_counts_va),
        s_hist, s_prefix_ok, s_thresh, s_gt_count);
}

__device__ __forceinline__ void qwen4_qsa_idx_topk_cta0(
    uint64_t q_idx_va,
    uint64_t k_comp_va,
    uint64_t scores_scratch_va,
    uint64_t sel_blocks_va,
    uint64_t sel_counts_va,
    uint32_t pos,
    uint32_t idx_n_heads,
    uint32_t compress_ratio,
    uint32_t max_sel,
    float idx_scale,
    L_PTR(uint4) s_q,
    L_PTR(uint32_t) s_hist,
    L_PTR(uint32_t) s_prefix_ok,
    L_PTR(uint32_t) s_thresh,
    L_PTR(uint32_t) s_gt_count) {
    const uint32_t tid = phase_u32(static_cast<uint32_t>(threadIdx.x));
    const uint32_t seq_len_total = pos + 1u;
    const uint32_t n_vis = seq_len_total / compress_ratio;
    G_PTR(uint32_t) sel_blocks = reinterpret_cast<G_PTR(uint32_t)>(sel_blocks_va);
    G_PTR(uint32_t) sel_counts = reinterpret_cast<G_PTR(uint32_t)>(sel_counts_va);

    if (n_vis <= max_sel) {
        for (uint32_t b = tid; b < n_vis; b += 256u) {
            sel_blocks[b] = b;
        }
        if (tid == 0u) sel_counts[0] = n_vis;
        return;
    }

    G_CPTR(uint16_t) q_idx = reinterpret_cast<G_CPTR(uint16_t)>(q_idx_va);
    G_CPTR(uint16_t) k_comp = reinterpret_cast<G_CPTR(uint16_t)>(k_comp_va);
    G_PTR(uint32_t) scores_u32 = reinterpret_cast<G_PTR(uint32_t)>(scores_scratch_va);

    hix2_qwen4_idx_score_blocks_256(q_idx, k_comp, scores_u32, n_vis, idx_n_heads, idx_scale, tid, s_q);
    qwen4_qsa_idx_topk_select_cta0(scores_scratch_va, sel_blocks_va, sel_counts_va, n_vis, max_sel, s_hist, s_prefix_ok, s_thresh, s_gt_count);
}

__device__ __forceinline__ G_CPTR(Hix2Qwen4MegaLayerDesc) qwen4_layer_desc_ptr(uint64_t layers_va, uint32_t idx) {
    uint32_t stride = static_cast<uint32_t>(sizeof(Hix2Qwen4MegaLayerDesc));
    asm volatile("" : "+s"(stride));
    return reinterpret_cast<G_CPTR(Hix2Qwen4MegaLayerDesc)>(
        uniform_u64(layers_va + static_cast<uint64_t>(idx) * static_cast<uint64_t>(stride)));
}

enum VerifySliceKind : int {
    kSliceAll = 0,
    kSliceGdn = 1,
    kSliceQsa = 2,
    kSliceLm = 3,
};

template <bool IsVerify, bool IS_V6, bool IS_TP, bool EnableProfile, bool SplitSlice = false, int SliceKind = kSliceAll>
__device__ __forceinline__ void qwen4_megakernel_body(
    uint64_t state_va,
    uint32_t slice_layer_idx = 0u,
    uint32_t slice_flags = 0u) {
    using Traits = MegaStateTraits<IsVerify>;
    using StateT = typename Traits::State;
    using PacketT = typename Traits::Packet;

    constexpr bool kHasEmbedPle = (!SplitSlice || SliceKind == kSliceAll || SliceKind == kSliceGdn);
    constexpr bool kHasGdn = (!SplitSlice || SliceKind == kSliceAll || SliceKind == kSliceGdn);
    constexpr bool kHasQsa = (!SplitSlice || SliceKind == kSliceAll || SliceKind == kSliceQsa);
    constexpr bool kHasLayer = (!SplitSlice || SliceKind == kSliceAll || SliceKind == kSliceGdn || SliceKind == kSliceQsa);
    constexpr bool kHasLmTail = (!SplitSlice || SliceKind == kSliceAll || SliceKind == kSliceLm);

    __shared__ struct {
        uint64_t state_va;
        uint64_t seen_seq;
        uint64_t t0_clk;
        uint32_t step_gen;
        uint32_t cmd;
        uint32_t m_tokens;
        uint32_t slice_layer_idx;
        uint32_t slice_flags;
        uint32_t token_id;
        uint32_t pos;
        uint32_t ple_buf_idx;
        uint32_t slot_idx;
        uint32_t use_sparse;
        uint32_t need_full_logits;
        uint32_t base_bank;
        uint32_t num_banks;
        uint32_t b_in0;
        uint32_t b_out[HIX2_QWEN4_VERIFY_MAX_M];
        uint32_t tokens[HIX2_QWEN4_VERIFY_MAX_M];
        uint32_t cta;
        float softcap;
        int32_t rope_delta;
        uint32_t kv_mode;
        float temperature;
        float top_p;
        float rand_u01;
        uint32_t top_k;
        uint32_t router_ids[kMaxRouterPairs];
        float router_wts[kMaxRouterPairs];
        uint32_t ep_cnt;
        uint8_t ep_pids[16];
        uint32_t u_num_layers;
        uint32_t layer_idx;
        uint32_t s_hat_ready;
        uint32_t phase;
        uint32_t run_gem;
        uint32_t is_gdn;
        uint32_t attn_grid_sk;
        uint32_t run_lds_attn_proj;
        uint32_t ran_fused;
        float attn_x_sc;
        uint64_t attn_out_desc_va;
        uint64_t attn_in_va;
        struct {
            uint64_t va0;
            uint64_t va1;
            uint64_t va2;
            uint64_t va3;
            uint32_t u0;
            uint32_t u1;
            uint32_t u2;
            uint32_t u3;
            uint32_t u4;
            uint32_t u5;
            uint32_t tot;
            uint32_t flags;
            uint32_t site;
            float f0;
        } v6;
    } s_loop;

#define Q4_PHASE_CTA_TID \
    const uint32_t cta = uniform_u32(s_loop.cta); \
    const uint32_t tid = phase_u32(static_cast<uint32_t>(threadIdx.x))

#define Q4_PHASE_WAVES \
    Q4_PHASE_CTA_TID; \
    const uint32_t wave = uniform_u32(tid >> 5); \
    const uint32_t lane = tid & 31u; \
    const uint32_t global_wave = uniform_u32(cta * kMegaWaves + wave); \
    const uint32_t total_waves = uniform_u32(uniform_st_t<IsVerify>(state_va)->mega_ctas * kMegaWaves)

#define Q4_PHASE_LAYER_VARS \
    state_va = hix2_uniform_u64<true>(s_loop.state_va); \
    const uint32_t l = uniform_u32(s_loop.layer_idx); \
    const uint32_t u_num_layers = uniform_u32(s_loop.u_num_layers); \
    G_CPTR(StateT) st_l = uniform_st_t<IsVerify>(state_va); \
    G_CPTR(Hix2Qwen4MegaLayerDesc) lay = qwen4_layer_desc_ptr(st_l->layers_va, l); \
    const uint32_t m_tokens = IsVerify ? uniform_u32(s_loop.m_tokens) : 1u; \
    G_CPTR(Hix2Qwen4MegaSlotLayerState) sls = get_sls_for_layer(IsVerify ? uniform_u32(s_loop.b_in0) : 0u, l, u_num_layers)

    if (static_cast<uint32_t>(threadIdx.x) == 0u) {
        s_loop.state_va = state_va;
        s_loop.seen_seq = 0ull;
        s_loop.t0_clk = 0ull;
        s_loop.step_gen = 0u;
        s_loop.cmd = 0u;
        s_loop.m_tokens = 1u;
        s_loop.token_id = 0u;
        s_loop.pos = 0u;
        s_loop.ple_buf_idx = 0u;
        s_loop.slot_idx = 0u;
        s_loop.use_sparse = 0u;
        s_loop.need_full_logits = 0u;
        s_loop.base_bank = 0u;
        s_loop.num_banks = 4u;
        s_loop.b_in0 = 0u;
        #pragma unroll
        for (uint32_t t = 0u; t < HIX2_QWEN4_VERIFY_MAX_M; ++t) {
            s_loop.b_out[t] = t & 3u;
            s_loop.tokens[t] = 0u;
        }
        s_loop.cta = static_cast<uint32_t>(blockIdx.x);
        s_loop.softcap = 0.0f;
        s_loop.rope_delta = 0;
        s_loop.kv_mode = 0u;
        s_loop.temperature = 0.0f;
        s_loop.top_p = 1.0f;
        s_loop.rand_u01 = 0.0f;
        s_loop.top_k = 0u;
        if constexpr (IsVerify) {
            if constexpr (SplitSlice) {
                s_loop.slice_layer_idx = slice_layer_idx;
                s_loop.slice_flags = slice_flags;
                s_loop.cmd = HIX2_QWEN4_VERIFY_CMD_RUN_ONCE;
                s_loop.t0_clk = (static_cast<uint32_t>(blockIdx.x) == 0u && ((slice_flags & 1u) != 0u)) ? gpu_wall_clock64() : 0ull;
                G_CPTR(StateT) init_st = reinterpret_cast<G_CPTR(StateT)>(state_va);
                s_loop.step_gen = hix2_load_u32_glc(reinterpret_cast<G_CPTR(uint32_t)>(init_st->barrier_gen_va));
            } else {
                G_CPTR(StateT) init_st = reinterpret_cast<G_CPTR(StateT)>(state_va);
                G_CPTR(PacketT) init_pkt = reinterpret_cast<G_CPTR(PacketT)>(init_st->step_pkt_va);
                const uint32_t init_cmd = __hip_atomic_load(&init_pkt->cmd, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                if (init_cmd == HIX2_QWEN4_VERIFY_CMD_RUN_ONCE) {
                    s_loop.cmd = HIX2_QWEN4_VERIFY_CMD_RUN_ONCE;
                    s_loop.t0_clk = (static_cast<uint32_t>(blockIdx.x) == 0u) ? gpu_wall_clock64() : 0ull;
                    s_loop.step_gen = hix2_load_u32_glc(reinterpret_cast<G_CPTR(uint32_t)>(init_st->barrier_gen_va));
                }
            }
        }
    }
    __syncthreads();

    auto get_sls_for_layer = [&](uint32_t bank, uint32_t layer_idx, uint32_t n_layers) __attribute__((always_inline))
        -> G_CPTR(Hix2Qwen4MegaSlotLayerState) {
        G_CPTR(StateT) st_s = uniform_st_t<IsVerify>(state_va);
        const uint64_t sls_base = Traits::sls_base_va(st_s, bank);
        const uint32_t sl_idx = uniform_u32(s_loop.slot_idx);
        return reinterpret_cast<G_CPTR(Hix2Qwen4MegaSlotLayerState)>(
            uniform_u64(reinterpret_cast<uint64_t>(
                &reinterpret_cast<G_CPTR(Hix2Qwen4MegaSlotLayerState)>(sls_base)[
                    static_cast<uint64_t>(sl_idx) * n_layers + layer_idx])));
    };

    #pragma nounroll
    while (true) {
        state_va = hix2_uniform_u64<true>(s_loop.state_va);
        if (!IsVerify || uniform_u32(s_loop.cmd) != HIX2_QWEN4_VERIFY_CMD_RUN_ONCE) {
            if (uniform_u32(s_loop.cta) == 0u && static_cast<uint32_t>(threadIdx.x) == 0u) {
                G_CPTR(StateT) st = uniform_st_t<IsVerify>(state_va);
                G_PTR(PacketT) pkt = reinterpret_cast<G_PTR(PacketT)>(st->step_pkt_va);
                const uint64_t cur_seen = s_loop.seen_seq;
                do {
                    const uint64_t next_seq = __hip_atomic_load(&pkt->seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                    if (next_seq > cur_seen) break;
                    __builtin_amdgcn_s_sleep(1);
                } while (true);
                s_loop.t0_clk = gpu_wall_clock64();
            }
            mega_grid_sync<true, true, true, IsVerify, IS_TP>(state_va, &s_loop.step_gen);
            if (__builtin_expect(hix2_mega_sync_aborted(s_loop.step_gen), 0)) {
                if (uniform_u32(s_loop.cta) == 0u && static_cast<uint32_t>(threadIdx.x) == 0u) {
                    G_CPTR(StateT) st = uniform_st_t<IsVerify>(state_va);
                    G_PTR(PacketT) pkt = reinterpret_cast<G_PTR(PacketT)>(st->step_pkt_va);
                    const uint64_t abort_seq = __hip_atomic_load(&pkt->seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                    pkt->status = HIX2_QWEN4_STEP_STATUS_ABORT;
                    pkt->step_cycles = gpu_wall_clock64() - s_loop.t0_clk;
                    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
                    if constexpr (IsVerify) {
                        __hip_atomic_store(&pkt->done_seq, abort_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                    } else {
                        __hip_atomic_store(&pkt->complete_seq, abort_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                    }
                }
                break;
            }
        }

        {
            state_va = hix2_uniform_u64<true>(s_loop.state_va);
            Q4_PHASE_CTA_TID;
            G_CPTR(StateT) st = uniform_st_t<IsVerify>(state_va);
            G_PTR(PacketT) pkt = reinterpret_cast<G_PTR(PacketT)>(st->step_pkt_va);
            if constexpr (SplitSlice) {
                G_PTR(Hix2Qwen4VerifyStepCache) sc = reinterpret_cast<G_PTR(Hix2Qwen4VerifyStepCache)>(
                    st->barrier_gen_va + kHix2Qwen4VerifyStepCacheOff);
                const uint32_t sf = uniform_u32(s_loop.slice_flags);
                if ((sf & (1u | 8u)) != 0u) {
                    if (cta == 0u && tid == 0u) {
                        const uint32_t cmd = __hip_atomic_load(&pkt->cmd, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                        hix2_store_u32_glc(&sc->cmd, cmd);
                        if (cmd != HIX2_QWEN4_STEP_CMD_SHUTDOWN) {
                            const uint64_t seq = __hip_atomic_load(&pkt->seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                            hix2_store_u32_glc(&sc->seen_seq_lo, static_cast<uint32_t>(seq));
                            hix2_store_u32_glc(&sc->seen_seq_hi, static_cast<uint32_t>(seq >> 32));
                            hix2_store_u32_glc(&sc->slot_idx, __hip_atomic_load(&pkt->slot_idx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM));
                            hix2_store_u32_glc(&sc->softcap_bits, __builtin_bit_cast(uint32_t, pkt->softcap));
                            hix2_store_u32_glc(&sc->m_tokens, __hip_atomic_load(&pkt->m_tokens, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM));
                            hix2_store_u32_glc(&sc->pos, __hip_atomic_load(&pkt->pos_start, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM));
                            hix2_store_u32_glc(&sc->num_banks, __hip_atomic_load(&pkt->num_banks, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM));
                            hix2_store_u32_glc(&sc->base_bank, __hip_atomic_load(&pkt->base_bank, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM));
                            hix2_store_u32_glc(&sc->flags, __hip_atomic_load(&pkt->flags, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM));
                            #pragma unroll
                            for (uint32_t t = 0u; t < HIX2_QWEN4_VERIFY_MAX_M; ++t) {
                                hix2_store_u32_glc(&sc->tokens[t], __hip_atomic_load(&pkt->tokens[t], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM));
                            }
                            hix2_store_u32_glc(&sc->t0_clk_lo, static_cast<uint32_t>(s_loop.t0_clk));
                            hix2_store_u32_glc(&sc->t0_clk_hi, static_cast<uint32_t>(s_loop.t0_clk >> 32));
                        }
                    }
                    mega_grid_sync<true, true, false, true, IS_TP>(state_va, &s_loop.step_gen);
                }
                if (tid == 0u) {
                    const uint32_t cmd = hix2_load_u32_glc(&sc->cmd);
                    s_loop.cmd = cmd;
                    if (cmd != HIX2_QWEN4_STEP_CMD_SHUTDOWN) {
                        const uint32_t seq_lo = hix2_load_u32_glc(&sc->seen_seq_lo);
                        const uint32_t seq_hi = hix2_load_u32_glc(&sc->seen_seq_hi);
                        s_loop.seen_seq = static_cast<uint64_t>(seq_lo) | (static_cast<uint64_t>(seq_hi) << 32);
                        s_loop.slot_idx = hix2_load_u32_glc(&sc->slot_idx);
                        s_loop.softcap = __builtin_bit_cast(float, hix2_load_u32_glc(&sc->softcap_bits));
                        const uint32_t raw_m = hix2_load_u32_glc(&sc->m_tokens);
                        const uint32_t clamped_m = (raw_m < 1u) ? 1u : ((raw_m > HIX2_QWEN4_VERIFY_MAX_M) ? HIX2_QWEN4_VERIFY_MAX_M : raw_m);
                        s_loop.m_tokens = clamped_m;
                        s_loop.pos = hix2_load_u32_glc(&sc->pos);
                        const uint32_t pkt_nb = hix2_load_u32_glc(&sc->num_banks);
                        uint32_t nb = (pkt_nb != 0u) ? pkt_nb : ((st->num_banks != 0u) ? st->num_banks : 4u);
                        if (nb > HIX2_QWEN4_VERIFY_BANKS) nb = HIX2_QWEN4_VERIFY_BANKS;
                        s_loop.num_banks = nb;
                        const uint32_t bb = hix2_load_u32_glc(&sc->base_bank) % nb;
                        s_loop.base_bank = bb;
                        s_loop.b_in0 = bb;
                        #pragma unroll
                        for (uint32_t t = 0u; t < HIX2_QWEN4_VERIFY_MAX_M; ++t) {
                            s_loop.b_out[t] = (bb + t) % nb;
                            s_loop.tokens[t] = hix2_load_u32_glc(&sc->tokens[t]);
                        }
                        s_loop.token_id = s_loop.tokens[0];
                        const uint32_t flags = hix2_load_u32_glc(&sc->flags);
                        s_loop.use_sparse = (flags & HIX2_QWEN4_VPKT_SPARSE_BIT) ? 1u : 0u;
                        s_loop.need_full_logits = (flags & HIX2_QWEN4_VPKT_FULL_LOGITS_BIT) ? 1u : 0u;
                        s_loop.kv_mode = (flags & HIX2_QWEN4_VPKT_KV_INT8_BIT) ? 1u : 0u;
                        s_loop.ple_buf_idx = (flags & HIX2_QWEN4_VPKT_PLE_BUF1_BIT) ? 1u : 0u;
                        s_loop.rope_delta = 0;
                        s_loop.temperature = 0.0f;
                        s_loop.top_p = 1.0f;
                        s_loop.rand_u01 = 0.0f;
                        s_loop.top_k = 0u;
                        s_loop.u_num_layers = st->num_layers;
                        s_loop.layer_idx = s_loop.slice_layer_idx;
                        s_loop.s_hat_ready = ((sf & 4u) != 0u) ? 1u : 0u;
                        s_loop.phase = ((sf & 2u) != 0u) ? 9u : 0u;
                        if ((sf & 2u) != 0u && cta == 0u) {
                            const uint32_t t_lo = hix2_load_u32_glc(&sc->t0_clk_lo);
                            const uint32_t t_hi = hix2_load_u32_glc(&sc->t0_clk_hi);
                            s_loop.t0_clk = static_cast<uint64_t>(t_lo) | (static_cast<uint64_t>(t_hi) << 32);
                        }
                        s_loop.run_gem = 0u;
                    }
                }
            } else {
            if (tid == 0u) {
                const uint32_t cmd = __hip_atomic_load(&pkt->cmd, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                s_loop.cmd = cmd;
                if (cmd != HIX2_QWEN4_STEP_CMD_SHUTDOWN) {
                    s_loop.seen_seq = __hip_atomic_load(&pkt->seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                    s_loop.slot_idx = __hip_atomic_load(&pkt->slot_idx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    s_loop.softcap = pkt->softcap;
                    if constexpr (IsVerify) {
                        const uint32_t raw_m = __hip_atomic_load(&pkt->m_tokens, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                        const uint32_t clamped_m = (raw_m < 1u) ? 1u : ((raw_m > HIX2_QWEN4_VERIFY_MAX_M) ? HIX2_QWEN4_VERIFY_MAX_M : raw_m);
                        s_loop.m_tokens = clamped_m;
                        s_loop.pos = __hip_atomic_load(&pkt->pos_start, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                        const uint32_t pkt_nb = __hip_atomic_load(&pkt->num_banks, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                        uint32_t nb = (pkt_nb != 0u) ? pkt_nb : ((st->num_banks != 0u) ? st->num_banks : 4u);
                        if (nb > HIX2_QWEN4_VERIFY_BANKS) nb = HIX2_QWEN4_VERIFY_BANKS;
                        s_loop.num_banks = nb;
                        const uint32_t bb = __hip_atomic_load(&pkt->base_bank, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) % nb;
                        s_loop.base_bank = bb;
                        s_loop.b_in0 = bb;
                        #pragma unroll
                        for (uint32_t t = 0u; t < HIX2_QWEN4_VERIFY_MAX_M; ++t) {
                            s_loop.b_out[t] = (bb + t) % nb;
                            s_loop.tokens[t] = __hip_atomic_load(&pkt->tokens[t], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                        }
                        s_loop.token_id = s_loop.tokens[0];
                        const uint32_t flags = __hip_atomic_load(&pkt->flags, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                        s_loop.use_sparse = (flags & HIX2_QWEN4_VPKT_SPARSE_BIT) ? 1u : 0u;
                        s_loop.need_full_logits = (flags & HIX2_QWEN4_VPKT_FULL_LOGITS_BIT) ? 1u : 0u;
                        s_loop.kv_mode = (flags & HIX2_QWEN4_VPKT_KV_INT8_BIT) ? 1u : 0u;
                        s_loop.ple_buf_idx = (flags & HIX2_QWEN4_VPKT_PLE_BUF1_BIT) ? 1u : 0u;
                        s_loop.rope_delta = 0;
                        s_loop.temperature = 0.0f;
                        s_loop.top_p = 1.0f;
                        s_loop.rand_u01 = 0.0f;
                        s_loop.top_k = 0u;
                    } else {
                        s_loop.m_tokens = 1u;
                        const uint32_t tok0 = __hip_atomic_load(&pkt->token_id, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                        s_loop.token_id = tok0;
                        s_loop.tokens[0] = tok0;
                        s_loop.pos = __hip_atomic_load(&pkt->pos, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                        s_loop.ple_buf_idx = __hip_atomic_load(&pkt->ple_buf_idx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                        s_loop.use_sparse = __hip_atomic_load(&pkt->use_sparse, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                        s_loop.need_full_logits = 0u;
                        s_loop.rope_delta = __hip_atomic_load(&pkt->rope_delta, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                        s_loop.kv_mode = __hip_atomic_load(&pkt->kv_mode, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                        s_loop.temperature = pkt->temperature;
                        s_loop.top_p = pkt->top_p;
                        s_loop.rand_u01 = pkt->rand_u01;
                        s_loop.top_k = __hip_atomic_load(&pkt->top_k, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    }
                    s_loop.u_num_layers = st->num_layers;
                    s_loop.layer_idx = 0u;
                    s_loop.s_hat_ready = 0u;
                    s_loop.phase = (st->num_layers > 0u) ? 0u : 9u;
                    s_loop.run_gem = 0u;
                }
            }
            }
            __syncthreads();
            if (uniform_u32(s_loop.cmd) == HIX2_QWEN4_STEP_CMD_SHUTDOWN) {
                break;
            }
            if constexpr (SplitSlice) {
                if ((uniform_u32(s_loop.slice_flags) & 3u) != 0u) {
                    hix2_qwen4_prof_mark<EnableProfile, StateT>(state_va, 31u, cta, tid);
                }
            } else {
                hix2_qwen4_prof_mark<EnableProfile, StateT>(state_va, 31u, cta, tid);
            }

            // 1. Embed INT8 lookup + HC expand -> s_va[m_tokens, HC, H]
            if constexpr (kHasEmbedPle) {
            if (!SplitSlice || ((uniform_u32(s_loop.slice_flags) & 1u) != 0u)) {
            const uint32_t H = uniform_u32(st->hidden_size);
            const uint32_t HC = uniform_u32(st->hc_count);
            const uint32_t m_tokens = IsVerify ? uniform_u32(s_loop.m_tokens) : 1u;
            const uint32_t g_vocab = uniform_u32((st->global_vocab_size != 0u) ? st->global_vocab_size : st->vocab_size);
            const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
            const uint32_t g_stride = uniform_u32(mega_ctas * kMegaThreads);
            for (uint32_t t = 0u; t < m_tokens; ++t) {
                const uint32_t tok = IsVerify ? uniform_u32(s_loop.tokens[t]) : uniform_u32(s_loop.token_id);
                if (tok < g_vocab) {
                    const float sc = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(st->embed_row_scale_va)[tok]);
                    G_CPTR(int8_t) emb_row = reinterpret_cast<G_CPTR(int8_t)>(st->embed_row_i8_va) + static_cast<uint64_t>(tok) * H;
                    G_PTR(uint16_t) s_dst = reinterpret_cast<G_PTR(uint16_t)>(st->s_va) + static_cast<uint64_t>(t) * HC * H;
                    for (uint32_t i = cta * kMegaThreads + tid; i < H; i += g_stride) {
                        const uint16_t hb = hix2_f2h_bits(static_cast<float>(emb_row[i]) * sc);
                        for (uint32_t c = 0u; c < HC; ++c) {
                            s_dst[static_cast<uint64_t>(c) * H + i] = hb;
                        }
                    }
                }
            }
            mega_grid_sync<true, true, false, IsVerify, IS_TP>(state_va, &s_loop.step_gen);
            hix2_qwen4_prof_mark<EnableProfile, StateT>(state_va, 0u, cta, tid);
            }
            }
        }

        // 2-4. Reducible Phase State Machine (Layers + Final HC + LM Head)
        #pragma nounroll
        for (;;) {
            switch (uniform_u32(s_loop.phase)) {
            case 0u: {
            // 2a. Optional PLE
            if constexpr (kHasEmbedPle) {
                Q4_PHASE_WAVES;
                Q4_PHASE_LAYER_VARS;
                if (uniform_u32(lay->has_ple) != 0u) {
                    if (tid == 0u) s_loop.s_hat_ready = 0u;
                    __syncthreads();
                    G_CPTR(StateT) st = st_l;
                    const uint32_t H = uniform_u32(st->hidden_size);
                const uint32_t HC = uniform_u32(st->hc_count);
                const uint32_t HCH = uniform_u32(HC * H);
                const uint32_t ple_dim = uniform_u32(st->ple_embed_dim);
                const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
                const uint32_t ple_idx = uniform_u32(lay->ple_idx);

                if (uniform_u32(st->use_async_ple) != 0u) {
                    if (cta == 0u && tid == 0u) {
                        const uint64_t sig_va = reinterpret_cast<G_CPTR(uint64_t)>(st->ple_ready_sigs_va)[ple_idx];
                        G_PTR(int64_t) sig_p = reinterpret_cast<G_PTR(int64_t)>(sig_va);
                        while (__hip_atomic_load(sig_p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0) {
                            __builtin_amdgcn_s_sleep(1);
                        }
                    }
                    if constexpr (IsVerify) {
                        if (cta == 0u && ((ple_dim & 7u) == 0u) && (uniform_u64(st->ple_e_va) != 0ull)) {
                            __syncthreads();
                            const uint64_t copy_stride = ((static_cast<uint64_t>(m_tokens) * ple_dim * 2ull) + 255ull) & ~255ull;
                            const uint64_t src_va = st->ple_stage_buf_vas[uniform_u32(s_loop.ple_buf_idx) & 1u] +
                                static_cast<uint64_t>(ple_idx) * copy_stride;
                            const uint64_t dst_va = st->ple_e_va + static_cast<uint64_t>(ple_idx) * copy_stride;
                            const uint32_t n_v4 = uniform_u32((m_tokens * ple_dim) >> 3);
                            G_CPTR(v4u32) src4 = reinterpret_cast<G_CPTR(v4u32)>(src_va);
                            G_PTR(uint4) dst4 = reinterpret_cast<G_PTR(uint4)>(dst_va);
                            for (uint32_t p = tid; p < n_v4; p += static_cast<uint32_t>(kMegaThreads)) {
                                const v4u32 v = __builtin_nontemporal_load(src4 + p);
                                dst4[p] = make_uint4(v[0], v[1], v[2], v[3]);
                            }
                        }
                    }
                    mega_grid_sync<true, false, false, IsVerify, IS_TP>(state_va, &s_loop.step_gen);
                }

                const uint64_t ple_base_va = (uniform_u32(st->use_async_ple) != 0u)
                    ? ((IsVerify && ((ple_dim & 7u) == 0u) && (uniform_u64(st->ple_e_va) != 0ull))
                        ? st->ple_e_va
                        : st->ple_stage_buf_vas[uniform_u32(s_loop.ple_buf_idx) & 1u])
                    : st->ple_e_va;
                const uint64_t ple_e_stride = IsVerify
                    ? (((static_cast<uint64_t>(m_tokens) * ple_dim * 2ull) + 255ull) & ~255ull)
                    : st->ple_e_stride_bytes;
                const uint64_t ple_e_va = uniform_u64(ple_base_va + static_cast<uint64_t>(ple_idx) * ple_e_stride);
                const uint32_t K = uniform_u32(st->ple_conv_kernel_size);
                const uint32_t dil = uniform_u32(st->ple_dilation);
                const uint32_t state_len = (K - 1u) * dil;

                if constexpr (!IsVerify) {
                    const uint32_t n_v4 = uniform_u32(ple_dim >> 3);
                    G_CPTR(uint4) pe4 = reinterpret_cast<G_CPTR(uint4)>(ple_e_va);
                    for (uint32_t p = tid; p < n_v4; p += kMegaThreads) {
                        const v4u32 v = __builtin_nontemporal_load(reinterpret_cast<G_CPTR(v4u32)>(pe4 + p));
                        smem.gemv.xs4[p] = make_uint4(v[0], v[1], v[2], v[3]);
                    }
                    __syncthreads();
                    dense_gemv_f16_lds(smem.gemv.xs4, lay->ple_key_proj_va, st->ple_key_va, HCH, ple_dim, global_wave, total_waves, lane);
                    dense_gemv_f16_lds(smem.gemv.xs4, lay->ple_value_proj_va, st->ple_val_va, H, ple_dim, global_wave, total_waves, lane);
                    mega_grid_sync<true, false, false, false, IS_TP>(state_va, &s_loop.step_gen);

                    const bool can_fuse_ple =
                        (H <= 2048u) && ((H & 7u) == 0u) && (K == 4u) && (dil == 1u) &&
                        (((st->s_va | st->ple_key_va | st->ple_val_va |
                           lay->ple_norm_key_va | lay->ple_norm_query_va | lay->ple_norm_conv_va) & 15ull) == 0ull);
                    if (can_fuse_ple) {
                        for (uint32_t s = cta; s < HC; s += mega_ctas) {
                            const uint64_t stream_off = static_cast<uint64_t>(s) * H;
                            hix2_qwen4_ple_gate_conv_add_stream(
                                reinterpret_cast<G_PTR(uint16_t)>(st->s_va) + stream_off,
                                reinterpret_cast<G_CPTR(uint16_t)>(st->ple_key_va) + stream_off,
                                reinterpret_cast<G_CPTR(uint16_t)>(st->ple_val_va),
                                reinterpret_cast<G_CPTR(uint16_t)>(lay->ple_norm_key_va) + stream_off,
                                reinterpret_cast<G_CPTR(uint16_t)>(lay->ple_norm_query_va) + stream_off,
                                reinterpret_cast<G_CPTR(uint16_t)>(lay->ple_norm_conv_va) + stream_off,
                                reinterpret_cast<G_CPTR(uint16_t)>(lay->ple_conv1d_va) + stream_off * K,
                                reinterpret_cast<G_PTR(uint16_t)>(sls->ple_conv_state_va) + stream_off * state_len,
                                smem.ple.gated, smem.ple.conv_in,
                                H, K, dil, st->rms_eps, tid, smem.ple.red);
                            __syncthreads();
                        }
                    } else {
                        for (uint32_t s = cta; s < HC; s += mega_ctas) {
                            const uint64_t stream_off = static_cast<uint64_t>(s) * H;
                            hix2_qwen4_ple_gate_stream(
                                reinterpret_cast<G_CPTR(uint16_t)>(st->s_va) + stream_off,
                                reinterpret_cast<G_CPTR(uint16_t)>(st->ple_key_va) + stream_off,
                                reinterpret_cast<G_CPTR(uint16_t)>(st->ple_val_va),
                                reinterpret_cast<G_CPTR(uint16_t)>(lay->ple_norm_key_va) + stream_off,
                                reinterpret_cast<G_CPTR(uint16_t)>(lay->ple_norm_query_va) + stream_off,
                                reinterpret_cast<G_CPTR(uint16_t)>(lay->ple_norm_conv_va) + stream_off,
                                reinterpret_cast<G_PTR(uint16_t)>(st->ple_gated_va) + stream_off,
                                reinterpret_cast<G_PTR(uint16_t)>(st->ple_conv_in_va) + stream_off,
                                H, st->rms_eps, tid, smem.red);
                        }
                        mega_grid_sync<true, false, false, false, IS_TP>(state_va, &s_loop.step_gen);

                        const uint32_t g_stride = uniform_u32(mega_ctas * kMegaThreads);
                        G_PTR(uint16_t) h_io = reinterpret_cast<G_PTR(uint16_t)>(st->s_va);
                        G_CPTR(uint16_t) gated = reinterpret_cast<G_CPTR(uint16_t)>(st->ple_gated_va);
                        G_CPTR(uint16_t) conv_in = reinterpret_cast<G_CPTR(uint16_t)>(st->ple_conv_in_va);
                        G_CPTR(uint16_t) conv_w_base = reinterpret_cast<G_CPTR(uint16_t)>(lay->ple_conv1d_va);
                        G_PTR(uint16_t) conv_st_base = reinterpret_cast<G_PTR(uint16_t)>(sls->ple_conv_state_va);

                        for (uint32_t c = cta * kMegaThreads + tid; c < HCH; c += g_stride) {
                            G_CPTR(uint16_t) conv_w = conv_w_base + static_cast<uint64_t>(c) * K;
                            G_PTR(uint16_t) conv_st = conv_st_base + static_cast<uint64_t>(c) * state_len;
                            float y = 0.0f;
                            for (uint32_t k = 0u; k < K; ++k) {
                                const int32_t src_t = -static_cast<int32_t>((K - 1u - k) * dil);
                                const float xv = (src_t < 0)
                                    ? ((static_cast<int32_t>(state_len) + src_t >= 0) ? hix2_h_bits2f(conv_st[static_cast<int32_t>(state_len) + src_t]) : 0.0f)
                                    : hix2_h_bits2f(conv_in[c]);
                                y += hix2_h_bits2f(conv_w[k]) * xv;
                            }
                            const float yr = hix2_round_f16_f(y);
                            const float act = yr / (1.0f + expf(-yr));
                            h_io[c] = hix2_f2h_bits(hix2_h_bits2f(h_io[c]) + hix2_h_bits2f(gated[c]) + act);
                            if (state_len > 0u) {
                                for (uint32_t j = 0u; j < state_len; ++j) {
                                    const int32_t src_t = 1 - static_cast<int32_t>(state_len) + static_cast<int32_t>(j);
                                    conv_st[j] = (src_t < 0) ? conv_st[static_cast<int32_t>(state_len) + src_t] : conv_in[c];
                                }
                            }
                        }
                    }
                    mega_grid_sync<true, false, false, false, IS_TP>(state_va, &s_loop.step_gen);
                } else {
                    dense_gemm_f16_lds_m<IS_V6>(
                        ple_e_va, lay->ple_key_proj_va, st->ple_key_va, m_tokens, HCH, ple_dim, HCH, 0u,
                        cta, mega_ctas, tid, global_wave, total_waves, lane, smem.gemv.xs4,
                        lay->ple_value_proj_va, st->ple_val_va, H, H);
                    mega_grid_sync<true, false, false, true, IS_TP>(state_va, &s_loop.step_gen);

                    const uint32_t tot_tc = uniform_u32(m_tokens * HC);
                    for (uint32_t tc = cta; tc < tot_tc; tc += mega_ctas) {
                        const uint32_t t = tc / HC;
                        const uint32_t s = tc - t * HC;
                        const uint64_t str_off = (static_cast<uint64_t>(t) * HC + s) * H;
                        hix2_qwen4_ple_gate_stream(
                            reinterpret_cast<G_CPTR(uint16_t)>(st->s_va) + str_off,
                            reinterpret_cast<G_CPTR(uint16_t)>(st->ple_key_va) + str_off,
                            reinterpret_cast<G_CPTR(uint16_t)>(st->ple_val_va) + static_cast<uint64_t>(t) * H,
                            reinterpret_cast<G_CPTR(uint16_t)>(lay->ple_norm_key_va) + static_cast<uint64_t>(s) * H,
                            reinterpret_cast<G_CPTR(uint16_t)>(lay->ple_norm_query_va) + static_cast<uint64_t>(s) * H,
                            reinterpret_cast<G_CPTR(uint16_t)>(lay->ple_norm_conv_va) + static_cast<uint64_t>(s) * H,
                            reinterpret_cast<G_PTR(uint16_t)>(st->ple_gated_va) + str_off,
                            reinterpret_cast<G_PTR(uint16_t)>(st->ple_conv_in_va) + str_off,
                            H, st->rms_eps, tid, smem.red);
                        if (tc + mega_ctas < tot_tc) __syncthreads();
                    }
                    mega_grid_sync<true, false, false, true, IS_TP>(state_va, &s_loop.step_gen);

                    const uint32_t g_stride = uniform_u32(mega_ctas * kMegaThreads);
                    G_PTR(uint16_t) h_io = reinterpret_cast<G_PTR(uint16_t)>(st->s_va);
                    G_CPTR(uint16_t) gated = reinterpret_cast<G_CPTR(uint16_t)>(st->ple_gated_va);
                    G_CPTR(uint16_t) conv_in = reinterpret_cast<G_CPTR(uint16_t)>(st->ple_conv_in_va);
                    G_CPTR(uint16_t) conv_w_base = reinterpret_cast<G_CPTR(uint16_t)>(lay->ple_conv1d_va);
                    G_CPTR(uint16_t) st_r0 = reinterpret_cast<G_CPTR(uint16_t)>(sls->ple_conv_state_va);

                    for (uint32_t c = cta * kMegaThreads + tid; c < HCH; c += g_stride) {
                        G_CPTR(uint16_t) cw = conv_w_base + static_cast<uint64_t>(c) * K;
                        const uint64_t c_st_off = static_cast<uint64_t>(c) * state_len;
                        for (uint32_t t = 0u; t < m_tokens; ++t) {
                            const uint64_t ct = static_cast<uint64_t>(t) * HCH + c;
                            const uint16_t cin = conv_in[ct];
                            G_CPTR(uint16_t) cur_r = (t == 0u) ? st_r0
                                : reinterpret_cast<G_CPTR(uint16_t)>(get_sls_for_layer(uniform_u32(s_loop.b_out[t - 1u]), l, u_num_layers)->ple_conv_state_va);
                            G_PTR(uint16_t) cur_w = reinterpret_cast<G_PTR(uint16_t)>(get_sls_for_layer(uniform_u32(s_loop.b_out[t]), l, u_num_layers)->ple_conv_state_va);
                            float y = 0.0f;
                            for (uint32_t k = 0u; k < K; ++k) {
                                const int32_t src_t = -static_cast<int32_t>((K - 1u - k) * dil);
                                const float xv = (src_t < 0)
                                    ? ((static_cast<int32_t>(state_len) + src_t >= 0) ? hix2_h_bits2f(cur_r[c_st_off + static_cast<uint32_t>(static_cast<int32_t>(state_len) + src_t)]) : 0.0f)
                                    : hix2_h_bits2f(cin);
                                y += hix2_h_bits2f(cw[k]) * xv;
                            }
                            const float yr = hix2_round_f16_f(y);
                            const float act = yr / (1.0f + expf(-yr));
                            h_io[ct] = hix2_f2h_bits(hix2_h_bits2f(h_io[ct]) + hix2_h_bits2f(gated[ct]) + act);
                            for (uint32_t j = 0u; j < state_len; ++j) {
                                const int32_t src_t = 1 - static_cast<int32_t>(state_len) + static_cast<int32_t>(j);
                                cur_w[c_st_off + j] = (src_t < 0)
                                    ? cur_r[c_st_off + static_cast<uint32_t>(static_cast<int32_t>(state_len) + src_t)]
                                    : cin;
                            }
                        }
                    }
                    mega_grid_sync<true, false, false, true, IS_TP>(state_va, &s_loop.step_gen);
                }
                hix2_qwen4_prof_mark<EnableProfile, StateT>(state_va, 1u, cta, tid);
                }
            }

            // 2b. Attention mHC input -> blk_in_va & hc_inj_va + init attn control state
            if constexpr (kHasLayer) {
                Q4_PHASE_CTA_TID;
                Q4_PHASE_LAYER_VARS;
                const bool s_hat_r = (uniform_u32(s_loop.s_hat_ready) != 0u);
                qwen4_hc_sublayer_in_unified<IsVerify, IS_TP, 1u>(
                    state_va, &s_loop.step_gen, m_tokens,
                    lay->attn_hc_norm_va, lay->attn_hc_down_va, lay->attn_hc_up_va, lay->attn_hc_inj_va,
                    st_l->blk_in_va, s_hat_r, lay);
                hix2_qwen4_prof_mark<EnableProfile, StateT>(state_va, 2u, cta, tid);
                const bool gdn_mode = (uniform_u32(lay->attn_type) == HIX2_QWEN4_ATTN_GDN);
                if (tid == 0u) {
                    s_loop.is_gdn = gdn_mode ? 1u : 0u;
                    s_loop.attn_grid_sk = 1u;
                    s_loop.attn_x_sc = 0.0f;
                    s_loop.run_lds_attn_proj = 0u;
                    s_loop.attn_out_desc_va = gdn_mode ? lay->gdn_out_descs_va : lay->qsa_o_descs_va;
                    s_loop.attn_in_va = gdn_mode ? st_l->gdn_out_va : st_l->qsa_attn_out_va;
                    s_loop.phase = gdn_mode ? 1u : 2u;
                    s_loop.run_gem = 0u;
                }
            }
            break;
            }
            case 1u: {
            if constexpr (kHasGdn) {
            // 2c-GDN. Wave G1: FWHT quant(s) + in_proj_a + in_proj_b
            {
                Q4_PHASE_WAVES;
                Q4_PHASE_LAYER_VARS;
                G_CPTR(StateT) st = st_l;
                    const bool z_matched = qquant_matches<IS_V6>(lay->gdn_qkv_descs_va, lay->gdn_z_descs_va);
                    const uint32_t n_fwht_groups = z_matched ? 1u : 2u;
                    const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
                    const uint32_t H = uniform_u32(st->hidden_size);
                    const uint32_t h_v = uniform_u32(st->linear_num_value_heads);

                    if constexpr (!IsVerify) {
                        if (cta == 0u) {
                            qwen4_fwht_quant_desc<IS_V6>(st->blk_in_va, lay->gdn_qkv_descs_va, st->x_i8_va, st->x_sc_va, smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                        }
                        if (!z_matched) {
                            if (mega_ctas > 1u) {
                                if (cta == 1u) {
                                    qwen4_fwht_quant_desc<IS_V6>(st->blk_in_va, lay->gdn_z_descs_va, st->aux_x_i8_0_va, st->aux_x_sc_0_va, smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                                }
                            } else {
                                __syncthreads();
                                qwen4_fwht_quant_desc<IS_V6>(st->blk_in_va, lay->gdn_z_descs_va, st->aux_x_i8_0_va, st->aux_x_sc_0_va, smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                            }
                        }

                        if (mega_ctas > n_fwht_groups) {
                            const uint32_t rem_ctas = uniform_u32(mega_ctas - n_fwht_groups);
                            const uint32_t ab_rows = uniform_u32(2u * h_v);
                            if ((H & 7u) == 0u &&
                                ((st->blk_in_va | lay->gdn_in_proj_a_va | lay->gdn_in_proj_b_va) & 15ull) == 0ull &&
                                rem_ctas >= ab_rows) {
                                if (cta >= n_fwht_groups && cta < n_fwht_groups + ab_rows && wave == 0u) {
                                    const uint32_t r_ab = uniform_u32(cta - n_fwht_groups);
                                    const bool is_b = (r_ab >= h_v);
                                    const uint32_t r_idx = is_b ? (r_ab - h_v) : r_ab;
                                    const uint64_t w_va = is_b ? lay->gdn_in_proj_b_va : lay->gdn_in_proj_a_va;
                                    const uint64_t out_va = is_b ? st->gdn_b_va : st->gdn_a_va;
                                    const uint32_t n_v4 = uniform_u32(H >> 3);
                                    G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(st->blk_in_va);
                                    G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(w_va) + static_cast<uint64_t>(r_idx) * n_v4;
                                    float s0 = 0.0f;
                                    float s1 = 0.0f;
                                    uint32_t p = 0u;
                                    for (; p + 64u <= n_v4; p += 64u) {
                                        const uint4 xv0 = x4[p + lane];
                                        const uint4 xv1 = x4[p + lane + 32u];
                                        const uint4 wv0 = hix2_load_u4_slc(&w4[p + lane]);
                                        const uint4 wv1 = hix2_load_u4_slc(&w4[p + lane + 32u]);
                                        s0 = hix2_dot2_u32(xv0.x, wv0.x, s0); s0 = hix2_dot2_u32(xv0.y, wv0.y, s0);
                                        s0 = hix2_dot2_u32(xv0.z, wv0.z, s0); s0 = hix2_dot2_u32(xv0.w, wv0.w, s0);
                                        s1 = hix2_dot2_u32(xv1.x, wv1.x, s1); s1 = hix2_dot2_u32(xv1.y, wv1.y, s1);
                                        s1 = hix2_dot2_u32(xv1.z, wv1.z, s1); s1 = hix2_dot2_u32(xv1.w, wv1.w, s1);
                                    }
                                    for (; p + lane < n_v4; p += 32u) {
                                        const uint4 xv = x4[p + lane];
                                        const uint4 wv = hix2_load_u4_slc(&w4[p + lane]);
                                        s0 = hix2_dot2_u32(xv.x, wv.x, s0); s0 = hix2_dot2_u32(xv.y, wv.y, s0);
                                        s0 = hix2_dot2_u32(xv.z, wv.z, s0); s0 = hix2_dot2_u32(xv.w, wv.w, s0);
                                    }
                                    const float acc = hix2_wave_sum_f32(s0 + s1);
                                    if (lane == 0u) reinterpret_cast<G_PTR(uint16_t)>(out_va)[r_idx] = hix2_f2h_bits(acc);
                                }
                            } else if (cta >= n_fwht_groups) {
                                const uint32_t n_v4 = uniform_u32(H >> 3);
                                G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(st->blk_in_va);
                                for (uint32_t p = tid; p < n_v4; p += kMegaThreads) smem.gemv.xs4[p] = x4[p];
                                __syncthreads();
                                const uint32_t g_w = uniform_u32((cta - n_fwht_groups) * kMegaWaves + wave);
                                const uint32_t g_tw = uniform_u32(rem_ctas * kMegaWaves);
                                dense_gemv_f16_lds(smem.gemv.xs4, lay->gdn_in_proj_a_va, st->gdn_a_va, h_v, H, g_w, g_tw, lane);
                                dense_gemv_f16_lds(smem.gemv.xs4, lay->gdn_in_proj_b_va, st->gdn_b_va, h_v, H, g_w, g_tw, lane);
                            }
                            mega_grid_sync<true, true, false, false, IS_TP>(state_va, &s_loop.step_gen);
                        } else {
                            mega_grid_sync<true, true, false, false, IS_TP>(state_va, &s_loop.step_gen);
                            const uint32_t n_v4 = uniform_u32(H >> 3);
                            G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(st->blk_in_va);
                            for (uint32_t p = tid; p < n_v4; p += kMegaThreads) smem.gemv.xs4[p] = x4[p];
                            __syncthreads();
                            dense_gemv_f16_lds(smem.gemv.xs4, lay->gdn_in_proj_a_va, st->gdn_a_va, h_v, H, global_wave, total_waves, lane);
                            dense_gemv_f16_lds(smem.gemv.xs4, lay->gdn_in_proj_b_va, st->gdn_b_va, h_v, H, global_wave, total_waves, lane);
                            mega_grid_sync<true, true, false, false, IS_TP>(state_va, &s_loop.step_gen);
                        }
                    } else {
                        const uint32_t n_fwht = uniform_u32(n_fwht_groups * m_tokens);
                        for (uint32_t f = cta; f < n_fwht; f += mega_ctas) {
                            const uint32_t grp = f / m_tokens;
                            const uint32_t t = f - grp * m_tokens;
                            const uint64_t fwht_desc_va = (grp == 0u) ? lay->gdn_qkv_descs_va : lay->gdn_z_descs_va;
                            const uint64_t fwht_i8_va = (grp == 0u) ? st->x_i8_va : st->aux_x_i8_0_va;
                            const uint64_t fwht_sc_va = (grp == 0u) ? st->x_sc_va : st->aux_x_sc_0_va;
                            qwen4_fwht_quant_row_offset<IS_V6>(
                                st->blk_in_va, H, t, t,
                                qdesc_inv_col_scale_va<IS_V6>(fwht_desc_va),
                                fwht_i8_va, fwht_sc_va, H,
                                qdesc_rot_in<IS_V6>(fwht_desc_va), HIX2_ACT_SWIGLU_NONE,
                                qdesc_col_off<IS_V6>(fwht_desc_va), qdesc_col_seed<IS_V6>(fwht_desc_va),
                                smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                            if (f + mega_ctas < n_fwht) __syncthreads();
                        }
                        const bool overlap = (mega_ctas > n_fwht);
                        if (!overlap) {
                            mega_grid_sync<true, true, false, true, IS_TP>(state_va, &s_loop.step_gen);
                        }
                        if (!overlap || cta >= n_fwht) {
                            const uint32_t g_cta = overlap ? uniform_u32(cta - n_fwht) : cta;
                            const uint32_t g_ctas = overlap ? uniform_u32(mega_ctas - n_fwht) : mega_ctas;
                            const uint32_t g_w = uniform_u32(g_cta * kMegaWaves + wave);
                            const uint32_t g_tw = uniform_u32(g_ctas * kMegaWaves);
                            dense_gemm_f16_lds_m<IS_V6>(
                                st->blk_in_va, lay->gdn_in_proj_a_va, st->gdn_a_va, m_tokens, h_v, H, h_v, 0u,
                                g_cta, g_ctas, tid, g_w, g_tw, lane, smem.gemv.xs4,
                                lay->gdn_in_proj_b_va, st->gdn_b_va, h_v, h_v, true);
                        }
                        mega_grid_sync<true, true, false, true, IS_TP>(state_va, &s_loop.step_gen);
                    }
                }

                // Wave G2: QKV and Z GEMVs/GEMMs (v5 or v6)
                {
                    Q4_PHASE_WAVES;
                    Q4_PHASE_LAYER_VARS;
                    G_CPTR(StateT) st = st_l;
                    const uint32_t h_k = uniform_u32(st->linear_num_key_heads);
                    const uint32_t d_k = uniform_u32(st->linear_key_head_dim);
                    const uint32_t h_v = uniform_u32(st->linear_num_value_heads);
                    const uint32_t d_v = uniform_u32(st->linear_value_head_dim);
                    const uint32_t vdim = uniform_u32(h_v * d_v);
                    const uint32_t c_gdn = uniform_u32(2u * h_k * d_k + vdim);
                    const uint32_t wg_qkv = qdesc_work_groups<IS_V6>(lay->gdn_qkv_descs_va);
                    const uint32_t wg_z = qdesc_work_groups<IS_V6>(lay->gdn_z_descs_va);
                    const uint32_t wg_tot = uniform_u32(wg_qkv + wg_z);
                    const bool z_matched = qquant_matches<IS_V6>(lay->gdn_qkv_descs_va, lay->gdn_z_descs_va);
                    const uint64_t z_i8_va = z_matched ? st->x_i8_va : st->aux_x_i8_0_va;
                    const uint64_t z_sc_va = z_matched ? st->x_sc_va : st->aux_x_sc_0_va;
                    const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
                    const uint32_t H = uniform_u32(st->hidden_size);

                    if constexpr (!IsVerify && !IS_V6) {
                        auto resolve_g2 = [&](uint32_t gi, uint64_t& x_i8_va, uint64_t& x_sc_va, uint64_t& desc_va,
                                              uint64_t& out_va, uint32_t& g, uint32_t& m_base, uint64_t& out_off) {
                            if (gi < wg_qkv) {
                                x_i8_va = st->x_i8_va; x_sc_va = st->x_sc_va;
                                desc_va = lay->gdn_qkv_descs_va; out_va = st->gdn_qkv_va;
                                g = gi;
                            } else {
                                x_i8_va = z_i8_va; x_sc_va = z_sc_va;
                                desc_va = lay->gdn_z_descs_va; out_va = st->gdn_z_va;
                                g = gi - wg_qkv;
                            }
                            m_base = 0u; out_off = 0ull;
                        };
#if defined(HIX2_RDNA2)
                        qwen4_v5_gemv_sk_dispatch<1u>(wg_tot, cta, mega_ctas, tid, smem.sk.s_red.sk_i, resolve_g2);
#else
                        qwen4_v5_gemv_sk_dispatch<2u>(wg_tot, cta, mega_ctas, tid, smem.sk.s_red.sk_i, resolve_g2);
#endif
                        mega_grid_sync<true, false, false, false, IS_TP>(state_va, &s_loop.step_gen);
                        if (tid == 0u) {
                            s_loop.phase = 3u;
                            s_loop.run_gem = 0u;
                        }
                    } else {
                        bool use_lds = false;
                        uint64_t p_off = 0ull;
                        const bool s0_ns = IS_V6 ? qdesc_v6_is_non_soa(lay->gdn_qkv_descs_va) : false;
                        const bool s1_ns = IS_V6 ? qdesc_v6_is_non_soa(lay->gdn_z_descs_va) : false;
                        const bool all_ns0 = IS_V6 && s0_ns && s1_ns;
                        if constexpr (IsVerify) {
                            const uint32_t tot_x4 = (m_tokens * H) >> 4;
                            const uint32_t n_bufs = z_matched ? 1u : 2u;
#ifdef HIX2_QWEN4_SHARED_INCLUDE
                            const uint64_t x_cap = all_ns0 ? sizeof(smem.sk.v6_non_soa.x_i8) : sizeof(smem.sk.x_i8);
#else
                            const uint64_t x_cap = sizeof(smem.sk.x_i8);
#endif
                            use_lds = (n_bufs * tot_x4 * 16ull <= x_cap);
                            if (use_lds) {
#ifdef HIX2_QWEN4_SHARED_INCLUDE
                                L_PTR(uint4) dst_x = all_ns0 ? smem.sk.v6_non_soa.x_i8 : smem.sk.x_i8;
#else
                                L_PTR(uint4) dst_x = smem.sk.x_i8;
#endif
                                G_CPTR(uint4) p0 = reinterpret_cast<G_CPTR(uint4)>(st->x_i8_va);
                                for (uint32_t p = tid; p < tot_x4; p += kMegaThreads) dst_x[p] = p0[p];
                                if (!z_matched) {
                                    G_CPTR(uint4) p1 = reinterpret_cast<G_CPTR(uint4)>(z_i8_va);
                                    for (uint32_t p = tid; p < tot_x4; p += kMegaThreads) dst_x[tot_x4 + p] = p1[p];
                                    for (uint32_t t = 0u; t < m_tokens && t < 6u; ++t) {
                                        p_off |= static_cast<uint64_t>(m_tokens + t) << (t * 10u);
                                    }
                                }
                            }
                        }
                        if (tid == 0u) {
                            uint32_t ns_flags = 0u;
                            if constexpr (IS_V6) {
                                if (all_ns0) ns_flags |= 16u;
                                if (s0_ns || s1_ns) ns_flags |= 32u;
                                if (IsVerify && qdesc_v6_is_plain8_soa(lay->gdn_qkv_descs_va) &&
                                    qdesc_v6_is_plain8_soa(lay->gdn_z_descs_va)) ns_flags |= 64u;
                            }
                            s_loop.v6.site = 0u;
                            s_loop.v6.tot = wg_tot;
                            s_loop.v6.u0 = wg_qkv;
                            s_loop.v6.u1 = c_gdn;
                            s_loop.v6.u2 = vdim;
                            s_loop.v6.va0 = z_i8_va;
                            s_loop.v6.va1 = z_sc_va;
                            s_loop.v6.va2 = p_off;
                            s_loop.v6.flags = (z_matched ? 8u : 0u) | (use_lds ? 2u : 0u) | ns_flags;
                            s_loop.phase = 3u;
                            s_loop.run_gem = 1u;
                        }
                    }
                }
            }
                break;
            }
            case 3u: {
            if constexpr (kHasGdn) {
                {
                    Q4_PHASE_CTA_TID;
                    hix2_qwen4_prof_mark<EnableProfile, StateT>(state_va, 3u, cta, tid);
                }

                // Wave G3: optional unrots (with TP split-slice & v6 post-unrot row_scale) + gdn_conv_silu
                {
                    Q4_PHASE_WAVES;
                    Q4_PHASE_LAYER_VARS;
                    G_CPTR(StateT) st = st_l;
                    const uint32_t h_k = uniform_u32(st->linear_num_key_heads);
                    const uint32_t d_k = uniform_u32(st->linear_key_head_dim);
                    const uint32_t h_v = uniform_u32(st->linear_num_value_heads);
                    const uint32_t d_v = uniform_u32(st->linear_value_head_dim);
                    const uint32_t k_dim = uniform_u32(h_k * d_k);
                    const uint32_t vdim = uniform_u32(h_v * d_v);
                    const uint32_t c_gdn = uniform_u32(2u * k_dim + vdim);
                    const bool rot_qkv = (qdesc_rot_out<IS_V6>(lay->gdn_qkv_descs_va) > 1u);
                    const bool rot_z = (qdesc_rot_out<IS_V6>(lay->gdn_z_descs_va) > 1u);
                    if (rot_qkv || rot_z) {
                        if (rot_qkv) {
                            const uint32_t qkv_rseed = qdesc_row_seed<IS_V6>(lay->gdn_qkv_descs_va);
                            const uint64_t qkv_prs = qdesc_needs_post_rs<IS_V6>(lay->gdn_qkv_descs_va) ? qdesc_row_scale_va<IS_V6>(lay->gdn_qkv_descs_va) : 0ull;
                            if constexpr (IS_TP) {
                                if constexpr (IsVerify) {
                                    #pragma nounroll
                                    for (uint32_t seg_raw = 0u; seg_raw < 3u; ++seg_raw) {
                                        const uint32_t seg = uniform_u32(seg_raw);
                                        const uint32_t seg_off = (seg == 0u) ? 0u : ((seg == 1u) ? k_dim : (2u * k_dim));
                                        const uint32_t seg_cols = (seg == 2u) ? vdim : k_dim;
                                        const uint32_t seg_roff = (seg == 0u) ? st->gdn_q_row_off
                                            : ((seg == 1u) ? st->gdn_k_row_off : st->gdn_v_row_off);
                                        const uint64_t seg_prs = qkv_prs
                                            ? (qkv_prs + static_cast<uint64_t>(seg_off) * 4ull)
                                            : 0ull;
                                        qwen4_unrot128_rows(
                                            st->gdn_qkv_va + static_cast<uint64_t>(seg_off) * 2ull,
                                            m_tokens, seg_cols, c_gdn, seg_roff, qkv_rseed, seg_prs,
                                            0u, false, global_wave, total_waves, lane);
                                    }
                                } else {
                                    qwen4_unrot128_rows(st->gdn_qkv_va, m_tokens, k_dim, c_gdn, st->gdn_q_row_off, qkv_rseed, qkv_prs, 0u, false, global_wave, total_waves, lane);
                                    qwen4_unrot128_rows(st->gdn_qkv_va + static_cast<uint64_t>(k_dim) * 2ull, m_tokens, k_dim, c_gdn, st->gdn_k_row_off, qkv_rseed, qkv_prs ? (qkv_prs + static_cast<uint64_t>(k_dim) * 4ull) : 0ull, 0u, false, global_wave, total_waves, lane);
                                    qwen4_unrot128_rows(st->gdn_qkv_va + static_cast<uint64_t>(2u * k_dim) * 2ull, m_tokens, vdim, c_gdn, st->gdn_v_row_off, qkv_rseed, qkv_prs ? (qkv_prs + static_cast<uint64_t>(2u * k_dim) * 4ull) : 0ull, 0u, false, global_wave, total_waves, lane);
                                }
                            } else {
                                qwen4_unrot128_rows(st->gdn_qkv_va, m_tokens, c_gdn, c_gdn, qdesc_row_off<IS_V6>(lay->gdn_qkv_descs_va), qkv_rseed, qkv_prs, 0u, false, global_wave, total_waves, lane);
                            }
                        }
                        if (rot_z) {
                            const uint32_t z_rseed = qdesc_row_seed<IS_V6>(lay->gdn_z_descs_va);
                            const uint64_t z_prs = qdesc_needs_post_rs<IS_V6>(lay->gdn_z_descs_va) ? qdesc_row_scale_va<IS_V6>(lay->gdn_z_descs_va) : 0ull;
                            const uint32_t z_roff = IS_TP ? st->gdn_z_row_off : qdesc_row_off<IS_V6>(lay->gdn_z_descs_va);
                            qwen4_unrot128_rows(st->gdn_z_va, m_tokens, vdim, vdim, z_roff, z_rseed, z_prs, 0u, false, global_wave, total_waves, lane);
                        }
                        mega_grid_sync<true, false, false, IsVerify, IS_TP>(state_va, &s_loop.step_gen);
                    }

                    const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
                    const uint32_t g_stride = uniform_u32(mega_ctas * kMegaThreads);
                    G_PTR(uint16_t) qkv = reinterpret_cast<G_PTR(uint16_t)>(st->gdn_qkv_va);
                    G_CPTR(uint16_t) cw_base = reinterpret_cast<G_CPTR(uint16_t)>(lay->gdn_conv1d_va);
                    G_CPTR(uint16_t) st_r0 = reinterpret_cast<G_CPTR(uint16_t)>(sls->gdn_conv_state_va);
                    const bool cw_aligned = ((lay->gdn_conv1d_va & 7ull) == 0ull);
                    for (uint32_t c = cta * kMegaThreads + tid; c < c_gdn; c += g_stride) {
                        G_CPTR(uint16_t) cw = cw_base + static_cast<uint64_t>(c) * 4u;
                        const uint64_t cst_off = static_cast<uint64_t>(c) * 3u;
                        uint16_t h0 = st_r0[cst_off + 0u];
                        uint16_t h1 = st_r0[cst_off + 1u];
                        uint16_t h2 = st_r0[cst_off + 2u];
                        uint16_t w0, w1, w2, w3;
                        if (cw_aligned) {
                            const uint2 cw2 = *reinterpret_cast<G_CPTR(uint2)>(cw);
                            w0 = static_cast<uint16_t>(cw2.x & 0xFFFFu);
                            w1 = static_cast<uint16_t>(cw2.x >> 16);
                            w2 = static_cast<uint16_t>(cw2.y & 0xFFFFu);
                            w3 = static_cast<uint16_t>(cw2.y >> 16);
                        } else {
                            w0 = cw[0]; w1 = cw[1]; w2 = cw[2]; w3 = cw[3];
                        }
                        const float fw0 = hix2_h_bits2f(w0), fw1 = hix2_h_bits2f(w1), fw2 = hix2_h_bits2f(w2), fw3 = hix2_h_bits2f(w3);
                        if constexpr (!IsVerify) {
                            const uint16_t xb = qkv[c];
                            const float y = fw0 * hix2_h_bits2f(h0) + fw1 * hix2_h_bits2f(h1) + fw2 * hix2_h_bits2f(h2) + fw3 * hix2_h_bits2f(xb);
                            G_PTR(uint16_t) cst = reinterpret_cast<G_PTR(uint16_t)>(sls->gdn_conv_state_va) + cst_off;
                            cst[0] = h1; cst[1] = h2; cst[2] = xb;
                            qkv[c] = hix2_f2h_bits(y / (1.0f + expf(-y)));
                        } else {
                            for (uint32_t t = 0u; t < m_tokens; ++t) {
                                const uint64_t qkv_idx = static_cast<uint64_t>(t) * c_gdn + c;
                                const uint16_t xb = qkv[qkv_idx];
                                const float y = fw0 * hix2_h_bits2f(h0) + fw1 * hix2_h_bits2f(h1) + fw2 * hix2_h_bits2f(h2) + fw3 * hix2_h_bits2f(xb);
                                qkv[qkv_idx] = hix2_f2h_bits(y / (1.0f + expf(-y)));
                                h0 = h1; h1 = h2; h2 = xb;
                                G_PTR(uint16_t) cst_w = reinterpret_cast<G_PTR(uint16_t)>(get_sls_for_layer(uniform_u32(s_loop.b_out[t]), l, u_num_layers)->gdn_conv_state_va) + cst_off;
                                cst_w[0] = h0; cst_w[1] = h1; cst_w[2] = h2;
                            }
                        }
                    }
                    mega_grid_sync<true, false, false, IsVerify, IS_TP>(state_va, &s_loop.step_gen);
                }

                // Wave G4a & G4b
                {
                    Q4_PHASE_WAVES;
                    Q4_PHASE_LAYER_VARS;
                    G_CPTR(StateT) st = st_l;
                    const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
                    const uint32_t h_k = uniform_u32(st->linear_num_key_heads);
                    const uint32_t h_v = uniform_u32(st->linear_num_value_heads);
                    const uint32_t total_halves = uniform_u32(h_v * 2u);
                    const uint32_t half = tid >> 7;
                    const uint32_t htid = tid & 127u;
                    const uint32_t hwave = htid >> 5;
                    const uint32_t hlane = htid & 31u;
                    const uint32_t k_off = uniform_u32(h_k * 128u);
                    const uint32_t v_off = uniform_u32(2u * k_off);
                    const uint32_t c_gdn = uniform_u32(v_off + h_v * 128u);
                    const uint32_t hv_per_hk = uniform_u32(h_v / h_k);
                    const float rms_eps = st->rms_eps;
                    const float q_scale = st->gdn_q_scale;
                    G_CPTR(uint16_t) __restrict__ qkv_base = reinterpret_cast<G_CPTR(uint16_t)>(st->gdn_qkv_va);
                    G_CPTR(uint16_t) __restrict__ a_base = reinterpret_cast<G_CPTR(uint16_t)>(st->gdn_a_va);
                    G_CPTR(uint16_t) __restrict__ b_base = reinterpret_cast<G_CPTR(uint16_t)>(st->gdn_b_va);
                    G_CPTR(float) __restrict__ a_log_p = reinterpret_cast<G_CPTR(float)>(lay->gdn_a_log_va);
                    G_CPTR(uint16_t) __restrict__ dt_bias_p = reinterpret_cast<G_CPTR(uint16_t)>(lay->gdn_dt_bias_va);
                    G_PTR(float) __restrict__ y_raw_base = reinterpret_cast<G_PTR(float)>(st->gdn_y_raw_va);
                    const uint32_t vdim = uniform_u32(h_v * 128u);

                    if constexpr (!IsVerify) {
                        G_PTR(float) __restrict__ rec_base = reinterpret_cast<G_PTR(float)>(sls->gdn_rec_state_va);
                        for (uint32_t half_idx = cta; half_idx < total_halves; half_idx = uniform_u32(half_idx + mega_ctas)) {
                            const uint32_t hv = uniform_u32(half_idx >> 1);
                            const uint32_t half_hv = uniform_u32(half_idx & 1u);
                            const uint32_t hk = uniform_u32(hv / hv_per_hk);
                            const uint32_t half_off = uniform_u32(half_hv * 64u);

                            if (tid < 64u) {
                                smem.gdn_rec.s_v[0][tid] = hix2_h_bits2f(qkv_base[v_off + hv * 128u + half_off + tid]);
                            }
                            const uint32_t qk_off = (half == 0u) ? (hk * 128u + htid) : (k_off + hk * 128u + htid);
                            const float qk_val = hix2_h_bits2f(qkv_base[qk_off]);
                            const float sq_sum = hix2_wave_sum_f32(qk_val * qk_val);
                            if (hlane == 0u) smem.gdn_rec.s_red[half][hwave] = sq_sum;
                            if (htid == 0u) {
                                if (half == 0u) {
                                    const float neg_exp_a_log = -expf(a_log_p[hv]);
                                    const float x_dt = hix2_h_bits2f(a_base[hv]) + hix2_h_bits2f(dt_bias_p[hv]);
                                    const float sp = (x_dt > 20.0f) ? x_dt : log1pf(expf(x_dt));
                                    smem.gdn_rec.s_decay[0] = expf(neg_exp_a_log * sp);
                                } else {
                                    smem.gdn_rec.s_beta[0] = 1.0f / (1.0f + expf(-hix2_h_bits2f(b_base[hv])));
                                }
                            }
                            __syncthreads();

                            const float red_sum = smem.gdn_rec.s_red[half][0] + smem.gdn_rec.s_red[half][1] +
                                                  smem.gdn_rec.s_red[half][2] + smem.gdn_rec.s_red[half][3];
                            if (half == 0u) {
                                smem.gdn_rec.s_q[0][htid] = qk_val * (rsqrtf(red_sum + rms_eps) * q_scale);
                            } else {
                                smem.gdn_rec.s_k[0][htid] = qk_val * rsqrtf(red_sum + rms_eps);
                            }
                            __syncthreads();

                            const float decay = __builtin_bit_cast(float, uniform_u32(__builtin_bit_cast(uint32_t, smem.gdn_rec.s_decay[0])));
                            const float beta = __builtin_bit_cast(float, uniform_u32(__builtin_bit_cast(uint32_t, smem.gdn_rec.s_beta[0])));
                            const f32x4 k4 = *reinterpret_cast<const f32x4*>(&smem.gdn_rec.s_k[0][lane * 4u]);
                            const f32x4 q4 = *reinterpret_cast<const f32x4*>(&smem.gdn_rec.s_q[0][lane * 4u]);
                            G_PTR(float) __restrict__ y_row = y_raw_base + static_cast<uint64_t>(hv) * 128u + half_off + wave;
                            G_PTR(f32x4) __restrict__ state_w = reinterpret_cast<G_PTR(f32x4)>(
                                rec_base + (static_cast<uint64_t>(hv) * 128u + half_off + wave) * 128u) + lane;
                            auto finish_g4a_row = [&](G_PTR(f32x4) __restrict__ sp_j, f32x4 sr, float v_val, uint32_t j_off) {
                                const float v_pred = hix2_wave_sum_f32(sr[0] * k4[0] + sr[1] * k4[1] + sr[2] * k4[2] + sr[3] * k4[3]);
                                sr += (beta * (v_val - v_pred)) * k4;
                                *sp_j = sr;
                                const float yj = hix2_wave_sum_f32(sr[0] * q4[0] + sr[1] * q4[1] + sr[2] * q4[2] + sr[3] * q4[3]);
                                if (lane == 0u) y_row[j_off] = yj;
                            };
                            f32x4 cur0 = state_w[0];
                            f32x4 cur1 = state_w[8u * 32u];
                            #pragma nounroll
                            for (uint32_t r = 0u; r < 8u; r += 2u) {
                                f32x4 nxt0, nxt1;
                                if (r + 2u < 8u) {
                                    nxt0 = state_w[(r + 2u) * 8u * 32u];
                                    nxt1 = state_w[(r + 3u) * 8u * 32u];
                                }
                                const float va = smem.gdn_rec.s_v[0][r * 8u + wave];
                                const float vb = smem.gdn_rec.s_v[0][(r + 1u) * 8u + wave];
                                finish_g4a_row(state_w + r * 8u * 32u, cur0 * decay, va, r * 8u);
                                finish_g4a_row(state_w + (r + 1u) * 8u * 32u, cur1 * decay, vb, (r + 1u) * 8u);
                                if (r + 2u < 8u) { cur0 = nxt0; cur1 = nxt1; }
                            }
                            if (half_idx + mega_ctas < total_halves) __syncthreads();
                        }
                        mega_grid_sync<true, false, false, false, IS_TP>(state_va, &s_loop.step_gen);
                        hix2_qwen4_prof_mark<EnableProfile, StateT>(state_va, 4u, cta, tid);

                        G_CPTR(float) y_raw_c = reinterpret_cast<G_CPTR(float)>(st->gdn_y_raw_va);
                        G_CPTR(uint16_t) z_p = reinterpret_cast<G_CPTR(uint16_t)>(st->gdn_z_va);
                        G_CPTR(uint16_t) nw_p = reinterpret_cast<G_CPTR(uint16_t)>(lay->gdn_norm_va);
                        G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(st->gdn_out_va);
                        const uint32_t gate_type = uniform_u32(st->output_gate_type);
                        const uint64_t dgdn_out = lay->gdn_out_descs_va;
                        const bool fuse_g4b_g5 = (vdim <= 4096u) &&
                                                 (qdesc_rot_in<IS_V6>(dgdn_out) == 128u) &&
                                                 (qdesc_k_cols<IS_V6>(dgdn_out) == vdim) &&
                                                 ((st->gdn_y_raw_va & 15ull) == 0ull) &&
                                                 (((st->gdn_z_va | lay->gdn_norm_va) & 7ull) == 0ull);
                        if (fuse_g4b_g5) {
                            const uint2 nw_u2 = *reinterpret_cast<G_CPTR(uint2)>(nw_p + lane * 4u);
                            const uint16_t* nw_h = reinterpret_cast<const uint16_t*>(&nw_u2);
                            float nw4[4];
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) nw4[i] = hix2_h_bits2f(nw_h[i]);
                            G_CPTR(uint16_t) ics = reinterpret_cast<G_CPTR(uint16_t)>(qdesc_inv_col_scale_va<IS_V6>(dgdn_out));
                            const uint32_t col_off = qdesc_col_off<IS_V6>(dgdn_out);
                            const uint32_t col_seed = qdesc_col_seed<IS_V6>(dgdn_out);
                            float am = 0.0f;
                            for (uint32_t hv = wave; hv < h_v; hv += 8u) {
                                const uint32_t hv_base = hv * 128u;
                                const uint32_t base_c = hv_base + lane * 4u;
                                const float4 y4 = *reinterpret_cast<G_CPTR(float4)>(y_raw_c + base_c);
                                smem.fwht.lds_tiles[hv_base + lane * 4u + 0u] = y4.x;
                                smem.fwht.lds_tiles[hv_base + lane * 4u + 1u] = y4.y;
                                smem.fwht.lds_tiles[hv_base + lane * 4u + 2u] = y4.z;
                                smem.fwht.lds_tiles[hv_base + lane * 4u + 3u] = y4.w;
                                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                                const float q0 = smem.fwht.lds_tiles[hv_base + lane];
                                const float q1 = smem.fwht.lds_tiles[hv_base + 32u + lane];
                                const float q2 = smem.fwht.lds_tiles[hv_base + 64u + lane];
                                const float q3 = smem.fwht.lds_tiles[hv_base + 96u + lane];
                                const float sq = hix2_wave_sum_f32(q0 * q0) + hix2_wave_sum_f32(q1 * q1) +
                                                 hix2_wave_sum_f32(q2 * q2) + hix2_wave_sum_f32(q3 * q3);
                                const float inv_rms_y = rsqrtf(sq / 128.0f + st->rms_eps);
                                const uint2 z_u2 = *reinterpret_cast<G_CPTR(uint2)>(z_p + base_c);
                                const uint16_t* z_h = reinterpret_cast<const uint16_t*>(&z_u2);
                                const float y_arr[4] = { y4.x, y4.y, y4.z, y4.w };
                                float tmp[4];
                                #pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    const uint16_t out_h = hix2_qwen4_gdn_norm_gate_elem(
                                        y_arr[i], inv_rms_y, nw4[i], hix2_h_bits2f(z_h[i]), gate_type);
                                    float v = hix2_h_bits2f(out_h);
                                    const uint32_t c = base_c + static_cast<uint32_t>(i);
                                    if (!IS_V6 && ics != nullptr) v *= hix2_h_bits2f(ics[c]);
                                    tmp[i] = v * hix2_rademacher_sign(col_seed, col_off + c);
                                }
                                hix2_fwht128_wave32_regs(tmp, lane);
                                *reinterpret_cast<float4*>(smem.fwht.lds_tiles + base_c) = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
                                #pragma unroll
                                for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(tmp[i]));
                            }
                            am = hix2_wave_max_f32(am);
                            if (lane == 0u) smem.fwht.s_am[wave] = am;
                            __syncthreads();
                            float tok_am = smem.fwht.s_am[0];
                            #pragma unroll
                            for (int i = 1; i < 8; ++i) tok_am = fmaxf(tok_am, smem.fwht.s_am[i]);
                            const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
                            for (uint32_t hv = wave; hv < h_v; hv += 8u) {
                                const uint32_t base_c = hv * 128u + lane * 4u;
                                const float4 v = *reinterpret_cast<const float4*>(smem.fwht.lds_tiles + base_c);
                                smem.fwht.s_xi8[hv * 32u + lane] = static_cast<int32_t>(hix2_v5_pack_i8x4(v.x, v.y, v.z, v.w, inv));
                            }
                            __syncthreads();
                            if (tid == 0u) {
                                s_loop.attn_x_sc = tok_am * (1.0f / 127.0f);
                                s_loop.attn_out_desc_va = dgdn_out;
                                s_loop.run_lds_attn_proj = 1u;
                            }
                            __syncthreads();
                        } else {
                            const float nw = hix2_h_bits2f(nw_p[htid]);
                            for (uint32_t base = cta * 2u; base < h_v; base += mega_ctas * 2u) {
                                const uint32_t hv = base + half;
                                const bool active = (hv < h_v);
                                const uint64_t elem_off = static_cast<uint64_t>(hv) * 128u + htid;
                                const float yv = active ? y_raw_c[elem_off] : 0.0f;
                                const float inv_rms_y = rsqrtf(block_sum_128_half(yv * yv, half, hwave, hlane, smem.gdn_rec.s_red[half]) / 128.0f + st->rms_eps);
                                if (active) {
                                    out_p[elem_off] = hix2_qwen4_gdn_norm_gate_elem(yv, inv_rms_y, nw, hix2_h_bits2f(z_p[elem_off]), gate_type);
                                }
                            }
                            mega_grid_sync<true, false, false, false, IS_TP>(state_va, &s_loop.step_gen);
                        }
                    } else {
                        G_CPTR(float) rec_r = reinterpret_cast<G_CPTR(float)>(sls->gdn_rec_state_va);
                        // Split 128 state rows across 2/4/8 CTAs per head so TP=4 (48 CTAs) & TP=8 (48 CTAs) saturate CUs.
                        const uint32_t gdn_splits = (h_v * 8u <= mega_ctas) ? 8u : ((h_v * 4u <= mega_ctas) ? 4u : 2u);
                        const uint32_t total_chunks = uniform_u32(h_v * gdn_splits);
                        const uint32_t chunk_rows = uniform_u32(128u / gdn_splits);
                        const uint32_t r_iters = uniform_u32(chunk_rows >> 3);
                        for (uint32_t half_idx = cta; half_idx < total_chunks; half_idx = uniform_u32(half_idx + mega_ctas)) {
                            const uint32_t hv = uniform_u32(half_idx / gdn_splits);
                            const uint32_t sub_hv = uniform_u32(half_idx & (gdn_splits - 1u));
                            const uint32_t hk = uniform_u32(hv / hv_per_hk);
                            const uint32_t half_off = uniform_u32(sub_hv * chunk_rows);
                            const float neg_exp_a_log = -expf(a_log_p[hv]);
                            const float dt_b = hix2_h_bits2f(dt_bias_p[hv]);

                            for (uint32_t t = 0u; t < m_tokens; ++t) {
                                if (tid < chunk_rows) {
                                    smem.gdn_rec.s_v[t][tid] = hix2_h_bits2f(qkv_base[static_cast<uint64_t>(t) * c_gdn + v_off + hv * 128u + half_off + tid]);
                                }
                                const uint64_t qk_idx = static_cast<uint64_t>(t) * c_gdn + ((half == 0u) ? (hk * 128u + htid) : (k_off + hk * 128u + htid));
                                const float qk_val = hix2_h_bits2f(qkv_base[qk_idx]);
                                const float sq_sum = hix2_wave_sum_f32(qk_val * qk_val);
                                if (hlane == 0u) smem.gdn_rec.s_red[half][hwave] = sq_sum;
                                if (htid == 0u) {
                                    if (half == 0u) {
                                        const float x_dt = hix2_h_bits2f(a_base[static_cast<uint64_t>(t) * h_v + hv]) + dt_b;
                                        const float sp = (x_dt > 20.0f) ? x_dt : log1pf(expf(x_dt));
                                        smem.gdn_rec.s_decay[t] = expf(neg_exp_a_log * sp);
                                        smem.gdn_rec.s_next_va[t] = get_sls_for_layer(uniform_u32(s_loop.b_out[t]), l, u_num_layers)->gdn_rec_state_va;
                                    } else {
                                        smem.gdn_rec.s_beta[t] = 1.0f / (1.0f + expf(-hix2_h_bits2f(b_base[static_cast<uint64_t>(t) * h_v + hv])));
                                    }
                                }
                                __syncthreads();
                                const float red_sum = smem.gdn_rec.s_red[half][0] + smem.gdn_rec.s_red[half][1] +
                                                      smem.gdn_rec.s_red[half][2] + smem.gdn_rec.s_red[half][3];
                                if (half == 0u) {
                                    smem.gdn_rec.s_q[t][htid] = qk_val * (rsqrtf(red_sum + rms_eps) * q_scale);
                                } else {
                                    smem.gdn_rec.s_k[t][htid] = qk_val * rsqrtf(red_sum + rms_eps);
                                }
                                __syncthreads();
                            }

                            const uint64_t state_lane_off = ((static_cast<uint64_t>(hv) * 128u + half_off + wave) * 128u) / 4ull + lane;
                            G_CPTR(f32x4) sr_in = reinterpret_cast<G_CPTR(f32x4)>(rec_r) + state_lane_off;
                            const uint64_t y_col_base = static_cast<uint64_t>(hv) * 128u + half_off + wave;
                            #pragma nounroll
                            for (uint32_t r = 0u; r < r_iters; ++r) {
                                const uint64_t r_off_vec = static_cast<uint64_t>(r) * 8u * 32u;
                                const uint32_t j_off = r * 8u;
                                f32x4 sr = sr_in[r_off_vec];
                                for (uint32_t t = 0u; t < m_tokens; ++t) {
                                    const float decay = __builtin_bit_cast(float, uniform_u32(__builtin_bit_cast(uint32_t, smem.gdn_rec.s_decay[t])));
                                    const float beta = __builtin_bit_cast(float, uniform_u32(__builtin_bit_cast(uint32_t, smem.gdn_rec.s_beta[t])));
                                    const f32x4 k4 = *reinterpret_cast<const f32x4*>(&smem.gdn_rec.s_k[t][lane * 4u]);
                                    const f32x4 q4 = *reinterpret_cast<const f32x4*>(&smem.gdn_rec.s_q[t][lane * 4u]);
                                    const float v_val = smem.gdn_rec.s_v[t][j_off + wave];
                                    sr *= decay;
                                    const float v_pred = hix2_wave_sum_f32(sr[0] * k4[0] + sr[1] * k4[1] + sr[2] * k4[2] + sr[3] * k4[3]);
                                    sr += (beta * (v_val - v_pred)) * k4;
                                    const float yj = hix2_wave_sum_f32(sr[0] * q4[0] + sr[1] * q4[1] + sr[2] * q4[2] + sr[3] * q4[3]);
                                    if (lane == 0u) y_raw_base[static_cast<uint64_t>(t) * vdim + y_col_base + j_off] = yj;
                                    G_PTR(f32x4) rec_wt = reinterpret_cast<G_PTR(f32x4)>(smem.gdn_rec.s_next_va[t]);
                                    (rec_wt + state_lane_off)[r_off_vec] = sr;
                                }
                            }
                            if (half_idx + mega_ctas < total_chunks) __syncthreads();
                        }
                        mega_grid_sync<true, false, false, true, IS_TP>(state_va, &s_loop.step_gen);
                        hix2_qwen4_prof_mark<EnableProfile, StateT>(state_va, 4u, cta, tid);

                        // Wave G4b across (t, hv)
                        G_CPTR(float) y_raw_c = reinterpret_cast<G_CPTR(float)>(st->gdn_y_raw_va);
                        G_CPTR(uint16_t) z_p = reinterpret_cast<G_CPTR(uint16_t)>(st->gdn_z_va);
                        G_CPTR(Hix2Qwen4MegaLayerDesc) lay_g4b = qwen4_layer_desc_ptr(st->layers_va, l);
                        G_CPTR(uint16_t) nw_p = reinterpret_cast<G_CPTR(uint16_t)>(lay_g4b->gdn_norm_va);
                        G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(st->gdn_out_va);
                        const uint32_t gate_type = uniform_u32(st->output_gate_type);
                        const float nw = hix2_h_bits2f(nw_p[htid]);
                        const uint32_t tot_thv = uniform_u32(m_tokens * h_v);
                        for (uint32_t base = cta * 2u; base < tot_thv; base += mega_ctas * 2u) {
                            const uint32_t thv = base + half;
                            const bool active = (thv < tot_thv);
                            const uint64_t elem_off = static_cast<uint64_t>(thv) * 128u + htid;
                            const float yv = active ? y_raw_c[elem_off] : 0.0f;
                            const float inv_rms_y = rsqrtf(block_sum_128_half(yv * yv, half, hwave, hlane, smem.gdn_rec.s_red[half]) / 128.0f + st->rms_eps);
                            if (active) {
                                out_p[elem_off] = hix2_qwen4_gdn_norm_gate_elem(yv, inv_rms_y, nw, hix2_h_bits2f(z_p[elem_off]), gate_type);
                            }
                        }
                        mega_grid_sync<true, false, false, true, IS_TP>(state_va, &s_loop.step_gen);
                    }
                    if (tid == 0u) {
                        s_loop.phase = 5u;
                        s_loop.run_gem = 0u;
                    }
                }
            }
                break;
            }
            case 2u: {
            if constexpr (kHasQsa) {
                // QSA Attention
                // Wave Q1: deduped FWHT quant(s) + idx_qk dense GEMV/GEMM
                {
                    Q4_PHASE_WAVES;
                    Q4_PHASE_LAYER_VARS;
                    G_CPTR(StateT) st = st_l;
                    const bool k_match_q = qquant_matches<IS_V6>(lay->qsa_q_descs_va, lay->qsa_k_descs_va);
                    const bool v_match_q = qquant_matches<IS_V6>(lay->qsa_q_descs_va, lay->qsa_v_descs_va);
                    const bool v_match_k = (!k_match_q) && qquant_matches<IS_V6>(lay->qsa_k_descs_va, lay->qsa_v_descs_va);
                    const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
                    const uint32_t H = uniform_u32(st->hidden_size);
                    const uint32_t idx_rows = uniform_u32((st->indexer_n_heads + 1u) * st->indexer_head_dim);
                    const uint32_t n_kinds = 1u + (k_match_q ? 0u : 1u) + ((!v_match_q && !v_match_k) ? 1u : 0u);
                    const uint32_t n_fwht = uniform_u32(n_kinds * m_tokens);

                    auto run_qsa_fwht = [&](uint32_t task_idx) {
                        const uint32_t kind = task_idx / m_tokens;
                        const uint32_t t = task_idx - kind * m_tokens;
                        uint64_t d_va = lay->qsa_q_descs_va;
                        uint64_t xi8 = st->x_i8_va;
                        uint64_t xsc = st->x_sc_va;
                        if (kind == 1u) {
                            d_va = (!k_match_q) ? lay->qsa_k_descs_va : lay->qsa_v_descs_va;
                            xi8 = (!k_match_q) ? st->aux_x_i8_0_va : st->aux_x_i8_1_va;
                            xsc = (!k_match_q) ? st->aux_x_sc_0_va : st->aux_x_sc_1_va;
                        } else if (kind == 2u) {
                            d_va = lay->qsa_v_descs_va;
                            xi8 = st->aux_x_i8_1_va;
                            xsc = st->aux_x_sc_1_va;
                        }
                        qwen4_fwht_quant_row_offset<IS_V6>(
                            st->blk_in_va, H, t, t,
                            qdesc_inv_col_scale_va<IS_V6>(d_va),
                            xi8, xsc, H,
                            qdesc_rot_in<IS_V6>(d_va), HIX2_ACT_SWIGLU_NONE,
                            qdesc_col_off<IS_V6>(d_va), qdesc_col_seed<IS_V6>(d_va),
                            smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                    };

                    if (mega_ctas > n_fwht) {
                        if (cta < n_fwht) {
                            run_qsa_fwht(cta);
                        } else {
                            const uint32_t g_w = uniform_u32((cta - n_fwht) * kMegaWaves + wave);
                            const uint32_t g_tw = uniform_u32((mega_ctas - n_fwht) * kMegaWaves);
                            if constexpr (IsVerify) {
                                dense_gemm_f16_lds_m<IS_V6>(
                                    st->blk_in_va, lay->qsa_idx_qk_va, st->qsa_idx_qk_va,
                                    m_tokens, idx_rows, H, idx_rows, 0u,
                                    cta - n_fwht, mega_ctas - n_fwht, tid, g_w, g_tw, lane, smem.gemv.xs4);
                            } else {
                                const uint32_t n_v4 = uniform_u32(H >> 3);
                                G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(st->blk_in_va);
                                for (uint32_t p = tid; p < n_v4; p += kMegaThreads) smem.gemv.xs4[p] = x4[p];
                                __syncthreads();
                                dense_gemv_f16_lds(smem.gemv.xs4, lay->qsa_idx_qk_va, st->qsa_idx_qk_va, idx_rows, H, g_w, g_tw, lane);
                            }
                        }
                        mega_grid_sync<true, true, false, IsVerify, IS_TP>(state_va, &s_loop.step_gen);
                    } else {
                        for (uint32_t task_idx = cta; task_idx < n_fwht; task_idx += mega_ctas) {
                            run_qsa_fwht(task_idx);
                            if (task_idx + mega_ctas < n_fwht) __syncthreads();
                        }
                        mega_grid_sync<true, true, false, IsVerify, IS_TP>(state_va, &s_loop.step_gen);
                        if constexpr (IsVerify) {
                            dense_gemm_f16_lds_m<IS_V6>(
                                st->blk_in_va, lay->qsa_idx_qk_va, st->qsa_idx_qk_va,
                                m_tokens, idx_rows, H, idx_rows, 0u,
                                cta, mega_ctas, tid, global_wave, total_waves, lane, smem.gemv.xs4);
                        } else {
                            const uint32_t n_v4 = uniform_u32(H >> 3);
                            G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(st->blk_in_va);
                            for (uint32_t p = tid; p < n_v4; p += kMegaThreads) smem.gemv.xs4[p] = x4[p];
                            __syncthreads();
                            dense_gemv_f16_lds(smem.gemv.xs4, lay->qsa_idx_qk_va, st->qsa_idx_qk_va, idx_rows, H, global_wave, total_waves, lane);
                        }
                        mega_grid_sync<true, true, false, IsVerify, IS_TP>(state_va, &s_loop.step_gen);
                    }
                }

                // Wave Q2: Q, K, V GEMVs/GEMMs
                {
                    Q4_PHASE_WAVES;
                    Q4_PHASE_LAYER_VARS;
                    G_CPTR(StateT) st = st_l;
                    const uint32_t h_q = uniform_u32(st->num_attention_heads);
                    const uint32_t h_kv = uniform_u32(st->num_key_value_heads);
                    const uint32_t D = uniform_u32(st->head_dim);
                    const uint32_t q_rows = uniform_u32(h_q * 2u * D);
                    const uint32_t kv_rows = uniform_u32(h_kv * D);
                    const uint32_t u_q = uniform_u32(qdesc_work_groups<IS_V6>(lay->qsa_q_descs_va));
                    const uint32_t u_k = uniform_u32(qdesc_work_groups<IS_V6>(lay->qsa_k_descs_va));
                    const uint32_t u_v = uniform_u32(qdesc_work_groups<IS_V6>(lay->qsa_v_descs_va));
                    const uint32_t u_tot = uniform_u32(u_q + u_k + u_v);
                    const bool k_match_q = qquant_matches<IS_V6>(lay->qsa_q_descs_va, lay->qsa_k_descs_va);
                    const bool v_match_q = qquant_matches<IS_V6>(lay->qsa_q_descs_va, lay->qsa_v_descs_va);
                    const bool v_match_k = (!k_match_q) && qquant_matches<IS_V6>(lay->qsa_k_descs_va, lay->qsa_v_descs_va);
                    const uint64_t k_i8_va = k_match_q ? st->x_i8_va : st->aux_x_i8_0_va;
                    const uint64_t k_sc_va = k_match_q ? st->x_sc_va : st->aux_x_sc_0_va;
                    const uint64_t v_i8_va = v_match_q ? st->x_i8_va : (v_match_k ? st->aux_x_i8_0_va : st->aux_x_i8_1_va);
                    const uint64_t v_sc_va = v_match_q ? st->x_sc_va : (v_match_k ? st->aux_x_sc_0_va : st->aux_x_sc_1_va);
                    const uint32_t mega_ctas = uniform_u32(st->mega_ctas);

                    if constexpr (IS_V6 || IsVerify) {
                        const bool sq_ns = IS_V6 ? qdesc_v6_is_non_soa(lay->qsa_q_descs_va) : false;
                        const bool sk_ns = IS_V6 ? qdesc_v6_is_non_soa(lay->qsa_k_descs_va) : false;
                        const bool sv_ns = IS_V6 ? qdesc_v6_is_non_soa(lay->qsa_v_descs_va) : false;
                        const bool all_ns1 = IS_V6 && sq_ns && sk_ns && sv_ns;
                        bool use_lds = false;
                        if constexpr (IsVerify) {
                            if (k_match_q && v_match_q) {
                                const uint32_t H = uniform_u32(st->hidden_size);
                                const uint64_t x_i8_bytes = static_cast<uint64_t>(m_tokens) * H;
#ifdef HIX2_QWEN4_SHARED_INCLUDE
                                const uint64_t x_cap = all_ns1 ? sizeof(smem.sk.v6_non_soa.x_i8) : sizeof(smem.sk.x_i8);
#else
                                const uint64_t x_cap = sizeof(smem.sk.x_i8);
#endif
                                use_lds = (x_i8_bytes <= x_cap) && ((x_i8_bytes & 15ull) == 0ull);
                                if (use_lds) {
                                    const uint32_t x_v4 = static_cast<uint32_t>(x_i8_bytes >> 4);
                                    G_CPTR(uint4) src4 = reinterpret_cast<G_CPTR(uint4)>(st->x_i8_va);
#ifdef HIX2_QWEN4_SHARED_INCLUDE
                                    L_PTR(uint4) dst_x = all_ns1 ? smem.sk.v6_non_soa.x_i8 : smem.sk.x_i8;
#else
                                    L_PTR(uint4) dst_x = smem.sk.x_i8;
#endif
                                    for (uint32_t p = tid; p < x_v4; p += kMegaThreads) dst_x[p] = src4[p];
                                }
                            }
                        }
                        if (tid == 0u) {
                            uint32_t ns_flags = 0u;
                            if constexpr (IS_V6) {
                                if (all_ns1) ns_flags |= 16u;
                                if (sq_ns || sk_ns || sv_ns) ns_flags |= 32u;
                                if (IsVerify && qdesc_v6_is_plain8_soa(lay->qsa_q_descs_va) &&
                                    qdesc_v6_is_plain8_soa(lay->qsa_k_descs_va) &&
                                    qdesc_v6_is_plain8_soa(lay->qsa_v_descs_va)) ns_flags |= 64u;
                            }
                            s_loop.v6.site = 1u;
                            s_loop.v6.tot = u_tot;
                            s_loop.v6.u0 = u_q;
                            s_loop.v6.u1 = u_q + u_k;
                            s_loop.v6.u2 = q_rows;
                            s_loop.v6.u3 = kv_rows;
                            s_loop.v6.va0 = k_i8_va;
                            s_loop.v6.va1 = k_sc_va;
                            s_loop.v6.va2 = v_i8_va;
                            s_loop.v6.va3 = v_sc_va;
                            s_loop.v6.flags = (use_lds ? 2u : 0u) | ns_flags;
                            s_loop.phase = 4u;
                            s_loop.run_gem = 1u;
                        }
                    } else {
#if defined(HIX2_RDNA2)
                        qwen4_v5_gemv_sk_dispatch<1u>(u_tot, cta, mega_ctas, tid, smem.sk.s_red.sk_i,
#else
                        qwen4_v5_gemv_sk_dispatch<2u>(u_tot, cta, mega_ctas, tid, smem.sk.s_red.sk_i,
#endif
                            [&](uint32_t gi, uint64_t& x_i8_va, uint64_t& x_sc_va, uint64_t& desc_va,
                                uint64_t& out_va, uint32_t& g, uint32_t& m_base, uint64_t& out_off) {
                                if (gi < u_q) {
                                    x_i8_va = st->x_i8_va; x_sc_va = st->x_sc_va;
                                    desc_va = lay->qsa_q_descs_va; out_va = st->qsa_q_gate_va;
                                    g = gi;
                                } else if (gi < u_q + u_k) {
                                    x_i8_va = k_i8_va; x_sc_va = k_sc_va;
                                    desc_va = lay->qsa_k_descs_va; out_va = st->qsa_k_va;
                                    g = gi - u_q;
                                } else {
                                    x_i8_va = v_i8_va; x_sc_va = v_sc_va;
                                    desc_va = lay->qsa_v_descs_va; out_va = st->qsa_v_va;
                                    g = gi - u_q - u_k;
                                }
                                m_base = 0u; out_off = 0ull;
                            });
                        mega_grid_sync<true, false, false, false, IS_TP>(state_va, &s_loop.step_gen);
                        if (tid == 0u) {
                            s_loop.phase = 4u;
                            s_loop.run_gem = 0u;
                        }
                    }
                }
            }
                break;
            }
            case 4u: {
            if constexpr (kHasQsa) {
                {
                    Q4_PHASE_CTA_TID;
                    hix2_qwen4_prof_mark<EnableProfile, StateT>(state_va, 6u, cta, tid);
                }

                // Wave Q3a: optional Q/K/V unrot + qsa_idx_prep
                {
                    Q4_PHASE_WAVES;
                    Q4_PHASE_LAYER_VARS;
                    G_CPTR(StateT) st = st_l;
                    const uint32_t h_q = uniform_u32(st->num_attention_heads);
                    const uint32_t h_kv = uniform_u32(st->num_key_value_heads);
                    const uint32_t D = uniform_u32(st->head_dim);
                    const uint32_t q_rows = uniform_u32(h_q * 2u * D);
                    const uint32_t kv_rows = uniform_u32(h_kv * D);

                    if (qdesc_rot_out<IS_V6>(lay->qsa_q_descs_va) > 1u) {
                        const uint32_t rq_off = qdesc_row_off<IS_V6>(lay->qsa_q_descs_va);
                        qwen4_unrot128_rows(
                            st->qsa_q_gate_va, m_tokens, q_rows, q_rows,
                            (rq_off != 0u) ? rq_off : (IS_TP ? st->qsa_q_row_off : 0u),
                            qdesc_row_seed<IS_V6>(lay->qsa_q_descs_va),
                            qdesc_needs_post_rs<IS_V6>(lay->qsa_q_descs_va) ? qdesc_row_scale_va<IS_V6>(lay->qsa_q_descs_va) : 0ull,
                            0u, false, global_wave, total_waves, lane);
                    }
                    if (qdesc_rot_out<IS_V6>(lay->qsa_k_descs_va) > 1u) {
                        const uint32_t rk_off = qdesc_row_off<IS_V6>(lay->qsa_k_descs_va);
                        qwen4_unrot128_rows(
                            st->qsa_k_va, m_tokens, kv_rows, kv_rows,
                            (rk_off != 0u) ? rk_off : (IS_TP ? st->qsa_kv_row_off : 0u),
                            qdesc_row_seed<IS_V6>(lay->qsa_k_descs_va),
                            qdesc_needs_post_rs<IS_V6>(lay->qsa_k_descs_va) ? qdesc_row_scale_va<IS_V6>(lay->qsa_k_descs_va) : 0ull,
                            0u, false, global_wave, total_waves, lane);
                    }
                    if (qdesc_rot_out<IS_V6>(lay->qsa_v_descs_va) > 1u) {
                        const uint32_t rv_off = qdesc_row_off<IS_V6>(lay->qsa_v_descs_va);
                        qwen4_unrot128_rows(
                            st->qsa_v_va, m_tokens, kv_rows, kv_rows,
                            (rv_off != 0u) ? rv_off : (IS_TP ? st->qsa_kv_row_off : 0u),
                            qdesc_row_seed<IS_V6>(lay->qsa_v_descs_va),
                            qdesc_needs_post_rs<IS_V6>(lay->qsa_v_descs_va) ? qdesc_row_scale_va<IS_V6>(lay->qsa_v_descs_va) : 0ull,
                            0u, false, global_wave, total_waves, lane);
                    }

                    const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
                    const uint32_t i_h = uniform_u32(st->indexer_n_heads);
                    const uint32_t R = uniform_u32(st->indexer_compress_ratio);
                    const uint32_t pos_base = uniform_u32(s_loop.pos);
                    const uint32_t rot_dim = uniform_u32(st->rotary_dim);
                    const float rope_theta = st->rope_theta;
                    const float eps = st->rms_eps;
                    const uint32_t half = tid >> 7;
                    const uint32_t htid = tid & 127u;
                    const uint32_t hwave = htid >> 5;
                    const uint32_t hlane = htid & 31u;
                    const uint32_t half_r = rot_dim >> 1;
                    const bool a0 = (htid < half_r) || (htid >= rot_dim);
                    const bool a1 = (htid < half_r);
                    const uint32_t idx0 = htid;
                    const uint32_t idx1 = htid + half_r;

                    if constexpr (!IsVerify) {
                        const uint32_t pos = pos_base;
                        const bool do_k = ((pos % R) == (R - 1u));
                        const uint32_t n_idx = uniform_u32(i_h + 1u);
                        for (uint32_t base = cta * 2u; base < n_idx; base += mega_ctas * 2u) {
                            const uint32_t by = base + half;
                            const bool active = (by < n_idx);
                            const bool is_k = (by == i_h);
                            const bool work_on = active && (!is_k || do_k);
                            float x0 = 0.0f, x1 = 0.0f;
                            uint16_t nw0 = 0u, nw1 = 0u;
                            if (work_on) {
                                if (!is_k) {
                                    G_CPTR(uint16_t) q_ptr = reinterpret_cast<G_CPTR(uint16_t)>(st->qsa_idx_qk_va) + static_cast<uint64_t>(by) * 128u;
                                    G_CPTR(uint16_t) q_ln = reinterpret_cast<G_CPTR(uint16_t)>(lay->qsa_idx_q_ln_va);
                                    if (a0) { x0 = hix2_h_bits2f(q_ptr[idx0]); nw0 = q_ln[idx0]; }
                                    if (a1) { x1 = hix2_h_bits2f(q_ptr[idx1]); nw1 = q_ln[idx1]; }
                                } else {
                                    const uint32_t blk_start_pos = (pos / R) * R;
                                    G_CPTR(uint16_t) qk_k = reinterpret_cast<G_CPTR(uint16_t)>(st->qsa_idx_qk_va) + static_cast<uint64_t>(i_h) * 128u;
                                    G_CPTR(uint16_t) ring_base = reinterpret_cast<G_CPTR(uint16_t)>(sls->qsa_idx_k_ring_va);
                                    float mean0 = 0.0f, mean1 = 0.0f;
                                    for (uint32_t u = 0u; u < R; ++u) {
                                        const uint32_t pu = blk_start_pos + u;
                                        G_CPTR(uint16_t) src = (pu >= pos) ? qk_k : (ring_base + static_cast<uint64_t>(u) * 128u);
                                        if (a0) mean0 += hix2_h_bits2f(src[idx0]);
                                        if (a1) mean1 += hix2_h_bits2f(src[idx1]);
                                    }
                                    if (a0) x0 = hix2_round_f16_f(mean0 / static_cast<float>(R));
                                    if (a1) x1 = hix2_round_f16_f(mean1 / static_cast<float>(R));
                                    G_CPTR(uint16_t) k_ln = reinterpret_cast<G_CPTR(uint16_t)>(lay->qsa_idx_k_ln_va);
                                    if (a0) nw0 = k_ln[idx0];
                                    if (a1) nw1 = k_ln[idx1];
                                }
                            }
                            const float inv_rms = rsqrtf(block_sum_128_half(x0 * x0 + x1 * x1, half, hwave, hlane, smem.qsa_prep.s_red[half]) / 128.0f + eps);
                            if (work_on) {
                                float r0 = a0 ? hix2_round_f16_f((x0 * inv_rms) * (1.0f + hix2_h_bits2f(nw0))) : 0.0f;
                                float r1 = a1 ? hix2_round_f16_f((x1 * inv_rms) * (1.0f + hix2_h_bits2f(nw1))) : 0.0f;
                                const uint32_t base_pos = is_k ? ((pos / R) * R) : pos;
                                const uint32_t rope_pos = static_cast<uint32_t>(static_cast<int32_t>(base_pos) + s_loop.rope_delta);
                                apply_partial_neox_rope_128(htid, rope_pos, rot_dim, rope_theta, r0, r1);
                                if (!is_k) {
                                    G_PTR(uint16_t) out_q = reinterpret_cast<G_PTR(uint16_t)>(st->qsa_idx_q_va) + static_cast<uint64_t>(by) * 128u;
                                    if (a0) out_q[idx0] = hix2_f2h_bits(r0);
                                    if (a1) out_q[idx1] = hix2_f2h_bits(r1);
                                } else {
                                    const uint32_t blk = pos / R;
                                    G_PTR(uint16_t) out_k = reinterpret_cast<G_PTR(uint16_t)>(sls->qsa_idx_k_comp_va) + static_cast<uint64_t>(blk) * 128u;
                                    if (a0) out_k[idx0] = hix2_f2h_bits(r0);
                                    if (a1) out_k[idx1] = hix2_f2h_bits(r1);
                                }
                            }
                        }
                    } else {
                        const uint32_t tot_q = uniform_u32(m_tokens * i_h);
                        G_CPTR(uint16_t) q_ln = reinterpret_cast<G_CPTR(uint16_t)>(lay->qsa_idx_q_ln_va);
                        for (uint32_t base = cta * 2u; base < tot_q; base += mega_ctas * 2u) {
                            const uint32_t th = base + half;
                            const bool active = (th < tot_q);
                            const uint32_t t = active ? (th / i_h) : 0u;
                            const uint32_t by = active ? (th - t * i_h) : 0u;
                            float x0 = 0.0f, x1 = 0.0f;
                            uint16_t nw0 = 0u, nw1 = 0u;
                            if (active) {
                                const uint64_t qk_off = (static_cast<uint64_t>(t) * (i_h + 1u) + by) * 128u;
                                G_CPTR(uint16_t) q_ptr = reinterpret_cast<G_CPTR(uint16_t)>(st->qsa_idx_qk_va) + qk_off;
                                if (a0) { x0 = hix2_h_bits2f(q_ptr[idx0]); nw0 = q_ln[idx0]; }
                                if (a1) { x1 = hix2_h_bits2f(q_ptr[idx1]); nw1 = q_ln[idx1]; }
                            }
                            const float inv_rms = rsqrtf(block_sum_128_half(x0 * x0 + x1 * x1, half, hwave, hlane, smem.qsa_prep.s_red[half]) / 128.0f + eps);
                            if (active) {
                                float r0 = a0 ? hix2_round_f16_f((x0 * inv_rms) * (1.0f + hix2_h_bits2f(nw0))) : 0.0f;
                                float r1 = a1 ? hix2_round_f16_f((x1 * inv_rms) * (1.0f + hix2_h_bits2f(nw1))) : 0.0f;
                                const uint32_t rope_pos = static_cast<uint32_t>(static_cast<int32_t>(pos_base + t) + s_loop.rope_delta);
                                apply_partial_neox_rope_128(htid, rope_pos, rot_dim, rope_theta, r0, r1);
                                G_PTR(uint16_t) out_q = reinterpret_cast<G_PTR(uint16_t)>(st->qsa_idx_q_va) + (static_cast<uint64_t>(t) * i_h + by) * 128u;
                                if (a0) out_q[idx0] = hix2_f2h_bits(r0);
                                if (a1) out_q[idx1] = hix2_f2h_bits(r1);
                            }
                        }
                        if (cta == 0u && R <= 16u) {
                            G_CPTR(uint16_t) ring_r = reinterpret_cast<G_CPTR(uint16_t)>(sls->qsa_idx_k_ring_va);
                            G_CPTR(uint16_t) k_ln = reinterpret_cast<G_CPTR(uint16_t)>(lay->qsa_idx_k_ln_va);
                            for (uint32_t u = 0u; u < R; ++u) {
                                if (tid < 128u) smem.qsa_prep.idx_ring[u][tid] = ring_r[static_cast<uint64_t>(u) * 128u + tid];
                            }
                            __syncthreads();
                            for (uint32_t t = 0u; t < m_tokens; ++t) {
                                const uint32_t pos = pos_base + t;
                                G_CPTR(uint16_t) qk_k = reinterpret_cast<G_CPTR(uint16_t)>(st->qsa_idx_qk_va) + (static_cast<uint64_t>(t) * (i_h + 1u) + i_h) * 128u;
                                if ((pos % R) == (R - 1u)) {
                                    float mean0 = 0.0f, mean1 = 0.0f;
                                    if (half == 0u) {
                                        for (uint32_t u = 0u; u < R; ++u) {
                                            if (u == R - 1u) {
                                                if (a0) mean0 += hix2_h_bits2f(qk_k[idx0]);
                                                if (a1) mean1 += hix2_h_bits2f(qk_k[idx1]);
                                            } else {
                                                if (a0) mean0 += hix2_h_bits2f(smem.qsa_prep.idx_ring[u][idx0]);
                                                if (a1) mean1 += hix2_h_bits2f(smem.qsa_prep.idx_ring[u][idx1]);
                                            }
                                        }
                                    }
                                    const float x0k = (half == 0u && a0) ? hix2_round_f16_f(mean0 / static_cast<float>(R)) : 0.0f;
                                    const float x1k = (half == 0u && a1) ? hix2_round_f16_f(mean1 / static_cast<float>(R)) : 0.0f;
                                    const float inv_rms_k = rsqrtf(block_sum_128_half(x0k * x0k + x1k * x1k, half, hwave, hlane, smem.qsa_prep.s_red[half]) / 128.0f + eps);
                                    if (half == 0u) {
                                        float r0 = a0 ? hix2_round_f16_f((x0k * inv_rms_k) * (1.0f + hix2_h_bits2f(k_ln[idx0]))) : 0.0f;
                                        float r1 = a1 ? hix2_round_f16_f((x1k * inv_rms_k) * (1.0f + hix2_h_bits2f(k_ln[idx1]))) : 0.0f;
                                        const uint32_t base_pos = (pos / R) * R;
                                        const uint32_t rope_pos = static_cast<uint32_t>(static_cast<int32_t>(base_pos) + s_loop.rope_delta);
                                        apply_partial_neox_rope_128(htid, rope_pos, rot_dim, rope_theta, r0, r1);
                                        const uint32_t blk = pos / R;
                                        G_PTR(uint16_t) out_k = reinterpret_cast<G_PTR(uint16_t)>(sls->qsa_idx_k_comp_va) + static_cast<uint64_t>(blk) * 128u;
                                        if (a0) out_k[idx0] = hix2_f2h_bits(r0);
                                        if (a1) out_k[idx1] = hix2_f2h_bits(r1);
                                    }
                                }
                                if (tid < 128u) {
                                    smem.qsa_prep.idx_ring[pos % R][tid] = qk_k[tid];
                                }
                                __syncthreads();
                                if (tid < 128u) {
                                    G_PTR(uint16_t) dst_ring = reinterpret_cast<G_PTR(uint16_t)>(
                                        get_sls_for_layer(uniform_u32(s_loop.b_out[t]), l, u_num_layers)->qsa_idx_k_ring_va);
                                    for (uint32_t u = 0u; u < R; ++u) {
                                        dst_ring[static_cast<uint64_t>(u) * 128u + tid] = smem.qsa_prep.idx_ring[u][tid];
                                    }
                                }
                                if (t + 1u < m_tokens) __syncthreads();
                            }
                        }
                    }
                    mega_grid_sync<true, false, false, IsVerify, IS_TP>(state_va, &s_loop.step_gen);
                }

                // Wave Q3b: qsa_idx_ring_commit (decode) + qsa_prep + optional qsa_idx_topk
                {
                    Q4_PHASE_CTA_TID;
                    Q4_PHASE_LAYER_VARS;
                    G_CPTR(StateT) st = st_l;
                    const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
                    const uint32_t pos_base = uniform_u32(s_loop.pos);
                    const uint32_t R = uniform_u32(st->indexer_compress_ratio);
                    const uint32_t i_h = uniform_u32(st->indexer_n_heads);
                    const uint32_t i_d = uniform_u32(st->indexer_head_dim);
                    const uint32_t h_q = uniform_u32(st->num_attention_heads);
                    const uint32_t h_kv = uniform_u32(st->num_key_value_heads);
                    const uint32_t D = uniform_u32(st->head_dim);
                    const uint32_t rot_dim = uniform_u32(st->rotary_dim);
                    const uint32_t blk_sz = uniform_u32(st->block_size);
                    const float rope_theta = st->rope_theta;
                    const float eps = st->rms_eps;
                    const bool do_sparse = (uniform_u32(s_loop.use_sparse) != 0u);
                    const uint32_t score_stride = MegaStateTraits<IsVerify>::qsa_score_stride(st);

                    auto run_ring_commit = [&]() {
                        if constexpr (!IsVerify) {
                            if (tid < 128u) {
                                const uint32_t pos_end = pos_base + 1u;
                                const uint32_t tail_start = (pos_end / R) * R;
                                if (pos_base >= tail_start && pos_base < pos_end) {
                                    G_CPTR(uint16_t) qk_k = reinterpret_cast<G_CPTR(uint16_t)>(st->qsa_idx_qk_va) + static_cast<uint64_t>(i_h) * 128u;
                                    G_PTR(uint16_t) ring_base = reinterpret_cast<G_PTR(uint16_t)>(sls->qsa_idx_k_ring_va);
                                    ring_base[static_cast<uint64_t>(pos_base % R) * 128u + tid] = qk_k[tid];
                                }
                            }
                        }
                    };

                    auto run_qsa_prep = [&](uint32_t c_off, uint32_t c_stride) {
                        const uint32_t half = tid >> 7;
                        const uint32_t htid = tid & 127u;
                        const uint32_t hwave = htid >> 5;
                        const uint32_t hlane = htid & 31u;
                        const uint32_t half_r = rot_dim >> 1;
                        const uint32_t idx0 = (htid < half_r) ? htid : (half_r + htid);
                        const uint32_t idx1 = (htid < half_r) ? (htid + half_r) : (128u + htid);
                        const uint32_t q_stride = uniform_u32(h_q * D);
                        const uint32_t kv_stride = uniform_u32(h_kv * D);
                        const uint32_t qg_stride = uniform_u32(h_q * 2u * D);
                        const uint32_t n_heads_tot = uniform_u32(h_q + h_kv);
                        const uint32_t tot_th = uniform_u32(m_tokens * n_heads_tot);
                        const uint64_t pool_stride = static_cast<uint64_t>(h_kv) * blk_sz * 256u;

                        for (uint32_t base = c_off * 2u; base < tot_th; base += c_stride * 2u) {
                            const uint32_t th = base + half;
                            const bool active = (th < tot_th);
                            const uint32_t t = active ? (th / n_heads_tot) : 0u;
                            const uint32_t by = active ? (th - t * n_heads_tot) : 0u;
                            const bool is_q = (by < h_q);
                            float x0 = 0.0f, x1 = 0.0f;
                            uint16_t nw0 = 0u, nw1 = 0u;
                            if (active) {
                                if (is_q) {
                                    const uint32_t h = by;
                                    G_CPTR(uint16_t) q_ptr = reinterpret_cast<G_CPTR(uint16_t)>(st->qsa_q_gate_va) + static_cast<uint64_t>(t) * qg_stride + static_cast<uint64_t>(h) * 512u;
                                    G_CPTR(uint16_t) g_ptr = q_ptr + 256u;
                                    G_PTR(uint16_t) g_out = reinterpret_cast<G_PTR(uint16_t)>(st->qsa_gate_va) + static_cast<uint64_t>(t) * q_stride + static_cast<uint64_t>(h) * 256u;
                                    g_out[htid] = g_ptr[htid];
                                    g_out[htid + 128u] = g_ptr[htid + 128u];
                                    x0 = hix2_h_bits2f(q_ptr[idx0]);
                                    x1 = hix2_h_bits2f(q_ptr[idx1]);
                                    G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(lay->qsa_q_norm_va);
                                    nw0 = nw[idx0];
                                    nw1 = nw[idx1];
                                } else {
                                    const uint32_t kh = by - h_q;
                                    G_CPTR(uint16_t) k_ptr = reinterpret_cast<G_CPTR(uint16_t)>(st->qsa_k_va) + static_cast<uint64_t>(t) * kv_stride + static_cast<uint64_t>(kh) * 256u;
                                    x0 = hix2_h_bits2f(k_ptr[idx0]);
                                    x1 = hix2_h_bits2f(k_ptr[idx1]);
                                    G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(lay->qsa_k_norm_va);
                                    nw0 = nw[idx0];
                                    nw1 = nw[idx1];
                                }
                            }
                            const float inv_rms = rsqrtf(block_sum_128_half(x0 * x0 + x1 * x1, half, hwave, hlane, smem.qsa_prep.s_red[half]) / 256.0f + eps);
                            if (active) {
                                float r0 = hix2_round_f16_f((x0 * inv_rms) * (1.0f + hix2_h_bits2f(nw0)));
                                float r1 = hix2_round_f16_f((x1 * inv_rms) * (1.0f + hix2_h_bits2f(nw1)));
                                const uint32_t pos = pos_base + t;
                                const uint32_t rope_pos = static_cast<uint32_t>(static_cast<int32_t>(pos) + s_loop.rope_delta);
                                apply_partial_neox_rope_128(htid, rope_pos, rot_dim, rope_theta, r0, r1);
                                if (is_q) {
                                    const uint32_t h = by;
                                    G_PTR(uint16_t) q_out = reinterpret_cast<G_PTR(uint16_t)>(st->qsa_q_va) + static_cast<uint64_t>(t) * q_stride + static_cast<uint64_t>(h) * 256u;
                                    q_out[idx0] = hix2_f2h_bits(r0);
                                    q_out[idx1] = hix2_f2h_bits(r1);
                                } else {
                                    const uint32_t kh = by - h_q;
                                    G_CPTR(uint16_t) v_ptr = reinterpret_cast<G_CPTR(uint16_t)>(st->qsa_v_va) + static_cast<uint64_t>(t) * kv_stride + static_cast<uint64_t>(kh) * 256u;
                                    const uint32_t blk = reinterpret_cast<G_CPTR(uint32_t)>(sls->qsa_block_table_va)[pos / blk_sz];
                                    const uint32_t slot = pos % blk_sz;
                                    const uint64_t pool_recs = static_cast<uint64_t>(h_kv) * blk_sz;
                                    uint64_t lay_p_u = reinterpret_cast<uint64_t>(lay);
                                    asm volatile("" : "+s"(lay_p_u));
                                    G_CPTR(Hix2Qwen4MegaLayerDesc) lay_p = reinterpret_cast<G_CPTR(Hix2Qwen4MegaLayerDesc)>(lay_p_u);
                                    const uint64_t host_va = uniform_u64(lay_p->qsa_kv_host_pool_va);
                                    const uint64_t pool_va = uniform_u64(lay_p->qsa_kv_pool_va);
                                    const uint64_t res_va = uniform_u64(lay_p->qsa_kv_res_va);
                                    const uint32_t n_blocks_p = lay_p->qsa_kv_n_blocks;
                                    const uint32_t n_slots_p = lay_p->qsa_kv_n_slots;
                                    const bool has_host = (host_va != 0ull) && (blk < n_blocks_p);
                                    int32_t v_blk = -1;
                                    if (pool_va != 0ull) {
                                        if (res_va != 0ull) {
                                            if (blk < n_blocks_p) {
                                                const int32_t m = reinterpret_cast<G_CPTR(int32_t)>(res_va)[blk];
                                                if (m >= 0 && static_cast<uint32_t>(m) < n_slots_p) v_blk = m;
                                            }
                                        } else {
                                            v_blk = static_cast<int32_t>(blk);
                                        }
                                    }
                                    if (uniform_u32(s_loop.kv_mode) == HIX2_KV_MODE_FP16) {
                                        const uint64_t intra_off = (static_cast<uint64_t>(kh) * blk_sz + slot) * 256u;
                                        const uint16_t k0_bits = hix2_f2h_bits(r0);
                                        const uint16_t k1_bits = hix2_f2h_bits(r1);
                                        const uint16_t v0_bits = v_ptr[htid];
                                        const uint16_t v1_bits = v_ptr[htid + 128u];
                                        if (v_blk >= 0) {
                                            const uint64_t dst_off = static_cast<uint64_t>(v_blk) * 2u * pool_stride + intra_off;
                                            G_PTR(uint16_t) k_dst = reinterpret_cast<G_PTR(uint16_t)>(pool_va) + dst_off;
                                            G_PTR(uint16_t) v_dst = k_dst + pool_stride;
                                            k_dst[idx0] = k0_bits;
                                            k_dst[idx1] = k1_bits;
                                            v_dst[htid] = v0_bits;
                                            v_dst[htid + 128u] = v1_bits;
                                        }
                                        if (has_host) {
                                            const uint64_t dst_off = static_cast<uint64_t>(blk) * 2u * pool_stride + intra_off;
                                            G_PTR(uint16_t) k_dst_h = reinterpret_cast<G_PTR(uint16_t)>(host_va) + dst_off;
                                            G_PTR(uint16_t) v_dst_h = k_dst_h + pool_stride;
                                            k_dst_h[idx0] = k0_bits;
                                            k_dst_h[idx1] = k1_bits;
                                            v_dst_h[htid] = v0_bits;
                                            v_dst_h[htid + 128u] = v1_bits;
                                        }
                                    } else {
                                        constexpr uint64_t rec_bytes = 288ull;
                                        const uint64_t intra_rec = static_cast<uint64_t>(kh) * blk_sz + slot;
                                        G_PTR(uint8_t) k_rec = nullptr;
                                        G_PTR(uint8_t) v_rec = nullptr;
                                        if (v_blk >= 0) {
                                            const uint64_t k_rec_idx = static_cast<uint64_t>(v_blk) * 2u * pool_recs + intra_rec;
                                            k_rec = reinterpret_cast<G_PTR(uint8_t)>(pool_va) + k_rec_idx * rec_bytes;
                                            v_rec = k_rec + pool_recs * rec_bytes;
                                        }
                                        G_PTR(uint8_t) k_rec_h = nullptr;
                                        G_PTR(uint8_t) v_rec_h = nullptr;
                                        if (has_host) {
                                            const uint64_t k_rec_idx_h = static_cast<uint64_t>(blk) * 2u * pool_recs + intra_rec;
                                            k_rec_h = reinterpret_cast<G_PTR(uint8_t)>(host_va) + k_rec_idx_h * rec_bytes;
                                            v_rec_h = k_rec_h + pool_recs * rec_bytes;
                                        }
                                        hix2_kv_quant_group32_dual_write(r0, idx0 >> 5, idx0 & 31u, 256u, k_rec, k_rec_h);
                                        hix2_kv_quant_group32_dual_write(r1, idx1 >> 5, idx1 & 31u, 256u, k_rec, k_rec_h);
                                        const float v0 = hix2_h_bits2f(v_ptr[htid]);
                                        const float v1 = hix2_h_bits2f(v_ptr[htid + 128u]);
                                        hix2_kv_quant_group32_dual_write(v0, hwave, hlane, 256u, v_rec, v_rec_h);
                                        hix2_kv_quant_group32_dual_write(v1, hwave + 4u, hlane, 256u, v_rec, v_rec_h);
                                    }
                                }
                            }
                        }
                    };

                    if constexpr (!IsVerify) {
                        const uint32_t n_vis = (pos_base + 1u) / R;
                        if (do_sparse && n_vis > st->max_sel_blocks && i_h <= 4u && mega_ctas > 1u) {
                            const uint32_t total_q4 = i_h * 16u;
                            G_CPTR(uint4) q4_src = reinterpret_cast<G_CPTR(uint4)>(st->qsa_idx_q_va);
                            for (uint32_t idx = tid; idx < total_q4; idx += kMegaThreads) {
                                smem.topk.s_q[idx] = q4_src[idx];
                            }
                            __syncthreads();

                            const uint32_t sub = tid >> 4;
                            const uint32_t slane = tid & 15u;
                            G_CPTR(uint16_t) k_comp = reinterpret_cast<G_CPTR(uint16_t)>(sls->qsa_idx_k_comp_va);
                            G_PTR(uint32_t) scores_u32 = reinterpret_cast<G_PTR(uint32_t)>(st->qsa_scores_va);
                            for (uint32_t b = cta * 16u + sub; b < n_vis; b += mega_ctas * 16u) {
                                const uint4 kv = reinterpret_cast<G_CPTR(uint4)>(k_comp + static_cast<uint64_t>(b) * 128u)[slane];
                                float sum_relu = 0.0f;
                                for (uint32_t h = 0u; h < i_h; ++h) {
                                    const uint4 qv = smem.topk.s_q[h * 16u + slane];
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
                                    scores_u32[b] = nonneg_f32_to_u32(sum_relu * st->qsa_idx_scale);
                                }
                            }
                            mega_grid_sync<true, false, false, false, IS_TP>(state_va, &s_loop.step_gen);

                            if (cta == 0u) {
                                qwen4_qsa_idx_topk_select_cta0(
                                    st->qsa_scores_va, st->qsa_sel_blocks_va, st->qsa_sel_counts_va,
                                    n_vis, st->max_sel_blocks,
                                    smem.topk.s_hist, &smem.topk.s_prefix_ok, &smem.topk.s_thresh, &smem.topk.s_gt_count);
                            } else {
                                if (cta == 1u) run_ring_commit();
                                run_qsa_prep(cta - 1u, mega_ctas - 1u);
                            }
                        } else if (do_sparse && mega_ctas > 1u) {
                            if (cta == 0u) {
                                qwen4_qsa_idx_topk_cta0(
                                    st->qsa_idx_q_va, sls->qsa_idx_k_comp_va, st->qsa_scores_va,
                                    st->qsa_sel_blocks_va, st->qsa_sel_counts_va,
                                    pos_base, i_h, R, st->max_sel_blocks, st->qsa_idx_scale,
                                    smem.topk.s_q, smem.topk.s_hist, &smem.topk.s_prefix_ok, &smem.topk.s_thresh, &smem.topk.s_gt_count);
                            } else {
                                if (cta == 1u) run_ring_commit();
                                run_qsa_prep(cta - 1u, mega_ctas - 1u);
                            }
                        } else {
                            if (cta == 0u) run_ring_commit();
                            run_qsa_prep(cta, mega_ctas);
                            if (do_sparse && cta == 0u) {
                                __syncthreads();
                                qwen4_qsa_idx_topk_cta0(
                                    st->qsa_idx_q_va, sls->qsa_idx_k_comp_va, st->qsa_scores_va,
                                    st->qsa_sel_blocks_va, st->qsa_sel_counts_va,
                                    pos_base, i_h, R, st->max_sel_blocks, st->qsa_idx_scale,
                                    smem.topk.s_q, smem.topk.s_hist, &smem.topk.s_prefix_ok, &smem.topk.s_thresh, &smem.topk.s_gt_count);
                            }
                        }
                    } else {
                        run_qsa_prep(cta, mega_ctas);
                        if (do_sparse) {
                            const uint32_t max_vis = (pos_base + m_tokens) / R;
                            if (max_vis > st->max_sel_blocks && i_h <= 4u && mega_ctas > m_tokens) {
                                mega_grid_sync<true, false, false, true, IS_TP>(state_va, &s_loop.step_gen);
                                for (uint32_t t = 0u; t < m_tokens; ++t) {
                                    const uint32_t n_vis = (pos_base + t + 1u) / R;
                                    if (n_vis <= st->max_sel_blocks) continue;
                                    const uint32_t total_q4 = i_h * 16u;
                                    G_CPTR(uint4) q4_src = reinterpret_cast<G_CPTR(uint4)>(st->qsa_idx_q_va + static_cast<uint64_t>(t) * i_h * i_d * 2ull);
                                    for (uint32_t idx = tid; idx < total_q4; idx += kMegaThreads) smem.topk.s_q[idx] = q4_src[idx];
                                    __syncthreads();
                                    const uint32_t sub = tid >> 4;
                                    const uint32_t slane = tid & 15u;
                                    G_CPTR(uint16_t) k_comp = reinterpret_cast<G_CPTR(uint16_t)>(sls->qsa_idx_k_comp_va);
                                    G_PTR(uint32_t) scores_u32 = reinterpret_cast<G_PTR(uint32_t)>(st->qsa_scores_va) + static_cast<uint64_t>(t) * score_stride;
                                    for (uint32_t b = cta * 16u + sub; b < n_vis; b += mega_ctas * 16u) {
                                        const uint4 kv = reinterpret_cast<G_CPTR(uint4)>(k_comp + static_cast<uint64_t>(b) * 128u)[slane];
                                        float sum_relu = 0.0f;
                                        for (uint32_t h = 0u; h < i_h; ++h) {
                                            const uint4 qv = smem.topk.s_q[h * 16u + slane];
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
                                        if (slane == 0u) scores_u32[b] = nonneg_f32_to_u32(sum_relu * st->qsa_idx_scale);
                                    }
                                    if (t + 1u < m_tokens) __syncthreads();
                                }
                                mega_grid_sync<true, false, false, true, IS_TP>(state_va, &s_loop.step_gen);
                                if (cta < m_tokens) {
                                    const uint32_t t = cta;
                                    const uint32_t n_vis = (pos_base + t + 1u) / R;
                                    const uint64_t sb_t = st->qsa_sel_blocks_va + static_cast<uint64_t>(t) * st->max_sel_blocks * 4ull;
                                    const uint64_t sc_t = st->qsa_sel_counts_va + static_cast<uint64_t>(t) * 4ull;
                                    if (n_vis <= st->max_sel_blocks) {
                                        G_PTR(uint32_t) sel_b = reinterpret_cast<G_PTR(uint32_t)>(sb_t);
                                        for (uint32_t b = tid; b < n_vis; b += kMegaThreads) sel_b[b] = b;
                                        if (tid == 0u) reinterpret_cast<G_PTR(uint32_t)>(sc_t)[0] = n_vis;
                                    } else {
                                        const uint64_t s_off = static_cast<uint64_t>(t) * score_stride * 4ull;
                                        qwen4_qsa_idx_topk_select_cta0(
                                            st->qsa_scores_va + s_off, sb_t, sc_t, n_vis, st->max_sel_blocks,
                                            smem.topk.s_hist, &smem.topk.s_prefix_ok, &smem.topk.s_thresh, &smem.topk.s_gt_count);
                                    }
                                }
                            } else {
                                mega_grid_sync<true, false, false, true, IS_TP>(state_va, &s_loop.step_gen);
                                for (uint32_t t = cta; t < m_tokens; t += mega_ctas) {
                                    qwen4_qsa_idx_topk_cta0(
                                        st->qsa_idx_q_va + static_cast<uint64_t>(t) * i_h * i_d * 2ull,
                                        sls->qsa_idx_k_comp_va,
                                        st->qsa_scores_va + static_cast<uint64_t>(t) * score_stride * 4ull,
                                        st->qsa_sel_blocks_va + static_cast<uint64_t>(t) * st->max_sel_blocks * 4ull,
                                        st->qsa_sel_counts_va + static_cast<uint64_t>(t) * 4ull,
                                        pos_base + t, i_h, R, st->max_sel_blocks, st->qsa_idx_scale,
                                        smem.topk.s_q, smem.topk.s_hist, &smem.topk.s_prefix_ok, &smem.topk.s_thresh, &smem.topk.s_gt_count);
                                    if (t + mega_ctas < m_tokens) __syncthreads();
                                }
                            }
                        }
                    }
                    mega_grid_sync<true, true, false, IsVerify, IS_TP>(state_va, &s_loop.step_gen);

                    if (uniform_u64(lay->qsa_kv_host_pool_va) != 0ull) {
                        if (cta == 0u) {
                            qwen4_mega_qsa_kv_resolve_cta0<IsVerify>(
                                lay,
                                sls->qsa_block_table_va,
                                st->qsa_sel_blocks_va,
                                st->qsa_sel_counts_va,
                                pos_base,
                                m_tokens,
                                do_sparse ? 1u : 0u,
                                R,
                                blk_sz,
                                st->max_sel_blocks);
                        }
                        mega_grid_sync<true, true, false, IsVerify, IS_TP>(state_va, &s_loop.step_gen);
                        const uint32_t kv_mode_u = uniform_u32(s_loop.kv_mode);
                        const uint32_t rec_b = (kv_mode_u == HIX2_KV_MODE_FP16) ? (256u * 2u) : 288u;
                        const uint32_t bbytes = blk_sz * h_kv * 2u * rec_b;
                        qwen4_mega_qsa_kv_copy_misses(
                            lay,
                            cta,
                            mega_ctas,
                            tid,
                            bbytes);
                        mega_grid_sync<true, true, false, IsVerify, IS_TP>(state_va, &s_loop.step_gen);
                    }
                }

                // Wave Q4: QSA Attention across m tokens (causal pos_base + t, split-KV when span >= 128)
                {
                    Q4_PHASE_WAVES;
                    Q4_PHASE_LAYER_VARS;
                    G_CPTR(StateT) st = st_l;
                    const uint32_t pos_base = uniform_u32(s_loop.pos);
                    const uint32_t use_sparse = uniform_u32(s_loop.use_sparse);
                    const uint32_t h_q = uniform_u32(st->num_attention_heads);
                    const uint32_t h_kv = uniform_u32(st->num_key_value_heads);
                    const uint32_t blk_sz = uniform_u32(st->block_size);
                    const uint32_t R = uniform_u32(st->indexer_compress_ratio);
                    const float attn_scale = st->qsa_attn_scale;
                    const uint32_t gqa_ratio = h_q / h_kv;
                    const uint64_t pool_recs = static_cast<uint64_t>(h_kv) * blk_sz;
                    const bool blk16 = (blk_sz == 16u);
                    constexpr float kLog2E = 1.4426950408889634f;
                    constexpr float kLn2 = 0.6931471805599453f;
                    const uint32_t q_stride = uniform_u32(h_q * 256u);

                    uint64_t lay_a_u = reinterpret_cast<uint64_t>(lay);
                    asm volatile("" : "+s"(lay_a_u));
                    G_CPTR(Hix2Qwen4MegaLayerDesc) lay_a = reinterpret_cast<G_CPTR(Hix2Qwen4MegaLayerDesc)>(lay_a_u);
                    G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(sls->qsa_block_table_va);
                    G_CPTR(uint8_t) kv_pool_bytes = reinterpret_cast<G_CPTR(uint8_t)>(uniform_u64(lay_a->qsa_kv_pool_va));
                    const uint64_t qsa_kv_res_va = uniform_u64(lay_a->qsa_kv_res_va);

                    const uint32_t max_seq_tot = pos_base + m_tokens;
                    const uint32_t span = (use_sparse != 0u) ? ((max_seq_tot < st->indexer_budget) ? max_seq_tot : st->indexer_budget) : max_seq_tot;
                    const bool is_sp = (use_sparse != 0u);

                    auto run_qsa_wave = [&](auto fp16_tag) {
                        constexpr bool IsFp16 = decltype(fp16_tag)::value;
                        if (span >= 128u) {
                            const uint32_t raw_sp = span / 64u;
                            const uint32_t n_splits = (raw_sp < 2u) ? 2u : ((raw_sp > 32u) ? 32u : raw_sp);
                            const uint32_t mh = h_q * n_splits;
                            const uint32_t total_work = uniform_u32(m_tokens * mh);

                            for (uint32_t wid = global_wave; wid < total_work; wid += total_waves) {
                                const uint32_t t = IsVerify ? (wid / mh) : 0u;
                                const uint32_t rem = IsVerify ? (wid - t * mh) : wid;
                                const uint32_t sp = rem / h_q;
                                const uint32_t h = rem - sp * h_q;
                                const uint32_t kh = h / gqa_ratio;
                                const uint32_t pos = pos_base + t;
                                const uint32_t seq_len_t = pos + 1u;
                                G_CPTR(uint32_t) sb = reinterpret_cast<G_CPTR(uint32_t)>(st->qsa_sel_blocks_va + static_cast<uint64_t>(t) * st->max_sel_blocks * 4ull);
                                const uint32_t n_sel = is_sp ? reinterpret_cast<G_CPTR(uint32_t)>(st->qsa_sel_counts_va)[t] : 0u;
                                const uint32_t sel_items = n_sel * R;
                                const uint32_t tail_start = (seq_len_t / R) * R;
                                const uint32_t tail_len = (seq_len_t > tail_start) ? (seq_len_t - tail_start) : 0u;
                                const uint32_t total_items = is_sp ? (sel_items + tail_len) : seq_len_t;
                                const uint32_t chunk = (total_items + n_splits - 1u) / n_splits;
                                const uint32_t start = sp * chunk;
                                const uint32_t end = (start + chunk < total_items) ? (start + chunk) : total_items;

                                const uint4 q4 = reinterpret_cast<G_CPTR(uint4)>(st->qsa_q_va + (static_cast<uint64_t>(t) * q_stride + static_cast<uint64_t>(h) * 256u) * 2ull)[lane];
                                float m_i_log2 = -1.0e30f;
                                float l_i = 0.0f;
                                float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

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
                                        if (kp > pos || kp >= seq_len_t) continue;
                                    } else {
                                        kp = tail_start + (idx - sel_items);
                                    }
                                    hix2_qwen4_qsa_attend_pos_w32<!IsFp16>(
                                        kp, kh, static_cast<int>(lane), blk_sz, blk16, IsFp16, attn_scale, q4,
                                        pool_recs, blk_tbl, kv_pool_bytes, m_i_log2, l_i, acc, qsa_kv_res_va);
                                }

                                const uint64_t hs_idx = (static_cast<uint64_t>(t) * h_q + h) * n_splits + sp;
                                if (lane == 0u) {
                                    G_PTR(float) ml = reinterpret_cast<G_PTR(float)>(st->qsa_split_ml_va) + hs_idx * 2u;
                                    ml[0] = (l_i > 0.0f) ? (m_i_log2 * kLn2) : -1.0e30f;
                                    ml[1] = l_i;
                                }
                                G_PTR(f32x4) pacc4 = reinterpret_cast<G_PTR(f32x4)>(st->qsa_split_acc_va + (hs_idx * 256u + static_cast<uint64_t>(lane) * 8u) * 4ull);
                                pacc4[0] = f32x4{acc[0], acc[1], acc[2], acc[3]};
                                pacc4[1] = f32x4{acc[4], acc[5], acc[6], acc[7]};
                            }
                            mega_grid_sync<true, false, false, IsVerify, IS_TP>(state_va, &s_loop.step_gen);

                            const uint32_t tot_mh_q = uniform_u32(m_tokens * h_q);
                            for (uint32_t th = global_wave; th < tot_mh_q; th += total_waves) {
                                const uint32_t t = IsVerify ? (th / h_q) : 0u;
                                const uint32_t h = IsVerify ? (th - t * h_q) : th;
                                const uint64_t base_hs = (static_cast<uint64_t>(t) * h_q + h) * n_splits;
                                G_CPTR(float) ml_base = reinterpret_cast<G_CPTR(float)>(st->qsa_split_ml_va) + base_hs * 2u;

                                float g_m = -1.0e30f;
                                for (uint32_t sp = 0u; sp < n_splits; ++sp) {
                                    const float m_s = ml_base[sp * 2u];
                                    const float l_s = ml_base[sp * 2u + 1u];
                                    if (l_s > 0.0f && m_s > g_m) g_m = m_s;
                                }
                                float tot_l = 0.0f;
                                float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                                for (uint32_t sp = 0u; sp < n_splits; ++sp) {
                                    const float m_s = ml_base[sp * 2u];
                                    const float l_s = ml_base[sp * 2u + 1u];
                                    if (l_s > 0.0f) {
                                        const float w = hw_exp2_f32((m_s - g_m) * kLog2E);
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
                                const uint64_t elem_off = static_cast<uint64_t>(t) * q_stride + static_cast<uint64_t>(h) * 256ull;
                                hix2_qwen4_qsa_gate_store_w32(
                                    st->qsa_gate_va, st->qsa_attn_out_va, elem_off,
                                    static_cast<int>(lane), inv_l, a);
                            }
                        } else {
                            const uint32_t tot_mh_q = uniform_u32(m_tokens * h_q);
                            for (uint32_t th = global_wave; th < tot_mh_q; th += total_waves) {
                                const uint32_t t = IsVerify ? (th / h_q) : 0u;
                                const uint32_t h = IsVerify ? (th - t * h_q) : th;
                                const uint32_t kh = h / gqa_ratio;
                                const uint32_t pos = pos_base + t;
                                const uint32_t seq_len_t = pos + 1u;
                                G_CPTR(uint32_t) sb = reinterpret_cast<G_CPTR(uint32_t)>(st->qsa_sel_blocks_va + static_cast<uint64_t>(t) * st->max_sel_blocks * 4ull);
                                const uint32_t n_sel = is_sp ? reinterpret_cast<G_CPTR(uint32_t)>(st->qsa_sel_counts_va)[t] : 0u;
                                const uint32_t sel_items = n_sel * R;
                                const uint32_t tail_start = (seq_len_t / R) * R;
                                const uint32_t tail_len = (seq_len_t > tail_start) ? (seq_len_t - tail_start) : 0u;
                                const uint32_t total_items = is_sp ? (sel_items + tail_len) : seq_len_t;
                                const uint64_t elem_off = static_cast<uint64_t>(t) * q_stride + static_cast<uint64_t>(h) * 256ull;
                                const uint4 q4 = reinterpret_cast<G_CPTR(uint4)>(st->qsa_q_va + elem_off * 2ull)[lane];
                                float m_i_log2 = -1.0e30f;
                                float l_i = 0.0f;
                                float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

                                uint32_t si = 0u;
                                uint32_t u = 0u;
                                uint32_t cur_sb_base = (is_sp && sel_items > 0u) ? (sb[0] * R) : 0u;
                                for (uint32_t idx = 0u; idx < total_items; ++idx) {
                                    uint32_t kp;
                                    if (!is_sp) {
                                        kp = idx;
                                    } else if (idx < sel_items) {
                                        kp = cur_sb_base + u;
                                        if (++u == R) {
                                            u = 0u;
                                            ++si;
                                            if (idx + 1u < sel_items) cur_sb_base = sb[si] * R;
                                        }
                                        if (kp > pos || kp >= seq_len_t) continue;
                                    } else {
                                        kp = tail_start + (idx - sel_items);
                                    }
                                    hix2_qwen4_qsa_attend_pos_w32<!IsFp16>(
                                        kp, kh, static_cast<int>(lane), blk_sz, blk16, IsFp16, attn_scale, q4,
                                        pool_recs, blk_tbl, kv_pool_bytes, m_i_log2, l_i, acc, qsa_kv_res_va);
                                }

                                const float inv_l = (l_i > 0.0f) ? __builtin_amdgcn_rcpf(l_i) : 0.0f;
                                hix2_qwen4_qsa_gate_store_w32(
                                    st->qsa_gate_va, st->qsa_attn_out_va, elem_off,
                                    static_cast<int>(lane), inv_l, acc);
                            }
                        }
                    };
                    if (uniform_u32(s_loop.kv_mode) == HIX2_KV_MODE_FP16) {
                        run_qsa_wave(Hix2BoolTag<true>{});
                    } else {
                        run_qsa_wave(Hix2BoolTag<false>{});
                    }
                    mega_grid_sync<true, false, false, IsVerify, IS_TP>(state_va, &s_loop.step_gen);
                    hix2_qwen4_prof_mark<EnableProfile, StateT>(state_va, 7u, cta, tid);
                    if (tid == 0u) {
                        s_loop.phase = 5u;
                        s_loop.run_gem = 0u;
                    }
                }
            }
                break;
            }
            case 5u: {
            if constexpr (kHasLayer) {
                // Unified Wave G5/Q5: attn_out -> sub_out (or int32 Split-K in logits_va)
                {
                    Q4_PHASE_WAVES;
                    Q4_PHASE_LAYER_VARS;
                    G_CPTR(StateT) st = st_l;
                    const uint64_t in_va = uniform_u64(s_loop.attn_in_va);
                    const uint64_t d_va = uniform_u64(s_loop.attn_out_desc_va);
                    uint32_t run_lds = uniform_u32(s_loop.run_lds_attn_proj);
                    float x_sc_lds = s_loop.attn_x_sc;
                    if constexpr (!IsVerify) {
                        if (run_lds == 0u) {
                            const uint32_t rot_in = qdesc_rot_in<IS_V6>(d_va);
                            const uint32_t k_cols = qdesc_k_cols<IS_V6>(d_va);
                            if ((rot_in == 128u) && (k_cols <= 4096u) && ((in_va & 7ull) == 0ull)) {
                                x_sc_lds = qwen4_fwht_quant_to_lds<IS_V6>(
                                    in_va, d_va, smem.fwht.lds_tiles, smem.fwht.s_am, smem.fwht.s_xi8);
                                run_lds = 1u;
                                if (tid == 0u) {
                                    s_loop.run_lds_attn_proj = 1u;
                                    s_loop.attn_x_sc = x_sc_lds;
                                }
                                __syncthreads();
                            }
                        }
                    }

                    if constexpr (IS_V6 || IsVerify) {
                        bool use_lds = false;
                        const bool is_ns2 = IS_V6 ? qdesc_v6_is_non_soa(d_va) : false;
                        if constexpr (IsVerify) {
                            const uint32_t k_cols = qdesc_k_cols<IS_V6>(d_va);
                            const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
                            for (uint32_t t = cta; t < m_tokens; t += mega_ctas) {
                                qwen4_fwht_quant_row_offset<IS_V6>(
                                    in_va, k_cols, t, t,
                                    qdesc_inv_col_scale_va<IS_V6>(d_va),
                                    st->x_i8_va, st->x_sc_va, k_cols,
                                    qdesc_rot_in<IS_V6>(d_va), HIX2_ACT_SWIGLU_NONE,
                                    qdesc_col_off<IS_V6>(d_va), qdesc_col_seed<IS_V6>(d_va),
                                    smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                                if (t + mega_ctas < m_tokens) __syncthreads();
                            }
                            mega_grid_sync<true, true, false, true, IS_TP>(state_va, &s_loop.step_gen);
                            const uint64_t x_i8_bytes = static_cast<uint64_t>(m_tokens) * k_cols;
#ifdef HIX2_QWEN4_SHARED_INCLUDE
                            const uint64_t x_cap = is_ns2 ? sizeof(smem.sk.v6_non_soa.x_i8) : sizeof(smem.sk.x_i8);
#else
                            const uint64_t x_cap = sizeof(smem.sk.x_i8);
#endif
                            use_lds = (x_i8_bytes <= x_cap);
                            if (use_lds) {
                                const uint32_t x_v4 = static_cast<uint32_t>(x_i8_bytes >> 4);
                                G_CPTR(uint4) src4 = reinterpret_cast<G_CPTR(uint4)>(st->x_i8_va);
#ifdef HIX2_QWEN4_SHARED_INCLUDE
                                L_PTR(uint4) dst_x = is_ns2 ? smem.sk.v6_non_soa.x_i8 : smem.sk.x_i8;
#else
                                L_PTR(uint4) dst_x = smem.sk.x_i8;
#endif
                                for (uint32_t p = tid; p < x_v4; p += static_cast<uint32_t>(kMegaThreads)) {
                                    dst_x[p] = src4[p];
                                }
                            }
                        } else if (run_lds == 0u) {
                            if (cta == 0u) {
                                qwen4_fwht_quant_desc<IS_V6>(
                                    in_va, d_va, st->x_i8_va, st->x_sc_va,
                                    smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                            }
                            mega_grid_sync<true, true, false, false, IS_TP>(state_va, &s_loop.step_gen);
                        }
                        if (tid == 0u) {
                            const bool p8_2 = IS_V6 && IsVerify && qdesc_v6_is_plain8_soa(d_va);
                            const uint32_t ns_flags = (is_ns2 ? 48u : 0u) | (p8_2 ? 64u : 0u);
                            s_loop.v6.site = 2u;
                            s_loop.v6.tot = qdesc_work_groups<IS_V6>(d_va);
                            s_loop.v6.va0 = d_va;
                            s_loop.v6.va1 = st->sub_out_va;
                            s_loop.v6.u0 = st->hidden_size;
                            s_loop.v6.flags = ((!IsVerify && run_lds != 0u) ? 1u : ((IsVerify && use_lds) ? 2u : 0u)) | ns_flags;
                            s_loop.v6.f0 = x_sc_lds;
                            s_loop.phase = 6u;
                            s_loop.run_gem = 1u;
                        }
                    } else if (run_lds != 0u) {
                        const uint32_t gsk = qwen4_v5_dense_1_or_grid_sk_lds<IS_TP, IS_TP>(
                            state_va, &s_loop.step_gen,
                            smem.fwht.s_xi8, x_sc_lds, d_va, st->sub_out_va, st->hidden_size);
                        if (tid == 0u) {
                            s_loop.attn_grid_sk = gsk;
                            s_loop.phase = 6u;
                            s_loop.run_gem = 0u;
                        }
                    } else {
                        const uint32_t gsk = qwen4_v5_dense_1_or_grid_sk<IS_TP, IS_TP>(
                            state_va, &s_loop.step_gen,
                            in_va, d_va, st->sub_out_va, st->hidden_size,
                            smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles, false);
                        const float ax = (!IS_TP && gsk > 1u) ? hix2_load_f32_glc(reinterpret_cast<G_CPTR(float)>(st->x_sc_va)) : 0.0f;
                        if (tid == 0u) {
                            s_loop.attn_grid_sk = gsk;
                            s_loop.attn_x_sc = ax;
                            s_loop.phase = 6u;
                            s_loop.run_gem = 0u;
                        }
                    }
                }
            }
                break;
            }
            case 6u: {
            if constexpr (kHasLayer) {
                    Q4_PHASE_WAVES;
                    Q4_PHASE_LAYER_VARS;
                    G_CPTR(StateT) st = st_l;
                    const uint64_t d_va = uniform_u64(s_loop.attn_out_desc_va);
                    const uint32_t H = uniform_u32(st->hidden_size);
                    if constexpr (IS_V6 || IsVerify) {
                        if (qdesc_rot_out<IS_V6>(d_va) > 1u) {
                            qwen4_unrot128_rows(
                                st->sub_out_va, m_tokens, H, H,
                                qdesc_row_off<IS_V6>(d_va), qdesc_row_seed<IS_V6>(d_va),
                                qdesc_needs_post_rs<IS_V6>(d_va) ? qdesc_row_scale_va<IS_V6>(d_va) : 0ull,
                                0u, false, global_wave, total_waves, lane);
                            mega_grid_sync<true, false, false, IsVerify, IS_TP>(state_va, &s_loop.step_gen);
                        }
                        if (tid == 0u) s_loop.attn_grid_sk = 1u;
                        __syncthreads();
                    }
                    hix2_qwen4_prof_mark<EnableProfile, StateT>(state_va, (uniform_u32(s_loop.is_gdn) != 0u) ? 5u : 8u, cta, tid);

                    if constexpr (IS_TP) {
                        (void)mega_p2p_allreduce_sub_out<IsVerify, true>(
                            state_va, &s_loop.step_gen,
                            st->p2p_state_va, st->sub_out_va, m_tokens * H);
                        if (tid == 0u) {
                            s_loop.attn_grid_sk = 1u;
                            s_loop.attn_x_sc = 0.0f;
                        }
                        __syncthreads();
                    }

                    // 2d. Attention HC combine fused with mlp_hc_norm
                    qwen4_hc_combine_norm_unified<IsVerify, IS_V6, IS_TP>(
                        state_va, &s_loop.step_gen, m_tokens,
                        lay->mlp_hc_norm_va, d_va,
                        uniform_u32(s_loop.attn_grid_sk), s_loop.attn_x_sc);
                    hix2_qwen4_prof_mark<EnableProfile, StateT>(state_va, 9u, cta, tid);

                    // 2e. MoE mHC input (norm skipped: already fused into 2d) -> blk_in_va & hc_inj_va
                    qwen4_hc_sublayer_in_unified<IsVerify, IS_TP, 2u>(
                        state_va, &s_loop.step_gen, m_tokens,
                        lay->mlp_hc_norm_va, lay->mlp_hc_down_va, lay->mlp_hc_up_va, lay->mlp_hc_inj_va,
                        st->blk_in_va, true, lay);
                    hix2_qwen4_prof_mark<EnableProfile, StateT>(state_va, 10u, cta, tid);
                }

            // 2f. MoE: router + overlapped shared + routed V5/V6 + moe_hc_combine
            {
                Q4_PHASE_WAVES;
                Q4_PHASE_LAYER_VARS;
                G_CPTR(StateT) st = st_l;
                const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
                const uint32_t H = uniform_u32(st->hidden_size);
                const uint32_t top_k = uniform_u32(st->top_k);
                const uint32_t n_exp = uniform_u32(st->n_routed_experts);
                const uint32_t inter = uniform_u32(qdesc_r_total<IS_V6>(lay->moe_w13_descs_va) >> 1);
                const uint32_t sh_inter = uniform_u32(qdesc_r_total<IS_V6>(lay->moe_sh_gate_descs_va));
                const uint32_t HC = uniform_u32(st->hc_count);
                const uint32_t pairs = uniform_u32(IsVerify ? (m_tokens * top_k) : top_k);
                const bool pair_q = (uniform_u32(lay->w13_needs_pair_quant) != 0u);
                const bool sh_up_matched = qquant_matches<IS_V6>(lay->moe_sh_gate_descs_va, lay->moe_sh_up_descs_va);

                // Phase M1: distributed router + sh_gate FWHT + optional sh_up FWHT + optional non-pair w13 FWHT
                {
                    const uint32_t n_kinds = 1u + (sh_up_matched ? 0u : 1u) + (pair_q ? 0u : 1u);
                    const uint32_t n_fwht = uniform_u32(n_kinds * m_tokens);
                    auto run_moe_fwht = [&](uint32_t task_idx) {
                        const uint32_t kind = task_idx / m_tokens;
                        const uint32_t t = task_idx - kind * m_tokens;
                        uint64_t d_va = lay->moe_sh_gate_descs_va;
                        uint64_t xi8 = st->sh_x_i8_va;
                        uint64_t xsc = st->sh_x_sc_va;
                        if (kind == 1u) {
                            d_va = (!sh_up_matched) ? lay->moe_sh_up_descs_va : lay->moe_w13_descs_va;
                            xi8 = (!sh_up_matched) ? st->aux_x_i8_0_va : st->x_i8_va;
                            xsc = (!sh_up_matched) ? st->aux_x_sc_0_va : st->x_sc_va;
                        } else if (kind == 2u) {
                            d_va = lay->moe_w13_descs_va;
                            xi8 = st->x_i8_va;
                            xsc = st->x_sc_va;
                        }
                        qwen4_fwht_quant_row_offset<IS_V6>(
                            st->blk_in_va, H, t, t,
                            qdesc_inv_col_scale_va<IS_V6>(d_va),
                            xi8, xsc, H,
                            qdesc_rot_in<IS_V6>(d_va), HIX2_ACT_SWIGLU_NONE,
                            qdesc_col_off<IS_V6>(d_va), qdesc_col_seed<IS_V6>(d_va),
                            smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                    };

                    auto run_router_gemm = [&](uint32_t c_off, uint32_t c_cnt) {
                        const uint32_t h_words = H >> 1;
                        const uint32_t h_v4 = H >> 3;
                        const bool can_v4 = ((H & 7u) == 0u) && (((st->blk_in_va | lay->moe_gate_va) & 15ull) == 0ull);
                        G_PTR(float) log_p = reinterpret_cast<G_PTR(float)>(st->r_out_va);
#if !defined(HIX2_RDNA3)
                        const uint32_t rw = uniform_u32(wave * c_cnt + c_off);
#else
                        const uint32_t rw = uniform_u32(c_off * kMegaWaves + wave);
#endif
                        const uint32_t rtw = uniform_u32(c_cnt * kMegaWaves);
                        if (can_v4 && h_v4 <= 512u && m_tokens <= 6u) {
                            if constexpr (IsVerify) {
                                // Gate split-K on n_exp >= 64: small-n_exp (<64) synthetic/unit checkpoints
                                // saturate <16 CUs and match eng_ref bit-exact single-wave FP32 order.
                                if ((h_v4 & 1u) == 0u && (n_exp >= 64u) && (n_exp * 2u <= rtw) &&
                                    (m_tokens * h_v4 <= 1920u)) {
                                    // 2-wave split-K per expert: 4 experts x 2 halves per CTA.
                                    // e = c_off*4 + (wave>>1) covers n_exp because n_exp <= 4*c_cnt.
                                    const uint32_t w_pair = uniform_u32(wave >> 1);
                                    const uint32_t half_w = uniform_u32(wave & 1u);
                                    const uint32_t e_base = uniform_u32(c_off * 4u);
                                    if (e_base < n_exp) {
                                        G_CPTR(uint4) x4s = reinterpret_cast<G_CPTR(uint4)>(st->blk_in_va);
                                        L_PTR(uint4) sx4s = smem.gemv.xs4;
                                        for (uint32_t p = tid; p < m_tokens * h_v4; p += kMegaThreads) sx4s[p] = x4s[p];
                                        __syncthreads();
                                        const uint32_t e = e_base + w_pair;
                                        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f;
                                        if (e < n_exp) {
                                            const uint32_t half_v4 = h_v4 >> 1;
                                            const uint32_t p_beg = half_w * half_v4;
                                            const uint32_t p_end = p_beg + half_v4;
                                            G_CPTR(uint4) gw4 = reinterpret_cast<G_CPTR(uint4)>(lay->moe_gate_va) + static_cast<uint64_t>(e) * h_v4;
                                            for (uint32_t p = p_beg + lane; p < p_end; p += 32u) {
                                                const uint4 wv = hix2_load_u4_slc(&gw4[p]);
                                                const uint4 x0 = sx4s[p];
                                                a0 = hix2_dot2_u32(x0.x, wv.x, a0); a0 = hix2_dot2_u32(x0.y, wv.y, a0);
                                                a0 = hix2_dot2_u32(x0.z, wv.z, a0); a0 = hix2_dot2_u32(x0.w, wv.w, a0);
                                                if (m_tokens > 1u) {
                                                    const uint4 x1 = sx4s[h_v4 + p];
                                                    a1 = hix2_dot2_u32(x1.x, wv.x, a1); a1 = hix2_dot2_u32(x1.y, wv.y, a1);
                                                    a1 = hix2_dot2_u32(x1.z, wv.z, a1); a1 = hix2_dot2_u32(x1.w, wv.w, a1);
                                                }
                                                if (m_tokens > 2u) {
                                                    const uint4 x2 = sx4s[2u * h_v4 + p];
                                                    a2 = hix2_dot2_u32(x2.x, wv.x, a2); a2 = hix2_dot2_u32(x2.y, wv.y, a2);
                                                    a2 = hix2_dot2_u32(x2.z, wv.z, a2); a2 = hix2_dot2_u32(x2.w, wv.w, a2);
                                                }
                                                if (m_tokens > 3u) {
                                                    const uint4 x3 = sx4s[3u * h_v4 + p];
                                                    a3 = hix2_dot2_u32(x3.x, wv.x, a3); a3 = hix2_dot2_u32(x3.y, wv.y, a3);
                                                    a3 = hix2_dot2_u32(x3.z, wv.z, a3); a3 = hix2_dot2_u32(x3.w, wv.w, a3);
                                                }
                                                if (m_tokens > 4u) {
                                                    const uint4 x4r = sx4s[4u * h_v4 + p];
                                                    a4 = hix2_dot2_u32(x4r.x, wv.x, a4); a4 = hix2_dot2_u32(x4r.y, wv.y, a4);
                                                    a4 = hix2_dot2_u32(x4r.z, wv.z, a4); a4 = hix2_dot2_u32(x4r.w, wv.w, a4);
                                                }
                                                if (m_tokens > 5u) {
                                                    const uint4 x5r = sx4s[5u * h_v4 + p];
                                                    a5 = hix2_dot2_u32(x5r.x, wv.x, a5); a5 = hix2_dot2_u32(x5r.y, wv.y, a5);
                                                    a5 = hix2_dot2_u32(x5r.z, wv.z, a5); a5 = hix2_dot2_u32(x5r.w, wv.w, a5);
                                                }
                                            }
                                            a0 = hix2_wave_sum_f32(a0);
                                            if (m_tokens > 1u) a1 = hix2_wave_sum_f32(a1);
                                            if (m_tokens > 2u) a2 = hix2_wave_sum_f32(a2);
                                            if (m_tokens > 3u) a3 = hix2_wave_sum_f32(a3);
                                            if (m_tokens > 4u) a4 = hix2_wave_sum_f32(a4);
                                            if (m_tokens > 5u) a5 = hix2_wave_sum_f32(a5);
                                        }
                                        if (half_w != 0u && lane == 0u && e < n_exp) {
                                            L_PTR(float) sr = smem.gemv.split_red + w_pair * 6u;
                                            sr[0] = a0;
                                            if (m_tokens > 1u) sr[1] = a1;
                                            if (m_tokens > 2u) sr[2] = a2;
                                            if (m_tokens > 3u) sr[3] = a3;
                                            if (m_tokens > 4u) sr[4] = a4;
                                            if (m_tokens > 5u) sr[5] = a5;
                                        }
                                        __syncthreads();
                                        if (half_w == 0u && lane == 0u && e < n_exp) {
                                            L_PTR(float) sr = smem.gemv.split_red + w_pair * 6u;
                                            G_PTR(float) lp = log_p + e;
                                            lp[0] = a0 + sr[0];
                                            if (m_tokens > 1u) lp[n_exp] = a1 + sr[1];
                                            if (m_tokens > 2u) lp[2u * n_exp] = a2 + sr[2];
                                            if (m_tokens > 3u) lp[3u * n_exp] = a3 + sr[3];
                                            if (m_tokens > 4u) lp[4u * n_exp] = a4 + sr[4];
                                            if (m_tokens > 5u) lp[5u * n_exp] = a5 + sr[5];
                                        }
                                    }
                                    return;
                                }
                            }
                            const uint32_t sx_cap = IsVerify ? 1920u : 1024u;
                            const bool use_lds_x = (IsVerify ? (n_exp >= mega_ctas) : (n_exp > rtw)) &&
                                (m_tokens * h_v4 <= sx_cap);
                            G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(st->blk_in_va);
                            L_PTR(uint4) sx4 = smem.gemv.xs4;
                            if (use_lds_x) {
                                for (uint32_t p = tid; p < m_tokens * h_v4; p += kMegaThreads) sx4[p] = x4[p];
                                __syncthreads();
                            }
                            auto run_router_v4 = [&](auto lds_tag) __attribute__((always_inline)) {
                                constexpr bool UseLds = decltype(lds_tag)::value;
                                auto load_xv4 = [&](uint32_t idx) __attribute__((always_inline)) -> uint4 {
                                    if constexpr (UseLds) {
                                        return static_cast<uint4>(sx4[idx]);
                                    } else {
                                        return static_cast<uint4>(x4[idx]);
                                    }
                                };
                                for (uint32_t e = rw; e < n_exp; e += rtw) {
                                    G_CPTR(uint4) gw4 = reinterpret_cast<G_CPTR(uint4)>(lay->moe_gate_va) + static_cast<uint64_t>(e) * h_v4;
                                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f;
                                    for (uint32_t p = lane; p < h_v4; p += 32u) {
                                        const uint4 wv = hix2_load_u4_slc(&gw4[p]);
                                        const uint4 x0 = load_xv4(p);
                                        a0 = hix2_dot2_u32(x0.x, wv.x, a0); a0 = hix2_dot2_u32(x0.y, wv.y, a0);
                                        a0 = hix2_dot2_u32(x0.z, wv.z, a0); a0 = hix2_dot2_u32(x0.w, wv.w, a0);
                                        if (m_tokens > 1u) {
                                            const uint4 x1 = load_xv4(h_v4 + p);
                                            a1 = hix2_dot2_u32(x1.x, wv.x, a1); a1 = hix2_dot2_u32(x1.y, wv.y, a1);
                                            a1 = hix2_dot2_u32(x1.z, wv.z, a1); a1 = hix2_dot2_u32(x1.w, wv.w, a1);
                                        }
                                        if (m_tokens > 2u) {
                                            const uint4 x2 = load_xv4(2u * h_v4 + p);
                                            a2 = hix2_dot2_u32(x2.x, wv.x, a2); a2 = hix2_dot2_u32(x2.y, wv.y, a2);
                                            a2 = hix2_dot2_u32(x2.z, wv.z, a2); a2 = hix2_dot2_u32(x2.w, wv.w, a2);
                                        }
                                        if (m_tokens > 3u) {
                                            const uint4 x3 = load_xv4(3u * h_v4 + p);
                                            a3 = hix2_dot2_u32(x3.x, wv.x, a3); a3 = hix2_dot2_u32(x3.y, wv.y, a3);
                                            a3 = hix2_dot2_u32(x3.z, wv.z, a3); a3 = hix2_dot2_u32(x3.w, wv.w, a3);
                                        }
                                        if (m_tokens > 4u) {
                                            const uint4 x4r = load_xv4(4u * h_v4 + p);
                                            a4 = hix2_dot2_u32(x4r.x, wv.x, a4); a4 = hix2_dot2_u32(x4r.y, wv.y, a4);
                                            a4 = hix2_dot2_u32(x4r.z, wv.z, a4); a4 = hix2_dot2_u32(x4r.w, wv.w, a4);
                                        }
                                        if (m_tokens > 5u) {
                                            const uint4 x5r = load_xv4(5u * h_v4 + p);
                                            a5 = hix2_dot2_u32(x5r.x, wv.x, a5); a5 = hix2_dot2_u32(x5r.y, wv.y, a5);
                                            a5 = hix2_dot2_u32(x5r.z, wv.z, a5); a5 = hix2_dot2_u32(x5r.w, wv.w, a5);
                                        }
                                    }
                                    a0 = hix2_wave_sum_f32(a0);
                                    if (m_tokens > 1u) a1 = hix2_wave_sum_f32(a1);
                                    if (m_tokens > 2u) a2 = hix2_wave_sum_f32(a2);
                                    if (m_tokens > 3u) a3 = hix2_wave_sum_f32(a3);
                                    if (m_tokens > 4u) a4 = hix2_wave_sum_f32(a4);
                                    if (m_tokens > 5u) a5 = hix2_wave_sum_f32(a5);
                                    if (lane == 0u) {
                                        log_p[e] = a0;
                                        if (m_tokens > 1u) log_p[n_exp + e] = a1;
                                        if (m_tokens > 2u) log_p[2u * n_exp + e] = a2;
                                        if (m_tokens > 3u) log_p[3u * n_exp + e] = a3;
                                        if (m_tokens > 4u) log_p[4u * n_exp + e] = a4;
                                        if (m_tokens > 5u) log_p[5u * n_exp + e] = a5;
                                    }
                                }
                            };
                            if (use_lds_x) {
                                run_router_v4(Hix2BoolTag<true>{});
                            } else {
                                run_router_v4(Hix2BoolTag<false>{});
                            }
                        } else {
                            for (uint32_t t = 0u; t < m_tokens; ++t) {
                                G_CPTR(uint32_t) x32 = reinterpret_cast<G_CPTR(uint32_t)>(st->blk_in_va) + static_cast<uint64_t>(t) * h_words;
                                for (uint32_t e = rw; e < n_exp; e += rtw) {
                                    G_CPTR(uint32_t) gw32 = reinterpret_cast<G_CPTR(uint32_t)>(lay->moe_gate_va) + static_cast<uint64_t>(e) * h_words;
                                    float acc = 0.0f;
                                    for (uint32_t w_i = lane; w_i < h_words; w_i += 32u) {
                                        acc = hix2_dot2_u32(x32[w_i], gw32[w_i], acc);
                                    }
                                    acc = hix2_wave_sum_f32(acc);
                                    if (lane == 0u) log_p[static_cast<uint64_t>(t) * n_exp + e] = acc;
                                }
                            }
                        }
                    };

                    if (mega_ctas > n_fwht) {
                        if (cta < n_fwht) {
                            run_moe_fwht(cta);
                        } else {
                            run_router_gemm(cta - n_fwht, mega_ctas - n_fwht);
                        }
                        mega_grid_sync<true, true, false, IsVerify, IS_TP>(state_va, &s_loop.step_gen);
                    } else {
                        for (uint32_t task_idx = cta; task_idx < n_fwht; task_idx += mega_ctas) {
                            run_moe_fwht(task_idx);
                            if (task_idx + mega_ctas < n_fwht) __syncthreads();
                        }
                        mega_grid_sync<true, true, false, IsVerify, IS_TP>(state_va, &s_loop.step_gen);
                        run_router_gemm(cta, mega_ctas);
                        mega_grid_sync<true, true, false, IsVerify, IS_TP>(state_va, &s_loop.step_gen);
                    }

                    if constexpr (!IsVerify) {
                        if (wave == 0u) {
                            G_CPTR(float) log_p = reinterpret_cast<G_CPTR(float)>(st->r_out_va);
                            const uint32_t n_chunks = (n_exp + 31u) >> 5;
                            for (uint32_t j = 0u; j < n_chunks; ++j) {
                                const uint32_t e = j * 32u + lane;
                                if (e < n_exp) smem.router.s_logits[0][e] = log_p[e];
                            }
                            qwen4_router_select_wave0_lds(
                                s_loop.router_ids, s_loop.router_wts, n_exp, top_k, st->norm_topk_prob, lane, smem.router.s_logits[0]);
                            if (lane == 0u) {
                                const bool ep_act = IS_V6 && IS_TP &&
                                    ((st->is_v6 & HIX2_QWEN4_MEGA_MOE_EP_BIT) != 0u);
                                const uint32_t ep_w = ep_act ? st->tp_world : 1u;
                                const uint32_t ep_r = ep_act ? st->tp_rank : 0u;
                                uint32_t cnt = 0u;
                                for (uint32_t p = 0u; p < top_k; ++p) {
                                    const uint32_t geid = s_loop.router_ids[p] % n_exp;
                                    if (!ep_act || ((geid % ep_w) == ep_r)) {
                                        s_loop.ep_pids[cnt++] = static_cast<uint8_t>(p);
                                    }
                                }
                                s_loop.ep_cnt = cnt;
                            }
                        }
                        __syncthreads();
                        if (cta == 0u && tid < top_k) {
                            reinterpret_cast<G_PTR(uint32_t)>(st->router_ids_va)[tid] = s_loop.router_ids[tid];
                            reinterpret_cast<G_PTR(float)>(st->router_wts_va)[tid] = s_loop.router_wts[tid];
                        }
                    } else {
#ifdef HIX2_QWEN4_SHARED_INCLUDE
                        if (cta == 0u) {
                            for (uint32_t i = tid; i < 512u; i += kMegaThreads) {
                                smem.router.uniq_map[i] = 0xFFu;
                            }
                            if (wave < m_tokens) {
                                const uint32_t t = wave;
                                G_CPTR(float) log_p = reinterpret_cast<G_CPTR(float)>(st->r_out_va) + static_cast<uint64_t>(t) * n_exp;
                                for (uint32_t j = 0u; j < ((n_exp + 31u) >> 5); ++j) {
                                    const uint32_t e = j * 32u + lane;
                                    if (e < n_exp) smem.router.s_logits[t][e] = log_p[e];
                                }
                                L_PTR(uint32_t) t_rids = s_loop.router_ids + t * top_k;
                                L_PTR(float) t_rwts = s_loop.router_wts + t * top_k;
                                qwen4_router_select_wave0_lds(
                                    t_rids, t_rwts, n_exp, top_k, st->norm_topk_prob, lane, smem.router.s_logits[t]);
                                if (lane == 0u) {
                                    for (uint32_t k = 0u; k < top_k; ++k) {
                                        const uint32_t p = t * top_k + k;
                                        reinterpret_cast<G_PTR(uint32_t)>(st->router_ids_va)[p] = t_rids[k];
                                        reinterpret_cast<G_PTR(float)>(st->router_wts_va)[p] = t_rwts[k];
                                    }
                                }
                            }
                            __syncthreads();
                            L_PTR(uint32_t) sort_u32 = reinterpret_cast<L_PTR(uint32_t)>(&smem.router.s_logits[0][0]);
                            L_PTR(uint32_t) sort_cnt = sort_u32;
                            L_PTR(uint32_t) sort_off = sort_u32 + 8u;
                            L_PTR(uint32_t) sort_eids = sort_u32 + 16u;
                            L_PTR(uint32_t) sort_masks = sort_eids + HIX2_QWEN4_VERIFY_MAX_UNIQ_EXPERTS;
                            L_PTR(uint16_t) sort_pairs = reinterpret_cast<L_PTR(uint16_t)>(sort_masks + HIX2_QWEN4_VERIFY_MAX_UNIQ_EXPERTS);
                            if (tid == 0u) {
                                const bool ep_act = IS_V6 && IS_TP &&
                                    ((st->is_v6 & HIX2_QWEN4_MEGA_MOE_EP_BIT) != 0u);
                                const uint32_t ep_w = ep_act ? st->tp_world : 1u;
                                const uint32_t ep_r = ep_act ? st->tp_rank : 0u;
                                uint32_t nu = 0u;
                                for (uint32_t p = 0u; p < pairs; ++p) {
                                    const uint32_t geid = s_loop.router_ids[p] % n_exp;
                                    if (ep_act && ((geid % ep_w) != ep_r)) continue;
                                    const uint32_t eid = ep_act ? (geid / ep_w) : geid;
                                    const uint32_t tok = p / top_k;
                                    uint32_t found = 0xFFFFFFFFu;
                                    if (n_exp <= 512u) {
                                        const uint8_t m = smem.router.uniq_map[eid];
                                        if (m != 0xFFu) found = static_cast<uint32_t>(m);
                                    } else {
                                        for (uint32_t u = 0u; u < nu; ++u) {
                                            if (smem.router.uniq_eids[u] == eid) { found = u; break; }
                                        }
                                    }
                                    if (found == 0xFFFFFFFFu && nu < HIX2_QWEN4_VERIFY_MAX_UNIQ_EXPERTS) {
                                        found = nu++;
                                        if (n_exp <= 512u) smem.router.uniq_map[eid] = static_cast<uint8_t>(found);
                                        smem.router.uniq_eids[found] = eid;
                                        smem.router.uniq_masks[found] = 0u;
                                        for (uint32_t tk = 0u; tk < HIX2_QWEN4_VERIFY_MAX_M; ++tk) {
                                            smem.router.uniq_pairs[found * HIX2_QWEN4_VERIFY_MAX_M + tk] = 0xFFFFu;
                                        }
                                    }
                                    if (found < HIX2_QWEN4_VERIFY_MAX_UNIQ_EXPERTS) {
                                        smem.router.uniq_masks[found] |= (1u << tok);
                                        smem.router.uniq_pairs[found * HIX2_QWEN4_VERIFY_MAX_M + tok] = static_cast<uint16_t>(p);
                                    }
                                }
                                if (nu > 0u) {
                                    #pragma unroll
                                    for (uint32_t c = 0u; c <= HIX2_QWEN4_VERIFY_MAX_M; ++c) {
                                        sort_cnt[c] = 0u;
                                    }
                                    for (uint32_t i = 0u; i < nu; ++i) {
                                        sort_cnt[__popc(smem.router.uniq_masks[i])] += 1u;
                                    }
                                    uint32_t off_acc = 0u;
                                    #pragma unroll
                                    for (int c = static_cast<int>(HIX2_QWEN4_VERIFY_MAX_M); c >= 0; --c) {
                                        sort_off[c] = off_acc;
                                        off_acc += sort_cnt[c];
                                    }
                                    for (uint32_t i = 0u; i < nu; ++i) {
                                        const uint32_t km = smem.router.uniq_masks[i];
                                        const uint32_t pos = sort_off[__popc(km)]++;
                                        sort_eids[pos] = smem.router.uniq_eids[i];
                                        sort_masks[pos] = km;
                                        #pragma unroll
                                        for (uint32_t tk = 0u; tk < HIX2_QWEN4_VERIFY_MAX_M; ++tk) {
                                            sort_pairs[pos * HIX2_QWEN4_VERIFY_MAX_M + tk] =
                                                smem.router.uniq_pairs[i * HIX2_QWEN4_VERIFY_MAX_M + tk];
                                        }
                                    }
                                }
                                reinterpret_cast<G_PTR(uint32_t)>(st->moe_uniq_cnt_va)[0] = nu;
                                sort_cnt[0] = nu;
                            }
                            __syncthreads();
                            const uint32_t nu_vis = sort_cnt[0];
                            if (tid < nu_vis) {
                                const uint32_t u = tid;
                                G_PTR(uint32_t) ue = reinterpret_cast<G_PTR(uint32_t)>(st->moe_uniq_eids_va);
                                G_PTR(uint32_t) um = reinterpret_cast<G_PTR(uint32_t)>(st->moe_uniq_masks_va);
                                G_PTR(uint16_t) up = reinterpret_cast<G_PTR(uint16_t)>(st->moe_uniq_pairs_va) +
                                    u * HIX2_QWEN4_VERIFY_MAX_M;
                                ue[u] = sort_eids[u];
                                um[u] = sort_masks[u];
                                #pragma unroll
                                for (uint32_t tk = 0u; tk < HIX2_QWEN4_VERIFY_MAX_M; ++tk) {
                                    up[tk] = sort_pairs[u * HIX2_QWEN4_VERIFY_MAX_M + tk];
                                }
                            }
                        }
                        mega_grid_sync<true, true, false, true, IS_TP>(state_va, &s_loop.step_gen);
                        if (tid < pairs) {
                            s_loop.router_ids[tid] = reinterpret_cast<G_CPTR(uint32_t)>(st->router_ids_va)[tid];
                            s_loop.router_wts[tid] = reinterpret_cast<G_CPTR(float)>(st->router_wts_va)[tid];
                        }
                        __syncthreads();
#endif
                    }
                }

                // Phase M1b: pair-quant w13
                const bool is_moe_ep = IS_V6 && IS_TP &&
                    ((uniform_u32(st->is_v6) & HIX2_QWEN4_MEGA_MOE_EP_BIT) != 0u);
                const uint32_t ep_w = is_moe_ep ? uniform_u32(st->tp_world) : 1u;
                const uint32_t ep_r = is_moe_ep ? uniform_u32(st->tp_rank) : 0u;
                const uint32_t u13 = uniform_u32(qdesc_work_groups<IS_V6>(lay->moe_w13_descs_va));
                const uint32_t u_sh = uniform_u32(qdesc_work_groups<IS_V6>(lay->moe_sh_gate_descs_va));
                const uint64_t sh_up_i8_va = sh_up_matched ? st->sh_x_i8_va : st->aux_x_i8_0_va;
                const uint64_t sh_up_sc_va = sh_up_matched ? st->sh_x_sc_va : st->aux_x_sc_0_va;
                if (pair_q) {
                    for (uint32_t pid = cta; pid < pairs; pid += mega_ctas) {
                        if (pid > cta) __syncthreads();
                        const uint32_t geid = s_loop.router_ids[pid] % n_exp;
                        if (is_moe_ep && ((geid % ep_w) != ep_r)) continue;
                        const uint32_t eid = is_moe_ep ? (geid / ep_w) : geid;
                        const uint32_t x_src_row = IsVerify ? (pid / top_k) : 0u;
                        const uint64_t de_va = qdesc_at<IS_V6>(lay->moe_w13_descs_va, eid);
                        qwen4_fwht_quant_row_offset<IS_V6>(
                            st->blk_in_va, H, x_src_row, pid,
                            qdesc_inv_col_scale_va<IS_V6>(de_va),
                            st->x_i8_va, st->x_sc_va, H,
                            qdesc_rot_in<IS_V6>(de_va), HIX2_ACT_SWIGLU_NONE,
                            qdesc_col_off<IS_V6>(de_va), qdesc_col_seed<IS_V6>(de_va),
                            smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                    }
                    mega_grid_sync<true, true, false, IsVerify, IS_TP>(state_va, &s_loop.step_gen);
                }
                hix2_qwen4_prof_mark<EnableProfile, StateT>(state_va, 11u, cta, tid);

                // Phase M2: w13 + sh_gate + sh_up GEMV/GEMM (skipped in SplitSlice attention mode)
                if constexpr (SplitSlice) {
                    if (tid == 0u) {
                        s_loop.phase = 11u;
                        s_loop.run_gem = 0u;
                    }
                } else {
                    const uint32_t sh_blocks = uniform_u32(2u * u_sh);
                    if constexpr (IS_V6 || IsVerify) {
                        uint32_t tot_m2 = 0u;
                        uint32_t first_part = 0u;
                        uint32_t n_uniq = 0u;
                        if constexpr (!IsVerify) {
                            const uint32_t n_act = is_moe_ep ? uniform_u32(s_loop.ep_cnt) : top_k;
                            first_part = uniform_u32(n_act * u13);
                            tot_m2 = uniform_u32(first_part + sh_blocks);
                        } else {
                            n_uniq = uniform_u32(reinterpret_cast<G_CPTR(uint32_t)>(st->moe_uniq_cnt_va)[0]);
                            first_part = sh_blocks;
                            tot_m2 = uniform_u32(n_uniq * u13 + sh_blocks);
                        }
                        if (tid == 0u) {
                            uint32_t ns_flags = 0u;
                            if constexpr (IS_V6) {
                                bool routed_all_ns = true;
                                bool routed_any_ns = false;
                                auto acc_r_ns = [&](uint64_t dva) {
                                    const bool ns = qdesc_v6_is_non_soa(dva);
                                    routed_all_ns = routed_all_ns && ns;
                                    routed_any_ns = routed_any_ns || ns;
                                };
                                if constexpr (!IsVerify) {
                                    const uint32_t n_act = is_moe_ep ? s_loop.ep_cnt : top_k;
                                    for (uint32_t p = 0u; p < n_act; ++p) {
                                        const uint32_t pid = is_moe_ep ? static_cast<uint32_t>(s_loop.ep_pids[p]) : p;
                                        const uint32_t geid = s_loop.router_ids[pid] % n_exp;
                                        const uint32_t eid = is_moe_ep ? (geid / ep_w) : geid;
                                        acc_r_ns(qdesc_at<true>(lay->moe_w13_descs_va, eid));
                                    }
                                } else {
                                    G_CPTR(uint32_t) ueids = reinterpret_cast<G_CPTR(uint32_t)>(st->moe_uniq_eids_va);
                                    for (uint32_t u = 0u; u < n_uniq; ++u) {
                                        acc_r_ns(qdesc_at<true>(lay->moe_w13_descs_va, ueids[u]));
                                    }
                                }
                                const bool sh_p8 = qdesc_v6_is_plain8_soa(lay->moe_sh_gate_descs_va) &&
                                    qdesc_v6_is_plain8_soa(lay->moe_sh_up_descs_va);
                                if constexpr (IsVerify) {
                                    if (sh_p8 && routed_all_ns) {
                                        ns_flags |= 128u;
                                    }
                                }
                                if ((ns_flags & 128u) == 0u) {
                                    const bool sh_g_ns = qdesc_v6_is_non_soa(lay->moe_sh_gate_descs_va);
                                    const bool sh_u_ns = qdesc_v6_is_non_soa(lay->moe_sh_up_descs_va);
                                    if (routed_all_ns && sh_g_ns && sh_u_ns) ns_flags |= 16u;
                                    if (routed_any_ns || sh_g_ns || sh_u_ns) ns_flags |= 32u;
                                }
                            }
                            s_loop.v6.site = 3u;
                            s_loop.v6.tot = tot_m2;
                            s_loop.v6.u0 = u13;
                            s_loop.v6.u1 = u_sh;
                            s_loop.v6.u2 = inter;
                            s_loop.v6.u3 = sh_inter;
                            s_loop.v6.u4 = n_exp;
                            s_loop.v6.u5 = first_part;
                            s_loop.v6.va0 = sh_up_i8_va;
                            s_loop.v6.va1 = sh_up_sc_va;
                            s_loop.v6.va2 = st->sh_gu_va + static_cast<uint64_t>(sh_inter) * 2ull;
                            s_loop.v6.flags = (pair_q ? 4u : 0u) | ns_flags;
                            s_loop.phase = 7u;
                            s_loop.run_gem = 1u;
                        }
                    } else {
                        const uint32_t tot_r13 = uniform_u32(top_k * u13);
                        const uint32_t tot_m2 = uniform_u32(tot_r13 + sh_blocks);
                        const uint64_t sh_up_out_va = st->sh_gu_va + static_cast<uint64_t>(sh_inter) * 2ull;
                        auto resolve_m2 = [&](uint32_t gi, uint64_t& x_i8_va, uint64_t& x_sc_va, uint64_t& desc_va,
                                              uint64_t& out_va, uint32_t& g, uint32_t& m_base, uint64_t& out_off) {
                            if (gi < tot_r13) {
                                const uint32_t pid = gi / u13;
                                g = gi - pid * u13;
                                const uint32_t eid = s_loop.router_ids[pid] % n_exp;
                                m_base = pair_q ? pid : 0u;
                                x_i8_va = st->x_i8_va; x_sc_va = st->x_sc_va;
                                desc_va = qdesc_at<false>(lay->moe_w13_descs_va, eid);
                                out_va = st->gu_va;
                                out_off = static_cast<uint64_t>(pid) * (2u * inter);
                            } else {
                                const uint32_t sgi = gi - tot_r13;
                                if (sgi < u_sh) {
                                    x_i8_va = st->sh_x_i8_va; x_sc_va = st->sh_x_sc_va;
                                    desc_va = lay->moe_sh_gate_descs_va; out_va = st->sh_gu_va;
                                    g = sgi;
                                } else {
                                    x_i8_va = sh_up_i8_va; x_sc_va = sh_up_sc_va;
                                    desc_va = lay->moe_sh_up_descs_va; out_va = sh_up_out_va;
                                    g = sgi - u_sh;
                                }
                                m_base = 0u; out_off = 0ull;
                            }
                        };
                        if (tot_m2 <= mega_ctas) {
                            qwen4_v5_gemv_sk_dispatch<4u>(tot_m2, cta, mega_ctas, tid, smem.sk.s_red.sk_i, resolve_m2);
                        } else {
                            qwen4_v5_gemv_sk_dispatch<2u>(tot_m2, cta, mega_ctas, tid, smem.sk.s_red.sk_i, resolve_m2);
                        }
                        mega_grid_sync<true, false, false, false, IS_TP>(state_va, &s_loop.step_gen);
                        if (tid == 0u) {
                            s_loop.phase = 7u;
                            s_loop.run_gem = 0u;
                        }
                    }
                }
            }
                break;
            } // end case 6 (M1..M2)
            case 7u: {
                if constexpr (!SplitSlice) {
                Q4_PHASE_WAVES;
                Q4_PHASE_LAYER_VARS;
                G_CPTR(StateT) st = st_l;
                const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
                const uint32_t H = uniform_u32(st->hidden_size);
                const uint32_t top_k = uniform_u32(st->top_k);
                const uint32_t n_exp = uniform_u32(st->n_routed_experts);
                const uint32_t inter = uniform_u32(qdesc_r_total<IS_V6>(lay->moe_w13_descs_va) >> 1);
                const uint32_t sh_inter = uniform_u32(qdesc_r_total<IS_V6>(lay->moe_sh_gate_descs_va));
                const uint32_t pairs = uniform_u32(IsVerify ? (m_tokens * top_k) : top_k);
                const bool is_moe_ep = IS_V6 && IS_TP &&
                    ((uniform_u32(st->is_v6) & HIX2_QWEN4_MEGA_MOE_EP_BIT) != 0u);
                const uint32_t ep_w = is_moe_ep ? uniform_u32(st->tp_world) : 1u;
                const uint32_t ep_r = is_moe_ep ? uniform_u32(st->tp_rank) : 0u;
                hix2_qwen4_prof_mark<EnableProfile, StateT>(state_va, 12u, cta, tid);

                // Phase M3: optional unrot for w13 / sh_gate / sh_up (fused into M4 on verify when rot==128)
                bool m3_ran = false;
                const bool rw13 = (qdesc_rot_out<IS_V6>(lay->moe_w13_descs_va) > 1u);
                const bool rshg = (qdesc_rot_out<IS_V6>(lay->moe_sh_gate_descs_va) > 1u);
                const bool rshu = (qdesc_rot_out<IS_V6>(lay->moe_sh_up_descs_va) > 1u);
#ifdef HIX2_QWEN4_SHARED_INCLUDE
                const bool rot_ok =
                    (!rw13 || qdesc_rot_out<IS_V6>(lay->moe_w13_descs_va) == 128u) &&
                    (!rshg || qdesc_rot_out<IS_V6>(lay->moe_sh_gate_descs_va) == 128u) &&
                    (!rshu || qdesc_rot_out<IS_V6>(lay->moe_sh_up_descs_va) == 128u);
                const bool fuse_m3_m4 = IS_V6 && rot_ok && (inter <= 4096u) && (sh_inter <= 4096u) &&
                    (qdesc_rot_in<IS_V6>(lay->moe_w2_descs_va) == 128u) &&
                    (qdesc_rot_in<IS_V6>(lay->moe_sh_down_descs_va) == 128u);
#else
                const bool fuse_m3_m4 = false;
#endif
                {
                    if ((rw13 || rshg || rshu) && !fuse_m3_m4) {
                        m3_ran = true;
                        if (rw13) {
                            const uint32_t tiles_p = (2u * inter) >> 7;
                            const uint32_t tot_t = pairs * tiles_p;
                            for (uint32_t wt = global_wave; wt < tot_t; wt += total_waves) {
                                const uint32_t p = wt / tiles_p;
                                const uint32_t t = wt - p * tiles_p;
                                const uint32_t tile_col = t * 128u + lane * 4u;
                                const uint32_t geid = s_loop.router_ids[p] % n_exp;
                                if (is_moe_ep && ((geid % ep_w) != ep_r)) continue;
                                const uint32_t eid = is_moe_ep ? (geid / ep_w) : geid;
                                const uint64_t de_va = qdesc_at<IS_V6>(lay->moe_w13_descs_va, eid);
                                const uint32_t r_seed = qdesc_row_seed<IS_V6>(de_va);
                                const uint32_t base_off = IS_TP
                                    ? ((tile_col >= inter) ? (st->global_intermediate_size + lay->moe_w13_part_off - inter) : lay->moe_w13_part_off)
                                    : qdesc_row_off<IS_V6>(de_va);
                                G_CPTR(float) prs = qdesc_needs_post_rs<IS_V6>(de_va)
                                    ? reinterpret_cast<G_CPTR(float)>(qdesc_row_scale_va<IS_V6>(de_va))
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
                                    if (prs != nullptr) {
                                        u = hix2_round_f16_f(u) * prs[tile_col + static_cast<uint32_t>(i)];
                                    }
                                    a[i] = u;
                                }
                                *reinterpret_cast<G_PTR(uint2)>(reinterpret_cast<G_PTR(uint16_t)>(st->gu_va) + off) =
                                    make_uint2(hix2_pack_h2_bits(a[0], a[1]), hix2_pack_h2_bits(a[2], a[3]));
                            }
                        }
                        if (rshg) {
                            qwen4_unrot128_rows(
                                st->sh_gu_va, m_tokens, sh_inter, 2u * sh_inter,
                                qdesc_row_off<IS_V6>(lay->moe_sh_gate_descs_va),
                                qdesc_row_seed<IS_V6>(lay->moe_sh_gate_descs_va),
                                qdesc_needs_post_rs<IS_V6>(lay->moe_sh_gate_descs_va) ? qdesc_row_scale_va<IS_V6>(lay->moe_sh_gate_descs_va) : 0ull,
                                0u, false, global_wave, total_waves, lane);
                        }
                        if (rshu) {
                            qwen4_unrot128_rows(
                                st->sh_gu_va + static_cast<uint64_t>(sh_inter) * 2ull, m_tokens, sh_inter, 2u * sh_inter,
                                qdesc_row_off<IS_V6>(lay->moe_sh_up_descs_va),
                                qdesc_row_seed<IS_V6>(lay->moe_sh_up_descs_va),
                                qdesc_needs_post_rs<IS_V6>(lay->moe_sh_up_descs_va) ? qdesc_row_scale_va<IS_V6>(lay->moe_sh_up_descs_va) : 0ull,
                                0u, false, global_wave, total_waves, lane);
                        }
                        mega_grid_sync<true, false, false, IsVerify, IS_TP>(state_va, &s_loop.step_gen);
                    }
                }

                // Phase M4+M5: fused SwiGLU + FWHT-128 + INT8 quant -> w2 + sh_down GEMV/GEMM
                {
                    const uint32_t tid = phase_u32(static_cast<uint32_t>(threadIdx.x));
                    const uint32_t lane = tid & 31u;
                    bool ran_fused = false;
                    if constexpr (!IsVerify && !IS_V6) {
                        const uint32_t gr2 = uniform_u32((H + 63u) >> 6);
                        const uint32_t tot_r2 = uniform_u32(top_k * gr2);
                        const uint32_t w2_ctas = uniform_u32(tot_r2 >> 2);
                        const uint32_t sh_ctas_sk2 = uniform_u32(gr2 >> 1);
                        const uint32_t sh_ctas_sk1 = uniform_u32(gr2 >> 2);
                        const bool has_sh_sk2 = (mega_ctas >= w2_ctas + sh_ctas_sk2);
                        const uint32_t sh_ctas = has_sh_sk2 ? sh_ctas_sk2 : sh_ctas_sk1;
                        const uint32_t sh_sk = has_sh_sk2 ? 2u : 1u;
                        G_CPTR(Hix2Hi2V5Desc) w2_descs = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->moe_w2_descs_va);
                        G_CPTR(Hix2Hi2V5Desc) dshd = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->moe_sh_down_descs_va);
                        bool fuse_ok = (top_k <= 16u) &&
                                       (inter >= 128u) && (inter <= 1024u) && ((inter & 127u) == 0u) &&
                                       (sh_inter >= 128u) && (sh_inter <= 1024u) && ((sh_inter & 127u) == 0u) &&
                                       ((gr2 & 3u) == 0u) && ((tot_r2 & 3u) == 0u) &&
                                       (mega_ctas >= w2_ctas + sh_ctas_sk1) &&
                                       ((st->gu_va & 7ull) == 0ull) && ((st->sh_gu_va & 7ull) == 0ull) &&
                                       (dshd->rot_in == 128u) && (dshd->k_cols == sh_inter);
                        uint32_t bad_w2 = 0u;
                        if (fuse_ok && lane < top_k) {
                            const uint32_t eid = s_loop.router_ids[lane] % n_exp;
                            if (w2_descs[eid].rot_in != 128u || w2_descs[eid].k_cols != inter) {
                                bad_w2 = 1u;
                            }
                        }
                        const bool all_w2_ok = (static_cast<uint32_t>(__ballot(bad_w2 != 0u)) == 0u);
                        if (uniform_u32((fuse_ok && all_w2_ok) ? 1u : 0u) != 0u) {
                            ran_fused = true;
                            if constexpr (EnableProfile) {
                                if (m3_ran) hix2_qwen4_prof_mark<EnableProfile, StateT>(state_va, 13u, cta, tid);
                            }
                            if (cta < w2_ctas + sh_ctas) {
                                const bool is_w2 = (cta < w2_ctas);
                                uint64_t x_va = st->sh_gu_va;
                                uint32_t x_row = 0u;
                                uint64_t desc_va = lay->moe_sh_down_descs_va;
                                uint64_t out_va = st->sh_out_va;
                                uint64_t out_off = 0ull;
                                uint32_t g = 0u;
                                uint32_t sk = 0u;
                                uint32_t n_splits = 1u;
                                const uint32_t sub_tid = tid & 63u;
                                if (is_w2) {
                                    const uint32_t gi = cta * 4u + (tid >> 6);
                                    const uint32_t pid = (cta * 4u) / gr2;
                                    const uint32_t eid = s_loop.router_ids[pid] % n_exp;
                                    x_va = st->gu_va;
                                    x_row = pid;
                                    desc_va = reinterpret_cast<uint64_t>(&w2_descs[eid]);
                                    out_va = st->r_out_va;
                                    out_off = static_cast<uint64_t>(pid) * H;
                                    g = gi - pid * gr2;
                                } else if (sh_sk == 2u) {
                                    const uint32_t sh_cta = cta - w2_ctas;
                                    g = sh_cta * 2u + (tid >> 7);
                                    sk = (tid >> 6) & 1u;
                                    n_splits = 2u;
                                } else {
                                    const uint32_t sh_cta = cta - w2_ctas;
                                    g = sh_cta * 4u + (tid >> 6);
                                }
                                const float local_x_sc = qwen4_swiglu_fwht_quant_to_lds(
                                    x_va, x_row, desc_va, smem.m5_lds.lds_tiles, smem.m5_lds.s_am, smem.m5_lds.s_xi8);
                                G_CPTR(Hix2Hi2V5Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va);
                                const uint32_t row = g * 64u + sub_tid;
                                const bool valid = (g < gr2) && (row < desc->r_total);
                                int32_t acc = 0;
                                if (valid) {
                                    acc = qwen4_v5_dot_block64_range<true>(desc, g, smem.m5_lds.s_xi8, sub_tid, sk, n_splits);
                                }
                                if (n_splits == 2u) {
                                    smem.m5_lds.s_red[tid] = acc;
                                    __syncthreads();
                                    if (sk == 0u && valid) {
                                        acc = smem.m5_lds.s_red[tid] + smem.m5_lds.s_red[tid + 64u];
                                        const float rs = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va)[row];
                                        reinterpret_cast<G_PTR(uint16_t)>(out_va)[out_off + row] =
                                            hix2_v5_scale_to_f16(acc, rs, local_x_sc);
                                    }
                                } else if (valid) {
                                    const float rs = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va)[row];
                                    reinterpret_cast<G_PTR(uint16_t)>(out_va)[out_off + row] =
                                        hix2_v5_scale_to_f16(acc, rs, local_x_sc);
                                }
                            }
                            mega_grid_sync<true, false, false, false, IS_TP>(state_va, &s_loop.step_gen);
                            hix2_qwen4_prof_mark<EnableProfile, StateT>(state_va, 14u, cta, tid);
                            if (tid == 0u) {
                                s_loop.phase = 8u;
                                s_loop.run_gem = 0u;
                            }
                        }
                    }

                    if (!ran_fused) {
                        const uint32_t tot_m4 = pairs + m_tokens;
                        for (uint32_t tk = cta; tk < tot_m4; tk += mega_ctas) {
                            bool do_row = true;
                            uint64_t row_in_va = 0ull;
                            uint32_t row_in_stride = 0u;
                            uint32_t row_idx = 0u;
                            bool g_rot = false;
                            uint32_t g_roff = 0u;
                            uint32_t g_rseed = 0u;
                            uint64_t g_prs_va = 0ull;
                            bool u_rot = false;
                            uint32_t u_roff = 0u;
                            uint32_t u_rseed = 0u;
                            uint64_t u_prs_va = 0ull;
                            uint64_t de_va = 0ull;
                            uint64_t out_i8_va = 0ull;
                            uint64_t out_sc_va = 0ull;
                            uint32_t row_k = 0u;
                            if (tk < pairs) {
                                const uint32_t geid = s_loop.router_ids[tk] % n_exp;
                                if (!is_moe_ep || ((geid % ep_w) == ep_r)) {
                                    const uint32_t eid = is_moe_ep ? (geid / ep_w) : geid;
                                    de_va = qdesc_at<IS_V6>(lay->moe_w2_descs_va, eid);
                                    row_in_va = st->gu_va;
                                    row_in_stride = 2u * inter;
                                    row_idx = tk;
                                    out_i8_va = st->x_i8_va;
                                    out_sc_va = st->x_sc_va;
                                    row_k = inter;
                                    if (fuse_m3_m4 && rw13) {
                                        const uint64_t de13_va = qdesc_at<IS_V6>(lay->moe_w13_descs_va, eid);
                                        const uint32_t r_seed = qdesc_row_seed<IS_V6>(de13_va);
                                        const uint64_t prs_13 = qdesc_needs_post_rs<IS_V6>(de13_va) ? qdesc_row_scale_va<IS_V6>(de13_va) : 0ull;
                                        g_rot = true;
                                        u_rot = true;
                                        g_roff = IS_TP ? lay->moe_w13_part_off : qdesc_row_off<IS_V6>(de13_va);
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
                                    g_roff = rshg ? qdesc_row_off<IS_V6>(lay->moe_sh_gate_descs_va) : 0u;
                                    g_rseed = rshg ? qdesc_row_seed<IS_V6>(lay->moe_sh_gate_descs_va) : 0u;
                                    g_prs_va = (rshg && qdesc_needs_post_rs<IS_V6>(lay->moe_sh_gate_descs_va))
                                        ? qdesc_row_scale_va<IS_V6>(lay->moe_sh_gate_descs_va) : 0ull;
                                    u_roff = rshu ? qdesc_row_off<IS_V6>(lay->moe_sh_up_descs_va) : 0u;
                                    u_rseed = rshu ? qdesc_row_seed<IS_V6>(lay->moe_sh_up_descs_va) : 0u;
                                    u_prs_va = (rshu && qdesc_needs_post_rs<IS_V6>(lay->moe_sh_up_descs_va))
                                        ? qdesc_row_scale_va<IS_V6>(lay->moe_sh_up_descs_va) : 0ull;
                                }
                            }
                            if (do_row) {
#ifdef HIX2_QWEN4_SHARED_INCLUDE
                                if (fuse_m3_m4) {
                                    qwen4_verify_moe_fused_m3_m4_row<IS_V6, IS_TP>(
                                        row_in_va, row_in_stride, row_idx,
                                        g_rot, g_roff, g_rseed, g_prs_va,
                                        u_rot, u_roff, u_rseed, u_prs_va,
                                        qdesc_inv_col_scale_va<IS_V6>(de_va),
                                        out_i8_va, out_sc_va, row_idx, row_k,
                                        qdesc_col_off<IS_V6>(de_va), qdesc_col_seed<IS_V6>(de_va),
                                        smem.fwht.lds_tiles, smem.fwht.s_am);
                                } else
#endif
                                {
                                    (void)g_rot; (void)g_roff; (void)g_rseed; (void)g_prs_va;
                                    (void)u_rot; (void)u_roff; (void)u_rseed; (void)u_prs_va;
                                    qwen4_fwht_quant_row_offset<IS_V6>(
                                        row_in_va, row_in_stride, row_idx, row_idx,
                                        qdesc_inv_col_scale_va<IS_V6>(de_va),
                                        out_i8_va, out_sc_va, row_k,
                                        qdesc_rot_in<IS_V6>(de_va), HIX2_ACT_SWIGLU_PLAIN,
                                        qdesc_col_off<IS_V6>(de_va), qdesc_col_seed<IS_V6>(de_va),
                                        smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                                }
                            }
                            if (tk + mega_ctas < tot_m4) __syncthreads();
                        }
                        mega_grid_sync<true, true, false, IsVerify, IS_TP>(state_va, &s_loop.step_gen);
                        hix2_qwen4_prof_mark<EnableProfile, StateT>(state_va, 13u, cta, tid);

                        const uint32_t u2 = uniform_u32(qdesc_work_groups<IS_V6>(lay->moe_w2_descs_va));
                        if constexpr (IS_V6 || IsVerify) {
                            uint32_t tot_m5 = 0u;
                            uint32_t tot_r2 = 0u;
                            uint32_t n_uniq = 0u;
                            if constexpr (!IsVerify) {
                                const uint32_t n_act = is_moe_ep ? uniform_u32(s_loop.ep_cnt) : top_k;
                                tot_r2 = uniform_u32(n_act * u2);
                                tot_m5 = uniform_u32(tot_r2 + u2);
                            } else {
                                n_uniq = uniform_u32(reinterpret_cast<G_CPTR(uint32_t)>(st->moe_uniq_cnt_va)[0]);
                                tot_m5 = uniform_u32(n_uniq * u2 + u2);
                            }
                            if (tid == 0u) {
                                uint32_t ns_flags = 0u;
                                if constexpr (IS_V6) {
                                    bool routed_all_ns = true;
                                    bool routed_any_ns = false;
                                    auto acc_r_ns = [&](uint64_t dva) {
                                        const bool ns = qdesc_v6_is_non_soa(dva);
                                        routed_all_ns = routed_all_ns && ns;
                                        routed_any_ns = routed_any_ns || ns;
                                    };
                                    if constexpr (!IsVerify) {
                                        const uint32_t n_act = is_moe_ep ? s_loop.ep_cnt : top_k;
                                        for (uint32_t p = 0u; p < n_act; ++p) {
                                            const uint32_t pid = is_moe_ep ? static_cast<uint32_t>(s_loop.ep_pids[p]) : p;
                                            const uint32_t geid = s_loop.router_ids[pid] % n_exp;
                                            const uint32_t eid = is_moe_ep ? (geid / ep_w) : geid;
                                            acc_r_ns(qdesc_at<true>(lay->moe_w2_descs_va, eid));
                                        }
                                    } else {
                                        G_CPTR(uint32_t) ueids = reinterpret_cast<G_CPTR(uint32_t)>(st->moe_uniq_eids_va);
                                        for (uint32_t u = 0u; u < n_uniq; ++u) {
                                            acc_r_ns(qdesc_at<true>(lay->moe_w2_descs_va, ueids[u]));
                                        }
                                    }
                                    const bool sh_p8 = qdesc_v6_is_plain8_soa(lay->moe_sh_down_descs_va);
                                    if constexpr (IsVerify) {
                                        if (sh_p8 && routed_all_ns) {
                                            ns_flags |= 128u;
                                        }
                                    }
                                    if ((ns_flags & 128u) == 0u) {
                                        const bool sh_ns = qdesc_v6_is_non_soa(lay->moe_sh_down_descs_va);
                                        if (routed_all_ns && sh_ns) ns_flags |= 16u;
                                        if (routed_any_ns || sh_ns) ns_flags |= 32u;
                                    }
                                }
                                s_loop.v6.site = 4u;
                                s_loop.v6.tot = tot_m5;
                                s_loop.v6.u0 = u2;
                                s_loop.v6.u1 = H;
                                s_loop.v6.u2 = n_exp;
                                s_loop.v6.u3 = tot_r2;
                                s_loop.v6.flags = ns_flags;
                                s_loop.phase = 8u;
                                s_loop.run_gem = 1u;
                            }
                        } else {
                            const uint32_t tot_r2 = uniform_u32(top_k * u2);
                            const uint32_t tot_m5 = uniform_u32(tot_r2 + u2);
                            auto resolve_m5 = [&](uint32_t gi, uint64_t& x_i8_va, uint64_t& x_sc_va, uint64_t& desc_va,
                                                  uint64_t& out_va, uint32_t& g, uint32_t& m_base, uint64_t& out_off) {
                                if (gi < tot_r2) {
                                    const uint32_t pid = gi / u2;
                                    g = gi - pid * u2;
                                    const uint32_t eid = s_loop.router_ids[pid] % n_exp;
                                    x_i8_va = st->x_i8_va; x_sc_va = st->x_sc_va;
                                    desc_va = qdesc_at<false>(lay->moe_w2_descs_va, eid);
                                    out_va = st->r_out_va; m_base = pid;
                                    out_off = static_cast<uint64_t>(pid) * H;
                                } else {
                                    x_i8_va = st->sh_x_i8_va; x_sc_va = st->sh_x_sc_va;
                                    desc_va = lay->moe_sh_down_descs_va; out_va = st->sh_out_va;
                                    g = gi - tot_r2; m_base = 0u; out_off = 0ull;
                                }
                            };
                            if (mega_ctas > 72u) {
                                qwen4_v5_gemv_sk_dispatch<4u>(tot_m5, cta, mega_ctas, tid, smem.sk.s_red.sk_i, resolve_m5);
                            } else {
                                qwen4_v5_gemv_sk_dispatch<1u>(tot_m5, cta, mega_ctas, tid, smem.sk.s_red.sk_i, resolve_m5);
                            }
                            mega_grid_sync<true, false, false, false, IS_TP>(state_va, &s_loop.step_gen);
                            hix2_qwen4_prof_mark<EnableProfile, StateT>(state_va, 14u, cta, tid);
                            if (tid == 0u) {
                                s_loop.phase = 8u;
                                s_loop.run_gem = 0u;
                            }
                        }
                    }
                }
                }
                break;
            } // end case 7 (M3..M5)
            case 8u: {
            if constexpr (!SplitSlice) {
            {
                Q4_PHASE_WAVES;
                Q4_PHASE_LAYER_VARS;
                G_CPTR(StateT) st = st_l;
                const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
                const uint32_t H = uniform_u32(st->hidden_size);
                const uint32_t top_k = uniform_u32(st->top_k);
                const uint32_t n_exp = uniform_u32(st->n_routed_experts);
                const uint32_t HC = uniform_u32(st->hc_count);
                const uint32_t pairs = uniform_u32(IsVerify ? (m_tokens * top_k) : top_k);
                const bool is_moe_ep = IS_V6 && IS_TP &&
                    ((uniform_u32(st->is_v6) & HIX2_QWEN4_MEGA_MOE_EP_BIT) != 0u);
                const uint32_t ep_w = is_moe_ep ? uniform_u32(st->tp_world) : 1u;
                const uint32_t ep_r = is_moe_ep ? uniform_u32(st->tp_rank) : 0u;
                if constexpr (IS_V6 || IsVerify) {
                    hix2_qwen4_prof_mark<EnableProfile, StateT>(state_va, 14u, cta, tid);
                }

                // Phase M6: optional unrot for w2 / sh_down
                {
                    const bool rw2 = (qdesc_rot_out<IS_V6>(lay->moe_w2_descs_va) > 1u);
                    const bool rshd = (qdesc_rot_out<IS_V6>(lay->moe_sh_down_descs_va) > 1u);
                    if constexpr (IsVerify) {
                        if (is_moe_ep && (rw2 || IS_TP)) {
                            if (tid == 0u) {
                                uint32_t cnt = 0u;
                                for (uint32_t t = 0u; t < m_tokens; ++t) {
                                    uint32_t tcnt = 0u;
                                    for (uint32_t k = 0u; k < top_k; ++k) {
                                        const uint32_t p = t * top_k + k;
                                        if (((s_loop.router_ids[p] % n_exp) % ep_w) == ep_r) {
                                            smem.moe_comb.ep_pids[cnt++] = static_cast<uint8_t>(p);
                                            smem.moe_comb.tok_ep_k[t][tcnt++] = static_cast<uint8_t>(k);
                                        }
                                    }
                                    smem.moe_comb.tok_ep_cnt[t] = static_cast<uint8_t>(tcnt);
                                }
                                smem.moe_comb.ep_cnt = cnt;
                            }
                            __syncthreads();
                        }
                    }
                    if (rw2 || rshd) {
                        const uint32_t tiles_p = H >> 7;
                        const uint32_t n_act_p = rw2
                            ? (is_moe_ep
                                ? (IsVerify ? uniform_u32(smem.moe_comb.ep_cnt) : uniform_u32(s_loop.ep_cnt))
                                : pairs)
                            : 0u;
                        const uint32_t tot_rw2 = n_act_p * tiles_p;
                        const uint32_t tot_rshd = rshd ? (m_tokens * tiles_p) : 0u;
                        const uint32_t tot_u = tot_rw2 + tot_rshd;
                        for (uint32_t wt = global_wave; wt < tot_u; wt += total_waves) {
                            uint32_t t = 0u;
                            uint32_t row_idx = 0u;
                            uint64_t row_va = 0ull;
                            uint64_t de_va = 0ull;
                            if (wt < tot_rw2) {
                                const uint32_t idx = wt / tiles_p;
                                t = wt - idx * tiles_p;
                                const uint32_t p = is_moe_ep
                                    ? (IsVerify ? static_cast<uint32_t>(smem.moe_comb.ep_pids[idx])
                                                : static_cast<uint32_t>(s_loop.ep_pids[idx]))
                                    : idx;
                                const uint32_t geid = s_loop.router_ids[p] % n_exp;
                                const uint32_t eid = is_moe_ep ? (geid / ep_w) : geid;
                                de_va = qdesc_at<IS_V6>(lay->moe_w2_descs_va, eid);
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
                            const uint32_t r_off = qdesc_row_off<IS_V6>(de_va);
                            const uint32_t r_seed = qdesc_row_seed<IS_V6>(de_va);
                            G_CPTR(float) prs = qdesc_needs_post_rs<IS_V6>(de_va)
                                ? reinterpret_cast<G_CPTR(float)>(qdesc_row_scale_va<IS_V6>(de_va))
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
                                if (prs != nullptr) {
                                    u = hix2_round_f16_f(u) * prs[tile_col + static_cast<uint32_t>(i)];
                                }
                                a[i] = u;
                            }
                            *reinterpret_cast<G_PTR(uint2)>(reinterpret_cast<G_PTR(uint16_t)>(row_va) + off) =
                                make_uint2(hix2_pack_h2_bits(a[0], a[1]), hix2_pack_h2_bits(a[2], a[3]));
                        }
                        mega_grid_sync<true, false, false, IsVerify, IS_TP>(state_va, &s_loop.step_gen);
                    }
                }

                // Resolve next_norm_va so M7 can fuse the next non-PLE hc_norm / final_hc_norm
                uint64_t next_norm_va = 0ull;
                if (uniform_u32(l + 1u) < u_num_layers) {
                    G_CPTR(Hix2Qwen4MegaLayerDesc) next_lay = qwen4_layer_desc_ptr(st_l->layers_va, l + 1u);
                    if (uniform_u32(next_lay->has_ple) == 0u) {
                        next_norm_va = uniform_u64(next_lay->attn_hc_norm_va);
                    }
                } else {
                    next_norm_va = uniform_u64(st_l->final_hc_norm_va);
                }

                // Phase M7: moe_hc_combine (with optional TP P2P allreduce) fused with next non-PLE hc_norm / final_hc_norm
                {
                    const uint32_t tid = phase_u32(static_cast<uint32_t>(threadIdx.x));
                    const uint32_t wave = tid >> 5;
                    const uint32_t lane = tid & 31u;
                    const bool can_sg_v4 = ((H & 7u) == 0u) && (((st->blk_in_va | lay->moe_sh_gate_w_va) & 15ull) == 0ull);
                    G_CPTR(uint16_t) sg_w = reinterpret_cast<G_CPTR(uint16_t)>(lay->moe_sh_gate_w_va);
                    bool sg_fused = false;
                    if constexpr (IsVerify) {
                        if (can_sg_v4 && (m_tokens > 1u) && (m_tokens <= 6u)) {
                            sg_fused = true;
                            G_CPTR(uint4) w_u4 = reinterpret_cast<G_CPTR(uint4)>(sg_w);
                            G_CPTR(uint4) x_u4 = reinterpret_cast<G_CPTR(uint4)>(st->blk_in_va);
                            const uint32_t n_v4 = H >> 3;
                            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, d4 = 0.0f, d5 = 0.0f;
                            for (uint32_t p = tid; p < n_v4; p += 256u) {
                                const uint4 wv = hix2_load_u4_slc(&w_u4[p]);
                                auto acc_t = [&](uint32_t tok, float& acc) __attribute__((always_inline)) {
                                    const uint4 xv = x_u4[static_cast<uint64_t>(tok) * n_v4 + p];
                                    acc = hix2_dot2_u32(xv.x, wv.x, acc);
                                    acc = hix2_dot2_u32(xv.y, wv.y, acc);
                                    acc = hix2_dot2_u32(xv.z, wv.z, acc);
                                    acc = hix2_dot2_u32(xv.w, wv.w, acc);
                                };
                                acc_t(0u, d0);
                                acc_t(1u, d1);
                                if (m_tokens > 2u) acc_t(2u, d2);
                                if (m_tokens > 3u) acc_t(3u, d3);
                                if (m_tokens > 4u) acc_t(4u, d4);
                                if (m_tokens > 5u) acc_t(5u, d5);
                            }
                            d0 = hix2_wave_sum_f32(d0);
                            d1 = hix2_wave_sum_f32(d1);
                            if (m_tokens > 2u) d2 = hix2_wave_sum_f32(d2);
                            if (m_tokens > 3u) d3 = hix2_wave_sum_f32(d3);
                            if (m_tokens > 4u) d4 = hix2_wave_sum_f32(d4);
                            if (m_tokens > 5u) d5 = hix2_wave_sum_f32(d5);
                            if (lane == 0u) {
                                smem.moe_comb.lds_red[wave] = d0;
                                smem.moe_comb.lds_red[8u + wave] = d1;
                                if (m_tokens > 2u) smem.moe_comb.lds_red[16u + wave] = d2;
                                if (m_tokens > 3u) smem.moe_comb.lds_red[24u + wave] = d3;
                                if (m_tokens > 4u) smem.moe_comb.lds_red[32u + wave] = d4;
                                if (m_tokens > 5u) smem.moe_comb.lds_red[40u + wave] = d5;
                            }
                            __syncthreads();
                            if (tid < m_tokens) {
                                float sg_tot = 0.0f;
                                #pragma unroll
                                for (int w = 0; w < 8; ++w) {
                                    sg_tot += smem.moe_comb.lds_red[tid * 8u + static_cast<uint32_t>(w)];
                                }
                                smem.moe_comb.s_alpha[tid] = 1.0f / (1.0f + hw_exp2_f32(-sg_tot * HIX2_LOG2E));
                            }
                            __syncthreads();
                        }
                    }
                    if (!sg_fused) {
                    for (uint32_t t = 0u; t < m_tokens; ++t) {
                        G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(st->blk_in_va) + static_cast<uint64_t>(t) * H;
                        float sg_dot = 0.0f;
                        if (can_sg_v4) {
                            G_CPTR(uint4) x_u4 = reinterpret_cast<G_CPTR(uint4)>(x_row);
                            G_CPTR(uint4) w_u4 = reinterpret_cast<G_CPTR(uint4)>(sg_w);
                            const uint32_t n_v4 = H >> 3;
                            for (uint32_t p = tid; p < n_v4; p += 256u) {
                                const uint4 xv = x_u4[p];
                                const uint4 wv = w_u4[p];
                                sg_dot = hix2_dot2_u32(xv.x, wv.x, sg_dot);
                                sg_dot = hix2_dot2_u32(xv.y, wv.y, sg_dot);
                                sg_dot = hix2_dot2_u32(xv.z, wv.z, sg_dot);
                                sg_dot = hix2_dot2_u32(xv.w, wv.w, sg_dot);
                            }
                        } else {
                            for (uint32_t i = tid; i < H; i += 256u) {
                                sg_dot += hix2_h_bits2f(x_row[i]) * hix2_h_bits2f(sg_w[i]);
                            }
                        }
                        sg_dot = hix2_wave_sum_f32(sg_dot);
                        if (lane == 0u) smem.moe_comb.lds_red[wave] = sg_dot;
                        __syncthreads();
                        float sg_tot = 0.0f;
                        #pragma unroll
                        for (int w = 0; w < 8; ++w) sg_tot += smem.moe_comb.lds_red[w];
                        if (tid == 0u) {
                            smem.moe_comb.s_alpha[t] = 1.0f / (1.0f + hw_exp2_f32(-sg_tot * HIX2_LOG2E));
                        }
                        __syncthreads();
                    }
                    }

                    if constexpr (IS_TP) {
                        const uint32_t nh2 = H >> 1;
                        const uint32_t nu2 = H >> 2;
                        const bool can_comb_u2 = (top_k <= 16u) && ((H & 3u) == 0u) &&
                                                 (((st->sh_out_va | st->r_out_va | st->sub_out_va) & 7ull) == 0ull);
                        const bool can_comb_h2 = (top_k <= 16u) && ((H & 1u) == 0u) &&
                                                 (((st->sh_out_va | st->r_out_va | st->sub_out_va) & 3ull) == 0ull);
                        G_CPTR(uint16_t) routed = reinterpret_cast<G_CPTR(uint16_t)>(st->r_out_va);
                        G_CPTR(uint16_t) shared = reinterpret_cast<G_CPTR(uint16_t)>(st->sh_out_va);
                        G_PTR(uint16_t) sub = reinterpret_cast<G_PTR(uint16_t)>(st->sub_out_va);
                        if (can_comb_u2) {
                            const uint32_t tot_mu2 = uniform_u32(m_tokens * nu2);
                            for (uint32_t gv = cta * kMegaThreads + tid; gv < tot_mu2; gv += mega_ctas * kMegaThreads) {
                                const uint32_t t = gv / nu2;
                                const uint32_t iu2 = gv - t * nu2;
                                const float sg = smem.moe_comb.s_alpha[t];
                                G_CPTR(uint2) sh2 = reinterpret_cast<G_CPTR(uint2)>(shared + static_cast<uint64_t>(t) * H);
                                G_CPTR(uint2) rt2 = reinterpret_cast<G_CPTR(uint2)>(routed + static_cast<uint64_t>(t) * top_k * H);
                                const uint2 sv = sh2[iu2];
                                float a0, b0, a1, b1;
                                hix2_unpack_h2_word(sv.x, a0, b0);
                                hix2_unpack_h2_word(sv.y, a1, b1);
                                float acc0 = sg * a0, acc1 = sg * b0;
                                float acc2 = sg * a1, acc3 = sg * b1;
                                if (is_moe_ep) {
                                    const uint32_t loc_cnt = IsVerify
                                        ? static_cast<uint32_t>(smem.moe_comb.tok_ep_cnt[t])
                                        : uniform_u32(s_loop.ep_cnt);
                                    for (uint32_t j = 0u; j < loc_cnt; ++j) {
                                        const uint32_t k = IsVerify
                                            ? static_cast<uint32_t>(smem.moe_comb.tok_ep_k[t][j])
                                            : static_cast<uint32_t>(s_loop.ep_pids[j]);
                                        const float w = s_loop.router_wts[t * top_k + k];
                                        const uint2 rv = rt2[static_cast<uint64_t>(k) * nu2 + iu2];
                                        hix2_unpack_h2_word(rv.x, a0, b0);
                                        hix2_unpack_h2_word(rv.y, a1, b1);
                                        acc0 += w * a0; acc1 += w * b0;
                                        acc2 += w * a1; acc3 += w * b1;
                                    }
                                } else {
                                    for (uint32_t k = 0u; k < top_k; ++k) {
                                        const float w = s_loop.router_wts[t * top_k + k];
                                        const uint2 rv = rt2[static_cast<uint64_t>(k) * nu2 + iu2];
                                        hix2_unpack_h2_word(rv.x, a0, b0);
                                        hix2_unpack_h2_word(rv.y, a1, b1);
                                        acc0 += w * a0; acc1 += w * b0;
                                        acc2 += w * a1; acc3 += w * b1;
                                    }
                                }
                                reinterpret_cast<G_PTR(uint2)>(sub)[gv] = make_uint2(
                                    hix2_pack_h2_bits(acc0, acc1),
                                    hix2_pack_h2_bits(acc2, acc3));
                            }
                        } else if (can_comb_h2) {
                            const uint32_t tot_mh2 = uniform_u32(m_tokens * nh2);
                            for (uint32_t gv = cta * kMegaThreads + tid; gv < tot_mh2; gv += mega_ctas * kMegaThreads) {
                                const uint32_t t = gv / nh2;
                                const uint32_t ih2 = gv - t * nh2;
                                const float sg = smem.moe_comb.s_alpha[t];
                                G_CPTR(uint32_t) sh2 = reinterpret_cast<G_CPTR(uint32_t)>(shared + static_cast<uint64_t>(t) * H);
                                G_CPTR(uint32_t) rt2 = reinterpret_cast<G_CPTR(uint32_t)>(routed + static_cast<uint64_t>(t) * top_k * H);
                                float a, b;
                                hix2_unpack_h2_word(sh2[ih2], a, b);
                                float acc0 = sg * a;
                                float acc1 = sg * b;
                                if (is_moe_ep) {
                                    const uint32_t loc_cnt = IsVerify
                                        ? static_cast<uint32_t>(smem.moe_comb.tok_ep_cnt[t])
                                        : uniform_u32(s_loop.ep_cnt);
                                    for (uint32_t j = 0u; j < loc_cnt; ++j) {
                                        const uint32_t k = IsVerify
                                            ? static_cast<uint32_t>(smem.moe_comb.tok_ep_k[t][j])
                                            : static_cast<uint32_t>(s_loop.ep_pids[j]);
                                        const float w = s_loop.router_wts[t * top_k + k];
                                        hix2_unpack_h2_word(rt2[static_cast<uint64_t>(k) * nh2 + ih2], a, b);
                                        acc0 += w * a;
                                        acc1 += w * b;
                                    }
                                } else {
                                    for (uint32_t k = 0u; k < top_k; ++k) {
                                        const float w = s_loop.router_wts[t * top_k + k];
                                        hix2_unpack_h2_word(rt2[static_cast<uint64_t>(k) * nh2 + ih2], a, b);
                                        acc0 += w * a;
                                        acc1 += w * b;
                                    }
                                }
                                reinterpret_cast<G_PTR(uint32_t)>(sub)[gv] = hix2_pack_h2_bits(acc0, acc1);
                            }
                        } else {
                            const uint32_t tot_elem = uniform_u32(m_tokens * H);
                            for (uint32_t g = cta * kMegaThreads + tid; g < tot_elem; g += mega_ctas * kMegaThreads) {
                                const uint32_t t = g / H;
                                const uint32_t i = g - t * H;
                                const float sg = smem.moe_comb.s_alpha[t];
                                float acc = sg * hix2_h_bits2f(shared[static_cast<uint64_t>(t) * H + i]);
                                for (uint32_t k = 0u; k < top_k; ++k) {
                                    if (is_moe_ep && (((s_loop.router_ids[t * top_k + k] % n_exp) % ep_w) != ep_r)) continue;
                                    const float wk = s_loop.router_wts[t * top_k + k];
                                    acc += wk * hix2_h_bits2f(routed[(static_cast<uint64_t>(t) * top_k + k) * H + i]);
                                }
                                sub[g] = hix2_f2h_bits(acc);
                            }
                        }
                        mega_grid_sync<true, false, false, IsVerify, IS_TP>(state_va, &s_loop.step_gen);
                        (void)mega_p2p_allreduce_sub_out<IsVerify, true>(
                            state_va, &s_loop.step_gen, st->p2p_state_va, st->sub_out_va, m_tokens * H);
                        qwen4_hc_combine_norm_unified<IsVerify, IS_V6, IS_TP>(
                            state_va, &s_loop.step_gen, m_tokens, next_norm_va, 0ull, 1u, 0.0f);
                    } else {
                        const uint32_t tot_tc = uniform_u32(m_tokens * HC);
                        const uint32_t nv4 = H >> 3;
                        const bool can_m7_v4 = (H <= 4096u) && (top_k <= 16u) && ((H & 7u) == 0u) &&
                                               (((st->s_va | st->sh_out_va | st->r_out_va | st->s_hat_va) & 15ull) == 0ull) &&
                                               (next_norm_va == 0ull || (next_norm_va & 15ull) == 0ull);
                        G_CPTR(uint16_t) routed = reinterpret_cast<G_CPTR(uint16_t)>(st->r_out_va);
                        G_CPTR(uint16_t) shared = reinterpret_cast<G_CPTR(uint16_t)>(st->sh_out_va);
                        G_PTR(uint16_t) s_io = reinterpret_cast<G_PTR(uint16_t)>(st->s_va);
                        G_PTR(uint16_t) s_hat_base = reinterpret_cast<G_PTR(uint16_t)>(st->s_hat_va);
                        G_CPTR(uint16_t) nw_base = reinterpret_cast<G_CPTR(uint16_t)>(next_norm_va);
                        const float eps = st->rms_eps;
                        for (uint32_t tc = cta; tc < tot_tc; tc += mega_ctas) {
                            const uint32_t t = tc / HC;
                            const uint32_t c = tc - t * HC;
                            const float sg = smem.moe_comb.s_alpha[t];
                            const float inj_v = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(st->hc_inj_va)[static_cast<uint64_t>(t) * HC + c]) * st->inv_hc;
                            const float alpha = 2.0f / (1.0f + hw_exp2_f32(-inj_v * HIX2_LOG2E));
                            const uint64_t s_off = (static_cast<uint64_t>(t) * HC + c) * H;
                            const uint64_t n_off = static_cast<uint64_t>(c) * H;
                            G_PTR(uint16_t) sc = s_io + s_off;
                            if (can_m7_v4) {
                                float sq = 0.0f;
                                G_CPTR(uint4) sh4 = reinterpret_cast<G_CPTR(uint4)>(shared + static_cast<uint64_t>(t) * H);
                                G_CPTR(uint4) rt4 = reinterpret_cast<G_CPTR(uint4)>(routed + static_cast<uint64_t>(t) * top_k * H);
                                G_PTR(uint4) sc4_p = reinterpret_cast<G_PTR(uint4)>(sc);
                                for (uint32_t p = tid; p < nv4; p += 256u) {
                                    float acc[8];
                                    const uint4 sv = sh4[p];
                                    const uint32_t sw[4] = { sv.x, sv.y, sv.z, sv.w };
                                    #pragma unroll
                                    for (int j = 0; j < 4; ++j) {
                                        float a, b;
                                        hix2_unpack_h2_word(sw[j], a, b);
                                        acc[2 * j] = sg * a;
                                        acc[2 * j + 1] = sg * b;
                                    }
                                    for (uint32_t k = 0u; k < top_k; ++k) {
                                        const float w = s_loop.router_wts[t * top_k + k];
                                        const uint4 rv = rt4[static_cast<uint64_t>(k) * nv4 + p];
                                        float a, b;
                                        hix2_unpack_h2_word(rv.x, a, b); acc[0] += w * a; acc[1] += w * b;
                                        hix2_unpack_h2_word(rv.y, a, b); acc[2] += w * a; acc[3] += w * b;
                                        hix2_unpack_h2_word(rv.z, a, b); acc[4] += w * a; acc[5] += w * b;
                                        hix2_unpack_h2_word(rv.w, a, b); acc[6] += w * a; acc[7] += w * b;
                                    }
                                    const uint4 sc4 = sc4_p[p];
                                    const uint32_t scw[4] = { sc4.x, sc4.y, sc4.z, sc4.w };
                                    uint32_t out_vbw[4];
                                    #pragma unroll
                                    for (int j = 0; j < 4; ++j) {
                                        float c0, c1;
                                        hix2_unpack_h2_word(scw[j], c0, c1);
                                        const float sub0 = hix2_round_f16_f(acc[2 * j]);
                                        const float sub1 = hix2_round_f16_f(acc[2 * j + 1]);
                                        const uint32_t pw = hix2_pack_h2_bits(c0 + alpha * sub0, c1 + alpha * sub1);
                                        out_vbw[j] = pw;
                                        if (next_norm_va != 0ull) {
                                            float f0, f1;
                                            hix2_unpack_h2_word(pw, f0, f1);
                                            sq += f0 * f0 + f1 * f1;
                                        }
                                    }
                                    sc4_p[p] = make_uint4(out_vbw[0], out_vbw[1], out_vbw[2], out_vbw[3]);
                                }
                                if (next_norm_va != 0ull) {
                                    const float sq_w = hix2_wave_sum_f32(sq);
                                    if (lane == 0u) smem.moe_comb.lds_red[wave] = sq_w;
                                    __syncthreads();
                                    float sq_tot = 0.0f;
                                    #pragma unroll
                                    for (int w = 0; w < 8; ++w) sq_tot += smem.moe_comb.lds_red[w];
                                    const float inv_rms = rsqrtf(sq_tot / static_cast<float>(H) + eps);
                                    G_CPTR(uint4) nw4_p = reinterpret_cast<G_CPTR(uint4)>(nw_base + n_off);
                                    G_PTR(uint4) hat4_p = reinterpret_cast<G_PTR(uint4)>(s_hat_base + s_off);
                                    for (uint32_t p = tid; p < nv4; p += 256u) {
                                        const uint4 vbw4 = sc4_p[p];
                                        const uint4 nw4 = nw4_p[p];
                                        auto pack_norm = [&](uint32_t vw, uint32_t nw_w) __attribute__((always_inline)) -> uint32_t {
                                            float f0, f1, w0, w1;
                                            hix2_unpack_h2_word(vw, f0, f1);
                                            hix2_unpack_h2_word(nw_w, w0, w1);
                                            return hix2_pack_h2_bits((f0 * inv_rms) * (1.0f + w0), (f1 * inv_rms) * (1.0f + w1));
                                        };
                                        hat4_p[p] = make_uint4(
                                            pack_norm(vbw4.x, nw4.x),
                                            pack_norm(vbw4.y, nw4.y),
                                            pack_norm(vbw4.z, nw4.z),
                                            pack_norm(vbw4.w, nw4.w));
                                    }
                                    if (tc + mega_ctas < tot_tc) __syncthreads();
                                }
                            } else {
                                float sq = 0.0f;
                                for (uint32_t i = tid; i < H; i += 256u) {
                                    float acc = sg * hix2_h_bits2f(shared[static_cast<uint64_t>(t) * H + i]);
                                    for (uint32_t k = 0u; k < top_k; ++k) {
                                        const float wk = s_loop.router_wts[t * top_k + k];
                                        acc += wk * hix2_h_bits2f(routed[(static_cast<uint64_t>(t) * top_k + k) * H + i]);
                                    }
                                    const float sub_f16 = hix2_round_f16_f(acc);
                                    const uint16_t vb = hix2_f2h_bits(hix2_h_bits2f(sc[i]) + alpha * sub_f16);
                                    sc[i] = vb;
                                    if (next_norm_va != 0ull) {
                                        const float v = hix2_h_bits2f(vb);
                                        sq += v * v;
                                    }
                                }
                                if (next_norm_va != 0ull) {
                                    const float inv_rms = rsqrtf(block_sum_256(sq, smem.moe_comb.lds_red) / static_cast<float>(H) + eps);
                                    G_CPTR(uint16_t) nw = nw_base + n_off;
                                    G_PTR(uint16_t) s_hat = s_hat_base + s_off;
                                    for (uint32_t i = tid; i < H; i += 256u) {
                                        const float v = hix2_h_bits2f(sc[i]);
                                        s_hat[i] = hix2_f2h_bits((v * inv_rms) * (1.0f + hix2_h_bits2f(nw[i])));
                                    }
                                }
                            }
                        }
                        mega_grid_sync<true, false, false, IsVerify, IS_TP>(state_va, &s_loop.step_gen);
                    }
                    hix2_qwen4_prof_mark<EnableProfile, StateT>(state_va, 15u, cta, tid);
                }
                if (tid == 0u) {
                    s_loop.s_hat_ready = (next_norm_va != 0ull) ? 1u : 0u;
                    s_loop.layer_idx = l + 1u;
                    s_loop.phase = (l + 1u < u_num_layers) ? 0u : 9u;
                    s_loop.run_gem = 0u;
                }
            }
            }
            break;
            } // end case 8 (M6..M7)
            case 9u: {
            if constexpr (kHasLmTail) {
            // 3. Final HC norm (if not already fused into last layer M7) + down_silu + up_gate_mix -> final_h_va
        {
            state_va = hix2_uniform_u64<true>(s_loop.state_va);
            G_CPTR(StateT) st_f = uniform_st_t<IsVerify>(state_va);
            const uint32_t m_tokens = IsVerify ? uniform_u32(s_loop.m_tokens) : 1u;
            qwen4_hc_sublayer_in_unified<IsVerify, IS_TP>(
                state_va, &s_loop.step_gen, m_tokens,
                st_f->final_hc_norm_va, st_f->final_hc_down_va, st_f->final_hc_up_va, 0ull,
                st_f->final_h_va, (uniform_u32(s_loop.s_hat_ready) != 0u));
            hix2_qwen4_prof_mark<EnableProfile, StateT>(state_va, 16u, s_loop.cta, static_cast<uint32_t>(threadIdx.x));
        }

        // 4. LM Head GEMV/GEMM + Optional Unrot + Softcap + Deterministic Argmax (+ P2P Argmax)
        {
            Q4_PHASE_WAVES;
            G_CPTR(StateT) st = uniform_st_t<IsVerify>(state_va);
            const uint32_t m_tokens = IsVerify ? uniform_u32(s_loop.m_tokens) : 1u;
            const uint32_t H = uniform_u32(st->hidden_size);
            const uint32_t vocab_local = uniform_u32(st->vocab_size);
            const uint32_t v_start = IS_TP ? uniform_u32(st->vocab_start) : 0u;
            const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
            const float softcap = s_loop.softcap;
            const uint64_t logits_va = Traits::logits_va(st);

            for (uint32_t t = cta; t < m_tokens; t += mega_ctas) {
                qwen4_fwht_quant_row_offset<IS_V6>(
                    st->final_h_va, H, t, t,
                    qdesc_inv_col_scale_va<IS_V6>(st->lm_head_descs_va),
                    st->x_i8_va, st->x_sc_va, H,
                    qdesc_rot_in<IS_V6>(st->lm_head_descs_va), HIX2_ACT_SWIGLU_NONE,
                    qdesc_col_off<IS_V6>(st->lm_head_descs_va), qdesc_col_seed<IS_V6>(st->lm_head_descs_va),
                    smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                if (t + mega_ctas < m_tokens) __syncthreads();
            }
            mega_grid_sync<true, true, false, IsVerify, IS_TP>(state_va, &s_loop.step_gen);

            const uint32_t rot_out = qdesc_rot_out<IS_V6>(st->lm_head_descs_va);
            const bool do_sample = (!IsVerify && !IS_TP && s_loop.temperature > 0.0f && s_loop.top_k != 1u);
            const bool need_full = IsVerify ? (uniform_u32(s_loop.need_full_logits) != 0u) : do_sample;

            if constexpr (!IsVerify && !IS_V6) {
                G_CPTR(Hix2Hi2V5Desc) dlm = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(st->lm_head_descs_va);
                const uint32_t sub_id = tid >> 6;
                const uint32_t sub_tid = tid & 63u;
                const uint32_t gr_lm = uniform_u32((vocab_local + 63u) >> 6);
                float best_val = -1.0e30f;
                uint32_t best_idx = 0xFFFFFFFFu;

                if (rot_out <= 1u) {
                    const uint32_t stride_g = uniform_u32(mega_ctas * 4u);
                    const uint32_t g_full = uniform_u32((gr_lm / stride_g) * stride_g);
                    const uint32_t rem = uniform_u32(gr_lm - g_full);
                    auto emit_logit = [&](uint32_t row, float lg) {
                        if (!isfinite(lg)) lg = -1.0e30f;
                        if (do_sample) {
                            if (softcap > 0.0f) lg = tanhf(lg / softcap) * softcap;
                            reinterpret_cast<G_PTR(float)>(logits_va)[row] = lg;
                        } else if (lg > best_val || (lg == best_val && (v_start + row) < best_idx)) {
                            best_val = lg;
                            best_idx = v_start + row;
                        }
                    };
                    for (uint32_t g = sub_id * mega_ctas + cta; g < g_full; g += stride_g) {
                        uint32_t row = 0u;
                        bool valid = false;
                        const float lg = qwen4_v5_gemv_block64(st->x_i8_va, st->x_sc_va, st->lm_head_descs_va, g, sub_tid, 0u, row, valid);
                        if (valid) emit_logit(row, lg);
                    }
                    if (rem > 0u) {
                        if (rem <= mega_ctas) {
                            const uint32_t g = g_full + cta;
                            const uint32_t row = g * 64u + sub_tid;
                            const bool valid = (cta < rem) && (row < dlm->r_total);
                            int32_t part = 0;
                            if (valid) {
                                part = qwen4_v5_dot_block64_range(dlm, g, reinterpret_cast<G_CPTR(int32_t)>(st->x_i8_va), sub_tid, sub_id, 4u);
                            }
                            smem.sk.s_red.sk_i[tid] = part;
                            __syncthreads();
                            if (sub_id == 0u && valid) {
                                const int32_t acc = smem.sk.s_red.sk_i[sub_tid] + smem.sk.s_red.sk_i[64u + sub_tid] +
                                                    smem.sk.s_red.sk_i[128u + sub_tid] + smem.sk.s_red.sk_i[192u + sub_tid];
                                const float rs = reinterpret_cast<G_CPTR(float)>(dlm->row_scale_va)[row];
                                const float xs = reinterpret_cast<G_CPTR(float)>(st->x_sc_va)[0];
                                float lg = static_cast<float>(acc) * (rs * xs);
                                asm volatile("" : "+v"(lg));
                                emit_logit(row, lg);
                            }
                        } else if (rem <= mega_ctas * 2u) {
                            const uint32_t pair_idx = cta * 2u + (sub_id >> 1);
                            const uint32_t sk = sub_id & 1u;
                            const uint32_t g = g_full + pair_idx;
                            const uint32_t row = g * 64u + sub_tid;
                            const bool valid = (pair_idx < rem) && (row < dlm->r_total);
                            int32_t part = 0;
                            if (valid) {
                                part = qwen4_v5_dot_block64_range(dlm, g, reinterpret_cast<G_CPTR(int32_t)>(st->x_i8_va), sub_tid, sk, 2u);
                            }
                            smem.sk.s_red.sk_i[tid] = part;
                            __syncthreads();
                            if (sk == 0u && valid) {
                                const int32_t acc = smem.sk.s_red.sk_i[tid] + smem.sk.s_red.sk_i[tid + 64u];
                                const float rs = reinterpret_cast<G_CPTR(float)>(dlm->row_scale_va)[row];
                                const float xs = reinterpret_cast<G_CPTR(float)>(st->x_sc_va)[0];
                                float lg = static_cast<float>(acc) * (rs * xs);
                                asm volatile("" : "+v"(lg));
                                emit_logit(row, lg);
                            }
                        } else {
                            const uint32_t g = g_full + sub_id * mega_ctas + cta;
                            if (g < gr_lm) {
                                uint32_t row = 0u;
                                bool valid = false;
                                const float lg = qwen4_v5_gemv_block64(st->x_i8_va, st->x_sc_va, st->lm_head_descs_va, g, sub_tid, 0u, row, valid);
                                if (valid) emit_logit(row, lg);
                            }
                        }
                    }
                } else if (rot_out == 128u && (vocab_local & 127u) == 0u) {
                    const uint32_t pair_id = sub_id >> 1;
                    const uint32_t pair_half = sub_id & 1u;
                    const uint32_t row_off = dlm->row_off;
                    for (uint32_t g_base = cta * 4u; g_base < gr_lm; g_base += mega_ctas * 4u) {
                        const uint32_t g = g_base + sub_id;
                        uint32_t row = 0u;
                        bool valid = false;
                        const float lg = (g < gr_lm)
                            ? qwen4_v5_gemv_block64(st->x_i8_va, st->x_sc_va, st->lm_head_descs_va, g, sub_tid, 0u, row, valid)
                            : 0.0f;
                        if (g < gr_lm) {
                            smem.lm.unrot[0][pair_id][pair_half * 64u + sub_tid] = lg;
                        }
                        __syncthreads();
                        if ((g_base + pair_id * 2u) < gr_lm && pair_half == 0u && sub_tid < 32u) {
                            float a[4];
                            const float4 lv = *reinterpret_cast<const float4*>(&smem.lm.unrot[0][pair_id][lane * 4u]);
                            a[0] = lv.x; a[1] = lv.y; a[2] = lv.z; a[3] = lv.w;
                            hix2_fwht128_wave32_regs(a, lane);
                            const uint32_t base_r = (g_base + pair_id * 2u) * 64u + lane * 4u;
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                float u = a[i] * hix2_rademacher_sign(HIX2_SEED_ROW, row_off + base_r + static_cast<uint32_t>(i));
                                if (!isfinite(u)) u = -1.0e30f;
                                const uint32_t r = base_r + static_cast<uint32_t>(i);
                                if (do_sample) {
                                    if (softcap > 0.0f) u = tanhf(u / softcap) * softcap;
                                    a[i] = u;
                                } else if (u > best_val || (u == best_val && (v_start + r) < best_idx)) {
                                    best_val = u;
                                    best_idx = v_start + r;
                                }
                            }
                            if (do_sample) {
                                *reinterpret_cast<G_PTR(float4)>(reinterpret_cast<G_PTR(float)>(logits_va) + base_r) = make_float4(a[0], a[1], a[2], a[3]);
                            }
                        }
                        if (g_base + mega_ctas * 4u < gr_lm) __syncthreads();
                    }
                } else {
                    G_PTR(float) logits_p = reinterpret_cast<G_PTR(float)>(logits_va);
                    for (uint32_t g = cta * 4u + sub_id; g < gr_lm; g += mega_ctas * 4u) {
                        uint32_t row = 0u;
                        bool valid = false;
                        const float lg = qwen4_v5_gemv_block64(st->x_i8_va, st->x_sc_va, st->lm_head_descs_va, g, sub_tid, 0u, row, valid);
                        if (valid) logits_p[row] = lg;
                    }
                    mega_grid_sync<true, false, false, false, IS_TP>(state_va, &s_loop.step_gen);
                    qwen4_unrot128_rows(logits_va, 1u, vocab_local, vocab_local, dlm->row_off, HIX2_SEED_ROW, 0ull, 0u, true, global_wave, total_waves, lane);
                    mega_grid_sync<true, false, false, false, IS_TP>(state_va, &s_loop.step_gen);

                    const uint32_t g_stride = uniform_u32(mega_ctas * kMegaThreads);
                    for (uint32_t row = cta * kMegaThreads + tid; row < vocab_local; row += g_stride) {
                        float lg = logits_p[row];
                        if (!isfinite(lg)) lg = -1.0e30f;
                        if (do_sample) {
                            if (softcap > 0.0f) lg = tanhf(lg / softcap) * softcap;
                            logits_p[row] = lg;
                        } else if (lg > best_val || (lg == best_val && (v_start + row) < best_idx)) {
                            best_val = lg;
                            best_idx = v_start + row;
                        }
                    }
                }

                if (!do_sample) {
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        const float ov = __shfl_xor(best_val, off, 32);
                        const uint32_t oi = static_cast<uint32_t>(__shfl_xor(static_cast<int>(best_idx), off, 32));
                        if (ov > best_val || (ov == best_val && oi < best_idx)) {
                            best_val = ov;
                            best_idx = oi;
                        }
                    }
                    if (lane == 0u) {
                        smem.lm.val[0][wave] = best_val;
                        smem.lm.idx[0][wave] = best_idx;
                    }
                    __syncthreads();
                    if (tid == 0u) {
                        float c_val = smem.lm.val[0][0];
                        uint32_t c_idx = smem.lm.idx[0][0];
                        for (uint32_t w = 1u; w < kMegaWaves; ++w) {
                            if (smem.lm.val[0][w] > c_val || (smem.lm.val[0][w] == c_val && smem.lm.idx[0][w] < c_idx)) {
                                c_val = smem.lm.val[0][w];
                                c_idx = smem.lm.idx[0][w];
                            }
                        }
                        if (c_idx == 0xFFFFFFFFu) c_idx = v_start;
                        reinterpret_cast<G_PTR(float)>(st->argmax_val_va)[cta] = c_val;
                        reinterpret_cast<G_PTR(uint32_t)>(st->argmax_idx_va)[cta] = c_idx;
                    }
                }
                if (tid == 0u) {
                    s_loop.phase = 11u;
                    s_loop.run_gem = 0u;
                }
            } else {
                bool use_lds = false;
                const bool is_ns5 = IS_V6 ? qdesc_v6_is_non_soa(st->lm_head_descs_va) : false;
                if constexpr (IsVerify) {
                    const uint64_t x_i8_bytes = static_cast<uint64_t>(m_tokens) * H;
#ifdef HIX2_QWEN4_SHARED_INCLUDE
                    const uint64_t x_cap = is_ns5 ? sizeof(smem.sk.v6_non_soa.x_i8) : sizeof(smem.sk.x_i8);
#else
                    const uint64_t x_cap = sizeof(smem.sk.x_i8);
#endif
                    use_lds = (x_i8_bytes <= x_cap);
                    if (use_lds) {
                        const uint32_t x_v4 = static_cast<uint32_t>(x_i8_bytes >> 4);
                        G_CPTR(uint4) src4 = reinterpret_cast<G_CPTR(uint4)>(st->x_i8_va);
#ifdef HIX2_QWEN4_SHARED_INCLUDE
                        L_PTR(uint4) dst_x = is_ns5 ? smem.sk.v6_non_soa.x_i8 : smem.sk.x_i8;
#else
                        L_PTR(uint4) dst_x = smem.sk.x_i8;
#endif
                        for (uint32_t p = tid; p < x_v4; p += kMegaThreads) dst_x[p] = src4[p];
                    }
                }
                if (tid == 0u) {
                    const bool p8_5 = IS_V6 && IsVerify && qdesc_v6_is_plain8_soa(st->lm_head_descs_va);
                    const uint32_t ns_flags = (is_ns5 ? 48u : 0u) | (p8_5 ? 64u : 0u);
                    s_loop.v6.site = 5u;
                    s_loop.v6.tot = qdesc_work_groups<IS_V6>(st->lm_head_descs_va);
                    s_loop.v6.va0 = st->lm_head_descs_va;
                    s_loop.v6.va1 = logits_va;
                    s_loop.v6.u0 = vocab_local;
                    s_loop.v6.flags = ((IsVerify && use_lds) ? 2u : 0u) | ns_flags;
                    s_loop.phase = 10u;
                    s_loop.run_gem = 1u;
                }
            }
        }
        }
        break;
        } // end case 9 (Final HC + LM dispatch)
        case 10u: {
        if constexpr (kHasLmTail) {
        {
            Q4_PHASE_WAVES;
            G_CPTR(StateT) st = uniform_st_t<IsVerify>(state_va);
            const uint32_t m_tokens = IsVerify ? uniform_u32(s_loop.m_tokens) : 1u;
            const uint32_t vocab_local = uniform_u32(st->vocab_size);
            const uint32_t v_start = IS_TP ? uniform_u32(st->vocab_start) : 0u;
            const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
            const float softcap = s_loop.softcap;
            const uint64_t logits_va = Traits::logits_va(st);
            const uint32_t rot_out = qdesc_rot_out<IS_V6>(st->lm_head_descs_va);
            const bool do_sample = (!IsVerify && !IS_TP && s_loop.temperature > 0.0f && s_loop.top_k != 1u);
            const bool need_full = IsVerify ? (uniform_u32(s_loop.need_full_logits) != 0u) : do_sample;

            if (rot_out > 1u) {
                qwen4_unrot128_rows(
                    logits_va, m_tokens, vocab_local, vocab_local,
                    qdesc_row_off<IS_V6>(st->lm_head_descs_va),
                    qdesc_row_seed<IS_V6>(st->lm_head_descs_va),
                    qdesc_needs_post_rs<IS_V6>(st->lm_head_descs_va) ? qdesc_row_scale_va<IS_V6>(st->lm_head_descs_va) : 0ull,
                    0u, true, global_wave, total_waves, lane);
                mega_grid_sync<true, false, false, IsVerify, IS_TP>(state_va, &s_loop.step_gen);
            }

            G_PTR(float) logits_p = reinterpret_cast<G_PTR(float)>(logits_va);
            const uint32_t g_stride = uniform_u32(mega_ctas * kMegaThreads);
                if (need_full) {
                    const uint32_t tot_e = uniform_u32(m_tokens * vocab_local);
                    if (softcap > 0.0f) {
                        for (uint32_t idx = cta * kMegaThreads + tid; idx < tot_e; idx += g_stride) {
                            float lg = logits_p[idx];
                            if (!isfinite(lg)) lg = -1.0e30f;
                            logits_p[idx] = tanhf(lg / softcap) * softcap;
                        }
                    } else {
                        for (uint32_t idx = cta * kMegaThreads + tid; idx < tot_e; idx += g_stride) {
                            float lg = logits_p[idx];
                            if (!isfinite(lg)) logits_p[idx] = -1.0e30f;
                        }
                    }
                } else {
                    float bv0 = -1.0e30f, bv1 = -1.0e30f, bv2 = -1.0e30f, bv3 = -1.0e30f, bv4 = -1.0e30f, bv5 = -1.0e30f;
                    uint32_t bi0 = 0xFFFFFFFFu, bi1 = 0xFFFFFFFFu, bi2 = 0xFFFFFFFFu, bi3 = 0xFFFFFFFFu, bi4 = 0xFFFFFFFFu, bi5 = 0xFFFFFFFFu;
                    for (uint32_t row = cta * kMegaThreads + tid; row < vocab_local; row += g_stride) {
                        const uint32_t grow = v_start + row;
                        {
                            float lg = logits_p[row];
                            if (!isfinite(lg)) lg = -1.0e30f;
                            if (lg > bv0 || (lg == bv0 && grow < bi0)) { bv0 = lg; bi0 = grow; }
                        }
                        if (m_tokens > 1u) {
                            float lg = logits_p[vocab_local + row];
                            if (!isfinite(lg)) lg = -1.0e30f;
                            if (lg > bv1 || (lg == bv1 && grow < bi1)) { bv1 = lg; bi1 = grow; }
                        }
                        if (m_tokens > 2u) {
                            float lg = logits_p[2ull * vocab_local + row];
                            if (!isfinite(lg)) lg = -1.0e30f;
                            if (lg > bv2 || (lg == bv2 && grow < bi2)) { bv2 = lg; bi2 = grow; }
                        }
                        if (m_tokens > 3u) {
                            float lg = logits_p[3ull * vocab_local + row];
                            if (!isfinite(lg)) lg = -1.0e30f;
                            if (lg > bv3 || (lg == bv3 && grow < bi3)) { bv3 = lg; bi3 = grow; }
                        }
                        if (m_tokens > 4u) {
                            float lg = logits_p[4ull * vocab_local + row];
                            if (!isfinite(lg)) lg = -1.0e30f;
                            if (lg > bv4 || (lg == bv4 && grow < bi4)) { bv4 = lg; bi4 = grow; }
                        }
                        if (m_tokens > 5u) {
                            float lg = logits_p[5ull * vocab_local + row];
                            if (!isfinite(lg)) lg = -1.0e30f;
                            if (lg > bv5 || (lg == bv5 && grow < bi5)) { bv5 = lg; bi5 = grow; }
                        }
                    }
                    auto red_wave_t = [&](uint32_t t, float bv, uint32_t bi) __attribute__((always_inline)) {
                        if (t >= m_tokens) return;
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            const float ov = __shfl_xor(bv, off, 32);
                            const uint32_t oi = static_cast<uint32_t>(__shfl_xor(static_cast<int>(bi), off, 32));
                            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                        }
                        if (lane == 0u) {
                            smem.lm.val[t][wave] = bv;
                            smem.lm.idx[t][wave] = bi;
                        }
                    };
                    red_wave_t(0u, bv0, bi0);
                    red_wave_t(1u, bv1, bi1);
                    red_wave_t(2u, bv2, bi2);
                    red_wave_t(3u, bv3, bi3);
                    red_wave_t(4u, bv4, bi4);
                    red_wave_t(5u, bv5, bi5);
                    __syncthreads();
                    if (tid < m_tokens) {
                        const uint32_t t = tid;
                        float c_val = smem.lm.val[t][0];
                        uint32_t c_idx = smem.lm.idx[t][0];
                        for (uint32_t w = 1u; w < kMegaWaves; ++w) {
                            if (smem.lm.val[t][w] > c_val || (smem.lm.val[t][w] == c_val && smem.lm.idx[t][w] < c_idx)) {
                                c_val = smem.lm.val[t][w];
                                c_idx = smem.lm.idx[t][w];
                            }
                        }
                        if (c_idx == 0xFFFFFFFFu) c_idx = v_start;
                        reinterpret_cast<G_PTR(float)>(st->argmax_val_va)[static_cast<uint64_t>(t) * mega_ctas + cta] = c_val;
                        reinterpret_cast<G_PTR(uint32_t)>(st->argmax_idx_va)[static_cast<uint64_t>(t) * mega_ctas + cta] = c_idx;
                    }
                }
                if (tid == 0u) {
                    s_loop.phase = 11u;
                    s_loop.run_gem = 0u;
                }
        }
        }
        break;
        } // end case 10 (LM post)
        default: {
            if (static_cast<uint32_t>(threadIdx.x) == 0u) {
                s_loop.phase = 11u;
                s_loop.run_gem = 0u;
            }
            break;
        }
        } // end switch(phase)
        __syncthreads();
        if (uniform_u32(s_loop.phase) >= 11u) break;
        if constexpr (IS_V6 || IsVerify) {
            if (uniform_u32(s_loop.run_gem) != 0u) {
                if (static_cast<uint32_t>(threadIdx.x) == 0u) s_loop.run_gem = 0u;
                __syncthreads();
                state_va = hix2_uniform_u64<true>(s_loop.state_va);
                Q4_PHASE_CTA_TID;
                const uint32_t wave = uniform_u32(tid >> 5);
                const uint32_t lane = tid & 31u;
                const uint32_t mega_ctas = uniform_u32(uniform_st_t<IsVerify>(state_va)->mega_ctas);
                const uint32_t tot_tasks = uniform_u32(s_loop.v6.tot);
                if constexpr (!IsVerify && IS_V6) {
#ifndef HIX2_QWEN4_SHARED_INCLUDE
                    const uint32_t v6_flags = uniform_u32(s_loop.v6.flags);
                    const bool allow_lds = ((v6_flags & 1u) != 0u);
                    const float lds_x_sc = s_loop.v6.f0;
                    qwen4_v6_gemv_sk_dispatch(
                        v6_flags, smem.fwht.s_xi8, lds_x_sc, tot_tasks, cta, mega_ctas, tid, wave, lane,
                        [&](uint32_t gt, uint64_t& desc_va, uint64_t& x_i8_va, uint64_t& x_sc_va,
                            uint32_t& x_row, uint64_t& out_va, uint64_t& out_off, bool& out_f32, uint32_t& rt_base) {
                            G_CPTR(StateT) st = uniform_st_t<false>(state_va);
                            const uint32_t site = uniform_u32(s_loop.v6.site);
                            G_CPTR(Hix2Qwen4MegaLayerDesc) lay = (site < 5u && site != 2u)
                                ? qwen4_layer_desc_ptr(st->layers_va, uniform_u32(s_loop.layer_idx))
                                : nullptr;
                            x_row = 0u; out_off = 0ull; out_f32 = false;
                            if (site == 0u) {
                                const uint32_t u0 = uniform_u32(s_loop.v6.u0);
                                if (gt < u0) {
                                    x_i8_va = st->x_i8_va; x_sc_va = st->x_sc_va;
                                    desc_va = lay->gdn_qkv_descs_va; out_va = st->gdn_qkv_va; rt_base = gt;
                                } else {
                                    x_i8_va = uniform_u64(s_loop.v6.va0); x_sc_va = uniform_u64(s_loop.v6.va1);
                                    desc_va = lay->gdn_z_descs_va; out_va = st->gdn_z_va; rt_base = gt - u0;
                                }
                            } else if (site == 1u) {
                                const uint32_t u0 = uniform_u32(s_loop.v6.u0);
                                const uint32_t u1 = uniform_u32(s_loop.v6.u1);
                                if (gt < u0) {
                                    x_i8_va = st->x_i8_va; x_sc_va = st->x_sc_va;
                                    desc_va = lay->qsa_q_descs_va; out_va = st->qsa_q_gate_va; rt_base = gt;
                                } else if (gt < u1) {
                                    x_i8_va = uniform_u64(s_loop.v6.va0); x_sc_va = uniform_u64(s_loop.v6.va1);
                                    desc_va = lay->qsa_k_descs_va; out_va = st->qsa_k_va; rt_base = gt - u0;
                                } else {
                                    x_i8_va = uniform_u64(s_loop.v6.va2); x_sc_va = uniform_u64(s_loop.v6.va3);
                                    desc_va = lay->qsa_v_descs_va; out_va = st->qsa_v_va; rt_base = gt - u1;
                                }
                            } else if (site == 2u) {
                                desc_va = uniform_u64(s_loop.v6.va0); x_i8_va = st->x_i8_va; x_sc_va = st->x_sc_va;
                                out_va = uniform_u64(s_loop.v6.va1); rt_base = gt;
                            } else if (site == 3u) {
                                const uint32_t u0 = uniform_u32(s_loop.v6.u0);
                                const uint32_t u5 = uniform_u32(s_loop.v6.u5);
                                const bool ep_act = IS_V6 && IS_TP &&
                                    ((uniform_u32(st->is_v6) & HIX2_QWEN4_MEGA_MOE_EP_BIT) != 0u);
                                const uint32_t ep_w = ep_act ? uniform_u32(st->tp_world) : 1u;
                                if (gt < u5) {
                                    const uint32_t idx = gt / u0;
                                    rt_base = gt - idx * u0;
                                    const uint32_t pid = ep_act ? static_cast<uint32_t>(s_loop.ep_pids[idx]) : idx;
                                    const uint32_t geid = s_loop.router_ids[pid] % uniform_u32(s_loop.v6.u4);
                                    const uint32_t eid = ep_act ? (geid / ep_w) : geid;
                                    x_row = ((uniform_u32(s_loop.v6.flags) & 4u) != 0u) ? pid : 0u;
                                    x_i8_va = st->x_i8_va; x_sc_va = st->x_sc_va;
                                    desc_va = qdesc_at<true>(lay->moe_w13_descs_va, eid);
                                    out_va = st->gu_va; out_off = static_cast<uint64_t>(pid) * (2u * uniform_u32(s_loop.v6.u2));
                                } else {
                                    const uint32_t sgi = gt - u5;
                                    const uint32_t u1 = uniform_u32(s_loop.v6.u1);
                                    if (sgi < u1) {
                                        x_i8_va = st->sh_x_i8_va; x_sc_va = st->sh_x_sc_va;
                                        desc_va = lay->moe_sh_gate_descs_va; out_va = st->sh_gu_va; rt_base = sgi;
                                    } else {
                                        x_i8_va = uniform_u64(s_loop.v6.va0); x_sc_va = uniform_u64(s_loop.v6.va1);
                                        desc_va = lay->moe_sh_up_descs_va; out_va = uniform_u64(s_loop.v6.va2); rt_base = sgi - u1;
                                    }
                                }
                            } else if (site == 4u) {
                                const uint32_t u3 = uniform_u32(s_loop.v6.u3);
                                const bool ep_act = IS_V6 && IS_TP &&
                                    ((uniform_u32(st->is_v6) & HIX2_QWEN4_MEGA_MOE_EP_BIT) != 0u);
                                const uint32_t ep_w = ep_act ? uniform_u32(st->tp_world) : 1u;
                                if (gt < u3) {
                                    const uint32_t u0 = uniform_u32(s_loop.v6.u0);
                                    const uint32_t idx = gt / u0;
                                    rt_base = gt - idx * u0;
                                    const uint32_t pid = ep_act ? static_cast<uint32_t>(s_loop.ep_pids[idx]) : idx;
                                    const uint32_t geid = s_loop.router_ids[pid] % uniform_u32(s_loop.v6.u2);
                                    const uint32_t eid = ep_act ? (geid / ep_w) : geid;
                                    x_i8_va = st->x_i8_va; x_sc_va = st->x_sc_va;
                                    desc_va = qdesc_at<true>(lay->moe_w2_descs_va, eid);
                                    out_va = st->r_out_va; x_row = pid;
                                    out_off = static_cast<uint64_t>(pid) * uniform_u32(s_loop.v6.u1);
                                } else {
                                    x_i8_va = st->sh_x_i8_va; x_sc_va = st->sh_x_sc_va;
                                    desc_va = lay->moe_sh_down_descs_va;
                                    out_va = st->sh_out_va; rt_base = gt - u3;
                                }
                            } else {
                                desc_va = uniform_u64(s_loop.v6.va0); x_i8_va = st->x_i8_va; x_sc_va = st->x_sc_va;
                                out_va = uniform_u64(s_loop.v6.va1); out_f32 = true; rt_base = gt;
                            }
                        });
#endif
                } else {
#ifdef HIX2_QWEN4_SHARED_INCLUDE
                    struct MegaMoEUniqEntry {
                        uint64_t d_va;
                        uint64_t xrp;
                        uint64_t orp;
                        uint32_t m_act;
                        uint32_t pad;
                    };
                    const bool allow_lds = ((uniform_u32(s_loop.v6.flags) & 2u) != 0u);
                    uint64_t m_u_rcp = 0ull;
                    if constexpr (IS_V6 && !SplitSlice) {
                        const uint32_t site_u = uniform_u32(s_loop.v6.site);
                        if (site_u == 3u || site_u == 4u) {
                            const uint32_t u_blk_g = uniform_u32(s_loop.v6.u0);
                            if (u_blk_g > 1u) m_u_rcp = (0xFFFFFFFFull / static_cast<uint64_t>(u_blk_g)) + 1ull;
                        }
                        if (!allow_lds && (site_u == 3u || site_u == 4u)) {
                            G_CPTR(StateT) st_u = uniform_st_t<true>(state_va);
                            G_CPTR(Hix2Qwen4MegaLayerDesc) lay_u = qwen4_layer_desc_ptr(st_u->layers_va, uniform_u32(s_loop.layer_idx));
                            const bool is_m2_u = (site_u == 3u);
                            const uint32_t n_u = uniform_u32(reinterpret_cast<G_CPTR(uint32_t)>(st_u->moe_uniq_cnt_va)[0]);
                            L_PTR(MegaMoEUniqEntry) u_tab = reinterpret_cast<L_PTR(MegaMoEUniqEntry)>(smem.sk.x_i8);
                            if (tid < n_u && tid < HIX2_QWEN4_VERIFY_MAX_UNIQ_EXPERTS) {
                                const uint32_t eid = reinterpret_cast<G_CPTR(uint32_t)>(st_u->moe_uniq_eids_va)[tid];
                                const uint32_t mask = reinterpret_cast<G_CPTR(uint32_t)>(st_u->moe_uniq_masks_va)[tid];
                                G_CPTR(uint16_t) up_g = reinterpret_cast<G_CPTR(uint16_t)>(st_u->moe_uniq_pairs_va);
                                const bool pq = is_m2_u && ((uniform_u32(s_loop.v6.flags) & 4u) != 0u);
                                uint32_t cnt = 0u;
                                uint64_t xrk = 0ull, ork = 0ull;
                                uint32_t m_rem = mask;
                                while (m_rem != 0u) {
                                    const uint32_t tk = static_cast<uint32_t>(__ffs(static_cast<int>(m_rem)) - 1);
                                    m_rem &= (m_rem - 1u);
                                    const uint32_t pid = static_cast<uint32_t>(up_g[tid * HIX2_QWEN4_VERIFY_MAX_M + tk]);
                                    const uint32_t xr_val = (!is_m2_u || pq) ? pid : tk;
                                    xrk |= static_cast<uint64_t>(xr_val) << (cnt * 10u);
                                    ork |= static_cast<uint64_t>(pid) << (cnt * 10u);
                                    ++cnt;
                                }
                                u_tab[tid].d_va = qdesc_at<true>(is_m2_u ? lay_u->moe_w13_descs_va : lay_u->moe_w2_descs_va, eid);
                                u_tab[tid].xrp = xrk;
                                u_tab[tid].orp = ork;
                                u_tab[tid].m_act = cnt;
                            }
                            __syncthreads();
                        }
                    }
                    auto resolve_m_task = [&](uint32_t unit, uint64_t& d_va, uint64_t& xi8, uint64_t& xsc,
                                              uint64_t& ova, uint32_t& ostride, uint64_t& ooff, bool& f32,
                                              uint32_t& blk, uint32_t& m_act, uint64_t& xrp, uint64_t& orp) __attribute__((always_inline)) {
                        G_CPTR(StateT) st = uniform_st_t<true>(state_va);
                        const uint32_t m_tokens = uniform_u32(s_loop.m_tokens);
                        const uint32_t site = uniform_u32(s_loop.v6.site);
                        G_CPTR(Hix2Qwen4MegaLayerDesc) lay = nullptr;
                        if constexpr (kHasGdn || kHasQsa) {
                            if (site < 5u && site != 2u) {
                                lay = qwen4_layer_desc_ptr(st->layers_va, uniform_u32(s_loop.layer_idx));
                            }
                        }
                        uint64_t seq_pack = 0ull;
                        for (uint32_t t = 0u; t < m_tokens && t < 6u; ++t) seq_pack |= static_cast<uint64_t>(t) << (t * 10u);
                        ooff = 0ull; f32 = false; m_act = m_tokens; xrp = seq_pack; orp = seq_pack;
                        if constexpr (kHasGdn) {
                            if (site == 0u) {
                                const uint32_t u0 = uniform_u32(s_loop.v6.u0);
                                if (unit < u0) {
                                    d_va = lay->gdn_qkv_descs_va; xi8 = st->x_i8_va; xsc = st->x_sc_va;
                                    ova = st->gdn_qkv_va; ostride = uniform_u32(s_loop.v6.u1); blk = unit;
                                } else {
                                    d_va = lay->gdn_z_descs_va; xi8 = uniform_u64(s_loop.v6.va0); xsc = uniform_u64(s_loop.v6.va1);
                                    ova = st->gdn_z_va; ostride = uniform_u32(s_loop.v6.u2); blk = unit - u0;
                                    if (allow_lds && ((uniform_u32(s_loop.v6.flags) & 8u) == 0u)) {
                                        xrp = uniform_u64(s_loop.v6.va2);
                                        xsc -= static_cast<uint64_t>(m_tokens) * sizeof(float);
                                    }
                                }
                            }
                        }
                        if constexpr (kHasQsa) {
                            if (site == 1u) {
                                const uint32_t u0 = uniform_u32(s_loop.v6.u0);
                                const uint32_t u1 = uniform_u32(s_loop.v6.u1);
                                if (unit < u0) {
                                    xi8 = st->x_i8_va; xsc = st->x_sc_va; d_va = lay->qsa_q_descs_va;
                                    ova = st->qsa_q_gate_va; ostride = uniform_u32(s_loop.v6.u2); blk = unit;
                                } else if (unit < u1) {
                                    xi8 = uniform_u64(s_loop.v6.va0); xsc = uniform_u64(s_loop.v6.va1); d_va = lay->qsa_k_descs_va;
                                    ova = st->qsa_k_va; ostride = uniform_u32(s_loop.v6.u3); blk = unit - u0;
                                } else {
                                    xi8 = uniform_u64(s_loop.v6.va2); xsc = uniform_u64(s_loop.v6.va3); d_va = lay->qsa_v_descs_va;
                                    ova = st->qsa_v_va; ostride = uniform_u32(s_loop.v6.u3); blk = unit - u1;
                                }
                            }
                        }
                        if constexpr (kHasLayer) {
                            if (site == 2u) {
                                d_va = uniform_u64(s_loop.v6.va0); xi8 = st->x_i8_va; xsc = st->x_sc_va;
                                ova = uniform_u64(s_loop.v6.va1); ostride = uniform_u32(s_loop.v6.u0); blk = unit;
                            }
                        }
                        if constexpr (!SplitSlice && kHasLayer) {
                            if (site == 3u || site == 4u) {
                                const bool is_m2 = (site == 3u);
                                const uint32_t split_u = uniform_u32(is_m2 ? s_loop.v6.u5 : s_loop.v6.u0);
                                const uint32_t u_blk = uniform_u32(s_loop.v6.u0);
                                if (unit < split_u) {
                                    if (is_m2) {
                                        const uint32_t u1 = uniform_u32(s_loop.v6.u1);
                                        const uint32_t u3 = uniform_u32(s_loop.v6.u3);
                                        if (unit < u1) {
                                            xi8 = st->sh_x_i8_va; xsc = st->sh_x_sc_va;
                                            d_va = lay->moe_sh_gate_descs_va; ooff = 0ull; blk = unit;
                                        } else {
                                            xi8 = uniform_u64(s_loop.v6.va0); xsc = uniform_u64(s_loop.v6.va1);
                                            d_va = lay->moe_sh_up_descs_va; ooff = u3; blk = unit - u1;
                                        }
                                        ova = st->sh_gu_va; ostride = 2u * u3;
                                    } else {
                                        xi8 = st->sh_x_i8_va; xsc = st->sh_x_sc_va;
                                        d_va = lay->moe_sh_down_descs_va;
                                        ova = st->sh_out_va; ostride = uniform_u32(s_loop.v6.u1); blk = unit;
                                    }
                                } else {
                                    const uint32_t rgi = unit - split_u;
                                    const uint32_t u = (u_blk <= 1u)
                                        ? rgi
                                        : ((m_u_rcp != 0ull) ? static_cast<uint32_t>((static_cast<uint64_t>(rgi) * m_u_rcp) >> 32) : (rgi / u_blk));
                                    blk = rgi - u * u_blk;
                                    xi8 = st->x_i8_va; xsc = st->x_sc_va;
                                    ova = is_m2 ? st->gu_va : st->r_out_va;
                                    ostride = is_m2 ? (2u * uniform_u32(s_loop.v6.u2)) : uniform_u32(s_loop.v6.u1);
                                    if (IS_V6 && !allow_lds) {
                                        L_CPTR(MegaMoEUniqEntry) ue = reinterpret_cast<L_CPTR(MegaMoEUniqEntry)>(smem.sk.x_i8) + u;
                                        d_va = ue->d_va;
                                        m_act = ue->m_act;
                                        xrp = ue->xrp;
                                        orp = ue->orp;
                                    } else {
                                        const uint32_t eid = reinterpret_cast<G_CPTR(uint32_t)>(st->moe_uniq_eids_va)[u];
                                        const uint32_t mask = reinterpret_cast<G_CPTR(uint32_t)>(st->moe_uniq_masks_va)[u];
                                        G_CPTR(uint16_t) up_g = reinterpret_cast<G_CPTR(uint16_t)>(st->moe_uniq_pairs_va);
                                        d_va = qdesc_at<IS_V6>(is_m2 ? lay->moe_w13_descs_va : lay->moe_w2_descs_va, eid);
                                        const bool pq = is_m2 && ((uniform_u32(s_loop.v6.flags) & 4u) != 0u);
                                        uint32_t cnt = 0u;
                                        uint64_t xrk = 0ull, ork = 0ull;
                                        uint32_t m_rem = mask;
                                        while (m_rem != 0u) {
                                            const uint32_t tk = static_cast<uint32_t>(__ffs(static_cast<int>(m_rem)) - 1);
                                            m_rem &= (m_rem - 1u);
                                            const uint32_t pid = static_cast<uint32_t>(up_g[u * HIX2_QWEN4_VERIFY_MAX_M + tk]);
                                            const uint32_t xr_val = (!is_m2 || pq) ? pid : tk;
                                            xrk |= static_cast<uint64_t>(xr_val) << (cnt * 10u);
                                            ork |= static_cast<uint64_t>(pid) << (cnt * 10u);
                                            ++cnt;
                                        }
                                        m_act = cnt; xrp = xrk; orp = ork;
                                    }
                                }
                            }
                        }
                        if constexpr (kHasLmTail) {
                            if (site == 5u) {
                                d_va = uniform_u64(s_loop.v6.va0); xi8 = st->x_i8_va; xsc = st->x_sc_va;
                                ova = uniform_u64(s_loop.v6.va1); ostride = uniform_u32(s_loop.v6.u0); f32 = true; blk = unit;
                            }
                        }
                    };
                    if constexpr (IS_V6) {
                        const uint32_t g_flags = uniform_u32(s_loop.v6.flags);
                        const bool split_sr = ((g_flags & 128u) != 0u);
                        const uint32_t split_u = split_sr
                            ? uniform_u32((uniform_u32(s_loop.v6.site) == 3u) ? s_loop.v6.u5 : s_loop.v6.u0)
                            : 0u;
                        const uint32_t p8_tasks = split_sr ? split_u : (((g_flags & 64u) != 0u) ? tot_tasks : 0u);
                        if (p8_tasks > 0u) {
                            const bool p8_lds = split_sr ? false : allow_lds;
                            qwen4_v6_gemm_plain8_wave_m_dispatch(p8_lds, p8_tasks, 0u, cta, mega_ctas, wave, lane, resolve_m_task);
                        }
                        const uint32_t sk_tasks = split_sr ? (tot_tasks - split_u) : (((g_flags & 64u) == 0u) ? tot_tasks : 0u);
                        if (sk_tasks > 0u) {
                            const uint32_t sk_flags = split_sr ? ((g_flags & ~64u) | 16u | 32u) : g_flags;
                            qwen4_v6_gemm_sk_dispatch(sk_flags, sk_tasks, cta, mega_ctas, wave, lane,
                                [&](uint32_t ru, uint64_t& d_va, uint64_t& xi8, uint64_t& xsc,
                                    uint64_t& ova, uint32_t& ostride, uint64_t& ooff, bool& f32,
                                    uint32_t& blk, uint32_t& m_act, uint64_t& xrp, uint64_t& orp) __attribute__((always_inline)) {
                                    resolve_m_task(ru + split_u, d_va, xi8, xsc, ova, ostride, ooff, f32, blk, m_act, xrp, orp);
                                });
                        }
                    } else {
                        qwen4_v5_gemm_sk_dispatch(allow_lds, tot_tasks, cta, mega_ctas, tid, resolve_m_task);
                    }
#endif
                }
                mega_grid_sync<true, false, false, IsVerify, IS_TP>(state_va, &s_loop.step_gen);
            }
        }
        } // end reducible phase state machine
        if constexpr (SplitSlice) {
            if ((uniform_u32(s_loop.slice_flags) & 2u) == 0u) {
                if (__builtin_expect(hix2_mega_sync_aborted(s_loop.step_gen), 0)) {
                    if (uniform_u32(s_loop.cta) == 0u && static_cast<uint32_t>(threadIdx.x) == 0u) {
                        G_CPTR(StateT) st = uniform_st_t<IsVerify>(s_loop.state_va);
                        G_PTR(PacketT) pkt = reinterpret_cast<G_PTR(PacketT)>(st->step_pkt_va);
                        pkt->status = HIX2_QWEN4_STEP_STATUS_ABORT;
                        G_CPTR(Hix2Qwen4VerifyStepCache) ab_sc = reinterpret_cast<G_CPTR(Hix2Qwen4VerifyStepCache)>(
                            st->barrier_gen_va + kHix2Qwen4VerifyStepCacheOff);
                        const uint64_t t0_sc = static_cast<uint64_t>(hix2_load_u32_glc(&ab_sc->t0_clk_lo)) |
                            (static_cast<uint64_t>(hix2_load_u32_glc(&ab_sc->t0_clk_hi)) << 32);
                        pkt->step_cycles = gpu_wall_clock64() - t0_sc;
                        asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
                        __hip_atomic_store(&pkt->done_seq, s_loop.seen_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                    }
                }
                break;
            }
        }
        if constexpr (kHasLmTail) {
        {
            state_va = hix2_uniform_u64<true>(s_loop.state_va);
            Q4_PHASE_CTA_TID;
            mega_grid_sync<true, false, false, IsVerify, IS_TP>(state_va, &s_loop.step_gen);
            hix2_qwen4_prof_mark<EnableProfile, StateT>(state_va, 17u, cta, tid);
        }

        if (__builtin_expect(hix2_mega_sync_aborted(s_loop.step_gen), 0)) {
            if (uniform_u32(s_loop.cta) == 0u && static_cast<uint32_t>(threadIdx.x) == 0u) {
                G_CPTR(StateT) st = uniform_st_t<IsVerify>(state_va);
                G_PTR(PacketT) pkt = reinterpret_cast<G_PTR(PacketT)>(st->step_pkt_va);
                pkt->status = HIX2_QWEN4_STEP_STATUS_ABORT;
                pkt->step_cycles = gpu_wall_clock64() - s_loop.t0_clk;
                asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
                if constexpr (IsVerify) {
                    __hip_atomic_store(&pkt->done_seq, s_loop.seen_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                } else {
                    __hip_atomic_store(&pkt->complete_seq, s_loop.seen_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                }
            }
            break;
        }

        if (uniform_u32(s_loop.cta) == 0u) {
            G_CPTR(StateT) st = uniform_st_t<IsVerify>(state_va);
            const uint32_t tid = phase_u32(static_cast<uint32_t>(threadIdx.x));
            const uint32_t m_tokens = IsVerify ? uniform_u32(s_loop.m_tokens) : 1u;
            const bool do_sample = (!IsVerify && !IS_TP && s_loop.temperature > 0.0f && s_loop.top_k != 1u);
            const bool need_full = IsVerify ? (uniform_u32(s_loop.need_full_logits) != 0u) : do_sample;

            if constexpr (!IsVerify) {
                if (do_sample) {
                    const uint32_t sampled = hix2_mega_sample_logits_ni(
                        reinterpret_cast<G_PTR(float)>(st->logits_va),
                        uniform_u32(st->vocab_size),
                        s_loop.temperature, s_loop.top_p, s_loop.top_k, s_loop.rand_u01,
                        &smem.sample);
                    if (tid == 0u) {
                        hix2_qwen4_prof_mark<EnableProfile, StateT>(state_va, 18u, 0u, 0u);
                        G_PTR(PacketT) pkt = reinterpret_cast<G_PTR(PacketT)>(st->step_pkt_va);
                        pkt->out_token_id = sampled;
                        pkt->status = HIX2_QWEN4_STEP_STATUS_OK;
                        pkt->step_cycles = gpu_wall_clock64() - s_loop.t0_clk;
                        asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
                        __hip_atomic_store(&pkt->complete_seq, s_loop.seen_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                    }
                }
            }
            if (!need_full) {
                const uint32_t mc = uniform_u32(st->mega_ctas);
                G_CPTR(float) av = reinterpret_cast<G_CPTR(float)>(st->argmax_val_va);
                G_CPTR(uint32_t) ai = reinterpret_cast<G_CPTR(uint32_t)>(st->argmax_idx_va);
                if (tid < m_tokens) {
                    const uint64_t off = static_cast<uint64_t>(tid) * mc;
                    float g_val = hix2_load_f32_glc(&av[off]);
                    uint32_t g_idx = hix2_load_u32_glc(&ai[off]);
                    for (uint32_t c = 1u; c < mc; ++c) {
                        const float cv = hix2_load_f32_glc(&av[off + c]);
                        const uint32_t ci = hix2_load_u32_glc(&ai[off + c]);
                        if (cv > g_val || (cv == g_val && ci < g_idx)) {
                            g_val = cv;
                            g_idx = ci;
                        }
                    }
                    smem.lm.tp_val[tid] = g_val;
                    smem.lm.tp_in_idx[tid] = g_idx;
                }
                __syncthreads();
                bool p2p_err = false;
                if constexpr (IS_TP) {
                    if (st->p2p_state_va != 0ull && uniform_u32(st->tp_world) > 1u) {
                        p2p_err = hix2_p2p_argmax_m_cta0(
                            reinterpret_cast<G_CPTR(Hix2P2pState)>(st->p2p_state_va),
                            smem.lm.tp_val, smem.lm.tp_in_idx, m_tokens, tid, &smem.lm.timed_out, smem.lm.tp_out_idx);
                    } else if (tid < m_tokens) {
                        smem.lm.tp_out_idx[tid] = smem.lm.tp_in_idx[tid];
                    }
                }
                __syncthreads();
                if (tid == 0u) {
                    hix2_qwen4_prof_mark<EnableProfile, StateT>(state_va, 18u, 0u, 0u);
                    G_PTR(PacketT) pkt = reinterpret_cast<G_PTR(PacketT)>(st->step_pkt_va);
                    if constexpr (IsVerify) {
                        for (uint32_t t = 0u; t < m_tokens; ++t) {
                            pkt->preds[t] = IS_TP ? smem.lm.tp_out_idx[t] : smem.lm.tp_in_idx[t];
                        }
                        pkt->status = p2p_err ? HIX2_QWEN4_STEP_STATUS_ABORT : HIX2_QWEN4_STEP_STATUS_OK;
                        pkt->step_cycles = gpu_wall_clock64() - s_loop.t0_clk;
                        asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
                        __hip_atomic_store(&pkt->done_seq, s_loop.seen_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                    } else {
                        pkt->out_token_id = IS_TP ? smem.lm.tp_out_idx[0] : smem.lm.tp_in_idx[0];
                        pkt->status = p2p_err ? HIX2_QWEN4_STEP_STATUS_ABORT : HIX2_QWEN4_STEP_STATUS_OK;
                        pkt->step_cycles = gpu_wall_clock64() - s_loop.t0_clk;
                        asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
                        __hip_atomic_store(&pkt->complete_seq, s_loop.seen_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                    }
                }
            } else if constexpr (IsVerify) {
                if (tid == 0u) {
                    hix2_qwen4_prof_mark<EnableProfile, StateT>(state_va, 18u, 0u, 0u);
                    G_PTR(PacketT) pkt = reinterpret_cast<G_PTR(PacketT)>(st->step_pkt_va);
                    pkt->status = HIX2_QWEN4_STEP_STATUS_OK;
                    pkt->step_cycles = gpu_wall_clock64() - s_loop.t0_clk;
                    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
                    __hip_atomic_store(&pkt->done_seq, s_loop.seen_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                }
            }
        }
        }
        __syncthreads();
        if constexpr (IsVerify) {
            if (uniform_u32(s_loop.cmd) == HIX2_QWEN4_VERIFY_CMD_RUN_ONCE) break;
        }
    }

#undef Q4_PHASE_LAYER_VARS
#undef Q4_PHASE_WAVES
#undef Q4_PHASE_CTA_TID
}

} // namespace

#ifndef HIX2_QWEN4_SHARED_INCLUDE
HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_decode_megakernel, Hix2Qwen4MegaLaunchArgs, launch_args) {
    qwen4_megakernel_body<false, false, false, false>(launch_args.state_va);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_decode_megakernel_prof, Hix2Qwen4MegaLaunchArgs, launch_args) {
    qwen4_megakernel_body<false, false, false, true>(launch_args.state_va);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_decode_megakernel_v6, Hix2Qwen4MegaLaunchArgs, launch_args) {
    qwen4_megakernel_body<false, true, false, false>(launch_args.state_va);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_decode_megakernel_tp, Hix2Qwen4MegaLaunchArgs, launch_args) {
    qwen4_megakernel_body<false, false, true, false>(launch_args.state_va);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_decode_megakernel_v6_tp, Hix2Qwen4MegaLaunchArgs, launch_args) {
    qwen4_megakernel_body<false, true, true, false>(launch_args.state_va);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_decode_megakernel_v6_tp_prof, Hix2Qwen4MegaLaunchArgs, launch_args) {
    qwen4_megakernel_body<false, true, true, true>(launch_args.state_va);
}
#endif
