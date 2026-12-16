#pragma once

#include "hix2_arch_spec.h"
#include "hix2_common.h"
#include "hix2_kir_sched.h"
#include "hix2_qwen4.h"
#include "hix2_wmma.h"

#if defined(__HIP_DEVICE_COMPILE__)
__device__ __forceinline__ void hix2_lds_barrier() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}
#else
__device__ __forceinline__ void hix2_lds_barrier() {
    __syncthreads();
}
#endif

// Non-negative FP32 indexer score -> order-preserving binary16 bit pattern.
// Clamping to [0, 65504] keeps IEEE binary16 bit patterns 0x0000..0x7BFF
// strictly monotonic in uint16_t; NaN maps to 0 via !(v > 0.0f).
__device__ __forceinline__ uint16_t hix2_nonneg_f32_to_u16(float v) {
    const float c = (v > 0.0f) ? ((v > 65504.0f) ? 65504.0f : v) : 0.0f;
    return hix2_f2h_bits(c);
}

// Pack two clamped non-negative scores into two binary16 bit patterns with a
// single v_cvt_pkrtz_f16_f32 (low half = v0, high half = v1).
__device__ __forceinline__ uint32_t hix2_nonneg_f32x2_to_u32_pk(float v0, float v1) {
    const float c0 = (v0 > 0.0f) ? ((v0 > 65504.0f) ? 65504.0f : v0) : 0.0f;
    const float c1 = (v1 > 0.0f) ? ((v1 > 65504.0f) ? 65504.0f : v1) : 0.0f;
#if defined(HIX2_RDNA3)
    return hix2_pack_h2_bits(c0, c1);
#else
    return __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(c0, c1));
#endif
}

// Shared per-row uint16_t score scratch stride (8 elements = 16B aligned).
__device__ __forceinline__ uint32_t hix2_qsa_u16_scratch_stride(
    uint32_t seq_len_total,
    uint32_t R) {
    return ((seq_len_total / R) + 7u) & ~7u;
}

// ---------------------------------------------------------------------------
// Architecture-Derived Cache & L3 Infinity Cache Swizzling Helpers
// ---------------------------------------------------------------------------

// Indexer score GEMM Q-tile rasterization height: keep Q-tiles grouped so
// k_comp slabs stay L2-resident (even when l3_infinity_cache_mb == 0).
inline constexpr int kQsaIdxRastQ =
    (hix2_kir::kTargetArch.l2_mb <= 2) ? 4 : 8;

// QSA prefill BR=4 L3/L2 Q-tile group height for split-K CTA swizzling:
// keeps concurrent waves grouped on the same KV head across adjacent Q tiles,
// conservative for 64 MiB W7800 SKUs and graceful when l3_infinity_cache_mb == 0.
inline constexpr int kQsaPrefillBr4RastQ =
    (hix2_kir::kTargetArch.l3_infinity_cache_mb == 0)
        ? 4
        : ((hix2_kir::kTargetArch.l3_infinity_cache_mb >= 64 && hix2_kir::kTargetArch.l2_mb >= 4) ? 8 : 4);

// QSA prefill BM=16 L3/L2 Q-tile group height (each CTA covers 16 Q tokens):
inline constexpr int kQsaPrefillBm16RastQ =
    (hix2_kir::kTargetArch.l3_infinity_cache_mb == 0) ? 2 : 4;

template <int RastQ>
__device__ __forceinline__ void hix2_qsa_swizzle_idx_grid(
    uint32_t& tm_out,
    uint32_t& tn_out) {
    const int ntm = static_cast<int>(gridDim.y);
    const int ntn = static_cast<int>(gridDim.x);
    const int lb = static_cast<int>(blockIdx.y) * ntn + static_cast<int>(blockIdx.x);
    int tm = 0, tn = 0;
    hix2_kir::kir_rasterize_tile<RastQ>(lb, ntm, ntn, tm, tn);
    tm_out = static_cast<uint32_t>(tm);
    tn_out = static_cast<uint32_t>(tn);
}

template <int RastQ>
__device__ __forceinline__ void hix2_qsa_swizzle_attn_grid(
    uint32_t& t_tile_out,
    uint32_t& kh_out,
    uint32_t& sp_out) {
    (void)RastQ;
    const uint32_t nx = static_cast<uint32_t>(gridDim.x);
    const uint32_t ny = static_cast<uint32_t>(gridDim.y);
    const uint32_t nz = static_cast<uint32_t>(gridDim.z);
    if (nz <= 1u) {
        t_tile_out = static_cast<uint32_t>(blockIdx.x);
        kh_out = static_cast<uint32_t>(blockIdx.y);
        sp_out = 0u;
        return;
    }
    const uint32_t wg_id =
        static_cast<uint32_t>(blockIdx.x) +
        nx * (static_cast<uint32_t>(blockIdx.y) + ny * static_cast<uint32_t>(blockIdx.z));
    const uint32_t stripe = wg_id / nx;
    t_tile_out = wg_id - stripe * nx;
    kh_out = stripe / nz;
    sp_out = stripe - kh_out * nz;
}

template <int Mask>
__device__ __forceinline__ float hix2_qsa_dpp_row_xor_f32(float v) {
    static_assert(Mask >= 1 && Mask <= 15, "row_xmask requires 1..15");
    return __builtin_bit_cast(
        float,
        __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x160 + Mask, 0xF, 0xF, true));
}

template <int Mask>
__device__ __forceinline__ int32_t hix2_qsa_dpp_row_xor_i32(int32_t v) {
    static_assert(Mask >= 1 && Mask <= 15, "row_xmask requires 1..15");
    return __builtin_amdgcn_update_dpp(0, v, 0x160 + Mask, 0xF, 0xF, true);
}

template <int Mask>
__device__ __forceinline__ uint32_t hix2_qsa_dpp_row_xor_u32(uint32_t v) {
    static_assert(Mask >= 1 && Mask <= 15, "row_xmask requires 1..15");
    return static_cast<uint32_t>(
        __builtin_amdgcn_update_dpp(0, static_cast<int>(v), 0x160 + Mask, 0xF, 0xF, true));
}

#if !defined(HIX2_RDNA3)
__device__ __forceinline__ int32_t hix2_qsa_sdot4_init(int32_t a, int32_t b) {
    int32_t dst;
    asm("v_dot4_i32_i8 %0, %1, %2, 0" : "=v"(dst) : "v"(a), "v"(b));
    return dst;
}

template <int Mask>
__device__ __forceinline__ float hix2_qsa_dpp_row_max_f32(float v) {
    static_assert(Mask == 1 || Mask == 2 || Mask == 4 || Mask == 8, "row_xmask 1/2/4/8");
    float dst;
    if constexpr (Mask == 1) {
        asm("v_max_f32_dpp %0, %1, %1 row_xmask:1 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(dst) : "v"(v));
    } else if constexpr (Mask == 2) {
        asm("v_max_f32_dpp %0, %1, %1 row_xmask:2 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(dst) : "v"(v));
    } else if constexpr (Mask == 4) {
        asm("v_max_f32_dpp %0, %1, %1 row_xmask:4 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(dst) : "v"(v));
    } else {
        asm("v_max_f32_dpp %0, %1, %1 row_xmask:8 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(dst) : "v"(v));
    }
    return dst;
}
#endif

// ---------------------------------------------------------------------------
// 32k-128k+ Indexer Top-K Selection Helpers (Wave-Coalesced & Overflow-Safe)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void hix2_qsa_block256_exc_scan_pair_u32(
    uint32_t v0,
    uint32_t v1,
    uint32_t tid,
    uint32_t (&s_wave_scratch)[2][8],
    uint32_t& exc0,
    uint32_t& exc1,
    uint32_t* tot0_out,
    uint32_t* tot1_out) {
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    uint32_t w0 = v0;
    uint32_t w1 = v1;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t u0 = static_cast<uint32_t>(__shfl_up(static_cast<int>(w0), off, HIX2_WAVE_SIZE));
        const uint32_t u1 = static_cast<uint32_t>(__shfl_up(static_cast<int>(w1), off, HIX2_WAVE_SIZE));
        if (lane >= static_cast<uint32_t>(off)) {
            w0 += u0;
            w1 += u1;
        }
    }
    if (lane == 31u) {
        s_wave_scratch[0][wave] = w0;
        s_wave_scratch[1][wave] = w1;
    }
    hix2_lds_barrier();
    uint32_t base0 = 0u, tot0 = 0u;
    uint32_t base1 = 0u, tot1 = 0u;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
        const uint32_t wt0 = s_wave_scratch[0][w];
        const uint32_t wt1 = s_wave_scratch[1][w];
        if (w < wave) {
            base0 += wt0;
            base1 += wt1;
        }
        tot0 += wt0;
        tot1 += wt1;
    }
    hix2_lds_barrier();
    if (tot0_out != nullptr) *tot0_out = tot0;
    if (tot1_out != nullptr) *tot1_out = tot1;
    exc0 = base0 + w0 - v0;
    exc1 = base1 + w1 - v1;
}

__device__ __forceinline__ void hix2_qsa_wave_hist_add(
    uint32_t* s_hist,
    uint32_t bkt,
    bool active,
    uint32_t lane) {
    const uint32_t act_mask = static_cast<uint32_t>(__ballot(active ? 1 : 0));
    if (act_mask != 0u) {
        const uint32_t lead = static_cast<uint32_t>(__ffs(static_cast<int>(act_mask)) - 1);
        const uint32_t first_bkt = static_cast<uint32_t>(
            __shfl(static_cast<int>(bkt), static_cast<int>(lead), HIX2_WAVE_SIZE));
        const uint32_t eq_mask = static_cast<uint32_t>(__ballot((active && bkt == first_bkt) ? 1 : 0));
        if (lane == lead) {
            atomicAdd(&s_hist[first_bkt], static_cast<uint32_t>(__popc(eq_mask)));
        }
        if (active && bkt != first_bkt) {
            atomicAdd(&s_hist[bkt], 1u);
        }
    }
}

__device__ __forceinline__ void hix2_qsa_wave_hist_add_full(
    uint32_t* s_hist,
    uint32_t bkt,
    uint32_t lane) {
    const uint32_t first_bkt = hix2_readfirst_u32(bkt);
    const uint32_t eq_mask = static_cast<uint32_t>(__ballot((bkt == first_bkt) ? 1 : 0));
    if (lane == 0u) {
        atomicAdd(&s_hist[first_bkt], static_cast<uint32_t>(__popc(eq_mask)));
    }
    if (bkt != first_bkt) {
        atomicAdd(&s_hist[bkt], 1u);
    }
}

__device__ __forceinline__ void hix2_qsa_idx_topk_select_impl(
    Hix2Qwen4QsaIdxTopkArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens || args.idx_head_dim != 128u || args.compress_ratio == 0u ||
        args.idx_n_heads == 0u || args.idx_n_heads > 8u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t lane = tid & 31u;
    const uint32_t p = args.pos_start + t;
    const uint32_t n_vis_q = (p + 1u) / args.compress_ratio;
    const uint32_t n_vis_tot = args.seq_len_total / args.compress_ratio;
    const uint32_t n_vis = (n_vis_q < n_vis_tot) ? n_vis_q : n_vis_tot;
    const uint32_t max_sel = args.max_sel_blocks;

    G_PTR(uint32_t) sel_blocks = reinterpret_cast<G_PTR(uint32_t)>(args.sel_blocks_va) + static_cast<uint64_t>(t) * max_sel;
    G_PTR(uint32_t) sel_counts = reinterpret_cast<G_PTR(uint32_t)>(args.sel_counts_va);

    if (max_sel == 0u) {
        if (tid == 0u) sel_counts[t] = 0u;
        return;
    }
    if (n_vis <= max_sel) {
        for (uint32_t b = tid; b < n_vis; b += 256u) {
            sel_blocks[b] = b;
        }
        if (tid == 0u) sel_counts[t] = n_vis;
        return;
    }

    constexpr uint32_t kCandCap = 2048u;
    __shared__ union {
        uint32_t s_hist_p1[2][2048];
        struct {
            uint32_t s_hist_lds[2][16];
            uint32_t s_cand_idx[kCandCap];
            uint32_t s_cand_key[kCandCap];
        } lds;
    } s_u;
    __shared__ uint32_t s_wave_scan2[2][8];
    __shared__ uint32_t s_bkt0;
    __shared__ uint32_t s_gt0_tot;
    __shared__ uint32_t s_cand0_tot;
    __shared__ uint32_t s_thresh;
    __shared__ uint32_t s_prefix_ok;

    const uint32_t w_half = tid >> 7;
    const uint32_t scratch_stride = hix2_qsa_u16_scratch_stride(args.seq_len_total, args.compress_ratio);
    G_CPTR(uint16_t) scores_u16 = reinterpret_cast<G_CPTR(uint16_t)>(args.scores_scratch_va) +
                                  static_cast<uint64_t>(t) * scratch_stride;
    const uint32_t align_u16 = static_cast<uint32_t>((reinterpret_cast<uint64_t>(scores_u16) >> 1) & 7ull);
    const uint32_t head_raw = (8u - align_u16) & 7u;
    const uint32_t lead = (head_raw < n_vis) ? head_raw : n_vis;
    const uint32_t n_vec8 = (n_vis - lead) >> 3;
    const uint32_t tail0 = lead + (n_vec8 << 3);
    const uint32_t n_vec_full2 = n_vec8 & ~511u;
    const uint32_t n_vec_round = (n_vec8 + 255u) & ~255u;
    G_CPTR(uint4) scores_v4 = reinterpret_cast<G_CPTR(uint4)>(scores_u16 + lead);

    // Pass 1: 11-bit MSB histogram over bits [14..4] with 2x unrolled uint4 loads
    // (8 uint16 scores per 128-bit load) & 2-bank sub-histograms.
    auto hist_p1_full = [&](uint4 v) __attribute__((always_inline)) {
        hix2_qsa_wave_hist_add_full(s_u.s_hist_p1[w_half], (v.x >> 4) & 2047u, lane);
        hix2_qsa_wave_hist_add_full(s_u.s_hist_p1[w_half], (v.x >> 20) & 2047u, lane);
        hix2_qsa_wave_hist_add_full(s_u.s_hist_p1[w_half], (v.y >> 4) & 2047u, lane);
        hix2_qsa_wave_hist_add_full(s_u.s_hist_p1[w_half], (v.y >> 20) & 2047u, lane);
        hix2_qsa_wave_hist_add_full(s_u.s_hist_p1[w_half], (v.z >> 4) & 2047u, lane);
        hix2_qsa_wave_hist_add_full(s_u.s_hist_p1[w_half], (v.z >> 20) & 2047u, lane);
        hix2_qsa_wave_hist_add_full(s_u.s_hist_p1[w_half], (v.w >> 4) & 2047u, lane);
        hix2_qsa_wave_hist_add_full(s_u.s_hist_p1[w_half], (v.w >> 20) & 2047u, lane);
    };
    auto hist_p1_pred = [&](uint4 v, bool active) __attribute__((always_inline)) {
        hix2_qsa_wave_hist_add(s_u.s_hist_p1[w_half], (v.x >> 4) & 2047u, active, lane);
        hix2_qsa_wave_hist_add(s_u.s_hist_p1[w_half], (v.x >> 20) & 2047u, active, lane);
        hix2_qsa_wave_hist_add(s_u.s_hist_p1[w_half], (v.y >> 4) & 2047u, active, lane);
        hix2_qsa_wave_hist_add(s_u.s_hist_p1[w_half], (v.y >> 20) & 2047u, active, lane);
        hix2_qsa_wave_hist_add(s_u.s_hist_p1[w_half], (v.z >> 4) & 2047u, active, lane);
        hix2_qsa_wave_hist_add(s_u.s_hist_p1[w_half], (v.z >> 20) & 2047u, active, lane);
        hix2_qsa_wave_hist_add(s_u.s_hist_p1[w_half], (v.w >> 4) & 2047u, active, lane);
        hix2_qsa_wave_hist_add(s_u.s_hist_p1[w_half], (v.w >> 20) & 2047u, active, lane);
    };

    for (uint32_t b = tid; b < 4096u; b += 256u) s_u.s_hist_p1[b >> 11][b & 2047u] = 0u;
    hix2_lds_barrier();

    if (lead > 0u) {
        const bool active = (tid < lead);
        const uint32_t k = active ? static_cast<uint32_t>(scores_u16[tid]) : 0u;
        hix2_qsa_wave_hist_add(s_u.s_hist_p1[w_half], (k >> 4) & 2047u, active, lane);
    }
    for (uint32_t vi = tid; vi < n_vec_full2; vi += 512u) {
        const uint4 v0 = static_cast<uint4>(scores_v4[vi]);
        const uint4 v1 = static_cast<uint4>(scores_v4[vi + 256u]);
        hist_p1_full(v0);
        hist_p1_full(v1);
    }
    for (uint32_t vi = n_vec_full2 + tid; vi < n_vec_round; vi += 256u) {
        const bool active = (vi < n_vec8);
        const uint4 v = active ? static_cast<uint4>(scores_v4[vi]) : make_uint4(0u, 0u, 0u, 0u);
        hist_p1_pred(v, active);
    }
    if (tail0 < n_vis) {
        const uint32_t i = tail0 + tid;
        const bool active = (i < n_vis);
        const uint32_t k = active ? static_cast<uint32_t>(scores_u16[i]) : 0u;
        hix2_qsa_wave_hist_add(s_u.s_hist_p1[w_half], (k >> 4) & 2047u, active, lane);
    }
    hix2_lds_barrier();

    uint32_t grp_sum = 0u;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t b = 2047u - (tid * 8u + k);
        const uint32_t c = s_u.s_hist_p1[0][b] + s_u.s_hist_p1[1][b];
        s_u.s_hist_p1[0][b] = c;
        grp_sum += c;
    }
    const uint32_t grp_exc = hix2_block256_exc_scan_u32(grp_sum, tid, s_wave_scan2[0], nullptr);
    if (grp_exc < max_sel && grp_exc + grp_sum >= max_sel) {
        uint32_t cur = grp_exc;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t b = 2047u - (tid * 8u + k);
            const uint32_t c = s_u.s_hist_p1[0][b];
            if (cur < max_sel && cur + c >= max_sel) {
                s_bkt0 = b;
                s_gt0_tot = cur;
                s_cand0_tot = c;
                break;
            }
            cur += c;
        }
    }
    hix2_lds_barrier();

    const uint32_t bkt0 = s_bkt0;
    const uint32_t gt0_tot = s_gt0_tot;
    const uint32_t cand0_tot = s_cand0_tot;
    const uint32_t rem_k = max_sel - gt0_tot;

    // Fast path A: exact boundary on the 11-bit MSB bucket.
    if (cand0_tot == rem_k) {
        auto count_word_a = [&](uint32_t word, uint32_t& loc) __attribute__((always_inline)) {
            const uint32_t k0 = word & 0xFFFFu;
            if ((k0 >> 4) >= bkt0) ++loc;
            const uint32_t k1 = word >> 16;
            if ((k1 >> 4) >= bkt0) ++loc;
        };
        auto emit_word_a = [&](uint32_t word, uint32_t bi_base, uint32_t& pos) __attribute__((always_inline)) {
            const uint32_t k0 = word & 0xFFFFu;
            if ((k0 >> 4) >= bkt0) sel_blocks[pos++] = bi_base;
            const uint32_t k1 = word >> 16;
            if ((k1 >> 4) >= bkt0) sel_blocks[pos++] = bi_base + 1u;
        };
        uint32_t out_base = 0u;
        if (lead > 0u) {
            const bool hit = (tid < lead) && ((static_cast<uint32_t>(scores_u16[tid]) >> 4) >= bkt0);
            uint32_t c_tot = 0u;
            const uint32_t pos = hix2_block256_exc_scan_u32(hit ? 1u : 0u, tid, s_wave_scan2[0], &c_tot);
            if (hit) sel_blocks[pos] = tid;
            out_base = c_tot;
        }
        for (uint32_t vc = 0u; vc < n_vec8; vc += 256u) {
            const uint32_t v0_i = vc + tid;
            const bool ok0 = (v0_i < n_vec8);
            const uint4 v0 = ok0 ? static_cast<uint4>(scores_v4[v0_i]) : make_uint4(0u, 0u, 0u, 0u);
            uint32_t loc = 0u;
            if (ok0) {
                count_word_a(v0.x, loc); count_word_a(v0.y, loc);
                count_word_a(v0.z, loc); count_word_a(v0.w, loc);
            }
            uint32_t c_tot = 0u;
            uint32_t pos = out_base + hix2_block256_exc_scan_u32(loc, tid, s_wave_scan2[0], &c_tot);
            if (ok0) {
                const uint32_t bi = lead + (v0_i << 3);
                emit_word_a(v0.x, bi + 0u, pos);
                emit_word_a(v0.y, bi + 2u, pos);
                emit_word_a(v0.z, bi + 4u, pos);
                emit_word_a(v0.w, bi + 6u, pos);
            }
            out_base += c_tot;
        }
        if (tail0 < n_vis) {
            const uint32_t idx = tail0 + tid;
            const bool hit = (idx < n_vis) && ((static_cast<uint32_t>(scores_u16[idx]) >> 4) >= bkt0);
            const uint32_t pos = out_base + hix2_block256_exc_scan_u32(hit ? 1u : 0u, tid, s_wave_scan2[0], nullptr);
            if (hit) sel_blocks[pos] = idx;
        }
        if (tid == 0u) sel_counts[t] = max_sel;
        return;
    }

    // Fast path B: <= 2048 candidates in bkt0 -> emit gt0 + gather cand0 in
    // 1 global pass, then finish the remaining 4 bits (16 buckets) in LDS.
    if (cand0_tot <= kCandCap) {
        auto count_word_b = [&](uint32_t word, uint32_t& l_gt, uint32_t& l_eq) __attribute__((always_inline)) {
            const uint32_t h0 = (word & 0xFFFFu) >> 4;
            l_gt += static_cast<uint32_t>(h0 > bkt0);
            l_eq += static_cast<uint32_t>(h0 == bkt0);
            const uint32_t h1 = word >> 20;
            l_gt += static_cast<uint32_t>(h1 > bkt0);
            l_eq += static_cast<uint32_t>(h1 == bkt0);
        };
        auto gather_word_b = [&](uint32_t word, uint32_t bi_base, uint32_t& g_pos, uint32_t& c_pos) __attribute__((always_inline)) {
            const uint32_t k0 = word & 0xFFFFu;
            const uint32_t h0 = k0 >> 4;
            if (h0 > bkt0) {
                sel_blocks[g_pos++] = bi_base;
            } else if (h0 == bkt0) {
                s_u.lds.s_cand_idx[c_pos] = bi_base;
                s_u.lds.s_cand_key[c_pos] = k0 & 15u;
                ++c_pos;
            }
            const uint32_t k1 = word >> 16;
            const uint32_t h1 = k1 >> 4;
            if (h1 > bkt0) {
                sel_blocks[g_pos++] = bi_base + 1u;
            } else if (h1 == bkt0) {
                s_u.lds.s_cand_idx[c_pos] = bi_base + 1u;
                s_u.lds.s_cand_key[c_pos] = k1 & 15u;
                ++c_pos;
            }
        };
        uint32_t g_gt_base = 0u;
        uint32_t g_cand_base = 0u;
        if (lead > 0u) {
            uint32_t l_gt = 0u, l_eq = 0u, kv = 0u;
            if (tid < lead) {
                kv = static_cast<uint32_t>(scores_u16[tid]);
                const uint32_t hi = kv >> 4;
                if (hi > bkt0) l_gt = 1u; else if (hi == bkt0) l_eq = 1u;
            }
            uint32_t c_gt = 0u, c_eq = 0u, g_pos = 0u, c_pos = 0u;
            hix2_qsa_block256_exc_scan_pair_u32(l_gt, l_eq, tid, s_wave_scan2, g_pos, c_pos, &c_gt, &c_eq);
            if (l_gt != 0u) sel_blocks[g_pos] = tid;
            else if (l_eq != 0u) {
                s_u.lds.s_cand_idx[c_pos] = tid;
                s_u.lds.s_cand_key[c_pos] = kv & 15u;
            }
            g_gt_base = c_gt;
            g_cand_base = c_eq;
        }
        for (uint32_t vc = 0u; vc < n_vec8; vc += 256u) {
            const uint32_t v0_i = vc + tid;
            const bool ok0 = (v0_i < n_vec8);
            const uint4 v0 = ok0 ? static_cast<uint4>(scores_v4[v0_i]) : make_uint4(0u, 0u, 0u, 0u);
            uint32_t l_gt = 0u, l_eq = 0u;
            if (ok0) {
                count_word_b(v0.x, l_gt, l_eq); count_word_b(v0.y, l_gt, l_eq);
                count_word_b(v0.z, l_gt, l_eq); count_word_b(v0.w, l_gt, l_eq);
            }
            uint32_t c_gt = 0u, c_eq = 0u, g_pos = 0u, c_pos = 0u;
            hix2_qsa_block256_exc_scan_pair_u32(l_gt, l_eq, tid, s_wave_scan2, g_pos, c_pos, &c_gt, &c_eq);
            g_pos += g_gt_base;
            c_pos += g_cand_base;
            if (ok0) {
                const uint32_t bi = lead + (v0_i << 3);
                gather_word_b(v0.x, bi + 0u, g_pos, c_pos);
                gather_word_b(v0.y, bi + 2u, g_pos, c_pos);
                gather_word_b(v0.z, bi + 4u, g_pos, c_pos);
                gather_word_b(v0.w, bi + 6u, g_pos, c_pos);
            }
            g_gt_base += c_gt;
            g_cand_base += c_eq;
        }
        if (tail0 < n_vis) {
            const uint32_t idx = tail0 + tid;
            uint32_t l_gt = 0u, l_eq = 0u, kv = 0u;
            if (idx < n_vis) {
                kv = static_cast<uint32_t>(scores_u16[idx]);
                const uint32_t hi = kv >> 4;
                if (hi > bkt0) l_gt = 1u; else if (hi == bkt0) l_eq = 1u;
            }
            uint32_t g_pos = 0u, c_pos = 0u;
            hix2_qsa_block256_exc_scan_pair_u32(l_gt, l_eq, tid, s_wave_scan2, g_pos, c_pos, nullptr, nullptr);
            if (l_gt != 0u) {
                sel_blocks[g_gt_base + g_pos] = idx;
            } else if (l_eq != 0u) {
                s_u.lds.s_cand_idx[g_cand_base + c_pos] = idx;
                s_u.lds.s_cand_key[g_cand_base + c_pos] = kv & 15u;
            }
        }
        hix2_lds_barrier();

        if (tid < 16u) {
            s_u.lds.s_hist_lds[0][tid] = 0u;
            s_u.lds.s_hist_lds[1][tid] = 0u;
        }
        hix2_lds_barrier();

        const uint32_t c_round = (cand0_tot + 255u) & ~255u;
        for (uint32_t j = tid; j < c_round; j += 256u) {
            const bool active = (j < cand0_tot);
            const uint32_t bkt = active ? (s_u.lds.s_cand_key[j] & 15u) : 0u;
            hix2_qsa_wave_hist_add(s_u.lds.s_hist_lds[w_half], bkt, active, lane);
        }
        hix2_lds_barrier();

        if (tid == 0u) {
            uint32_t cur = 0u;
            uint32_t thr4 = 0u;
            uint32_t need = 0u;
            for (int b = 15; b >= 0; --b) {
                const uint32_t c = s_u.lds.s_hist_lds[0][b] + s_u.lds.s_hist_lds[1][b];
                if (cur < rem_k && cur + c >= rem_k) {
                    thr4 = static_cast<uint32_t>(b);
                    need = rem_k - cur;
                    break;
                }
                cur += c;
            }
            s_thresh = thr4;
            s_prefix_ok = need;
        }
        hix2_lds_barrier();

        const uint32_t low_thresh = s_thresh;
        uint32_t c_gt = 0u;
        uint32_t c_eq = 0u;
        for (uint32_t j = tid; j < cand0_tot; j += 256u) {
            const uint32_t ck = s_u.lds.s_cand_key[j] & 15u;
            if (ck > low_thresh) ++c_gt;
            else if (ck == low_thresh) ++c_eq;
        }
        uint32_t tot_gt_c = 0u;
        uint32_t c_gt_pos = 0u, c_eq_pos = 0u;
        hix2_qsa_block256_exc_scan_pair_u32(c_gt, c_eq, tid, s_wave_scan2, c_gt_pos, c_eq_pos, &tot_gt_c, nullptr);
        c_eq_pos += tot_gt_c;
        const uint32_t eq_limit = tot_gt_c + s_prefix_ok;
        for (uint32_t j = tid; j < cand0_tot; j += 256u) {
            const uint32_t ck = s_u.lds.s_cand_key[j] & 15u;
            if (ck > low_thresh) {
                if (c_gt_pos < rem_k) sel_blocks[gt0_tot + c_gt_pos++] = s_u.lds.s_cand_idx[j];
            } else if (ck == low_thresh) {
                if (c_eq_pos < eq_limit) sel_blocks[gt0_tot + c_eq_pos++] = s_u.lds.s_cand_idx[j];
            }
        }
        if (tid == 0u) sel_counts[t] = max_sel;
        return;
    }

    // Smart fallback (> 2048 candidates in bkt0): 1 single global pass over the
    // remaining low 4 bits (only 16 buckets) gives the exact 15-bit threshold.
    for (uint32_t b = tid; b < 32u; b += 256u) s_u.s_hist_p1[b >> 4][b & 15u] = 0u;
    hix2_lds_barrier();

    auto hist_p2_pred = [&](uint32_t k, bool act) __attribute__((always_inline)) {
        hix2_qsa_wave_hist_add(s_u.s_hist_p1[w_half], k & 15u, act && ((k >> 4) == bkt0), lane);
    };
    if (lead > 0u) {
        const bool active = (tid < lead);
        const uint32_t k = active ? static_cast<uint32_t>(scores_u16[tid]) : 0u;
        hist_p2_pred(k, active);
    }
    for (uint32_t vi = tid; vi < n_vec_full2; vi += 512u) {
        const uint4 v0 = static_cast<uint4>(scores_v4[vi]);
        const uint4 v1 = static_cast<uint4>(scores_v4[vi + 256u]);
        hist_p2_pred(v0.x & 0xFFFFu, true);
        hist_p2_pred(v0.x >> 16, true);
        hist_p2_pred(v0.y & 0xFFFFu, true);
        hist_p2_pred(v0.y >> 16, true);
        hist_p2_pred(v0.z & 0xFFFFu, true);
        hist_p2_pred(v0.z >> 16, true);
        hist_p2_pred(v0.w & 0xFFFFu, true);
        hist_p2_pred(v0.w >> 16, true);
        hist_p2_pred(v1.x & 0xFFFFu, true);
        hist_p2_pred(v1.x >> 16, true);
        hist_p2_pred(v1.y & 0xFFFFu, true);
        hist_p2_pred(v1.y >> 16, true);
        hist_p2_pred(v1.z & 0xFFFFu, true);
        hist_p2_pred(v1.z >> 16, true);
        hist_p2_pred(v1.w & 0xFFFFu, true);
        hist_p2_pred(v1.w >> 16, true);
    }
    for (uint32_t vi = n_vec_full2 + tid; vi < n_vec_round; vi += 256u) {
        const bool active = (vi < n_vec8);
        const uint4 v = active ? static_cast<uint4>(scores_v4[vi]) : make_uint4(0u, 0u, 0u, 0u);
        hist_p2_pred(v.x & 0xFFFFu, active);
        hist_p2_pred(v.x >> 16, active);
        hist_p2_pred(v.y & 0xFFFFu, active);
        hist_p2_pred(v.y >> 16, active);
        hist_p2_pred(v.z & 0xFFFFu, active);
        hist_p2_pred(v.z >> 16, active);
        hist_p2_pred(v.w & 0xFFFFu, active);
        hist_p2_pred(v.w >> 16, active);
    }
    if (tail0 < n_vis) {
        const uint32_t i = tail0 + tid;
        const bool active = (i < n_vis);
        const uint32_t k = active ? static_cast<uint32_t>(scores_u16[i]) : 0u;
        hist_p2_pred(k, active);
    }
    hix2_lds_barrier();

    if (tid == 0u) {
        uint32_t cur = 0u;
        uint32_t b4 = 0u;
        uint32_t need = 0u;
        for (int b = 15; b >= 0; --b) {
            const uint32_t c = s_u.s_hist_p1[0][b] + s_u.s_hist_p1[1][b];
            if (cur < rem_k && cur + c >= rem_k) {
                b4 = static_cast<uint32_t>(b);
                need = rem_k - cur;
                break;
            }
            cur += c;
        }
        s_thresh = (bkt0 << 4) | b4;
        s_prefix_ok = need;
    }
    hix2_lds_barrier();

    const uint32_t thresh = s_thresh;
    const uint32_t need_eq = s_prefix_ok;
    uint32_t local_gt = 0u;
    uint32_t local_eq = 0u;
    for (uint32_t i = tid; i < n_vis; i += 256u) {
        const uint32_t k = static_cast<uint32_t>(scores_u16[i]);
        if (k > thresh) ++local_gt;
        else if (k == thresh) ++local_eq;
    }
    uint32_t total_gt = 0u, total_eq = 0u;
    uint32_t gt_pos = 0u, eq_pos = 0u;
    hix2_qsa_block256_exc_scan_pair_u32(local_gt, local_eq, tid, s_wave_scan2, gt_pos, eq_pos, &total_gt, &total_eq);
    const uint32_t eq_limit = total_gt + need_eq;
    eq_pos += total_gt;
    if (tid == 0u) {
        sel_counts[t] = (total_gt + total_eq < max_sel) ? (total_gt + total_eq) : max_sel;
    }
    for (uint32_t i = tid; i < n_vis; i += 256u) {
        const uint32_t k = static_cast<uint32_t>(scores_u16[i]);
        if (k > thresh) {
            if (gt_pos < max_sel) sel_blocks[gt_pos++] = i;
        } else if (k == thresh) {
            if (eq_pos < eq_limit) sel_blocks[eq_pos++] = i;
        }
    }
}

// ---------------------------------------------------------------------------
// L2/L3-Swizzled Indexer Scoring GEMM (RDNA2 BM=64xBN=128 / RDNA3 BM=32xBN=64, D=128)
// ---------------------------------------------------------------------------

#if !defined(HIX2_RDNA3)
__device__ __forceinline__ uint32_t hix2_qsa_pack_i8x4_f16x2(
    uint32_t h01,
    uint32_t h23,
    float inv) {
    const v2h v01 = __builtin_bit_cast(v2h, h01);
    const v2h v23 = __builtin_bit_cast(v2h, h23);
    const uint32_t u0 = __float_as_uint(fmaf(static_cast<float>(v01[0]), inv, 12582912.0f));
    const uint32_t u1 = __float_as_uint(fmaf(static_cast<float>(v01[1]), inv, 12582912.0f));
    const uint32_t u2 = __float_as_uint(fmaf(static_cast<float>(v23[0]), inv, 12582912.0f));
    const uint32_t u3 = __float_as_uint(fmaf(static_cast<float>(v23[1]), inv, 12582912.0f));
    const uint32_t b01 = __builtin_amdgcn_perm(u1, u0, 0x0400u);
    const uint32_t b23 = __builtin_amdgcn_perm(u3, u2, 0x0400u);
    return __builtin_amdgcn_perm(b23, b01, 0x05040100u);
}

__device__ __forceinline__ float hix2_qsa_u4_amax_f16(uint4 v0, uint4 v1) {
    auto am2 = [](uint32_t w, float cur) -> float {
        const v2h vh = __builtin_bit_cast(v2h, w);
        cur = fmaxf(cur, fabsf(static_cast<float>(vh[0])));
        return fmaxf(cur, fabsf(static_cast<float>(vh[1])));
    };
    float am = 0.0f;
    am = am2(v0.x, am); am = am2(v0.y, am); am = am2(v0.z, am); am = am2(v0.w, am);
    am = am2(v1.x, am); am = am2(v1.y, am); am = am2(v1.z, am); am = am2(v1.w, am);
    return am;
}
#endif

__device__ __forceinline__ void hix2_qsa_idx_score_gemm_impl(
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
    constexpr uint32_t kID = 128u;
#if defined(HIX2_RDNA3)
    constexpr uint32_t kBM = 32u;
    constexpr uint32_t kBN = 64u;
    constexpr uint32_t kThreads = 128u;
#else
    constexpr uint32_t kBM = 64u;
    constexpr uint32_t kBN = 128u;
    constexpr uint32_t kThreads = 256u;
#endif

    uint32_t tm = 0u, tn = 0u;
    hix2_qsa_swizzle_idx_grid<kQsaIdxRastQ>(tm, tn);
    const uint32_t b0 = tn * kBN;
    const uint32_t t0 = tm * kBM;
    if (t0 >= m_tokens) return;

    const uint32_t ntok = (m_tokens - t0 < kBM) ? (m_tokens - t0) : kBM;
    const uint32_t R = (compress_ratio > 0u) ? compress_ratio : 1u;
    const uint32_t n_vis_tot = seq_len_total / R;
    const uint32_t p_last = pos_start + t0 + ntok - 1u;
    const uint32_t n_vis_tile = ((p_last + 1u) / R < n_vis_tot) ? ((p_last + 1u) / R) : n_vis_tot;
    if (b0 >= n_vis_tile || n_vis_tile <= max_sel_blocks) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    G_CPTR(uint16_t) k_comp = reinterpret_cast<G_CPTR(uint16_t)>(k_comp_va);
    G_CPTR(uint16_t) q_idx = reinterpret_cast<G_CPTR(uint16_t)>(q_idx_va);

    // Fast scalar register-resident path for small query tiles (ntok <= 4, idx_n_heads <= 4):
    // loads each block key once for all ntok queries with hoisted 5-step DPP butterfly reductions,
    // zero LDS traffic, and zero barriers.
    if (ntok <= 4u && idx_n_heads <= 4u) {
        constexpr uint32_t kWaves = kThreads >> 5;
        const uint32_t wave = tid >> 5;
        const uint32_t lane = tid & 31u;
        const uint32_t scratch_stride = hix2_qsa_u16_scratch_stride(seq_len_total, R);
        G_PTR(uint16_t) scores_base = reinterpret_cast<G_PTR(uint16_t)>(scores_scratch_va);

        auto load_q = [&](uint32_t mi, uint32_t h) __attribute__((always_inline)) -> uint2 {
            if (mi < ntok && h < idx_n_heads) {
                return reinterpret_cast<G_CPTR(uint2)>(
                    q_idx + (static_cast<uint64_t>(t0 + mi) * idx_n_heads + h) * kID)[lane];
            }
            return make_uint2(0u, 0u);
        };
        const uint2 q00 = load_q(0u, 0u), q01 = load_q(0u, 1u), q02 = load_q(0u, 2u), q03 = load_q(0u, 3u);
        const uint2 q10 = load_q(1u, 0u), q11 = load_q(1u, 1u), q12 = load_q(1u, 2u), q13 = load_q(1u, 3u);
        const uint2 q20 = load_q(2u, 0u), q21 = load_q(2u, 1u), q22 = load_q(2u, 2u), q23 = load_q(2u, 3u);
        const uint2 q30 = load_q(3u, 0u), q31 = load_q(3u, 1u), q32 = load_q(3u, 2u), q33 = load_q(3u, 3u);

        auto score_q = [&](uint32_t mi, uint32_t b, uint2 kvec, uint2 qa0, uint2 qa1, uint2 qa2, uint2 qa3) __attribute__((always_inline)) {
            if (mi >= ntok) return;
            float d0 = hix2_dot2_u32(qa0.x, kvec.x, 0.0f);
            d0 = hix2_dot2_u32(qa0.y, kvec.y, d0);
            float d1 = (idx_n_heads > 1u) ? hix2_dot2_u32(qa1.x, kvec.x, 0.0f) : 0.0f;
            if (idx_n_heads > 1u) d1 = hix2_dot2_u32(qa1.y, kvec.y, d1);
            float d2 = (idx_n_heads > 2u) ? hix2_dot2_u32(qa2.x, kvec.x, 0.0f) : 0.0f;
            if (idx_n_heads > 2u) d2 = hix2_dot2_u32(qa2.y, kvec.y, d2);
            float d3 = (idx_n_heads > 3u) ? hix2_dot2_u32(qa3.x, kvec.x, 0.0f) : 0.0f;
            if (idx_n_heads > 3u) d3 = hix2_dot2_u32(qa3.y, kvec.y, d3);

            d0 += hix2_shfl_xor_f32<16>(d0); d1 += hix2_shfl_xor_f32<16>(d1); d2 += hix2_shfl_xor_f32<16>(d2); d3 += hix2_shfl_xor_f32<16>(d3);
            d0 += hix2_shfl_xor_f32<8>(d0);  d1 += hix2_shfl_xor_f32<8>(d1);  d2 += hix2_shfl_xor_f32<8>(d2);  d3 += hix2_shfl_xor_f32<8>(d3);
            d0 += hix2_shfl_xor_f32<4>(d0);  d1 += hix2_shfl_xor_f32<4>(d1);  d2 += hix2_shfl_xor_f32<4>(d2);  d3 += hix2_shfl_xor_f32<4>(d3);
            d0 += hix2_shfl_xor_f32<2>(d0);  d1 += hix2_shfl_xor_f32<2>(d1);  d2 += hix2_shfl_xor_f32<2>(d2);  d3 += hix2_shfl_xor_f32<2>(d3);
            d0 += hix2_shfl_xor_f32<1>(d0);  d1 += hix2_shfl_xor_f32<1>(d1);  d2 += hix2_shfl_xor_f32<1>(d2);  d3 += hix2_shfl_xor_f32<1>(d3);
            if (lane == 0u) {
                float s = 0.0f;
                if (d0 > 0.0f) s += d0;
                if (idx_n_heads > 1u && d1 > 0.0f) s += d1;
                if (idx_n_heads > 2u && d2 > 0.0f) s += d2;
                if (idx_n_heads > 3u && d3 > 0.0f) s += d3;
                const uint32_t p = pos_start + t0 + mi;
                const uint32_t n_vis_q = (p + 1u) / R;
                const uint32_t n_vis = (n_vis_q < n_vis_tot) ? n_vis_q : n_vis_tot;
                if (b < n_vis) {
                    scores_base[static_cast<uint64_t>(t0 + mi) * scratch_stride + b] =
                        hix2_nonneg_f32_to_u16(s * idx_scale);
                }
            }
        };

        #pragma nounroll
        for (uint32_t b_off = 0u; b_off < kBN; b_off += kWaves * 2u) {
            const uint32_t ba = b0 + b_off + wave;
            const uint32_t bb = b0 + b_off + wave + kWaves;
            uint2 ka = make_uint2(0u, 0u);
            if (ba < n_vis_tile) {
                ka = reinterpret_cast<G_CPTR(uint2)>(k_comp + static_cast<uint64_t>(ba) * kID)[lane];
            }
            uint2 kb = make_uint2(0u, 0u);
            if (bb < n_vis_tile) {
                kb = reinterpret_cast<G_CPTR(uint2)>(k_comp + static_cast<uint64_t>(bb) * kID)[lane];
            }
            if (ba < n_vis_tile) {
                score_q(0u, ba, ka, q00, q01, q02, q03);
                score_q(1u, ba, ka, q10, q11, q12, q13);
                score_q(2u, ba, ka, q20, q21, q22, q23);
                score_q(3u, ba, ka, q30, q31, q32, q33);
            }
            if (bb < n_vis_tile) {
                score_q(0u, bb, kb, q00, q01, q02, q03);
                score_q(1u, bb, kb, q10, q11, q12, q13);
                score_q(2u, bb, kb, q20, q21, q22, q23);
                score_q(3u, bb, kb, q30, q31, q32, q33);
            }
        }
        return;
    }

#if defined(HIX2_RDNA3)
    // Conflict-free XOR-swizzled LDS (zero padding, 24 KiB total):
    // RDNA3: swizzle 32B pairs ((c & ~1) ^ ((row & 7) << 1)) | (c & 1) so kt*16 pairs stay contiguous.
    __shared__ __attribute__((aligned(16))) uint16_t sK[kBN * kID];
    __shared__ __attribute__((aligned(16))) uint16_t sQ[kBM * kID];

    auto swz_c = [](uint32_t row, uint32_t c) -> uint32_t {
        return c ^ ((row & 7u) << 1);
    };

    // Load K_comp[b0..b0+63][0..127] once into sK
    for (uint32_t idx = tid; idx < kBN * 16u; idx += kThreads) {
        const uint32_t kb = idx >> 4;
        const uint32_t c = idx & 15u;
        const uint32_t b = b0 + kb;
        uint4 kv = make_uint4(0u, 0u, 0u, 0u);
        if (b < n_vis_tile) {
            kv = reinterpret_cast<G_CPTR(uint4)>(k_comp + static_cast<uint64_t>(b) * kID)[c];
        }
        *reinterpret_cast<uint4*>(&sK[kb * kID + swz_c(kb, c) * 8u]) = kv;
    }

    constexpr uint32_t kQPerThr = (kBM * 16u) / kThreads; // 4
    uint4 q_buf[kQPerThr];
    #pragma unroll
    for (uint32_t u = 0u; u < kQPerThr; ++u) {
        const uint32_t idx = tid + u * kThreads;
        const uint32_t tq = idx >> 4;
        const uint32_t c = idx & 15u;
        if (tq < ntok) {
            q_buf[u] = reinterpret_cast<G_CPTR(uint4)>(q_idx + (static_cast<uint64_t>(t0 + tq) * idx_n_heads) * kID)[c];
        } else {
            q_buf[u] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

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
        #pragma unroll
        for (uint32_t u = 0u; u < kQPerThr; ++u) {
            const uint32_t idx = tid + u * kThreads;
            const uint32_t tq = idx >> 4;
            const uint32_t c = idx & 15u;
            *reinterpret_cast<uint4*>(&sQ[tq * kID + swz_c(tq, c) * 8u]) = q_buf[u];
        }
        hix2_lds_barrier();

        if (h + 1u < idx_n_heads) {
            #pragma unroll
            for (uint32_t u = 0u; u < kQPerThr; ++u) {
                const uint32_t idx = tid + u * kThreads;
                const uint32_t tq = idx >> 4;
                const uint32_t c = idx & 15u;
                if (tq < ntok) {
                    q_buf[u] = reinterpret_cast<G_CPTR(uint4)>(
                        q_idx + (static_cast<uint64_t>(t0 + tq) * idx_n_heads + (h + 1u)) * kID)[c];
                } else {
                    q_buf[u] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }

        hix2_f32x8 s_acc[2] = {
            {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
            {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
        };
        #pragma nounroll
        for (uint32_t kt = 0u; kt < 8u; ++kt) {
            const uint32_t k_off = (kt ^ (k_row & 7u)) * 16u;
            const v4u32 k_lo = *reinterpret_cast<const v4u32*>(&sK[k_row * kID + k_off]);
            const v4u32 k_hi = *reinterpret_cast<const v4u32*>(&sK[k_row * kID + k_off + 8u]);
            const hix2_f16x16 k_frag = hix2_wmma_pack_f16x16(k_lo, k_hi);
            #pragma unroll
            for (uint32_t mt = 0u; mt < 2u; ++mt) {
                const uint32_t qr = mt * 16u + lane_rc;
                const uint32_t q_off = (kt ^ (qr & 7u)) * 16u;
                const v4u32 q_lo = *reinterpret_cast<const v4u32*>(&sQ[qr * kID + q_off]);
                const v4u32 q_hi = *reinterpret_cast<const v4u32*>(&sQ[qr * kID + q_off + 8u]);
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
        if (h + 1u < idx_n_heads) hix2_lds_barrier();
    }

    const uint32_t scratch_stride = hix2_qsa_u16_scratch_stride(seq_len_total, R);
    const uint32_t b = b0 + wave * 16u + col;
    G_PTR(uint16_t) scores_base = reinterpret_cast<G_PTR(uint16_t)>(scores_scratch_va);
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
                    hix2_nonneg_f32_to_u16(sum_relu[mt][i] * idx_scale);
            }
        }
    }
#else
    // RDNA2 in-LDS INT8 (v_dot4_i32_i8) BM=64 x BN=128 GEMM:
    // sK_i8[32][128] (16 KiB) + sQ_i8[32][64] (8 KiB) + sK_sc[128] (512 B) + sQ_sc[64] (256 B)
    // = 25,344 B LDS (2 CTAs/CU on gfx1030).
    constexpr uint32_t kK32 = kID >> 2; // 32 uint32 words per 128-dim vector
    __shared__ __attribute__((aligned(16))) uint32_t sK_i8[kK32][kBN];
    __shared__ __attribute__((aligned(16))) uint32_t sQ_i8[kK32][kBM];
    __shared__ __attribute__((aligned(16))) float sK_sc[kBN];
    __shared__ __attribute__((aligned(16))) float sQ_sc[kBM];

    const uint32_t wave = tid >> 5;   // 0..7
    const uint32_t lane = tid & 31u;  // 0..31
    const uint32_t row_w = lane >> 3; // 0..3 (4 rows per wave)
    const uint32_t seg = lane & 7u;   // 0..7 (16 FP16s = 4 u32 int8s per thread)
    const uint32_t sw_w = seg << 2;   // 0, 4, 8, ..., 28

    auto load_k_row = [&](uint32_t kb_idx, uint4& k0, uint4& k1) __attribute__((always_inline)) {
        const uint32_t b = b0 + kb_idx;
        if (b < n_vis_tile) {
            G_CPTR(uint4) kp = reinterpret_cast<G_CPTR(uint4)>(k_comp + static_cast<uint64_t>(b) * kID);
            k0 = kp[seg * 2u + 0u];
            k1 = kp[seg * 2u + 1u];
        } else {
            k0 = make_uint4(0u, 0u, 0u, 0u);
            k1 = make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto quant_stage_k = [&](uint32_t kb_idx, uint4 v0, uint4 v1) __attribute__((always_inline)) {
        float am = hix2_qsa_u4_amax_f16(v0, v1);
        am = fmaxf(am, hix2_qsa_dpp_row_xor_f32<4>(am));
        am = fmaxf(am, hix2_qsa_dpp_row_xor_f32<2>(am));
        am = fmaxf(am, hix2_qsa_dpp_row_xor_f32<1>(am));
        if (seg == 0u) sK_sc[kb_idx] = am * (1.0f / 127.0f);
        const float inv = (am > 0.0f) ? (127.0f * __builtin_amdgcn_rcpf(am)) : 0.0f;
        const uint32_t col = kb_idx ^ sw_w;
        sK_i8[seg * 4u + 0u][col] = hix2_qsa_pack_i8x4_f16x2(v0.x, v0.y, inv);
        sK_i8[seg * 4u + 1u][col] = hix2_qsa_pack_i8x4_f16x2(v0.z, v0.w, inv);
        sK_i8[seg * 4u + 2u][col] = hix2_qsa_pack_i8x4_f16x2(v1.x, v1.y, inv);
        sK_i8[seg * 4u + 3u][col] = hix2_qsa_pack_i8x4_f16x2(v1.z, v1.w, inv);
    };

    // Load & quantize all 128 K rows once per CTA (4 pipelined passes of 32 rows).
    const uint32_t kb_w = wave * 4u + row_w; // 0..31
    {
        uint4 k_a0, k_a1, k_b0, k_b1;
        load_k_row(kb_w, k_a0, k_a1);
        load_k_row(32u + kb_w, k_b0, k_b1);
        quant_stage_k(kb_w, k_a0, k_a1);
        load_k_row(64u + kb_w, k_a0, k_a1);
        quant_stage_k(32u + kb_w, k_b0, k_b1);
        load_k_row(96u + kb_w, k_b0, k_b1);
        quant_stage_k(64u + kb_w, k_a0, k_a1);
        quant_stage_k(96u + kb_w, k_b0, k_b1);
    }

    auto load_q_row = [&](uint32_t tq_idx, uint32_t h_idx, uint4& q0, uint4& q1) __attribute__((always_inline)) {
        if (tq_idx < ntok) {
            G_CPTR(uint4) qp = reinterpret_cast<G_CPTR(uint4)>(
                q_idx + (static_cast<uint64_t>(t0 + tq_idx) * idx_n_heads + h_idx) * kID);
            q0 = qp[seg * 2u + 0u];
            q1 = qp[seg * 2u + 1u];
        } else {
            q0 = make_uint4(0u, 0u, 0u, 0u);
            q1 = make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto quant_stage_q = [&](uint32_t tq_idx, uint4 v0, uint4 v1) __attribute__((always_inline)) {
        float am = hix2_qsa_u4_amax_f16(v0, v1);
        am = fmaxf(am, hix2_qsa_dpp_row_xor_f32<4>(am));
        am = fmaxf(am, hix2_qsa_dpp_row_xor_f32<2>(am));
        am = fmaxf(am, hix2_qsa_dpp_row_xor_f32<1>(am));
        if (seg == 0u) sQ_sc[tq_idx] = am * (1.0f / 127.0f);
        const float inv = (am > 0.0f) ? (127.0f * __builtin_amdgcn_rcpf(am)) : 0.0f;
        const uint32_t col = tq_idx ^ sw_w;
        sQ_i8[seg * 4u + 0u][col] = hix2_qsa_pack_i8x4_f16x2(v0.x, v0.y, inv);
        sQ_i8[seg * 4u + 1u][col] = hix2_qsa_pack_i8x4_f16x2(v0.z, v0.w, inv);
        sQ_i8[seg * 4u + 2u][col] = hix2_qsa_pack_i8x4_f16x2(v1.x, v1.y, inv);
        sQ_i8[seg * 4u + 3u][col] = hix2_qsa_pack_i8x4_f16x2(v1.z, v1.w, inv);
    };

    const uint32_t wm = wave >> 1;   // 0..3 (16 queries/wave)
    const uint32_t wn = wave & 1u;   // 0..1 (64 blocks/wave)
    const uint32_t lm = lane >> 3;   // 0..3 (4 queries/thread)
    const uint32_t ln = lane & 7u;   // 0..7 (8 contiguous blocks/thread)
    const uint32_t q_base = wm * 16u + lm * 4u;
    const uint32_t b_base = wn * 64u + ln * 8u; // 8 contiguous blocks -> one 16B store

    // Packed 2xFP16 non-negative accumulators (16 VGPRs instead of 32) with idx_scale folded into qsc.
    uint32_t sum_pk[4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) sum_pk[mi][p] = 0u;
    }

    const uint32_t q_row0 = kb_w;
    const uint32_t q_row1 = 32u + kb_w;

    #pragma nounroll
    for (uint32_t h = 0u; h < idx_n_heads; ++h) {
        {
            uint4 q0_a, q1_a, q0_b, q1_b;
            load_q_row(q_row0, h, q0_a, q1_a);
            load_q_row(q_row1, h, q0_b, q1_b);
            quant_stage_q(q_row0, q0_a, q1_a);
            quant_stage_q(q_row1, q0_b, q1_b);
        }
        hix2_lds_barrier();

        // Single-pass 4x8 sdot4_i8 accumulator with double-buffered LDS reads:
        // reads sQ once per head (instead of twice) and issues 32 sdot4s per 3 ds_read_b128s.
        // LDS (25.3 KB) already caps occupancy to 2 CTAs/CU (4w/simd), so <=128 VGPRs (8w/simd) is occupancy-neutral.
        int32_t id[4][8];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) id[mi][ni] = 0;
        }
        auto accum_4x8 = [&](uint4 qv, uint4 kv0, uint4 kv1) __attribute__((always_inline)) {
            const uint32_t qa[4] = {qv.x, qv.y, qv.z, qv.w};
            const uint32_t ka[8] = {kv0.x, kv0.y, kv0.z, kv0.w, kv1.x, kv1.y, kv1.z, kv1.w};
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    id[mi][ni] = sdot4_i8(static_cast<int32_t>(qa[mi]), static_cast<int32_t>(ka[ni]), id[mi][ni]);
                }
            }
        };
        const uint32_t b_hi = b_base + 4u;
        uint4 q4_a = *reinterpret_cast<const uint4*>(&sQ_i8[0][q_base]);
        uint4 k0_a = *reinterpret_cast<const uint4*>(&sK_i8[0][b_base]);
        uint4 k1_a = *reinterpret_cast<const uint4*>(&sK_i8[0][b_hi]);
        #pragma nounroll
        for (uint32_t kp = 0u; kp < kK32; kp += 2u) {
            const uint32_t sw_b = ((kp + 1u) >> 2) << 2;
            uint4 q4_b = *reinterpret_cast<const uint4*>(&sQ_i8[kp + 1u][q_base ^ sw_b]);
            uint4 k0_b = *reinterpret_cast<const uint4*>(&sK_i8[kp + 1u][b_base ^ sw_b]);
            uint4 k1_b = *reinterpret_cast<const uint4*>(&sK_i8[kp + 1u][b_hi ^ sw_b]);
            accum_4x8(q4_a, k0_a, k1_a);
            if (kp + 2u < kK32) {
                const uint32_t sw_a = ((kp + 2u) >> 2) << 2;
                q4_a = *reinterpret_cast<const uint4*>(&sQ_i8[kp + 2u][q_base ^ sw_a]);
                k0_a = *reinterpret_cast<const uint4*>(&sK_i8[kp + 2u][b_base ^ sw_a]);
                k1_a = *reinterpret_cast<const uint4*>(&sK_i8[kp + 2u][b_hi ^ sw_a]);
            }
            accum_4x8(q4_b, k0_b, k1_b);
        }
        const float4 qsc = *reinterpret_cast<const float4*>(&sQ_sc[q_base]);
        const float4 ksc0 = *reinterpret_cast<const float4*>(&sK_sc[b_base]);
        const float4 ksc1 = *reinterpret_cast<const float4*>(&sK_sc[b_hi]);
        const float qsa[4] = {qsc.x * idx_scale, qsc.y * idx_scale, qsc.z * idx_scale, qsc.w * idx_scale};
        const float ksa[8] = {ksc0.x, ksc0.y, ksc0.z, ksc0.w, ksc1.x, ksc1.y, ksc1.z, ksc1.w};
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            #pragma unroll
            for (int p2 = 0; p2 < 4; ++p2) {
                float c0, c1;
                hix2_unpack_h2_word(sum_pk[mi][p2], c0, c1);
                c0 += fmaxf(static_cast<float>(id[mi][p2 * 2 + 0]) * (qsa[mi] * ksa[p2 * 2 + 0]), 0.0f);
                c1 += fmaxf(static_cast<float>(id[mi][p2 * 2 + 1]) * (qsa[mi] * ksa[p2 * 2 + 1]), 0.0f);
                sum_pk[mi][p2] = hix2_nonneg_f32x2_to_u32_pk(c0, c1);
            }
        }
        if (h + 1u < idx_n_heads) hix2_lds_barrier();
    }

    const bool r_pow2 = (R & (R - 1u)) == 0u;
    const uint32_t r_shift = r_pow2 ? static_cast<uint32_t>(__builtin_ctz(R)) : 0u;
    const uint32_t scratch_stride = hix2_qsa_u16_scratch_stride(seq_len_total, R);
    const uint32_t base_mod16 = static_cast<uint32_t>(reinterpret_cast<uint64_t>(scores_scratch_va) & 15ull);
    G_PTR(uint16_t) scores_base = reinterpret_cast<G_PTR(uint16_t)>(scores_scratch_va);
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const uint32_t tq = q_base + static_cast<uint32_t>(mi);
        if (tq < ntok) {
            const uint32_t p = pos_start + t0 + tq;
            const uint32_t n_vis_q = r_pow2 ? ((p + 1u) >> r_shift) : ((p + 1u) / R);
            const uint32_t n_vis = (n_vis_q < n_vis_tot) ? n_vis_q : n_vis_tot;
            const uint32_t b_start = b0 + b_base;
            G_PTR(uint16_t) row_scores = scores_base + static_cast<uint64_t>(t0 + tq) * scratch_stride;
            if (b_start + 8u <= n_vis && base_mod16 == 0u) {
                __builtin_nontemporal_store(
                    v4u32{sum_pk[mi][0], sum_pk[mi][1], sum_pk[mi][2], sum_pk[mi][3]},
                    reinterpret_cast<G_PTR(v4u32)>(row_scores + b_start));
            } else if (b_start + 8u <= n_vis && (base_mod16 & 3u) == 0u) {
                G_PTR(uint32_t) row_u32 = reinterpret_cast<G_PTR(uint32_t)>(row_scores + b_start);
                row_u32[0] = sum_pk[mi][0];
                row_u32[1] = sum_pk[mi][1];
                row_u32[2] = sum_pk[mi][2];
                row_u32[3] = sum_pk[mi][3];
            } else {
                #pragma unroll
                for (int p2 = 0; p2 < 4; ++p2) {
                    const uint32_t b = b_start + static_cast<uint32_t>(p2) * 2u;
                    if (b < n_vis) row_scores[b] = static_cast<uint16_t>(sum_pk[mi][p2] & 0xFFFFu);
                    if (b + 1u < n_vis) row_scores[b + 1u] = static_cast<uint16_t>(sum_pk[mi][p2] >> 16);
                }
            }
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// Shared Register-Resident Sparse Tile Iterator (Zero LDS sp_st Barriers)
// ---------------------------------------------------------------------------

struct QsaPrefillSparseState {
    uint32_t sp_phase;
    uint32_t win_lo;
    uint32_t win_len;
    uint32_t s_off;
    uint32_t sp_pos;
    uint32_t n_buf;
    uint32_t split_rem;
    uint32_t tail_bi;
    uint32_t tail_ri;
    uint32_t tail_kp;
    uint64_t win_bitmap;
};

struct QsaPrefillParams {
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
};

template <bool HasKvRes = false>
__device__ __forceinline__ uint32_t hix2_qsa_resolve_rec_idx(
    const QsaPrefillParams& pm,
    uint32_t kp,
    uint64_t kv_res_va_in = 0ull) {
    const uint32_t block_size = pm.block_size;
    G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(pm.block_table_va);
    const uint64_t pool_recs = static_cast<uint64_t>(pm.num_kv_heads) * block_size;
    if constexpr (!HasKvRes) {
        if (__builtin_expect(block_size == 16u, 1)) {
            const uint32_t pb = blk_tbl[kp >> 4];
            return static_cast<uint32_t>(
                static_cast<uint64_t>(pb) * 2u * pool_recs +
                static_cast<uint64_t>(pm.kh) * 16u + (kp & 15u));
        }
        const uint32_t pb = blk_tbl[kp / block_size];
        const uint32_t ps = kp % block_size;
        return static_cast<uint32_t>(
            static_cast<uint64_t>(pb) * 2u * pool_recs +
            static_cast<uint64_t>(pm.kh) * block_size + ps);
    } else {
        uint32_t pb;
        uint32_t ps;
        if (__builtin_expect(block_size == 16u, 1)) {
            pb = blk_tbl[kp >> 4];
            ps = kp & 15u;
        } else {
            pb = blk_tbl[kp / block_size];
            ps = kp % block_size;
        }
        const uint32_t rlo = static_cast<uint32_t>(
            __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(kv_res_va_in)));
        const uint32_t rhi = static_cast<uint32_t>(
            __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(kv_res_va_in >> 32)));
        const uint64_t kv_res_va = (static_cast<uint64_t>(rhi) << 32) | static_cast<uint64_t>(rlo);
        if (__builtin_expect(kv_res_va != 0ull, 0)) {
            const int32_t m = reinterpret_cast<G_CPTR(int32_t)>(kv_res_va)[pb];
            pb = (m >= 0) ? static_cast<uint32_t>(m) : 0u;
        }
        return static_cast<uint32_t>(
            static_cast<uint64_t>(pb) * 2u * pool_recs +
            static_cast<uint64_t>(pm.kh) * block_size + ps);
    }
}

// Generic sparse union tile iterator parameterized by kBR (4 or 16), kThreads, kWinBlks, kStepBlks.
template <bool IsSplit, uint32_t kBR, uint32_t kBC, uint32_t kThreads, uint32_t kWinBlks, uint32_t kStepBlks, uint32_t kWaves, bool FastR4B16 = false, bool HasKvRes = false, typename MaskT>
__device__ __forceinline__ uint32_t hix2_qsa_next_sparse_tile(
    const QsaPrefillParams& pm,
    QsaPrefillSparseState& st_lds,
    uint32_t* s_blk_mask_u32,
    uint32_t* s_comp_blk,
    uint32_t* s_kp,
    MaskT* s_km,
    uint32_t* s_wave_scan,
    uint32_t* s_tail_sel,
    uint32_t tid,
    uint32_t chunk_br_cap = kBR,
    uint64_t kv_res_va = 0ull) {
    QsaPrefillSparseState st = st_lds;
    uint64_t* wbm_ptr = &st_lds.win_bitmap;
    constexpr uint32_t kBlksPerThr = kStepBlks / kThreads;
    constexpr uint32_t kBitsPerBlk = (kBR <= 4u) ? 4u : ((kBR <= 8u) ? 8u : 16u);
    constexpr uint32_t kBlksPerU32 = 32u / kBitsPerBlk;
    constexpr uint32_t kMaskVal = (1u << kBitsPerBlk) - 1u;

    const uint32_t t0 = pm.t0;
    const uint32_t m_tokens = pm.m_tokens;
    const uint32_t ntok = (m_tokens - t0 < chunk_br_cap) ? (m_tokens - t0) : chunk_br_cap;
    const uint32_t pos_start = pm.pos_start;
    const uint32_t seq_len_total = pm.seq_len_total;
    const uint32_t p_first = pos_start + t0;
    const uint32_t p_last = p_first + ntok - 1u;
    const uint32_t hi_all = (p_last + 1u < seq_len_total) ? (p_last + 1u) : seq_len_total;
    const uint32_t R = (pm.compress_ratio > 0u) ? pm.compress_ratio : 1u;
    const bool r_pow2 = (R & (R - 1u)) == 0u;
    const uint32_t r_shift = r_pow2 ? static_cast<uint32_t>(__builtin_ctz(R)) : 0u;
    const uint32_t n_vis_tot = seq_len_total / R;
    const uint32_t n_vis_q0 = r_pow2 ? ((p_first + 1u) >> r_shift) : ((p_first + 1u) / R);
    const uint32_t n_vis_first = (n_vis_q0 < n_vis_tot) ? n_vis_q0 : n_vis_tot;
    const uint32_t bc_blks = (R <= kBC) ? (kBC / R) : 1u;
    const uint32_t max_sel_blocks = pm.max_sel_blocks;
    const uint32_t num_splits = pm.num_splits;
    const uint32_t sp = pm.sp;
    const uint64_t sel_blocks_va = pm.sel_blocks_va;
    const uint64_t sel_counts_va = pm.sel_counts_va;

    uint32_t out_cnt = 0u;
    while (st.sp_phase < 4u) {
        if (st.sp_phase == 0u) {
            if (st.win_lo >= n_vis_first) {
                st.sp_phase = 3u;
                continue;
            }
            const uint32_t win_rem = n_vis_first - st.win_lo;
            st.win_len = (win_rem < kWinBlks) ? win_rem : kWinBlks;
            const uint32_t win_u32 = (st.win_len + kBlksPerU32 - 1u) / kBlksPerU32;
            for (uint32_t i = tid; i < win_u32; i += kThreads) {
                s_blk_mask_u32[i] = 0u;
            }
            if (st.win_lo == 0u && tid == 0u) *wbm_ptr = 1ull;
            hix2_lds_barrier();

            uint32_t wmask_lo = 0u;
            uint32_t wmask_hi = 0u;
            auto mark_blk = [&](uint32_t b, uint32_t tq) {
                if (b >= st.win_lo && b < st.win_lo + st.win_len) {
                    const uint32_t loc = b - st.win_lo;
                    atomicOr(&s_blk_mask_u32[loc / kBlksPerU32], (1u << tq) << ((loc % kBlksPerU32) * kBitsPerBlk));
                } else if (st.win_lo == 0u && b < n_vis_first) {
                    const uint32_t widx = b / kWinBlks;
                    if (widx < 32u) wmask_lo |= (1u << widx);
                    else if (widx < 63u) wmask_hi |= (1u << (widx - 32u));
                    else wmask_hi |= (1u << 31);
                } else if (st.win_lo == 0u && b >= n_vis_first) {
                    const uint32_t bo = b - n_vis_first;
                    if constexpr (kBR <= 4u) {
                        if (bo < 4u) atomicOr(&s_tail_sel[0], (1u << tq) << (bo * 8u));
                    } else {
                        if (bo < 16u) atomicOr(&s_tail_sel[bo >> 1], (1u << tq) << ((bo & 1u) * 16u));
                    }
                }
            };

            if constexpr (kThreads >= 256u) {
                const uint32_t half_id = tid >> 7;
                const uint32_t half_tid = tid & 127u;
                const uint32_t half_stride = 128u;
                for (uint32_t tq_base = 0u; tq_base < ntok; tq_base += 2u) {
                    const uint32_t tq = tq_base + half_id;
                    if (tq < ntok && half_id < 2u) {
                        const uint32_t t_abs = t0 + tq;
                        const uint32_t n_sel_tq = reinterpret_cast<G_CPTR(uint32_t)>(sel_counts_va)[t_abs];
                        G_CPTR(uint32_t) sb_tq = reinterpret_cast<G_CPTR(uint32_t)>(sel_blocks_va) +
                                                 static_cast<uint64_t>(t_abs) * max_sel_blocks;
                        const bool aligned4 = ((reinterpret_cast<uint64_t>(sb_tq) & 15ull) == 0ull);
                        uint32_t vec_end = 0u;
                        if (aligned4) {
                            const uint32_t n_v4 = n_sel_tq >> 2;
                            G_CPTR(uint4) sb4 = reinterpret_cast<G_CPTR(uint4)>(sb_tq);
                            for (uint32_t i4 = half_tid; i4 < n_v4; i4 += half_stride) {
                                const uint4 v = sb4[i4];
                                mark_blk(v.x, tq);
                                mark_blk(v.y, tq);
                                mark_blk(v.z, tq);
                                mark_blk(v.w, tq);
                            }
                            vec_end = n_v4 << 2;
                        }
                        for (uint32_t i = vec_end + half_tid; i < n_sel_tq; i += half_stride) {
                            mark_blk(sb_tq[i], tq);
                        }
                    }
                }
            } else {
                for (uint32_t tq = 0u; tq < ntok; ++tq) {
                    const uint32_t t_abs = t0 + tq;
                    const uint32_t n_sel_tq = reinterpret_cast<G_CPTR(uint32_t)>(sel_counts_va)[t_abs];
                    G_CPTR(uint32_t) sb_tq = reinterpret_cast<G_CPTR(uint32_t)>(sel_blocks_va) +
                                             static_cast<uint64_t>(t_abs) * max_sel_blocks;
                    const bool aligned4 = ((reinterpret_cast<uint64_t>(sb_tq) & 15ull) == 0ull);
                    uint32_t vec_end = 0u;
                    if (aligned4) {
                        const uint32_t n_v4 = n_sel_tq >> 2;
                        G_CPTR(uint4) sb4 = reinterpret_cast<G_CPTR(uint4)>(sb_tq);
                        for (uint32_t i4 = tid; i4 < n_v4; i4 += kThreads) {
                            const uint4 v = sb4[i4];
                            mark_blk(v.x, tq);
                            mark_blk(v.y, tq);
                            mark_blk(v.z, tq);
                            mark_blk(v.w, tq);
                        }
                        vec_end = n_v4 << 2;
                    }
                    for (uint32_t i = vec_end + tid; i < n_sel_tq; i += kThreads) {
                        mark_blk(sb_tq[i], tq);
                    }
                }
            }
            if (st.win_lo == 0u) {
                wmask_lo |= hix2_shfl_xor_u32<1>(wmask_lo);
                wmask_lo |= hix2_shfl_xor_u32<2>(wmask_lo);
                wmask_lo |= hix2_shfl_xor_u32<4>(wmask_lo);
                wmask_lo |= hix2_shfl_xor_u32<8>(wmask_lo);
                wmask_lo |= hix2_shfl_xor_u32<16>(wmask_lo);
                wmask_hi |= hix2_shfl_xor_u32<1>(wmask_hi);
                wmask_hi |= hix2_shfl_xor_u32<2>(wmask_hi);
                wmask_hi |= hix2_shfl_xor_u32<4>(wmask_hi);
                wmask_hi |= hix2_shfl_xor_u32<8>(wmask_hi);
                wmask_hi |= hix2_shfl_xor_u32<16>(wmask_hi);
                if ((tid & 31u) == 0u) {
                    if (wmask_lo != 0u) atomicOr(reinterpret_cast<uint32_t*>(wbm_ptr), wmask_lo);
                    if (wmask_hi != 0u) atomicOr(reinterpret_cast<uint32_t*>(wbm_ptr) + 1, wmask_hi);
                }
            }
            hix2_lds_barrier();
            if (st.win_lo == 0u) st.win_bitmap = *wbm_ptr;
            st.s_off = 0u;
            st.sp_phase = 1u;
        } else if (st.sp_phase == 1u) {
            if (st.s_off >= st.win_len) {
                uint32_t next_w = st.win_lo / kWinBlks + 1u;
                while (next_w < 63u && ((st.win_bitmap >> next_w) & 1ull) == 0ull) ++next_w;
                st.win_lo = next_w * kWinBlks;
                st.sp_phase = (st.win_lo < n_vis_first) ? 0u : 3u;
                continue;
            }
            const uint32_t b_base = st.s_off + tid * kBlksPerThr;
            uint32_t local_cnt = 0u;
            uint32_t p0 = 0u;
            uint32_t p1 = 0u;
            #pragma unroll
            for (uint32_t k = 0u; k < kBlksPerThr; ++k) {
                const uint32_t b_loc = b_base + k;
                if (b_loc < st.win_len) {
                    const uint32_t m =
                        (s_blk_mask_u32[b_loc / kBlksPerU32] >> ((b_loc % kBlksPerU32) * kBitsPerBlk)) & kMaskVal;
                    if (m != 0u) {
                        const uint32_t val = ((st.win_lo + b_loc) << kBitsPerBlk) | m;
                        if (local_cnt == 0u) p0 = val;
                        else p1 = val;
                        ++local_cnt;
                    }
                }
            }
            uint32_t step_tot = 0u;
            const uint32_t pos_out = hix2_qwen4_block_exc_scan_u32<kWaves>(
                local_cnt, tid, s_wave_scan, &step_tot);
            if (local_cnt > 0u) s_comp_blk[st.n_buf + pos_out] = p0;
            if constexpr (kBlksPerThr > 1u) {
                if (local_cnt > 1u) s_comp_blk[st.n_buf + pos_out + 1u] = p1;
            }
            st.n_buf += step_tot;
            if (step_tot > 0u) hix2_lds_barrier();
            st.s_off += kStepBlks;
            st.sp_pos = 0u;
            st.sp_phase = (R * bc_blks == kBC) ? 2u : 1u;
            if (R * bc_blks != kBC && st.s_off >= st.win_len) {
                st.sp_phase = 3u;
            }
        } else if (st.sp_phase == 2u) {
            if (st.sp_pos + bc_blks <= st.n_buf) {
                const bool take = !IsSplit || (st.split_rem == sp);
                if (take) {
                    if constexpr (FastR4B16) {
                        if ((!HasKvRes || kv_res_va == 0ull) && R == 4u && pm.block_size == 16u && bc_blks == 8u && kBC == 32u) {
                            if (tid < 8u) {
                                const uint32_t entry = s_comp_blk[st.sp_pos + tid];
                                const uint32_t b_id = entry >> kBitsPerBlk;
                                const uint32_t pb = reinterpret_cast<G_CPTR(uint32_t)>(pm.block_table_va)[b_id >> 2];
                                const uint64_t pool_recs = static_cast<uint64_t>(pm.num_kv_heads) * 16ull;
                                const uint32_t rec0 = static_cast<uint32_t>(
                                    static_cast<uint64_t>(pb) * 2u * pool_recs +
                                    static_cast<uint64_t>(pm.kh) * 16u + ((b_id & 3u) << 2));
                                *reinterpret_cast<uint4*>(&s_kp[tid * 4u]) =
                                    make_uint4(rec0, rec0 + 1u, rec0 + 2u, rec0 + 3u);
                                const uint32_t m = entry & kMaskVal;
                                if constexpr (sizeof(MaskT) == 2u) {
                                    const uint32_t m2 = m | (m << 16);
                                    *reinterpret_cast<uint2*>(&s_km[tid * 4u]) = make_uint2(m2, m2);
                                } else {
                                    const uint32_t m4 = m | (m << 8) | (m << 16) | (m << 24);
                                    *reinterpret_cast<uint32_t*>(&s_km[tid * 4u]) = m4;
                                }
                            }
                        } else if (tid < kBC) {
                            const uint32_t bi = r_pow2 ? (tid >> r_shift) : (tid / R);
                            const uint32_t ri = r_pow2 ? (tid & (R - 1u)) : (tid - bi * R);
                            const uint32_t entry = s_comp_blk[st.sp_pos + bi];
                            const uint32_t kp_base = r_pow2 ? ((entry >> kBitsPerBlk) << r_shift) : ((entry >> kBitsPerBlk) * R);
                            s_kp[tid] = hix2_qsa_resolve_rec_idx<HasKvRes>(pm, kp_base + ri, kv_res_va);
                            s_km[tid] = static_cast<MaskT>(entry & kMaskVal);
                        }
                    } else if (tid < kBC) {
                        const uint32_t bi = r_pow2 ? (tid >> r_shift) : (tid / R);
                        const uint32_t ri = r_pow2 ? (tid & (R - 1u)) : (tid - bi * R);
                        const uint32_t entry = s_comp_blk[st.sp_pos + bi];
                        const uint32_t kp_base = r_pow2 ? ((entry >> kBitsPerBlk) << r_shift) : ((entry >> kBitsPerBlk) * R);
                        s_kp[tid] = hix2_qsa_resolve_rec_idx<HasKvRes>(pm, kp_base + ri, kv_res_va);
                        s_km[tid] = static_cast<MaskT>(entry & kMaskVal);
                    }
                }
                st.sp_pos += bc_blks;
                if constexpr (IsSplit) {
                    const uint32_t next_rem = st.split_rem + 1u;
                    st.split_rem = (next_rem == num_splits) ? 0u : next_rem;
                } else {
                    ++st.split_rem;
                }
                if (take) {
                    out_cnt = kBC;
                    break;
                }
            } else {
                const uint32_t rem_b = st.n_buf - st.sp_pos;
                if (st.sp_pos > 0u) {
                    uint32_t tmp_b = 0u;
                    if (tid < rem_b) tmp_b = s_comp_blk[st.sp_pos + tid];
                    hix2_lds_barrier();
                    if (tid < rem_b) s_comp_blk[tid] = tmp_b;
                    st.n_buf = rem_b;
                    hix2_lds_barrier();
                }
                st.sp_phase = 1u;
            }
        } else {
            uint32_t k_cnt = 0u;
            uint32_t my_kp = 0u;
            MaskT my_km = 0u;
            while (st.tail_bi < st.n_buf && k_cnt < kBC) {
                const uint32_t entry = s_comp_blk[st.tail_bi];
                const uint32_t b_id = entry >> kBitsPerBlk;
                const MaskT b_mask = static_cast<MaskT>(entry & kMaskVal);
                if (tid == k_cnt) {
                    my_kp = b_id * R + st.tail_ri;
                    my_km = b_mask;
                }
                ++k_cnt;
                ++st.tail_ri;
                if (st.tail_ri == R) {
                    st.tail_ri = 0u;
                    ++st.tail_bi;
                }
            }
            while (st.tail_kp < hi_all && k_cnt < kBC) {
                const uint32_t kp = st.tail_kp++;
                uint32_t m_kp = 0u;
                const uint32_t b_kp = r_pow2 ? (kp >> r_shift) : (kp / R);
                const uint32_t b_off = b_kp - n_vis_first;
                for (uint32_t tq = 0u; tq < ntok; ++tq) {
                    const uint32_t p_tq = pos_start + t0 + tq;
                    const uint32_t causal_end_tq = (p_tq + 1u < seq_len_total) ? (p_tq + 1u) : seq_len_total;
                    const uint32_t tail_start_tq = (r_pow2 ? ((p_tq + 1u) >> r_shift) : ((p_tq + 1u) / R)) * R;
                    bool in_sel = false;
                    if constexpr (kBR <= 4u) {
                        in_sel = (b_off < 4u) && (((s_tail_sel[0] >> (b_off * 8u + tq)) & 1u) != 0u);
                    } else {
                        in_sel = (b_off < 16u) && (((s_tail_sel[b_off >> 1] >> ((b_off & 1u) * 16u + tq)) & 1u) != 0u);
                    }
                    if (kp < causal_end_tq && (kp >= tail_start_tq || in_sel)) {
                        m_kp |= (1u << tq);
                    }
                }
                if (m_kp != 0u) {
                    if (tid == k_cnt) {
                        my_kp = kp;
                        my_km = static_cast<MaskT>(m_kp);
                    }
                    ++k_cnt;
                }
            }
            if (st.tail_bi >= st.n_buf && st.tail_kp >= hi_all) st.sp_phase = 4u;
            if (k_cnt > 0u) {
                const bool take = !IsSplit || (st.split_rem == sp);
                if constexpr (IsSplit) {
                    const uint32_t next_rem = st.split_rem + 1u;
                    st.split_rem = (next_rem == num_splits) ? 0u : next_rem;
                } else {
                    ++st.split_rem;
                }
                if (take) {
                    if (tid < k_cnt) {
                        s_kp[tid] = hix2_qsa_resolve_rec_idx<HasKvRes>(pm, my_kp, kv_res_va);
                        s_km[tid] = my_km;
                    }
                    out_cnt = k_cnt;
                    break;
                }
            }
        }
    }
    if (out_cnt > 0u) {
        hix2_lds_barrier();
        if (tid == 0u) st_lds = st;
    }
    return out_cnt;
}

// ---------------------------------------------------------------------------
// Optimized BR=4 QSA Prefill (100% ABI & Launch-Geometry Compatible)
// ---------------------------------------------------------------------------

struct alignas(16) QsaPrefillBr4Lds {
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
    static constexpr uint32_t kThreads = 128u;
    static constexpr uint32_t kVtStride = 40u;
    static constexpr uint32_t kPStride = 40u;
#else
    static constexpr uint32_t kWaves = 8u;
    static constexpr uint32_t kThreads = 256u;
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
    QsaPrefillParams params;
    QsaPrefillSparseState sp_st;
    uint64_t kv_res_va;
};

template <bool IsSplit, bool IsFp16>
__device__ __forceinline__ void hix2_qsa_prefill_br4_core(
    QsaPrefillBr4Lds& s_lds) {
    const QsaPrefillParams& pm = s_lds.params;
    constexpr bool is_fp16 = IsFp16;
    constexpr uint32_t kBR = QsaPrefillBr4Lds::kBR;
    constexpr uint32_t kBC = QsaPrefillBr4Lds::kBC;
    constexpr uint32_t kG = QsaPrefillBr4Lds::kG;
    constexpr uint32_t kD = QsaPrefillBr4Lds::kD;
    constexpr uint32_t kRows = QsaPrefillBr4Lds::kRows;
    constexpr uint32_t kQKStride = QsaPrefillBr4Lds::kQKStride;
    constexpr uint32_t kKHalfStride = QsaPrefillBr4Lds::kKHalfStride;
    constexpr uint32_t kThreads = QsaPrefillBr4Lds::kThreads;
    constexpr float kLn2 = 0.6931471805599453f;
#if defined(HIX2_RDNA3)
    constexpr uint32_t kVtStride = QsaPrefillBr4Lds::kVtStride;
    constexpr uint32_t kPStride = QsaPrefillBr4Lds::kPStride;
    auto& sKV = s_lds.sKV;
    auto& s_mx = s_lds.s_mx;
    auto& s_lsum = s_lds.s_lsum;
#else
    constexpr uint32_t kVHalfStride = QsaPrefillBr4Lds::kVHalfStride;
    auto& sKV = s_lds.sKV;
#endif
    auto& sQ = s_lds.sQ;
    auto& s_q_sum = s_lds.s_q_sum;
    auto& s_kp = s_lds.s_kp;
    auto& s_km = s_lds.s_km;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gqa = pm.num_q_heads / pm.num_kv_heads;
    const uint32_t ntok = (pm.m_tokens - pm.t0 < kBR) ? (pm.m_tokens - pm.t0) : kBR;
    const uint64_t pool_recs = static_cast<uint64_t>(pm.num_kv_heads) * pm.block_size;
    const float attn_scale_l2 = pm.attn_scale * HIX2_LOG2E;
    G_CPTR(uint8_t) kv_pool_bytes = reinterpret_cast<G_CPTR(uint8_t)>(pm.kv_pool_va);

    // 1. Load Q[ntok][gqa][256] into sQ[32][264]
    {
        G_CPTR(uint16_t) q_base = reinterpret_cast<G_CPTR(uint16_t)>(pm.q_va);
        for (uint32_t idx = tid; idx < kRows * 32u; idx += kThreads) {
            const uint32_t r = idx >> 5;
            const uint32_t c = idx & 31u;
            const uint32_t tq = r >> 3;
            const uint32_t g = r & 7u;
            const uint32_t h = pm.kh * gqa + g;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (tq < ntok && g < gqa) {
                qv = reinterpret_cast<G_CPTR(uint4)>(
                    q_base + (static_cast<uint64_t>(pm.t0 + tq) * pm.num_q_heads + h) * kD)[c];
            }
            *reinterpret_cast<uint4*>(&sQ[r * kQKStride + c * 8u]) = qv;
        }
    }

    if constexpr (!is_fp16) {
        hix2_lds_barrier();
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
    if (pm.use_sparse == 0u) {
        const uint32_t p_first = pm.pos_start + pm.t0;
        const uint32_t hi_all = (p_first + ntok < pm.seq_len_total) ? (p_first + ntok) : pm.seq_len_total;
        const uint32_t n_tiles_dense = (hi_all + kBC - 1u) / kBC;
        dense_tile = IsSplit ? ((pm.sp * n_tiles_dense) / pm.num_splits) : 0u;
        dense_hi = IsSplit ? (((pm.sp + 1u) * n_tiles_dense) / pm.num_splits) : n_tiles_dense;
    } else {
        if (tid == 0u) s_lds.s_tail_sel_u32 = 0u;
        hix2_lds_barrier();
        const uint32_t p_first = pm.pos_start + pm.t0;
        const uint32_t R = (pm.compress_ratio > 0u) ? pm.compress_ratio : 1u;
        const uint32_t n_vis_tot = pm.seq_len_total / R;
        const uint32_t n_vis_q0 = (p_first + 1u) / R;
        const uint32_t n_vis_first = (n_vis_q0 < n_vis_tot) ? n_vis_q0 : n_vis_tot;
        if (n_vis_first == 0u) {
            for (uint32_t tq = 0u; tq < ntok; ++tq) {
                const uint32_t t_abs = pm.t0 + tq;
                const uint32_t n_sel_tq = reinterpret_cast<G_CPTR(uint32_t)>(pm.sel_counts_va)[t_abs];
                G_CPTR(uint32_t) sb_tq = reinterpret_cast<G_CPTR(uint32_t)>(pm.sel_blocks_va) +
                                         static_cast<uint64_t>(t_abs) * pm.max_sel_blocks;
                for (uint32_t i = tid; i < n_sel_tq; i += kThreads) {
                    const uint32_t b = sb_tq[i];
                    if (b < 4u) {
                        atomicOr(&s_lds.s_tail_sel_u32, (1u << tq) << (b * 8u));
                    }
                }
            }
            hix2_lds_barrier();
            if (tid == 0u) s_lds.sp_st.sp_phase = 3u;
            hix2_lds_barrier();
        }
    }

    while (true) {
        uint32_t tile_n = 0u;
        if (pm.use_sparse == 0u) {
            if (dense_tile < dense_hi) {
                const uint32_t p_first = pm.pos_start + pm.t0;
                const uint32_t hi_all = (p_first + ntok < pm.seq_len_total) ? (p_first + ntok) : pm.seq_len_total;
                const uint8_t full_mask = static_cast<uint8_t>((1u << ntok) - 1u);
                const uint32_t n0 = dense_tile * kBC;
                const uint32_t rem = hi_all - n0;
                tile_n = (rem < kBC) ? rem : kBC;
                if (tid < tile_n) {
                    const uint32_t kp = n0 + tid;
                    s_kp[tid] = hix2_qsa_resolve_rec_idx<true>(pm, kp, s_lds.kv_res_va);
                    uint8_t m_kp = 0u;
                    if (n0 + kBC - 1u <= p_first && n0 + kBC <= pm.seq_len_total) {
                        m_kp = full_mask;
                    } else {
                        for (uint32_t tq = 0u; tq < ntok; ++tq) {
                            const uint32_t p_tq = pm.pos_start + pm.t0 + tq;
                            if (kp <= p_tq && kp < pm.seq_len_total) m_kp |= static_cast<uint8_t>(1u << tq);
                        }
                    }
                    s_km[tid] = m_kp;
                }
                ++dense_tile;
            }
        } else {
            tile_n = hix2_qsa_next_sparse_tile<
                IsSplit,
                QsaPrefillBr4Lds::kBR,
                QsaPrefillBr4Lds::kBC,
                QsaPrefillBr4Lds::kThreads,
                QsaPrefillBr4Lds::kWinBlks,
                QsaPrefillBr4Lds::kStepBlks,
                QsaPrefillBr4Lds::kWaves,
                false,
                true>(
                pm, s_lds.sp_st, s_lds.s_blk_mask_u32, s_lds.s_comp_blk, s_kp, s_km, s_lds.s_wave_scan,
                &s_lds.s_tail_sel_u32, tid, QsaPrefillBr4Lds::kBR, s_lds.kv_res_va);
        }
        if (tile_n == 0u) break;
        if (pm.use_sparse == 0u) hix2_lds_barrier();

#if defined(HIX2_RDNA3)
        hix2_f32x8 s_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const uint32_t q_row = wg_m * 16u + lane_rc;
        const uint32_t k_row = wg_kn * 16u + lane_rc;
        const uint32_t key_j = wg_kn * 16u + col;
        {
            const uint32_t key = tid >> 2;
            const uint32_t grp_loc = tid & 3u;
            const bool k_valid = (key < tile_n);
            const uint64_t k_rec_idx = k_valid ? static_cast<uint64_t>(s_kp[key]) : 0ull;

            uint4 k_pf0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 k_pf1 = make_uint4(0u, 0u, 0u, 0u);
            uint4 k_pf2 = make_uint4(0u, 0u, 0u, 0u);
            uint4 k_pf3 = make_uint4(0u, 0u, 0u, 0u);
            uint4 k_i8_pf0 = make_uint4(0u, 0u, 0u, 0u), k_i8_pf1 = make_uint4(0u, 0u, 0u, 0u);
            uint32_t km_pf = 0u;
            auto prefetch_k_half = [&](uint32_t dh) __attribute__((always_inline)) {
                if constexpr (is_fp16) {
                    if (k_valid) {
                        G_CPTR(uint4) k4 = reinterpret_cast<G_CPTR(uint4)>(
                            kv_pool_bytes + k_rec_idx * 512ull + dh * 256ull + grp_loc * 64ull);
                        k_pf0 = k4[0];
                        k_pf1 = k4[1];
                        k_pf2 = k4[2];
                        k_pf3 = k4[3];
                    } else {
                        k_pf0 = make_uint4(0u, 0u, 0u, 0u);
                        k_pf1 = make_uint4(0u, 0u, 0u, 0u);
                        k_pf2 = make_uint4(0u, 0u, 0u, 0u);
                        k_pf3 = make_uint4(0u, 0u, 0u, 0u);
                    }
                } else {
                    if (k_valid) {
                        G_CPTR(uint8_t) k_rec = kv_pool_bytes + k_rec_idx * 288ull;
                        const uint32_t grp = dh * 4u + grp_loc;
                        km_pf = *reinterpret_cast<G_CPTR(uint32_t)>(k_rec + 256u + grp * 4u);
                        G_CPTR(uint4) k4 = reinterpret_cast<G_CPTR(uint4)>(k_rec + grp * 32u);
                        k_i8_pf0 = k4[0];
                        k_i8_pf1 = k4[1];
                    } else {
                        km_pf = 0u;
                        k_i8_pf0 = make_uint4(0u, 0u, 0u, 0u);
                        k_i8_pf1 = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            };
            auto stage_k_half = [&]() __attribute__((always_inline)) {
                if constexpr (is_fp16) {
                    uint4* dst = reinterpret_cast<uint4*>(&sKV.sK_half[key * kKHalfStride + grp_loc * 32u]);
                    dst[0] = k_pf0;
                    dst[1] = k_pf1;
                    dst[2] = k_pf2;
                    dst[3] = k_pf3;
                } else {
                    sKV.s_k_meta[key][grp_loc] = km_pf;
                    v4u32* dst = reinterpret_cast<v4u32*>(&sKV.sK_half[key * kKHalfStride + grp_loc * 32u]);
                    dst[0] = hix2_qwen4_i8x8_to_fp16x8(make_uint2(k_i8_pf0.x, k_i8_pf0.y));
                    dst[1] = hix2_qwen4_i8x8_to_fp16x8(make_uint2(k_i8_pf0.z, k_i8_pf0.w));
                    dst[2] = hix2_qwen4_i8x8_to_fp16x8(make_uint2(k_i8_pf1.x, k_i8_pf1.y));
                    dst[3] = hix2_qwen4_i8x8_to_fp16x8(make_uint2(k_i8_pf1.z, k_i8_pf1.w));
                }
            };

            prefetch_k_half(0u);
            #pragma nounroll
            for (uint32_t d_half = 0u; d_half < 2u; ++d_half) {
                stage_k_half();
                hix2_lds_barrier();
                if (d_half == 0u) prefetch_k_half(1u);

                if constexpr (is_fp16) {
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
                hix2_lds_barrier();
            }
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
        hix2_lds_barrier();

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
                o_acc0[i] *= o_scale; o_acc1[i] *= o_scale;
                o_acc2[i] *= o_scale; o_acc3[i] *= o_scale;
                o_acc4[i] *= o_scale; o_acc5[i] *= o_scale;
                o_acc6[i] *= o_scale; o_acc7[i] *= o_scale;
            }
            const uint16_t p_hi = hix2_f2h_bits(p);
            if constexpr (is_fp16) {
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
        hix2_lds_barrier();

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t rr = wg_m * 16u + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
            l_run[i] += s_lsum[rr][0] + s_lsum[rr][1];
        }

        if constexpr (is_fp16) {
            auto load_v_qtr = [&](uint32_t kidx, uint32_t ch64) __attribute__((always_inline)) -> uint2 {
                if (kidx >= tile_n) return make_uint2(0u, 0u);
                const uint64_t rec_idx = static_cast<uint64_t>(s_kp[kidx]) + pool_recs;
                G_CPTR(uint2) vp = reinterpret_cast<G_CPTR(uint2)>(kv_pool_bytes + rec_idx * 512ull + ch64 * 128ull);
                return vp[cc];
            };
            const uint32_t ka = ((tp & 3u) * 2u) + ((tp >> 2) * 16u);
            uint2 va0 = load_v_qtr(ka, 0u);
            uint2 va1 = load_v_qtr(ka + 1u, 0u);
            uint2 vb0 = load_v_qtr(ka + 8u, 0u);
            uint2 vb1 = load_v_qtr(ka + 9u, 0u);
            #pragma nounroll
            for (uint32_t chunk64 = 0u; chunk64 < 4u; ++chunk64) {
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
                hix2_lds_barrier();
                if (chunk64 + 1u < 4u) {
                    va0 = load_v_qtr(ka, chunk64 + 1u);
                    va1 = load_v_qtr(ka + 1u, chunk64 + 1u);
                    vb0 = load_v_qtr(ka + 8u, chunk64 + 1u);
                    vb1 = load_v_qtr(ka + 9u, chunk64 + 1u);
                }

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
                    loc_acc0 = hix2_wmma_f32_f16(p_frag, hix2_wmma_pack_f16x16(v0_lo, v0_hi), loc_acc0);
                    const uint32_t d_row1 = wg_kn * 32u + 16u + lane_rc;
                    const v4u32 v1_lo = *reinterpret_cast<const v4u32*>(&sKV.sVt_64[d_row1 * kVtStride + ki * 16u]);
                    const v4u32 v1_hi = *reinterpret_cast<const v4u32*>(&sKV.sVt_64[d_row1 * kVtStride + ki * 16u + 8u]);
                    loc_acc1 = hix2_wmma_f32_f16(p_frag, hix2_wmma_pack_f16x16(v1_lo, v1_hi), loc_acc1);
                    __builtin_amdgcn_sched_barrier(0);
                }
                switch (chunk64) {
                    case 0u: o_acc0 += loc_acc0; o_acc1 += loc_acc1; break;
                    case 1u: o_acc2 += loc_acc0; o_acc3 += loc_acc1; break;
                    case 2u: o_acc4 += loc_acc0; o_acc5 += loc_acc1; break;
                    default: o_acc6 += loc_acc0; o_acc7 += loc_acc1; break;
                }
                hix2_lds_barrier();
            }
        } else {
            // Coalesced uint4 loads: 4 threads per key load 2 consecutive 32-byte groups at once
            // (1 uint4 per thread covers 16B = half of a group; 2 uint4s load 2 groups in 1 shot).
            const uint32_t k_pair = tid >> 3;
            const uint32_t seg = tid & 7u;
            const bool k0_ok = (2u * k_pair) < tile_n;
            const bool k1_ok = (2u * k_pair + 1u) < tile_n;
            const uint64_t r0 = k0_ok ? (static_cast<uint64_t>(s_kp[2u * k_pair]) + pool_recs) : 0ull;
            const uint64_t r1 = k1_ok ? (static_cast<uint64_t>(s_kp[2u * k_pair + 1u]) + pool_recs) : 0ull;
            G_CPTR(uint8_t) vr0 = kv_pool_bytes + r0 * 288ull;
            G_CPTR(uint8_t) vr1 = kv_pool_bytes + r1 * 288ull;

            uint4 v0_4 = make_uint4(0u, 0u, 0u, 0u);
            uint4 v1_4 = make_uint4(0u, 0u, 0u, 0u);
            uint32_t m0_a = 0u, m0_b = 0u, m1_a = 0u, m1_b = 0u;
            const uint32_t grp_pair_seg = seg & 3u; // 0..3 within 64B (2 groups)
            const uint32_t which_grp = seg >> 2;    // 0 or 1 within pair
            auto fetch_v_pair = [&](uint32_t gp) __attribute__((always_inline)) {
                if (k0_ok) {
                    v0_4 = reinterpret_cast<G_CPTR(uint4)>(vr0 + gp * 64u)[grp_pair_seg];
                    m0_a = *reinterpret_cast<G_CPTR(uint32_t)>(vr0 + 256u + (gp * 2u + which_grp) * 4u);
                } else {
                    v0_4 = make_uint4(0u, 0u, 0u, 0u);
                    m0_a = 0u;
                }
                if (k1_ok) {
                    v1_4 = reinterpret_cast<G_CPTR(uint4)>(vr1 + gp * 64u)[grp_pair_seg];
                    m1_a = *reinterpret_cast<G_CPTR(uint32_t)>(vr1 + 256u + (gp * 2u + which_grp) * 4u);
                } else {
                    v1_4 = make_uint4(0u, 0u, 0u, 0u);
                    m1_a = 0u;
                }
            };
            fetch_v_pair(0u);
            #pragma nounroll
            for (uint32_t g = 0u; g < 8u; ++g) {
                if ((g & 1u) == 0u) {
                    m0_b = __shfl_xor(static_cast<int>(m0_a), 4, HIX2_WAVE_SIZE);
                    m1_b = __shfl_xor(static_cast<int>(m1_a), 4, HIX2_WAVE_SIZE);
                }
                const uint32_t b4_0 = ((g & 1u) == 0u)
                    ? ((grp_pair_seg == 0u) ? v0_4.x : ((grp_pair_seg == 1u) ? v0_4.y : ((grp_pair_seg == 2u) ? v0_4.z : v0_4.w)))
                    : 0u;
                (void)b4_0;
                // Extract the 4B chunk for group `g` from the 16B `uint4` fetched for groups `2*gp .. 2*gp+1`:
                const uint32_t off_in_64 = (g & 1u) * 32u + seg * 4u;
                // Since `seg` spans 0..7 -> 0..31B inside group `g`, lane `seg` has `which_grp = seg>>2`,
                // while `g&1` selects which half of the 2-group fetch we need. Exchange across `xor 4`:
                const uint32_t peer0 = static_cast<uint32_t>(
                    __shfl_xor(static_cast<int>((g & 1u) == 0u ? ((which_grp == 0u) ? 0 : 0) : 0), 4, HIX2_WAVE_SIZE));
                (void)peer0;
                (void)off_in_64;
                // Clean direct group fetch from L1/L2 (already cached from uint4/same 64B line):
                // Actually use the fetched uint4 directly by arranging `seg` so thread `seg` reads group `2*gp + (g&1)`:
                const uint32_t word_sel = seg & 3u;
                const uint32_t u0_w = (word_sel == 0u) ? v0_4.x : ((word_sel == 1u) ? v0_4.y : ((word_sel == 2u) ? v0_4.z : v0_4.w));
                const uint32_t u1_w = (word_sel == 0u) ? v1_4.x : ((word_sel == 1u) ? v1_4.y : ((word_sel == 2u) ? v1_4.z : v1_4.w));
                //Wait: for `v0_4`: `seg=0..3` loaded bytes [0..63] of group `2*gp`, `seg=4..7` loaded bytes [0..63] of group `2*gp+1`!
                // Wait: `vr0 + gp*64` has bytes [0..31] = group `2*gp`, bytes [32..63] = group `2*gp+1`!
                // So `grp_pair_seg = 0` (`seg=0` and `seg=4`) loaded bytes [0..15] of group `2*gp`;
                // `grp_pair_seg = 1` loaded bytes [16..31] of group `2*gp`;
                // `grp_pair_seg = 2` loaded bytes [0..15] of group `2*gp+1`;
                // `grp_pair_seg = 3` loaded bytes [16..31] of group `2*gp+1`!
                // Let's remap `seg` cleanly instead: let `t_in_8 = tid & 7`:
                // - Even `g` needs bytes [0..31] (`grp_pair_seg = 0, 1`), odd `g` needs bytes [32..63] (`grp_pair_seg = 2, 3`)!
                // - Thread `seg` (`0..7`) needs word `seg & 3` from `grp_pair_seg = ((g & 1) << 1) | (seg >> 2)`!
                // Using `ds_bpermute` / `__shfl`: lane `(tid & ~7u) | (((g & 1u) << 1) | (seg >> 2))`?
                // Wait: `seg` = `0..7` has `grp_pair_seg = seg & 3`, so lanes `0, 1` (`which_grp=0`) hold group `2*gp`!
                // Lanes `2, 3` (`which_grp=0`) hold group `2*gp+1`!
                // Lanes `4, 5` (`which_grp=1`) ALSO hold group `2*gp`, lanes `6, 7` hold group `2*gp+1`!
                // Even simpler: lane `tid` loads `uint4` for `2*gp + (tid & 1)`? No, `seg & 1` = `0` loads group `2*gp` [0..15], `seg & 1` = `1` loads group `2*gp` [16..31], ...
                // Let's keep it crystal clear and branch-free:
                const uint32_t src_lane = (lane & ~7u) | ((g & 1u) << 1) | (seg >> 2);
                const uint32_t p0_x = static_cast<uint32_t>(__shfl(static_cast<int>(v0_4.x), static_cast<int>(src_lane), 32));
                const uint32_t p0_y = static_cast<uint32_t>(__shfl(static_cast<int>(v0_4.y), static_cast<int>(src_lane), 32));
                const uint32_t p0_z = static_cast<uint32_t>(__shfl(static_cast<int>(v0_4.z), static_cast<int>(src_lane), 32));
                const uint32_t p0_w = static_cast<uint32_t>(__shfl(static_cast<int>(v0_4.w), static_cast<int>(src_lane), 32));
                const uint32_t p1_x = static_cast<uint32_t>(__shfl(static_cast<int>(v1_4.x), static_cast<int>(src_lane), 32));
                const uint32_t p1_y = static_cast<uint32_t>(__shfl(static_cast<int>(v1_4.y), static_cast<int>(src_lane), 32));
                const uint32_t p1_z = static_cast<uint32_t>(__shfl(static_cast<int>(v1_4.z), static_cast<int>(src_lane), 32));
                const uint32_t p1_w = static_cast<uint32_t>(__shfl(static_cast<int>(v1_4.w), static_cast<int>(src_lane), 32));
                (void)u0_w; (void)u1_w;
                const uint32_t b4_v0 = (word_sel == 0u) ? p0_x : ((word_sel == 1u) ? p0_y : ((word_sel == 2u) ? p0_z : p0_w));
                const uint32_t b4_v1 = (word_sel == 0u) ? p1_x : ((word_sel == 1u) ? p1_y : ((word_sel == 2u) ? p1_z : p1_w));
                const uint32_t mv0 = ((g & 1u) == 0u) ? ((which_grp == 0u) ? m0_a : m0_b) : ((which_grp == 1u) ? m0_a : m0_b);
                const uint32_t mv1 = ((g & 1u) == 0u) ? ((which_grp == 0u) ? m1_a : m1_b) : ((which_grp == 1u) ? m1_a : m1_b);

                uint2 v0_lo, v1_lo, v0, v1;
                hix2_qwen4_dequant_i8x4_to_fp16x4_hilo(b4_v0, mv0, v0, v0_lo);
                hix2_qwen4_dequant_i8x4_to_fp16x4_hilo(b4_v1, mv1, v1, v1_lo);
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
                hix2_lds_barrier();
                if ((g & 1u) == 0u && (g + 2u) < 8u) {
                    fetch_v_pair((g >> 1) + 1u);
                }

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
                hix2_lds_barrier();
            }
        }
#else
        float sacc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
        uint4 v0_u4 = make_uint4(0u, 0u, 0u, 0u);
        uint4 v1_u4 = make_uint4(0u, 0u, 0u, 0u);
        uint32_t v_meta_val = 0u;
        const uint32_t k_pair = tid >> 4;
        const uint32_t seg16 = tid & 15u;
        const uint32_t v_key0 = k_pair;
        const uint32_t v_key1 = k_pair + 16u;

        if constexpr (is_fp16) {
            const uint32_t key = tid >> 3;
            const uint32_t seg = tid & 7u;
            const bool k_ok = (key < tile_n);
            const uint64_t k_rec_idx = k_ok ? static_cast<uint64_t>(s_kp[key]) : 0ull;

            uint4 kp0 = make_uint4(0u, 0u, 0u, 0u), kp1 = make_uint4(0u, 0u, 0u, 0u);
            if (k_ok) {
                G_CPTR(uint4) k4 = reinterpret_cast<G_CPTR(uint4)>(
                    kv_pool_bytes + k_rec_idx * 512ull + seg * 32ull);
                kp0 = k4[0];
                kp1 = k4[1];
            }
            auto load_v_half_f16 = [&](uint32_t kidx, uint32_t half_d) -> v4u32 {
                if (kidx >= tile_n) return v4u32{0u, 0u, 0u, 0u};
                const uint64_t rec_idx = static_cast<uint64_t>(s_kp[kidx]) + pool_recs;
                G_CPTR(v4u32) vp = reinterpret_cast<G_CPTR(v4u32)>(kv_pool_bytes + rec_idx * 512ull);
                return vp[half_d * 16u + kg];
            };
            v4u32 va_pf = {0u, 0u, 0u, 0u}, vb_pf = {0u, 0u, 0u, 0u};

            #pragma nounroll
            for (uint32_t d_half = 0u; d_half < 2u; ++d_half) {
                uint4* dst = reinterpret_cast<uint4*>(&sKV.sK_half[key * kKHalfStride + seg * 16u]);
                dst[0] = kp0;
                dst[1] = kp1;
                hix2_lds_barrier();
                if (d_half == 0u) {
                    if (k_ok) {
                        G_CPTR(uint4) k4 = reinterpret_cast<G_CPTR(uint4)>(
                            kv_pool_bytes + k_rec_idx * 512ull + 256ull + seg * 32ull);
                        kp0 = k4[0];
                        kp1 = k4[1];
                    }
                } else {
                    va_pf = load_v_half_f16(m_v, 0u);
                    vb_pf = load_v_half_f16(m_v + 16u, 0u);
                }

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
                hix2_lds_barrier();
            }

            uint32_t pk[2] = {0u, 0u};
            uint32_t pk_lo[2] = {0u, 0u};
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
                const uint32_t p_hi = hix2_pack_h2_bits(p0, p1);
                float p0_hi = 0.0f, p1_hi = 0.0f;
                hix2_unpack_h2_word(p_hi, p0_hi, p1_hi);
                pk[ri] = p_hi;
                pk_lo[ri] = hix2_pack_h2_bits(p0 - p0_hi, p1 - p1_hi);
            }

            #pragma nounroll
            for (uint32_t half_d = 0u; half_d < 2u; ++half_d) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sKV.sV_half[m_v * kVHalfStride + kg * 8u + 2u * static_cast<uint32_t>(j)] =
                        __builtin_amdgcn_perm(vb_pf[j], va_pf[j], 0x05040100u);
                    sKV.sV_half[m_v * kVHalfStride + kg * 8u + 2u * static_cast<uint32_t>(j) + 1u] =
                        __builtin_amdgcn_perm(vb_pf[j], va_pf[j], 0x07060302u);
                }
                hix2_lds_barrier();
                if (half_d == 0u) {
                    va_pf = load_v_half_f16(m_v, 1u);
                    vb_pf = load_v_half_f16(m_v + 16u, 1u);
                }

                f32x4 h0a = {0, 0, 0, 0}, h0b = {0, 0, 0, 0};
                f32x4 h1a = {0, 0, 0, 0}, h1b = {0, 0, 0, 0};
                #define QSA_BR4_PV_HALF_STEP(m_idx) \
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
                        case 0u: QSA_BR4_PV_HALF_STEP(0);  QSA_BR4_PV_HALF_STEP(1);  QSA_BR4_PV_HALF_STEP(2);  QSA_BR4_PV_HALF_STEP(3);  break;
                        case 1u: QSA_BR4_PV_HALF_STEP(4);  QSA_BR4_PV_HALF_STEP(5);  QSA_BR4_PV_HALF_STEP(6);  QSA_BR4_PV_HALF_STEP(7);  break;
                        case 2u: QSA_BR4_PV_HALF_STEP(8);  QSA_BR4_PV_HALF_STEP(9);  QSA_BR4_PV_HALF_STEP(10); QSA_BR4_PV_HALF_STEP(11); break;
                        default: QSA_BR4_PV_HALF_STEP(12); QSA_BR4_PV_HALF_STEP(13); QSA_BR4_PV_HALF_STEP(14); QSA_BR4_PV_HALF_STEP(15); break;
                    }
                }
                #undef QSA_BR4_PV_HALF_STEP
                if (half_d == 0u) {
                    o0_q0 += h0a; o0_q1 += h0b;
                    o1_q0 += h1a; o1_q1 += h1b;
                } else {
                    o0_q2 += h0a; o0_q3 += h0b;
                    o1_q2 += h1a; o1_q3 += h1b;
                }
                hix2_lds_barrier();
            }
        } else {
            // RDNA2 INT8: Joint coalesced K + V uint4 global load (V stays in registers across QK^T)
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
            *reinterpret_cast<uint4*>(&sKV.sK_i8[key * QsaPrefillBr4Lds::kKI8StrideU32 + seg * 8u]) = k0_u4;
            *reinterpret_cast<uint4*>(&sKV.sK_i8[key * QsaPrefillBr4Lds::kKI8StrideU32 + seg * 8u + 4u]) = k1_u4;
            sKV.s_k_meta_i8[key][seg] = k_meta_val;
            hix2_lds_barrier();

            #pragma nounroll
            for (uint32_t g = 0u; g < 8u; ++g) {
                float gdot[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
                #pragma nounroll
                for (uint32_t half_g = 0u; half_g < 2u; ++half_g) {
                    const uint4 k0_a = *reinterpret_cast<const uint4*>(
                        &sKV.sK_i8[kg * QsaPrefillBr4Lds::kKI8StrideU32 + g * 8u + half_g * 4u]);
                    const uint4 k1_a = *reinterpret_cast<const uint4*>(
                        &sKV.sK_i8[(kg + 16u) * QsaPrefillBr4Lds::kKI8StrideU32 + g * 8u + half_g * 4u]);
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
            hix2_lds_barrier();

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
                p_f32[ri][0] = p0;
                p_f32[ri][1] = p1;
            }

            const uint32_t v0w[4] = {v0_u4.x, v0_u4.y, v0_u4.z, v0_u4.w};
            const uint32_t v1w[4] = {v1_u4.x, v1_u4.y, v1_u4.z, v1_u4.w};
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t dp = seg16 * 8u + 2u * j;
                sKV.sV_i8[dp * QsaPrefillBr4Lds::kVI8StrideU32 + k_pair] =
                    __builtin_amdgcn_perm(v1w[j], v0w[j], 0x05010400u);
                sKV.sV_i8[(dp + 1u) * QsaPrefillBr4Lds::kVI8StrideU32 + k_pair] =
                    __builtin_amdgcn_perm(v1w[j], v0w[j], 0x07030602u);
            }
            sKV.s_v_meta_i8[(seg16 < 8u) ? v_key0 : v_key1][seg16 & 7u] = v_meta_val;
            hix2_lds_barrier();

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
                #define QSA_BR4_PV_I8_STEP(m_idx, v_word) \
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
                        &sKV.sV_i8[d_pair * QsaPrefillBr4Lds::kVI8StrideU32 + m_grp * 4u]);
                    switch (m_grp) {
                        case 0u: QSA_BR4_PV_I8_STEP(0, vp.x);  QSA_BR4_PV_I8_STEP(1, vp.y);  QSA_BR4_PV_I8_STEP(2, vp.z);  QSA_BR4_PV_I8_STEP(3, vp.w);  break;
                        case 1u: QSA_BR4_PV_I8_STEP(4, vp.x);  QSA_BR4_PV_I8_STEP(5, vp.y);  QSA_BR4_PV_I8_STEP(6, vp.z);  QSA_BR4_PV_I8_STEP(7, vp.w);  break;
                        case 2u: QSA_BR4_PV_I8_STEP(8, vp.x);  QSA_BR4_PV_I8_STEP(9, vp.y);  QSA_BR4_PV_I8_STEP(10, vp.z); QSA_BR4_PV_I8_STEP(11, vp.w); break;
                        default: QSA_BR4_PV_I8_STEP(12, vp.x); QSA_BR4_PV_I8_STEP(13, vp.y); QSA_BR4_PV_I8_STEP(14, vp.z); QSA_BR4_PV_I8_STEP(15, vp.w); break;
                    }
                }
                #undef QSA_BR4_PV_I8_STEP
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
            hix2_lds_barrier();
        }
#endif
    }

    // Epilogue
#if defined(HIX2_RDNA3)
    const uint32_t d_col = col;
    if constexpr (!IsSplit) {
        G_CPTR(uint16_t) gate_base = reinterpret_cast<G_CPTR(uint16_t)>(pm.gate_va);
        G_PTR(uint16_t) out_base = reinterpret_cast<G_PTR(uint16_t)>(pm.out_va);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float l_tot = l_run[i];
            l_tot += hix2_qwen4_dpp_row_xor<1>(l_tot);
            l_tot += hix2_qwen4_dpp_row_xor<2>(l_tot);
            l_tot += hix2_qwen4_dpp_row_xor<4>(l_tot);
            l_tot += hix2_qwen4_dpp_row_xor<8>(l_tot);
            const uint32_t rr = wg_m * 16u + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
            const uint32_t tq = rr >> 3;
            const uint32_t g = rr & 7u;
            if (tq >= ntok || g >= gqa) continue;
            const uint32_t h = pm.kh * gqa + g;
            const float inv_l = (l_tot > 0.0f) ? __builtin_amdgcn_rcpf(l_tot) : 0.0f;
            const uint64_t q_off = (static_cast<uint64_t>(pm.t0 + tq) * pm.num_q_heads + h) * kD;
            auto store_gated = [&](uint32_t u_ni, float o_val) __attribute__((always_inline)) {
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
        G_PTR(float) ml_base = reinterpret_cast<G_PTR(float)>(pm.partial_ml_va);
        G_PTR(float) acc_base = reinterpret_cast<G_PTR(float)>(pm.partial_acc_va);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float l_tot = l_run[i];
            l_tot += hix2_qwen4_dpp_row_xor<1>(l_tot);
            l_tot += hix2_qwen4_dpp_row_xor<2>(l_tot);
            l_tot += hix2_qwen4_dpp_row_xor<4>(l_tot);
            l_tot += hix2_qwen4_dpp_row_xor<8>(l_tot);
            const uint32_t rr = wg_m * 16u + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
            const uint32_t tq = rr >> 3;
            const uint32_t g = rr & 7u;
            if (tq >= ntok || g >= gqa) continue;
            const uint32_t h = pm.kh * gqa + g;
            const uint64_t hs_idx = (static_cast<uint64_t>(pm.t0 + tq) * pm.num_q_heads + h) * pm.num_splits + pm.sp;
            if (wg_kn == 0u && d_col == 0u) {
                ml_base[hs_idx * 2u + 0u] = (l_tot > 0.0f) ? (m_run[i] * kLn2) : -1.0e30f;
                ml_base[hs_idx * 2u + 1u] = l_tot;
            }
            G_PTR(float) dst = acc_base + hs_idx * kD;
            auto store_part = [&](uint32_t u_ni, float o_val) __attribute__((always_inline)) {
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
        const uint32_t g = rr & 7u;
        if (tq >= ntok || g >= gqa) continue;
        float l_tot = l_run[ri];
        l_tot += hix2_qwen4_dpp_row_xor<1>(l_tot);
        l_tot += hix2_qwen4_dpp_row_xor<2>(l_tot);
        l_tot += hix2_qwen4_dpp_row_xor<4>(l_tot);
        l_tot += hix2_qwen4_dpp_row_xor<8>(l_tot);
        const uint32_t h = pm.kh * gqa + g;
        const f32x4 o_c0 = (ri == 0) ? o0_q0 : o1_q0;
        const f32x4 o_c1 = (ri == 0) ? o0_q1 : o1_q1;
        const f32x4 o_c2 = (ri == 0) ? o0_q2 : o1_q2;
        const f32x4 o_c3 = (ri == 0) ? o0_q3 : o1_q3;
        if constexpr (!IsSplit) {
            const float inv_l = (l_tot > 0.0f) ? __builtin_amdgcn_rcpf(l_tot) : 0.0f;
            const uint64_t q_off = (static_cast<uint64_t>(pm.t0 + tq) * pm.num_q_heads + h) * kD;
            if constexpr (is_fp16) {
                auto store_gated_vec = [&](uint32_t off, f32x4 ov) {
                    const uint2 g2 = *reinterpret_cast<G_CPTR(uint2)>(
                        reinterpret_cast<G_CPTR(uint16_t)>(pm.gate_va) + q_off + off);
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
                        reinterpret_cast<G_PTR(uint16_t)>(pm.out_va) + q_off + off) = o2;
                };
                store_gated_vec(kg * 4u, o_c0);
                store_gated_vec(64u + kg * 4u, o_c1);
                store_gated_vec(128u + kg * 4u, o_c2);
                store_gated_vec(192u + kg * 4u, o_c3);
            } else {
                auto store_gated_pair = [&](uint32_t off, float v0, float v1) {
                    const uint32_t g2 = *reinterpret_cast<G_CPTR(uint32_t)>(
                        reinterpret_cast<G_CPTR(uint16_t)>(pm.gate_va) + q_off + off);
                    float g0 = 0.0f, g1 = 0.0f;
                    hix2_unpack_h2_word(g2, g0, g1);
                    const float s0 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g0 * HIX2_LOG2E));
                    const float s1 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g1 * HIX2_LOG2E));
                    *reinterpret_cast<G_PTR(uint32_t)>(
                        reinterpret_cast<G_PTR(uint16_t)>(pm.out_va) + q_off + off) =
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
            const uint64_t hs_idx = (static_cast<uint64_t>(pm.t0 + tq) * pm.num_q_heads + h) * pm.num_splits + pm.sp;
            if (kg == 0u) {
                G_PTR(float) ml = reinterpret_cast<G_PTR(float)>(pm.partial_ml_va) + hs_idx * 2u;
                ml[0] = (l_tot > 0.0f) ? (m_run[ri] * kLn2) : -1.0e30f;
                ml[1] = l_tot;
            }
            G_PTR(float) acc_dst = reinterpret_cast<G_PTR(float)>(pm.partial_acc_va) + hs_idx * kD;
            if constexpr (is_fp16) {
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
__device__ __forceinline__ void hix2_qsa_prefill_br4_impl(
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
    __shared__ QsaPrefillBr4Lds s_lds;
    if (static_cast<uint32_t>(threadIdx.x) == 0u) {
        const uint32_t p_first = pos_start + t0;
        const uint32_t R = (compress_ratio > 0u) ? compress_ratio : 1u;
        const uint32_t n_vis_tot = seq_len_total / R;
        const uint32_t n_vis_q0 = (p_first + 1u) / R;
        const uint32_t n_vis_first = (n_vis_q0 < n_vis_tot) ? n_vis_q0 : n_vis_tot;
        s_lds.params = {
            q_va, gate_va, kv_pool_va, block_table_va, sel_blocks_va, sel_counts_va,
            out_va, partial_ml_va, partial_acc_va,
            t0, kh, sp, num_splits, m_tokens, pos_start, seq_len_total,
            num_q_heads, num_kv_heads, block_size, compress_ratio, max_sel_blocks,
            use_sparse, attn_scale,
        };
        s_lds.sp_st = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, n_vis_first * R, 0ull };
        s_lds.kv_res_va = kv_res_va;
    }
    hix2_lds_barrier();

    if (kv_mode == HIX2_KV_MODE_FP16) {
        hix2_qsa_prefill_br4_core<IsSplit, true>(s_lds);
    } else {
        hix2_qsa_prefill_br4_core<IsSplit, false>(s_lds);
    }
}

// ---------------------------------------------------------------------------
// Wider-Tile BM_Q=16 QSA Prefill
// RDNA3: 512 threads = 16 waves (8 wg_m x 2 wg_d), WMMA
// RDNA2: 256 threads = 8 waves (32 slots x 8 dim-groups, <= 32 KiB LDS,
//        <= 128 VGPRs -> 2 CTAs/CU, zero-waste packed gqa<=6, 100% wave-local softmax)
// ---------------------------------------------------------------------------

struct alignas(16) QsaPrefillBm16Lds {
    static constexpr uint32_t kBR = 16u;
    static constexpr uint32_t kBC = 32u;
    static constexpr uint32_t kD = 256u;
    static constexpr uint32_t kKStride = 264u;
#if defined(HIX2_RDNA3)
    static constexpr uint32_t kWinBlks = 2048u;
    static constexpr uint32_t kBlkMaskWords = kWinBlks / 2u;
    static constexpr uint32_t kG = 8u;
    static constexpr uint32_t kRows = kBR * kG; // 128
    static constexpr uint32_t kWaves = 16u;
    static constexpr uint32_t kThreads = 512u;
    static constexpr uint32_t kStepBlks = 512u;
    static constexpr uint32_t kCompCap = 528u;
    static constexpr uint32_t kPStride = 40u;
    static constexpr uint32_t kVtStride = 40u;
    union {
        // Phase A (QK^T):
        struct {
            alignas(16) uint16_t sK_half[kBC * kKStride]; // 16,896 B
            alignas(16) uint32_t s_k_meta[kBC][8];      // 1,024 B
        };
        // Phase B (Softmax) & Phase C (PV):
        // sP occupies [0..20,479]; sS and sVt occupy [20,480..40,959] -> completely disjoint!
        struct {
            alignas(16) uint16_t sP[kRows * kPStride];      // 10,240 B
            alignas(16) uint16_t sP_lo[kRows * kPStride];   // 10,240 B
            union {
                alignas(16) float sS[kRows][kBC];           // 16,384 B
                struct {
                    alignas(16) uint16_t sVt[128u * kVtStride];    // 10,240 B
                    alignas(16) uint16_t sVt_lo[128u * kVtStride]; // 10,240 B
                };
            };
        };
    } sKV; // 40,960 B
    alignas(16) float s_q_sum[kRows][8]; // 4,096 B
    alignas(16) float s_oscale[kRows];   // 512 B
#else
    static constexpr uint32_t kWinBlks = 8192u; // 32,768 KV tokens/window @ 8 bits/blk -> 4x fewer sel_blocks scans
    static constexpr uint32_t kBlkMaskWords = kWinBlks / 4u;
    static constexpr uint32_t kG = 8u;
    static constexpr uint32_t kRows = 64u; // 8 tokens x <=8 heads -> o_acc[2][8][4] = 64 VGPRs -> <=128 VGPRs (2 CTAs/CU)
    static constexpr uint32_t kWaves = 8u;
    static constexpr uint32_t kThreads = 256u;
    static constexpr uint32_t kStepBlks = 256u;
    static constexpr uint32_t kCompCap = 264u;
    static constexpr uint32_t kKI8StrideU32 = 68u;
    static constexpr uint32_t kSStride = 40u;
    struct {
        // Region A (11,264 B): K or V (disjoint in time from Region B's S/P)
        union {
            alignas(16) uint16_t sK_half[16u * kKStride]; // 8,448 B (16 keys x 2 halves)
            struct {
                alignas(16) uint32_t sK_i8[kBC * kKI8StrideU32]; // 8,704 B
                alignas(16) uint32_t s_k_meta_i8[8u][36u];       // 1,152 B (kg x key, padded for bank-conflict-free uint4 reads)
            };
            alignas(16) uint32_t sV_half[8u][8u][36u]; // 9,216 B
            struct {
                alignas(16) uint32_t sV_i8_t[32u][8u][8u]; // 8,192 B (d_in_grp x kg x q_key4, col = q ^ (kg & 4))
                alignas(16) uint32_t s_v_meta_i8[8u][36u]; // 1,152 B (kg x key, padded for bank-conflict-free uint4 reads)
            };
        };
        // Region B (10,240 B): S overwritten in-place per-row by P (padded stride 40 for 0 bank conflicts)
        union {
            alignas(16) float sS[kRows][kSStride];     // 10,240 B
            alignas(16) float sP_f32[kRows][kSStride]; // 10,240 B
            struct alignas(16) {
                uint16_t hi[kBC];
                uint16_t lo[kBC];
            } sP_pair[kRows];                     // 8,192 B (per-row disjoint!)
        };
    } sKV; // 20,096 B
    alignas(16) float s_m_run[kRows];                   // 256 B
    alignas(16) float s_l_run[kRows];                   // 256 B
    alignas(16) float s_q_sum[kRows][8];                // 2,048 B
#endif
    alignas(16) uint32_t s_blk_mask_u32[kBlkMaskWords]; // 4,096 B (RDNA3) / 8,192 B (RDNA2)
    alignas(16) uint32_t s_comp_blk[kCompCap];          // 2,112 B
    alignas(16) uint32_t s_kp[kBC];                     // 128 B
    alignas(16) uint16_t s_km[kBC];                     // 64 B
    uint32_t s_wave_scan[kWaves];                       // 32 B / 64 B
    uint32_t s_tail_sel_u32[8];                         // 32 B
    QsaPrefillParams params;                            // 128 B
    QsaPrefillSparseState sp_st;                        // 48 B
};

#if defined(HIX2_RDNA3)
template <bool IsSplit, bool IsFp16>
__device__ __forceinline__ void hix2_qsa_prefill_bm16_core(
    QsaPrefillBm16Lds& s_lds) {
    const QsaPrefillParams& pm = s_lds.params;
    constexpr bool is_fp16 = IsFp16;
    constexpr uint32_t kBR = QsaPrefillBm16Lds::kBR;
    constexpr uint32_t kBC = QsaPrefillBm16Lds::kBC;
    constexpr uint32_t kG = QsaPrefillBm16Lds::kG;
    constexpr uint32_t kD = QsaPrefillBm16Lds::kD;
    constexpr uint32_t kThreads = QsaPrefillBm16Lds::kThreads;
    constexpr float kLn2 = 0.6931471805599453f;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;   // 0..15
    const uint32_t lane = tid & 31u;  // 0..31
    const uint32_t wg_m = wave >> 1;  // 0..7 (16 Q rows = 2 tokens x 8 heads)
    const uint32_t wg_d = wave & 1u;  // 0..1 (128 dims each)
    const uint32_t d_base = wg_d * 128u;
    const uint32_t gqa = pm.num_q_heads / pm.num_kv_heads;
    const uint32_t ntok = (pm.m_tokens - pm.t0 < kBR) ? (pm.m_tokens - pm.t0) : kBR;
    const uint64_t pool_recs = static_cast<uint64_t>(pm.num_kv_heads) * pm.block_size;
    const float attn_scale_l2 = pm.attn_scale * HIX2_LOG2E;
    G_CPTR(uint8_t) kv_pool_bytes = reinterpret_cast<G_CPTR(uint8_t)>(pm.kv_pool_va);
    G_CPTR(uint16_t) q_base = reinterpret_cast<G_CPTR(uint16_t)>(pm.q_va);

    auto& sKV = s_lds.sKV;
    auto& s_kp = s_lds.s_kp;
    auto& s_km = s_lds.s_km;

    constexpr uint32_t kPStride = QsaPrefillBm16Lds::kPStride;
    constexpr uint32_t kVtStride = QsaPrefillBm16Lds::kVtStride;
    const uint32_t lane_rc = lane & 15u;
    const uint32_t half_w = lane >> 4; // 0: kt=0..3, 1: kt=4..7
    const uint32_t col = static_cast<uint32_t>(hix2_wmma_col(static_cast<int>(lane)));

    // 1. Compute Q group sums once for INT8 (Q itself streams from RDNA3 256 KB L1 per QK^T step to save 32 VGPRs)
    if constexpr (!is_fp16) {
        const uint32_t rr_abs = wg_m * 16u + lane_rc;
        const uint32_t tq = rr_abs >> 3;
        const uint32_t g = rr_abs & 7u;
        const uint32_t h = pm.kh * gqa + g;
        const bool q_ok = (tq < ntok && g < gqa);
        G_CPTR(uint16_t) q_row_ptr = q_base + (static_cast<uint64_t>(pm.t0 + tq) * pm.num_q_heads + h) * kD;
        auto sum_u4 = [](uint4 v) -> float {
            float s = 0.0f;
            const uint32_t w[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float f0 = 0.0f, f1 = 0.0f;
                hix2_unpack_h2_word(w[p], f0, f1);
                s += f0 + f1;
            }
            return s;
        };
        float qs0 = 0.0f, qs1 = 0.0f;
        #pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            const uint32_t kt = half_w * 4u + u;
            uint4 ql = make_uint4(0u, 0u, 0u, 0u);
            uint4 qh = make_uint4(0u, 0u, 0u, 0u);
            if (q_ok) {
                ql = *reinterpret_cast<G_CPTR(uint4)>(q_row_ptr + d_base + kt * 16u);
                qh = *reinterpret_cast<G_CPTR(uint4)>(q_row_ptr + d_base + kt * 16u + 8u);
            }
            const float s = sum_u4(ql) + sum_u4(qh);
            if (u < 2u) qs0 += s; else qs1 += s;
        }
        s_lds.s_q_sum[rr_abs][wg_d * 4u + half_w * 2u + 0u] = qs0;
        s_lds.s_q_sum[rr_abs][wg_d * 4u + half_w * 2u + 1u] = qs1;
    }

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

    uint32_t dense_tile = 0u;
    uint32_t dense_hi = 0u;
    if (pm.use_sparse == 0u) {
        const uint32_t p_first = pm.pos_start + pm.t0;
        const uint32_t hi_all = (p_first + ntok < pm.seq_len_total) ? (p_first + ntok) : pm.seq_len_total;
        const uint32_t n_tiles_dense = (hi_all + kBC - 1u) / kBC;
        dense_tile = IsSplit ? ((pm.sp * n_tiles_dense) / pm.num_splits) : 0u;
        dense_hi = IsSplit ? (((pm.sp + 1u) * n_tiles_dense) / pm.num_splits) : n_tiles_dense;
    } else {
        if (tid < 8u) s_lds.s_tail_sel_u32[tid] = 0u;
        hix2_lds_barrier();
        const uint32_t p_first = pm.pos_start + pm.t0;
        const uint32_t R = (pm.compress_ratio > 0u) ? pm.compress_ratio : 1u;
        const uint32_t n_vis_tot = pm.seq_len_total / R;
        const uint32_t n_vis_q0 = (p_first + 1u) / R;
        const uint32_t n_vis_first = (n_vis_q0 < n_vis_tot) ? n_vis_q0 : n_vis_tot;
        if (n_vis_first == 0u) {
            for (uint32_t tq = 0u; tq < ntok; ++tq) {
                const uint32_t t_abs = pm.t0 + tq;
                const uint32_t n_sel_tq = reinterpret_cast<G_CPTR(uint32_t)>(pm.sel_counts_va)[t_abs];
                G_CPTR(uint32_t) sb_tq = reinterpret_cast<G_CPTR(uint32_t)>(pm.sel_blocks_va) +
                                         static_cast<uint64_t>(t_abs) * pm.max_sel_blocks;
                for (uint32_t i = tid; i < n_sel_tq; i += kThreads) {
                    const uint32_t b = sb_tq[i];
                    if (b < 16u) {
                        atomicOr(&s_lds.s_tail_sel_u32[b >> 1], (1u << tq) << ((b & 1u) * 16u));
                    }
                }
            }
            hix2_lds_barrier();
            if (tid == 0u) s_lds.sp_st.sp_phase = 3u;
            hix2_lds_barrier();
        }
    }

    while (true) {
        uint32_t tile_n = 0u;
        if (pm.use_sparse == 0u) {
            if (dense_tile < dense_hi) {
                const uint32_t p_first = pm.pos_start + pm.t0;
                const uint32_t hi_all = (p_first + ntok < pm.seq_len_total) ? (p_first + ntok) : pm.seq_len_total;
                const uint16_t full_mask = static_cast<uint16_t>((1u << ntok) - 1u);
                const uint32_t n0 = dense_tile * kBC;
                const uint32_t rem = hi_all - n0;
                tile_n = (rem < kBC) ? rem : kBC;
                if (tid < tile_n) {
                    const uint32_t kp = n0 + tid;
                    s_kp[tid] = hix2_qsa_resolve_rec_idx(pm, kp);
                    uint16_t m_kp = 0u;
                    if (n0 + kBC - 1u <= p_first && n0 + kBC <= pm.seq_len_total) {
                        m_kp = full_mask;
                    } else {
                        for (uint32_t tq = 0u; tq < ntok; ++tq) {
                            const uint32_t p_tq = pm.pos_start + pm.t0 + tq;
                            if (kp <= p_tq && kp < pm.seq_len_total) m_kp |= static_cast<uint16_t>(1u << tq);
                        }
                    }
                    s_km[tid] = m_kp;
                }
                ++dense_tile;
            }
        } else {
            tile_n = hix2_qsa_next_sparse_tile<
                IsSplit,
                QsaPrefillBm16Lds::kBR,
                QsaPrefillBm16Lds::kBC,
                QsaPrefillBm16Lds::kThreads,
                QsaPrefillBm16Lds::kWinBlks,
                QsaPrefillBm16Lds::kStepBlks,
                QsaPrefillBm16Lds::kWaves>(
                pm, s_lds.sp_st, s_lds.s_blk_mask_u32, s_lds.s_comp_blk, s_kp, s_km, s_lds.s_wave_scan,
                s_lds.s_tail_sel_u32, tid, ntok);
        }
        if (tile_n == 0u) break;
        if (pm.use_sparse == 0u) hix2_lds_barrier();

        // 2. Load ALL 32 keys x 256 dims into sK_half (and s_k_meta for INT8) in 1 barrier!
        {
            const uint32_t key = tid >> 4;   // 0..31
            const uint32_t seg = tid & 15u;  // 0..15 (16 dims/seg for INT8, 2x8 dims/seg for FP16)
            if (key < tile_n) {
                const uint64_t rec_idx = static_cast<uint64_t>(s_kp[key]);
                if constexpr (is_fp16) {
                    G_CPTR(uint4) k4 = reinterpret_cast<G_CPTR(uint4)>(kv_pool_bytes + rec_idx * 512ull);
                    *reinterpret_cast<uint4*>(&sKV.sK_half[key * QsaPrefillBm16Lds::kKStride + seg * 8u]) = k4[seg];
                    *reinterpret_cast<uint4*>(&sKV.sK_half[key * QsaPrefillBm16Lds::kKStride + 128u + seg * 8u]) = k4[16u + seg];
                } else {
                    G_CPTR(uint8_t) k_rec = kv_pool_bytes + rec_idx * 288ull;
                    const uint4 k4 = reinterpret_cast<G_CPTR(uint4)>(k_rec)[seg];
                    v4u32* dst = reinterpret_cast<v4u32*>(&sKV.sK_half[key * QsaPrefillBm16Lds::kKStride + seg * 16u]);
                    dst[0] = hix2_qwen4_i8x8_to_fp16x8(make_uint2(k4.x, k4.y));
                    dst[1] = hix2_qwen4_i8x8_to_fp16x8(make_uint2(k4.z, k4.w));
                    if ((seg & 1u) == 0u) {
                        const uint32_t grp = seg >> 1;
                        sKV.s_k_meta[key][grp] = *reinterpret_cast<G_CPTR(uint32_t)>(k_rec + 256u + grp * 4u);
                    }
                }
            } else {
                if constexpr (is_fp16) {
                    *reinterpret_cast<uint4*>(&sKV.sK_half[key * QsaPrefillBm16Lds::kKStride + seg * 8u]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&sKV.sK_half[key * QsaPrefillBm16Lds::kKStride + 128u + seg * 8u]) = make_uint4(0u, 0u, 0u, 0u);
                } else {
                    *reinterpret_cast<uint4*>(&sKV.sK_half[key * QsaPrefillBm16Lds::kKStride + seg * 16u]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&sKV.sK_half[key * QsaPrefillBm16Lds::kKStride + seg * 16u + 8u]) = make_uint4(0u, 0u, 0u, 0u);
                    if ((seg & 1u) == 0u) sKV.s_k_meta[key][seg >> 1] = 0u;
                }
            }
        }
        hix2_lds_barrier();

        // 3. QK^T: wg_d=0 computes D=0..127, wg_d=1 computes D=128..255 across all 32 keys
        hix2_f32x8 s_acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        hix2_f32x8 s_acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        {
            const bool lo_half = (lane < 16u);
            auto shfl_u4 = [lo_half](uint4 my_v, uint4& out_a, uint4& out_b) {
                const uint32_t px = hix2_shfl_xor_u32<16>(my_v.x);
                const uint32_t py = hix2_shfl_xor_u32<16>(my_v.y);
                const uint32_t pz = hix2_shfl_xor_u32<16>(my_v.z);
                const uint32_t pw = hix2_shfl_xor_u32<16>(my_v.w);
                out_a = lo_half ? my_v : make_uint4(px, py, pz, pw);
                out_b = lo_half ? make_uint4(px, py, pz, pw) : my_v;
            };

            const uint32_t rr_abs = wg_m * 16u + lane_rc;
            const uint32_t tq = rr_abs >> 3;
            const uint32_t g = rr_abs & 7u;
            const uint32_t h = pm.kh * gqa + g;
            const bool q_ok = (tq < ntok && g < gqa);
            G_CPTR(uint16_t) q_row_ptr = q_base + (static_cast<uint64_t>(pm.t0 + tq) * pm.num_q_heads + h) * kD;
            auto load_shfl_q = [&](uint32_t u, uint4& qa_lo, uint4& qb_lo, uint4& qa_hi, uint4& qb_hi) {
                const uint32_t kt = half_w * 4u + u;
                uint4 ql = make_uint4(0u, 0u, 0u, 0u);
                uint4 qh = make_uint4(0u, 0u, 0u, 0u);
                if (q_ok) {
                    ql = *reinterpret_cast<G_CPTR(uint4)>(q_row_ptr + d_base + kt * 16u);
                    qh = *reinterpret_cast<G_CPTR(uint4)>(q_row_ptr + d_base + kt * 16u + 8u);
                }
                shfl_u4(ql, qa_lo, qb_lo);
                shfl_u4(qh, qa_hi, qb_hi);
            };

            if constexpr (is_fp16) {
                #pragma nounroll
                for (uint32_t u = 0u; u < 4u; ++u) {
                    uint4 qa_lo, qb_lo, qa_hi, qb_hi;
                    load_shfl_q(u, qa_lo, qb_lo, qa_hi, qb_hi);
                    {
                        const hix2_f16x16 q_frag_a = hix2_wmma_pack_f16x16(
                            v4u32{qa_lo.x, qa_lo.y, qa_lo.z, qa_lo.w},
                            v4u32{qa_hi.x, qa_hi.y, qa_hi.z, qa_hi.w});
                        const uint32_t ka = d_base + u * 16u;
                        const v4u32 k0a_lo = *reinterpret_cast<const v4u32*>(&sKV.sK_half[lane_rc * QsaPrefillBm16Lds::kKStride + ka]);
                        const v4u32 k0a_hi = *reinterpret_cast<const v4u32*>(&sKV.sK_half[lane_rc * QsaPrefillBm16Lds::kKStride + ka + 8u]);
                        const v4u32 k1a_lo = *reinterpret_cast<const v4u32*>(&sKV.sK_half[(16u + lane_rc) * QsaPrefillBm16Lds::kKStride + ka]);
                        const v4u32 k1a_hi = *reinterpret_cast<const v4u32*>(&sKV.sK_half[(16u + lane_rc) * QsaPrefillBm16Lds::kKStride + ka + 8u]);
                        s_acc0 = hix2_wmma_f32_f16(q_frag_a, hix2_wmma_pack_f16x16(k0a_lo, k0a_hi), s_acc0);
                        s_acc1 = hix2_wmma_f32_f16(q_frag_a, hix2_wmma_pack_f16x16(k1a_lo, k1a_hi), s_acc1);
                    }
                    {
                        const hix2_f16x16 q_frag_b = hix2_wmma_pack_f16x16(
                            v4u32{qb_lo.x, qb_lo.y, qb_lo.z, qb_lo.w},
                            v4u32{qb_hi.x, qb_hi.y, qb_hi.z, qb_hi.w});
                        const uint32_t kb = d_base + (u + 4u) * 16u;
                        const v4u32 k0b_lo = *reinterpret_cast<const v4u32*>(&sKV.sK_half[lane_rc * QsaPrefillBm16Lds::kKStride + kb]);
                        const v4u32 k0b_hi = *reinterpret_cast<const v4u32*>(&sKV.sK_half[lane_rc * QsaPrefillBm16Lds::kKStride + kb + 8u]);
                        const v4u32 k1b_lo = *reinterpret_cast<const v4u32*>(&sKV.sK_half[(16u + lane_rc) * QsaPrefillBm16Lds::kKStride + kb]);
                        const v4u32 k1b_hi = *reinterpret_cast<const v4u32*>(&sKV.sK_half[(16u + lane_rc) * QsaPrefillBm16Lds::kKStride + kb + 8u]);
                        s_acc0 = hix2_wmma_f32_f16(q_frag_b, hix2_wmma_pack_f16x16(k0b_lo, k0b_hi), s_acc0);
                        s_acc1 = hix2_wmma_f32_f16(q_frag_b, hix2_wmma_pack_f16x16(k1b_lo, k1b_hi), s_acc1);
                    }
                }
            } else {
                auto load_shfl_q_a = [&](uint32_t u) -> hix2_f16x16 {
                    const uint32_t kt = half_w * 4u + u;
                    uint4 ql = make_uint4(0u, 0u, 0u, 0u);
                    uint4 qh = make_uint4(0u, 0u, 0u, 0u);
                    if (q_ok) {
                        ql = *reinterpret_cast<G_CPTR(uint4)>(q_row_ptr + d_base + kt * 16u);
                        qh = *reinterpret_cast<G_CPTR(uint4)>(q_row_ptr + d_base + kt * 16u + 8u);
                    }
                    const uint4 qa_lo = lo_half ? ql : make_uint4(
                        hix2_shfl_xor_u32<16>(ql.x), hix2_shfl_xor_u32<16>(ql.y),
                        hix2_shfl_xor_u32<16>(ql.z), hix2_shfl_xor_u32<16>(ql.w));
                    const uint4 qa_hi = lo_half ? qh : make_uint4(
                        hix2_shfl_xor_u32<16>(qh.x), hix2_shfl_xor_u32<16>(qh.y),
                        hix2_shfl_xor_u32<16>(qh.z), hix2_shfl_xor_u32<16>(qh.w));
                    return hix2_wmma_pack_f16x16(
                        v4u32{qa_lo.x, qa_lo.y, qa_lo.z, qa_lo.w},
                        v4u32{qa_hi.x, qa_hi.y, qa_hi.z, qa_hi.w});
                };
                auto load_shfl_q_b = [&](uint32_t u) -> hix2_f16x16 {
                    const uint32_t kt = half_w * 4u + u;
                    uint4 ql = make_uint4(0u, 0u, 0u, 0u);
                    uint4 qh = make_uint4(0u, 0u, 0u, 0u);
                    if (q_ok) {
                        ql = *reinterpret_cast<G_CPTR(uint4)>(q_row_ptr + d_base + kt * 16u);
                        qh = *reinterpret_cast<G_CPTR(uint4)>(q_row_ptr + d_base + kt * 16u + 8u);
                    }
                    const uint4 qb_lo = lo_half ? make_uint4(
                        hix2_shfl_xor_u32<16>(ql.x), hix2_shfl_xor_u32<16>(ql.y),
                        hix2_shfl_xor_u32<16>(ql.z), hix2_shfl_xor_u32<16>(ql.w)) : ql;
                    const uint4 qb_hi = lo_half ? make_uint4(
                        hix2_shfl_xor_u32<16>(qh.x), hix2_shfl_xor_u32<16>(qh.y),
                        hix2_shfl_xor_u32<16>(qh.z), hix2_shfl_xor_u32<16>(qh.w)) : qh;
                    return hix2_wmma_pack_f16x16(
                        v4u32{qb_lo.x, qb_lo.y, qb_lo.z, qb_lo.w},
                        v4u32{qb_hi.x, qb_hi.y, qb_hi.z, qb_hi.w});
                };
                #pragma nounroll
                for (uint32_t g_pair = 0u; g_pair < 2u; ++g_pair) {
                    {
                        hix2_f32x8 g_acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                        hix2_f32x8 g_acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                        #pragma nounroll
                        for (uint32_t sub = 0u; sub < 2u; ++sub) {
                            const uint32_t u = g_pair * 2u + sub;
                            const hix2_f16x16 q_frag_a = load_shfl_q_a(u);
                            const uint32_t ka = d_base + u * 16u;
                            const v4u32 k0a_lo = *reinterpret_cast<const v4u32*>(&sKV.sK_half[lane_rc * QsaPrefillBm16Lds::kKStride + ka]);
                            const v4u32 k0a_hi = *reinterpret_cast<const v4u32*>(&sKV.sK_half[lane_rc * QsaPrefillBm16Lds::kKStride + ka + 8u]);
                            const v4u32 k1a_lo = *reinterpret_cast<const v4u32*>(&sKV.sK_half[(16u + lane_rc) * QsaPrefillBm16Lds::kKStride + ka]);
                            const v4u32 k1a_hi = *reinterpret_cast<const v4u32*>(&sKV.sK_half[(16u + lane_rc) * QsaPrefillBm16Lds::kKStride + ka + 8u]);
                            g_acc0 = hix2_wmma_f32_f16(q_frag_a, hix2_wmma_pack_f16x16(k0a_lo, k0a_hi), g_acc0);
                            g_acc1 = hix2_wmma_f32_f16(q_frag_a, hix2_wmma_pack_f16x16(k1a_lo, k1a_hi), g_acc1);
                        }
                        const uint32_t ga = wg_d * 4u + g_pair;
                        float sc0_a = 0.f, zp0_a = 0.f, sc1_a = 0.f, zp1_a = 0.f;
                        hix2_unpack_h2_word(sKV.s_k_meta[col][ga], sc0_a, zp0_a);
                        hix2_unpack_h2_word(sKV.s_k_meta[16u + col][ga], sc1_a, zp1_a);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const uint32_t rr = wg_m * 16u + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
                            const float qsa = s_lds.s_q_sum[rr][ga];
                            s_acc0[i] = fmaf(g_acc0[i], sc0_a, fmaf(qsa, zp0_a, s_acc0[i]));
                            s_acc1[i] = fmaf(g_acc1[i], sc1_a, fmaf(qsa, zp1_a, s_acc1[i]));
                        }
                    }
                    {
                        hix2_f32x8 g_acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                        hix2_f32x8 g_acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                        #pragma nounroll
                        for (uint32_t sub = 0u; sub < 2u; ++sub) {
                            const uint32_t u = g_pair * 2u + sub;
                            const hix2_f16x16 q_frag_b = load_shfl_q_b(u);
                            const uint32_t kb = d_base + (u + 4u) * 16u;
                            const v4u32 k0b_lo = *reinterpret_cast<const v4u32*>(&sKV.sK_half[lane_rc * QsaPrefillBm16Lds::kKStride + kb]);
                            const v4u32 k0b_hi = *reinterpret_cast<const v4u32*>(&sKV.sK_half[lane_rc * QsaPrefillBm16Lds::kKStride + kb + 8u]);
                            const v4u32 k1b_lo = *reinterpret_cast<const v4u32*>(&sKV.sK_half[(16u + lane_rc) * QsaPrefillBm16Lds::kKStride + kb]);
                            const v4u32 k1b_hi = *reinterpret_cast<const v4u32*>(&sKV.sK_half[(16u + lane_rc) * QsaPrefillBm16Lds::kKStride + kb + 8u]);
                            g_acc0 = hix2_wmma_f32_f16(q_frag_b, hix2_wmma_pack_f16x16(k0b_lo, k0b_hi), g_acc0);
                            g_acc1 = hix2_wmma_f32_f16(q_frag_b, hix2_wmma_pack_f16x16(k1b_lo, k1b_hi), g_acc1);
                        }
                        const uint32_t gb = wg_d * 4u + g_pair + 2u;
                        float sc0_b = 0.f, zp0_b = 0.f, sc1_b = 0.f, zp1_b = 0.f;
                        hix2_unpack_h2_word(sKV.s_k_meta[col][gb], sc0_b, zp0_b);
                        hix2_unpack_h2_word(sKV.s_k_meta[16u + col][gb], sc1_b, zp1_b);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const uint32_t rr = wg_m * 16u + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
                            const float qsb = s_lds.s_q_sum[rr][gb];
                            s_acc0[i] = fmaf(g_acc0[i], sc0_b, fmaf(qsb, zp0_b, s_acc0[i]));
                            s_acc1[i] = fmaf(g_acc1[i], sc1_b, fmaf(qsb, zp1_b, s_acc1[i]));
                        }
                    }
                }
            }
        }
        hix2_lds_barrier();

        // 4. Cross-wg_d reduction & wave-local Softmax (sS and sP are completely disjoint!)
        if (wg_d == 1u) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t rr = wg_m * 16u + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
                sKV.sS[rr][col] = s_acc0[i];
                sKV.sS[rr][16u + col] = s_acc1[i];
            }
        }
        hix2_lds_barrier();

        if (wg_d == 0u) {
            const uint16_t km0 = (col < tile_n) ? s_km[col] : 0u;
            const uint16_t km1 = (16u + col < tile_n) ? s_km[16u + col] : 0u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t rr_loc = static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
                const uint32_t rr = wg_m * 16u + rr_loc;
                const uint32_t tq = rr >> 3;
                const bool vis0 = ((km0 >> tq) & 1u) != 0u;
                const bool vis1 = ((km1 >> tq) & 1u) != 0u;
                const float sv0 = vis0 ? ((s_acc0[i] + sKV.sS[rr][col]) * attn_scale_l2) : -INFINITY;
                const float sv1 = vis1 ? ((s_acc1[i] + sKV.sS[rr][16u + col]) * attn_scale_l2) : -INFINITY;
                float mx = fmaxf(sv0, sv1);
                mx = fmaxf(mx, hix2_qwen4_dpp_row_xor<1>(mx));
                mx = fmaxf(mx, hix2_qwen4_dpp_row_xor<2>(mx));
                mx = fmaxf(mx, hix2_qwen4_dpp_row_xor<4>(mx));
                mx = fmaxf(mx, hix2_qwen4_dpp_row_xor<8>(mx));

                float p0 = 0.0f, p1 = 0.0f;
                float o_scale = 1.0f;
                if (mx > -INFINITY) {
                    const float m_new = fmaxf(m_run[i], mx);
                    o_scale = (m_run[i] == -INFINITY) ? 0.0f : hw_exp2_f32(m_run[i] - m_new);
                    m_run[i] = m_new;
                    p0 = (sv0 == -INFINITY) ? 0.0f : hw_exp2_f32(sv0 - m_new);
                    p1 = (sv1 == -INFINITY) ? 0.0f : hw_exp2_f32(sv1 - m_new);
                    o_acc0[i] *= o_scale; o_acc1[i] *= o_scale;
                    o_acc2[i] *= o_scale; o_acc3[i] *= o_scale;
                    o_acc4[i] *= o_scale; o_acc5[i] *= o_scale;
                    o_acc6[i] *= o_scale; o_acc7[i] *= o_scale;
                }
                if (col == 0u) s_lds.s_oscale[rr] = o_scale;

                float ls = p0 + p1;
                ls += hix2_qwen4_dpp_row_xor<1>(ls);
                ls += hix2_qwen4_dpp_row_xor<2>(ls);
                ls += hix2_qwen4_dpp_row_xor<4>(ls);
                ls += hix2_qwen4_dpp_row_xor<8>(ls);
                l_run[i] = l_run[i] * o_scale + ls;

                const uint16_t p0_hi = hix2_f2h_bits(p0);
                const uint16_t p1_hi = hix2_f2h_bits(p1);
                sKV.sP[rr * kPStride + col] = p0_hi;
                sKV.sP[rr * kPStride + 16u + col] = p1_hi;
                if constexpr (!is_fp16) {
                    sKV.sP_lo[rr * kPStride + col] = hix2_f2h_bits(p0 - hix2_h_bits2f(p0_hi));
                    sKV.sP_lo[rr * kPStride + 16u + col] = hix2_f2h_bits(p1 - hix2_h_bits2f(p1_hi));
                }
            }
        }
        hix2_lds_barrier();

        if (wg_d == 1u) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t rr = wg_m * 16u + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
                const float o_scale = s_lds.s_oscale[rr];
                o_acc0[i] *= o_scale; o_acc1[i] *= o_scale;
                o_acc2[i] *= o_scale; o_acc3[i] *= o_scale;
                o_acc4[i] *= o_scale; o_acc5[i] *= o_scale;
                o_acc6[i] *= o_scale; o_acc7[i] *= o_scale;
            }
        }

        // 5. PV in 2 chunks of 128 dims (64 dims/wg_d concurrently!)
        {
            const uint32_t key_pair = tid >> 5; // 0..15
            const uint32_t seg = tid & 31u;     // 0..31 (4 dims per seg -> 128 dims)
            const uint32_t k0_idx = 2u * key_pair;
            const uint32_t k1_idx = k0_idx + 1u;
            const bool k0_ok = (k0_idx < tile_n);
            const bool k1_ok = (k1_idx < tile_n);
            const uint64_t r0 = k0_ok ? (static_cast<uint64_t>(s_kp[k0_idx]) + pool_recs) : 0ull;
            const uint64_t r1 = k1_ok ? (static_cast<uint64_t>(s_kp[k1_idx]) + pool_recs) : 0ull;
            const uint32_t d_lds0 = seg * 4u;
            const uint32_t q_row = wg_m * 16u + lane_rc;

            #pragma unroll
            for (uint32_t half_d = 0u; half_d < 2u; ++half_d) {
                const uint32_t actual_d = (seg >> 4) * 128u + half_d * 64u + (seg & 15u) * 4u;
                if constexpr (is_fp16) {
                    uint2 va = make_uint2(0u, 0u);
                    uint2 vb = make_uint2(0u, 0u);
                    if (k0_ok) va = *reinterpret_cast<G_CPTR(uint2)>(kv_pool_bytes + r0 * 512ull + actual_d * 2ull);
                    if (k1_ok) vb = *reinterpret_cast<G_CPTR(uint2)>(kv_pool_bytes + r1 * 512ull + actual_d * 2ull);
                    const uint32_t vaw[2] = {va.x, va.y};
                    const uint32_t vbw[2] = {vb.x, vb.y};
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const uint32_t dl = d_lds0 + static_cast<uint32_t>(j) * 2u;
                        *reinterpret_cast<uint32_t*>(&sKV.sVt[dl * kVtStride + k0_idx]) =
                            __builtin_amdgcn_perm(vbw[j], vaw[j], 0x05040100u);
                        *reinterpret_cast<uint32_t*>(&sKV.sVt[(dl + 1u) * kVtStride + k0_idx]) =
                            __builtin_amdgcn_perm(vbw[j], vaw[j], 0x07060302u);
                    }
                } else {
                    const uint32_t grp = actual_d >> 5;
                    const uint32_t in_g = actual_d & 31u;
                    uint2 v0_hi = make_uint2(0u, 0u), v0_lo = make_uint2(0u, 0u);
                    uint2 v1_hi = make_uint2(0u, 0u), v1_lo = make_uint2(0u, 0u);
                    if (k0_ok) {
                        G_CPTR(uint8_t) vr0 = kv_pool_bytes + r0 * 288ull;
                        const uint32_t b4 = *reinterpret_cast<G_CPTR(uint32_t)>(vr0 + grp * 32u + in_g);
                        const uint32_t m = *reinterpret_cast<G_CPTR(uint32_t)>(vr0 + 256u + grp * 4u);
                        hix2_qwen4_dequant_i8x4_to_fp16x4_hilo(b4, m, v0_hi, v0_lo);
                    }
                    if (k1_ok) {
                        G_CPTR(uint8_t) vr1 = kv_pool_bytes + r1 * 288ull;
                        const uint32_t b4 = *reinterpret_cast<G_CPTR(uint32_t)>(vr1 + grp * 32u + in_g);
                        const uint32_t m = *reinterpret_cast<G_CPTR(uint32_t)>(vr1 + 256u + grp * 4u);
                        hix2_qwen4_dequant_i8x4_to_fp16x4_hilo(b4, m, v1_hi, v1_lo);
                    }
                    const uint32_t v0w[2] = {v0_hi.x, v0_hi.y};
                    const uint32_t v1w[2] = {v1_hi.x, v1_hi.y};
                    const uint32_t v0lw[2] = {v0_lo.x, v0_lo.y};
                    const uint32_t v1lw[2] = {v1_lo.x, v1_lo.y};
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const uint32_t dl = d_lds0 + static_cast<uint32_t>(j) * 2u;
                        *reinterpret_cast<uint32_t*>(&sKV.sVt[dl * kVtStride + k0_idx]) =
                            __builtin_amdgcn_perm(v1w[j], v0w[j], 0x05040100u);
                        *reinterpret_cast<uint32_t*>(&sKV.sVt[(dl + 1u) * kVtStride + k0_idx]) =
                            __builtin_amdgcn_perm(v1w[j], v0w[j], 0x07060302u);
                        *reinterpret_cast<uint32_t*>(&sKV.sVt_lo[dl * kVtStride + k0_idx]) =
                            __builtin_amdgcn_perm(v1lw[j], v0lw[j], 0x05040100u);
                        *reinterpret_cast<uint32_t*>(&sKV.sVt_lo[(dl + 1u) * kVtStride + k0_idx]) =
                            __builtin_amdgcn_perm(v1lw[j], v0lw[j], 0x07060302u);
                    }
                }
                hix2_lds_barrier();

                const uint32_t d_off_lds = wg_d * 64u + lane_rc;
                auto& acc_a = (half_d == 0u) ? o_acc0 : o_acc4;
                auto& acc_b = (half_d == 0u) ? o_acc1 : o_acc5;
                auto& acc_c = (half_d == 0u) ? o_acc2 : o_acc6;
                auto& acc_d = (half_d == 0u) ? o_acc3 : o_acc7;
                #pragma unroll
                for (uint32_t ki = 0u; ki < 2u; ++ki) {
                    const v4u32 p_lo = *reinterpret_cast<const v4u32*>(&sKV.sP[q_row * kPStride + ki * 16u]);
                    const v4u32 p_hi = *reinterpret_cast<const v4u32*>(&sKV.sP[q_row * kPStride + ki * 16u + 8u]);
                    const hix2_f16x16 p_frag = hix2_wmma_pack_f16x16(p_lo, p_hi);
                    hix2_f16x16 plo_frag;
                    if constexpr (!is_fp16) {
                        const v4u32 plo_lo = *reinterpret_cast<const v4u32*>(&sKV.sP_lo[q_row * kPStride + ki * 16u]);
                        const v4u32 plo_hi = *reinterpret_cast<const v4u32*>(&sKV.sP_lo[q_row * kPStride + ki * 16u + 8u]);
                        plo_frag = hix2_wmma_pack_f16x16(plo_lo, plo_hi);
                    }
                    auto wmma_tile = [&](uint32_t d_sub, hix2_f32x8& dst) {
                        const v4u32 v_lo = *reinterpret_cast<const v4u32*>(&sKV.sVt[(d_off_lds + d_sub) * kVtStride + ki * 16u]);
                        const v4u32 v_hi = *reinterpret_cast<const v4u32*>(&sKV.sVt[(d_off_lds + d_sub) * kVtStride + ki * 16u + 8u]);
                        const hix2_f16x16 vf = hix2_wmma_pack_f16x16(v_lo, v_hi);
                        dst = hix2_wmma_f32_f16(p_frag, vf, dst);
                        if constexpr (!is_fp16) {
                            dst = hix2_wmma_f32_f16(plo_frag, vf, dst);
                            const v4u32 vlo_lo = *reinterpret_cast<const v4u32*>(&sKV.sVt_lo[(d_off_lds + d_sub) * kVtStride + ki * 16u]);
                            const v4u32 vlo_hi = *reinterpret_cast<const v4u32*>(&sKV.sVt_lo[(d_off_lds + d_sub) * kVtStride + ki * 16u + 8u]);
                            dst = hix2_wmma_f32_f16(p_frag, hix2_wmma_pack_f16x16(vlo_lo, vlo_hi), dst);
                        }
                    };
                    wmma_tile(0u, acc_a);
                    wmma_tile(16u, acc_b);
                    wmma_tile(32u, acc_c);
                    wmma_tile(48u, acc_d);
                    __builtin_amdgcn_sched_barrier(0);
                }
                hix2_lds_barrier();
            }
        }
    }

    // Epilogue: store final gated FP16 output or split partials
    if constexpr (!IsSplit) {
        if (wg_d == 0u && col == 0u) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t rr = wg_m * 16u + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
                s_lds.s_oscale[rr] = (l_run[i] > 0.0f) ? __builtin_amdgcn_rcpf(l_run[i]) : 0.0f;
            }
        }
        hix2_lds_barrier();
        G_CPTR(uint16_t) gate_base = reinterpret_cast<G_CPTR(uint16_t)>(pm.gate_va);
        G_PTR(uint16_t) out_base = reinterpret_cast<G_PTR(uint16_t)>(pm.out_va);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t rr = wg_m * 16u + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
            const uint32_t tq = rr >> 3;
            const uint32_t g = rr & 7u;
            if (tq >= ntok || g >= gqa) continue;
            const uint32_t h = pm.kh * gqa + g;
            const float inv_l = s_lds.s_oscale[rr];
            const uint64_t q_off = (static_cast<uint64_t>(pm.t0 + tq) * pm.num_q_heads + h) * kD;
            auto store_gated = [&](uint32_t n_idx, float o_val) {
                const uint32_t d = d_base + n_idx * 16u + col;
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
        G_PTR(float) ml_base = reinterpret_cast<G_PTR(float)>(pm.partial_ml_va);
        G_PTR(float) acc_base = reinterpret_cast<G_PTR(float)>(pm.partial_acc_va);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t rr = wg_m * 16u + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
            const uint32_t tq = rr >> 3;
            const uint32_t g = rr & 7u;
            if (tq >= ntok || g >= gqa) continue;
            const uint32_t h = pm.kh * gqa + g;
            const uint64_t hs_idx = (static_cast<uint64_t>(pm.t0 + tq) * pm.num_q_heads + h) * pm.num_splits + pm.sp;
            if (wg_d == 0u && col == 0u) {
                ml_base[hs_idx * 2u + 0u] = (l_run[i] > 0.0f) ? (m_run[i] * kLn2) : -1.0e30f;
                ml_base[hs_idx * 2u + 1u] = l_run[i];
            }
            G_PTR(float) dst = acc_base + hs_idx * kD;
            hix2_store_nt_f32(&dst[d_base + 0u + col], o_acc0[i]);
            hix2_store_nt_f32(&dst[d_base + 16u + col], o_acc1[i]);
            hix2_store_nt_f32(&dst[d_base + 32u + col], o_acc2[i]);
            hix2_store_nt_f32(&dst[d_base + 48u + col], o_acc3[i]);
            hix2_store_nt_f32(&dst[d_base + 64u + col], o_acc4[i]);
            hix2_store_nt_f32(&dst[d_base + 80u + col], o_acc5[i]);
            hix2_store_nt_f32(&dst[d_base + 96u + col], o_acc6[i]);
            hix2_store_nt_f32(&dst[d_base + 112u + col], o_acc7[i]);
        }
    }
}
#else
template <bool IsSplit, bool IsFp16, uint32_t kMaxPasses, uint32_t kChunkBR>
__device__ __forceinline__ void hix2_qsa_prefill_bm16_rdna2_pass(
    QsaPrefillBm16Lds& s_lds,
    const QsaPrefillParams& pm) {
    constexpr bool is_fp16 = IsFp16;
    constexpr uint32_t kBC = QsaPrefillBm16Lds::kBC;
    constexpr uint32_t kD = QsaPrefillBm16Lds::kD;
    constexpr uint32_t kRows = QsaPrefillBm16Lds::kRows;
    constexpr uint32_t kThreads = QsaPrefillBm16Lds::kThreads;
    constexpr uint32_t kKStride = QsaPrefillBm16Lds::kKStride;
    constexpr float kLn2 = 0.6931471805599453f;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t slot = tid >> 3;        // 0..31 (wave*4 + rg)
    const uint32_t kg = tid & 7u;          // 0..7
    const uint32_t gqa = pm.num_q_heads / pm.num_kv_heads;
    const uint32_t chunk_br = (kMaxPasses == 1u) ? ((gqa <= 4u) ? kChunkBR : (32u / gqa)) : kChunkBR;
    const uint32_t ntok = (pm.m_tokens - pm.t0 < chunk_br) ? (pm.m_tokens - pm.t0) : chunk_br;
    const uint32_t active_rows = ntok * gqa;
    const uint64_t pool_recs = static_cast<uint64_t>(pm.num_kv_heads) * pm.block_size;
    const float attn_scale_l2 = pm.attn_scale * HIX2_LOG2E;

    auto& sKV = s_lds.sKV;
    auto& s_kp = s_lds.s_kp;
    auto& s_km = s_lds.s_km;

    if (tid < kRows) {
        s_lds.s_m_run[tid] = -INFINITY;
        s_lds.s_l_run[tid] = 0.0f;
    }

    uint32_t tqg_packed = 0u;
    float q_sc[kMaxPasses];
    uint32_t q_i8[kMaxPasses][8];
    #pragma unroll
    for (uint32_t p = 0u; p < kMaxPasses; ++p) {
        const uint32_t rr = p * 32u + slot;
        const uint32_t tq = rr / gqa;
        const uint32_t g = rr - tq * gqa;
        tqg_packed |= ((tq << 3) | g) << (p * 10u);
        q_sc[p] = 0.0f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) q_i8[p][u] = 0u;
        if constexpr (!is_fp16) {
            if (rr < active_rows) {
                const uint32_t h = pm.kh * gqa + g;
                G_CPTR(uint16_t) qp = reinterpret_cast<G_CPTR(uint16_t)>(pm.q_va) +
                    (static_cast<uint64_t>(pm.t0 + tq) * pm.num_q_heads + h) * kD + kg * 32u;
                uint4 qv[4];
                float qs = 0.0f;
                float q_max = 0.0f;
                #pragma unroll
                for (uint32_t u = 0u; u < 4u; ++u) {
                    qv[u] = reinterpret_cast<G_CPTR(uint4)>(qp)[u];
                    const uint32_t w[4] = {qv[u].x, qv[u].y, qv[u].z, qv[u].w};
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float a0, a1;
                        hix2_unpack_h2_word(w[k], a0, a1);
                        qs += a0 + a1;
                        q_max = fmaxf(q_max, fmaxf(fabsf(a0), fabsf(a1)));
                    }
                }
                s_lds.s_q_sum[rr][kg] = qs;
                q_sc[p] = q_max * (1.0f / 127.0f);
                const float inv_q = (q_max > 0.0f) ? (127.0f / q_max) : 0.0f;
                #pragma unroll
                for (uint32_t u = 0u; u < 4u; ++u) {
                    float f0, f1, f2, f3, f4, f5, f6, f7;
                    hix2_unpack_h2_word(qv[u].x, f0, f1);
                    hix2_unpack_h2_word(qv[u].y, f2, f3);
                    hix2_unpack_h2_word(qv[u].z, f4, f5);
                    hix2_unpack_h2_word(qv[u].w, f6, f7);
                    q_i8[p][u * 2u + 0u] = hix2_pack_i8x4_from_f(f0, f1, f2, f3, inv_q);
                    q_i8[p][u * 2u + 1u] = hix2_pack_i8x4_from_f(f4, f5, f6, f7, inv_q);
                }
            }
        }
    }
    f32x4 o_acc[kMaxPasses][8];
    #pragma unroll
    for (uint32_t p = 0u; p < kMaxPasses; ++p) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) o_acc[p][i] = f32x4{0.f, 0.f, 0.f, 0.f};
    }

    uint32_t dense_tile = 0u;
    uint32_t dense_hi = 0u;
    if (pm.use_sparse == 0u) {
        if (tid < kRows) { /* initialized above */ }
        hix2_lds_barrier();
        const uint32_t p_first = pm.pos_start + pm.t0;
        const uint32_t hi_all = (p_first + ntok < pm.seq_len_total) ? (p_first + ntok) : pm.seq_len_total;
        const uint32_t n_tiles_dense = (hi_all + kBC - 1u) / kBC;
        dense_tile = IsSplit ? ((pm.sp * n_tiles_dense) / pm.num_splits) : 0u;
        dense_hi = IsSplit ? (((pm.sp + 1u) * n_tiles_dense) / pm.num_splits) : n_tiles_dense;
    } else {
        if (tid < 8u) s_lds.s_tail_sel_u32[tid] = 0u;
        hix2_lds_barrier();
        const uint32_t p_first = pm.pos_start + pm.t0;
        const uint32_t R = (pm.compress_ratio > 0u) ? pm.compress_ratio : 1u;
        const uint32_t n_vis_tot = pm.seq_len_total / R;
        const uint32_t n_vis_q0 = (p_first + 1u) / R;
        const uint32_t n_vis_first = (n_vis_q0 < n_vis_tot) ? n_vis_q0 : n_vis_tot;
        if (n_vis_first == 0u) {
            for (uint32_t tq = 0u; tq < ntok; ++tq) {
                const uint32_t t_abs = pm.t0 + tq;
                const uint32_t n_sel_tq = reinterpret_cast<G_CPTR(uint32_t)>(pm.sel_counts_va)[t_abs];
                G_CPTR(uint32_t) sb_tq = reinterpret_cast<G_CPTR(uint32_t)>(pm.sel_blocks_va) +
                                         static_cast<uint64_t>(t_abs) * pm.max_sel_blocks;
                for (uint32_t i = tid; i < n_sel_tq; i += kThreads) {
                    const uint32_t b = sb_tq[i];
                    if (b < 16u) {
                        atomicOr(&s_lds.s_tail_sel_u32[b >> 1], (1u << tq) << ((b & 1u) * 16u));
                    }
                }
            }
            hix2_lds_barrier();
            if (tid == 0u) s_lds.sp_st.sp_phase = 3u;
            hix2_lds_barrier();
        }
    }

    while (true) {
        uint32_t tile_n = 0u;
        if (pm.use_sparse == 0u) {
            if (dense_tile < dense_hi) {
                const uint32_t p_first = pm.pos_start + pm.t0;
                const uint32_t hi_all = (p_first + ntok < pm.seq_len_total) ? (p_first + ntok) : pm.seq_len_total;
                const uint16_t full_mask = static_cast<uint16_t>((1u << ntok) - 1u);
                const uint32_t n0 = dense_tile * kBC;
                const uint32_t rem = hi_all - n0;
                tile_n = (rem < kBC) ? rem : kBC;
                if (tid < tile_n) {
                    const uint32_t kp = n0 + tid;
                    s_kp[tid] = hix2_qsa_resolve_rec_idx(pm, kp);
                    uint16_t m_kp = 0u;
                    if (n0 + kBC - 1u <= p_first && n0 + kBC <= pm.seq_len_total) {
                        m_kp = full_mask;
                    } else {
                        for (uint32_t tq = 0u; tq < ntok; ++tq) {
                            const uint32_t p_tq = pm.pos_start + pm.t0 + tq;
                            if (kp <= p_tq && kp < pm.seq_len_total) m_kp |= static_cast<uint16_t>(1u << tq);
                        }
                    }
                    s_km[tid] = m_kp;
                }
                ++dense_tile;
            }
        } else {
            tile_n = hix2_qsa_next_sparse_tile<
                IsSplit,
                kChunkBR,
                QsaPrefillBm16Lds::kBC,
                QsaPrefillBm16Lds::kThreads,
                QsaPrefillBm16Lds::kWinBlks,
                QsaPrefillBm16Lds::kStepBlks,
                QsaPrefillBm16Lds::kWaves>(
                pm, s_lds.sp_st, s_lds.s_blk_mask_u32, s_lds.s_comp_blk, s_kp, s_km, s_lds.s_wave_scan,
                s_lds.s_tail_sel_u32, tid, chunk_br);
        }
        if (tile_n == 0u) break;
        if (pm.use_sparse == 0u) hix2_lds_barrier();

        // 2 & 3. QK^T -> sS[rr][0..31] (or direct sv0..sv3 in registers when kMaxPasses == 1 && !is_fp16)
        float sv0 = 0.f, sv1 = 0.f, sv2 = 0.f, sv3 = 0.f;
        if constexpr (is_fp16) {
            uint32_t t_qk = tid;
            asm("" : "+v"(t_qk));
            const uint32_t key_loc = t_qk >> 4;  // 0..15
            const uint32_t seg16 = t_qk & 15u;   // 0..15 (16 dims/seg = 2x uint4)
            const uint32_t slot_q = t_qk >> 3;
            const uint32_t kg_q = t_qk & 7u;
            const uint32_t d_off_q = kg_q * 32u;
            G_CPTR(uint8_t) kv_bytes = reinterpret_cast<G_CPTR(uint8_t)>(pm.kv_pool_va);
            G_CPTR(uint16_t) q_ptr_base = reinterpret_cast<G_CPTR(uint16_t)>(pm.q_va);
            #pragma nounroll
            for (uint32_t k_half = 0u; k_half < 2u; ++k_half) {
                const uint32_t k_abs = k_half * 16u + key_loc;
                if (k_abs < tile_n) {
                    G_CPTR(uint4) k4 = reinterpret_cast<G_CPTR(uint4)>(
                        kv_bytes + static_cast<uint64_t>(s_kp[k_abs]) * 512ull);
                    *reinterpret_cast<uint4*>(&sKV.sK_half[key_loc * kKStride + seg16 * 16u]) = k4[seg16 * 2u];
                    *reinterpret_cast<uint4*>(&sKV.sK_half[key_loc * kKStride + seg16 * 16u + 8u]) = k4[seg16 * 2u + 1u];
                } else {
                    *reinterpret_cast<uint4*>(&sKV.sK_half[key_loc * kKStride + seg16 * 16u]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&sKV.sK_half[key_loc * kKStride + seg16 * 16u + 8u]) = make_uint4(0u, 0u, 0u, 0u);
                }
                hix2_lds_barrier();

                #pragma unroll
                for (uint32_t p = 0u; p < kMaxPasses; ++p) {
                    const uint32_t rr = p * 32u + slot_q;
                    if (rr >= active_rows) continue;
                    const uint32_t pk = (tqg_packed >> (p * 10u)) & 1023u;
                    const uint32_t tq = pk >> 3;
                    const uint32_t g = pk & 7u;
                    const uint32_t h = pm.kh * gqa + g;
                    G_CPTR(uint16_t) qp = q_ptr_base + (static_cast<uint64_t>(pm.t0 + tq) * pm.num_q_heads + h) * kD + d_off_q;

                    #pragma nounroll
                    for (uint32_t kb = 0u; kb < 2u; ++kb) {
                        float d[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                        #pragma nounroll
                        for (uint32_t u = 0u; u < 4u; ++u) {
                            const uint4 qv = reinterpret_cast<G_CPTR(uint4)>(qp)[u];
                            #pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                const uint4 kv = *reinterpret_cast<const uint4*>(
                                    &sKV.sK_half[(kb * 8u + j) * kKStride + d_off_q + u * 8u]);
                                d[j] = hix2_dot2_u32(qv.x, kv.x, d[j]);
                                d[j] = hix2_dot2_u32(qv.y, kv.y, d[j]);
                                d[j] = hix2_dot2_u32(qv.z, kv.z, d[j]);
                                d[j] = hix2_dot2_u32(qv.w, kv.w, d[j]);
                                __builtin_amdgcn_sched_barrier(0);
                            }
                        }
                        float h4[4];
                        #pragma unroll
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            const float a = ((kg_q & 4u) == 0u) ? d[j] : d[j + 4u];
                            const float b = ((kg_q & 4u) == 0u) ? d[j + 4u] : d[j];
                            h4[j] = a + hix2_shfl_xor_f32<4>(b);
                        }
                        float h2[2];
                        #pragma unroll
                        for (uint32_t j = 0u; j < 2u; ++j) {
                            const float a = ((kg_q & 2u) == 0u) ? h4[j] : h4[j + 2u];
                            const float b = ((kg_q & 2u) == 0u) ? h4[j + 2u] : h4[j];
                            h2[j] = a + hix2_shfl_xor_f32<2>(b);
                        }
                        const float a1 = ((kg_q & 1u) == 0u) ? h2[0] : h2[1];
                        const float b1 = ((kg_q & 1u) == 0u) ? h2[1] : h2[0];
                        const float score = a1 + hix2_shfl_xor_f32<1>(b1);
                        sKV.sS[rr][k_half * 16u + kb * 8u + kg_q] = score;
                    }
                }
                if (k_half == 0u) hix2_lds_barrier();
            }
        } else {
            uint32_t t_qk = tid;
            asm("" : "+v"(t_qk));
            const uint32_t key = t_qk >> 3;  // 0..31
            const uint32_t seg = t_qk & 7u;  // 0..7 (32 dims/seg = 2x uint4)
            const uint32_t slot_q = key;
            const uint32_t kg_q = seg;
            const uint32_t k_swz_u4 = (seg >> 2) & 1u;
            G_CPTR(uint8_t) kv_bytes = reinterpret_cast<G_CPTR(uint8_t)>(pm.kv_pool_va);
            if (key < tile_n) {
                G_CPTR(uint8_t) k_rec = kv_bytes + static_cast<uint64_t>(s_kp[key]) * 288ull;
                G_CPTR(uint4) k4 = reinterpret_cast<G_CPTR(uint4)>(k_rec + seg * 32u);
                reinterpret_cast<uint4*>(&sKV.sK_i8[key * QsaPrefillBm16Lds::kKI8StrideU32 + seg * 8u])[k_swz_u4] = k4[0];
                reinterpret_cast<uint4*>(&sKV.sK_i8[key * QsaPrefillBm16Lds::kKI8StrideU32 + seg * 8u])[1u ^ k_swz_u4] = k4[1];
                sKV.s_k_meta_i8[seg][key] = *reinterpret_cast<G_CPTR(uint32_t)>(k_rec + 256u + seg * 4u);
            } else {
                reinterpret_cast<uint4*>(&sKV.sK_i8[key * QsaPrefillBm16Lds::kKI8StrideU32 + seg * 8u])[0] = make_uint4(0u, 0u, 0u, 0u);
                reinterpret_cast<uint4*>(&sKV.sK_i8[key * QsaPrefillBm16Lds::kKI8StrideU32 + seg * 8u])[1] = make_uint4(0u, 0u, 0u, 0u);
                sKV.s_k_meta_i8[seg][key] = 0u;
            }
            hix2_lds_barrier();

            #pragma unroll
            for (uint32_t p = 0u; p < kMaxPasses; ++p) {
                const uint32_t rr = p * 32u + slot_q;
                if (rr >= active_rows) continue;

                #pragma nounroll
                for (uint32_t kb = 0u; kb < 4u; ++kb) {
                    int32_t idot[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                    uint4 kv_cur = reinterpret_cast<const uint4*>(
                        &sKV.sK_i8[(kb * 8u) * QsaPrefillBm16Lds::kKI8StrideU32 + kg_q * 8u])[k_swz_u4];
                    #pragma unroll
                    for (uint32_t step = 0u; step < 16u; ++step) {
                        const uint32_t u = step >> 3;
                        const uint32_t j = step & 7u;
                        uint4 kv_next = kv_cur;
                        if (step + 1u < 16u) {
                            const uint32_t nu = (step + 1u) >> 3;
                            const uint32_t nj = (step + 1u) & 7u;
                            kv_next = reinterpret_cast<const uint4*>(
                                &sKV.sK_i8[(kb * 8u + nj) * QsaPrefillBm16Lds::kKI8StrideU32 + kg_q * 8u])[nu ^ k_swz_u4];
                        }
                        const uint32_t q0 = q_i8[p][u * 4u + 0u];
                        const uint32_t q1 = q_i8[p][u * 4u + 1u];
                        const uint32_t q2 = q_i8[p][u * 4u + 2u];
                        const uint32_t q3 = q_i8[p][u * 4u + 3u];
                        idot[j] = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(kv_cur.x), idot[j]);
                        idot[j] = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(kv_cur.y), idot[j]);
                        idot[j] = sdot4_i8(static_cast<int32_t>(q2), static_cast<int32_t>(kv_cur.z), idot[j]);
                        idot[j] = sdot4_i8(static_cast<int32_t>(q3), static_cast<int32_t>(kv_cur.w), idot[j]);
                        kv_cur = kv_next;
                    }
                    const uint4 meta0 = *reinterpret_cast<const uint4*>(&sKV.s_k_meta_i8[kg_q][kb * 8u]);
                    const uint4 meta1 = *reinterpret_cast<const uint4*>(&sKV.s_k_meta_i8[kg_q][kb * 8u + 4u]);
                    const uint32_t meta_w[8] = {meta0.x, meta0.y, meta0.z, meta0.w, meta1.x, meta1.y, meta1.z, meta1.w};
                    float d[8];
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        float k_sc = 0.0f, k_zp = 0.0f;
                        hix2_unpack_h2_word(meta_w[j], k_sc, k_zp);
                        d[j] = fmaf(static_cast<float>(idot[j]) * q_sc[p], k_sc, s_lds.s_q_sum[rr][kg_q] * k_zp);
                    }
                    float h4[4];
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const float a = ((kg_q & 4u) == 0u) ? d[j] : d[j + 4u];
                        const float b = ((kg_q & 4u) == 0u) ? d[j + 4u] : d[j];
                        h4[j] = a + hix2_shfl_xor_f32<4>(b);
                    }
                    float h2[2];
                    #pragma unroll
                    for (uint32_t j = 0u; j < 2u; ++j) {
                        const float a = ((kg_q & 2u) == 0u) ? h4[j] : h4[j + 2u];
                        const float b = ((kg_q & 2u) == 0u) ? h4[j + 2u] : h4[j];
                        h2[j] = a + hix2_shfl_xor_f32<2>(b);
                    }
                    const float a1 = ((kg_q & 1u) == 0u) ? h2[0] : h2[1];
                    const float b1 = ((kg_q & 1u) == 0u) ? h2[1] : h2[0];
                    const float score = a1 + hix2_shfl_xor_f32<1>(b1);
                    if constexpr (kMaxPasses == 1u) {
                        if (kb == 0u) sv0 = score;
                        else if (kb == 1u) sv1 = score;
                        else if (kb == 2u) sv2 = score;
                        else sv3 = score;
                    } else {
                        sKV.sS[rr][kb * 8u + kg_q] = score;
                    }
                }
            }
        }

        // 4. Wave-local Softmax in-place in Region B (zero cross-wave barriers!)
        if constexpr (kMaxPasses > 1u || is_fp16) asm volatile("" ::: "memory");
        {
            uint32_t t_sm = tid;
            asm("" : "+v"(t_sm));
            const uint32_t slot_s = t_sm >> 3;
            const uint32_t kg_s = t_sm & 7u;
            #pragma unroll
            for (uint32_t p = 0u; p < kMaxPasses; ++p) {
                const uint32_t rr = p * 32u + slot_s;
                if (rr >= active_rows) continue;
                const uint32_t tq = (tqg_packed >> (p * 10u + 3u)) & 127u;
                float sv[4];
                float mx = -INFINITY;
                #pragma unroll
                for (uint32_t kb = 0u; kb < 4u; ++kb) {
                    const uint32_t k0 = kb * 8u + kg_s;
                    const bool vis = (k0 < tile_n) && (((s_km[k0] >> tq) & 1u) != 0u);
                    float raw_s;
                    if constexpr (kMaxPasses == 1u && !is_fp16) {
                        raw_s = (kb == 0u) ? sv0 : ((kb == 1u) ? sv1 : ((kb == 2u) ? sv2 : sv3));
                    } else {
                        raw_s = sKV.sS[rr][k0];
                    }
                    const float v = vis ? (raw_s * attn_scale_l2) : -INFINITY;
                    sv[kb] = v;
                    mx = fmaxf(mx, v);
                }
                mx = fmaxf(mx, hix2_shfl_xor_f32<1>(mx));
                mx = fmaxf(mx, hix2_shfl_xor_f32<2>(mx));
                mx = fmaxf(mx, hix2_shfl_xor_f32<4>(mx));

                float pv[4] = {0.f, 0.f, 0.f, 0.f};
                if (mx > -INFINITY) {
                    const float m_old = s_lds.s_m_run[rr];
                    const float l_old = s_lds.s_l_run[rr];
                    const float m_new = fmaxf(m_old, mx);
                    const float o_scale = (m_old == -INFINITY) ? 0.0f : hw_exp2_f32(m_old - m_new);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) o_acc[p][i] *= o_scale;
                    float ls = 0.0f;
                    #pragma unroll
                    for (uint32_t kb = 0u; kb < 4u; ++kb) {
                        const float pval = (sv[kb] == -INFINITY) ? 0.0f : hw_exp2_f32(sv[kb] - m_new);
                        pv[kb] = pval;
                        ls += pval;
                    }
                    ls += hix2_shfl_xor_f32<1>(ls);
                    ls += hix2_shfl_xor_f32<2>(ls);
                    ls += hix2_shfl_xor_f32<4>(ls);
                    if (kg_s == 0u) {
                        s_lds.s_m_run[rr] = m_new;
                        s_lds.s_l_run[rr] = l_old * o_scale + ls;
                    }
                }
                asm volatile("" ::: "memory");
                #pragma unroll
                for (uint32_t kb = 0u; kb < 4u; ++kb) {
                    const uint32_t k0 = kb * 8u + kg_s;
                    if constexpr (is_fp16) {
                        const uint16_t ph = hix2_f2h_bits(pv[kb]);
                        sKV.sP_pair[rr].hi[k0] = ph;
                        sKV.sP_pair[rr].lo[k0] = hix2_f2h_bits(pv[kb] - hix2_h_bits2f(ph));
                    } else {
                        sKV.sP_f32[rr][k0] = pv[kb];
                    }
                }
            }
        }
        hix2_lds_barrier();

        // 5. PV (V overwrites Region A, completely disjoint from Region B's sP!)
        if constexpr (is_fp16) {
            uint32_t t_pv = tid;
            asm("" : "+v"(t_pv));
            const uint32_t m = t_pv >> 5;   // 0..7 (8 key-pairs)
            const uint32_t d8 = t_pv & 31u; // 0..31 (8 dims/thread = 256 dims)
            const uint32_t slot_p = t_pv >> 3;
            const uint32_t kg_p = t_pv & 7u;
            G_CPTR(uint8_t) kv_bytes = reinterpret_cast<G_CPTR(uint8_t)>(pm.kv_pool_va);
            #pragma nounroll
            for (uint32_t k_half = 0u; k_half < 2u; ++k_half) {
                const uint32_t ka = k_half * 16u + 2u * m;
                const uint32_t kb = ka + 1u;
                uint4 va = make_uint4(0u, 0u, 0u, 0u);
                uint4 vb = make_uint4(0u, 0u, 0u, 0u);
                if (ka < tile_n) {
                    va = reinterpret_cast<G_CPTR(uint4)>(
                        kv_bytes + (static_cast<uint64_t>(s_kp[ka]) + pool_recs) * 512ull)[d8];
                }
                if (kb < tile_n) {
                    vb = reinterpret_cast<G_CPTR(uint4)>(
                        kv_bytes + (static_cast<uint64_t>(s_kp[kb]) + pool_recs) * 512ull)[d8];
                }
                const uint32_t p0 = __builtin_amdgcn_perm(vb.x, va.x, 0x05040100u);
                const uint32_t p1 = __builtin_amdgcn_perm(vb.x, va.x, 0x07060302u);
                const uint32_t p2 = __builtin_amdgcn_perm(vb.y, va.y, 0x05040100u);
                const uint32_t p3 = __builtin_amdgcn_perm(vb.y, va.y, 0x07060302u);
                *reinterpret_cast<uint4*>(&sKV.sV_half[m][d8 >> 2][(d8 & 3u) * 8u]) = make_uint4(p0, p1, p2, p3);
                const uint32_t p4 = __builtin_amdgcn_perm(vb.z, va.z, 0x05040100u);
                const uint32_t p5 = __builtin_amdgcn_perm(vb.z, va.z, 0x07060302u);
                const uint32_t p6 = __builtin_amdgcn_perm(vb.w, va.w, 0x05040100u);
                const uint32_t p7 = __builtin_amdgcn_perm(vb.w, va.w, 0x07060302u);
                *reinterpret_cast<uint4*>(&sKV.sV_half[m][d8 >> 2][(d8 & 3u) * 8u + 4u]) = make_uint4(p4, p5, p6, p7);
                hix2_lds_barrier();

                #pragma nounroll
                for (uint32_t mi = 0u; mi < 8u; ++mi) {
                    uint32_t pwh[kMaxPasses], pwl[kMaxPasses];
                    #pragma unroll
                    for (uint32_t p = 0u; p < kMaxPasses; ++p) {
                        const uint32_t rr = p * 32u + slot_p;
                        if (rr < active_rows) {
                            pwh[p] = *reinterpret_cast<const uint32_t*>(&sKV.sP_pair[rr].hi[k_half * 16u + mi * 2u]);
                            pwl[p] = *reinterpret_cast<const uint32_t*>(&sKV.sP_pair[rr].lo[k_half * 16u + mi * 2u]);
                        } else {
                            pwh[p] = 0u;
                            pwl[p] = 0u;
                        }
                    }
                    #pragma unroll
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        const uint4 vw = *reinterpret_cast<const uint4*>(&sKV.sV_half[mi][kg_p][i * 4u]);
                        #pragma unroll
                        for (uint32_t p = 0u; p < kMaxPasses; ++p) {
                            o_acc[p][i][0] = hix2_dot2_u32(pwh[p], vw.x, o_acc[p][i][0]);
                            o_acc[p][i][1] = hix2_dot2_u32(pwh[p], vw.y, o_acc[p][i][1]);
                            o_acc[p][i][2] = hix2_dot2_u32(pwh[p], vw.z, o_acc[p][i][2]);
                            o_acc[p][i][3] = hix2_dot2_u32(pwh[p], vw.w, o_acc[p][i][3]);
                            o_acc[p][i][0] = hix2_dot2_u32(pwl[p], vw.x, o_acc[p][i][0]);
                            o_acc[p][i][1] = hix2_dot2_u32(pwl[p], vw.y, o_acc[p][i][1]);
                            o_acc[p][i][2] = hix2_dot2_u32(pwl[p], vw.z, o_acc[p][i][2]);
                            o_acc[p][i][3] = hix2_dot2_u32(pwl[p], vw.w, o_acc[p][i][3]);
                        }
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }
                hix2_lds_barrier();
            }
        } else {
            uint32_t t_pv = tid;
            asm("" : "+v"(t_pv));
            const uint32_t q_grp = t_pv >> 5;          // 0..7 (groups of 4 keys)
            const uint32_t sub_k = (t_pv >> 3) & 3u;   // 0..3 (key within group)
            const uint32_t seg8 = t_pv & 7u;           // 0..7 (32 dims/seg = 256 dims)
            const uint32_t slot_p = t_pv >> 3;         // 0..31
            const uint32_t kg_p = seg8;                // 0..7
            const uint32_t v_key = t_pv >> 3;          // 0..31
            G_CPTR(uint8_t) kv_bytes = reinterpret_cast<G_CPTR(uint8_t)>(pm.kv_pool_va);
            uint4 v_my0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 v_my1 = make_uint4(0u, 0u, 0u, 0u);
            uint32_t v_meta_val = 0u;
            if (v_key < tile_n) {
                const uint64_t vr_idx = static_cast<uint64_t>(s_kp[v_key]) + pool_recs;
                G_CPTR(uint8_t) v_rec = kv_bytes + vr_idx * 288ull;
                G_CPTR(uint4) v4 = reinterpret_cast<G_CPTR(uint4)>(v_rec + seg8 * 32u);
                v_my0 = v4[0];
                v_my1 = v4[1];
                v_meta_val = *reinterpret_cast<G_CPTR(uint32_t)>(v_rec + 256u + seg8 * 4u);
            }
            {
                const uint32_t vw[8] = {v_my0.x, v_my0.y, v_my0.z, v_my0.w, v_my1.x, v_my1.y, v_my1.z, v_my1.w};
                const uint32_t d_sub = (sub_k >> 1) | ((sub_k & 1u) << 1);
                const uint32_t col_swz = q_grp ^ (seg8 & 4u);
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t partner1 = hix2_qsa_dpp_row_xor_u32<8>(vw[j]);
                    const uint32_t p_a = ((sub_k & 1u) == 0u)
                        ? __builtin_amdgcn_perm(partner1, vw[j], 0x05010400u)
                        : __builtin_amdgcn_perm(vw[j], partner1, 0x07030602u);
                    const uint32_t partner2 = hix2_shfl_xor_u32<16>(p_a);
                    const uint32_t out_w = ((sub_k & 2u) == 0u)
                        ? __builtin_amdgcn_perm(partner2, p_a, 0x05040100u)
                        : __builtin_amdgcn_perm(p_a, partner2, 0x07060302u);
                    sKV.sV_i8_t[4u * j + d_sub][seg8][col_swz] = out_w;
                }
            }
            sKV.s_v_meta_i8[seg8][v_key] = v_meta_val;
            hix2_lds_barrier();

            // Zero-point accumulation + dynamic per-tile per-row P quantization + sdot4_i8 PV
            const uint32_t q_off = kg_p & 4u;
            #pragma unroll
            for (uint32_t p = 0u; p < kMaxPasses; ++p) {
                const uint32_t rr = p * 32u + slot_p;
                if (rr >= active_rows) continue;
                float zp_acc = 0.0f;
                float max_p = 0.0f;
                if constexpr (kMaxPasses == 1u) {
                    float p_sc[32];
                    #pragma unroll
                    for (uint32_t q = 0u; q < 8u; ++q) {
                        const float4 pv4 = *reinterpret_cast<const float4*>(&sKV.sP_f32[rr][q * 4u]);
                        const uint4 mv4 = *reinterpret_cast<const uint4*>(&sKV.s_v_meta_i8[kg_p][q * 4u]);
                        float sc0, zp0, sc1, zp1, sc2, zp2, sc3, zp3;
                        hix2_unpack_h2_word(mv4.x, sc0, zp0);
                        hix2_unpack_h2_word(mv4.y, sc1, zp1);
                        hix2_unpack_h2_word(mv4.z, sc2, zp2);
                        hix2_unpack_h2_word(mv4.w, sc3, zp3);
                        zp_acc = fmaf(pv4.x, zp0, zp_acc);
                        zp_acc = fmaf(pv4.y, zp1, zp_acc);
                        zp_acc = fmaf(pv4.z, zp2, zp_acc);
                        zp_acc = fmaf(pv4.w, zp3, zp_acc);
                        const float ps0 = pv4.x * sc0;
                        const float ps1 = pv4.y * sc1;
                        const float ps2 = pv4.z * sc2;
                        const float ps3 = pv4.w * sc3;
                        p_sc[q * 4u + 0u] = ps0;
                        p_sc[q * 4u + 1u] = ps1;
                        p_sc[q * 4u + 2u] = ps2;
                        p_sc[q * 4u + 3u] = ps3;
                        max_p = fmaxf(max_p, fabsf(ps0));
                        max_p = fmaxf(max_p, fabsf(ps1));
                        max_p = fmaxf(max_p, fabsf(ps2));
                        max_p = fmaxf(max_p, fabsf(ps3));
                        if ((q & 1u) == 1u) __builtin_amdgcn_sched_barrier(0);
                    }
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        o_acc[p][i][0] += zp_acc; o_acc[p][i][1] += zp_acc;
                        o_acc[p][i][2] += zp_acc; o_acc[p][i][3] += zp_acc;
                    }
                    if (max_p > 1.0e-30f) {
                        const float p_dn = max_p * (1.0f / 127.0f);
                        const float inv_p = 127.0f * __builtin_amdgcn_rcpf(max_p);
                        uint32_t p_i8[8];
                        #pragma unroll
                        for (uint32_t q = 0u; q < 8u; ++q) {
                            p_i8[q] = hix2_pack_i8x4_from_f(
                                p_sc[q * 4u + 0u], p_sc[q * 4u + 1u], p_sc[q * 4u + 2u], p_sc[q * 4u + 3u], inv_p);
                        }
                        uint4 v0 = *reinterpret_cast<const uint4*>(&sKV.sV_i8_t[0][kg_p][q_off]);
                        uint4 v1 = *reinterpret_cast<const uint4*>(&sKV.sV_i8_t[0][kg_p][4u ^ q_off]);
                        #pragma unroll
                        for (uint32_t d_i = 0u; d_i < 32u; ++d_i) {
                            uint4 v0_next = v0;
                            uint4 v1_next = v1;
                            if (d_i + 1u < 32u) {
                                v0_next = *reinterpret_cast<const uint4*>(&sKV.sV_i8_t[d_i + 1u][kg_p][q_off]);
                                v1_next = *reinterpret_cast<const uint4*>(&sKV.sV_i8_t[d_i + 1u][kg_p][4u ^ q_off]);
                            }
                            int32_t idot = 0;
                            idot = sdot4_i8(static_cast<int32_t>(p_i8[0]), static_cast<int32_t>(v0.x), idot);
                            idot = sdot4_i8(static_cast<int32_t>(p_i8[1]), static_cast<int32_t>(v0.y), idot);
                            idot = sdot4_i8(static_cast<int32_t>(p_i8[2]), static_cast<int32_t>(v0.z), idot);
                            idot = sdot4_i8(static_cast<int32_t>(p_i8[3]), static_cast<int32_t>(v0.w), idot);
                            idot = sdot4_i8(static_cast<int32_t>(p_i8[4]), static_cast<int32_t>(v1.x), idot);
                            idot = sdot4_i8(static_cast<int32_t>(p_i8[5]), static_cast<int32_t>(v1.y), idot);
                            idot = sdot4_i8(static_cast<int32_t>(p_i8[6]), static_cast<int32_t>(v1.z), idot);
                            idot = sdot4_i8(static_cast<int32_t>(p_i8[7]), static_cast<int32_t>(v1.w), idot);
                            const uint32_t d_grp = d_i >> 2;
                            const uint32_t d_sub = d_i & 3u;
                            o_acc[p][d_grp][d_sub] = fmaf(
                                static_cast<float>(idot), p_dn, o_acc[p][d_grp][d_sub]);
                            v0 = v0_next;
                            v1 = v1_next;
                        }
                    }
                } else {
                    #pragma nounroll
                    for (uint32_t q = 0u; q < 8u; ++q) {
                        const float4 pv4 = *reinterpret_cast<const float4*>(&sKV.sP_f32[rr][q * 4u]);
                        const uint4 mv4 = *reinterpret_cast<const uint4*>(&sKV.s_v_meta_i8[kg_p][q * 4u]);
                        float sc0, zp0, sc1, zp1, sc2, zp2, sc3, zp3;
                        hix2_unpack_h2_word(mv4.x, sc0, zp0);
                        hix2_unpack_h2_word(mv4.y, sc1, zp1);
                        hix2_unpack_h2_word(mv4.z, sc2, zp2);
                        hix2_unpack_h2_word(mv4.w, sc3, zp3);
                        zp_acc = fmaf(pv4.x, zp0, zp_acc);
                        zp_acc = fmaf(pv4.y, zp1, zp_acc);
                        zp_acc = fmaf(pv4.z, zp2, zp_acc);
                        zp_acc = fmaf(pv4.w, zp3, zp_acc);
                        max_p = fmaxf(max_p, fabsf(pv4.x * sc0));
                        max_p = fmaxf(max_p, fabsf(pv4.y * sc1));
                        max_p = fmaxf(max_p, fabsf(pv4.z * sc2));
                        max_p = fmaxf(max_p, fabsf(pv4.w * sc3));
                    }
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        o_acc[p][i][0] += zp_acc; o_acc[p][i][1] += zp_acc;
                        o_acc[p][i][2] += zp_acc; o_acc[p][i][3] += zp_acc;
                    }
                    if (max_p > 1.0e-30f) {
                        const float p_dn = max_p * (1.0f / 127.0f);
                        const float inv_p = 127.0f * __builtin_amdgcn_rcpf(max_p);
                        uint32_t p_i8[8];
                        #pragma unroll
                        for (uint32_t q = 0u; q < 8u; ++q) {
                            const float4 pv4 = *reinterpret_cast<const float4*>(&sKV.sP_f32[rr][q * 4u]);
                            const uint4 mv4 = *reinterpret_cast<const uint4*>(&sKV.s_v_meta_i8[kg_p][q * 4u]);
                            const float sc0 = hix2_h_bits2f(static_cast<uint16_t>(mv4.x & 0xFFFFu));
                            const float sc1 = hix2_h_bits2f(static_cast<uint16_t>(mv4.y & 0xFFFFu));
                            const float sc2 = hix2_h_bits2f(static_cast<uint16_t>(mv4.z & 0xFFFFu));
                            const float sc3 = hix2_h_bits2f(static_cast<uint16_t>(mv4.w & 0xFFFFu));
                            p_i8[q] = hix2_pack_i8x4_from_f(
                                pv4.x * sc0, pv4.y * sc1, pv4.z * sc2, pv4.w * sc3, inv_p);
                        }
                        uint4 v0 = *reinterpret_cast<const uint4*>(&sKV.sV_i8_t[0][kg_p][q_off]);
                        uint4 v1 = *reinterpret_cast<const uint4*>(&sKV.sV_i8_t[0][kg_p][4u ^ q_off]);
                        #pragma unroll
                        for (uint32_t d_i = 0u; d_i < 32u; ++d_i) {
                            uint4 v0_next = v0;
                            uint4 v1_next = v1;
                            if (d_i + 1u < 32u) {
                                v0_next = *reinterpret_cast<const uint4*>(&sKV.sV_i8_t[d_i + 1u][kg_p][q_off]);
                                v1_next = *reinterpret_cast<const uint4*>(&sKV.sV_i8_t[d_i + 1u][kg_p][4u ^ q_off]);
                            }
                            int32_t idot = 0;
                            idot = sdot4_i8(static_cast<int32_t>(p_i8[0]), static_cast<int32_t>(v0.x), idot);
                            idot = sdot4_i8(static_cast<int32_t>(p_i8[1]), static_cast<int32_t>(v0.y), idot);
                            idot = sdot4_i8(static_cast<int32_t>(p_i8[2]), static_cast<int32_t>(v0.z), idot);
                            idot = sdot4_i8(static_cast<int32_t>(p_i8[3]), static_cast<int32_t>(v0.w), idot);
                            idot = sdot4_i8(static_cast<int32_t>(p_i8[4]), static_cast<int32_t>(v1.x), idot);
                            idot = sdot4_i8(static_cast<int32_t>(p_i8[5]), static_cast<int32_t>(v1.y), idot);
                            idot = sdot4_i8(static_cast<int32_t>(p_i8[6]), static_cast<int32_t>(v1.z), idot);
                            idot = sdot4_i8(static_cast<int32_t>(p_i8[7]), static_cast<int32_t>(v1.w), idot);
                            const uint32_t d_grp = d_i >> 2;
                            const uint32_t d_sub = d_i & 3u;
                            o_acc[p][d_grp][d_sub] = fmaf(
                                static_cast<float>(idot), p_dn, o_acc[p][d_grp][d_sub]);
                            v0 = v0_next;
                            v1 = v1_next;
                        }
                    }
                }
            }
            hix2_lds_barrier();
        }
    }

    // Epilogue: store final gated FP16 output or split partials
    {
        uint32_t t_ep = tid;
        asm("" : "+v"(t_ep));
        const uint32_t slot_e = t_ep >> 3;
        const uint32_t kg_e = t_ep & 7u;
        const uint32_t d_off_e = kg_e * 32u;
        #pragma unroll
        for (uint32_t p = 0u; p < kMaxPasses; ++p) {
            const uint32_t rr = p * 32u + slot_e;
            if (rr >= active_rows) continue;
            const uint32_t pk = (tqg_packed >> (p * 10u)) & 1023u;
            const uint32_t tq = pk >> 3;
            const uint32_t g = pk & 7u;
            const uint32_t h = pm.kh * gqa + g;
            const float m_r = s_lds.s_m_run[rr];
            const float l_r = s_lds.s_l_run[rr];
            if constexpr (!IsSplit) {
                const float inv_l = (l_r > 0.0f) ? __builtin_amdgcn_rcpf(l_r) : 0.0f;
                const uint64_t q_off = (static_cast<uint64_t>(pm.t0 + tq) * pm.num_q_heads + h) * kD + d_off_e;
                G_CPTR(uint4) gate4 = reinterpret_cast<G_CPTR(uint4)>(reinterpret_cast<G_CPTR(uint16_t)>(pm.gate_va) + q_off);
                G_PTR(uint2) out2 = reinterpret_cast<G_PTR(uint2)>(reinterpret_cast<G_PTR(uint16_t)>(pm.out_va) + q_off);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint4 g4 = hix2_load_uint4_slc(&gate4[i], 1u);
                    float g0, g1, g2f, g3;
                    hix2_unpack_h2_word(g4.x, g0, g1);
                    hix2_unpack_h2_word(g4.y, g2f, g3);
                    const float s0 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g0 * HIX2_LOG2E));
                    const float s1 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g1 * HIX2_LOG2E));
                    const float s2 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g2f * HIX2_LOG2E));
                    const float s3 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g3 * HIX2_LOG2E));
                    out2[2 * i] = make_uint2(
                        hix2_pack_h2_bits((o_acc[p][2 * i][0] * inv_l) * s0, (o_acc[p][2 * i][1] * inv_l) * s1),
                        hix2_pack_h2_bits((o_acc[p][2 * i][2] * inv_l) * s2, (o_acc[p][2 * i][3] * inv_l) * s3));
                    hix2_unpack_h2_word(g4.z, g0, g1);
                    hix2_unpack_h2_word(g4.w, g2f, g3);
                    const float s4 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g0 * HIX2_LOG2E));
                    const float s5 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g1 * HIX2_LOG2E));
                    const float s6 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g2f * HIX2_LOG2E));
                    const float s7 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g3 * HIX2_LOG2E));
                    out2[2 * i + 1] = make_uint2(
                        hix2_pack_h2_bits((o_acc[p][2 * i + 1][0] * inv_l) * s4, (o_acc[p][2 * i + 1][1] * inv_l) * s5),
                        hix2_pack_h2_bits((o_acc[p][2 * i + 1][2] * inv_l) * s6, (o_acc[p][2 * i + 1][3] * inv_l) * s7));
                }
            } else {
                const uint64_t hs_idx = (static_cast<uint64_t>(pm.t0 + tq) * pm.num_q_heads + h) * pm.num_splits + pm.sp;
                if (kg_e == 0u) {
                    G_PTR(float) ml = reinterpret_cast<G_PTR(float)>(pm.partial_ml_va) + hs_idx * 2u;
                    ml[0] = (l_r > 0.0f) ? (m_r * kLn2) : -1.0e30f;
                    ml[1] = l_r;
                }
                G_PTR(float) acc_dst = reinterpret_cast<G_PTR(float)>(pm.partial_acc_va) + hs_idx * kD + d_off_e;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    hix2_store_nt_f4(acc_dst + i * 4, o_acc[p][i][0], o_acc[p][i][1], o_acc[p][i][2], o_acc[p][i][3]);
                }
            }
        }
    }
}

// Exact bounded unsigned division via FP32 reciprocal (avoids inlining the
// multi-instruction integer udiv expansion and its SGPR liveness into split
// QSA prefill kernels). Split dense bounds keep the quotient well below 2^23,
// so the reciprocal estimate is within 1 of floor(n / d).
__device__ __forceinline__ uint32_t hix2_qsa_udiv_u32_rcp(uint32_t n, uint32_t d) {
    const float inv = __builtin_amdgcn_rcpf(static_cast<float>(d));
    uint32_t q = static_cast<uint32_t>(static_cast<float>(n) * inv);
    const uint32_t prod = q * d;
    if (prod > n) {
        --q;
    } else if (n - prod >= d) {
        ++q;
    }
    return q;
}

template <bool IsSplit, bool IsFp16, uint32_t kChunkBR, typename LdsT>
__device__ __forceinline__ void hix2_qsa_prefill_bm16_rdna2_p1(
    LdsT& s_lds,
    const QsaPrefillParams& pm) {
    constexpr bool is_fp16 = IsFp16;
    constexpr uint32_t kBC = LdsT::kBC;
    constexpr uint32_t kD = LdsT::kD;
    constexpr uint32_t kThreads = LdsT::kThreads;
    constexpr uint32_t kKStride = LdsT::kKStride;
    constexpr float kLn2 = 0.6931471805599453f;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t gqa = pm.num_q_heads / pm.num_kv_heads;
    const uint32_t chunk_br = (gqa <= 4u) ? kChunkBR : (32u / gqa);
    const uint32_t ntok = (pm.m_tokens - pm.t0 < chunk_br) ? (pm.m_tokens - pm.t0) : chunk_br;
    const uint32_t active_rows = ntok * gqa;
    const uint64_t pool_recs = static_cast<uint64_t>(pm.num_kv_heads) * pm.block_size;
    const float attn_scale_l2 = pm.attn_scale * HIX2_LOG2E;

    auto& sKV = s_lds.sKV;
    auto& s_kp = s_lds.s_kp;
    auto& s_km = s_lds.s_km;

    uint32_t tqg_packed = 0u;
    float q_sum_mine = 0.0f;
    float q_sc_mine = 0.0f;
    uint32_t q_i8[2][4];
    {
        uint32_t t_init = tid;
        asm("" : "+v"(t_init));
        const uint32_t slot = t_init >> 4;
        const uint32_t kg = t_init & 15u;
        const uint32_t half16 = kg & 1u;
        float q_sum_tmp[2] = {0.0f, 0.0f};
        float q_sc_tmp[2] = {0.0f, 0.0f};
        #pragma unroll
        for (uint32_t p = 0u; p < 2u; ++p) {
            const uint32_t rr = slot * 2u + p;
            const uint32_t tq = rr / gqa;
            const uint32_t g = rr - tq * gqa;
            tqg_packed |= ((tq << 3) | g) << (p * 10u);
            #pragma unroll
            for (int u = 0; u < 4; ++u) q_i8[p][u] = 0u;
            if constexpr (!is_fp16) {
                float qs_16 = 0.0f;
                float q_max_16 = 0.0f;
                uint4 qv[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
                if (rr < active_rows) {
                    const uint32_t h = pm.kh * gqa + g;
                    G_CPTR(uint16_t) qp = reinterpret_cast<G_CPTR(uint16_t)>(pm.q_va) +
                        (static_cast<uint64_t>(pm.t0 + tq) * pm.num_q_heads + h) * kD + kg * 16u;
                    #pragma unroll
                    for (uint32_t u = 0u; u < 2u; ++u) {
                        qv[u] = reinterpret_cast<G_CPTR(uint4)>(qp)[u];
                        const uint32_t w[4] = {qv[u].x, qv[u].y, qv[u].z, qv[u].w};
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            float a0, a1;
                            hix2_unpack_h2_word(w[k], a0, a1);
                            qs_16 += a0 + a1;
                            q_max_16 = fmaxf(q_max_16, fmaxf(fabsf(a0), fabsf(a1)));
                        }
                    }
                }
                const float qs = qs_16 + hix2_qsa_dpp_row_xor_f32<1>(qs_16);
                const float q_max = hix2_qsa_dpp_row_max_f32<1>(q_max_16);
                q_sum_tmp[p] = qs;
                q_sc_tmp[p] = q_max * (1.0f / 127.0f);
                const float inv_q = (q_max > 0.0f) ? (127.0f * __builtin_amdgcn_rcpf(q_max)) : 0.0f;
                #pragma unroll
                for (uint32_t u = 0u; u < 2u; ++u) {
                    float f0, f1, f2, f3, f4, f5, f6, f7;
                    hix2_unpack_h2_word(qv[u].x, f0, f1);
                    hix2_unpack_h2_word(qv[u].y, f2, f3);
                    hix2_unpack_h2_word(qv[u].z, f4, f5);
                    hix2_unpack_h2_word(qv[u].w, f6, f7);
                    q_i8[p][u * 2u + 0u] = hix2_pack_i8x4_from_f(f0, f1, f2, f3, inv_q);
                    q_i8[p][u * 2u + 1u] = hix2_pack_i8x4_from_f(f4, f5, f6, f7, inv_q);
                }
            }
        }
        q_sum_mine = ((half16 == 0u) ? q_sum_tmp[0] : q_sum_tmp[1]) * attn_scale_l2;
        q_sc_mine = ((half16 == 0u) ? q_sc_tmp[0] : q_sc_tmp[1]) * attn_scale_l2;
    }

    float m_mine = -INFINITY;
    float l_mine = 0.0f;
    f32x4 o_acc[2][4];
    #pragma unroll
    for (uint32_t p = 0u; p < 2u; ++p) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) o_acc[p][i] = f32x4{0.f, 0.f, 0.f, 0.f};
    }

    uint32_t dense_tile = 0u;
    uint32_t dense_hi = 0u;
    if (pm.use_sparse == 0u) {
        hix2_lds_barrier();
        const uint32_t p_first = pm.pos_start + pm.t0;
        const uint32_t hi_all = (p_first + ntok < pm.seq_len_total) ? (p_first + ntok) : pm.seq_len_total;
        const uint32_t n_tiles_dense = (hi_all + kBC - 1u) / kBC;
        if constexpr (IsSplit) {
            dense_tile = hix2_qsa_udiv_u32_rcp(pm.sp * n_tiles_dense, pm.num_splits);
            dense_hi = hix2_qsa_udiv_u32_rcp((pm.sp + 1u) * n_tiles_dense, pm.num_splits);
        } else {
            dense_tile = 0u;
            dense_hi = n_tiles_dense;
        }
    } else {
        if (tid < 8u) s_lds.s_tail_sel_u32[tid] = 0u;
        hix2_lds_barrier();
        const uint32_t p_first = pm.pos_start + pm.t0;
        const uint32_t R = (pm.compress_ratio > 0u) ? pm.compress_ratio : 1u;
        const uint32_t n_vis_tot = pm.seq_len_total / R;
        const uint32_t n_vis_q0 = (p_first + 1u) / R;
        const uint32_t n_vis_first = (n_vis_q0 < n_vis_tot) ? n_vis_q0 : n_vis_tot;
        if (n_vis_first == 0u) {
            for (uint32_t tq = 0u; tq < ntok; ++tq) {
                const uint32_t t_abs = pm.t0 + tq;
                const uint32_t n_sel_tq = reinterpret_cast<G_CPTR(uint32_t)>(pm.sel_counts_va)[t_abs];
                G_CPTR(uint32_t) sb_tq = reinterpret_cast<G_CPTR(uint32_t)>(pm.sel_blocks_va) +
                                         static_cast<uint64_t>(t_abs) * pm.max_sel_blocks;
                for (uint32_t i = tid; i < n_sel_tq; i += kThreads) {
                    const uint32_t b = sb_tq[i];
                    if (b < 16u) {
                        atomicOr(&s_lds.s_tail_sel_u32[b >> 1], (1u << tq) << ((b & 1u) * 16u));
                    }
                }
            }
            hix2_lds_barrier();
            if (tid == 0u) s_lds.sp_st.sp_phase = 3u;
            hix2_lds_barrier();
        }
    }

    while (true) {
        uint32_t tile_n = 0u;
        if (pm.use_sparse == 0u) {
            if (dense_tile < dense_hi) {
                const uint32_t p_first = pm.pos_start + pm.t0;
                const uint32_t hi_all = (p_first + ntok < pm.seq_len_total) ? (p_first + ntok) : pm.seq_len_total;
                const uint16_t full_mask = static_cast<uint16_t>((1u << ntok) - 1u);
                const uint32_t n0 = dense_tile * kBC;
                const uint32_t rem = hi_all - n0;
                tile_n = (rem < kBC) ? rem : kBC;
                if (tid < tile_n) {
                    const uint32_t kp = n0 + tid;
                    s_kp[tid] = hix2_qsa_resolve_rec_idx(pm, kp);
                    uint16_t m_kp = 0u;
                    if (n0 + kBC - 1u <= p_first && n0 + kBC <= pm.seq_len_total) {
                        m_kp = full_mask;
                    } else {
                        for (uint32_t tq = 0u; tq < ntok; ++tq) {
                            const uint32_t p_tq = pm.pos_start + pm.t0 + tq;
                            if (kp <= p_tq && kp < pm.seq_len_total) m_kp |= static_cast<uint16_t>(1u << tq);
                        }
                    }
                    s_km[tid] = m_kp;
                }
                ++dense_tile;
            }
        } else {
            tile_n = hix2_qsa_next_sparse_tile<
                IsSplit,
                kChunkBR,
                LdsT::kBC,
                LdsT::kThreads,
                LdsT::kWinBlks,
                LdsT::kStepBlks,
                LdsT::kWaves,
                false>(
                pm, s_lds.sp_st, s_lds.s_blk_mask_u32, s_lds.s_comp_blk, s_kp, s_km,
                s_lds.s_wave_scan, s_lds.s_tail_sel_u32, tid, chunk_br);
        }
        if (tile_n == 0u) break;
        if (pm.use_sparse == 0u) hix2_lds_barrier();

        // 2 & 3. QK^T -> register sv0..sv3 (half16==0 holds p=0, half16==1 holds p=1)
        float sv0 = 0.f, sv1 = 0.f, sv2 = 0.f, sv3 = 0.f;
        uint4 v_my0_pref = make_uint4(0u, 0u, 0u, 0u);
        uint4 v_my1_pref = make_uint4(0u, 0u, 0u, 0u);
        uint32_t v_meta_pref = 0u;
        if constexpr (is_fp16) {
            uint32_t t_qk = tid;
            asm("" : "+v"(t_qk));
            const uint32_t key_loc = t_qk >> 4;  // 0..15
            const uint32_t seg16 = t_qk & 15u;   // 0..15 (16 dims/seg = 2x uint4)
            const uint32_t slot_q = t_qk >> 4;
            const uint32_t kg_q = t_qk & 15u;
            const uint32_t half16_q = kg_q & 1u;
            const uint32_t d_off_q = kg_q * 16u;
            G_CPTR(uint8_t) kv_bytes = reinterpret_cast<G_CPTR(uint8_t)>(pm.kv_pool_va);
            G_CPTR(uint16_t) q_ptr_base = reinterpret_cast<G_CPTR(uint16_t)>(pm.q_va);
            const uint32_t pk0 = tqg_packed & 1023u;
            const uint32_t pk1 = (tqg_packed >> 10) & 1023u;
            G_CPTR(uint16_t) qp0 = q_ptr_base + (static_cast<uint64_t>(pm.t0 + (pk0 >> 3)) * pm.num_q_heads + (pm.kh * gqa + (pk0 & 7u))) * kD + d_off_q;
            G_CPTR(uint16_t) qp1 = q_ptr_base + (static_cast<uint64_t>(pm.t0 + (pk1 >> 3)) * pm.num_q_heads + (pm.kh * gqa + (pk1 & 7u))) * kD + d_off_q;
            const bool r0_ok = (slot_q * 2u < active_rows);
            const bool r1_ok = (slot_q * 2u + 1u < active_rows);
            const uint32_t use_kv_slc = (gridDim.x <= 1u) ? 1u : 0u;

            #pragma nounroll
            for (uint32_t k_half = 0u; k_half < 2u; ++k_half) {
                const uint32_t k_abs = k_half * 16u + key_loc;
                if (k_abs < tile_n) {
                    G_CPTR(uint4) k4 = reinterpret_cast<G_CPTR(uint4)>(
                        kv_bytes + static_cast<uint64_t>(s_kp[k_abs]) * 512ull);
                    *reinterpret_cast<uint4*>(&sKV.sK_half[key_loc * kKStride + seg16 * 16u]) = hix2_load_uint4_slc(&k4[seg16 * 2u], use_kv_slc);
                    *reinterpret_cast<uint4*>(&sKV.sK_half[key_loc * kKStride + seg16 * 16u + 8u]) = hix2_load_uint4_slc(&k4[seg16 * 2u + 1u], use_kv_slc);
                } else {
                    *reinterpret_cast<uint4*>(&sKV.sK_half[key_loc * kKStride + seg16 * 16u]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&sKV.sK_half[key_loc * kKStride + seg16 * 16u + 8u]) = make_uint4(0u, 0u, 0u, 0u);
                }
                hix2_lds_barrier();

                if (r0_ok) {
                    #pragma nounroll
                    for (uint32_t kb = 0u; kb < 2u; ++kb) {
                        float d0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                        float d1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                        #pragma nounroll
                        for (uint32_t u = 0u; u < 2u; ++u) {
                            const uint4 qv0 = static_cast<uint4>(reinterpret_cast<G_CPTR(uint4)>(qp0)[u]);
                            const uint4 qv1 = r1_ok ? static_cast<uint4>(reinterpret_cast<G_CPTR(uint4)>(qp1)[u]) : make_uint4(0u, 0u, 0u, 0u);
                            uint4 kv_cur = *reinterpret_cast<const uint4*>(
                                &sKV.sK_half[(kb * 8u) * kKStride + d_off_q + u * 8u]);
                            #pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                uint4 kv_next = kv_cur;
                                if (j + 1u < 8u) {
                                    kv_next = *reinterpret_cast<const uint4*>(
                                        &sKV.sK_half[(kb * 8u + j + 1u) * kKStride + d_off_q + u * 8u]);
                                }
                                d0[j] = hix2_dot2_u32(qv0.x, kv_cur.x, d0[j]);
                                d0[j] = hix2_dot2_u32(qv0.y, kv_cur.y, d0[j]);
                                d0[j] = hix2_dot2_u32(qv0.z, kv_cur.z, d0[j]);
                                d0[j] = hix2_dot2_u32(qv0.w, kv_cur.w, d0[j]);
                                d1[j] = hix2_dot2_u32(qv1.x, kv_cur.x, d1[j]);
                                d1[j] = hix2_dot2_u32(qv1.y, kv_cur.y, d1[j]);
                                d1[j] = hix2_dot2_u32(qv1.z, kv_cur.z, d1[j]);
                                d1[j] = hix2_dot2_u32(qv1.w, kv_cur.w, d1[j]);
                                kv_cur = kv_next;
                                if ((j & 1u) == 1u) __builtin_amdgcn_sched_barrier(0);
                            }
                        }
                        float dg[8];
                        #pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            const float my_d = (half16_q == 0u) ? d0[j] : d1[j];
                            const float oth_d = (half16_q == 0u) ? d1[j] : d0[j];
                            dg[j] = my_d + hix2_qsa_dpp_row_xor_f32<1>(oth_d);
                        }
                        const uint32_t grp_q = kg_q >> 1;
                        float h4[4];
                        #pragma unroll
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            const float a = ((grp_q & 4u) == 0u) ? dg[j] : dg[j + 4u];
                            const float b = ((grp_q & 4u) == 0u) ? dg[j + 4u] : dg[j];
                            h4[j] = a + hix2_qsa_dpp_row_xor_f32<8>(b);
                        }
                        float h2[2];
                        #pragma unroll
                        for (uint32_t j = 0u; j < 2u; ++j) {
                            const float a = ((grp_q & 2u) == 0u) ? h4[j] : h4[j + 2u];
                            const float b = ((grp_q & 2u) == 0u) ? h4[j + 2u] : h4[j];
                            h2[j] = a + hix2_qsa_dpp_row_xor_f32<4>(b);
                        }
                        const float a1 = ((grp_q & 1u) == 0u) ? h2[0] : h2[1];
                        const float b1 = ((grp_q & 1u) == 0u) ? h2[1] : h2[0];
                        const float score = a1 + hix2_qsa_dpp_row_xor_f32<2>(b1);
                        const uint32_t idx = k_half * 2u + kb;
                        if (idx == 0u) sv0 = score;
                        else if (idx == 1u) sv1 = score;
                        else if (idx == 2u) sv2 = score;
                        else sv3 = score;
                    }
                }
                if (k_half == 0u) hix2_lds_barrier();
            }
        } else {
            uint32_t t_qk = tid;
            asm("" : "+v"(t_qk));
            const uint32_t key = t_qk >> 3;  // 0..31
            const uint32_t seg = t_qk & 7u;  // 0..7 (32 dims/seg = 2x uint4)
            const uint32_t slot_q = t_qk >> 4;
            const uint32_t kg_q = t_qk & 15u;
            const uint32_t grp_q = kg_q >> 1;
            const uint32_t half16_q = kg_q & 1u;
            G_CPTR(uint8_t) kv_bytes = reinterpret_cast<G_CPTR(uint8_t)>(pm.kv_pool_va);
            if (key < tile_n) {
                G_CPTR(uint8_t) k_rec = kv_bytes + static_cast<uint64_t>(s_kp[key]) * 288ull;
                G_CPTR(uint4) k4 = reinterpret_cast<G_CPTR(uint4)>(k_rec + seg * 32u);
                const uint4 km0 = k4[0];
                const uint4 km1 = k4[1];
                const uint32_t k_meta = *reinterpret_cast<G_CPTR(uint32_t)>(k_rec + 256u + seg * 4u);
                reinterpret_cast<uint4*>(&sKV.sK_i8[key * QsaPrefillBm16Lds::kKI8StrideU32 + seg * 8u])[0] = km0;
                reinterpret_cast<uint4*>(&sKV.sK_i8[key * QsaPrefillBm16Lds::kKI8StrideU32 + seg * 8u])[1] = km1;
                sKV.s_k_meta_i8[seg][key] = k_meta;
                __builtin_amdgcn_sched_barrier(0);
                G_CPTR(uint8_t) v_rec = k_rec + pool_recs * 288ull;
                G_CPTR(uint4) v4 = reinterpret_cast<G_CPTR(uint4)>(v_rec + seg * 32u);
                v_my0_pref = v4[0];
                v_my1_pref = v4[1];
                v_meta_pref = *reinterpret_cast<G_CPTR(uint32_t)>(v_rec + 256u + seg * 4u);
            } else {
                reinterpret_cast<uint4*>(&sKV.sK_i8[key * QsaPrefillBm16Lds::kKI8StrideU32 + seg * 8u])[0] = make_uint4(0u, 0u, 0u, 0u);
                reinterpret_cast<uint4*>(&sKV.sK_i8[key * QsaPrefillBm16Lds::kKI8StrideU32 + seg * 8u])[1] = make_uint4(0u, 0u, 0u, 0u);
                sKV.s_k_meta_i8[seg][key] = 0u;
            }
            hix2_lds_barrier();

            if (slot_q * 2u < active_rows) {
                #pragma nounroll
                for (uint32_t kb = 0u; kb < 4u; ++kb) {
                    float d[8];
                    uint4 kv_cur = reinterpret_cast<const uint4*>(
                        &sKV.sK_i8[(kb * 8u) * LdsT::kKI8StrideU32 + grp_q * 8u])[half16_q];
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        uint4 kv_next = kv_cur;
                        if (j + 1u < 8u) {
                            kv_next = reinterpret_cast<const uint4*>(
                                &sKV.sK_i8[(kb * 8u + j + 1u) * LdsT::kKI8StrideU32 + grp_q * 8u])[half16_q];
                        }
                        int32_t idot0 = hix2_qsa_sdot4_init(static_cast<int32_t>(q_i8[0][0]), static_cast<int32_t>(kv_cur.x));
                        idot0 = sdot4_i8(static_cast<int32_t>(q_i8[0][1]), static_cast<int32_t>(kv_cur.y), idot0);
                        idot0 = sdot4_i8(static_cast<int32_t>(q_i8[0][2]), static_cast<int32_t>(kv_cur.z), idot0);
                        idot0 = sdot4_i8(static_cast<int32_t>(q_i8[0][3]), static_cast<int32_t>(kv_cur.w), idot0);
                        int32_t idot1 = hix2_qsa_sdot4_init(static_cast<int32_t>(q_i8[1][0]), static_cast<int32_t>(kv_cur.x));
                        idot1 = sdot4_i8(static_cast<int32_t>(q_i8[1][1]), static_cast<int32_t>(kv_cur.y), idot1);
                        idot1 = sdot4_i8(static_cast<int32_t>(q_i8[1][2]), static_cast<int32_t>(kv_cur.z), idot1);
                        idot1 = sdot4_i8(static_cast<int32_t>(q_i8[1][3]), static_cast<int32_t>(kv_cur.w), idot1);
                        const int32_t my_id = (half16_q == 0u) ? idot0 : idot1;
                        const int32_t oth_id = (half16_q == 0u) ? idot1 : idot0;
                        const int32_t idot_grp = my_id + hix2_qsa_dpp_row_xor_i32<1>(oth_id);
                        float k_sc = 0.0f, k_zp = 0.0f;
                        hix2_unpack_h2_word(sKV.s_k_meta_i8[grp_q][kb * 8u + j], k_sc, k_zp);
                        d[j] = fmaf(static_cast<float>(idot_grp) * q_sc_mine, k_sc, q_sum_mine * k_zp);
                        kv_cur = kv_next;
                        if ((j & 1u) == 1u) __builtin_amdgcn_sched_barrier(0);
                    }
                    float h4[4];
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const float a = ((grp_q & 4u) == 0u) ? d[j] : d[j + 4u];
                        const float b = ((grp_q & 4u) == 0u) ? d[j + 4u] : d[j];
                        h4[j] = a + hix2_qsa_dpp_row_xor_f32<8>(b);
                    }
                    float h2[2];
                    #pragma unroll
                    for (uint32_t j = 0u; j < 2u; ++j) {
                        const float a = ((grp_q & 2u) == 0u) ? h4[j] : h4[j + 2u];
                        const float b = ((grp_q & 2u) == 0u) ? h4[j + 2u] : h4[j];
                        h2[j] = a + hix2_qsa_dpp_row_xor_f32<4>(b);
                    }
                    const float a1 = ((grp_q & 1u) == 0u) ? h2[0] : h2[1];
                    const float b1 = ((grp_q & 1u) == 0u) ? h2[1] : h2[0];
                    float score = a1 + hix2_qsa_dpp_row_xor_f32<2>(b1);
                    asm volatile("" : "+v"(score));
                    if (kb == 0u) sv0 = score;
                    else if (kb == 1u) sv1 = score;
                    else if (kb == 2u) sv2 = score;
                    else sv3 = score;
                }
            }
        }

        // 4. Wave-local Softmax in registers (half16==0 owns rr=slot*2+0, half16==1 owns rr=slot*2+1)
        {
            uint32_t t_sm = tid;
            asm("" : "+v"(t_sm));
            const uint32_t slot_s = t_sm >> 4;
            const uint32_t kg_s = t_sm & 15u;
            const uint32_t grp_s = kg_s >> 1;
            const uint32_t half16_s = kg_s & 1u;
            const uint32_t rr_s = slot_s * 2u + half16_s;
            if (slot_s * 2u < active_rows) {
                const bool active_s = (rr_s < active_rows);
                const uint32_t tq_mine = (half16_s == 0u)
                    ? ((tqg_packed >> 3) & 127u)
                    : ((tqg_packed >> 13) & 127u);
                const float raw_arr[4] = {sv0, sv1, sv2, sv3};
                const uint32_t km_arr[4] = {
                    s_km[grp_s], s_km[8u + grp_s], s_km[16u + grp_s], s_km[24u + grp_s]};
                float sv[4];
                float mx = -INFINITY;
                #pragma unroll
                for (uint32_t kb = 0u; kb < 4u; ++kb) {
                    const uint32_t k0 = kb * 8u + grp_s;
                    const bool vis = active_s && (k0 < tile_n) && (((km_arr[kb] >> tq_mine) & 1u) != 0u);
                    const float v = vis ? (is_fp16 ? (raw_arr[kb] * attn_scale_l2) : raw_arr[kb]) : -INFINITY;
                    sv[kb] = v;
                    mx = fmaxf(mx, v);
                }
                mx = hix2_qsa_dpp_row_max_f32<2>(mx);
                mx = hix2_qsa_dpp_row_max_f32<4>(mx);
                mx = hix2_qsa_dpp_row_max_f32<8>(mx);

                float o_scale_mine = 1.0f;
                float pv[4] = {0.f, 0.f, 0.f, 0.f};
                if (mx > -INFINITY) {
                    const float m_old = m_mine;
                    const float l_old = l_mine;
                    const float m_new = fmaxf(m_old, mx);
                    o_scale_mine = hw_exp2_f32(m_old - m_new);
                    float ls = 0.0f;
                    #pragma unroll
                    for (uint32_t kb = 0u; kb < 4u; ++kb) {
                        const float pval = hw_exp2_f32(sv[kb] - m_new);
                        pv[kb] = pval;
                        ls += pval;
                    }
                    ls += hix2_qsa_dpp_row_xor_f32<2>(ls);
                    ls += hix2_qsa_dpp_row_xor_f32<4>(ls);
                    ls += hix2_qsa_dpp_row_xor_f32<8>(ls);
                    m_mine = m_new;
                    l_mine = l_old * o_scale_mine + ls;
                }
                const float o_scale_other = hix2_qsa_dpp_row_xor_f32<1>(o_scale_mine);
                const float o_scale0 = (half16_s == 0u) ? o_scale_mine : o_scale_other;
                const float o_scale1 = (half16_s == 0u) ? o_scale_other : o_scale_mine;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    o_acc[0][i] *= o_scale0;
                    o_acc[1][i] *= o_scale1;
                }
                if (active_s) {
                    #pragma unroll
                    for (uint32_t kb = 0u; kb < 4u; ++kb) {
                        const uint32_t k0 = kb * 8u + grp_s;
                        if constexpr (is_fp16) {
                            const uint16_t ph = hix2_f2h_bits(pv[kb]);
                            sKV.sP_pair[rr_s].hi[k0] = ph;
                            sKV.sP_pair[rr_s].lo[k0] = hix2_f2h_bits(pv[kb] - hix2_h_bits2f(ph));
                        } else {
                            sKV.sP_f32[rr_s][k0] = pv[kb];
                        }
                    }
                }
            }
        }
        hix2_lds_barrier();

        // 5. PV (2 Q rows/thread with 2x sV LDS reuse!)
        if constexpr (is_fp16) {
            uint32_t t_pv = tid;
            asm("" : "+v"(t_pv));
            const uint32_t m = t_pv >> 5;   // 0..7 (8 key-pairs)
            const uint32_t d8 = t_pv & 31u; // 0..31 (8 dims/thread = 256 dims)
            const uint32_t slot_p = t_pv >> 4;
            const uint32_t kg_p = t_pv & 15u;
            const uint32_t grp_p = kg_p >> 1;
            const uint32_t half16_p = kg_p & 1u;
            const uint32_t rr_p = slot_p * 2u + half16_p;
            G_CPTR(uint8_t) kv_bytes = reinterpret_cast<G_CPTR(uint8_t)>(pm.kv_pool_va);
            #pragma nounroll
            for (uint32_t k_half = 0u; k_half < 2u; ++k_half) {
                const uint32_t ka = k_half * 16u + 2u * m;
                const uint32_t kb = ka + 1u;
                uint4 va = make_uint4(0u, 0u, 0u, 0u);
                uint4 vb = make_uint4(0u, 0u, 0u, 0u);
                if (ka < tile_n) {
                    va = reinterpret_cast<G_CPTR(uint4)>(
                        kv_bytes + (static_cast<uint64_t>(s_kp[ka]) + pool_recs) * 512ull)[d8];
                }
                if (kb < tile_n) {
                    vb = reinterpret_cast<G_CPTR(uint4)>(
                        kv_bytes + (static_cast<uint64_t>(s_kp[kb]) + pool_recs) * 512ull)[d8];
                }
                const uint32_t p0 = __builtin_amdgcn_perm(vb.x, va.x, 0x05040100u);
                const uint32_t p1 = __builtin_amdgcn_perm(vb.x, va.x, 0x07060302u);
                const uint32_t p2 = __builtin_amdgcn_perm(vb.y, va.y, 0x05040100u);
                const uint32_t p3 = __builtin_amdgcn_perm(vb.y, va.y, 0x07060302u);
                *reinterpret_cast<uint4*>(&sKV.sV_half[m][d8 >> 2][(d8 & 3u) * 8u]) = make_uint4(p0, p1, p2, p3);
                const uint32_t p4 = __builtin_amdgcn_perm(vb.z, va.z, 0x05040100u);
                const uint32_t p5 = __builtin_amdgcn_perm(vb.z, va.z, 0x07060302u);
                const uint32_t p6 = __builtin_amdgcn_perm(vb.w, va.w, 0x05040100u);
                const uint32_t p7 = __builtin_amdgcn_perm(vb.w, va.w, 0x07060302u);
                *reinterpret_cast<uint4*>(&sKV.sV_half[m][d8 >> 2][(d8 & 3u) * 8u + 4u]) = make_uint4(p4, p5, p6, p7);
                hix2_lds_barrier();

                if (slot_p * 2u < active_rows) {
                    const bool active_p = (rr_p < active_rows);
                    #pragma nounroll
                    for (uint32_t mi = 0u; mi < 8u; ++mi) {
                        uint32_t pwh_mine = 0u, pwl_mine = 0u;
                        if (active_p) {
                            pwh_mine = *reinterpret_cast<const uint32_t*>(&sKV.sP_pair[rr_p].hi[k_half * 16u + mi * 2u]);
                            pwl_mine = *reinterpret_cast<const uint32_t*>(&sKV.sP_pair[rr_p].lo[k_half * 16u + mi * 2u]);
                        }
                        const uint32_t pwh_oth = hix2_qsa_dpp_row_xor_u32<1>(pwh_mine);
                        const uint32_t pwl_oth = hix2_qsa_dpp_row_xor_u32<1>(pwl_mine);
                        const uint32_t pwh0 = (half16_p == 0u) ? pwh_mine : pwh_oth;
                        const uint32_t pwl0 = (half16_p == 0u) ? pwl_mine : pwl_oth;
                        const uint32_t pwh1 = (half16_p == 0u) ? pwh_oth : pwh_mine;
                        const uint32_t pwl1 = (half16_p == 0u) ? pwl_oth : pwl_mine;
                        #pragma unroll
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            const uint4 vw = *reinterpret_cast<const uint4*>(
                                &sKV.sV_half[mi][grp_p][(half16_p * 4u + i) * 4u]);
                            o_acc[0][i][0] = hix2_dot2_u32(pwh0, vw.x, o_acc[0][i][0]);
                            o_acc[0][i][1] = hix2_dot2_u32(pwh0, vw.y, o_acc[0][i][1]);
                            o_acc[0][i][2] = hix2_dot2_u32(pwh0, vw.z, o_acc[0][i][2]);
                            o_acc[0][i][3] = hix2_dot2_u32(pwh0, vw.w, o_acc[0][i][3]);
                            o_acc[0][i][0] = hix2_dot2_u32(pwl0, vw.x, o_acc[0][i][0]);
                            o_acc[0][i][1] = hix2_dot2_u32(pwl0, vw.y, o_acc[0][i][1]);
                            o_acc[0][i][2] = hix2_dot2_u32(pwl0, vw.z, o_acc[0][i][2]);
                            o_acc[0][i][3] = hix2_dot2_u32(pwl0, vw.w, o_acc[0][i][3]);
                            o_acc[1][i][0] = hix2_dot2_u32(pwh1, vw.x, o_acc[1][i][0]);
                            o_acc[1][i][1] = hix2_dot2_u32(pwh1, vw.y, o_acc[1][i][1]);
                            o_acc[1][i][2] = hix2_dot2_u32(pwh1, vw.z, o_acc[1][i][2]);
                            o_acc[1][i][3] = hix2_dot2_u32(pwh1, vw.w, o_acc[1][i][3]);
                            o_acc[1][i][0] = hix2_dot2_u32(pwl1, vw.x, o_acc[1][i][0]);
                            o_acc[1][i][1] = hix2_dot2_u32(pwl1, vw.y, o_acc[1][i][1]);
                            o_acc[1][i][2] = hix2_dot2_u32(pwl1, vw.z, o_acc[1][i][2]);
                            o_acc[1][i][3] = hix2_dot2_u32(pwl1, vw.w, o_acc[1][i][3]);
                        }
                    }
                }
                hix2_lds_barrier();
            }
        } else {
            uint32_t t_pv = tid;
            asm("" : "+v"(t_pv));
            const uint32_t q_grp = t_pv >> 5;          // 0..7 (groups of 4 keys)
            const uint32_t sub_k = (t_pv >> 3) & 3u;   // 0..3 (key within group)
            const uint32_t seg8 = t_pv & 7u;           // 0..7 (32 dims/seg = 2x uint4)
            const uint32_t v_key = t_pv >> 3;          // 0..31
            {
                const uint32_t vw[8] = {
                    v_my0_pref.x, v_my0_pref.y, v_my0_pref.z, v_my0_pref.w,
                    v_my1_pref.x, v_my1_pref.y, v_my1_pref.z, v_my1_pref.w};
                const uint32_t d_sub = (sub_k >> 1) | ((sub_k & 1u) << 1);
                const uint32_t base_swz = q_grp ^ (seg8 & 4u);
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t partner1 = hix2_qsa_dpp_row_xor_u32<8>(vw[j]);
                    const uint32_t p_a = ((sub_k & 1u) == 0u)
                        ? __builtin_amdgcn_perm(partner1, vw[j], 0x05010400u)
                        : __builtin_amdgcn_perm(vw[j], partner1, 0x07030602u);
                    const uint32_t partner2 = hix2_shfl_xor_u32<16>(p_a);
                    const uint32_t out_w = ((sub_k & 2u) == 0u)
                        ? __builtin_amdgcn_perm(partner2, p_a, 0x05040100u)
                        : __builtin_amdgcn_perm(p_a, partner2, 0x07060302u);
                    const uint32_t col_swz = base_swz ^ (j & 4u);
                    sKV.sV_i8_t[4u * j + d_sub][seg8][col_swz] = out_w;
                }
            }
            sKV.s_v_meta_i8[seg8][v_key] = v_meta_pref;
            hix2_lds_barrier();

            uint32_t t_pq = tid;
            asm("" : "+v"(t_pq));
            const uint32_t slot_p = t_pq >> 4;
            const uint32_t kg_p = t_pq & 15u;
            const uint32_t grp_p = kg_p >> 1;
            const uint32_t half16_p = kg_p & 1u;
            const uint32_t rr_p = slot_p * 2u + half16_p;
            if (slot_p * 2u < active_rows) {
                float zp_mine = 0.0f;
                float p_dn_mine = 0.0f;
                uint32_t p0_i8[8];
                if (rr_p < active_rows) {
                    float zp_a = 0.0f;
                    float zp_b = 0.0f;
                    float max_p = 0.0f;
                    uint32_t p_h2[16];
                    #pragma unroll
                    for (uint32_t qp = 0u; qp < 4u; ++qp) {
                        const uint32_t q0 = qp * 2u;
                        const uint32_t q1 = q0 + 1u;
                        const float4 pv4_0 = *reinterpret_cast<const float4*>(&sKV.sP_f32[rr_p][q0 * 4u]);
                        const uint4 mv4_0 = *reinterpret_cast<const uint4*>(&sKV.s_v_meta_i8[grp_p][q0 * 4u]);
                        float sc0, zp0, sc1, zp1, sc2, zp2, sc3, zp3;
                        hix2_unpack_h2_word(mv4_0.x, sc0, zp0);
                        hix2_unpack_h2_word(mv4_0.y, sc1, zp1);
                        hix2_unpack_h2_word(mv4_0.z, sc2, zp2);
                        hix2_unpack_h2_word(mv4_0.w, sc3, zp3);
                        zp_a = fmaf(pv4_0.x, zp0, zp_a);
                        zp_a = fmaf(pv4_0.y, zp1, zp_a);
                        zp_a = fmaf(pv4_0.z, zp2, zp_a);
                        zp_a = fmaf(pv4_0.w, zp3, zp_a);
                        const float ps0_0 = pv4_0.x * sc0;
                        const float ps1_0 = pv4_0.y * sc1;
                        const float ps2_0 = pv4_0.z * sc2;
                        const float ps3_0 = pv4_0.w * sc3;
                        max_p = fmaxf(max_p, fabsf(ps0_0));
                        max_p = fmaxf(max_p, fabsf(ps1_0));
                        max_p = fmaxf(max_p, fabsf(ps2_0));
                        max_p = fmaxf(max_p, fabsf(ps3_0));
                        uint32_t w01_0 = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(ps0_0, ps1_0));
                        uint32_t w23_0 = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(ps2_0, ps3_0));
                        asm volatile("" : "+v"(w01_0), "+v"(w23_0), "+v"(max_p), "+v"(zp_a));
                        p_h2[q0 * 2u] = w01_0;
                        p_h2[q0 * 2u + 1u] = w23_0;
                        __builtin_amdgcn_sched_barrier(0);

                        const float4 pv4_1 = *reinterpret_cast<const float4*>(&sKV.sP_f32[rr_p][q1 * 4u]);
                        const uint4 mv4_1 = *reinterpret_cast<const uint4*>(&sKV.s_v_meta_i8[grp_p][q1 * 4u]);
                        hix2_unpack_h2_word(mv4_1.x, sc0, zp0);
                        hix2_unpack_h2_word(mv4_1.y, sc1, zp1);
                        hix2_unpack_h2_word(mv4_1.z, sc2, zp2);
                        hix2_unpack_h2_word(mv4_1.w, sc3, zp3);
                        zp_b = fmaf(pv4_1.x, zp0, zp_b);
                        zp_b = fmaf(pv4_1.y, zp1, zp_b);
                        zp_b = fmaf(pv4_1.z, zp2, zp_b);
                        zp_b = fmaf(pv4_1.w, zp3, zp_b);
                        const float ps0_1 = pv4_1.x * sc0;
                        const float ps1_1 = pv4_1.y * sc1;
                        const float ps2_1 = pv4_1.z * sc2;
                        const float ps3_1 = pv4_1.w * sc3;
                        max_p = fmaxf(max_p, fabsf(ps0_1));
                        max_p = fmaxf(max_p, fabsf(ps1_1));
                        max_p = fmaxf(max_p, fabsf(ps2_1));
                        max_p = fmaxf(max_p, fabsf(ps3_1));
                        uint32_t w01_1 = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(ps0_1, ps1_1));
                        uint32_t w23_1 = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(ps2_1, ps3_1));
                        asm volatile("" : "+v"(w01_1), "+v"(w23_1), "+v"(max_p), "+v"(zp_b));
                        p_h2[q1 * 2u] = w01_1;
                        p_h2[q1 * 2u + 1u] = w23_1;
                        __builtin_amdgcn_sched_barrier(0);
                    }
                    zp_mine = zp_a + zp_b;
                    if (max_p > 1.0e-30f) {
                        p_dn_mine = max_p * (1.0f / 127.0f);
                        const float inv_p = 126.9999f * __builtin_amdgcn_rcpf(max_p);
                        #pragma unroll
                        for (uint32_t q = 0u; q < 8u; ++q) {
                            uint32_t pq = hix2_qsa_pack_i8x4_f16x2(p_h2[q * 2u], p_h2[q * 2u + 1u], inv_p);
                            asm volatile("" : "+v"(pq));
                            p0_i8[q] = pq;
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t q = 0u; q < 8u; ++q) p0_i8[q] = 0u;
                    }
                } else {
                    #pragma unroll
                    for (uint32_t q = 0u; q < 8u; ++q) p0_i8[q] = 0u;
                }
                const float zp_other = hix2_qsa_dpp_row_xor_f32<1>(zp_mine);
                const float zp0 = (half16_p == 0u) ? zp_mine : zp_other;
                const float zp1 = (half16_p == 0u) ? zp_other : zp_mine;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    o_acc[0][i][0] += zp0; o_acc[0][i][1] += zp0;
                    o_acc[0][i][2] += zp0; o_acc[0][i][3] += zp0;
                    o_acc[1][i][0] += zp1; o_acc[1][i][1] += zp1;
                    o_acc[1][i][2] += zp1; o_acc[1][i][3] += zp1;
                }
                const float p_dn_other = hix2_qsa_dpp_row_xor_f32<1>(p_dn_mine);
                const float p0_dn = (half16_p == 0u) ? p_dn_mine : p_dn_other;
                const float p1_dn = (half16_p == 0u) ? p_dn_other : p_dn_mine;
                uint32_t p1_i8[8];
                #pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const uint32_t ma = p0_i8[q];
                    const uint32_t mb = p0_i8[q + 4u];
                    const uint32_t oa = hix2_qsa_dpp_row_xor_u32<1>(ma);
                    const uint32_t ob = hix2_qsa_dpp_row_xor_u32<1>(mb);
                    p0_i8[q]      = (half16_p == 0u) ? ma : ob;
                    p0_i8[q + 4u] = (half16_p == 0u) ? mb : oa;
                    p1_i8[q]      = (half16_p == 0u) ? oa : mb;
                    p1_i8[q + 4u] = (half16_p == 0u) ? ob : ma;
                }
                if (p0_dn > 0.0f || p1_dn > 0.0f) {
                    const uint32_t q_off = (grp_p & 4u) ^ (half16_p << 2);
                    const uint32_t d_base = half16_p * 16u;
                    uint4 v0 = *reinterpret_cast<const uint4*>(&sKV.sV_i8_t[d_base][grp_p][q_off]);
                    uint4 v1 = *reinterpret_cast<const uint4*>(&sKV.sV_i8_t[d_base][grp_p][4u ^ q_off]);
                    #pragma unroll
                    for (uint32_t d_i = 0u; d_i < 16u; ++d_i) {
                        uint4 v0_next = v0;
                        uint4 v1_next = v1;
                        if (d_i + 1u < 16u) {
                            v0_next = *reinterpret_cast<const uint4*>(&sKV.sV_i8_t[d_base + d_i + 1u][grp_p][q_off]);
                            v1_next = *reinterpret_cast<const uint4*>(&sKV.sV_i8_t[d_base + d_i + 1u][grp_p][4u ^ q_off]);
                        }
                        int32_t idot0 = hix2_qsa_sdot4_init(static_cast<int32_t>(p0_i8[0]), static_cast<int32_t>(v0.x));
                        int32_t idot1 = hix2_qsa_sdot4_init(static_cast<int32_t>(p1_i8[0]), static_cast<int32_t>(v0.x));
                        idot0 = sdot4_i8(static_cast<int32_t>(p0_i8[1]), static_cast<int32_t>(v0.y), idot0);
                        idot1 = sdot4_i8(static_cast<int32_t>(p1_i8[1]), static_cast<int32_t>(v0.y), idot1);
                        idot0 = sdot4_i8(static_cast<int32_t>(p0_i8[2]), static_cast<int32_t>(v0.z), idot0);
                        idot1 = sdot4_i8(static_cast<int32_t>(p1_i8[2]), static_cast<int32_t>(v0.z), idot1);
                        idot0 = sdot4_i8(static_cast<int32_t>(p0_i8[3]), static_cast<int32_t>(v0.w), idot0);
                        idot1 = sdot4_i8(static_cast<int32_t>(p1_i8[3]), static_cast<int32_t>(v0.w), idot1);
                        idot0 = sdot4_i8(static_cast<int32_t>(p0_i8[4]), static_cast<int32_t>(v1.x), idot0);
                        idot1 = sdot4_i8(static_cast<int32_t>(p1_i8[4]), static_cast<int32_t>(v1.x), idot1);
                        idot0 = sdot4_i8(static_cast<int32_t>(p0_i8[5]), static_cast<int32_t>(v1.y), idot0);
                        idot1 = sdot4_i8(static_cast<int32_t>(p1_i8[5]), static_cast<int32_t>(v1.y), idot1);
                        idot0 = sdot4_i8(static_cast<int32_t>(p0_i8[6]), static_cast<int32_t>(v1.z), idot0);
                        idot1 = sdot4_i8(static_cast<int32_t>(p1_i8[6]), static_cast<int32_t>(v1.z), idot1);
                        idot0 = sdot4_i8(static_cast<int32_t>(p0_i8[7]), static_cast<int32_t>(v1.w), idot0);
                        idot1 = sdot4_i8(static_cast<int32_t>(p1_i8[7]), static_cast<int32_t>(v1.w), idot1);
                        const uint32_t d_grp = d_i >> 2;
                        const uint32_t d_sub = d_i & 3u;
                        o_acc[0][d_grp][d_sub] = fmaf(static_cast<float>(idot0), p0_dn, o_acc[0][d_grp][d_sub]);
                        o_acc[1][d_grp][d_sub] = fmaf(static_cast<float>(idot1), p1_dn, o_acc[1][d_grp][d_sub]);
                        v0 = v0_next;
                        v1 = v1_next;
                        if ((d_i & 1u) == 1u) __builtin_amdgcn_sched_barrier(0);
                    }
                }
            }
        }
    }

    // Epilogue: store final gated FP16 output or split partials
    {
        uint32_t t_ep = tid;
        asm("" : "+v"(t_ep));
        const uint32_t slot_e = t_ep >> 4;
        const uint32_t kg_e = t_ep & 15u;
        const uint32_t half16_e = kg_e & 1u;
        if (slot_e * 2u < active_rows) {
            const float m_other = hix2_qsa_dpp_row_xor_f32<1>(m_mine);
            const float l_other = hix2_qsa_dpp_row_xor_f32<1>(l_mine);
            const uint32_t d_off_e = kg_e * 16u;
            #pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) {
                const uint32_t rr = slot_e * 2u + p;
                if (rr >= active_rows) continue;
                const uint32_t pk = (tqg_packed >> (p * 10u)) & 1023u;
                const uint32_t tq = pk >> 3;
                const uint32_t g = pk & 7u;
                const uint32_t h = pm.kh * gqa + g;
                const float m_r = ((p ^ half16_e) == 0u) ? m_mine : m_other;
                const float l_r = ((p ^ half16_e) == 0u) ? l_mine : l_other;
                if constexpr (!IsSplit) {
                    const float inv_l = (l_r > 0.0f) ? __builtin_amdgcn_rcpf(l_r) : 0.0f;
                    const uint64_t q_off = (static_cast<uint64_t>(pm.t0 + tq) * pm.num_q_heads + h) * kD + d_off_e;
                    G_CPTR(uint4) gate4 = reinterpret_cast<G_CPTR(uint4)>(reinterpret_cast<G_CPTR(uint16_t)>(pm.gate_va) + q_off);
                    G_PTR(uint2) out2 = reinterpret_cast<G_PTR(uint2)>(reinterpret_cast<G_PTR(uint16_t)>(pm.out_va) + q_off);
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const uint4 g4 = hix2_load_uint4_slc(&gate4[i], 1u);
                        float g0, g1, g2f, g3;
                        hix2_unpack_h2_word(g4.x, g0, g1);
                        hix2_unpack_h2_word(g4.y, g2f, g3);
                        const float s0 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g0 * HIX2_LOG2E));
                        const float s1 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g1 * HIX2_LOG2E));
                        const float s2 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g2f * HIX2_LOG2E));
                        const float s3 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g3 * HIX2_LOG2E));
                        out2[2 * i] = make_uint2(
                            hix2_pack_h2_bits((o_acc[p][2 * i][0] * inv_l) * s0, (o_acc[p][2 * i][1] * inv_l) * s1),
                            hix2_pack_h2_bits((o_acc[p][2 * i][2] * inv_l) * s2, (o_acc[p][2 * i][3] * inv_l) * s3));
                        hix2_unpack_h2_word(g4.z, g0, g1);
                        hix2_unpack_h2_word(g4.w, g2f, g3);
                        const float s4 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g0 * HIX2_LOG2E));
                        const float s5 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g1 * HIX2_LOG2E));
                        const float s6 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g2f * HIX2_LOG2E));
                        const float s7 = __builtin_amdgcn_rcpf(1.0f + hw_exp2_f32(-g3 * HIX2_LOG2E));
                        out2[2 * i + 1] = make_uint2(
                            hix2_pack_h2_bits((o_acc[p][2 * i + 1][0] * inv_l) * s4, (o_acc[p][2 * i + 1][1] * inv_l) * s5),
                            hix2_pack_h2_bits((o_acc[p][2 * i + 1][2] * inv_l) * s6, (o_acc[p][2 * i + 1][3] * inv_l) * s7));
                    }
                } else {
                    const uint64_t hs_idx = (static_cast<uint64_t>(pm.t0 + tq) * pm.num_q_heads + h) * pm.num_splits + pm.sp;
                    if (kg_e == 0u) {
                        G_PTR(float) ml = reinterpret_cast<G_PTR(float)>(pm.partial_ml_va) + hs_idx * 2u;
                        ml[0] = (l_r > 0.0f) ? (m_r * kLn2) : -1.0e30f;
                        ml[1] = l_r;
                    }
                    G_PTR(float) acc_dst = reinterpret_cast<G_PTR(float)>(pm.partial_acc_va) + hs_idx * kD + d_off_e;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        hix2_store_nt_f4(acc_dst + i * 4, o_acc[p][i][0], o_acc[p][i][1], o_acc[p][i][2], o_acc[p][i][3]);
                    }
                }
            }
        }
    }
}
#endif

template <bool IsSplit, uint32_t kMaxPasses = 2u>
__device__ __forceinline__ void hix2_qsa_prefill_bm16_impl(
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
    uint64_t partial_acc_va) {
    const uint32_t R = (compress_ratio > 0u) ? compress_ratio : 1u;
    const uint32_t n_vis_tot = seq_len_total / R;
    const uint32_t p_first = pos_start + t0;
    const uint32_t n_vis_q0 = (p_first + 1u) / R;
    const uint32_t n_vis_first = (n_vis_q0 < n_vis_tot) ? n_vis_q0 : n_vis_tot;
    const QsaPrefillParams init_params = {
        q_va, gate_va, kv_pool_va, block_table_va, sel_blocks_va, sel_counts_va,
        out_va, partial_ml_va, partial_acc_va,
        t0, kh, sp, num_splits, m_tokens, pos_start, seq_len_total,
        num_q_heads, num_kv_heads, block_size, compress_ratio, max_sel_blocks,
        use_sparse, attn_scale,
    };
    const QsaPrefillSparseState init_st = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, n_vis_first * R, 0ull };

    __shared__ QsaPrefillBm16Lds s_lds;
    if (static_cast<uint32_t>(threadIdx.x) == 0u) {
        s_lds.params = init_params;
        s_lds.sp_st = init_st;
    }
    hix2_lds_barrier();
#if defined(HIX2_RDNA3)
    (void)kMaxPasses;
    if (kv_mode == HIX2_KV_MODE_FP16) {
        hix2_qsa_prefill_bm16_core<IsSplit, true>(s_lds);
    } else {
        hix2_qsa_prefill_bm16_core<IsSplit, false>(s_lds);
    }
#else
    if constexpr (kMaxPasses == 1u) {
        if (kv_mode == HIX2_KV_MODE_FP16) {
            hix2_qsa_prefill_bm16_rdna2_p1<IsSplit, true, 8u>(s_lds, s_lds.params);
        } else {
            hix2_qsa_prefill_bm16_rdna2_p1<IsSplit, false, 8u>(s_lds, s_lds.params);
        }
    } else {
        if (kv_mode == HIX2_KV_MODE_FP16) {
            hix2_qsa_prefill_bm16_rdna2_pass<IsSplit, true, kMaxPasses, 8u>(s_lds, s_lds.params);
        } else {
            hix2_qsa_prefill_bm16_rdna2_pass<IsSplit, false, kMaxPasses, 8u>(s_lds, s_lds.params);
        }
    }
#endif
}
