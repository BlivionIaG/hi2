#pragma once

#include "hix2_abi.h"
#include "hix2_hi2_v5.h"
#ifndef HIX2_V6_GENERIC_LANE_NOUNROLL
#define HIX2_V6_GENERIC_LANE_NOUNROLL 1
#endif
#include "hix2_hi2_v6.h"
#include "hix2_mega_sync.h"
#include "hix2_p2p_common.h"
#include "hix2_qwen4.h"

static constexpr int kQwen4MegaThreads = 256;
static constexpr int kQwen4MegaWaves = 8;

static constexpr uint64_t kHix2Qwen4VerifyMoeBarrierOff = 1024ull;
static constexpr uint64_t kHix2Qwen4VerifyStepCacheOff = 2048ull;

struct Hix2Qwen4VerifyStepCache {
    uint32_t seen_seq_lo;
    uint32_t seen_seq_hi;
    uint32_t t0_clk_lo;
    uint32_t t0_clk_hi;
    uint32_t cmd;
    uint32_t m_tokens;
    uint32_t pos;
    uint32_t slot_idx;
    uint32_t base_bank;
    uint32_t num_banks;
    uint32_t flags;
    uint32_t softcap_bits;
    uint32_t tokens[HIX2_QWEN4_VERIFY_MAX_M];
};
static_assert(sizeof(Hix2Qwen4VerifyStepCache) <= 512u, "StepCache fits in barrier_gen tail");

__device__ __forceinline__ uint32_t qwen4_unpack10(uint64_t packed, uint32_t k) {
    return static_cast<uint32_t>((packed >> (k * 10u)) & 0x3FFu);
}

template <bool IS_V6>
__device__ __forceinline__ uint32_t qdesc_r_total(uint64_t desc_va) {
    if constexpr (IS_V6) {
        return reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(desc_va)->r_total;
    } else {
        return reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va)->r_total;
    }
}

template <bool IS_V6>
__device__ __forceinline__ uint32_t qdesc_k_cols(uint64_t desc_va) {
    if constexpr (IS_V6) {
        return reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(desc_va)->k_cols;
    } else {
        return reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va)->k_cols;
    }
}

template <bool IS_V6>
__device__ __forceinline__ uint32_t qdesc_rot_in(uint64_t desc_va) {
    if constexpr (IS_V6) {
        return static_cast<uint32_t>(reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(desc_va)->rot_in);
    } else {
        return static_cast<uint32_t>(reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va)->rot_in);
    }
}

template <bool IS_V6>
__device__ __forceinline__ uint32_t qdesc_rot_out(uint64_t desc_va) {
    if constexpr (IS_V6) {
        return static_cast<uint32_t>(reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(desc_va)->rot_out);
    } else {
        return static_cast<uint32_t>(reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va)->rot_out);
    }
}

template <bool IS_V6>
__device__ __forceinline__ uint32_t qdesc_col_off(uint64_t desc_va) {
    if constexpr (IS_V6) {
        return reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(desc_va)->col_off;
    } else {
        return reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va)->col_off;
    }
}

template <bool IS_V6>
__device__ __forceinline__ uint32_t qdesc_row_off(uint64_t desc_va) {
    if constexpr (IS_V6) {
        return reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(desc_va)->row_off;
    } else {
        return reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va)->row_off;
    }
}

template <bool IS_V6>
__device__ __forceinline__ uint32_t qdesc_col_seed(uint64_t desc_va) {
    if constexpr (IS_V6) {
        return reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(desc_va)->col_seed;
    } else {
        (void)desc_va;
        return HIX2_SEED_COL;
    }
}

template <bool IS_V6>
__device__ __forceinline__ uint32_t qdesc_row_seed(uint64_t desc_va) {
    if constexpr (IS_V6) {
        return reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(desc_va)->row_seed;
    } else {
        (void)desc_va;
        return HIX2_SEED_ROW;
    }
}

template <bool IS_V6>
__device__ __forceinline__ uint64_t qdesc_row_scale_va(uint64_t desc_va) {
    if constexpr (IS_V6) {
        return reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(desc_va)->row_scale_va;
    } else {
        return reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va)->row_scale_va;
    }
}

template <bool IS_V6>
__device__ __forceinline__ uint64_t qdesc_inv_col_scale_va(uint64_t desc_va) {
    if constexpr (IS_V6) {
        (void)desc_va;
        return 0ull;
    } else {
        return reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va)->inv_col_scale_va;
    }
}

template <bool IS_V6>
__device__ __forceinline__ bool qdesc_needs_post_rs(uint64_t desc_va) {
    if constexpr (IS_V6) {
        G_CPTR(Hix2Hi2V6Desc) d = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(desc_va);
        return (d->rot_out > 1u) && ((d->flags & HIX2_HI2V6_FLAG_APPLY_RS) == 0u);
    } else {
        (void)desc_va;
        return false;
    }
}

template <bool IS_V6>
__device__ __forceinline__ uint64_t qdesc_at(uint64_t base_va, uint32_t idx) {
    if constexpr (IS_V6) {
        return base_va + static_cast<uint64_t>(idx) * sizeof(Hix2Hi2V6Desc);
    } else {
        return base_va + static_cast<uint64_t>(idx) * sizeof(Hix2Hi2V5Desc);
    }
}

template <bool IS_V6>
__device__ __forceinline__ uint32_t qdesc_work_groups(uint64_t desc_va) {
    if constexpr (IS_V6) {
        return (reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(desc_va)->r_total + 15u) >> 4;
    } else {
        return (reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va)->r_total + 63u) >> 6;
    }
}

template <bool IS_V6>
__device__ __forceinline__ bool qquant_matches(uint64_t a_va, uint64_t b_va) {
    if constexpr (IS_V6) {
        G_CPTR(Hix2Hi2V6Desc) a = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(a_va);
        G_CPTR(Hix2Hi2V6Desc) b = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(b_va);
        return (a->k_cols == b->k_cols) && (a->rot_in == b->rot_in) &&
               (a->col_off == b->col_off) && (a->col_seed == b->col_seed);
    } else {
        G_CPTR(Hix2Hi2V5Desc) a = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(a_va);
        G_CPTR(Hix2Hi2V5Desc) b = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(b_va);
        return (a->k_cols == b->k_cols) && (a->rot_in == b->rot_in) &&
               (a->col_off == b->col_off) && (a->inv_col_scale_va == b->inv_col_scale_va);
    }
}

__device__ __forceinline__ bool qdesc_v6_is_non_soa(uint64_t desc_va) {
    return (reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(desc_va)->flags & HIX2_HI2V6_FLAG_SOA) == 0u;
}

__device__ __forceinline__ bool qdesc_v6_is_plain8_soa(uint64_t desc_va) {
    G_CPTR(Hix2Hi2V6Desc) d = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(desc_va);
    return ((d->flags & HIX2_HI2V6_FLAG_SOA) != 0u) && (d->uniform_cid == 23);
}

__device__ __forceinline__ void mega_p2p_announce_fast(
    G_CPTR(Hix2P2pState) ps,
    uint32_t rank,
    uint32_t world,
    uint32_t seq) {
    const bool pow2_world = (world & (world - 1u)) == 0u;
    for (uint32_t k = 1u; k < world; ++k) {
        const uint32_t j = pow2_world
            ? (rank ^ k)
            : ((rank + k < world) ? (rank + k) : (rank + k - world));
        G_PTR(uint32_t) dst_flags = reinterpret_cast<G_PTR(uint32_t)>(ps->peer_flags_va[j]);
        __hip_atomic_store(&dst_flags[rank], seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    G_PTR(uint32_t) self_flags = reinterpret_cast<G_PTR(uint32_t)>(ps->peer_flags_va[rank]);
    __hip_atomic_store(&self_flags[rank], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ bool mega_p2p_wait_peers_fast(
    G_CPTR(Hix2P2pState) ps,
    uint32_t rank,
    uint32_t world,
    uint32_t seq) {
    G_CPTR(uint32_t) myflags = reinterpret_cast<G_CPTR(uint32_t)>(ps->peer_flags_va[rank]);

    for (uint32_t j = 0u; j < world; ++j) {
        if (j == rank) continue;
        uint32_t poll_iter = 0u;
        uint64_t t0 = 0ull;
        uint64_t next_probe = 0ull;
        int64_t seen_dt = -1;
        uint32_t bits = 0u;
        bool live = false;
        while (hix2_p2p_before(
            __hip_atomic_load(const_cast<G_PTR(uint32_t)>(&myflags[j]), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM),
            seq)) {
            __builtin_amdgcn_s_sleep(1);
            if ((++poll_iter & 255u) != 0u) continue;
            const uint64_t now = gpu_wall_clock64();
            if (t0 == 0ull) t0 = now;
            const uint64_t dt = now - t0;
            const uint64_t wait_ticks = ps->wait_ticks;
            const uint64_t ticks_per_ms = (ps->ticks_per_ms != 0ull) ? ps->ticks_per_ms : 100000ull;
            const uint64_t slow_ticks = HIX2_AR_SLOW_MS * ticks_per_ms;
            if (next_probe == 0ull) next_probe = slow_ticks;
            G_PTR(uint32_t) timeout_p = reinterpret_cast<G_PTR(uint32_t)>(ps->timeout_va);
            G_PTR(uint64_t) report_p = reinterpret_cast<G_PTR(uint64_t)>(ps->report_va);
            if (__atomic_load_n(timeout_p, __ATOMIC_RELAXED) != 0u) {
                hix2_p2p_abort_ms(timeout_p, report_p, 2u, j, seq, hix2_p2p_ticks_to_ms(dt, ticks_per_ms), bits | 2u);
                return true;
            }
            if (dt >= next_probe) {
                next_probe += slow_ticks;
                if (hix2_p2p_peer_announced(ps, j, seq)) {
                    live = true;
                    bits |= 4u;
                    if (seen_dt < 0) seen_dt = static_cast<int64_t>(dt);
                }
            }
            if (dt > wait_ticks) {
                if (live && seen_dt >= 0 && (dt - static_cast<uint64_t>(seen_dt)) < wait_ticks) continue;
                hix2_p2p_abort_ms(timeout_p, report_p, 2u, j, seq, hix2_p2p_ticks_to_ms(dt, ticks_per_ms), bits | (live ? 4u : 0u));
                return true;
            }
        }
    }
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    return false;
}

__device__ __forceinline__ bool mega_p2p_sync_fused(
    G_PTR(uint32_t) ctr,
    G_PTR(uint32_t) gen,
    uint32_t n_ctas,
    uint32_t* lds_gen,
    G_CPTR(Hix2P2pState) ps,
    uint32_t seq) {
    const uint32_t cur_lds = *lds_gen;
    if (__builtin_expect((cur_lds & kHix2MegaAbortBit) != 0u, 0)) {
        return true;
    }
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t next_gen = (cur_lds & kHix2MegaGenMask) + 1u;

    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();
    if (tid == 0u) {
        const uint32_t ticket = __atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL);
        uint32_t next_lds = next_gen;
        if (ticket + 1u == next_gen * n_ctas) {
            const uint32_t rank = ps->rank;
            const uint32_t world = ps->world;
            __hip_atomic_store(
                reinterpret_cast<G_PTR(uint32_t)>(ps->seq_va),
                seq,
                __ATOMIC_RELEASE,
                __HIP_MEMORY_SCOPE_SYSTEM);
            mega_p2p_announce_fast(ps, rank, world, seq);
            if (mega_p2p_wait_peers_fast(ps, rank, world, seq)) {
                hix2_store_u32_glc(gen + HIX2_MEGA_ABORT_WORD_OFF, 1u);
                next_lds = next_gen | kHix2MegaAbortBit;
            }
            hix2_store_u32_glc(gen, next_gen);
        } else {
            uint32_t spins = 0u;
            while (true) {
                const uint32_t cur_g = hix2_load_u32_glc(gen);
                if (__builtin_expect(static_cast<int32_t>(cur_g - next_gen) >= 0, 1)) {
                    if (__builtin_expect(hix2_p2p_is_aborted(ps), 0)) {
                        next_lds = next_gen | kHix2MegaAbortBit;
                    }
                    break;
                }
                ++spins;
                if (__builtin_expect((spins & 0xFFu) == 0u, 0)) {
                    if (__builtin_expect(hix2_load_u32_glc(gen + HIX2_MEGA_ABORT_WORD_OFF) != 0u, 0)) {
                        next_lds = next_gen | kHix2MegaAbortBit;
                        break;
                    }
                }
                if (__builtin_expect(spins >= HIX2_MEGA_BARRIER_MAX_SPINS, 0)) {
                    const bool is_cta0 = (hix2_uniform_u32<false>(hix2_phase_u32(static_cast<uint32_t>(blockIdx.x))) == 0u);
                    if (is_cta0) {
                        hix2_store_u32_glc(gen + HIX2_MEGA_ABORT_WORD_OFF, 1u);
                        next_lds = next_gen | kHix2MegaAbortBit;
                        break;
                    }
                    spins = 0u;
                }
                __builtin_amdgcn_s_sleep(0);
            }
        }
        *lds_gen = next_lds;
        asm volatile("buffer_gl1_inv\n\ts_waitcnt vmcnt(0)" ::: "memory");
    }
    __syncthreads();
    asm volatile("buffer_gl0_inv\n\ts_dcache_inv\n\ts_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
    return hix2_mega_sync_aborted(*lds_gen);
}

__device__ __forceinline__ void mega_p2p_sum_vec_f16(
    G_CPTR(uint16_t) self_f16,
    G_PTR(uint16_t) dst_f16,
    G_CPTR(uint4) mine4,
    uint64_t max_u4,
    uint32_t rank,
    uint32_t world,
    uint32_t n4,
    uint32_t gid,
    uint32_t gstride) {
    G_CPTR(uint4) self4 = reinterpret_cast<G_CPTR(uint4)>(self_f16);
    G_PTR(uint4) out4 = reinterpret_cast<G_PTR(uint4)>(dst_f16);
    auto accum_u4 = [](const uint4& x, float& a0, float& a1, float& a2, float& a3, float& a4, float& a5, float& a6, float& a7) __attribute__((always_inline)) {
        float f0, f1;
        hix2_unpack_h2_word(x.x, f0, f1); a0 += f0; a1 += f1;
        hix2_unpack_h2_word(x.y, f0, f1); a2 += f0; a3 += f1;
        hix2_unpack_h2_word(x.z, f0, f1); a4 += f0; a5 += f1;
        hix2_unpack_h2_word(x.w, f0, f1); a6 += f0; a7 += f1;
    };
    for (uint32_t i = gid; i < n4; i += gstride) {
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        float a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
        for (uint32_t j = 0u; j < world; ++j) {
            const uint4 xj = (j == rank)
                ? self4[i]
                : mine4[static_cast<uint64_t>(j) * max_u4 + i];
            accum_u4(xj, a0, a1, a2, a3, a4, a5, a6, a7);
        }
        out4[i] = make_uint4(
            hix2_pack_h2_bits(a0, a1),
            hix2_pack_h2_bits(a2, a3),
            hix2_pack_h2_bits(a4, a5),
            hix2_pack_h2_bits(a6, a7));
    }
}

template <bool IsTp>
__device__ __forceinline__ bool mega_p2p_allreduce_sub_out_ex(
    uint64_t p2p_state_va,
    G_PTR(uint32_t) ctr,
    G_PTR(uint32_t) gen,
    uint32_t mega_ctas,
    uint32_t* s_step_gen,
    uint64_t buf_va,
    uint32_t n_elems) {
    if constexpr (!IsTp) {
        (void)p2p_state_va; (void)ctr; (void)gen; (void)mega_ctas;
        (void)s_step_gen; (void)buf_va; (void)n_elems;
        return false;
    } else {
        if (p2p_state_va == 0ull) return false;
        G_CPTR(Hix2P2pState) ps = reinterpret_cast<G_CPTR(Hix2P2pState)>(hix2_uniform_u64<false>(p2p_state_va));
        const uint32_t world = ps->world;
        if (world <= 1u) return false;
        const uint32_t cta = hix2_uniform_u32<false>(static_cast<uint32_t>(blockIdx.x));
        const uint32_t tid = hix2_phase_u32(static_cast<uint32_t>(threadIdx.x));
        const uint32_t seq = hix2_p2p_next_seq(ps);
        const uint32_t gid = cta * static_cast<uint32_t>(kQwen4MegaThreads) + tid;
        G_PTR(uint16_t) buf_p = reinterpret_cast<G_PTR(uint16_t)>(buf_va);
        const bool aligned_u4 = ((buf_va & 15ull) == 0ull) && ((n_elems & 7u) == 0u);
        const uint32_t n4 = n_elems >> 3;
        const uint32_t active_ctas = aligned_u4
            ? ((n4 + static_cast<uint32_t>(kQwen4MegaThreads) - 1u) / static_cast<uint32_t>(kQwen4MegaThreads))
            : mega_ctas;
        const uint32_t eff_ctas = (active_ctas > 0u && active_ctas < mega_ctas) ? active_ctas : mega_ctas;
        const uint32_t gstride = eff_ctas * static_cast<uint32_t>(kQwen4MegaThreads);
        if (cta < eff_ctas) {
            hix2_p2p_push_f16(ps, seq, buf_p, n_elems, gid, gstride);
        }
        if (mega_p2p_sync_fused(ctr, gen, mega_ctas, s_step_gen, ps, seq)) {
            return true;
        }
        if (cta < eff_ctas) {
            if (aligned_u4) {
                const uint32_t rank = ps->rank;
                const uint32_t slot = seq & 1u;
                const uint64_t max_u4 = ps->max_bytes >> 4;
                G_CPTR(uint4) mine4 = reinterpret_cast<G_CPTR(uint4)>(ps->peer_stage_va[rank]) +
                                      (static_cast<uint64_t>(slot) * world) * max_u4;
                mega_p2p_sum_vec_f16(buf_p, buf_p, mine4, max_u4, rank, world, n4, gid, gstride);
            } else {
                hix2_p2p_sum_f16(ps, seq, buf_p, buf_p, n_elems, gid, gstride);
            }
        }
        hix2_mega_barrier_sync<true, false>(ctr, gen, mega_ctas, s_step_gen);
        return hix2_mega_sync_aborted(*s_step_gen);
    }
}

template <bool IsTp>
__device__ __forceinline__ bool mega_p2p_allreduce_sub_out_after_push_ex(
    G_CPTR(Hix2P2pState) ps,
    uint32_t seq,
    G_PTR(uint32_t) ctr,
    G_PTR(uint32_t) gen,
    uint32_t mega_ctas,
    uint32_t* s_step_gen,
    uint64_t buf_va,
    uint32_t n_elems) {
    if constexpr (!IsTp) {
        (void)ps; (void)seq; (void)ctr; (void)gen; (void)mega_ctas;
        (void)s_step_gen; (void)buf_va; (void)n_elems;
        return false;
    } else {
        const uint32_t world = ps->world;
        const uint32_t cta = hix2_uniform_u32<false>(static_cast<uint32_t>(blockIdx.x));
        const uint32_t tid = hix2_phase_u32(static_cast<uint32_t>(threadIdx.x));
        const uint32_t gid = cta * static_cast<uint32_t>(kQwen4MegaThreads) + tid;
        G_PTR(uint16_t) buf_p = reinterpret_cast<G_PTR(uint16_t)>(buf_va);
        const uint32_t n4 = n_elems >> 3;
        const uint32_t active_ctas =
            (n4 + static_cast<uint32_t>(kQwen4MegaThreads) - 1u) / static_cast<uint32_t>(kQwen4MegaThreads);
        const uint32_t eff_ctas = (active_ctas > 0u && active_ctas < mega_ctas) ? active_ctas : mega_ctas;
        const uint32_t gstride = eff_ctas * static_cast<uint32_t>(kQwen4MegaThreads);
        if (mega_p2p_sync_fused(ctr, gen, mega_ctas, s_step_gen, ps, seq)) {
            return true;
        }
        if (cta < eff_ctas) {
            const uint32_t rank = ps->rank;
            const uint32_t slot = seq & 1u;
            const uint64_t max_u4 = ps->max_bytes >> 4;
            G_CPTR(uint4) mine4 = reinterpret_cast<G_CPTR(uint4)>(ps->peer_stage_va[rank]) +
                                  (static_cast<uint64_t>(slot) * world) * max_u4;
            mega_p2p_sum_vec_f16(buf_p, buf_p, mine4, max_u4, rank, world, n4, gid, gstride);
        }
        hix2_mega_barrier_sync<true, false>(ctr, gen, mega_ctas, s_step_gen);
        return hix2_mega_sync_aborted(*s_step_gen);
    }
}

template <bool IS_V6 = false>
__device__ __forceinline__ void qwen4_fwht_quant_row_offset(
    uint64_t x_va,
    uint32_t x_stride_elems,
    uint32_t pid_in,
    uint32_t pid_out,
    uint64_t inv_col_scale_va,
    uint64_t out_i8_va,
    uint64_t out_sc_va,
    uint32_t k_cols,
    uint32_t rot_in,
    uint32_t sw_mode,
    uint32_t col_off,
    uint32_t col_seed,
    float* lds_fwht_flat,
    float* s_am,
    float* lds_tiles = nullptr) {
    const uint64_t x_row_va = x_va + static_cast<uint64_t>(pid_in) * x_stride_elems * 2ull;
    const uint64_t out_i8_row_va = out_i8_va + static_cast<uint64_t>(pid_out) * k_cols;
    const uint64_t out_sc_row_va = out_sc_va + static_cast<uint64_t>(pid_out) * 4ull;
    hix2_v5_fwht_quant_row<false>(
        x_row_va, IS_V6 ? 0ull : inv_col_scale_va, 0ull, 0ull, out_i8_row_va, out_sc_row_va,
        0u, 1u, 1u, k_cols, rot_in, sw_mode, col_off, col_seed,
        0.0f, 0.0f, lds_fwht_flat, s_am, lds_tiles);
}

template <bool IS_V6 = false, bool IS_TP = false>
__device__ __forceinline__ void qwen4_verify_moe_fused_m3_m4_row(
    uint64_t x_va,
    uint32_t x_stride_elems,
    uint32_t row_idx,
    bool unrot_g,
    uint32_t g_off,
    uint32_t g_seed,
    uint64_t g_prs_va,
    bool unrot_u,
    uint32_t u_off,
    uint32_t u_seed,
    uint64_t u_prs_va,
    uint64_t inv_col_scale_va,
    uint64_t out_i8_va,
    uint64_t out_sc_va,
    uint32_t pid_out,
    uint32_t k_cols,
    uint32_t col_off,
    uint32_t col_seed,
    float* lds_tiles,
    float* s_am) {
    const uint32_t tid = hix2_phase_u32(static_cast<uint32_t>(threadIdx.x));
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t tiles = k_cols >> 7;
    G_CPTR(uint16_t) gp = reinterpret_cast<G_CPTR(uint16_t)>(x_va) + static_cast<uint64_t>(row_idx) * x_stride_elems;
    G_CPTR(uint16_t) up = gp + k_cols;
    G_CPTR(float) g_prs = (unrot_g && g_prs_va != 0ull) ? reinterpret_cast<G_CPTR(float)>(g_prs_va) : nullptr;
    G_CPTR(float) u_prs = (unrot_u && u_prs_va != 0ull) ? reinterpret_cast<G_CPTR(float)>(u_prs_va) : nullptr;
    G_CPTR(uint16_t) ics = (!IS_V6 && inv_col_scale_va != 0ull) ? reinterpret_cast<G_CPTR(uint16_t)>(inv_col_scale_va) : nullptr;
    const bool has_ics = (ics != nullptr);

    float am = 0.0f;
    for (uint32_t t_base = 0u; t_base < tiles; t_base += 8u) {
        const uint32_t tl = t_base + wave;
        if (tl < tiles) {
            const uint32_t base_c = tl * 128u + lane * 4u;
            float gf[4], uf[4];
            {
                const uint2 gv = *reinterpret_cast<G_CPTR(uint2)>(gp + base_c);
                hix2_unpack_h2_word(gv.x, gf[0], gf[1]);
                hix2_unpack_h2_word(gv.y, gf[2], gf[3]);
            }
            if (unrot_g) {
                hix2_fwht128_wave32_regs(gf, lane);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float val = gf[i] * hix2_rademacher_sign(g_seed, g_off + base_c + static_cast<uint32_t>(i));
                    if (g_prs != nullptr) val = hix2_round_f16_f(val) * g_prs[base_c + static_cast<uint32_t>(i)];
                    gf[i] = hix2_round_f16_f(val);
                }
            }
            {
                const uint2 uv = *reinterpret_cast<G_CPTR(uint2)>(up + base_c);
                hix2_unpack_h2_word(uv.x, uf[0], uf[1]);
                hix2_unpack_h2_word(uv.y, uf[2], uf[3]);
            }
            if (unrot_u) {
                hix2_fwht128_wave32_regs(uf, lane);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float val = uf[i] * hix2_rademacher_sign(u_seed, u_off + base_c + static_cast<uint32_t>(i));
                    if (u_prs != nullptr) val = hix2_round_f16_f(val) * u_prs[base_c + static_cast<uint32_t>(i)];
                    uf[i] = hix2_round_f16_f(val);
                }
            }
            #pragma nounroll
            for (int i = 0; i < 4; ++i) {
                const float sig = 1.0f / (1.0f + expf(-gf[i]));
                float prod = (gf[i] * sig) * uf[i];
                asm volatile("" : "+v"(prod));
                gf[i] = hix2_round_f16_f(prod);
            }
            if (has_ics) {
                const uint2 iv = *reinterpret_cast<G_CPTR(uint2)>(ics + base_c);
                float ic0, ic1, ic2, ic3;
                hix2_unpack_h2_word(iv.x, ic0, ic1);
                hix2_unpack_h2_word(iv.y, ic2, ic3);
                gf[0] *= ic0; gf[1] *= ic1; gf[2] *= ic2; gf[3] *= ic3;
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                gf[i] *= hix2_rademacher_sign(col_seed, col_off + base_c + static_cast<uint32_t>(i));
            }
            hix2_fwht128_wave32_regs(gf, lane);
            *reinterpret_cast<float4*>(lds_tiles + base_c) = make_float4(gf[0], gf[1], gf[2], gf[3]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(gf[i]));
        }
    }
    am = hix2_wave_max_f32(am);
    if (lane == 0u) s_am[wave] = am;
    __syncthreads();

    float tok_am = s_am[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) tok_am = fmaxf(tok_am, s_am[i]);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;

    G_PTR(int8_t) row_out = reinterpret_cast<G_PTR(int8_t)>(out_i8_va) + static_cast<uint64_t>(pid_out) * k_cols;
    G_PTR(float) sc_out = reinterpret_cast<G_PTR(float)>(out_sc_va) + static_cast<uint64_t>(pid_out);
    for (uint32_t t_base = 0u; t_base < tiles; t_base += 8u) {
        const uint32_t tl = t_base + wave;
        if (tl < tiles) {
            const uint32_t base_c = tl * 128u + lane * 4u;
            const float4 v = *reinterpret_cast<const float4*>(lds_tiles + base_c);
            *reinterpret_cast<G_PTR(uint32_t)>(row_out + base_c) = hix2_v5_pack_i8x4(v.x, v.y, v.z, v.w, inv);
        }
    }
    if (tid == 0u) sc_out[0] = tok_am * (1.0f / 127.0f);
}

__device__ __forceinline__ void qwen4_unrot128_rows(
    uint64_t va,
    uint32_t m_rows,
    uint32_t n_cols,
    uint32_t row_stride_elems,
    uint32_t row_off,
    uint32_t row_seed,
    uint64_t post_rs_va,
    uint32_t post_rs_row_stride,
    bool is_f32,
    uint32_t global_wave,
    uint32_t total_waves,
    uint32_t lane) {
    const uint32_t tiles = n_cols >> 7;
    const uint32_t tot_tiles = m_rows * tiles;
    G_CPTR(float) prs = (post_rs_va != 0ull) ? reinterpret_cast<G_CPTR(float)>(post_rs_va) : nullptr;
    for (uint32_t tr = global_wave; tr < tot_tiles; tr += total_waves) {
        const uint32_t t_row = tr / tiles;
        const uint32_t t = tr - t_row * tiles;
        const uint32_t tile_col = t * 128u + lane * 4u;
        const uint64_t elem_off = static_cast<uint64_t>(t_row) * row_stride_elems + tile_col;
        float a[4];
        if (is_f32) {
            const float4 iv = *reinterpret_cast<G_CPTR(float4)>(reinterpret_cast<G_CPTR(float)>(va) + elem_off);
            a[0] = iv.x; a[1] = iv.y; a[2] = iv.z; a[3] = iv.w;
        } else {
            const uint2 iv = *reinterpret_cast<G_CPTR(uint2)>(reinterpret_cast<G_CPTR(uint16_t)>(va) + elem_off);
            const uint16_t* ih = reinterpret_cast<const uint16_t*>(&iv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = hix2_h_bits2f(ih[i]);
        }
        hix2_fwht128_wave32_regs(a, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float u = a[i] * hix2_rademacher_sign(row_seed, row_off + tile_col + static_cast<uint32_t>(i));
            if (prs != nullptr) {
                const uint32_t rs_idx = t_row * post_rs_row_stride + tile_col + static_cast<uint32_t>(i);
                if (!is_f32) u = hix2_round_f16_f(u);
                u *= prs[rs_idx];
            }
            a[i] = u;
        }
        if (is_f32) {
            *reinterpret_cast<G_PTR(float4)>(reinterpret_cast<G_PTR(float)>(va) + elem_off) = make_float4(a[0], a[1], a[2], a[3]);
        } else {
            *reinterpret_cast<G_PTR(uint2)>(reinterpret_cast<G_PTR(uint16_t)>(va) + elem_off) =
                make_uint2(hix2_pack_h2_bits(a[0], a[1]), hix2_pack_h2_bits(a[2], a[3]));
        }
    }
}
