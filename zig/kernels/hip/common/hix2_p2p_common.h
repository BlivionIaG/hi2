#pragma once

#include "hix2_abi.h"
#include "hix2_common.h"

struct Hix2P2pValIdxPair {
    float v;
    uint32_t idx;
};

__device__ __forceinline__ uint64_t hix2_p2p_ms_code(
    uint32_t phase, uint32_t peer, uint32_t seq, uint64_t ms, uint32_t bits) {
    const uint64_t u = (ms / 16ull > 0xFFFFull) ? 0xFFFFull : (ms / 16ull);
    return (1ull | static_cast<uint64_t>(bits)) |
           (static_cast<uint64_t>(phase & 0xFu) << 8) |
           (static_cast<uint64_t>(peer & 0xFu) << 12) |
           (u << 16) |
           (static_cast<uint64_t>(seq) << 32);
}

__device__ __forceinline__ uint32_t hix2_g_atomic_load_sys_u32(G_CPTR(uint32_t) p) {
    return __hip_atomic_load(const_cast<G_PTR(uint32_t)>(p), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void hix2_g_atomic_store_sys_u32(G_PTR(uint32_t) p, uint32_t v) {
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void hix2_g_atomic_store_sys_u64(G_PTR(uint64_t) p, uint64_t v) {
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

// Diagnostic ms conversion on the cold P2P timeout path. Using float reciprocal
// avoids inlining a ~120-insn 64-bit software udiv (+9..12 SGPRs) into every
// TP megakernel / verify slice call site.
__device__ __forceinline__ uint64_t hix2_p2p_ticks_to_ms(uint64_t dt, uint64_t ticks_per_ms) {
    const float f_dt = static_cast<float>(dt);
    const float f_tpm = static_cast<float>(ticks_per_ms);
    return static_cast<uint64_t>(f_dt * __builtin_amdgcn_rcpf(f_tpm));
}

__device__ __forceinline__ void hix2_p2p_abort_ms(
    G_PTR(uint32_t) timeout_p,
    G_PTR(uint64_t) report_p,
    uint32_t phase,
    uint32_t peer,
    uint32_t seq,
    uint64_t ms,
    uint32_t bits) {
    uint32_t expected = 0u;
    if (__atomic_compare_exchange_n(timeout_p, &expected, 1u, false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
        hix2_g_atomic_store_sys_u64(report_p, hix2_p2p_ms_code(phase, peer, seq, ms, bits));
    }
}

__device__ __forceinline__ bool hix2_p2p_before(uint32_t flag, uint32_t seq) {
    return static_cast<int32_t>(flag - seq) < 0;
}

__device__ __forceinline__ void hix2_p2p_announce(
    G_CPTR(Hix2P2pState) ps,
    uint32_t rank,
    uint32_t world,
    uint32_t seq) {
    // Write to peers first, own slot LAST so peer probe checks accurately see all prior stores flushed.
    for (uint32_t k = 1u; k <= world; ++k) {
        const uint32_t j = (rank + k) % world;
        G_PTR(uint32_t) dst_flags = reinterpret_cast<G_PTR(uint32_t)>(ps->peer_flags_va[j]);
        hix2_g_atomic_store_sys_u32(&dst_flags[rank], seq);
    }
}

__device__ __forceinline__ bool hix2_p2p_peer_announced(
    G_CPTR(Hix2P2pState) ps,
    uint32_t j,
    uint32_t seq) {
    G_CPTR(uint32_t) pflags = reinterpret_cast<G_CPTR(uint32_t)>(ps->peer_flags_va[j]);
    const uint32_t v = __hip_atomic_load(const_cast<G_PTR(uint32_t)>(&pflags[j]), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    return !hix2_p2p_before(v, seq);
}

__device__ __forceinline__ bool hix2_p2p_wait_peers(
    G_CPTR(Hix2P2pState) ps,
    uint32_t rank,
    uint32_t world,
    uint32_t seq,
    bool track_live,
    G_PTR(uint32_t) timeout_p,
    G_PTR(uint64_t) report_p) {
    G_CPTR(uint32_t) myflags = reinterpret_cast<G_CPTR(uint32_t)>(ps->peer_flags_va[rank]);
    const uint64_t wait_ticks = ps->wait_ticks;
    const uint64_t ticks_per_ms = (ps->ticks_per_ms != 0ull) ? ps->ticks_per_ms : 100000ull;
    const uint64_t slow_ticks = HIX2_AR_SLOW_MS * ticks_per_ms;

    for (uint32_t j = 0u; j < world; ++j) {
        if (j == rank) continue;
        uint32_t poll_iter = 0u;
        uint64_t t0 = 0ull;
        uint64_t dt = 0ull;
        uint64_t next_probe = slow_ticks;
        int64_t seen_dt = -1;
        uint32_t bits = 0u;
        bool live = false;
        while (hix2_p2p_before(hix2_g_atomic_load_sys_u32(&myflags[j]), seq)) {
            __builtin_amdgcn_s_sleep(1);
            if ((++poll_iter & 255u) != 0u) continue;
            const uint64_t now = gpu_wall_clock64();
            if (t0 == 0ull) t0 = now;
            dt = now - t0;
            if (dt < next_probe && dt <= wait_ticks) continue;
            next_probe = dt + HIX2_AR_PROBE_MS * ticks_per_ms;
            if (seen_dt < 0 && hix2_p2p_peer_announced(ps, j, seq)) {
                seen_dt = static_cast<int64_t>(dt);
                bits = HIX2_AR_REC_SEEN;
            }
            const bool lost = (seen_dt >= 0) && ((dt - static_cast<uint64_t>(seen_dt)) > HIX2_AR_LOST_MS * ticks_per_ms);
            const bool aborted_elsewhere = (__atomic_load_n(timeout_p, __ATOMIC_RELAXED) != 0u);
            if (lost || dt > wait_ticks || aborted_elsewhere) {
                if (!hix2_p2p_before(hix2_g_atomic_load_sys_u32(&myflags[j]), seq)) {
                    break;
                }
                hix2_p2p_abort_ms(timeout_p, report_p, 2u, j, seq, hix2_p2p_ticks_to_ms(dt, ticks_per_ms), bits);
                return true;
            }
            if (track_live) {
                hix2_g_atomic_store_sys_u64(&report_p[1], hix2_p2p_ms_code(2u, j, seq, hix2_p2p_ticks_to_ms(dt, ticks_per_ms), HIX2_AR_REC_LIVE | bits));
                live = true;
            }
        }
        if (track_live && (live || dt > slow_ticks)) {
            hix2_g_atomic_store_sys_u64(&report_p[1], hix2_p2p_ms_code(2u, j, seq, hix2_p2p_ticks_to_ms(dt, ticks_per_ms), bits));
        }
    }
    return false;
}

__device__ __forceinline__ float4 hix2_p2p_load_sum_f4(
    G_CPTR(Hix2P2pState) ps,
    uint32_t slot,
    uint32_t rank,
    uint32_t world,
    uint64_t max_elems4,
    float4 self_val,
    uint32_t idx4) {
    G_CPTR(float4) mine4 = reinterpret_cast<G_CPTR(float4)>(ps->peer_stage_va[rank]) +
                           (static_cast<uint64_t>(slot) * world) * max_elems4;
    if (world == 2u) {
        const float4 pv = mine4[static_cast<uint64_t>(1u - rank) * max_elems4 + idx4];
        const float4 v0 = (rank == 0u) ? self_val : pv;
        const float4 v1 = (rank == 0u) ? pv : self_val;
        return make_float4(v0.x + v1.x, v0.y + v1.y, v0.z + v1.z, v0.w + v1.w);
    }
    if (world == 4u) {
        const float4 v0 = (rank == 0u) ? self_val : static_cast<float4>(mine4[0ull * max_elems4 + idx4]);
        const float4 v1 = (rank == 1u) ? self_val : static_cast<float4>(mine4[1ull * max_elems4 + idx4]);
        const float4 v2 = (rank == 2u) ? self_val : static_cast<float4>(mine4[2ull * max_elems4 + idx4]);
        const float4 v3 = (rank == 3u) ? self_val : static_cast<float4>(mine4[3ull * max_elems4 + idx4]);
        return make_float4(
            ((v0.x + v1.x) + v2.x) + v3.x,
            ((v0.y + v1.y) + v2.y) + v3.y,
            ((v0.z + v1.z) + v2.z) + v3.z,
            ((v0.w + v1.w) + v2.w) + v3.w);
    }
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint32_t j = 0u; j < world; ++j) {
        const float4 v4 = (j == rank) ? self_val : static_cast<float4>(mine4[static_cast<uint64_t>(j) * max_elems4 + idx4]);
        s0 += v4.x;
        s1 += v4.y;
        s2 += v4.z;
        s3 += v4.w;
    }
    return make_float4(s0, s1, s2, s3);
}

__device__ __forceinline__ float hix2_p2p_load_sum_f1(
    G_CPTR(Hix2P2pState) ps,
    uint32_t slot,
    uint32_t rank,
    uint32_t world,
    uint64_t max_elems,
    float self_val,
    uint32_t idx) {
    G_CPTR(float) mine = reinterpret_cast<G_CPTR(float)>(ps->peer_stage_va[rank]) +
                         (static_cast<uint64_t>(slot) * world) * max_elems;
    if (world == 2u) {
        const float pv = mine[static_cast<uint64_t>(1u - rank) * max_elems + idx];
        const float v0 = (rank == 0u) ? self_val : pv;
        const float v1 = (rank == 0u) ? pv : self_val;
        return v0 + v1;
    }
    if (world == 4u) {
        const float v0 = (rank == 0u) ? self_val : mine[0ull * max_elems + idx];
        const float v1 = (rank == 1u) ? self_val : mine[1ull * max_elems + idx];
        const float v2 = (rank == 2u) ? self_val : mine[2ull * max_elems + idx];
        const float v3 = (rank == 3u) ? self_val : mine[3ull * max_elems + idx];
        return ((v0 + v1) + v2) + v3;
    }
    float s = 0.0f;
    for (uint32_t j = 0u; j < world; ++j) {
        s += (j == rank) ? self_val : mine[static_cast<uint64_t>(j) * max_elems + idx];
    }
    return s;
}

__device__ __forceinline__ uint32_t hix2_p2p_next_seq(G_CPTR(Hix2P2pState) ps) {
    return __hip_atomic_load(
        reinterpret_cast<G_CPTR(uint32_t)>(ps->seq_va),
        __ATOMIC_RELAXED,
        __HIP_MEMORY_SCOPE_AGENT) + 1u;
}

__device__ __forceinline__ bool hix2_p2p_is_aborted(G_CPTR(Hix2P2pState) ps) {
    return __hip_atomic_load(
        reinterpret_cast<G_CPTR(uint32_t)>(ps->timeout_va),
        __ATOMIC_RELAXED,
        __HIP_MEMORY_SCOPE_SYSTEM) != 0u;
}

__device__ __forceinline__ bool hix2_p2p_cta0_sync_seq(
    G_CPTR(Hix2P2pState) ps,
    uint32_t seq) {
    const uint32_t rank = ps->rank;
    const uint32_t world = ps->world;
    G_PTR(uint32_t) timeout_p = reinterpret_cast<G_PTR(uint32_t)>(ps->timeout_va);
    G_PTR(uint64_t) report_p = reinterpret_cast<G_PTR(uint64_t)>(ps->report_va);
    __hip_atomic_store(
        reinterpret_cast<G_PTR(uint32_t)>(ps->seq_va),
        seq,
        __ATOMIC_RELAXED,
        __HIP_MEMORY_SCOPE_AGENT);
    hix2_p2p_announce(ps, rank, world, seq);
    return hix2_p2p_wait_peers(ps, rank, world, seq, false, timeout_p, report_p);
}

__device__ __forceinline__ void hix2_p2p_push_f16(
    G_CPTR(Hix2P2pState) ps,
    uint32_t seq,
    G_CPTR(uint16_t) src_f16,
    uint32_t n_elems,
    uint32_t gid,
    uint32_t gstride) {
    const uint32_t rank = ps->rank;
    const uint32_t world = ps->world;
    const uint32_t slot = seq & 1u;
    if (((reinterpret_cast<uint64_t>(src_f16) & 15ull) == 0ull) && ((n_elems & 7u) == 0u)) {
        const uint32_t n4 = n_elems >> 3;
        const uint64_t max_u4 = ps->max_bytes >> 4;
        const uint64_t dst_off4 = (static_cast<uint64_t>(slot) * world + rank) * max_u4;
        G_CPTR(uint4) src4 = reinterpret_cast<G_CPTR(uint4)>(src_f16);
        for (uint32_t i = gid; i < n4; i += gstride) {
            const uint4 v = src4[i];
            const uint32_t vx = v.x, vy = v.y, vz = v.z, vw = v.w;
            for (uint32_t k = 1u; k < world; ++k) {
                const uint32_t j = (rank + k < world) ? (rank + k) : (rank + k - world);
                G_PTR(uint4) peer4 = reinterpret_cast<G_PTR(uint4)>(ps->peer_stage_va[j]) + dst_off4;
                peer4[i] = make_uint4(vx, vy, vz, vw);
            }
        }
    } else {
        const uint64_t max_u16 = ps->max_bytes >> 1;
        const uint64_t dst_off = (static_cast<uint64_t>(slot) * world + rank) * max_u16;
        for (uint32_t i = gid; i < n_elems; i += gstride) {
            const uint16_t v = src_f16[i];
            for (uint32_t j = 0u; j < world; ++j) {
                if (j == rank) continue;
                G_PTR(uint16_t) peer = reinterpret_cast<G_PTR(uint16_t)>(ps->peer_stage_va[j]) + dst_off;
                peer[i] = v;
            }
        }
    }
    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
}

__device__ __forceinline__ void hix2_p2p_sum_f16(
    G_CPTR(Hix2P2pState) ps,
    uint32_t seq,
    G_CPTR(uint16_t) self_f16,
    G_PTR(uint16_t) dst_f16,
    uint32_t n_elems,
    uint32_t gid,
    uint32_t gstride) {
    const uint32_t rank = ps->rank;
    const uint32_t world = ps->world;
    const uint32_t slot = seq & 1u;
    if (((reinterpret_cast<uint64_t>(self_f16) & 15ull) == 0ull) &&
        ((reinterpret_cast<uint64_t>(dst_f16) & 15ull) == 0ull) &&
        ((n_elems & 7u) == 0u)) {
        const uint32_t n4 = n_elems >> 3;
        const uint64_t max_u4 = ps->max_bytes >> 4;
        G_CPTR(uint4) mine4 = reinterpret_cast<G_CPTR(uint4)>(ps->peer_stage_va[rank]) +
                              (static_cast<uint64_t>(slot) * world) * max_u4;
        G_CPTR(uint4) self4 = reinterpret_cast<G_CPTR(uint4)>(self_f16);
        G_PTR(uint4) out4 = reinterpret_cast<G_PTR(uint4)>(dst_f16);
        for (uint32_t i = gid; i < n4; i += gstride) {
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            float a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
            for (uint32_t j = 0u; j < world; ++j) {
                const uint4 v4 = (j == rank) ? self4[i] : mine4[static_cast<uint64_t>(j) * max_u4 + i];
                float f0, f1;
                hix2_unpack_h2_word(v4.x, f0, f1); a0 += f0; a1 += f1;
                hix2_unpack_h2_word(v4.y, f0, f1); a2 += f0; a3 += f1;
                hix2_unpack_h2_word(v4.z, f0, f1); a4 += f0; a5 += f1;
                hix2_unpack_h2_word(v4.w, f0, f1); a6 += f0; a7 += f1;
            }
            out4[i] = make_uint4(
                hix2_pack_h2_bits(a0, a1),
                hix2_pack_h2_bits(a2, a3),
                hix2_pack_h2_bits(a4, a5),
                hix2_pack_h2_bits(a6, a7));
        }
    } else {
        const uint64_t max_u16 = ps->max_bytes >> 1;
        G_CPTR(uint16_t) mine = reinterpret_cast<G_CPTR(uint16_t)>(ps->peer_stage_va[rank]) +
                                (static_cast<uint64_t>(slot) * world) * max_u16;
        for (uint32_t i = gid; i < n_elems; i += gstride) {
            float s = 0.0f;
            for (uint32_t j = 0u; j < world; ++j) {
                const uint16_t h = (j == rank) ? self_f16[i] : mine[static_cast<uint64_t>(j) * max_u16 + i];
                s += hix2_h_bits2f(h);
            }
            dst_f16[i] = hix2_f2h_bits(s);
        }
    }
}

__device__ __forceinline__ void hix2_p2p_gather_f16(
    G_CPTR(Hix2P2pState) ps,
    uint32_t seq,
    G_CPTR(uint16_t) self_f16,
    G_PTR(uint16_t) dst_f16,
    uint32_t m_tokens,
    uint32_t local_cols,
    uint32_t gid,
    uint32_t gstride) {
    const uint32_t rank = ps->rank;
    const uint32_t world = ps->world;
    const uint32_t slot = seq & 1u;
    if (((reinterpret_cast<uint64_t>(self_f16) & 15ull) == 0ull) &&
        ((reinterpret_cast<uint64_t>(dst_f16) & 15ull) == 0ull) &&
        ((local_cols & 7u) == 0u)) {
        const uint32_t loc_v4 = local_cols >> 3;
        const uint32_t full_v4 = world * loc_v4;
        const uint64_t max_u4 = ps->max_bytes >> 4;
        G_CPTR(uint4) mine4 = reinterpret_cast<G_CPTR(uint4)>(ps->peer_stage_va[rank]) +
                              (static_cast<uint64_t>(slot) * world) * max_u4;
        G_CPTR(uint4) self4 = reinterpret_cast<G_CPTR(uint4)>(self_f16);
        G_PTR(uint4) dst4 = reinterpret_cast<G_PTR(uint4)>(dst_f16);
        for (uint32_t j = 0u; j < world; ++j) {
            G_CPTR(uint4) src_j = (j == rank)
                ? self4
                : (mine4 + static_cast<uint64_t>(j) * max_u4);
            for (uint32_t t = 0u; t < m_tokens; ++t) {
                G_CPTR(uint4) s_row = src_j + static_cast<uint64_t>(t) * loc_v4;
                G_PTR(uint4) d_row = dst4 + static_cast<uint64_t>(t) * full_v4 + static_cast<uint64_t>(j) * loc_v4;
                for (uint32_t c = gid; c < loc_v4; c += gstride) {
                    d_row[c] = s_row[c];
                }
            }
        }
    } else {
        const uint32_t full_cols = world * local_cols;
        const uint64_t max_u16 = ps->max_bytes >> 1;
        G_CPTR(uint16_t) mine = reinterpret_cast<G_CPTR(uint16_t)>(ps->peer_stage_va[rank]) +
                                (static_cast<uint64_t>(slot) * world) * max_u16;
        for (uint32_t j = 0u; j < world; ++j) {
            G_CPTR(uint16_t) src_j = (j == rank)
                ? self_f16
                : (mine + static_cast<uint64_t>(j) * max_u16);
            for (uint32_t t = 0u; t < m_tokens; ++t) {
                G_CPTR(uint16_t) s_row = src_j + static_cast<uint64_t>(t) * local_cols;
                G_PTR(uint16_t) d_row = dst_f16 + static_cast<uint64_t>(t) * full_cols + static_cast<uint64_t>(j) * local_cols;
                for (uint32_t c = gid; c < local_cols; c += gstride) {
                    d_row[c] = s_row[c];
                }
            }
        }
    }
}

__device__ __forceinline__ bool hix2_p2p_argmax_m_cta0(
    G_CPTR(Hix2P2pState) ps,
    const float* s_best_v,
    const uint32_t* s_best_idx,
    uint32_t m_rows,
    uint32_t tid,
    uint32_t* s_timed_out,
    uint32_t* out_idx) {
    const uint32_t rank = ps->rank;
    const uint32_t world = ps->world;
    const uint32_t seq = hix2_p2p_next_seq(ps);
    const uint32_t slot = seq & 1u;
    const uint64_t max_pairs = ps->max_bytes / sizeof(Hix2P2pValIdxPair);
    const uint64_t dst_off = (static_cast<uint64_t>(slot) * world + rank) * max_pairs;
    if (tid < m_rows) {
        const Hix2P2pValIdxPair pv{ s_best_v[tid], s_best_idx[tid] };
        for (uint32_t j = 0u; j < world; ++j) {
            if (j == rank) continue;
            G_PTR(Hix2P2pValIdxPair) peer = reinterpret_cast<G_PTR(Hix2P2pValIdxPair)>(ps->peer_stage_va[j]) + dst_off;
            peer[tid] = pv;
        }
        asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    }
    __syncthreads();
    if (tid == 0u) {
        *s_timed_out = hix2_p2p_cta0_sync_seq(ps, seq) ? 1u : 0u;
    }
    __syncthreads();
    if (*s_timed_out != 0u) {
        if (tid < m_rows) out_idx[tid] = s_best_idx[tid];
        return true;
    }
    asm volatile("buffer_gl1_inv\n\tbuffer_gl0_inv\n\ts_dcache_inv\n\ts_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
    G_CPTR(Hix2P2pValIdxPair) mine = reinterpret_cast<G_CPTR(Hix2P2pValIdxPair)>(ps->peer_stage_va[rank]) +
                                     (static_cast<uint64_t>(slot) * world) * max_pairs;
    if (tid < m_rows) {
        Hix2P2pValIdxPair best{ s_best_v[tid], s_best_idx[tid] };
        for (uint32_t j = 0u; j < world; ++j) {
            if (j == rank) continue;
            const Hix2P2pValIdxPair cand = mine[static_cast<uint64_t>(j) * max_pairs + tid];
            if (cand.v > best.v || (cand.v == best.v && cand.idx < best.idx)) {
                best = cand;
            }
        }
        out_idx[tid] = best.idx;
    }
    return false;
}
