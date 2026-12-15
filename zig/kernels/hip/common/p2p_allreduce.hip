#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_p2p_common.h"

static constexpr uint32_t kP2pThreads = 256u;

__device__ __forceinline__ void p2p_announce_fast(
    G_CPTR(Hix2P2pState) ps,
    uint32_t rank,
    uint32_t world,
    uint32_t seq) {
    // Issue all peer flag writes concurrently, wait once for PCIe store drainage, then publish self.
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
    __hip_atomic_store(&self_flags[rank], seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ bool p2p_wait_peers_fast(
    G_CPTR(Hix2P2pState) ps,
    uint32_t rank,
    uint32_t world,
    uint32_t seq,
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
        // System-relaxed load emits uncached global_load glc/slc without per-poll buffer_gl1_inv.
        while (hix2_p2p_before(
            __hip_atomic_load(const_cast<G_PTR(uint32_t)>(&myflags[j]), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM),
            seq)) {
            __builtin_amdgcn_s_sleep(1);
            if ((++poll_iter & 255u) != 0u) continue;
            const uint64_t now = gpu_wall_clock64();
            if (t0 == 0ull) t0 = now;
            dt = now - t0;
            if (__atomic_load_n(timeout_p, __ATOMIC_RELAXED) != 0u) {
                hix2_p2p_abort_ms(timeout_p, report_p, 2u, j, seq, dt / ticks_per_ms, bits | 2u);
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
                hix2_p2p_abort_ms(timeout_p, report_p, 2u, j, seq, dt / ticks_per_ms, bits | (live ? 4u : 0u));
                return true;
            }
        }
    }
    return false;
}

__device__ __forceinline__ bool p2p_barrier_sync(
    G_CPTR(Hix2P2pState) ps,
    uint32_t seq,
    uint32_t p,
    uint32_t n_blocks,
    bool wait_own_flag) {
    (void)wait_own_flag;
    __shared__ uint32_t s_abort;
    const uint32_t t = static_cast<uint32_t>(threadIdx.x);
    const uint32_t b = static_cast<uint32_t>(blockIdx.x);
    const uint32_t rank = ps->rank;
    const uint32_t world = ps->world;

    G_PTR(uint32_t) arrive_p = reinterpret_cast<G_PTR(uint32_t)>(ps->arrive_va);
    G_PTR(uint32_t) seq_p = reinterpret_cast<G_PTR(uint32_t)>(ps->seq_va);
    G_PTR(uint32_t) timeout_p = reinterpret_cast<G_PTR(uint32_t)>(ps->timeout_va);
    G_PTR(uint64_t) report_p = reinterpret_cast<G_PTR(uint64_t)>(ps->report_va);

    if (n_blocks == 1u) {
        if (t == 0u) {
            s_abort = 0u;
            __hip_atomic_store(seq_p, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            p2p_announce_fast(ps, rank, world, seq);
            if (p2p_wait_peers_fast(ps, rank, world, seq, timeout_p, report_p)) {
                s_abort = 1u;
            }
            asm volatile("buffer_gl0_inv" ::: "memory");
        }
        __syncthreads();
        return s_abort != 0u;
    }

    if (t == 0u) {
        s_abort = 0u;
        (void)__hip_atomic_fetch_add(&arrive_p[p], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);

        const uint64_t wait_ticks = ps->wait_ticks;
        const uint64_t ticks_per_ms = (ps->ticks_per_ms != 0ull) ? ps->ticks_per_ms : 100000ull;

        if (b == 0u) {
            uint32_t bar_iter = 0u;
            uint64_t t0 = 0ull;
            while (__hip_atomic_load(&arrive_p[p], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < n_blocks) {
                __builtin_amdgcn_s_sleep(1);
                if ((++bar_iter & 255u) != 0u) continue;
                const uint64_t now = gpu_wall_clock64();
                if (t0 == 0ull) t0 = now;
                const uint64_t dt = now - t0;
                if (dt > wait_ticks) {
                    hix2_p2p_abort_ms(timeout_p, report_p, 1u, rank, seq, dt / ticks_per_ms, 0u);
                    s_abort = 1u;
                    break;
                }
            }
            if (s_abort == 0u) {
                p2p_announce_fast(ps, rank, world, seq);
                __hip_atomic_store(&arrive_p[p], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&arrive_p[1u - p], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(seq_p, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                if (p2p_wait_peers_fast(ps, rank, world, seq, timeout_p, report_p)) {
                    s_abort = 1u;
                }
            }
            if (s_abort != 0u) {
                __hip_atomic_store(&arrive_p[32u + p], seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
            // Local release flag on separate cacheline (byte offset 64+4*p) wakes all other CTAs.
            __hip_atomic_store(&arrive_p[16u + p], seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            asm volatile("buffer_gl0_inv" ::: "memory");
        } else {
            uint32_t bar_iter = 0u;
            while (hix2_p2p_before(__hip_atomic_load(&arrive_p[16u + p], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT), seq)) {
                __builtin_amdgcn_s_sleep(1);
                if ((++bar_iter & 255u) == 0u && __atomic_load_n(timeout_p, __ATOMIC_RELAXED) != 0u) {
                    s_abort = 1u;
                    break;
                }
            }
            asm volatile("buffer_gl0_inv" ::: "memory");
            if (s_abort == 0u && !hix2_p2p_before(__hip_atomic_load(&arrive_p[32u + p], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT), seq)) {
                s_abort = 1u;
            }
        }
    }
    __syncthreads();
    return s_abort != 0u;
}

template <typename T, typename LoadFn>
__device__ __forceinline__ uint4 p2p_pack_vec4(const LoadFn& load, uint32_t vi) {
    if constexpr (LoadFn::kCanVec4) {
        if (load.canVec4()) {
            return load.loadVec4(vi);
        }
    }
    constexpr uint32_t kVec = static_cast<uint32_t>(16u / sizeof(T));
    const uint32_t base = vi * kVec;
    if constexpr (sizeof(T) == 2u) {
        const uint32_t w0 = static_cast<uint32_t>(load(base + 0u)) |
                            (static_cast<uint32_t>(load(base + 1u)) << 16);
        const uint32_t w1 = static_cast<uint32_t>(load(base + 2u)) |
                            (static_cast<uint32_t>(load(base + 3u)) << 16);
        const uint32_t w2 = static_cast<uint32_t>(load(base + 4u)) |
                            (static_cast<uint32_t>(load(base + 5u)) << 16);
        const uint32_t w3 = static_cast<uint32_t>(load(base + 6u)) |
                            (static_cast<uint32_t>(load(base + 7u)) << 16);
        return make_uint4(w0, w1, w2, w3);
    } else if constexpr (sizeof(T) == 4u) {
        return make_uint4(
            __builtin_bit_cast(uint32_t, load(base + 0u)),
            __builtin_bit_cast(uint32_t, load(base + 1u)),
            __builtin_bit_cast(uint32_t, load(base + 2u)),
            __builtin_bit_cast(uint32_t, load(base + 3u)));
    } else if constexpr (sizeof(T) == 8u) {
        const uint64_t u0 = __builtin_bit_cast(uint64_t, load(base + 0u));
        const uint64_t u1 = __builtin_bit_cast(uint64_t, load(base + 1u));
        return make_uint4(
            static_cast<uint32_t>(u0), static_cast<uint32_t>(u0 >> 32),
            static_cast<uint32_t>(u1), static_cast<uint32_t>(u1 >> 32));
    } else {
        uint4 out = make_uint4(0u, 0u, 0u, 0u);
        T* pe = reinterpret_cast<T*>(&out);
        #pragma unroll
        for (uint32_t q = 0u; q < kVec; ++q) pe[q] = load(base + q);
        return out;
    }
}

template <typename T, typename LoadFn>
__device__ __forceinline__ bool p2p_exchange_barrier(
    G_CPTR(Hix2P2pState) ps,
    const LoadFn& load,
    uint32_t n_elems,
    uint32_t n_blocks,
    uint32_t& out_parity) {
    __shared__ uint32_t s_seq;
    __shared__ uint32_t s_abort;

    const uint32_t t = static_cast<uint32_t>(threadIdx.x);
    const uint32_t nt = static_cast<uint32_t>(blockDim.x);
    const uint32_t b = static_cast<uint32_t>(blockIdx.x);
    const uint32_t rank = ps->rank;
    const uint32_t world = ps->world;
    const uint64_t max_elems = ps->max_bytes / sizeof(T);
    const uint32_t pace = ps->pace;

    G_PTR(uint32_t) seq_p = reinterpret_cast<G_PTR(uint32_t)>(ps->seq_va);
    G_PTR(uint32_t) timeout_p = reinterpret_cast<G_PTR(uint32_t)>(ps->timeout_va);

    const uint32_t gid = b * nt + t;
    const uint32_t gstride = n_blocks * nt;
    constexpr uint32_t kVec = static_cast<uint32_t>(16u / sizeof(T));
    const uint32_t n_vec = n_elems / kVec;
    const bool preload_vec = (pace == 0u && kVec > 1u && world == 4u && n_vec <= gstride && gid < n_vec);
    uint4 pre_pack = make_uint4(0u, 0u, 0u, 0u);
    if (preload_vec) {
        pre_pack = p2p_pack_vec4<T>(load, gid);
    }

    if (t == 0u) {
        s_seq = __hip_atomic_load(seq_p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        s_abort = (__hip_atomic_load(timeout_p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) ? 1u : 0u;
    }
    __syncthreads();

    const uint32_t seq = s_seq;
    const uint32_t p = seq & 1u;
    out_parity = p;

    if (s_abort != 0u) {
        if (b == 0u && t == 0u) {
            __atomic_store_n(seq_p, seq, __ATOMIC_RELEASE);
            p2p_announce_fast(ps, rank, world, seq);
        }
        return true;
    }

    // 1. Staggered XOR-ring push of local payload into each peer's uncached staging slot for `rank`
    const uint64_t slot_off_elems = (static_cast<uint64_t>(p) * world + rank) * max_elems;
    const bool pow2_world = (world & (world - 1u)) == 0u;
    if (pace == 0u && kVec > 1u && world > 1u) {
        bool did_step_xor = false;
        if constexpr (LoadFn::kCanVec4) {
            if (load.canVec4() && n_vec >= 4096u) {
                const uint32_t v_align = 32u;
                const uint32_t vpb = (((n_vec + n_blocks - 1u) / n_blocks) + (v_align - 1u)) & ~(v_align - 1u);
                const uint32_t vA = (b * vpb < n_vec) ? (b * vpb) : n_vec;
                const uint32_t vB = (vA + vpb < n_vec) ? (vA + vpb) : n_vec;
                if (vA < vB) {
                    for (uint32_t k = 1u; k < world; ++k) {
                        const uint32_t j = pow2_world
                            ? (rank ^ k)
                            : ((rank + k < world) ? (rank + k) : (rank + k - world));
                        G_PTR(v4u32) d4 = reinterpret_cast<G_PTR(v4u32)>(
                            reinterpret_cast<G_PTR(T)>(ps->peer_stage_va[j]) + slot_off_elems);
                        for (uint32_t vi = vA + t; vi < vB; vi += nt) {
                            const uint4 v = load.loadVec4(vi);
                            __builtin_nontemporal_store(v4u32{v.x, v.y, v.z, v.w}, d4 + vi);
                        }
                    }
                }
                did_step_xor = true;
            }
        }
        if (!did_step_xor) {
            if (world == 4u) {
                G_PTR(v4u32) d1 = reinterpret_cast<G_PTR(v4u32)>(reinterpret_cast<G_PTR(T)>(ps->peer_stage_va[rank ^ 1u]) + slot_off_elems);
                G_PTR(v4u32) d2 = reinterpret_cast<G_PTR(v4u32)>(reinterpret_cast<G_PTR(T)>(ps->peer_stage_va[rank ^ 2u]) + slot_off_elems);
                G_PTR(v4u32) d3 = reinterpret_cast<G_PTR(v4u32)>(reinterpret_cast<G_PTR(T)>(ps->peer_stage_va[rank ^ 3u]) + slot_off_elems);
                if (n_vec <= gstride) {
                    if (gid < n_vec) {
                        const v4u32 vv{pre_pack.x, pre_pack.y, pre_pack.z, pre_pack.w};
                        __builtin_nontemporal_store(vv, d1 + gid);
                        __builtin_nontemporal_store(vv, d2 + gid);
                        __builtin_nontemporal_store(vv, d3 + gid);
                    }
                } else {
                    for (uint32_t vi = gid; vi < n_vec; vi += gstride) {
                        const uint4 pack = p2p_pack_vec4<T>(load, vi);
                        const v4u32 vv{pack.x, pack.y, pack.z, pack.w};
                        __builtin_nontemporal_store(vv, d1 + vi);
                        __builtin_nontemporal_store(vv, d2 + vi);
                        __builtin_nontemporal_store(vv, d3 + vi);
                    }
                }
            } else {
                for (uint32_t vi = gid; vi < n_vec; vi += gstride) {
                    const uint4 pack = p2p_pack_vec4<T>(load, vi);
                    for (uint32_t k = 1u; k < world; ++k) {
                        const uint32_t j = pow2_world
                            ? (rank ^ k)
                            : ((rank + k < world) ? (rank + k) : (rank + k - world));
                        G_PTR(uint4) d4 = reinterpret_cast<G_PTR(uint4)>(
                            reinterpret_cast<G_PTR(T)>(ps->peer_stage_va[j]) + slot_off_elems);
                        d4[vi] = pack;
                    }
                }
            }
        }
        if (n_vec * kVec < n_elems) {
            for (uint32_t i = n_vec * kVec + gid; i < n_elems; i += gstride) {
                const T val = load(i);
                for (uint32_t k = 1u; k < world; ++k) {
                    const uint32_t j = pow2_world
                        ? (rank ^ k)
                        : ((rank + k < world) ? (rank + k) : (rank + k - world));
                    G_PTR(T) dst = reinterpret_cast<G_PTR(T)>(ps->peer_stage_va[j]) + slot_off_elems;
                    dst[i] = val;
                }
            }
        }
    } else {
        for (uint32_t k = 1u; k < world; ++k) {
            const uint32_t j = pow2_world
                ? (rank ^ k)
                : ((rank + k < world) ? (rank + k) : (rank + k - world));
            G_PTR(T) dst = reinterpret_cast<G_PTR(T)>(ps->peer_stage_va[j]) + slot_off_elems;
            for (uint32_t i = gid; i < n_elems; i += gstride) {
                dst[i] = load(i);
                for (uint32_t q = 0u; q < pace; ++q) {
                    __builtin_amdgcn_s_sleep(1);
                }
            }
        }
    }
    // Flush vector global P2P stores on ALL waves before thread 0 increments arrive counter.
    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();

    return p2p_barrier_sync(ps, seq, p, n_blocks, false);
}

template <typename T>
struct DirectLoad {
    G_CPTR(T) ptr;
    static constexpr bool kCanVec4 = true;
    __device__ __forceinline__ T operator()(uint32_t i) const { return ptr[i]; }
    __device__ __forceinline__ bool canVec4() const {
        return (reinterpret_cast<uint64_t>(ptr) & 15ull) == 0ull;
    }
    __device__ __forceinline__ uint4 loadVec4(uint32_t vi) const {
        return reinterpret_cast<G_CPTR(uint4)>(ptr)[vi];
    }
};

template <typename T, int W>
__device__ __forceinline__ void p2p_sum_vec(
    G_CPTR(T) in_p,
    G_PTR(T) out_p,
    G_CPTR(T) mine_base,
    uint32_t rank,
    uint64_t max_elems,
    uint32_t n_vec,
    uint32_t gid,
    uint32_t gstride) {
    constexpr uint32_t kVec = static_cast<uint32_t>(16u / sizeof(T));
    G_CPTR(uint4) in4 = reinterpret_cast<G_CPTR(uint4)>(in_p);
    G_PTR(uint4) out4 = reinterpret_cast<G_PTR(uint4)>(out_p);

    G_CPTR(uint4) srcs[W];
    #pragma unroll
    for (int j = 0; j < W; ++j) {
        srcs[j] = (static_cast<uint32_t>(j) == rank)
            ? in4
            : reinterpret_cast<G_CPTR(uint4)>(mine_base + static_cast<uint64_t>(j) * max_elems);
    }
    for (uint32_t vi = gid; vi < n_vec; vi += gstride) {
        uint4 x[W];
        #pragma unroll
        for (int j = 0; j < W; ++j) {
            x[j] = srcs[j][vi];
        }
        float acc[kVec];
        #pragma unroll
        for (uint32_t q = 0u; q < kVec; ++q) acc[q] = 0.0f;
        #pragma unroll
        for (int j = 0; j < W; ++j) {
            const T* ep = reinterpret_cast<const T*>(&x[j]);
            #pragma unroll
            for (uint32_t q = 0u; q < kVec; ++q) {
                if constexpr (sizeof(T) == 2u) {
                    acc[q] += hix2_h_bits2f(ep[q]);
                } else {
                    acc[q] += ep[q];
                }
            }
        }
        uint4 res;
        T* rp = reinterpret_cast<T*>(&res);
        #pragma unroll
        for (uint32_t q = 0u; q < kVec; ++q) {
            if constexpr (sizeof(T) == 2u) {
                rp[q] = hix2_f2h_bits(acc[q]);
            } else {
                rp[q] = acc[q];
            }
        }
        out4[vi] = res;
    }
}

template <typename T, int W>
__device__ __forceinline__ void p2p_rs_ag_phase2_vec(
    G_CPTR(T) in_p,
    G_PTR(T) out_p,
    G_CPTR(T) mine_p1,
    G_CPTR(Hix2P2pState) ps,
    uint64_t p2_slot_off,
    uint32_t my_start,
    uint32_t my_vec,
    uint64_t max_elems,
    uint32_t rank,
    uint32_t gid,
    uint32_t gstride) {
    constexpr uint32_t kVec = static_cast<uint32_t>(16u / sizeof(T));
    G_CPTR(uint4) in4 = reinterpret_cast<G_CPTR(uint4)>(in_p + my_start);
    G_PTR(uint4) out4 = reinterpret_cast<G_PTR(uint4)>(out_p + my_start);
    for (uint32_t vi = gid; vi < my_vec; vi += gstride) {
        uint4 x[W];
        #pragma unroll
        for (int j = 0; j < W; ++j) {
            G_CPTR(uint4) src4 = (static_cast<uint32_t>(j) == rank)
                ? in4
                : reinterpret_cast<G_CPTR(uint4)>(mine_p1 + static_cast<uint64_t>(j) * max_elems);
            x[j] = src4[vi];
        }
        float acc[kVec];
        #pragma unroll
        for (uint32_t q = 0u; q < kVec; ++q) acc[q] = 0.0f;
        #pragma unroll
        for (int j = 0; j < W; ++j) {
            const T* ep = reinterpret_cast<const T*>(&x[j]);
            #pragma unroll
            for (uint32_t q = 0u; q < kVec; ++q) {
                if constexpr (sizeof(T) == 2u) {
                    acc[q] += hix2_h_bits2f(ep[q]);
                } else {
                    acc[q] += ep[q];
                }
            }
        }
        uint4 res;
        T* rp = reinterpret_cast<T*>(&res);
        #pragma unroll
        for (uint32_t q = 0u; q < kVec; ++q) {
            if constexpr (sizeof(T) == 2u) {
                rp[q] = hix2_f2h_bits(acc[q]);
            } else {
                rp[q] = acc[q];
            }
        }
        out4[vi] = res;
        #pragma unroll
        for (int k = 1; k < W; ++k) {
            const uint32_t j = (rank + static_cast<uint32_t>(k) < static_cast<uint32_t>(W))
                ? (rank + static_cast<uint32_t>(k))
                : (rank + static_cast<uint32_t>(k) - static_cast<uint32_t>(W));
            G_PTR(uint4) dst4 = reinterpret_cast<G_PTR(uint4)>(
                reinterpret_cast<G_PTR(T)>(ps->peer_stage_va[j]) + p2_slot_off);
            dst4[vi] = res;
        }
    }
}

template <typename T>
__device__ __forceinline__ void p2p_allreduce_rs_ag_impl(Hix2P2pAllReduceArgs args) {
    __shared__ uint32_t s_seq;
    __shared__ uint32_t s_abort;

    G_CPTR(Hix2P2pState) ps = reinterpret_cast<G_CPTR(Hix2P2pState)>(args.p2p_state_va);
    G_CPTR(T) in_p = reinterpret_cast<G_CPTR(T)>(args.in_va);
    G_PTR(T) out_p = reinterpret_cast<G_PTR(T)>(args.out_va);
    const uint32_t n = args.n_elems;
    const uint32_t n_blocks = args.n_blocks;
    const uint32_t t = static_cast<uint32_t>(threadIdx.x);
    const uint32_t b = static_cast<uint32_t>(blockIdx.x);
    const uint32_t gid = b * kP2pThreads + t;
    const uint32_t gstride = n_blocks * kP2pThreads;
    const uint32_t rank = ps->rank;
    const uint32_t world = ps->world;
    const uint64_t max_elems = ps->max_bytes / sizeof(T);

    G_PTR(uint32_t) seq_p = reinterpret_cast<G_PTR(uint32_t)>(ps->seq_va);
    G_PTR(uint32_t) timeout_p = reinterpret_cast<G_PTR(uint32_t)>(ps->timeout_va);

    if (t == 0u) {
        s_seq = __atomic_load_n(seq_p, __ATOMIC_ACQUIRE) + 1u;
        s_abort = (__atomic_load_n(timeout_p, __ATOMIC_RELAXED) != 0u) ? 1u : 0u;
    }
    __syncthreads();

    const uint32_t seq1 = s_seq;
    const uint32_t p1 = seq1 & 1u;
    if (s_abort != 0u) {
        if (b == 0u && t == 0u) {
            __atomic_store_n(seq_p, seq1, __ATOMIC_RELEASE);
            p2p_announce_fast(ps, rank, world, seq1);
        }
        for (uint32_t i = gid; i < n; i += gstride) out_p[i] = in_p[i];
        return;
    }

    constexpr uint32_t kVec = static_cast<uint32_t>(16u / sizeof(T));
    const uint32_t n_vec_ceil = (n + kVec - 1u) / kVec;
    const uint32_t chunk_vecs = (n_vec_ceil + world - 1u) / world;
    const uint32_t chunk_elems = chunk_vecs * kVec;
    const bool aligned_io = ((args.in_va | args.out_va) & 15ull) == 0ull;

    // Phase 1: Reduce-Scatter push — each rank pushes only peer j's slice (1/(world) of payload).
    const uint64_t p1_slot_off = (static_cast<uint64_t>(p1) * world + rank) * max_elems;
    for (uint32_t k = 1u; k < world; ++k) {
        const uint32_t j = (rank + k < world) ? (rank + k) : (rank + k - world);
        const uint32_t j_start = (j * chunk_elems < n) ? (j * chunk_elems) : n;
        const uint32_t j_end = ((j + 1u) * chunk_elems < n) ? ((j + 1u) * chunk_elems) : n;
        const uint32_t j_len = j_end - j_start;
        G_PTR(T) dst = reinterpret_cast<G_PTR(T)>(ps->peer_stage_va[j]) + p1_slot_off;
        uint32_t done = 0u;
        if (aligned_io && j_len >= kVec) {
            const uint32_t j_vec = j_len / kVec;
            G_CPTR(uint4) src4 = reinterpret_cast<G_CPTR(uint4)>(in_p + j_start);
            G_PTR(uint4) dst4 = reinterpret_cast<G_PTR(uint4)>(dst);
            for (uint32_t vi = gid; vi < j_vec; vi += gstride) {
                dst4[vi] = src4[vi];
            }
            done = j_vec * kVec;
        }
        for (uint32_t i = done + gid; i < j_len; i += gstride) {
            dst[i] = in_p[j_start + i];
        }
    }
    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();

    if (p2p_barrier_sync(ps, seq1, p1, n_blocks, true)) {
        for (uint32_t i = gid; i < n; i += gstride) out_p[i] = in_p[i];
        return;
    }

    // Phase 2: Reduce own slice from phase-1 peer staging and write simultaneously to
    // final out_p[my_start..] AND peers' phase-2 staging slots (p2 = 1 - p1).
    const uint32_t seq2 = seq1 + 1u;
    const uint32_t p2 = seq2 & 1u;
    const uint32_t my_start = (rank * chunk_elems < n) ? (rank * chunk_elems) : n;
    const uint32_t my_end = ((rank + 1u) * chunk_elems < n) ? ((rank + 1u) * chunk_elems) : n;
    const uint32_t my_len = my_end - my_start;
    G_CPTR(T) mine_p1 = reinterpret_cast<G_CPTR(T)>(ps->peer_stage_va[rank]) +
                         (static_cast<uint64_t>(p1) * world) * max_elems;
    const uint64_t p2_slot_off = (static_cast<uint64_t>(p2) * world + rank) * max_elems;

    uint32_t my_done = 0u;
    if (aligned_io && my_len >= kVec) {
        const uint32_t my_vec = my_len / kVec;
        if (world == 2u) {
            p2p_rs_ag_phase2_vec<T, 2>(in_p, out_p, mine_p1, ps, p2_slot_off, my_start, my_vec, max_elems, rank, gid, gstride);
        } else if (world == 4u) {
            p2p_rs_ag_phase2_vec<T, 4>(in_p, out_p, mine_p1, ps, p2_slot_off, my_start, my_vec, max_elems, rank, gid, gstride);
        } else if (world == 8u) {
            p2p_rs_ag_phase2_vec<T, 8>(in_p, out_p, mine_p1, ps, p2_slot_off, my_start, my_vec, max_elems, rank, gid, gstride);
        } else {
            G_CPTR(uint4) in4 = reinterpret_cast<G_CPTR(uint4)>(in_p + my_start);
            G_PTR(uint4) out4 = reinterpret_cast<G_PTR(uint4)>(out_p + my_start);
            for (uint32_t vi = gid; vi < my_vec; vi += gstride) {
                float acc[kVec];
                #pragma unroll
                for (uint32_t q = 0u; q < kVec; ++q) acc[q] = 0.0f;
                for (uint32_t j = 0u; j < world; ++j) {
                    G_CPTR(uint4) src4 = (j == rank)
                        ? in4
                        : reinterpret_cast<G_CPTR(uint4)>(mine_p1 + static_cast<uint64_t>(j) * max_elems);
                    const uint4 xj = src4[vi];
                    const T* ep = reinterpret_cast<const T*>(&xj);
                    #pragma unroll
                    for (uint32_t q = 0u; q < kVec; ++q) {
                        if constexpr (sizeof(T) == 2u) {
                            acc[q] += hix2_h_bits2f(ep[q]);
                        } else {
                            acc[q] += ep[q];
                        }
                    }
                }
                uint4 res;
                T* rp = reinterpret_cast<T*>(&res);
                #pragma unroll
                for (uint32_t q = 0u; q < kVec; ++q) {
                    if constexpr (sizeof(T) == 2u) {
                        rp[q] = hix2_f2h_bits(acc[q]);
                    } else {
                        rp[q] = acc[q];
                    }
                }
                out4[vi] = res;
                for (uint32_t k = 1u; k < world; ++k) {
                    const uint32_t j = (rank + k < world) ? (rank + k) : (rank + k - world);
                    G_PTR(uint4) dst4 = reinterpret_cast<G_PTR(uint4)>(
                        reinterpret_cast<G_PTR(T)>(ps->peer_stage_va[j]) + p2_slot_off);
                    dst4[vi] = res;
                }
            }
        }
        my_done = my_vec * kVec;
    }
    for (uint32_t i = my_done + gid; i < my_len; i += gstride) {
        float sum = 0.0f;
        for (uint32_t j = 0u; j < world; ++j) {
            const T val = (j == rank)
                ? in_p[my_start + i]
                : mine_p1[static_cast<uint64_t>(j) * max_elems + i];
            if constexpr (sizeof(T) == 2u) {
                sum += hix2_h_bits2f(val);
            } else {
                sum += val;
            }
        }
        T res_val;
        if constexpr (sizeof(T) == 2u) {
            res_val = hix2_f2h_bits(sum);
        } else {
            res_val = sum;
        }
        out_p[my_start + i] = res_val;
        for (uint32_t k = 1u; k < world; ++k) {
            const uint32_t j = (rank + k < world) ? (rank + k) : (rank + k - world);
            G_PTR(T) dst = reinterpret_cast<G_PTR(T)>(ps->peer_stage_va[j]) + p2_slot_off;
            dst[i] = res_val;
        }
    }
    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();

    if (p2p_barrier_sync(ps, seq2, p2, n_blocks, false)) {
        for (uint32_t i = gid; i < n; i += gstride) out_p[i] = in_p[i];
        return;
    }

    // Phase 3: Local All-Gather — copy reduced remote slices from local phase-2 stage to out_p.
    G_CPTR(T) mine_p2 = reinterpret_cast<G_CPTR(T)>(ps->peer_stage_va[rank]) +
                         (static_cast<uint64_t>(p2) * world) * max_elems;
    for (uint32_t k = 1u; k < world; ++k) {
        const uint32_t j = (rank + k < world) ? (rank + k) : (rank + k - world);
        const uint32_t j_start = (j * chunk_elems < n) ? (j * chunk_elems) : n;
        const uint32_t j_end = ((j + 1u) * chunk_elems < n) ? ((j + 1u) * chunk_elems) : n;
        const uint32_t j_len = j_end - j_start;
        G_CPTR(T) src = mine_p2 + static_cast<uint64_t>(j) * max_elems;
        uint32_t done = 0u;
        if (((args.out_va & 15ull) == 0ull) && j_len >= kVec) {
            const uint32_t j_vec = j_len / kVec;
            G_CPTR(uint4) src4 = reinterpret_cast<G_CPTR(uint4)>(src);
            G_PTR(uint4) dst4 = reinterpret_cast<G_PTR(uint4)>(out_p + j_start);
            for (uint32_t vi = gid; vi < j_vec; vi += gstride) {
                dst4[vi] = src4[vi];
            }
            done = j_vec * kVec;
        }
        for (uint32_t i = done + gid; i < j_len; i += gstride) {
            out_p[j_start + i] = src[i];
        }
    }
}

template <typename T>
__device__ __forceinline__ void p2p_allreduce_impl(Hix2P2pAllReduceArgs args) {
    G_CPTR(Hix2P2pState) ps = reinterpret_cast<G_CPTR(Hix2P2pState)>(args.p2p_state_va);
    const uint32_t n = args.n_elems;
    const uint32_t world = ps->world;
    if (world > 2u && n >= 32768u && ps->pace == 0u) {
        p2p_allreduce_rs_ag_impl<T>(args);
        return;
    }

    G_CPTR(T) in_p = reinterpret_cast<G_CPTR(T)>(args.in_va);
    G_PTR(T) out_p = reinterpret_cast<G_PTR(T)>(args.out_va);
    const uint32_t n_blocks = args.n_blocks;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
    const uint32_t gid = bid * kP2pThreads + tid;
    const uint32_t gstride = n_blocks * kP2pThreads;
    const uint32_t rank = ps->rank;
    const uint64_t max_elems = ps->max_bytes / sizeof(T);

    uint32_t p = 0u;
    if (p2p_exchange_barrier<T>(ps, DirectLoad<T>{in_p}, n, n_blocks, p)) {
        for (uint32_t i = gid; i < n; i += gstride) out_p[i] = in_p[i];
        return;
    }

    G_CPTR(T) mine = reinterpret_cast<G_CPTR(T)>(ps->peer_stage_va[rank]) +
                      (static_cast<uint64_t>(p) * world) * max_elems;
    constexpr uint32_t kVec = static_cast<uint32_t>(16u / sizeof(T));
    uint32_t done = 0u;
    if ((((args.in_va | args.out_va) & 15ull) == 0ull) && n >= kVec) {
        const uint32_t n_vec = n / kVec;
        if (world == 2u) {
            p2p_sum_vec<T, 2>(in_p, out_p, mine, rank, max_elems, n_vec, gid, gstride);
            done = n_vec * kVec;
        } else if (world == 4u) {
            p2p_sum_vec<T, 4>(in_p, out_p, mine, rank, max_elems, n_vec, gid, gstride);
            done = n_vec * kVec;
        } else if (world == 8u) {
            p2p_sum_vec<T, 8>(in_p, out_p, mine, rank, max_elems, n_vec, gid, gstride);
            done = n_vec * kVec;
        }
    }
    if (done < n) {
        for (uint32_t i = done + gid; i < n; i += gstride) {
            float sum = 0.0f;
            for (uint32_t j = 0u; j < world; ++j) {
                const T val = (j == rank) ? in_p[i] : mine[static_cast<uint64_t>(j) * max_elems + i];
                if constexpr (sizeof(T) == 2u) {
                    sum += hix2_h_bits2f(val);
                } else {
                    sum += val;
                }
            }
            if constexpr (sizeof(T) == 2u) {
                out_p[i] = hix2_f2h_bits(sum);
            } else {
                out_p[i] = sum;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Three-Tier INT6 (ti8) Compressed 2-Phase RS+AG P2P AllReduce (FP16)
// ---------------------------------------------------------------------------
// Wire layout per shard slot (sg = max groups per shard, 256 elems/group, 6.1875 bpe):
//   codes: uint32_t[48 * sg] at 0                  (192 * sg B, 16B-aligned, 6b/elem)
//   rec:   uint32_t[sg]      at 192 * sg           (  4 * sg B, 16B-aligned)
//   scale: uint16_t[sg]      at 196 * sg           (  2 * sg B, 16B-aligned per 8-group pkt)
//   tail:  uint16_t[<=255]   at n_pkts_max * 1584  (exact FP16 tail if n % 256 != 0)
// Total slot bytes <= 198 * sg + 2094 << n * 2 <= ps->max_bytes (zero ABI/alloc changes).

static constexpr uint32_t kTi8Group = 256u;
static constexpr uint32_t kTi8Epl = 8u;
static constexpr uint32_t kTi8Lpg = 32u;
static constexpr float kTi8Rlim = 253.0f;
static constexpr float kTi8FloorInv = 1.0f / 48.0f;
static constexpr float kTi8FltMax = 3.402823466e+38F;

__device__ __forceinline__ void ti8_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ void ti8_load8_f16(G_CPTR(uint16_t) p, float (&out)[kTi8Epl]) {
    const uint4 raw = *reinterpret_cast<G_CPTR(uint4)>(p);
    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        hix2_unpack_h2_word(w[j], out[2 * j], out[2 * j + 1]);
    }
}

__device__ __forceinline__ void ti8_store8_f16(G_PTR(uint16_t) p, const float (&v)[kTi8Epl]) {
    const uint4 out4 = make_uint4(
        hix2_pack_h2_bits(v[0], v[1]),
        hix2_pack_h2_bits(v[2], v[3]),
        hix2_pack_h2_bits(v[4], v[5]),
        hix2_pack_h2_bits(v[6], v[7]));
    *reinterpret_cast<G_PTR(uint4)>(p) = out4;
}

__device__ __forceinline__ void ti8_wht256(float (&v)[kTi8Epl], uint32_t lig) {
    #pragma unroll
    for (int h = 1; h < static_cast<int>(kTi8Epl); h <<= 1) {
        #pragma unroll
        for (int i = 0; i < static_cast<int>(kTi8Epl); ++i) {
            if ((i & h) == 0) {
                const float x = v[i];
                const float y = v[i ^ h];
                v[i] = x + y;
                v[i ^ h] = x - y;
            }
        }
    }
    const bool lo1 = (lig & 1u) == 0u;
    #pragma unroll
    for (int i = 0; i < static_cast<int>(kTi8Epl); ++i) {
        const float o = hix2_shfl_xor_f32<1>(v[i]);
        v[i] = lo1 ? (v[i] + o) : (o - v[i]);
    }
    const bool lo2 = (lig & 2u) == 0u;
    #pragma unroll
    for (int i = 0; i < static_cast<int>(kTi8Epl); ++i) {
        const float o = hix2_shfl_xor_f32<2>(v[i]);
        v[i] = lo2 ? (v[i] + o) : (o - v[i]);
    }
    const bool lo4 = (lig & 4u) == 0u;
    #pragma unroll
    for (int i = 0; i < static_cast<int>(kTi8Epl); ++i) {
        const float o = hix2_shfl_xor_f32<4>(v[i]);
        v[i] = lo4 ? (v[i] + o) : (o - v[i]);
    }
    const bool lo8 = (lig & 8u) == 0u;
    #pragma unroll
    for (int i = 0; i < static_cast<int>(kTi8Epl); ++i) {
        const float o = hix2_shfl_xor_f32<8>(v[i]);
        v[i] = lo8 ? (v[i] + o) : (o - v[i]);
    }
    const bool lo16 = (lig & 16u) == 0u;
    #pragma unroll
    for (int i = 0; i < static_cast<int>(kTi8Epl); ++i) {
        const float o = hix2_shfl_xor_f32<16>(v[i]);
        v[i] = lo16 ? (v[i] + o) : (o - v[i]);
    }
    constexpr float kNrm = 0.0625f; // 1 / sqrt(256)
    #pragma unroll
    for (int i = 0; i < static_cast<int>(kTi8Epl); ++i) {
        v[i] *= kNrm;
    }
}

template <int Mask>
__device__ __forceinline__ void ti8_merge_stats(
    float& m1,
    float& m2,
    float& sumsq,
    int& gidx,
    float& mval) {
    const float om1 = hix2_shfl_xor_f32<Mask>(m1);
    const float om2 = hix2_shfl_xor_f32<Mask>(m2);
    const float osq = hix2_shfl_xor_f32<Mask>(sumsq);
    const int ogidx = hix2_shfl_xor_i32<Mask>(gidx);
    const float omval = hix2_shfl_xor_f32<Mask>(mval);
    m2 = fmaxf(fminf(m1, om1), fmaxf(m2, om2));
    if (om1 > m1) {
        m1 = om1;
        gidx = ogidx;
        mval = omval;
    }
    sumsq += osq;
}

__device__ __forceinline__ void ti8_encode_group_v_f16(
    float (&v)[kTi8Epl],
    uint32_t lig,
    uint32_t& out_lo24,
    uint32_t& out_hi24,
    uint32_t& rec,
    uint16_t& scale_bits) {
    float m1 = -1.0f;
    float sumsq = 0.0f;
    #pragma unroll
    for (int i = 0; i < static_cast<int>(kTi8Epl); ++i) {
        const float a = fabsf(v[i]);
        sumsq += v[i] * v[i];
        if (a > m1) m1 = a;
    }
    m1 = fmaxf(m1, hix2_shfl_xor_f32<1>(m1));
    m1 = fmaxf(m1, hix2_shfl_xor_f32<2>(m1));
    m1 = fmaxf(m1, hix2_shfl_xor_f32<4>(m1));
    m1 = fmaxf(m1, hix2_shfl_xor_f32<8>(m1));
    m1 = fmaxf(m1, hix2_shfl_xor_f32<16>(m1));
    sumsq += hix2_shfl_xor_f32<1>(sumsq);
    sumsq += hix2_shfl_xor_f32<2>(sumsq);
    sumsq += hix2_shfl_xor_f32<4>(sumsq);
    sumsq += hix2_shfl_xor_f32<8>(sumsq);
    sumsq += hix2_shfl_xor_f32<16>(sumsq);

    const float rms_rest = sqrtf(fmaxf(0.0f, sumsq - m1 * m1) * (1.0f / 255.0f));
    const float delta = rms_rest * kTi8FloorInv;
    float mn = kTi8FltMax;
    #pragma unroll
    for (int i = 0; i < static_cast<int>(kTi8Epl); ++i) {
        const float a = fabsf(v[i]);
        if (a >= delta && a > 0.0f && a < mn) mn = a;
    }
    mn = fminf(mn, hix2_shfl_xor_f32<1>(mn));
    mn = fminf(mn, hix2_shfl_xor_f32<2>(mn));
    mn = fminf(mn, hix2_shfl_xor_f32<4>(mn));
    mn = fminf(mn, hix2_shfl_xor_f32<8>(mn));
    mn = fminf(mn, hix2_shfl_xor_f32<16>(mn));

    float amax;
    const float tlim = (mn < (kTi8FltMax / kTi8Rlim)) ? (kTi8Rlim * mn) : kTi8FltMax;
    const bool fast_finite = isfinite(m1) && isfinite(sumsq);
    if (isfinite(m1) && m1 <= tlim) {
        amax = m1;
        rec = 0u;
    } else {
        float m1_o = -1.0f;
        float m2 = 0.0f;
        float sumsq_o = 0.0f;
        int li = 0;
        float mval = 0.0f;
        #pragma unroll
        for (int i = 0; i < static_cast<int>(kTi8Epl); ++i) {
            const float a = fabsf(v[i]);
            sumsq_o += v[i] * v[i];
            if (a > m1_o) {
                m2 = m1_o;
                m1_o = a;
                li = i;
                mval = v[i];
            } else if (a > m2) {
                m2 = a;
            }
        }
        int gidx = static_cast<int>(lig * kTi8Epl) + li;
        ti8_merge_stats<1>(m1_o, m2, sumsq_o, gidx, mval);
        ti8_merge_stats<2>(m1_o, m2, sumsq_o, gidx, mval);
        ti8_merge_stats<4>(m1_o, m2, sumsq_o, gidx, mval);
        ti8_merge_stats<8>(m1_o, m2, sumsq_o, gidx, mval);
        ti8_merge_stats<16>(m1_o, m2, sumsq_o, gidx, mval);

        if (isfinite(m2) && (m2 <= tlim || !isfinite(m1_o))) {
            amax = m2;
            rec = 1u |
                  (static_cast<uint32_t>(gidx) << 4) |
                  (static_cast<uint32_t>(hix2_f2h_bits(mval)) << 16);
        } else if (isfinite(m1_o)) {
            ti8_wht256(v, lig);
            float a = 0.0f;
            #pragma unroll
            for (int i = 0; i < static_cast<int>(kTi8Epl); ++i) {
                a = fmaxf(a, fabsf(v[i]));
            }
            a = fmaxf(a, hix2_shfl_xor_f32<1>(a));
            a = fmaxf(a, hix2_shfl_xor_f32<2>(a));
            a = fmaxf(a, hix2_shfl_xor_f32<4>(a));
            a = fmaxf(a, hix2_shfl_xor_f32<8>(a));
            a = fmaxf(a, hix2_shfl_xor_f32<16>(a));
            amax = a;
            rec = 2u;
        } else {
            amax = 65504.0f * 31.0f;
            rec = 0u;
        }
    }

    scale_bits = hix2_f2h_bits(amax * (1.0f / 31.0f));
    float s = hix2_h_bits2f(scale_bits);
    if (!(s > 0.0f)) {
        s = 1.0f;
        scale_bits = 0x3C00u;
    } else if (!isfinite(s)) {
        s = 65504.0f;
        scale_bits = 0x7BFFu;
    }

    const float inv = 1.0f / s;
    uint32_t lo24 = 0u;
    uint32_t hi24 = 0u;
    if (fast_finite) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int qi = static_cast<int>(rintf(v[i] * inv));
            qi = (qi < -31) ? -31 : ((qi > 31) ? 31 : qi);
            lo24 |= static_cast<uint32_t>(qi + 31) << (i * 6);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int qi = static_cast<int>(rintf(v[4 + i] * inv));
            qi = (qi < -31) ? -31 : ((qi > 31) ? 31 : qi);
            hi24 |= static_cast<uint32_t>(qi + 31) << (i * 6);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < static_cast<int>(kTi8Epl); ++i) {
            const float sv = isfinite(v[i])
                ? (v[i] * inv)
                : (v[i] > 0.0f ? 31.0f : (v[i] < 0.0f ? -31.0f : 0.0f));
            int qi = static_cast<int>(rintf(sv));
            qi = (qi < -31) ? -31 : ((qi > 31) ? 31 : qi);
            const uint32_t qb = static_cast<uint32_t>(qi + 31) << ((i & 3) * 6);
            if (i < 4) lo24 |= qb;
            else hi24 |= qb;
        }
    }
    out_lo24 = lo24;
    out_hi24 = hi24;
}

__device__ __forceinline__ void ti8_decode_group_f16(
    uint32_t lo24,
    uint32_t hi24,
    uint32_t rec,
    float s,
    uint32_t lig,
    float (&v)[kTi8Epl]) {
    const float bias = -31.0f * s;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t q = (lo24 >> (i * 6)) & 63u;
        v[i] = fmaf(static_cast<float>(q), s, bias);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t q = (hi24 >> (i * 6)) & 63u;
        v[4 + i] = fmaf(static_cast<float>(q), s, bias);
    }
    const uint32_t tag = rec & 3u;
    if (tag == 2u) {
        ti8_wht256(v, lig);
    } else if (tag == 1u) {
        const uint32_t oi = (rec >> 4) & 255u;
        if ((oi >> 3) == lig) {
            const int oi_e = static_cast<int>(oi & 7u);
            const float oval = hix2_h_bits2f(static_cast<uint16_t>(rec >> 16));
            #pragma unroll
            for (int i = 0; i < static_cast<int>(kTi8Epl); ++i) {
                if (i == oi_e) v[i] = oval;
            }
        }
    }
}

static constexpr uint32_t kTi8PktGroups = 8u;
static constexpr uint32_t kTi8PktCodesU32 = kTi8PktGroups * 48u;
static constexpr uint32_t kTi8PktBytes = kTi8PktGroups * 198u;
static constexpr uint32_t kTi8PktU4 = kTi8PktBytes >> 4;

union alignas(16) Ti8Pkt8 {
    struct {
        uint32_t codes[kTi8PktCodesU32];
        uint32_t rec[kTi8PktGroups];
        uint16_t sc[kTi8PktGroups];
    } s;
    uint4 u4[kTi8PktU4];
};

union alignas(16) Ti8Burst16 {
    Ti8Pkt8 pkts[2];
    uint4 u4[2u * kTi8PktU4];
};

union alignas(16) Ti8Burst32 {
    Ti8Pkt8 pkts[4];
    uint4 u4[4u * kTi8PktU4];
};

struct alignas(16) Ti8SharedUnion {
    union {
        struct {
            Ti8Burst16 out[2];
        } p1;
        struct {
            Ti8Pkt8 in[2][3];
            Ti8Burst16 out;
        } p2;
        struct {
            Ti8Burst32 in[2];
        } p3;
    } u;
};

static_assert(sizeof(Ti8Pkt8) == kTi8PktBytes, "Ti8Pkt8 size mismatch");
static_assert(sizeof(Ti8SharedUnion) <= 32768u, "Ti8SharedUnion exceeds 32KB LDS");

__device__ __forceinline__ void ti8_pack_write_lds(
    Ti8Pkt8& pkt,
    uint32_t t,
    uint32_t lo24,
    uint32_t hi24,
    uint32_t rec,
    uint16_t sc_bits,
    bool valid) {
    const uint32_t o_lo24 = hix2_shfl_xor_u32<1>(lo24);
    const uint32_t o_hi24 = hix2_shfl_xor_u32<1>(hi24);
    if ((t & 1u) == 0u) {
        const uint32_t base = (t >> 1) * 3u;
        if (valid) {
            pkt.s.codes[base + 0u] = lo24 | (hi24 << 24);
            pkt.s.codes[base + 1u] = (hi24 >> 8) | (o_lo24 << 16);
            pkt.s.codes[base + 2u] = (o_lo24 >> 16) | (o_hi24 << 8);
        } else {
            pkt.s.codes[base + 0u] = 0u;
            pkt.s.codes[base + 1u] = 0u;
            pkt.s.codes[base + 2u] = 0u;
        }
    }
    if ((t & 31u) == 0u) {
        pkt.s.rec[t >> 5] = valid ? rec : 0u;
        pkt.s.sc[t >> 5] = valid ? sc_bits : 0u;
    }
}

__device__ __forceinline__ void ti8_unpack_from_lds(
    const Ti8Pkt8& pkt,
    uint32_t t,
    uint32_t& lo24,
    uint32_t& hi24) {
    const uint32_t base = (t >> 1) * 3u;
    if ((t & 1u) == 0u) {
        const uint32_t w0 = pkt.s.codes[base + 0u];
        const uint32_t w1 = pkt.s.codes[base + 1u];
        lo24 = w0 & 0xFFFFFFu;
        hi24 = (w0 >> 24) | ((w1 & 0xFFFFu) << 8);
    } else {
        const uint32_t w1 = pkt.s.codes[base + 1u];
        const uint32_t w2 = pkt.s.codes[base + 2u];
        lo24 = (w1 >> 16) | ((w2 & 0xFFu) << 16);
        hi24 = w2 >> 8;
    }
}

__device__ __forceinline__ void ti8_load_peers_to_regs(
    G_CPTR(uint8_t) mine_p1,
    uint64_t max_bytes,
    uint32_t rank,
    uint32_t total_u4,
    uint32_t pkt_idx,
    uint32_t t,
    uint4& r0,
    uint4& r1) {
    const uint64_t byte_off = static_cast<uint64_t>(pkt_idx) * kTi8PktBytes;
    if (t < total_u4) {
        const uint32_t pi0 = (t < kTi8PktU4) ? 0u : ((t < 2u * kTi8PktU4) ? 1u : 2u);
        const uint32_t u4_0 = t - pi0 * kTi8PktU4;
        const uint32_t pr0 = (pi0 < rank) ? pi0 : (pi0 + 1u);
        G_CPTR(uint4) p0 = reinterpret_cast<G_CPTR(uint4)>(mine_p1 + static_cast<uint64_t>(pr0) * max_bytes + byte_off);
        r0 = p0[u4_0];
    }
    const uint32_t t1 = t + kP2pThreads;
    if (t1 < total_u4) {
        const uint32_t pi1 = (t1 < kTi8PktU4) ? 0u : ((t1 < 2u * kTi8PktU4) ? 1u : 2u);
        const uint32_t u4_1 = t1 - pi1 * kTi8PktU4;
        const uint32_t pr1 = (pi1 < rank) ? pi1 : (pi1 + 1u);
        G_CPTR(uint4) p1_ptr = reinterpret_cast<G_CPTR(uint4)>(mine_p1 + static_cast<uint64_t>(pr1) * max_bytes + byte_off);
        r1 = p1_ptr[u4_1];
    }
}

#define TI8_STORE_REGS_TO_LDS(buf_idx, r0, r1)                                           \
    do {                                                                                  \
        if (t < total_u4) {                                                               \
            const uint32_t pi0 = (t < kTi8PktU4) ? 0u : ((t < 2u * kTi8PktU4) ? 1u : 2u); \
            const uint32_t u4_0 = t - pi0 * kTi8PktU4;                                    \
            s_ti8.u.p2.in[(buf_idx)][pi0].u4[u4_0] = (r0);                                \
        }                                                                                 \
        const uint32_t t1 = t + kP2pThreads;                                              \
        if (t1 < total_u4) {                                                              \
            const uint32_t pi1 = (t1 < kTi8PktU4) ? 0u : ((t1 < 2u * kTi8PktU4) ? 1u : 2u); \
            const uint32_t u4_1 = t1 - pi1 * kTi8PktU4;                                   \
            s_ti8.u.p2.in[(buf_idx)][pi1].u4[u4_1] = (r1);                                \
        }                                                                                 \
    } while (0)

__device__ __forceinline__ void p2p_allreduce_rs_ag_ti8_impl(Hix2P2pAllReduceArgs args) {
    __shared__ uint32_t s_seq;
    __shared__ uint32_t s_abort;
    __shared__ Ti8SharedUnion s_ti8;

    G_CPTR(Hix2P2pState) ps = reinterpret_cast<G_CPTR(Hix2P2pState)>(args.p2p_state_va);
    G_CPTR(uint16_t) in_p = reinterpret_cast<G_CPTR(uint16_t)>(args.in_va);
    G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
    const uint32_t n = args.n_elems;
    const uint32_t n_blocks = args.n_blocks;
    const uint32_t t = static_cast<uint32_t>(threadIdx.x);
    const uint32_t b = static_cast<uint32_t>(blockIdx.x);
    const uint32_t gid = b * kP2pThreads + t;
    const uint32_t gstride = n_blocks * kP2pThreads;
    const uint32_t rank = ps->rank;
    const uint32_t world = ps->world;
    const uint64_t max_bytes = ps->max_bytes;

    G_PTR(uint32_t) seq_p = reinterpret_cast<G_PTR(uint32_t)>(ps->seq_va);
    G_PTR(uint32_t) timeout_p = reinterpret_cast<G_PTR(uint32_t)>(ps->timeout_va);

    if (t == 0u) {
        s_seq = __hip_atomic_load(seq_p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        s_abort = (__hip_atomic_load(timeout_p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) ? 1u : 0u;
    }
    ti8_lds_barrier();

    const uint32_t seq1 = s_seq;
    const uint32_t p1 = seq1 & 1u;
    if (s_abort != 0u) {
        if (b == 0u && t == 0u) {
            __atomic_store_n(seq_p, seq1, __ATOMIC_RELEASE);
            p2p_announce_fast(ps, rank, world, seq1);
        }
        for (uint32_t i = gid; i < n; i += gstride) out_p[i] = in_p[i];
        return;
    }

    const uint32_t n_groups = n / kTi8Group;
    const uint32_t tail_elems = n - n_groups * kTi8Group;
    const uint32_t gbase = n_groups / world;
    const uint32_t grem = n_groups % world;
    const uint32_t sg = gbase + ((grem != 0u) ? 1u : 0u);
    auto g_off = [gbase, grem](uint32_t s) -> uint32_t {
        return s * gbase + ((s < grem) ? s : grem);
    };
    auto g_len = [gbase, grem](uint32_t s) -> uint32_t {
        return gbase + ((s < grem) ? 1u : 0u);
    };

    const uint32_t n_pkts_max = (sg + kTi8PktGroups - 1u) / kTi8PktGroups;
    const uint32_t tail_off = n_pkts_max * kTi8PktBytes;
    const uint32_t g_align = kTi8PktGroups;
    const uint32_t gpb = (((sg + n_blocks - 1u) / n_blocks) + (g_align - 1u)) & ~(g_align - 1u);
    const uint32_t gA = (b * gpb < sg) ? (b * gpb) : sg;
    const uint32_t gB = (gA + gpb < sg) ? (gA + gpb) : sg;
    const bool pow2_world = (world & (world - 1u)) == 0u;

    // Phase 1: Encode local contribution into contiguous 8-group packets (16 groups/burst) and push via NT stores.
    const uint64_t p1_slot_off = (static_cast<uint64_t>(p1) * world + rank) * max_bytes;
    uint32_t p1_buf = 0u;
    for (uint32_t step = 1u; step < world; ++step) {
        const uint32_t owner = pow2_world
            ? (rank ^ step)
            : ((rank + step < world) ? (rank + step) : (rank + step - world));
        const uint32_t owner_len = g_len(owner);
        const uint32_t gE = (gB < owner_len) ? gB : owner_len;
        if (gA < gE) {
            G_PTR(uint8_t) dst = reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[owner]) + p1_slot_off;
            G_CPTR(uint16_t) src = in_p + static_cast<uint64_t>(g_off(owner)) * kTi8Group;
            for (uint32_t g0 = gA; g0 < gE; g0 += 16u) {
                const uint32_t cnt = (gE - g0 < 16u) ? (gE - g0) : 16u;
                const uint32_t n_pkts = (cnt + 7u) >> 3;
                uint4 raw_p[2];
                #pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    if (sub < n_pkts) {
                        const uint32_t sub_cnt = (cnt - (sub << 3) < 8u) ? (cnt - (sub << 3)) : 8u;
                        if (t < sub_cnt * kTi8Lpg) {
                            const uint32_t k = (g0 + (sub << 3)) * kTi8Lpg + t;
                            raw_p[sub] = *reinterpret_cast<G_CPTR(uint4)>(src + static_cast<uint64_t>(k) * kTi8Epl);
                        }
                    }
                }
                #pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    if (sub < n_pkts) {
                        const uint32_t sub_cnt = (cnt - (sub << 3) < 8u) ? (cnt - (sub << 3)) : 8u;
                        const bool valid = (t < sub_cnt * kTi8Lpg);
                        uint32_t lo24 = 0u, hi24 = 0u, rec = 0u;
                        uint16_t sc_bits = 0u;
                        if (valid) {
                            float v[kTi8Epl];
                            const uint32_t w[4] = {raw_p[sub].x, raw_p[sub].y, raw_p[sub].z, raw_p[sub].w};
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) hix2_unpack_h2_word(w[j], v[2 * j], v[2 * j + 1]);
                            ti8_encode_group_v_f16(v, t & 31u, lo24, hi24, rec, sc_bits);
                        }
                        ti8_pack_write_lds(s_ti8.u.p1.out[p1_buf].pkts[sub], t, lo24, hi24, rec, sc_bits, valid);
                    }
                }
                ti8_lds_barrier();
                const uint32_t n_u4 = n_pkts * kTi8PktU4;
                const uint32_t pkt0 = g0 >> 3;
                G_PTR(v4u32) dst4 = reinterpret_cast<G_PTR(v4u32)>(dst + static_cast<uint64_t>(pkt0) * kTi8PktBytes);
                for (uint32_t idx = t; idx < n_u4; idx += kP2pThreads) {
                    const uint4 v = s_ti8.u.p1.out[p1_buf].u4[idx];
                    __builtin_nontemporal_store(v4u32{v.x, v.y, v.z, v.w}, dst4 + idx);
                }
                p1_buf ^= 1u;
            }
        }
    }
    if (tail_elems > 0u && b == 0u && rank != 0u && t < tail_elems) {
        G_PTR(uint16_t) tail_dst = reinterpret_cast<G_PTR(uint16_t)>(
            reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[0]) + p1_slot_off + tail_off);
        tail_dst[t] = in_p[static_cast<uint64_t>(n_groups) * kTi8Group + t];
    }

    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();

    if (p2p_barrier_sync(ps, seq1, p1, n_blocks, true)) {
        for (uint32_t i = gid; i < n; i += gstride) out_p[i] = in_p[i];
        return;
    }

    // Phase 2: Reduce own slice from phase-1 peer staging, re-encode, broadcast to peers, decode to my_out.
    const uint32_t seq2 = seq1 + 1u;
    const uint32_t p2 = seq2 & 1u;
    const uint32_t my_glen = g_len(rank);
    const uint32_t gM = (gB < my_glen) ? gB : my_glen;
    G_CPTR(uint16_t) my_in = in_p + static_cast<uint64_t>(g_off(rank)) * kTi8Group;
    G_PTR(uint16_t) my_out = out_p + static_cast<uint64_t>(g_off(rank)) * kTi8Group;
    G_CPTR(uint8_t) mine_p1 = reinterpret_cast<G_CPTR(uint8_t)>(ps->peer_stage_va[rank]) +
                              static_cast<uint64_t>(p1) * world * max_bytes;
    const uint64_t p2_slot_off = (static_cast<uint64_t>(p2) * world + rank) * max_bytes;

    if (gA < gM) {
        if (world == 3u || world == 4u) {
            const uint32_t n_peers = world - 1u;
            const uint32_t total_u4 = n_peers * kTi8PktU4;
            uint32_t ibuf = 0u;
            {
                uint4 r0 = make_uint4(0u, 0u, 0u, 0u);
                uint4 r1 = make_uint4(0u, 0u, 0u, 0u);
                ti8_load_peers_to_regs(mine_p1, max_bytes, rank, total_u4, gA >> 3, t, r0, r1);
                TI8_STORE_REGS_TO_LDS(0u, r0, r1);
            }
            ti8_lds_barrier();

            for (uint32_t g0 = gA; g0 < gM; g0 += 16u) {
                const uint32_t cnt = (gM - g0 < 16u) ? (gM - g0) : 16u;
                const uint32_t n_pkts = (cnt + 7u) >> 3;
                for (uint32_t sub = 0u; sub < n_pkts; ++sub) {
                    const uint32_t sub_g0 = g0 + (sub << 3);
                    const uint32_t sub_cnt = (cnt - (sub << 3) < 8u) ? (cnt - (sub << 3)) : 8u;
                    const uint32_t next_g0 = sub_g0 + 8u;
                    const bool has_next = (next_g0 < gM);
                    uint4 nx0 = make_uint4(0u, 0u, 0u, 0u);
                    uint4 nx1 = make_uint4(0u, 0u, 0u, 0u);
                    if (has_next) {
                        ti8_load_peers_to_regs(mine_p1, max_bytes, rank, total_u4, next_g0 >> 3, t, nx0, nx1);
                    }
                    const bool valid = (t < sub_cnt * kTi8Lpg);
                    uint4 my_raw = make_uint4(0u, 0u, 0u, 0u);
                    if (valid) {
                        const uint32_t k = sub_g0 * kTi8Lpg + t;
                        my_raw = *reinterpret_cast<G_CPTR(uint4)>(my_in + static_cast<uint64_t>(k) * kTi8Epl);
                    }
                    uint32_t lo24 = 0u, hi24 = 0u, rc2 = 0u;
                    uint16_t scl2_bits = 0u;
                    if (valid) {
                        const uint32_t lig = t & 31u;
                        const uint32_t g_loc = t >> 5;
                        float acc[kTi8Epl];
                        {
                            const uint32_t mw[4] = {my_raw.x, my_raw.y, my_raw.z, my_raw.w};
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) hix2_unpack_h2_word(mw[j], acc[2 * j], acc[2 * j + 1]);
                        }
                        #pragma unroll
                        for (uint32_t pi = 0u; pi < 3u; ++pi) {
                            if (pi < n_peers) {
                                uint32_t plo = 0u, phi = 0u;
                                ti8_unpack_from_lds(s_ti8.u.p2.in[ibuf][pi], t, plo, phi);
                                const uint32_t rc = s_ti8.u.p2.in[ibuf][pi].s.rec[g_loc];
                                const uint16_t sc = s_ti8.u.p2.in[ibuf][pi].s.sc[g_loc];
                                float v[kTi8Epl];
                                ti8_decode_group_f16(plo, phi, rc, hix2_h_bits2f(sc), lig, v);
                                #pragma unroll
                                for (int i = 0; i < static_cast<int>(kTi8Epl); ++i) acc[i] += v[i];
                            }
                        }
                        ti8_encode_group_v_f16(acc, lig, lo24, hi24, rc2, scl2_bits);
                    }
                    ti8_pack_write_lds(s_ti8.u.p2.out.pkts[sub], t, lo24, hi24, rc2, scl2_bits, valid);
                    if (has_next) {
                        TI8_STORE_REGS_TO_LDS(ibuf ^ 1u, nx0, nx1);
                        ibuf ^= 1u;
                    }
                    ti8_lds_barrier();
                }

                const uint32_t n_u4 = n_pkts * kTi8PktU4;
                const uint32_t pkt0 = g0 >> 3;
                const uint64_t byte_off = static_cast<uint64_t>(pkt0) * kTi8PktBytes;
                if (world == 4u) {
                    G_PTR(v4u32) d1 = reinterpret_cast<G_PTR(v4u32)>(reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[rank ^ 1u]) + p2_slot_off + byte_off);
                    G_PTR(v4u32) d2 = reinterpret_cast<G_PTR(v4u32)>(reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[rank ^ 2u]) + p2_slot_off + byte_off);
                    G_PTR(v4u32) d3 = reinterpret_cast<G_PTR(v4u32)>(reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[rank ^ 3u]) + p2_slot_off + byte_off);
                    for (uint32_t idx = t; idx < n_u4; idx += kP2pThreads) {
                        const uint4 v = s_ti8.u.p2.out.u4[idx];
                        const v4u32 vv{v.x, v.y, v.z, v.w};
                        __builtin_nontemporal_store(vv, d1 + idx);
                        __builtin_nontemporal_store(vv, d2 + idx);
                        __builtin_nontemporal_store(vv, d3 + idx);
                    }
                } else {
                    for (uint32_t step = 1u; step < world; ++step) {
                        const uint32_t dst_rank = (rank + step < world) ? (rank + step) : (rank + step - world);
                        G_PTR(v4u32) d4 = reinterpret_cast<G_PTR(v4u32)>(reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[dst_rank]) + p2_slot_off + byte_off);
                        for (uint32_t idx = t; idx < n_u4; idx += kP2pThreads) {
                            const uint4 v = s_ti8.u.p2.out.u4[idx];
                            __builtin_nontemporal_store(v4u32{v.x, v.y, v.z, v.w}, d4 + idx);
                        }
                    }
                }

                for (uint32_t sub = 0u; sub < n_pkts; ++sub) {
                    const uint32_t sub_cnt = (cnt - (sub << 3) < 8u) ? (cnt - (sub << 3)) : 8u;
                    if (t < sub_cnt * kTi8Lpg) {
                        const uint32_t g_loc = t >> 5;
                        const uint32_t lig = t & 31u;
                        uint32_t plo = 0u, phi = 0u;
                        ti8_unpack_from_lds(s_ti8.u.p2.out.pkts[sub], t, plo, phi);
                        const uint32_t rc2 = s_ti8.u.p2.out.pkts[sub].s.rec[g_loc];
                        const uint16_t sc2 = s_ti8.u.p2.out.pkts[sub].s.sc[g_loc];
                        float v[kTi8Epl];
                        ti8_decode_group_f16(plo, phi, rc2, hix2_h_bits2f(sc2), lig, v);
                        const uint32_t k = (g0 + (sub << 3)) * kTi8Lpg + t;
                        ti8_store8_f16(my_out + static_cast<uint64_t>(k) * kTi8Epl, v);
                    }
                }
            }
        } else {
            for (uint32_t g0 = gA; g0 < gM; g0 += 16u) {
                const uint32_t cnt = (gM - g0 < 16u) ? (gM - g0) : 16u;
                const uint32_t n_pkts = (cnt + 7u) >> 3;
                for (uint32_t sub = 0u; sub < n_pkts; ++sub) {
                    const uint32_t sub_g0 = g0 + (sub << 3);
                    const uint32_t sub_cnt = (cnt - (sub << 3) < 8u) ? (cnt - (sub << 3)) : 8u;
                    const uint64_t byte_off = static_cast<uint64_t>(sub_g0 >> 3) * kTi8PktBytes;
                    float acc[kTi8Epl];
                    #pragma unroll
                    for (int i = 0; i < static_cast<int>(kTi8Epl); ++i) acc[i] = 0.0f;
                    for (uint32_t r = 0u; r < world; ++r) {
                        if (r == rank) {
                            if (t < sub_cnt * kTi8Lpg) {
                                const uint32_t k = sub_g0 * kTi8Lpg + t;
                                float mv[kTi8Epl];
                                ti8_load8_f16(my_in + static_cast<uint64_t>(k) * kTi8Epl, mv);
                                #pragma unroll
                                for (int i = 0; i < static_cast<int>(kTi8Epl); ++i) acc[i] += mv[i];
                            }
                        } else {
                            G_CPTR(uint4) psrc = reinterpret_cast<G_CPTR(uint4)>(mine_p1 + static_cast<uint64_t>(r) * max_bytes + byte_off);
                            if (t < kTi8PktU4) s_ti8.u.p2.in[0][0].u4[t] = psrc[t];
                            ti8_lds_barrier();
                            if (t < sub_cnt * kTi8Lpg) {
                                const uint32_t lig = t & 31u;
                                const uint32_t g_loc = t >> 5;
                                uint32_t plo = 0u, phi = 0u;
                                ti8_unpack_from_lds(s_ti8.u.p2.in[0][0], t, plo, phi);
                                const uint32_t rc = s_ti8.u.p2.in[0][0].s.rec[g_loc];
                                const uint16_t sc = s_ti8.u.p2.in[0][0].s.sc[g_loc];
                                float v[kTi8Epl];
                                ti8_decode_group_f16(plo, phi, rc, hix2_h_bits2f(sc), lig, v);
                                #pragma unroll
                                for (int i = 0; i < static_cast<int>(kTi8Epl); ++i) acc[i] += v[i];
                            }
                            ti8_lds_barrier();
                        }
                    }
                    const bool valid = (t < sub_cnt * kTi8Lpg);
                    uint32_t lo24 = 0u, hi24 = 0u, rc2 = 0u;
                    uint16_t scl2_bits = 0u;
                    if (valid) ti8_encode_group_v_f16(acc, t & 31u, lo24, hi24, rc2, scl2_bits);
                    ti8_pack_write_lds(s_ti8.u.p2.out.pkts[sub], t, lo24, hi24, rc2, scl2_bits, valid);
                }
                ti8_lds_barrier();
                const uint32_t n_u4 = n_pkts * kTi8PktU4;
                const uint32_t pkt0 = g0 >> 3;
                const uint64_t byte_off = static_cast<uint64_t>(pkt0) * kTi8PktBytes;
                for (uint32_t step = 1u; step < world; ++step) {
                    const uint32_t dst_rank = pow2_world ? (rank ^ step) : ((rank + step < world) ? (rank + step) : (rank + step - world));
                    G_PTR(uint4) d4 = reinterpret_cast<G_PTR(uint4)>(reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[dst_rank]) + p2_slot_off + byte_off);
                    for (uint32_t idx = t; idx < n_u4; idx += kP2pThreads) d4[idx] = s_ti8.u.p2.out.u4[idx];
                }
                for (uint32_t sub = 0u; sub < n_pkts; ++sub) {
                    const uint32_t sub_cnt = (cnt - (sub << 3) < 8u) ? (cnt - (sub << 3)) : 8u;
                    if (t < sub_cnt * kTi8Lpg) {
                        const uint32_t g_loc = t >> 5;
                        const uint32_t lig = t & 31u;
                        uint32_t plo = 0u, phi = 0u;
                        ti8_unpack_from_lds(s_ti8.u.p2.out.pkts[sub], t, plo, phi);
                        const uint32_t rc2 = s_ti8.u.p2.out.pkts[sub].s.rec[g_loc];
                        const uint16_t sc2 = s_ti8.u.p2.out.pkts[sub].s.sc[g_loc];
                        float v[kTi8Epl];
                        ti8_decode_group_f16(plo, phi, rc2, hix2_h_bits2f(sc2), lig, v);
                        const uint32_t k = (g0 + (sub << 3)) * kTi8Lpg + t;
                        ti8_store8_f16(my_out + static_cast<uint64_t>(k) * kTi8Epl, v);
                    }
                }
            }
        }
    }
    if (tail_elems > 0u && b == 0u && rank == 0u && t < tail_elems) {
        const uint64_t tail_elem_base = static_cast<uint64_t>(n_groups) * kTi8Group;
        float sum = hix2_h_bits2f(in_p[tail_elem_base + t]);
        for (uint32_t r = 1u; r < world; ++r) {
            G_CPTR(uint16_t) peer_tail = reinterpret_cast<G_CPTR(uint16_t)>(
                mine_p1 + static_cast<uint64_t>(r) * max_bytes + tail_off);
            sum += hix2_h_bits2f(peer_tail[t]);
        }
        const uint16_t res_t = hix2_f2h_bits(sum);
        out_p[tail_elem_base + t] = res_t;
        for (uint32_t j = 1u; j < world; ++j) {
            G_PTR(uint16_t) peer_tail_dst = reinterpret_cast<G_PTR(uint16_t)>(
                reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[j]) + p2_slot_off + tail_off);
            peer_tail_dst[t] = res_t;
        }
    }

    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();

    if (p2p_barrier_sync(ps, seq2, p2, n_blocks, false)) {
        for (uint32_t i = gid; i < n; i += gstride) out_p[i] = in_p[i];
        return;
    }

    // Phase 3: Register-prefetched coalesced uint4 load from peer-2 staging into double-buffered LDS, decode & store.
    G_CPTR(uint8_t) mine_p2 = reinterpret_cast<G_CPTR(uint8_t)>(ps->peer_stage_va[rank]) +
                              static_cast<uint64_t>(p2) * world * max_bytes;
    uint32_t p3_buf = 0u;
    for (uint32_t step = 1u; step < world; ++step) {
        const uint32_t owner = pow2_world
            ? (rank ^ step)
            : ((rank + step < world) ? (rank + step) : (rank + step - world));
        const uint32_t owner_len = g_len(owner);
        const uint32_t gE = (gB < owner_len) ? gB : owner_len;
        if (gA >= gE) continue;
        G_CPTR(uint8_t) baseB = mine_p2 + static_cast<uint64_t>(owner) * max_bytes;
        G_PTR(uint16_t) dst = out_p + static_cast<uint64_t>(g_off(owner)) * kTi8Group;
        {
            const uint32_t cnt0 = (gE - gA < 32u) ? (gE - gA) : 32u;
            const uint32_t np0 = (cnt0 + 7u) >> 3;
            const uint32_t nu0 = np0 * kTi8PktU4;
            G_CPTR(uint4) s0 = reinterpret_cast<G_CPTR(uint4)>(baseB + static_cast<uint64_t>(gA >> 3) * kTi8PktBytes);
            for (uint32_t idx = t; idx < nu0; idx += kP2pThreads) {
                s_ti8.u.p3.in[p3_buf].u4[idx] = s0[idx];
            }
            ti8_lds_barrier();
        }
        for (uint32_t g0 = gA; g0 < gE; g0 += 32u) {
            const uint32_t cnt = (gE - g0 < 32u) ? (gE - g0) : 32u;
            const uint32_t n_pkts = (cnt + 7u) >> 3;
            const uint32_t next_g0 = g0 + 32u;
            const bool has_next = (next_g0 < gE);
            uint4 pf0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 pf1 = make_uint4(0u, 0u, 0u, 0u);
            uint32_t n_u4_nx = 0u;
            if (has_next) {
                const uint32_t cnt_nx = (gE - next_g0 < 32u) ? (gE - next_g0) : 32u;
                n_u4_nx = ((cnt_nx + 7u) >> 3) * kTi8PktU4;
                G_CPTR(uint4) snx = reinterpret_cast<G_CPTR(uint4)>(baseB + static_cast<uint64_t>(next_g0 >> 3) * kTi8PktBytes);
                if (t < n_u4_nx) pf0 = snx[t];
                if (t + kP2pThreads < n_u4_nx) pf1 = snx[t + kP2pThreads];
            }
            for (uint32_t sub = 0u; sub < n_pkts; ++sub) {
                const uint32_t sub_cnt = (cnt - (sub << 3) < 8u) ? (cnt - (sub << 3)) : 8u;
                if (t < sub_cnt * kTi8Lpg) {
                    const uint32_t g_loc = t >> 5;
                    const uint32_t lig = t & 31u;
                    uint32_t plo = 0u, phi = 0u;
                    ti8_unpack_from_lds(s_ti8.u.p3.in[p3_buf].pkts[sub], t, plo, phi);
                    const uint32_t rc2 = s_ti8.u.p3.in[p3_buf].pkts[sub].s.rec[g_loc];
                    const uint16_t sc2 = s_ti8.u.p3.in[p3_buf].pkts[sub].s.sc[g_loc];
                    float v[kTi8Epl];
                    ti8_decode_group_f16(plo, phi, rc2, hix2_h_bits2f(sc2), lig, v);
                    const uint32_t k = (g0 + (sub << 3)) * kTi8Lpg + t;
                    ti8_store8_f16(dst + static_cast<uint64_t>(k) * kTi8Epl, v);
                }
            }
            if (has_next) {
                const uint32_t nb = p3_buf ^ 1u;
                if (t < n_u4_nx) s_ti8.u.p3.in[nb].u4[t] = pf0;
                if (t + kP2pThreads < n_u4_nx) s_ti8.u.p3.in[nb].u4[t + kP2pThreads] = pf1;
                ti8_lds_barrier();
                p3_buf = nb;
            }
        }
    }
    if (tail_elems > 0u && b == 0u && rank != 0u && t < tail_elems) {
        G_CPTR(uint16_t) tail_src = reinterpret_cast<G_CPTR(uint16_t)>(mine_p2 + tail_off);
        out_p[static_cast<uint64_t>(n_groups) * kTi8Group + t] = tail_src[t];
    }
}

#undef TI8_STORE_REGS_TO_LDS

extern "C" __global__ __launch_bounds__(256)
void hix2_p2p_allreduce_f16(Hix2P2pAllReduceArgs args) {
    p2p_allreduce_impl<uint16_t>(args);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_p2p_allreduce_ti8_f16(Hix2P2pAllReduceArgs args) {
    G_CPTR(Hix2P2pState) ps = reinterpret_cast<G_CPTR(Hix2P2pState)>(args.p2p_state_va);
    const uint32_t n = args.n_elems;
    const uint32_t world = ps->world;
    const bool aligned_io = ((args.in_va | args.out_va) & 15ull) == 0ull;
    if (world > 2u && n >= 32768u && ps->pace == 0u && aligned_io && (n / kTi8Group) >= world) {
        p2p_allreduce_rs_ag_ti8_impl(args);
        return;
    }
    p2p_allreduce_impl<uint16_t>(args);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_p2p_allreduce_f32(Hix2P2pAllReduceArgs args) {
    p2p_allreduce_impl<float>(args);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_p2p_allgather_f16(Hix2P2pAllReduceArgs args) {
    G_CPTR(Hix2P2pState) ps = reinterpret_cast<G_CPTR(Hix2P2pState)>(args.p2p_state_va);
    G_CPTR(uint16_t) in_p = reinterpret_cast<G_CPTR(uint16_t)>(args.in_va);
    G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
    const uint32_t n = args.n_elems;
    const uint32_t n_blocks = args.n_blocks;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
    const uint32_t gid = bid * kP2pThreads + tid;
    const uint32_t gstride = n_blocks * kP2pThreads;
    const uint32_t rank = ps->rank;
    const uint32_t world = ps->world;
    const uint64_t max_elems = ps->max_bytes / sizeof(uint16_t);
    const uint32_t row_elems = (args.dtype != 0u) ? args.dtype : n;
    const uint32_t out_rank_stride = (args.pad != 0u) ? args.pad : row_elems;
    const bool flat_1d = (row_elems >= n);
    const bool pow2_world = (world & (world - 1u)) == 0u;
    constexpr uint32_t kVec = static_cast<uint32_t>(16u / sizeof(uint16_t));

    const bool aligned_io = (((args.in_va | args.out_va) & 15ull) == 0ull) &&
        ((row_elems & (kVec - 1u)) == 0u) &&
        ((out_rank_stride & (kVec - 1u)) == 0u) &&
        n >= kVec;

    if (world == 4u && ps->pace == 0u && aligned_io && args.in_va != args.out_va) {
        __shared__ uint32_t s_seq;
        __shared__ uint32_t s_abort;
        G_PTR(uint32_t) seq_p = reinterpret_cast<G_PTR(uint32_t)>(ps->seq_va);
        G_PTR(uint32_t) timeout_p = reinterpret_cast<G_PTR(uint32_t)>(ps->timeout_va);
        if (tid == 0u) {
            s_seq = __hip_atomic_load(seq_p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
            s_abort = (__hip_atomic_load(timeout_p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) ? 1u : 0u;
        }
        __syncthreads();
        const uint32_t seq = s_seq;
        const uint32_t p = seq & 1u;

        const uint32_t n_vec = n / kVec;
        const uint32_t row_v4 = row_elems / kVec;
        const uint32_t stride_v4 = out_rank_stride / kVec;
        G_CPTR(uint4) in4 = reinterpret_cast<G_CPTR(uint4)>(in_p);
        G_PTR(uint4) out4 = reinterpret_cast<G_PTR(uint4)>(out_p);

        if (s_abort != 0u) {
            if (bid == 0u && tid == 0u) {
                __atomic_store_n(seq_p, seq, __ATOMIC_RELEASE);
                p2p_announce_fast(ps, rank, world, seq);
            }
            for (uint32_t vi = gid; vi < n_vec; vi += gstride) {
                const uint32_t t_row = flat_1d ? 0u : (vi / row_v4);
                const uint32_t c4 = flat_1d ? vi : (vi - t_row * row_v4);
                out4[(static_cast<uint64_t>(t_row) * 4ull + rank) * stride_v4 + c4] = in4[vi];
            }
            return;
        }

        const uint32_t v_align = 32u;
        const uint32_t vpb = (((n_vec + n_blocks - 1u) / n_blocks) + (v_align - 1u)) & ~(v_align - 1u);
        const uint32_t vA = (bid * vpb < n_vec) ? (bid * vpb) : n_vec;
        const uint32_t vB = (vA + vpb < n_vec) ? (vA + vpb) : n_vec;
        const uint64_t max_u4 = max_elems / kVec;
        const uint64_t slot_off_u4 = (static_cast<uint64_t>(p) * 4ull + rank) * max_u4;

        const bool pow2_row = (row_v4 & (row_v4 - 1u)) == 0u;
        const uint32_t row_shift = pow2_row ? static_cast<uint32_t>(__builtin_ctz(row_v4)) : 0u;
        const uint32_t row_mask = row_v4 - 1u;

        // Phase 1: Single-load broadcast to 3 peers via NT stores overlapped with rank's local out4 write.
        if (vA < vB) {
            G_PTR(v4u32) d1 = reinterpret_cast<G_PTR(v4u32)>(ps->peer_stage_va[rank ^ 1u]) + slot_off_u4;
            G_PTR(v4u32) d2 = reinterpret_cast<G_PTR(v4u32)>(ps->peer_stage_va[rank ^ 2u]) + slot_off_u4;
            G_PTR(v4u32) d3 = reinterpret_cast<G_PTR(v4u32)>(ps->peer_stage_va[rank ^ 3u]) + slot_off_u4;

            uint32_t vi = vA + tid;
            if (vi < vB) {
                uint32_t t_row = flat_1d ? 0u : (pow2_row ? (vi >> row_shift) : (vi / row_v4));
                uint32_t c4 = flat_1d ? vi : (pow2_row ? (vi & row_mask) : (vi - t_row * row_v4));
                const uint32_t dt = flat_1d ? 0u : (pow2_row ? (kP2pThreads >> row_shift) : (kP2pThreads / row_v4));
                const uint32_t dc = flat_1d ? kP2pThreads : (pow2_row ? (kP2pThreads & row_mask) : (kP2pThreads - dt * row_v4));
                for (; vi < vB; vi += kP2pThreads) {
                    const uint4 x0 = in4[vi];
                    const v4u32 v0{x0.x, x0.y, x0.z, x0.w};
                    __builtin_nontemporal_store(v0, d1 + vi);
                    __builtin_nontemporal_store(v0, d2 + vi);
                    __builtin_nontemporal_store(v0, d3 + vi);
                    const uint64_t out_idx = flat_1d
                        ? (static_cast<uint64_t>(rank) * stride_v4 + vi)
                        : ((static_cast<uint64_t>(t_row) * 4ull + rank) * stride_v4 + c4);
                    out4[out_idx] = x0;
                    if (!flat_1d) {
                        t_row += dt;
                        c4 += dc;
                        if (c4 >= row_v4) { c4 -= row_v4; ++t_row; }
                    }
                }
            }
        }
        asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
        __syncthreads();

        if (p2p_barrier_sync(ps, seq, p, n_blocks, false)) {
            return;
        }

        // Phase 2: Copy 3 remote peer shards from local staging into out4 (hoisted pointers, zero LDS spill).
        if (vA < vB) {
            const uint32_t p0 = (rank == 0u) ? 1u : 0u;
            const uint32_t p1_r = (rank <= 1u) ? 2u : 1u;
            const uint32_t p2_r = (rank <= 2u) ? 3u : 2u;
            G_CPTR(uint4) mine4 = reinterpret_cast<G_CPTR(uint4)>(ps->peer_stage_va[rank]) +
                                  (static_cast<uint64_t>(p) * 4ull) * max_u4;
            G_CPTR(uint4) s0 = mine4 + static_cast<uint64_t>(p0) * max_u4;
            G_CPTR(uint4) s1 = mine4 + static_cast<uint64_t>(p1_r) * max_u4;
            G_CPTR(uint4) s2 = mine4 + static_cast<uint64_t>(p2_r) * max_u4;

            uint32_t vi = vA + tid;
            if (vi < vB) {
                uint32_t t_row = flat_1d ? 0u : (pow2_row ? (vi >> row_shift) : (vi / row_v4));
                uint32_t c4 = flat_1d ? vi : (pow2_row ? (vi & row_mask) : (vi - t_row * row_v4));
                const uint32_t dt = flat_1d ? 0u : (pow2_row ? (kP2pThreads >> row_shift) : (kP2pThreads / row_v4));
                const uint32_t dc = flat_1d ? kP2pThreads : (pow2_row ? (kP2pThreads & row_mask) : (kP2pThreads - dt * row_v4));
                for (; vi < vB; vi += kP2pThreads) {
                    const uint64_t row_base = flat_1d ? vi : (static_cast<uint64_t>(t_row) * 4ull * stride_v4 + c4);
                    out4[row_base + static_cast<uint64_t>(p0) * stride_v4] = s0[vi];
                    out4[row_base + static_cast<uint64_t>(p1_r) * stride_v4] = s1[vi];
                    out4[row_base + static_cast<uint64_t>(p2_r) * stride_v4] = s2[vi];
                    if (!flat_1d) {
                        t_row += dt;
                        c4 += dc;
                        if (c4 >= row_v4) { c4 -= row_v4; ++t_row; }
                    }
                }
            }
        }
        return;
    }

    uint32_t p = 0u;
    if (p2p_exchange_barrier<uint16_t>(ps, DirectLoad<uint16_t>{in_p}, n, n_blocks, p)) {
        for (uint32_t i = gid; i < n; i += gstride) {
            const uint32_t t = flat_1d ? 0u : (i / row_elems);
            const uint32_t c = flat_1d ? i : (i - t * row_elems);
            const uint64_t dst_idx = (static_cast<uint64_t>(t) * world + rank) * out_rank_stride + c;
            out_p[dst_idx] = in_p[i];
        }
        return;
    }

    G_CPTR(uint16_t) mine = reinterpret_cast<G_CPTR(uint16_t)>(ps->peer_stage_va[rank]) +
                             (static_cast<uint64_t>(p) * world) * max_elems;
    uint32_t done = 0u;
    if (aligned_io) {
        const uint32_t n_vec = n / kVec;
        const uint32_t row_v4 = row_elems / kVec;
        const uint32_t stride_v4 = out_rank_stride / kVec;
        G_CPTR(uint4) in4 = reinterpret_cast<G_CPTR(uint4)>(in_p);
        G_PTR(uint4) out4 = reinterpret_cast<G_PTR(uint4)>(out_p);

        const uint32_t v_align = 32u;
        const uint32_t vpb = (((n_vec + n_blocks - 1u) / n_blocks) + (v_align - 1u)) & ~(v_align - 1u);
        const uint32_t vA = (bid * vpb < n_vec) ? (bid * vpb) : n_vec;
        const uint32_t vB = (vA + vpb < n_vec) ? (vA + vpb) : n_vec;

        if (vA < vB) {
            const bool pow2_row = (row_v4 & (row_v4 - 1u)) == 0u;
            const uint32_t row_shift = pow2_row ? static_cast<uint32_t>(__builtin_ctz(row_v4)) : 0u;
            const uint32_t row_mask = row_v4 - 1u;
            uint32_t vi = vA + tid;
            if (vi < vB) {
                uint32_t t_row = flat_1d ? 0u : (pow2_row ? (vi >> row_shift) : (vi / row_v4));
                uint32_t c4 = flat_1d ? vi : (pow2_row ? (vi & row_mask) : (vi - t_row * row_v4));
                const uint32_t dt = flat_1d ? 0u : (pow2_row ? (kP2pThreads >> row_shift) : (kP2pThreads / row_v4));
                const uint32_t dc = flat_1d ? kP2pThreads : (pow2_row ? (kP2pThreads & row_mask) : (kP2pThreads - dt * row_v4));
                const uint64_t max_u4 = max_elems / kVec;
                G_CPTR(uint4) mine4 = reinterpret_cast<G_CPTR(uint4)>(mine);
                for (; vi < vB; vi += kP2pThreads) {
                    const uint64_t row_base = flat_1d ? vi : (static_cast<uint64_t>(t_row) * world * stride_v4 + c4);
                    for (uint32_t step = 0u; step < world; ++step) {
                        const uint32_t j = pow2_world
                            ? (rank ^ step)
                            : ((rank + step < world) ? (rank + step) : (rank + step - world));
                        G_CPTR(uint4) sj = (j == rank) ? in4 : (mine4 + static_cast<uint64_t>(j) * max_u4);
                        out4[row_base + static_cast<uint64_t>(j) * stride_v4] = sj[vi];
                    }
                    if (!flat_1d) {
                        t_row += dt;
                        c4 += dc;
                        if (c4 >= row_v4) {
                            c4 -= row_v4;
                            ++t_row;
                        }
                    }
                }
            }
        }
        done = n_vec * kVec;
    }

    if (done < n) {
        for (uint32_t j = 0u; j < world; ++j) {
            G_CPTR(uint16_t) src = (j == rank) ? in_p : (mine + static_cast<uint64_t>(j) * max_elems);
            for (uint32_t i = done + gid; i < n; i += gstride) {
                const uint32_t t = flat_1d ? 0u : (i / row_elems);
                const uint32_t c = flat_1d ? i : (i - t * row_elems);
                const uint64_t dst_idx = (static_cast<uint64_t>(t) * world + j) * out_rank_stride + c;
                out_p[dst_idx] = src[i];
            }
        }
    }
}

using P2pValIdxPair = Hix2P2pValIdxPair;

struct LoadValIdx {
    G_CPTR(float) vals;
    G_CPTR(uint32_t) idxs;
    uint32_t vocab_offset;
    static constexpr bool kCanVec4 = false;
    __device__ __forceinline__ P2pValIdxPair operator()(uint32_t i) const {
        return P2pValIdxPair{vals[i], vocab_offset + idxs[i]};
    }
    __device__ __forceinline__ bool canVec4() const { return false; }
    __device__ __forceinline__ uint4 loadVec4(uint32_t) const { return make_uint4(0u, 0u, 0u, 0u); }
};

extern "C" __global__ __launch_bounds__(256)
void hix2_p2p_argmax_f32(Hix2P2pArgmaxArgs args) {
    G_CPTR(Hix2P2pState) ps = reinterpret_cast<G_CPTR(Hix2P2pState)>(args.p2p_state_va);
    G_CPTR(float) vals = reinterpret_cast<G_CPTR(float)>(args.in_val_va);
    G_CPTR(uint32_t) idxs = reinterpret_cast<G_CPTR(uint32_t)>(args.in_idx_va);
    G_PTR(uint32_t) out_idx = reinterpret_cast<G_PTR(uint32_t)>(args.out_idx_va);
    const uint32_t n = args.n_rows;
    const uint32_t n_blocks = args.n_blocks;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
    const uint32_t gid = bid * kP2pThreads + tid;
    const uint32_t gstride = n_blocks * kP2pThreads;
    const uint32_t rank = ps->rank;
    const uint32_t world = ps->world;
    const uint64_t max_elems = ps->max_bytes / sizeof(P2pValIdxPair);

    const LoadValIdx loader{vals, idxs, args.vocab_offset};
    uint32_t p = 0u;
    if (p2p_exchange_barrier<P2pValIdxPair>(ps, loader, n, n_blocks, p)) {
        for (uint32_t i = gid; i < n; i += gstride) out_idx[i] = args.vocab_offset + idxs[i];
        return;
    }

    G_CPTR(P2pValIdxPair) mine = reinterpret_cast<G_CPTR(P2pValIdxPair)>(ps->peer_stage_va[rank]) +
                                  (static_cast<uint64_t>(p) * world) * max_elems;
    for (uint32_t i = gid; i < n; i += gstride) {
        const P2pValIdxPair m0 = mine[i];
        P2pValIdxPair best = (rank == 0u) ? loader(i) : m0;
        for (uint32_t j = 1u; j < world; ++j) {
            const P2pValIdxPair mj = mine[static_cast<uint64_t>(j) * max_elems + i];
            const P2pValIdxPair cand = (j == rank) ? loader(i) : mj;
            if (cand.v > best.v || (cand.v == best.v && cand.idx < best.idx)) {
                best = cand;
            }
        }
        out_idx[i] = best.idx;
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_p2p_zero_u32(uint64_t va, uint32_t n_words) {
    G_PTR(uint32_t) dst = reinterpret_cast<G_PTR(uint32_t)>(va);
    const uint32_t gid = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t gstride = static_cast<uint32_t>(gridDim.x) * 256u;
    for (uint32_t i = gid; i < n_words; i += gstride) {
        dst[i] = 0u;
    }
}
