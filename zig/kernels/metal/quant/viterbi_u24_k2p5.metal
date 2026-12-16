// HIX2-KIR-METAL: u24_tri k=10/k=12 top-128 tail-biting Viterbi.
// One 256-thread threadgroup per 16x16 tile. Scalar compute, not NAX.
// Top-128 beam, 512 candidates, matching the CPU reference search.
#include <metal_stdlib>
using namespace metal;

#ifndef KIR_KS
#define KIR_KS 10u
#endif
#ifndef KIR_NW
#define KIR_NW 20u
#endif
constant uint KS = KIR_KS;
constant uint NW = KIR_NW;
constant uint BEAM = 128u;
constant uint CAND = 512u;
constant uint BRANCH_N = 1u << KS;
constant uint HALF_N = BRANCH_N / 2u;
constant uint STATE_MASK = (1u << (24u - KS)) - 1u;
constant uint K0[4] = {0x9C08B7u, 0x21C301u, 0xBE79B1u, 0x93FDEDu};

static inline float eval_step(uint win, uint k0, device const float* y,
                              device int8_t* q, uint lane) {
    uint a = (win & 0xFFFFFFu) * k0;
    uint hi = (a >> 4) & 0x0F0F0F0Fu;
    uint lo = a & 0x0F0F0F0Fu;
    uint qs = ((hi | 0x80808080u) - lo) ^ 0x80808080u;
    float err = 0.0f;
    for (uint v = 0u; v < 4u; v++) {
        int c = (int)(int8_t)((qs >> (8u * v)) & 0xFFu);
        int tot = max(-127, min(127, c));
        if (q != nullptr) q[lane * 4u + v] = (int8_t)tot;
        float d = (float)tot - y[v];
        err += d * d;
    }
    return err;
}

// Cost of one 4-weight step from the pre-multiplied state word `a`.
static inline float eval_cost_a(uint a, float4 yv) {
    uint hi = (a >> 4u) & 0x0F0F0F0Fu;
    uint lo = a & 0x0F0F0F0Fu;
    uint qs = ((hi | 0x80808080u) - lo) ^ 0x80808080u;
    float4 d = float4(as_type<char4>(qs)) - yv;
    return ((d.x * d.x + d.y * d.y) + d.z * d.z) + d.w * d.w;
}

static inline uint meta_pack(uint prev, uint branch) { return (prev & 0x7Fu) | ((branch & 0xFFFu) << 7); }
static inline uint meta_prev(uint meta) { return meta & 0x7Fu; }
static inline uint meta_branch(uint meta) { return (meta >> 7) & 0xFFFu; }
static inline uint key_state(uint64_t key) { return (uint)(key >> 32); }
static inline float key_cost(uint64_t key) { return as_type<float>((uint)key); }
static inline uint64_t key_make(uint state, float cost) { return ((uint64_t)state << 32) | (uint)as_type<uint>(cost); }

template <bool BY_COST>
static inline bool key_is_gt(uint64_t a, uint64_t b) {
    if (BY_COST) return key_cost(a) > key_cost(b);
    return a > b;
}

template <bool BY_COST>
static inline void warp_cx(uint64_t& key, uint& meta, uint idx, uint j, uint k) {
    const uint lo = (uint)key;
    const uint hi = (uint)(key >> 32u);
    const uint plo = simd_shuffle_xor(lo, (ushort)j);
    const uint phi = simd_shuffle_xor(hi, (ushort)j);
    const uint pm = simd_shuffle_xor(meta, (ushort)j);
    const uint64_t pk = ((uint64_t)phi << 32u) | (uint64_t)plo;
    const bool owner = ((idx & j) == 0u);
    const uint64_t ok = owner ? key : pk;
    const uint64_t tk = owner ? pk : key;
    const bool up = ((idx & k) == 0u);
    const bool gt = key_is_gt<BY_COST>(ok, tk);
    const bool sw = (gt == up);
    key = sw ? pk : key;
    meta = sw ? pm : meta;
}

template <bool BY_COST>
static inline void cross_cx(uint64_t& key, uint& meta, uint idx, uint j, uint k,
                            uint64_t pk, uint pm) {
    const bool owner = ((idx & j) == 0u);
    const uint64_t ok = owner ? key : pk;
    const uint64_t tk = owner ? pk : key;
    const bool up = ((idx & k) == 0u);
    const bool gt = key_is_gt<BY_COST>(ok, tk);
    const bool sw = (gt == up);
    key = sw ? pk : key;
    meta = sw ? pm : meta;
}

// Same compare/swap network as the original 512-way bitonic sort, including
// tie behavior. Each thread holds elements tid and tid+256 in registers;
// stages with j<32 exchange through simdgroup shuffles, cross-warp stages
// j=32/64/128 use threadgroup memory, and j=256 swaps the two registers.
template <bool BY_COST>
static void bitonic_impl(threadgroup uint64_t* key, threadgroup uint* meta, uint tid) {
    uint64_t k0 = key[tid];
    uint64_t k1 = key[tid + 256u];
    uint m0 = meta[tid];
    uint m1 = meta[tid + 256u];
    const uint idx0 = tid;
    const uint idx1 = tid + 256u;
    for (uint k = 2u; k <= CAND; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            if (j < 32u) {
                warp_cx<BY_COST>(k0, m0, idx0, j, k);
                warp_cx<BY_COST>(k1, m1, idx1, j, k);
            } else if (j == 256u) {
                const bool up = ((idx0 & k) == 0u);
                const bool gt = key_is_gt<BY_COST>(k0, k1);
                const bool sw = (gt == up);
                if (sw) {
                    const uint64_t tk = k0;
                    k0 = k1;
                    k1 = tk;
                    const uint tm = m0;
                    m0 = m1;
                    m1 = tm;
                }
            } else {
                key[idx0] = k0;
                key[idx1] = k1;
                meta[idx0] = m0;
                meta[idx1] = m1;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint64_t pk0 = key[idx0 ^ j];
                const uint64_t pk1 = key[idx1 ^ j];
                const uint pm0 = meta[idx0 ^ j];
                const uint pm1 = meta[idx1 ^ j];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                cross_cx<BY_COST>(k0, m0, idx0, j, k, pk0, pm0);
                cross_cx<BY_COST>(k1, m1, idx1, j, k, pk1, pm1);
            }
        }
    }
    key[idx0] = k0;
    key[idx1] = k1;
    meta[idx0] = m0;
    meta[idx1] = m1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static void bitonic(threadgroup uint64_t* key, threadgroup uint* meta, uint tid) {
    bitonic_impl<false>(key, meta, tid);
}

static void bitonic_cost(threadgroup uint64_t* key, threadgroup uint* meta, uint tid) {
    bitonic_impl<true>(key, meta, tid);
}

kernel void kir_metal_viterbi_u24_k2p5(
    device const float* src [[buffer(0)]],
    device int8_t* qout [[buffer(1)]],
    device uint* words [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]])
{
    threadgroup float s_e0[256];
    threadgroup uint64_t s_key[CAND];
    threadgroup uint s_meta[CAND];
    threadgroup uchar s_prev[64 * BEAM];
    threadgroup ushort s_br[64 * BEAM];
    threadgroup ushort s_win[64];
    threadgroup uint s_s0;

    const uint tile = gid;
    device const float* ysrc = src + tile * 256u;
    // Lane-0 cost for every branch low byte. The low byte of win * k0 is
    // independent of the previous state and equals (branch_low8 * k0) & 0xFF;
    // branch_low8 is tid at t==0 and (b & 255) during the t>0 loops because
    // HALF_N is a multiple of 256. Prefill for t=0 and refresh for the next
    // step at the end of every step.
    {
        const uint k00 = K0[0];
        const uint b8 = (tid * k00) & 0xFFu;
        const int cv = (int)(b8 >> 4u) - (int)(b8 & 0xFu);
        const float d0 = (float)cv - ysrc[0];
        s_e0[tid] = d0 * d0;
    }
    if (tid == 0u) s_s0 = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inf = as_type<float>(0x7F800000u);
    for (uint pass = 0u; pass < 2u; pass++) {
        const uint start_state = (pass == 0u) ? 0u : s_s0;
        for (uint t = 0u; t < 64u; t++) {
            uint req_mask = 0u, req_val = 0u;
            if (pass == 1u) {
                const uint m_bits = 24u - KS;
                const uint bc = 64u * KS;
                const uint n_close = (m_bits + KS - 1u) / KS;
                if (t >= 64u - n_close) {
                    for (uint b = 0u; b < KS; b++) {
                        const uint pos = t * KS + b;
                        if (pos >= bc - m_bits) {
                            const uint s0_bit = bc - 1u - pos;
                            const uint bbit = 1u << (KS - 1u - b);
                            req_mask |= bbit;
                            if (start_state & (1u << s0_bit)) req_val |= bbit;
                        }
                    }
                }
            }

            const uint k0 = K0[t & 3u];

            uint64_t cur_key = 0u;
            if (t > 0u) {
                cur_key = s_key[tid >> 1u];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            float c0 = inf, c1 = inf;
            uint st0 = 0xFFFFFFFFu, st1 = 0xFFFFFFFFu;
            uint prev_idx = 0u;
            if (t == 0u) {
                const float4 yv = float4(ysrc[0], ysrc[1], ysrc[2], ysrc[3]);
                const uint reps = BRANCH_N / 256u;
                const uint ps = start_state & STATE_MASK;
                const uint win_base = (ps << KS) & 0xFFFFFFu;
                const uint st_base = (ps << KS) & STATE_MASK;
                for (uint k = 0u; k < reps; k++) {
                    const uint branch = (k << 8u) | tid;
                    if ((branch & req_mask) != req_val) continue;
                    const uint win = (win_base | branch) & 0xFFFFFFu;
                    const uint a = win * k0;
                    const float tot = eval_cost_a(a, yv);
                    const uint nst = st_base | branch;
                    if (tot < c0) {
                        c1 = c0;
                        st1 = st0;
                        c0 = tot;
                        st0 = nst;
                    } else if (tot < c1) {
                        c1 = tot;
                        st1 = nst;
                    }
                }
            } else {
                prev_idx = tid >> 1u;
                const uint hsel = tid & 1u;
                const uint ps = key_state(cur_key);
                const float pc = key_cost(cur_key);
                const bool active = (pc < 1e29f);
                const float4 yv = float4(ysrc[t * 4u], ysrc[t * 4u + 1u],
                                         ysrc[t * 4u + 2u], ysrc[t * 4u + 3u]);
                const uint b_start = hsel * HALF_N;
                uint nst = ((ps << KS) & STATE_MASK) | b_start;
                uint a = (((ps << KS) | b_start) & 0xFFFFFFu) * k0;
                if (req_mask == 0u) {
                    if (simd_all(active)) {
                        // Lane-0 error is identical across the simdgroup at
                        // each branch iteration. warp_thr is a conservative
                        // upper bound on every lane's second-best incremental
                        // cost; branches with lane-0 error >= warp_thr cannot
                        // update any thread's top two, so the whole warp skips
                        // the full 4-lane evaluation.
                        float warp_thr = inf;
                        for (uint b0 = 0u; b0 < HALF_N; b0 += 32u) {
                            const float delta = c1 - pc;
                            const uint db = as_type<uint>(delta);
                            const uint ub = (db == 0u) ? 0u
                                : ((db >= 0x7F7FFFFCu) ? 0x7F800000u : db + 4u);
                            warp_thr = simd_max(as_type<float>(ub));
                            for (uint b = b0; b < b0 + 32u; b++) {
                                if (s_e0[b & 255u] < warp_thr) {
                                    const float tot = pc + eval_cost_a(a, yv);
                                    if (tot < c0) {
                                        c1 = c0;
                                        st1 = st0;
                                        c0 = tot;
                                        st0 = nst;
                                    } else if (tot < c1) {
                                        c1 = tot;
                                        st1 = nst;
                                    }
                                }
                                a += k0;
                                nst++;
                            }
                        }
                    } else if (active) {
                        for (uint b = 0u; b < HALF_N; b++) {
                            const float tot = pc + eval_cost_a(a, yv);
                            if (tot < c0) {
                                c1 = c0;
                                st1 = st0;
                                c0 = tot;
                                st0 = nst;
                            } else if (tot < c1) {
                                c1 = tot;
                                st1 = nst;
                            }
                            a += k0;
                            nst++;
                        }
                    }
                } else if (active) {
                    uint branch = b_start;
                    for (uint b = 0u; b < HALF_N; b++) {
                        if ((branch & req_mask) == req_val) {
                            const float tot = pc + eval_cost_a(a, yv);
                            if (tot < c0) {
                                c1 = c0;
                                st1 = st0;
                                c0 = tot;
                                st0 = nst;
                            } else if (tot < c1) {
                                c1 = tot;
                                st1 = nst;
                            }
                        }
                        a += k0;
                        nst++;
                        branch++;
                    }
                }
            }
            const uint mt0 = (st0 == 0xFFFFFFFFu) ? 0u : meta_pack(prev_idx, st0 & (BRANCH_N - 1u));
            const uint mt1 = (st1 == 0xFFFFFFFFu) ? 0u : meta_pack(prev_idx, st1 & (BRANCH_N - 1u));
            s_key[tid] = key_make(st0, c0);
            s_meta[tid] = mt0;
            s_key[tid + 256u] = key_make(st1, c1);
            s_meta[tid + 256u] = mt1;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            bitonic(s_key, s_meta, tid);

            const uint st_a = key_state(s_key[tid]);
            const uint st_b = key_state(s_key[tid + 256u]);
            bool dup_a = false;
            if (tid > 0u) dup_a = (st_a == key_state(s_key[tid - 1u]));
            const bool dup_b = (st_b == key_state(s_key[tid + 255u]));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (dup_a) s_key[tid] = key_make(st_a, inf);
            if (dup_b) s_key[tid + 256u] = key_make(st_b, inf);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            bitonic_cost(s_key, s_meta, tid);

            if (pass == 1u && tid < BEAM) {
                s_prev[t * BEAM + tid] = (uchar)meta_prev(s_meta[tid]);
                s_br[t * BEAM + tid] = (ushort)meta_branch(s_meta[tid]);
            }
            {
                const uint nt = (t + 1u) & 63u;
                const uint nk0 = K0[nt & 3u];
                const uint b8 = (tid * nk0) & 0xFFu;
                const int cv = (int)(b8 >> 4u) - (int)(b8 & 0xFu);
                const float d0 = (float)cv - ysrc[nt * 4u];
                s_e0[tid] = d0 * d0;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (pass == 0u && tid == 0u) s_s0 = key_state(s_key[0]) & STATE_MASK;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        uint cur = 0u;
        for (int t = 63; t >= 0; t--) {
            s_win[(uint)t] = s_br[(uint)t * BEAM + cur];
            cur = (uint)s_prev[(uint)t * BEAM + cur];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        uint win = 0u;
        for (int k = 3; k >= 0; k--) {
            const uint st = (tid + 64u - (uint)k) & 63u;
            win = (win << KS) | (uint)s_win[st];
        }
        win &= 0xFFFFFFu;
        (void)eval_step(win, K0[tid & 3u], ysrc + tid * 4u, qout + tile * 256u, tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < NW) {
        uint cw = 0u;
        for (uint bit = 0u; bit < 32u; bit++) {
            const uint pos = tid * 32u + bit;
            if (pos >= 64u * KS) break;
            const uint st = pos / KS;
            const uint j = pos % KS;
            const uint b = ((uint)s_win[st] >> (KS - 1u - j)) & 1u;
            cw |= b << (31u - bit);
        }
        words[tile * NW + tid] = cw;
    }
}
