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

// Sort element: c = cost bits, sm = state << MW | meta. state needs
// 24 - KS bits and meta 7 + KS bits, so sm always fits 31 bits. Invalid
// candidates (state 0xFFFFFFFF, cost +inf) are stored as state STATE_MASK;
// they still order after every finite-cost entry, keep cost +inf through
// dedup, and are skipped by the next step (cost >= 1e29), so the network's
// decisions are unchanged.
constant uint MW = 7u + KS;
constant uint META_MASK = (1u << MW) - 1u;

static inline uint sm_make(uint state, uint meta) { return ((state & STATE_MASK) << MW) | meta; }
static inline uint sm_state(uint sm) { return sm >> MW; }
static inline uint sm_meta(uint sm) { return sm & META_MASK; }

// Same predicate as the original 64-bit key compare: lexicographic
// (state, cost bits) for the state sort, float cost for the cost sort.
template <bool BY_COST>
static inline bool el_is_gt(uint oc, uint osm, uint tc, uint tsm) {
    if (BY_COST) return as_type<float>(oc) > as_type<float>(tc);
    const uint so = sm_state(osm);
    const uint st = sm_state(tsm);
    return (so > st) || (so == st && oc > tc);
}

// One compare/swap stage of the 512-way bitonic network for the element with
// global index `idx`. Its partner idx ^ j lives in the same register slot of
// simdgroup lane (lane ^ lane_mask). Both lanes of a pair evaluate the
// identical lower-index comparison, so the result (including ties) equals
// the original threadgroup-memory network.
template <bool BY_COST>
static inline void lane_cx(thread uint& c, thread uint& sm, uint idx,
                           uint j, uint k, ushort lane_mask) {
    const uint pc = simd_shuffle_xor(c, lane_mask);
    const uint psm = simd_shuffle_xor(sm, lane_mask);
    const bool owner = ((idx & j) == 0u);
    const bool up = ((idx & k) == 0u);
    const bool gt = owner ? el_is_gt<BY_COST>(c, sm, pc, psm)
                          : el_is_gt<BY_COST>(pc, psm, c, sm);
    const bool sw = (gt == up);
    c = sw ? pc : c;
    sm = sw ? psm : sm;
}

// Transposed element layout for the j = 32/64/128 stages: index bits 5..7
// sit in lane bits 0..2, so those stages are simdgroup shuffles too.
static inline uint sort_idx_t(uint tid, uint h) {
    const uint lane = tid & 31u;
    return (h << 8u) | ((lane & 7u) << 5u) | ((lane >> 3u) & 3u) | ((tid >> 5u) << 2u);
}

// Register-resident 512-way bitonic sort with the same compare/swap network
// and tie behavior as the original threadgroup-memory sort. Thread tid holds
// global elements tid (c0/s0) and tid + 256 (c1/s1) on entry and exit.
// s_c/s_sm are scratch for the two layout transposes per k >= 64; the caller
// orders earlier reads of them with a barrier.
template <bool BY_COST>
static void sort512(thread uint& c0, thread uint& s0, thread uint& c1, thread uint& s1,
                    threadgroup uint* s_c, threadgroup uint* s_sm, uint tid) {
    const uint n0 = tid;
    const uint n1 = tid + 256u;
    const uint t0 = sort_idx_t(tid, 0u);
    const uint t1 = sort_idx_t(tid, 1u);
    for (uint k = 2u; k <= CAND; k <<= 1) {
        uint j = k >> 1;
        if (j == 256u) {
            // Partner is the thread's own second element.
            const bool up = ((n0 & k) == 0u);
            const bool gt = el_is_gt<BY_COST>(c0, s0, c1, s1);
            if (gt == up) {
                const uint tc = c0;
                c0 = c1;
                c1 = tc;
                const uint ts = s0;
                s0 = s1;
                s1 = ts;
            }
            j >>= 1;
        }
        if (j >= 32u) {
            s_c[n0] = c0;
            s_c[n1] = c1;
            s_sm[n0] = s0;
            s_sm[n1] = s1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            c0 = s_c[t0];
            c1 = s_c[t1];
            s0 = s_sm[t0];
            s1 = s_sm[t1];
            for (; j >= 32u; j >>= 1) {
                lane_cx<BY_COST>(c0, s0, t0, j, k, (ushort)(j >> 5u));
                lane_cx<BY_COST>(c1, s1, t1, j, k, (ushort)(j >> 5u));
            }
            // Each slot is read by exactly one thread per layout, so the
            // write-back needs no barrier before it.
            s_c[t0] = c0;
            s_c[t1] = c1;
            s_sm[t0] = s0;
            s_sm[t1] = s1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            c0 = s_c[n0];
            c1 = s_c[n1];
            s0 = s_sm[n0];
            s1 = s_sm[n1];
        }
        for (; j > 0u; j >>= 1) {
            lane_cx<BY_COST>(c0, s0, n0, j, k, (ushort)j);
            lane_cx<BY_COST>(c1, s1, n1, j, k, (ushort)j);
        }
    }
}

// Mark every element whose state equals its predecessor's (sorted by
// (state, cost), so the first copy has the lowest cost) with cost +inf.
// Simdgroup edges cross through s_edge.
static inline void dedup_states(thread uint& c0, uint s0, thread uint& c1, uint s1,
                                threadgroup uint* s_edge, uint tid) {
    const uint lane = tid & 31u;
    const uint w = tid >> 5u;
    const uint st_a = sm_state(s0);
    const uint st_b = sm_state(s1);
    const uint up_a = simd_shuffle_up(st_a, (ushort)1);
    const uint up_b = simd_shuffle_up(st_b, (ushort)1);
    if (lane == 31u) {
        s_edge[w] = st_a;
        s_edge[8u + w] = st_b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool dup_a = false;
    bool dup_b;
    if (lane != 0u) {
        dup_a = (st_a == up_a);
        dup_b = (st_b == up_b);
    } else {
        if (w > 0u) dup_a = (st_a == s_edge[w - 1u]);
        dup_b = (st_b == ((w > 0u) ? s_edge[8u + w - 1u] : s_edge[7u]));
    }
    if (dup_a) c0 = 0x7F800000u;
    if (dup_b) c1 = 0x7F800000u;
}

kernel void kir_metal_viterbi_u24_k2p5(
    device const float* src [[buffer(0)]],
    device int8_t* qout [[buffer(1)]],
    device uint* words [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]])
{
    threadgroup float s_e0[256];
    threadgroup uint s_c[CAND];
    threadgroup uint s_sm[CAND];
#if KIR_KS <= 9
    // prev (7 bits) and branch (<= 9 bits) fit one ushort: the packed meta
    // word itself. 16 KB instead of 24 KB of threadgroup memory.
    threadgroup ushort s_bt[64 * BEAM];
#else
    threadgroup uchar s_prev[64 * BEAM];
    threadgroup ushort s_br[64 * BEAM];
#endif
    threadgroup uint s_edge[16];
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
                cur_key = key_make(sm_state(s_sm[tid >> 1u]), as_type<float>(s_c[tid >> 1u]));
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
            uint ca = as_type<uint>(c0);
            uint sa = sm_make(st0, mt0);
            uint cb = as_type<uint>(c1);
            uint sb = sm_make(st1, mt1);
            sort512<false>(ca, sa, cb, sb, s_c, s_sm, tid);
            dedup_states(ca, sa, cb, sb, s_edge, tid);
            sort512<true>(ca, sa, cb, sb, s_c, s_sm, tid);

            // Slots 0..BEAM-1 now hold the beam for the next step; slot tid
            // is this thread's own transpose slot, so no barrier is needed.
            if (tid < BEAM) {
                s_c[tid] = ca;
                s_sm[tid] = sa;
            }
            if (pass == 1u && tid < BEAM) {
                const uint ma = sm_meta(sa);
#if KIR_KS <= 9
                s_bt[t * BEAM + tid] = (ushort)ma;
#else
                s_prev[t * BEAM + tid] = (uchar)meta_prev(ma);
                s_br[t * BEAM + tid] = (ushort)meta_branch(ma);
#endif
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
        if (pass == 0u && tid == 0u) s_s0 = sm_state(s_sm[0]) & STATE_MASK;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        uint cur = 0u;
        for (int t = 63; t >= 0; t--) {
#if KIR_KS <= 9
            const uint bt = (uint)s_bt[(uint)t * BEAM + cur];
            s_win[(uint)t] = (ushort)meta_branch(bt);
            cur = meta_prev(bt);
#else
            s_win[(uint)t] = s_br[(uint)t * BEAM + cur];
            cur = (uint)s_prev[(uint)t * BEAM + cur];
#endif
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
