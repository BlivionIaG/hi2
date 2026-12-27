// Shared compile-time helpers for HIX2-KIR Metal u24 Viterbi kernels
// (viterbi_u24_k2p5.metal, viterbi_u24_f1_k2p75.metal, viterbi_u24_generic.metal).
// All parameterization uses compile-time constants, templates, and macros only:
// zero runtime branches are introduced inside inner loops.
#ifndef KIR_VITERBI_U24_COMMON_H
#define KIR_VITERBI_U24_COMMON_H

#ifndef KIR_BEAM
#define KIR_BEAM 128u
#endif
#ifndef KIR_HT_N
#define KIR_HT_N 1024u
#endif
#ifndef KIR_NSG
#define KIR_NSG 3u
#endif
#ifndef KIR_HIST_BINS
#define KIR_HIST_BINS 256u
#endif
#ifndef KIR_CLS_N_EXPR
#define KIR_CLS_N_EXPR ((KS <= 6u) ? 1024u : ((KS <= 10u) ? (1u << (24u - 2u * KS)) : 1u))
#endif
#ifndef KIR_SORT_UNROLL
#define KIR_SORT_UNROLL _Pragma("clang loop unroll(full)")
#endif
#ifndef KIR_SORT_SLOW_UNROLL
#define KIR_SORT_SLOW_UNROLL
#endif

constant uint KS = KIR_KS;
constant uint NW = KIR_NW;
constant uint BEAM = KIR_BEAM;
constant uint CAND = 4u * BEAM;
constant uint BRANCH_N = 1u << KS;
constant uint HALF_N = BRANCH_N / 2u;
constant uint WC = (64u * KS + 31u) / 32u;
constant uint STATE_MASK = (1u << (24u - KS)) - 1u;
constant uint CLS_N = KIR_CLS_N_EXPR;
constant uint CLS_MASK = CLS_N - 1u;
constant uint HIST_BINS = KIR_HIST_BINS;
constant uint FINITE_MAX = 0x7F7FFFFFu;
constant uint K0[4] = {0x9C08B7u, 0x21C301u, 0xBE79B1u, 0x93FDEDu};

// Sort element: c = cost bits, sm = state << MW | meta. state needs
// 24 - KS bits and meta 7 + KS bits, so sm always fits 31 bits. Invalid
// candidates (state 0xFFFFFFFF, cost +inf) are stored as state STATE_MASK;
// they still order after every finite-cost entry, keep cost +inf through
// dedup, and are skipped by the next step (cost >= 1e29).
constant uint MW = 7u + KS;
constant uint META_MASK = (1u << MW) - 1u;

constant uint S32_BEAM = KIR_BEAM;
constant uint S32_HT_N = KIR_HT_N;
constant uint S32_HT_MASK = S32_HT_N - 1u;
constant uint S32_NSG = KIR_NSG;
constant uint S32_S_PER_LANE = S32_BEAM / 32u;
constant uint S32_C_PER_LANE = 4u * S32_S_PER_LANE;

static inline uint meta_pack(uint prev, uint branch) {
    return (prev & 0x7Fu) | ((branch & 0xFFFu) << 7);
}
static inline uint meta_prev(uint meta) { return meta & 0x7Fu; }
static inline uint meta_branch(uint meta) { return (meta >> 7) & 0xFFFu; }
static inline uint key_state(uint64_t key) { return (uint)(key >> 32); }
static inline float key_cost(uint64_t key) { return as_type<float>((uint)key); }
static inline uint64_t key_make(uint state, float cost) {
    return ((uint64_t)state << 32) | (uint)as_type<uint>(cost);
}
static inline uint sm_make(uint state, uint meta) { return ((state & STATE_MASK) << MW) | meta; }
static inline uint sm_state(uint sm) { return sm >> MW; }
static inline uint sm_meta(uint sm) { return sm & META_MASK; }

// Compute the tail-biting closing constraint mask/value for pass 1.
static inline void kir_closing_mask(uint t, uint pass, uint start_state,
                                    thread uint& req_mask, thread uint& req_val) {
    req_mask = 0u;
    req_val = 0u;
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
}

// Assemble the 24-bit sliding window ending at step `step` from s_win[64].
static inline uint kir_assemble_win(uint step, threadgroup const ushort* s_win) {
    uint win = 0u;
    for (int k = 3; k >= 0; k--) {
        const uint st = (step + 64u - (uint)k) & 63u;
        win = (win << KS) | (uint)s_win[st];
    }
    return win & 0xFFFFFFu;
}

// Pack MSB-first coarse branch word `w_idx` from s_win[64].
static inline uint kir_pack_coarse_word(uint w_idx, threadgroup const ushort* s_win) {
    uint cw = 0u;
    for (uint bit = 0u; bit < 32u; bit++) {
        const uint pos = w_idx * 32u + bit;
        if (pos >= 64u * KS) break;
        const uint st = pos / KS;
        const uint j = pos % KS;
        const uint b = ((uint)s_win[st] >> (KS - 1u - j)) & 1u;
        cw |= b << (31u - bit);
    }
    return cw;
}

// Shared u24_tri LUT evaluators (PAIRWISE matches k2p5 rounding order).
template <bool PAIRWISE>
static inline float kir_tri_eval_lut(uint a, threadgroup const float* s_d) {
    const uint hi = (a >> 4u) & 0x0F0F0F0Fu;
    const uint lo = a & 0x0F0F0F0Fu;
    const uint u = (hi + 0x0F0F0F0Fu) - lo;
    const float d0 = s_d[u & 0x1Fu];
    const float d1 = s_d[32u + ((u >> 8u) & 0x1Fu)];
    const float d2 = s_d[64u + ((u >> 16u) & 0x1Fu)];
    const float d3 = s_d[96u + (u >> 24u)];
    if (PAIRWISE) {
        return ((d0 * d0 + d1 * d1) + d2 * d2) + d3 * d3;
    }
    float err = d0 * d0;
    err += d1 * d1;
    err += d2 * d2;
    err += d3 * d3;
    return err;
}

static inline float kir_tri_eval_lut_sq(uint a, threadgroup const float* s_d2) {
    const uint hi = (a >> 4u) & 0x0F0F0F0Fu;
    const uint lo = a & 0x0F0F0F0Fu;
    const uint u = (hi + 0x0F0F0F0Fu) - lo;
    const float e0 = s_d2[u & 0x1Fu];
    const float e1 = s_d2[32u + ((u >> 8u) & 0x1Fu)];
    const float e2 = s_d2[64u + ((u >> 16u) & 0x1Fu)];
    const float e3 = s_d2[96u + (u >> 24u)];
    return (e0 + e1) + (e2 + e3);
}

// ---------------------------------------------------------------------------
// 256-thread bitonic sort, dedup, backtrace, and fast histogram pruning.
// ---------------------------------------------------------------------------

#if KIR_KS <= 9
#define KIR_BT_DECL threadgroup ushort s_bt[64 * BEAM];
#define KIR_BT_PARAMS threadgroup ushort* s_bt
#define KIR_BT_ARGS s_bt
#else
#define KIR_BT_DECL \
    threadgroup uchar s_prev[64 * BEAM]; \
    threadgroup ushort s_br[64 * BEAM];
#define KIR_BT_PARAMS threadgroup uchar* s_prev, threadgroup ushort* s_br
#define KIR_BT_ARGS s_prev, s_br
#endif

static inline void kir_bt_store(uint t, uint slot, uint mt, KIR_BT_PARAMS) {
#if KIR_KS <= 9
    s_bt[t * BEAM + slot] = (ushort)mt;
#else
    s_prev[t * BEAM + slot] = (uchar)meta_prev(mt);
    s_br[t * BEAM + slot] = (ushort)meta_branch(mt);
#endif
}

static inline void kir_bt_trace(threadgroup ushort* s_win, KIR_BT_PARAMS) {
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

// Same predicate as the original 64-bit key compare: lexicographic
// (state, cost bits) for the state sort, float cost for the cost sort.
template <bool BY_COST>
static inline bool el_is_gt(uint oc, uint osm, uint tc, uint tsm) {
    if (BY_COST) return as_type<float>(oc) > as_type<float>(tc);
    const uint so = sm_state(osm);
    const uint st = sm_state(tsm);
    return (so > st) || (so == st && oc > tc);
}

// One compare/swap stage of the 512-way bitonic network for element `idx`.
template <bool BY_COST>
static inline void lane_cx(thread uint& c, thread uint& sm, uint idx,
                           uint j, uint k, ushort lane_mask) {
    const uint pc = simd_shuffle_xor(c, lane_mask);
    const uint psm = simd_shuffle_xor(sm, lane_mask);
    const bool owner = ((idx & j) == 0u);
    const bool up = ((idx & k) == 0u);
    const uint lc = owner ? c : pc;
    const uint lsm = owner ? sm : psm;
    const uint hc = owner ? pc : c;
    const uint hsm = owner ? psm : sm;
    const bool gt = el_is_gt<BY_COST>(lc, lsm, hc, hsm);
    const bool sw = (gt == up);
    c = sw ? pc : c;
    sm = sw ? psm : sm;
}

// Transposed layout T index for thread `tid`, half `h`.
static inline uint sort_idx_t(uint tid, uint h) {
    const uint lane = tid & 31u;
    return (h << 8u) | ((lane & 3u) << 6u) | ((lane >> 2u) & 7u) | ((tid >> 5u) << 3u);
}

template <bool BY_COST>
static inline void reg_cx(thread uint& c0, thread uint& s0, thread uint& c1, thread uint& s1,
                          uint lo_idx, uint k) {
    const bool up = ((lo_idx & k) == 0u);
    const bool gt = el_is_gt<BY_COST>(c0, s0, c1, s1);
    if (gt == up) {
        const uint tc = c0; c0 = c1; c1 = tc;
        const uint ts = s0; s0 = s1; s1 = ts;
    }
}

static inline void to_pair_layout(thread uint& c0, thread uint& s0, thread uint& c1, thread uint& s1,
                                  threadgroup uint* s_c, threadgroup uint* s_sm, uint tid) {
    s_c[tid] = c0;
    s_c[tid + 256u] = c1;
    s_sm[tid] = s0;
    s_sm[tid + 256u] = s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    c0 = s_c[2u * tid];
    c1 = s_c[2u * tid + 1u];
    s0 = s_sm[2u * tid];
    s1 = s_sm[2u * tid + 1u];
}

#define KIR_DEFINE_SORT512(NAME, UNROLL_PRAGMA)                                          \
    template <bool BY_COST, bool TOP>                                                    \
    static void NAME(thread uint& c0, thread uint& s0, thread uint& c1, thread uint& s1, \
                     threadgroup uint* s_c, threadgroup uint* s_sm, uint tid) {          \
        const uint e0 = 2u * tid;                                                        \
        const uint e1 = e0 + 1u;                                                         \
        const uint t0 = sort_idx_t(tid, 0u);                                             \
        const uint t1 = t0 + 256u;                                                       \
        UNROLL_PRAGMA                                                                    \
        for (uint k = 2u; k <= CAND; k <<= 1) {                                          \
            const bool top = TOP && (k == CAND);                                         \
            uint j = k >> 1;                                                             \
            if (j >= 64u) {                                                              \
                s_c[e0] = c0; s_c[e1] = c1;                                              \
                s_sm[e0] = s0; s_sm[e1] = s1;                                            \
                threadgroup_barrier(mem_flags::mem_threadgroup);                         \
                c0 = s_c[t0]; c1 = s_c[t1];                                              \
                s0 = s_sm[t0]; s1 = s_sm[t1];                                            \
                if (j == 256u) {                                                         \
                    reg_cx<BY_COST>(c0, s0, c1, s1, t0, k);                              \
                    j >>= 1;                                                             \
                }                                                                        \
                UNROLL_PRAGMA                                                            \
                for (; j >= 64u; j >>= 1) {                                              \
                    lane_cx<BY_COST>(c0, s0, t0, j, k, (ushort)(j >> 6u));               \
                    if (!top) lane_cx<BY_COST>(c1, s1, t1, j, k, (ushort)(j >> 6u));     \
                }                                                                        \
                s_c[t0] = c0; s_sm[t0] = s0;                                             \
                if (!top) { s_c[t1] = c1; s_sm[t1] = s1; }                               \
                threadgroup_barrier(mem_flags::mem_threadgroup);                         \
                c0 = s_c[e0]; c1 = s_c[e1];                                              \
                s0 = s_sm[e0]; s1 = s_sm[e1];                                            \
            }                                                                            \
            if (!top || tid < BEAM / 2u) {                                               \
                UNROLL_PRAGMA                                                            \
                for (; j >= 2u; j >>= 1) {                                               \
                    lane_cx<BY_COST>(c0, s0, e0, j, k, (ushort)(j >> 1u));               \
                    lane_cx<BY_COST>(c1, s1, e1, j, k, (ushort)(j >> 1u));               \
                }                                                                        \
                reg_cx<BY_COST>(c0, s0, c1, s1, e0, k);                                  \
            }                                                                            \
        }                                                                                \
    }

KIR_DEFINE_SORT512(sort512, KIR_SORT_UNROLL)
KIR_DEFINE_SORT512(sort512_slow, KIR_SORT_SLOW_UNROLL)
#undef KIR_DEFINE_SORT512

static inline bool place_ranked(uint c, uint sm, uint bin, uint idx, uint t, uint pass,
                                threadgroup uint* s_c, threadgroup uint* s_sm,
                                threadgroup const uint* s_off, threadgroup atomic_uint* s_hist,
                                KIR_BT_PARAMS) {
    const uint lo = s_off[bin];
    const uint m = atomic_load_explicit(&s_hist[bin], memory_order_relaxed);
    const uint me = lo + idx;
    uint r = 0u;
    bool tie = false;
    for (uint j = 0u; j < m; j++) {
        const uint x = s_c[256u + lo + j];
        r += (x < c) ? 1u : 0u;
        tie |= (x == c) && (lo + j != me);
    }
    const uint p = lo + r;
    tie = tie && p < 128u;
    if (p < 128u) {
        s_c[p] = c;
        s_sm[p] = sm;
        if (pass == 1u) {
            kir_bt_store(t, p, sm & META_MASK, KIR_BT_ARGS);
        }
    }
    return tie;
}

static inline void dedup_states(thread uint& c0, uint s0, thread uint& c1, uint s1,
                                threadgroup uint* s_edge, uint tid) {
    const uint lane = tid & 31u;
    const uint w = tid >> 5u;
    const uint st_a = sm_state(s0);
    const uint st_b = sm_state(s1);
    const uint up_b = simd_shuffle_up(st_b, (ushort)1);
    if (lane == 31u) s_edge[w] = st_b;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool dup_a = false;
    if (lane != 0u) {
        dup_a = (st_a == up_b);
    } else if (w > 0u) {
        dup_a = (st_a == s_edge[w - 1u]);
    }
    if (dup_a) c0 = 0x7F800000u;
    if (st_b == st_a) c1 = 0x7F800000u;
}

template <bool USE_SLOW>
static inline void kir_tg_sort_dedup_store(thread uint& ca, thread uint& sa,
                                           thread uint& cb, thread uint& sb,
                                           threadgroup uint* s_c, threadgroup uint* s_sm,
                                           threadgroup uint* s_edge,
                                           uint tid, uint t, uint pass,
                                           KIR_BT_PARAMS) {
    to_pair_layout(ca, sa, cb, sb, s_c, s_sm, tid);
    if (USE_SLOW) {
        sort512_slow<false, false>(ca, sa, cb, sb, s_c, s_sm, tid);
        dedup_states(ca, sa, cb, sb, s_edge, tid);
        sort512_slow<true, true>(ca, sa, cb, sb, s_c, s_sm, tid);
    } else {
        sort512<false, false>(ca, sa, cb, sb, s_c, s_sm, tid);
        dedup_states(ca, sa, cb, sb, s_edge, tid);
        sort512<true, true>(ca, sa, cb, sb, s_c, s_sm, tid);
    }
    if (tid < BEAM / 2u) {
        const uint e = 2u * tid;
        s_c[e] = ca;
        s_sm[e] = sa;
        s_c[e + 1u] = cb;
        s_sm[e + 1u] = sb;
        if (pass == 1u) {
            kir_bt_store(t, e, sm_meta(sa), KIR_BT_ARGS);
            kir_bt_store(t, e + 1u, sm_meta(sb), KIR_BT_ARGS);
        }
    }
}

#if KIR_KS <= 10
template <uint HIST_BINS_V>
static inline void kir_tg_fast_prune_step(thread uint& ca, thread uint& sa,
                                          thread uint& cb, thread uint& sb,
                                          uint64_t cur_key, uint base,
                                          uint tid, uint t, uint pass,
                                          threadgroup uint* s_c, threadgroup uint* s_sm,
                                          threadgroup uint* s_edge,
                                          threadgroup atomic_uint* s_head,
                                          threadgroup uchar* s_next,
                                          threadgroup uint& s_flag,
                                          threadgroup atomic_uint* s_hist,
                                          threadgroup uint* s_off,
                                          threadgroup uint* s_tot,
                                          threadgroup uint& s_B,
                                          KIR_BT_PARAMS) {
    bool slow = (t == 0u);
    if (!slow) {
        const uint pi = tid >> 1u;
        const uint hsel = tid & 1u;
        const uint ps = key_state(cur_key);
        const float pc = key_cost(cur_key);
        const uint tag = pass * 64u + t + 1u;
        s_c[tid] = ca;
        s_c[tid + 256u] = cb;
        s_sm[tid] = sa;
        s_sm[tid + 256u] = sb;
        const bool live = pc < 1e29f;
        const uint cls = ps & CLS_MASK;
        if (hsel == 0u && live) {
            const uint prev = atomic_exchange_explicit(&s_head[cls], (tag << 8u) | pi,
                                                       memory_order_relaxed);
            s_next[pi] = ((prev >> 8u) == tag) ? (uchar)(prev & 0xFFu) : (uchar)0xFFu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool tie = (ca > 0x7F800000u) || (cb > 0x7F800000u);
        bool dup_a = false, dup_b = false;
        if (live && (ca <= FINITE_MAX || cb <= FINITE_MAX)) {
            const uint sta = sm_state(sa), stb = sm_state(sb);
            uint h = atomic_load_explicit(&s_head[cls], memory_order_relaxed) & 0xFFu;
            for (uint it = 0u; it < BEAM && h != 0xFFu; it++) {
                if (h != pi) {
                    const uint i0 = 2u * h + hsel;
                    const uint i1 = i0 + 256u;
                    const uint xs0 = sm_state(s_sm[i0]), xs1 = sm_state(s_sm[i1]);
                    const uint xc0 = s_c[i0], xc1 = s_c[i1];
                    if (xs0 == sta) dup_a |= xc0 < ca;
                    if (xs1 == sta) dup_a |= xc1 < ca;
                    if (xs0 == stb) dup_b |= xc0 < cb;
                    if (xs1 == stb) dup_b |= xc1 < cb;
                }
                h = (uint)s_next[h];
            }
        }
        if (HIST_BINS_V == 256u || tid < HIST_BINS_V) {
            atomic_store_explicit(&s_hist[tid], 0u, memory_order_relaxed);
        }
        if (tie) s_flag = tag;
        {
            const uint ma = (!dup_a && ca <= FINITE_MAX) ? ca : 0u;
            const uint mb = (!dup_b && cb <= FINITE_MAX) ? cb : 0u;
            const uint sm_max = simd_max(max(ma, mb));
            if ((tid & 31u) == 0u) s_tot[tid >> 5u] = sm_max;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint cmax = 0u;
        for (uint i = 0u; i < 8u; i++) cmax = max(cmax, s_tot[i]);
        const uint fca = dup_a ? 0x7F800000u : ca;
        const uint fcb = dup_b ? 0x7F800000u : cb;
        const uint span = (cmax > base) ? (cmax - base) : 0u;
        const uint bin_shift_log = (HIST_BINS_V == 256u) ? 8u : 7u;
        const uint sh = (span >> bin_shift_log) == 0u ? 0u : 32u - clz(span >> bin_shift_log);
        const bool fa = fca <= FINITE_MAX, fb = fcb <= FINITE_MAX;
        const uint bin_a = fa ? min((fca - base) >> sh, HIST_BINS_V - 1u) : HIST_BINS_V;
        const uint bin_b = fb ? min((fcb - base) >> sh, HIST_BINS_V - 1u) : HIST_BINS_V;
        uint ia = 0u, ib = 0u;
        if (fa) ia = atomic_fetch_add_explicit(&s_hist[bin_a], 1u, memory_order_relaxed);
        if (fb) ib = atomic_fetch_add_explicit(&s_hist[bin_b], 1u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint lane = tid & 31u;
        const uint w = tid >> 5u;
        const uint cnt = (HIST_BINS_V == 256u || tid < HIST_BINS_V)
            ? atomic_load_explicit(&s_hist[tid], memory_order_relaxed) : 0u;
        const uint ex = simd_prefix_exclusive_sum(cnt);
        const uint sgt = simd_sum(cnt);
        if (lane == 0u) s_tot[w] = sgt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint before = 0u, total = 0u;
        for (uint i = 0u; i < 8u; i++) {
            const uint x = s_tot[i];
            total += x;
            before += (i < w) ? x : 0u;
        }
        const uint off = before + ex;
        if (HIST_BINS_V == 256u || tid < HIST_BINS_V) {
            s_off[tid] = off;
            if (cnt != 0u && off < BEAM && off + cnt >= BEAM) s_B = tid;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint B = (total >= BEAM) ? s_B : (HIST_BINS_V - 1u);
        const uint n = (total >= BEAM)
            ? s_off[B] + atomic_load_explicit(&s_hist[B], memory_order_relaxed) : total;
        if (n > 256u) {
            slow = true;
        } else {
            if (bin_a <= B) {
                const uint p = s_off[bin_a] + ia;
                s_c[256u + p] = fca;
                s_sm[256u + p] = sa;
            }
            if (bin_b <= B) {
                const uint p = s_off[bin_b] + ib;
                s_c[256u + p] = fcb;
                s_sm[256u + p] = sb;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            bool tq = false;
            if (bin_a <= B) tq |= place_ranked(fca, sa, bin_a, ia, t, pass, s_c, s_sm, s_off, s_hist, KIR_BT_ARGS);
            if (bin_b <= B) tq |= place_ranked(fcb, sb, bin_b, ib, t, pass, s_c, s_sm, s_off, s_hist, KIR_BT_ARGS);
            if (tid >= n && tid < BEAM) s_c[tid] = 0x7F800000u;
            if (tq) s_flag = tag;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            slow = (s_flag == tag);
            if (slow) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (slow) {
        kir_tg_sort_dedup_store<true>(ca, sa, cb, sb, s_c, s_sm, s_edge, tid, t, pass, KIR_BT_ARGS);
    }
}
#endif

// ---------------------------------------------------------------------------
// simd32 (one 32-lane simdgroup per tile) shared helpers.
// ---------------------------------------------------------------------------

#define KIR_S32_T0_EVAL(EVAL_EXPR)                                                             \
    do {                                                                                       \
        const uint reps = BRANCH_N / 32u;                                                      \
        const uint base_win = (start_state & STATE_MASK) << KS;                                \
        if (reps <= S32_C_PER_LANE) {                                                          \
            for (uint k = 0u; k < reps; k++) {                                                 \
                const uint branch = (k << 5u) | lane;                                          \
                if ((branch & req_mask) == req_val) {                                          \
                    const uint win = (base_win | branch) & 0xFFFFFFu;                          \
                    cc[k] = as_type<uint>(EVAL_EXPR);                                          \
                    sm[k] = sm_make(win & STATE_MASK, meta_pack(0u, branch));                  \
                }                                                                              \
            }                                                                                  \
        } else {                                                                               \
            uint filled = 0u;                                                                  \
            float worst_c = inf;                                                               \
            uint worst_k = 0u;                                                                 \
            for (uint k = 0u; k < reps; k++) {                                                 \
                const uint branch = (k << 5u) | lane;                                          \
                if ((branch & req_mask) != req_val) continue;                                  \
                const uint win = (base_win | branch) & 0xFFFFFFu;                              \
                const float c_val = (EVAL_EXPR);                                               \
                const uint cand_sm = sm_make(win & STATE_MASK, meta_pack(0u, branch));         \
                if (filled < S32_C_PER_LANE) {                                                 \
                    cc[filled] = as_type<uint>(c_val);                                         \
                    sm[filled] = cand_sm;                                                      \
                    filled++;                                                                  \
                    if (filled == S32_C_PER_LANE) {                                            \
                        worst_c = -1.0f;                                                       \
                        for (uint i = 0u; i < S32_C_PER_LANE; i++) {                           \
                            const float ci = as_type<float>(cc[i]);                            \
                            if (ci > worst_c) { worst_c = ci; worst_k = i; }                   \
                        }                                                                      \
                    }                                                                          \
                } else if (c_val < worst_c) {                                                  \
                    cc[worst_k] = as_type<uint>(c_val);                                        \
                    sm[worst_k] = cand_sm;                                                     \
                    worst_c = -1.0f;                                                           \
                    for (uint i = 0u; i < S32_C_PER_LANE; i++) {                               \
                        const float ci = as_type<float>(cc[i]);                                \
                        if (ci > worst_c) { worst_c = ci; worst_k = i; }                       \
                    }                                                                          \
                }                                                                              \
            }                                                                                  \
        }                                                                                      \
    } while (0)

// Shared t > 0 branch expansion for u24_tri (k2p5 and f1_k2p75).
static inline void kir_s32_expand_tri(uint lane, uint k0, uint req_mask, uint req_val,
                                      float inf, threadgroup const float* s_d2,
                                      thread const uint* beam_c, thread const uint* beam_sm,
                                      thread uint* cc, thread uint* sm) {
    _Pragma("clang loop unroll(full)")
    for (uint s_idx = 0u; s_idx < S32_S_PER_LANE; s_idx++) {
        const uint pi = lane + s_idx * 32u;
        const float pc = as_type<float>(beam_c[s_idx]);
        if (pc < 1e29f) {
            const uint ps = sm_state(beam_sm[s_idx]);
            const uint base_win = (ps << KS) & 0xFFFFFFu;
            _Pragma("clang loop unroll(full)")
            for (uint h = 0u; h < 2u; h++) {
                const uint b_start = h * HALF_N;
                uint a = (base_win + b_start) * k0;
                float e0 = inf, e1 = inf;
                uint b0 = 0xFFFFFFFFu, b1 = 0xFFFFFFFFu;
                if (req_mask == 0u) {
                    for (uint b = 0u; b < HALF_N; b += 2u, a += 2u * k0) {
                        const float ea = kir_tri_eval_lut_sq(a, s_d2);
                        if (ea < e1) {
                            const uint br0 = b_start + b;
                            if (ea < e0) { e1 = e0; b1 = b0; e0 = ea; b0 = br0; }
                            else { e1 = ea; b1 = br0; }
                        }
                        const float eb = kir_tri_eval_lut_sq(a + k0, s_d2);
                        if (eb < e1) {
                            const uint br1 = b_start + b + 1u;
                            if (eb < e0) { e1 = e0; b1 = b0; e0 = eb; b0 = br1; }
                            else { e1 = eb; b1 = br1; }
                        }
                    }
                } else {
                    for (uint b = 0u; b < HALF_N; b++, a += k0) {
                        const uint branch = b_start + b;
                        if ((branch & req_mask) != req_val) continue;
                        const float ea = kir_tri_eval_lut_sq(a, s_d2);
                        if (ea < e1) {
                            if (ea < e0) { e1 = e0; b1 = b0; e0 = ea; b0 = branch; }
                            else { e1 = ea; b1 = branch; }
                        }
                    }
                }
                const uint out_base = s_idx * 4u + h * 2u;
                if (b0 != 0xFFFFFFFFu) {
                    cc[out_base] = as_type<uint>(pc + e0);
                    sm[out_base] = sm_make((base_win | b0) & STATE_MASK, meta_pack(pi, b0));
                }
                if (b1 != 0xFFFFFFFFu) {
                    cc[out_base + 1u] = as_type<uint>(pc + e1);
                    sm[out_base + 1u] = sm_make((base_win | b1) & STATE_MASK, meta_pack(pi, b1));
                }
            }
        }
    }
}

// Lock-free tagged hash dedup + 64-bin fused Top-K beam update for simd32.
// Kept as a macro so the compiler preserves direct register/alloca layout for
// cc[16]/sm[16]/beam_c[4]/beam_sm[4] and scopes tie_c/tie_sm inside the
// overflow branch (matching standalone kernel codegen on Apple AGX).
#define KIR_S32_DEDUP_SELECT_STORE(LANE, T, PASS, TAG_SEQ, CC, SM, BEAM_C, BEAM_SM,     \
                                   S_D2, S_BEAM_C, S_BEAM_SM, HIST, HT_ST, HT_MIN, BT)  \
    do {                                                                                 \
        if ((TAG_SEQ) >= 16383u) {                                                       \
            for (uint _i = (LANE); _i < S32_HT_N; _i += 32u) {                           \
                atomic_store_explicit(&(HT_ST)[_i], 0u, memory_order_relaxed);           \
            }                                                                            \
            simdgroup_barrier(mem_flags::mem_threadgroup);                               \
            (TAG_SEQ) = 1u;                                                              \
        }                                                                                \
        const uint _tag = (TAG_SEQ)++;                                                   \
        ushort _slot[16];                                                                \
        _Pragma("clang loop unroll(full)")                                               \
        for (uint _k = 0u; _k < S32_C_PER_LANE; _k++) {                                  \
            _slot[_k] = 0xFFFFu;                                                         \
            if ((CC)[_k] <= FINITE_MAX) {                                                \
                const uint _st = sm_state((SM)[_k]);                                     \
                const uint _tst = (_tag << 18u) | _st;                                   \
                uint _h = ((_st * 0x9E3779B1u) >> 22u) & S32_HT_MASK;                    \
                for (uint _p = 0u; _p < S32_HT_N; _p++) {                                \
                    uint _cur = atomic_load_explicit(&(HT_ST)[_h], memory_order_relaxed);\
                    if (_cur == _tst) { _slot[_k] = (ushort)_h; break; }                 \
                    if ((_cur >> 18u) != _tag) {                                         \
                        if (atomic_compare_exchange_weak_explicit(                       \
                                &(HT_ST)[_h], &_cur, _tst,                               \
                                memory_order_relaxed, memory_order_relaxed)) {           \
                            atomic_store_explicit(&(HT_MIN)[_h], 0x7F800000u,            \
                                                  memory_order_relaxed);                 \
                            _slot[_k] = (ushort)_h;                                      \
                            break;                                                       \
                        }                                                                \
                        if (_cur == _tst) { _slot[_k] = (ushort)_h; break; }             \
                    }                                                                    \
                    _h = (_h + 1u) & S32_HT_MASK;                                        \
                }                                                                        \
            }                                                                            \
        }                                                                                \
        simdgroup_barrier(mem_flags::mem_threadgroup);                                   \
        _Pragma("clang loop unroll(full)")                                               \
        for (uint _k = 0u; _k < S32_C_PER_LANE; _k++) {                                  \
            if (_slot[_k] != 0xFFFFu) {                                                  \
                atomic_fetch_min_explicit(&(HT_MIN)[_slot[_k]], (CC)[_k],                \
                                          memory_order_relaxed);                         \
            }                                                                            \
        }                                                                                \
        simdgroup_barrier(mem_flags::mem_threadgroup);                                   \
        uint _local_alive = 0u;                                                          \
        uint _lmin = 0x7F800000u;                                                        \
        uint _lmax = 0u;                                                                 \
        _Pragma("clang loop unroll(full)")                                               \
        for (uint _k = 0u; _k < S32_C_PER_LANE; _k++) {                                  \
            if (_slot[_k] != 0xFFFFu) {                                                  \
                const uint _sl = (uint)_slot[_k];                                        \
                const uint _mc = atomic_load_explicit(&(HT_MIN)[_sl],                    \
                                                      memory_order_relaxed);             \
                if ((CC)[_k] == _mc) {                                                   \
                    const uint _tst = (_tag << 18u) | sm_state((SM)[_k]);                \
                    uint _exp = _tst;                                                    \
                    bool _won = false;                                                   \
                    while (_exp == _tst) {                                               \
                        if (atomic_compare_exchange_weak_explicit(                       \
                                &(HT_ST)[_sl], &_exp, 0u,                                \
                                memory_order_relaxed, memory_order_relaxed)) {           \
                            _won = true;                                                 \
                            break;                                                       \
                        }                                                                \
                    }                                                                    \
                    if (_won) {                                                          \
                        _local_alive++;                                                  \
                        _lmin = min(_lmin, (CC)[_k]);                                    \
                        _lmax = max(_lmax, (CC)[_k]);                                    \
                        continue;                                                        \
                    }                                                                    \
                }                                                                        \
                (CC)[_k] = 0x7F800000u;                                                  \
            }                                                                            \
        }                                                                                \
        const uint _total_alive = simd_sum(_local_alive);                                \
        if (_total_alive <= S32_BEAM) {                                                  \
            uint _out_p = simd_prefix_exclusive_sum(_local_alive);                       \
            _Pragma("clang loop unroll(full)")                                           \
            for (uint _k = 0u; _k < S32_C_PER_LANE; _k++) {                              \
                if ((CC)[_k] <= FINITE_MAX) {                                            \
                    (S_BEAM_C)[_out_p] = (CC)[_k];                                       \
                    (S_BEAM_SM)[_out_p] = (SM)[_k];                                      \
                    _out_p++;                                                            \
                }                                                                        \
            }                                                                            \
            simdgroup_barrier(mem_flags::mem_threadgroup);                               \
            for (uint _si = 0u; _si < S32_S_PER_LANE; _si++) {                           \
                const uint _bi = (LANE) + _si * 32u;                                     \
                if (_bi >= _total_alive) {                                               \
                    (S_BEAM_C)[_bi] = 0x7F800000u;                                       \
                    (S_BEAM_SM)[_bi] = sm_make(STATE_MASK, 0u);                          \
                }                                                                        \
            }                                                                            \
        } else {                                                                         \
            threadgroup uint* _tie_c = (threadgroup uint*)(S_D2);                        \
            threadgroup uint* _tie_sm = _tie_c + 64u;                                    \
            uint _cmin = simd_min(_lmin);                                                \
            uint _cmax = simd_max(_lmax);                                                \
            uint _wbase = 0u;                                                            \
            uint _rem = S32_BEAM;                                                        \
            for (uint _iter = 0u; _iter < 6u && _rem > 0u; _iter++) {                    \
                if (_cmin == _cmax) {                                                    \
                    uint _lcnt = 0u;                                                     \
                    _Pragma("clang loop unroll(full)")                                   \
                    for (uint _k = 0u; _k < S32_C_PER_LANE; _k++) {                      \
                        if ((CC)[_k] <= FINITE_MAX) _lcnt++;                             \
                    }                                                                    \
                    uint _off = simd_prefix_exclusive_sum(_lcnt);                        \
                    _Pragma("clang loop unroll(full)")                                   \
                    for (uint _k = 0u; _k < S32_C_PER_LANE; _k++) {                      \
                        if ((CC)[_k] <= FINITE_MAX) {                                    \
                            if (_off < _rem) {                                           \
                                (S_BEAM_C)[_wbase + _off] = (CC)[_k];                    \
                                (S_BEAM_SM)[_wbase + _off] = (SM)[_k];                   \
                            }                                                            \
                            _off++;                                                      \
                        }                                                                \
                    }                                                                    \
                    _rem = 0u;                                                           \
                    break;                                                               \
                }                                                                        \
                const uint _span = _cmax - _cmin;                                        \
                const uint _sh = (_span >> 6u) == 0u ? 0u : (32u - clz(_span >> 6u));    \
                atomic_store_explicit(&(HIST)[(LANE)], 0u, memory_order_relaxed);        \
                atomic_store_explicit(&(HIST)[(LANE) + 32u], 0u, memory_order_relaxed);  \
                simdgroup_barrier(mem_flags::mem_threadgroup);                           \
                uchar _bins[16];                                                         \
                _Pragma("clang loop unroll(full)")                                       \
                for (uint _k = 0u; _k < S32_C_PER_LANE; _k++) {                          \
                    if ((CC)[_k] <= FINITE_MAX) {                                        \
                        const uint _bin = min(((CC)[_k] - _cmin) >> _sh, 63u);           \
                        _bins[_k] = (uchar)_bin;                                         \
                        atomic_fetch_add_explicit(&(HIST)[_bin], 1u,                     \
                                                  memory_order_relaxed);                 \
                    } else {                                                             \
                        _bins[_k] = 64u;                                                 \
                    }                                                                    \
                }                                                                        \
                simdgroup_barrier(mem_flags::mem_threadgroup);                           \
                const uint _c0 = atomic_load_explicit(&(HIST)[(LANE)],                   \
                                                      memory_order_relaxed);             \
                const uint _c1 = atomic_load_explicit(&(HIST)[(LANE) + 32u],             \
                                                      memory_order_relaxed);             \
                const uint _sum0 = simd_sum(_c0);                                        \
                const uint _off0 = simd_prefix_exclusive_sum(_c0);                       \
                const uint _off1 = _sum0 + simd_prefix_exclusive_sum(_c1);               \
                const bool _is_B0 = (_c0 != 0u) && (_off0 < _rem) && (_off0 + _c0 >= _rem); \
                const bool _is_B1 = (_c1 != 0u) && (_off1 < _rem) && (_off1 + _c1 >= _rem); \
                const uint _m0 = (uint)(simd_vote::vote_t)simd_ballot(_is_B0);           \
                const uint _m1 = (uint)(simd_vote::vote_t)simd_ballot(_is_B1);           \
                const uint _B = (_m0 != 0u) ? (uint)ctz(_m0) : (32u + (uint)ctz(_m1));   \
                const uint _base_B = (_B < 32u)                                          \
                    ? simd_shuffle(_off0, (ushort)_B)                                    \
                    : simd_shuffle(_off1, (ushort)(_B - 32u));                           \
                const uint _cnt_B = (_B < 32u)                                           \
                    ? simd_shuffle(_c0, (ushort)_B)                                      \
                    : simd_shuffle(_c1, (ushort)(_B - 32u));                             \
                uint _local_lt = 0u, _local_eq = 0u;                                     \
                _Pragma("clang loop unroll(full)")                                       \
                for (uint _k = 0u; _k < S32_C_PER_LANE; _k++) {                          \
                    if ((uint)_bins[_k] < _B) _local_lt++;                               \
                    else if ((uint)_bins[_k] == _B) _local_eq++;                         \
                }                                                                        \
                uint _out_lt = _wbase + simd_prefix_exclusive_sum(_local_lt);            \
                _Pragma("clang loop unroll(full)")                                       \
                for (uint _k = 0u; _k < S32_C_PER_LANE; _k++) {                          \
                    if ((uint)_bins[_k] < _B) {                                          \
                        (S_BEAM_C)[_out_lt] = (CC)[_k];                                  \
                        (S_BEAM_SM)[_out_lt] = (SM)[_k];                                 \
                        _out_lt++;                                                       \
                        (CC)[_k] = 0x7F800000u;                                          \
                    } else if ((uint)_bins[_k] > _B) {                                   \
                        (CC)[_k] = 0x7F800000u;                                          \
                    }                                                                    \
                }                                                                        \
                _wbase += _base_B;                                                       \
                _rem -= _base_B;                                                         \
                if (_cnt_B <= 64u) {                                                     \
                    uint _tie_p = simd_prefix_exclusive_sum(_local_eq);                  \
                    _Pragma("clang loop unroll(full)")                                   \
                    for (uint _k = 0u; _k < S32_C_PER_LANE; _k++) {                      \
                        if ((uint)_bins[_k] == _B) {                                     \
                            _tie_c[_tie_p] = (CC)[_k];                                   \
                            _tie_sm[_tie_p] = (SM)[_k];                                  \
                            _tie_p++;                                                    \
                        }                                                                \
                    }                                                                    \
                    simdgroup_barrier(mem_flags::mem_threadgroup);                       \
                    for (uint _j = (LANE); _j < _cnt_B; _j += 32u) {                     \
                        const uint _my_c = _tie_c[_j];                                   \
                        uint _r = 0u;                                                    \
                        for (uint _m = 0u; _m < _cnt_B; _m++) {                          \
                            const uint _oc = _tie_c[_m];                                 \
                            if (_oc < _my_c || (_oc == _my_c && _m < _j)) _r++;          \
                        }                                                                \
                        if (_r < _rem) {                                                 \
                            (S_BEAM_C)[_wbase + _r] = _my_c;                             \
                            (S_BEAM_SM)[_wbase + _r] = _tie_sm[_j];                      \
                        }                                                                \
                    }                                                                    \
                    _rem = 0u;                                                           \
                    break;                                                               \
                }                                                                        \
                uint _bmin = 0x7F800000u, _bmax = 0u;                                    \
                _Pragma("clang loop unroll(full)")                                       \
                for (uint _k = 0u; _k < S32_C_PER_LANE; _k++) {                          \
                    if ((CC)[_k] <= FINITE_MAX) {                                        \
                        _bmin = min(_bmin, (CC)[_k]);                                    \
                        _bmax = max(_bmax, (CC)[_k]);                                    \
                    }                                                                    \
                }                                                                        \
                _cmin = simd_min(_bmin);                                                 \
                _cmax = simd_max(_bmax);                                                 \
            }                                                                            \
            if (_rem > 0u) {                                                             \
                uint _lcnt = 0u;                                                         \
                _Pragma("clang loop unroll(full)")                                       \
                for (uint _k = 0u; _k < S32_C_PER_LANE; _k++) {                          \
                    if ((CC)[_k] <= FINITE_MAX) _lcnt++;                                 \
                }                                                                        \
                uint _off = simd_prefix_exclusive_sum(_lcnt);                            \
                _Pragma("clang loop unroll(full)")                                       \
                for (uint _k = 0u; _k < S32_C_PER_LANE; _k++) {                          \
                    if ((CC)[_k] <= FINITE_MAX) {                                        \
                        if (_off < _rem) {                                               \
                            (S_BEAM_C)[_wbase + _off] = (CC)[_k];                        \
                            (S_BEAM_SM)[_wbase + _off] = (SM)[_k];                       \
                        }                                                                \
                        _off++;                                                          \
                    }                                                                    \
                }                                                                        \
            }                                                                            \
        }                                                                                \
        simdgroup_barrier(mem_flags::mem_threadgroup);                                   \
        _Pragma("clang loop unroll(full)")                                               \
        for (uint _si = 0u; _si < S32_S_PER_LANE; _si++) {                               \
            const uint _bi = (LANE) + _si * 32u;                                         \
            (BEAM_C)[_si] = (S_BEAM_C)[_bi];                                             \
            (BEAM_SM)[_si] = (S_BEAM_SM)[_bi];                                           \
            if ((PASS) == 1u) {                                                          \
                (BT)[(T) * S32_BEAM + _bi] = sm_meta((BEAM_SM)[_si]);                    \
            }                                                                            \
        }                                                                                \
    } while (0)

template <bool BARRIER_BEFORE_WIN>
static inline void kir_s32_finish_pass(uint lane, uint pass,
                                       thread const uint* beam_c,
                                       thread const uint* beam_sm,
                                       device const uint* bt_buf,
                                       thread uint& s0_state,
                                       threadgroup ushort* win_buf) {
    uint best_c = 0x7F800000u;
    uint best_st = 0u;
    uint best_idx = 0u;
    for (uint s_idx = 0u; s_idx < S32_S_PER_LANE; s_idx++) {
        if (beam_c[s_idx] < best_c) {
            best_c = beam_c[s_idx];
            best_st = sm_state(beam_sm[s_idx]);
            best_idx = lane + s_idx * 32u;
        }
    }
    const uint gmin_c = simd_min(best_c);
    const uint win_mask = (uint)(simd_vote::vote_t)simd_ballot(best_c == gmin_c);
    const uint win_lane = (uint)ctz(win_mask);
    if (pass == 0u) {
        s0_state = simd_shuffle(best_st, (ushort)win_lane) & STATE_MASK;
    } else {
        if (BARRIER_BEFORE_WIN) simdgroup_barrier(mem_flags::mem_threadgroup);
        uint cur = simd_shuffle(best_idx, (ushort)win_lane);
        if (lane == 0u) {
            for (int t = 63; t >= 0; t--) {
                const uint mt = bt_buf[(uint)t * S32_BEAM + cur];
                win_buf[(uint)t] = (ushort)meta_branch(mt);
                cur = meta_prev(mt);
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

#endif // KIR_VITERBI_U24_COMMON_H
