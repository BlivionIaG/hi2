// HIX2-KIR-METAL: u24_tri_f1_k2p75_d4 (cid 5) top-128 tail-biting Viterbi.
// One 256-thread threadgroup per 16x16 tile. Scalar compute, not NAX.
// Top-128 beam, 512 candidates, matching the CPU reference search.
// Layout: KS=7 coarse bits/step, 1 fine bit per weight (delta=4), 22 words/tile
// (14 MSB-first coarse words + 8 byte-lane LSB-first fine words).
// Saturation fixture (16x256): y[t][i] = (((i + t) & 1) ? 1 : -1) *
// (112 + ((i * 7 + t * 11) % 16)); Metal words/q match CPU scalar cid 5.
#include <metal_stdlib>
using namespace metal;

#ifndef KIR_KS
#define KIR_KS 7u
#endif
#ifndef KIR_NW
#define KIR_NW 22u
#endif
constant uint KS = KIR_KS;
constant uint NW = KIR_NW;
constant uint DELTA = 4u;
constant uint BEAM = 128u;
constant uint CAND = 512u;
constant uint BRANCH_N = 1u << KS;
constant uint HALF_N = BRANCH_N / 2u;
constant uint WC = (64u * KS + 31u) / 32u;
constant uint STATE_MASK = (1u << (24u - KS)) - 1u;
constant uint K0[4] = {0x9C08B7u, 0x21C301u, 0xBE79B1u, 0x93FDEDu};

// Evaluate one 4-weight step with per-weight fine-bit selection matching the
// CPU scalar/KIR path: f = (y > c), tot = clamp(c + delta*(2f-1), -127, 127),
// then squared error. q (optional) receives the chosen weights; fw_out
// (optional) receives the 4-bit mask of chosen fine bits.
// Saturation edge: near +127/-127 the clamp changes which candidate has the
// smaller squared error (e.g. c=126, y=125: CPU picks f=0 -> tot=122, while
// min-error over clamped candidates picks f=1 -> tot=127). Select f from the
// threshold before clamping so words/q match CPU scalar/KIR at the boundary.
static inline float eval_step(uint win, uint k0, threadgroup const float* y,
                              device int8_t* q, uint lane,
                              threadgroup uchar* fw_out) {
    uint a = (win & 0xFFFFFFu) * k0;
    uint hi = (a >> 4) & 0x0F0F0F0Fu;
    uint lo = a & 0x0F0F0F0Fu;
    float err = 0.0f;
    uint fw = 0u;
    for (uint v = 0u; v < 4u; v++) {
        int hv = (int)((hi >> (8u * v)) & 0x0Fu);
        int lv = (int)((lo >> (8u * v)) & 0x0Fu);
        int c = hv - lv;
        int f = (y[v] > (float)c) ? 1 : 0;
        int tot = max(-127, min(127, c + (int)DELTA * (2 * f - 1)));
        if (f != 0) {
            fw |= 1u << v;
        }
        if (q != nullptr) {
            q[lane * 4u + v] = (int8_t)tot;
        }
        float d = (float)tot - y[v];
        err += d * d;
    }
    if (fw_out != nullptr) {
        *fw_out = (uchar)fw;
    }
    return err;
}


// Branch-loop form of eval_step: same per-weight arithmetic, with the
// window product a = (win & 0xFFFFFF) * k0 given and the fine-bit test
// y > (float)c done as an integer compare. c = hv - lv is an integer in
// [-15, 15], so y > c <=> c < thr with thr = ceil(y) clamped to [-16, 16]
// (thr = -16, never true, when y <= -16 or y is NaN). |c +- DELTA| <= 19,
// so the +-127 clamp never applies here.
static inline int4 fine_thresholds(float4 y) {
    int4 thr;
    for (uint v = 0u; v < 4u; v++) {
        thr[v] = (y[v] > -16.0f) ? (int)min(ceil(y[v]), 16.0f) : -16;
    }
    return thr;
}

static inline float eval_prod(uint a, float4 y, int4 thr) {
    const uint hi = (a >> 4) & 0x0F0F0F0Fu;
    const uint lo = a & 0x0F0F0F0Fu;
    float err = 0.0f;
    for (uint v = 0u; v < 4u; v++) {
        const int hv = (int)((hi >> (8u * v)) & 0x0Fu);
        const int lv = (int)((lo >> (8u * v)) & 0x0Fu);
        const int c = hv - lv;
        const int tot = (c < thr[v]) ? c + (int)DELTA : c - (int)DELTA;
        const float d = (float)tot - y[v];
        err += d * d;
    }
    return err;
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
    const uint lc = owner ? c : pc;
    const uint lsm = owner ? sm : psm;
    const uint hc = owner ? pc : c;
    const uint hsm = owner ? psm : sm;
    const bool gt = el_is_gt<BY_COST>(lc, lsm, hc, hsm);
    const bool sw = (gt == up);
    c = sw ? pc : c;
    sm = sw ? psm : sm;
}

// Sort layouts. Pair layout P: thread tid holds elements 2*tid (c0/s0) and
// 2*tid+1 (c1/s1): index bit 0 is the register slot, bits 1..5 the
// simdgroup lane, bits 6..8 the simdgroup. Transposed layout T: bit 8 is
// the register slot, bits 6..7 lane bits 0..1, bits 0..2 lane bits 2..4 and
// bits 3..5 the simdgroup. The j = 1 stages (P) and j = 256 (T) are
// in-register; j = 2..32 (P) and 64..128 (T) are simdgroup shuffles.
static inline uint sort_idx_t(uint tid, uint h) {
    const uint lane = tid & 31u;
    return (h << 8u) | ((lane & 3u) << 6u) | ((lane >> 2u) & 7u) | ((tid >> 5u) << 3u);
}

// Compare/swap of a pair held by one thread: lo has the lower index.
// Same decision as lane_cx makes on both sides of a shuffle pair.
template <bool BY_COST>
static inline void reg_cx(thread uint& c0, thread uint& s0, thread uint& c1, thread uint& s1,
                          uint lo_idx, uint k) {
    const bool up = ((lo_idx & k) == 0u);
    const bool gt = el_is_gt<BY_COST>(c0, s0, c1, s1);
    if (gt == up) {
        const uint tc = c0;
        c0 = c1;
        c1 = tc;
        const uint ts = s0;
        s0 = s1;
        s1 = ts;
    }
}

// Thread tid holds element tid (c0) and tid + 256 (c1) on entry (the
// candidate order of the branch loop) and elements 2*tid, 2*tid+1 on exit.
// The caller orders earlier reads of s_c/s_sm with a barrier.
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

// Register-resident 512-way bitonic sort with the same compare/swap network
// and tie behavior as the original threadgroup-memory sort, in layout P on
// entry and exit. s_c/s_sm are scratch for the P <-> T transposes; each slot
// is read and rewritten by one thread per layout. With TOP, only elements
// 0..BEAM-1 are valid on exit: in the last merge the upper half never moves
// below 256 after j = 256, nor 128..255 below 128 after j = 128, so those
// compare/swaps are skipped and elements 0..127 see the identical network.
template <bool BY_COST, bool TOP>
static void sort512(thread uint& c0, thread uint& s0, thread uint& c1, thread uint& s1,
                    threadgroup uint* s_c, threadgroup uint* s_sm, uint tid) {
    const uint e0 = 2u * tid;
    const uint e1 = e0 + 1u;
    const uint t0 = sort_idx_t(tid, 0u);
    const uint t1 = t0 + 256u;
    _Pragma("clang loop unroll(full)")
    for (uint k = 2u; k <= CAND; k <<= 1) {
        const bool top = TOP && (k == CAND);
        uint j = k >> 1;
        if (j >= 64u) {
            s_c[e0] = c0;
            s_c[e1] = c1;
            s_sm[e0] = s0;
            s_sm[e1] = s1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            c0 = s_c[t0];
            c1 = s_c[t1];
            s0 = s_sm[t0];
            s1 = s_sm[t1];
            if (j == 256u) {
                reg_cx<BY_COST>(c0, s0, c1, s1, t0, k);
                j >>= 1;
            }
            _Pragma("clang loop unroll(full)")
            for (; j >= 64u; j >>= 1) {
                lane_cx<BY_COST>(c0, s0, t0, j, k, (ushort)(j >> 6u));
                if (!top) lane_cx<BY_COST>(c1, s1, t1, j, k, (ushort)(j >> 6u));
            }
            s_c[t0] = c0;
            s_sm[t0] = s0;
            if (!top) {
                s_c[t1] = c1;
                s_sm[t1] = s1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            c0 = s_c[e0];
            c1 = s_c[e1];
            s0 = s_sm[e0];
            s1 = s_sm[e1];
        }
        if (!top || tid < BEAM / 2u) {
            _Pragma("clang loop unroll(full)")
            for (; j >= 2u; j >>= 1) {
                lane_cx<BY_COST>(c0, s0, e0, j, k, (ushort)(j >> 1u));
                lane_cx<BY_COST>(c1, s1, e1, j, k, (ushort)(j >> 1u));
            }
            reg_cx<BY_COST>(c0, s0, c1, s1, e0, k);
        }
    }
}

// Mark every element whose state equals its predecessor's (sorted by
// (state, cost), so the first copy has the lowest cost) with cost +inf.
// Layout P: element 2*tid's predecessor is thread tid-1's second element.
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

kernel void kir_metal_viterbi_u24_f1_k2p75(
    device const float* src [[buffer(0)]],
    device int8_t* qout [[buffer(1)]],
    device uint* words [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]])
{
    threadgroup float s_y[64 * 4];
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
    threadgroup uchar s_fw[64];
    threadgroup uint s_s0;

    const uint tile = gid;
    s_y[tid] = src[tile * 256u + tid];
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
            uint mt0 = 0u, mt1 = 0u;
            if (t == 0u) {
                if (tid < BRANCH_N) {
                    const uint branch = tid;
                    if ((branch & req_mask) == req_val) {
                        const uint win = (((start_state & STATE_MASK) << KS) | branch) & 0xFFFFFFu;
                        c0 = eval_step(win, k0, s_y + t * 4u, nullptr, 0u, nullptr);
                        st0 = win & STATE_MASK;
                        mt0 = meta_pack(0u, branch);
                    }
                }
            } else {
                const uint pi = tid >> 1u;
                const uint hsel = tid & 1u;
                const uint ps = key_state(cur_key);
                const float pc = key_cost(cur_key);
                if (pc < 1e29f) {
                    const uint b_start = hsel * HALF_N;
                    const uint base_win = (ps << KS) & 0xFFFFFFu;
                    threadgroup const float* yt = s_y + t * 4u;
                    const float4 yv = float4(yt[0], yt[1], yt[2], yt[3]);
                    const int4 thr = fine_thresholds(yv);
                    // win * k0 for consecutive branches: the low KS bits of
                    // base_win are zero, so win = base_win + branch and the
                    // product steps by k0 (mod 2^32).
                    uint a = (base_win + b_start) * k0;
                    uint b0 = 0xFFFFFFFFu, b1 = 0xFFFFFFFFu;
                    for (uint b = 0u; b < HALF_N; b++, a += k0) {
                        const uint branch = b_start + b;
                        if ((branch & req_mask) != req_val) continue;
                        const float tot = pc + eval_prod(a, yv, thr);
                        if (tot < c0) {
                            c1 = c0;
                            b1 = b0;
                            c0 = tot;
                            b0 = branch;
                        } else if (tot < c1) {
                            c1 = tot;
                            b1 = branch;
                        }
                    }
                    if (b0 != 0xFFFFFFFFu) {
                        st0 = (base_win | b0) & STATE_MASK;
                        mt0 = meta_pack(pi, b0);
                    }
                    if (b1 != 0xFFFFFFFFu) {
                        st1 = (base_win | b1) & STATE_MASK;
                        mt1 = meta_pack(pi, b1);
                    }
                }
            }
            uint ca = as_type<uint>(c0);
            uint sa = sm_make(st0, mt0);
            uint cb = as_type<uint>(c1);
            uint sb = sm_make(st1, mt1);
            to_pair_layout(ca, sa, cb, sb, s_c, s_sm, tid);
            sort512<false, false>(ca, sa, cb, sb, s_c, s_sm, tid);
            dedup_states(ca, sa, cb, sb, s_edge, tid);
            sort512<true, true>(ca, sa, cb, sb, s_c, s_sm, tid);

            // Elements 0..BEAM-1 (threads 0..BEAM/2-1) are the beam for the
            // next step; slots 2*tid and 2*tid+1 are this thread's own
            // transpose slots, so no barrier is needed.
            if (tid < BEAM / 2u) {
                const uint e = 2u * tid;
                s_c[e] = ca;
                s_sm[e] = sa;
                s_c[e + 1u] = cb;
                s_sm[e + 1u] = sb;
                if (pass == 1u) {
                    const uint ma = sm_meta(sa);
                    const uint mb = sm_meta(sb);
#if KIR_KS <= 9
                    s_bt[t * BEAM + e] = (ushort)ma;
                    s_bt[t * BEAM + e + 1u] = (ushort)mb;
#else
                    s_prev[t * BEAM + e] = (uchar)meta_prev(ma);
                    s_br[t * BEAM + e] = (ushort)meta_branch(ma);
                    s_prev[t * BEAM + e + 1u] = (uchar)meta_prev(mb);
                    s_br[t * BEAM + e + 1u] = (ushort)meta_branch(mb);
#endif
                }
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
        (void)eval_step(win, K0[tid & 3u], s_y + tid * 4u,
                        qout + tile * 256u, tid, s_fw + tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < WC) {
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
    } else if (tid < NW) {
        const uint f = tid - WC;
        uint fw_word = 0u;
        for (uint j = 0u; j < 8u; j++) {
            const uint m = (uint)s_fw[f * 8u + j];
            for (uint v = 0u; v < 4u; v++) {
                fw_word |= ((m >> v) & 1u) << (8u * v + j);
            }
        }
        words[tile * NW + tid] = fw_word;
    }
}
