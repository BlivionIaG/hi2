// HIX2-KIR-METAL: generic u24 trellis families `u24_tri` (0), `u24_ih4s`
// (1), `u24_p3sum` (3), `u24_p4sum` (4) with 0..4 fine bits per weight, plus
// `plain8` (fam 6). One 256-thread threadgroup per 16x16 tile. Scalar
// compute, not NAX. Top-128 beam, 512 candidates, matching the CPU reference
// search in src/quantizer/hi2_v62.zig.
// Layout matches viterbi_u24_k2p5.metal / viterbi_u24_f1_k2p75.metal:
//   src:  [num_tiles * 256] f32 row-major 16x16 tiles
//   qout: [num_tiles * 256] i8 weights clipped to [-127, 127]
//   words:[num_tiles * KIR_NW] u32
//         words[0..WC) are MSB-first coarse branch bits (64 * KS bits);
//         words[WC..NW) are byte-lane LSB-first fine bits (8 * FB words).
#include <metal_stdlib>
using namespace metal;

#ifndef KIR_KS
#define KIR_KS 7u
#endif
#ifndef KIR_NW
#define KIR_NW 22u
#endif
#ifndef KIR_FAM
#define KIR_FAM 3u
#endif
#ifndef KIR_FB
#define KIR_FB 1u
#endif
#ifndef KIR_DELTA
#define KIR_DELTA 16u
#endif

static inline int kir_clamp_int(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline float kir_round_even_f32(float x) {
    const float lo = floor(x);
    const float frac = x - lo;
    if (frac == 0.5f) {
        if (floor(lo * 0.5f) == lo * 0.5f) return lo;
        return lo + 1.0f;
    }
    return round(x);
}

#if KIR_FAM == 6
// plain8: each 16x16 tile is 256 weights quantized directly to i8
// (round-half-even, clamped to [-127, 127]) and packed as 64 u32 words with
// 4 little-endian bytes per word.
kernel void kir_metal_viterbi_plain8(
    device const float* src [[buffer(0)]],
    device int8_t* qout [[buffer(1)]],
    device uint* words [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]])
{
    if (tid >= 64u) return;
    const uint base = gid * 256u + tid * 4u;
    uint w = 0u;
    for (uint v = 0u; v < 4u; v++) {
        float r = kir_round_even_f32(src[base + v]);
        if (r < -127.0f) r = -127.0f;
        if (r > 127.0f) r = 127.0f;
        const int q = (int)r;
        qout[base + v] = (int8_t)q;
        w |= ((uint)(uchar)(int8_t)q) << (8u * v);
    }
    words[gid * 64u + tid] = w;
}

#else

constant uint KS = KIR_KS;
constant uint NW = KIR_NW;
constant uint FB = KIR_FB;
constant uint DELTA = KIR_DELTA;
constant uint BEAM = 128u;
constant uint CAND = 512u;
constant uint BRANCH_N = 1u << KS;
constant uint HALF_N = BRANCH_N / 2u;
constant uint WC = (64u * KS + 31u) / 32u;
constant uint STATE_MASK = (1u << (24u - KS)) - 1u;
constant uint K0[4] = {0x9C08B7u, 0x21C301u, 0xBE79B1u, 0x93FDEDu};
constant uint K1[4] = {0xA3BAE7u, 0x541CA5u, 0x64AA37u, 0xB0A0D3u};
constant int CB3_A[8] = {-38, -20, -10, -3, 3, 10, 20, 38};
constant int CB3_B[8] = {-21, -11, -5, -1, 1, 5, 11, 21};
constant int CB4_A[16] = {-54, -40, -30, -23, -17, -12, -7, -2,
                          2, 7, 12, 17, 23, 30, 40, 54};
constant int CB4_B[16] = {-26, -18, -14, -10, -7, -5, -3, -1,
                          1, 3, 5, 7, 10, 14, 18, 26};

#if KIR_KS < 6 || KIR_KS > 12
#error "viterbi_u24_generic supports KIR_KS 6..12"
#endif
#if KIR_FB > 4
#error "viterbi_u24_generic supports KIR_FB 0..4"
#endif
#if KIR_FAM != 0 && KIR_FAM != 1 && KIR_FAM != 3 && KIR_FAM != 4
#error "viterbi_u24_generic supports KIR_FAM 0, 1, 3, 4 or plain8 (6)"
#endif

// Exact generic step semantics from src/quantizer/hi2_v62.zig
// (`fineBaseLanes` + `evalGenericStep`). q and fw_out may be nullptr during
// the Viterbi search; they receive the chosen per-lane weights and fine bits
// when supplied.
static inline float eval_step(uint win, uint k0, uint k1,
                              threadgroup const float* y,
                              device int8_t* q, uint lane,
                              threadgroup uint* fw_out) {
    const uint x = win & 0xFFFFFFu;
    const uint a = x * k0;
    int base[4];
#if KIR_FAM == 0
    (void)k1;
    const uint hi = (a >> 4u) & 0x0F0F0F0Fu;
    const uint lo = a & 0x0F0F0F0Fu;
    for (uint v = 0u; v < 4u; v++) {
        const uint sh = 8u * v;
        base[v] = (int)((hi >> sh) & 0xFFu) - (int)((lo >> sh) & 0xFFu);
    }
#elif KIR_FAM == 1
    const uint b = x * k1;
    const uint pos = (a & 0x0F0F0F0Fu) + ((a >> 4u) & 0x0F0F0F0Fu);
    const uint neg = (b & 0x0F0F0F0Fu) + ((b >> 4u) & 0x0F0F0F0Fu);
    for (uint v = 0u; v < 4u; v++) {
        const uint sh = 8u * v;
        base[v] = (int)((pos >> sh) & 0xFFu) - (int)((neg >> sh) & 0xFFu);
    }
#elif KIR_FAM == 3
    (void)k1;
    for (uint v = 0u; v < 4u; v++) {
        const uint sh = 8u * v;
        const uint bk = (a >> sh) & 0xFFu;
        base[v] = CB3_A[(bk >> 5u) & 7u] + CB3_B[(bk >> 1u) & 7u];
    }
#else
    (void)k1;
    for (uint v = 0u; v < 4u; v++) {
        const uint sh = 8u * v;
        const uint bk = (a >> sh) & 0xFFu;
        base[v] = CB4_A[(bk >> 4u) & 15u] + CB4_B[bk & 15u];
    }
#endif

    float err = 0.0f;
    uint fw = 0u;
    for (uint v = 0u; v < 4u; v++) {
        const int c = base[v];
        const float yv = y[v];
        int tot;
#if KIR_FB == 0
        tot = c;
#elif KIR_FB == 1
        const int f = (yv > (float)c) ? 1 : 0;
        tot = kir_clamp_int(c + (int)DELTA * (2 * f - 1), -127, 127);
        fw |= ((uint)f) << (8u * v);
#elif KIR_FB == 2
        const float dscale = (float)DELTA;
        const float arg = (yv - (float)c) / (2.0f * dscale) + 1.5f;
        float r = kir_round_even_f32(arg);
        if (r < 0.0f) r = 0.0f;
        if (r > 3.0f) r = 3.0f;
        const int f = (int)r;
        tot = kir_clamp_int(c + (int)DELTA * (2 * f - 3), -127, 127);
        fw |= ((uint)f) << (8u * v);
#else
        const int fmax = (1 << KIR_FB) - 1;
        const int bias = 1 << (KIR_FB - 1);
        const float arg = (yv - (float)c) / (float)DELTA;
        float r = kir_round_even_f32(arg) + (float)bias;
        if (r < 0.0f) r = 0.0f;
        if (r > (float)fmax) r = (float)fmax;
        const int f = (int)r;
        tot = kir_clamp_int(c + (int)DELTA * (f - bias), -127, 127);
        fw |= ((uint)f) << (8u * v);
#endif
        if (q != nullptr) q[lane * 4u + v] = (int8_t)tot;
        const float d = (float)tot - yv;
        err += d * d;
    }
    if (fw_out != nullptr) *fw_out = fw;
    return err;
}


// Lower bound used to skip branches: lane 0's error depends only on the low
// byte of the window (the low byte of win * k0 and win * k1 depends only on
// the low byte of win). Same arithmetic as lane 0 of eval_step; E0_GUARD
// absorbs any last-bit difference. Since every lane error is >= 0 and float
// addition is monotone, pc + s_e0[win & 255] <= pc + eval_step(win), so a
// branch with pc + s_e0 >= c1 cannot change the thread's top two.
constant float E0_GUARD = 1.0f - 1.0f / 4096.0f;

static inline float lane0_err(uint x, uint k0, uint k1, float yv) {
    const uint a = (x & 0xFFu) * k0;
    int c;
#if KIR_FAM == 0
    (void)k1;
    c = (int)((a >> 4u) & 0x0Fu) - (int)(a & 0x0Fu);
#elif KIR_FAM == 1
    const uint b = (x & 0xFFu) * k1;
    c = (int)((a & 0x0Fu) + ((a >> 4u) & 0x0Fu)) - (int)((b & 0x0Fu) + ((b >> 4u) & 0x0Fu));
#elif KIR_FAM == 3
    (void)k1;
    const uint bk = a & 0xFFu;
    c = CB3_A[(bk >> 5u) & 7u] + CB3_B[(bk >> 1u) & 7u];
#else
    (void)k1;
    const uint bk = a & 0xFFu;
    c = CB4_A[(bk >> 4u) & 15u] + CB4_B[bk & 15u];
#endif
    int tot;
#if KIR_FB == 0
    tot = c;
#elif KIR_FB == 1
    const int f = (yv > (float)c) ? 1 : 0;
    tot = kir_clamp_int(c + (int)DELTA * (2 * f - 1), -127, 127);
#elif KIR_FB == 2
    const float dscale = (float)DELTA;
    const float arg = (yv - (float)c) / (2.0f * dscale) + 1.5f;
    float r = kir_round_even_f32(arg);
    if (r < 0.0f) r = 0.0f;
    if (r > 3.0f) r = 3.0f;
    const int f = (int)r;
    tot = kir_clamp_int(c + (int)DELTA * (2 * f - 3), -127, 127);
#else
    const int fmax = (1 << KIR_FB) - 1;
    const int bias = 1 << (KIR_FB - 1);
    const float arg = (yv - (float)c) / (float)DELTA;
    float r = kir_round_even_f32(arg) + (float)bias;
    if (r < 0.0f) r = 0.0f;
    if (r > (float)fmax) r = (float)fmax;
    const int f = (int)r;
    tot = kir_clamp_int(c + (int)DELTA * (f - bias), -127, 127);
#endif
    const float d = (float)tot - yv;
    return d * d;
}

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

// Fully unrolling the sort network makes its index tests constant. It is a
// net loss for the KS = 10 build (3.5 bpw p3sum, 512 branches per thread),
// measured 28.9 s -> 45 s per 17 tensors on M4, so it stays rolled there.
#if KIR_KS <= 9
#define KIR_SORT_UNROLL _Pragma("clang loop unroll(full)")
#else
#define KIR_SORT_UNROLL
#endif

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
    KIR_SORT_UNROLL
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
            KIR_SORT_UNROLL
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
            KIR_SORT_UNROLL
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

kernel void kir_metal_viterbi_u24_generic(
    device const float* src [[buffer(0)]],
    device int8_t* qout [[buffer(1)]],
    device uint* words [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]])
{
    threadgroup float s_y[64 * 4];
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
    threadgroup uint s_fw[64];
    threadgroup uint s_s0;

    const uint tile = gid;
    s_y[tid] = src[tile * 256u + tid];
    s_e0[tid] = lane0_err(tid, K0[0], K1[0], src[tile * 256u]) * E0_GUARD;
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
            const uint k1 = K1[t & 3u];

            uint64_t cur_key = 0u;
            if (t > 0u) {
                cur_key = key_make(sm_state(s_sm[tid >> 1u]), as_type<float>(s_c[tid >> 1u]));
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            float c0 = inf, c1 = inf;
            uint st0 = 0xFFFFFFFFu, st1 = 0xFFFFFFFFu;
            uint mt0 = 0u, mt1 = 0u;
            if (t == 0u) {
                if (KS <= 8u) {
                    if (tid < BRANCH_N) {
                        const uint branch = tid;
                        if ((branch & req_mask) == req_val) {
                            const uint win = (((start_state & STATE_MASK) << KS) | branch) & 0xFFFFFFu;
                            c0 = eval_step(win, k0, k1, s_y + t * 4u, nullptr, 0u, nullptr);
                            st0 = win & STATE_MASK;
                            mt0 = meta_pack(0u, branch);
                        }
                    }
                } else {
                    const uint reps = BRANCH_N / 256u;
                    for (uint k = 0u; k < reps; k++) {
                        const uint branch = (k << 8u) | tid;
                        if ((branch & req_mask) != req_val) continue;
                        const uint win = (((start_state & STATE_MASK) << KS) | branch) & 0xFFFFFFu;
                        const float tot = eval_step(win, k0, k1, s_y + t * 4u, nullptr, 0u, nullptr);
                        const uint nst = win & STATE_MASK;
                        const uint meta = meta_pack(0u, branch);
                        if (tot < c0) {
                            c1 = c0;
                            st1 = st0;
                            mt1 = mt0;
                            c0 = tot;
                            st0 = nst;
                            mt0 = meta;
                        } else if (tot < c1) {
                            c1 = tot;
                            st1 = nst;
                            mt1 = meta;
                        }
                    }
                }
            } else {
                const uint pi = tid >> 1u;
                const uint hsel = tid & 1u;
                const uint ps = key_state(cur_key);
                const float pc = key_cost(cur_key);
                if (pc < 1e29f) {
                    const uint b_start = hsel * HALF_N;
                    // Track only the branch of the top two; state and meta
                    // follow from it and are built once after the loop.
                    uint b0 = 0xFFFFFFFFu, b1 = 0xFFFFFFFFu;
                    for (uint b = 0u; b < HALF_N; b++) {
                        const uint branch = b_start + b;
                        if ((branch & req_mask) != req_val) continue;
                        const uint win = ((ps << KS) | branch) & 0xFFFFFFu;
                        if (pc + s_e0[win & 0xFFu] >= c1) continue;
                        const float tot = pc + eval_step(win, k0, k1, s_y + t * 4u, nullptr, 0u, nullptr);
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
                        st0 = ((ps << KS) | b0) & STATE_MASK;
                        mt0 = meta_pack(pi, b0);
                    }
                    if (b1 != 0xFFFFFFFFu) {
                        st1 = ((ps << KS) | b1) & STATE_MASK;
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
            {
                // s_e0 is read only during this step's branch loop, which
                // every thread has left (sort barriers), so refresh it here.
                const uint nt = (t + 1u) & 63u;
                s_e0[tid] = lane0_err(tid, K0[nt & 3u], K1[nt & 3u], src[tile * 256u + nt * 4u]) * E0_GUARD;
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
        (void)eval_step(win, K0[tid & 3u], K1[tid & 3u],
                        s_y + tid * 4u, qout + tile * 256u, tid, s_fw + tid);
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
#if KIR_FB > 0
    } else if (tid < NW) {
        // Fine words are a per-lane bitstream: word f carries per-lane bit
        // positions 8f..8f+7 of the 64-step FB-bit sequence.
        const uint f = tid - WC;
        uint fw_word = 0u;
        for (uint b = 0u; b < 8u; b++) {
            const uint pos = f * 8u + b;
            const uint step = pos / FB;
            const uint sub = pos % FB;
            const uint bit = ((s_fw[step] >> sub) & 0x01010101u) << b;
            fw_word |= bit;
        }
        words[tile * NW + tid] = fw_word;
    }
#else
    }
#endif
}

#endif
