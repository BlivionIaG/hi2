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

#ifndef KIR_BEAM
#define KIR_BEAM 128u
#endif
constant uint KS = KIR_KS;
constant uint NW = KIR_NW;
constant uint FB = KIR_FB;
constant uint DELTA = KIR_DELTA;
constant uint BEAM = KIR_BEAM;
constant uint CAND = 4u * BEAM;
constant uint BRANCH_N = 1u << KS;
constant uint HALF_N = BRANCH_N / 2u;
constant uint WC = (64u * KS + 31u) / 32u;
constant uint STATE_MASK = (1u << (24u - KS)) - 1u;
constant uint CLS_N = (KS <= 6u) ? 1024u : ((KS <= 10u) ? (1u << (24u - 2u * KS)) : 1u);
constant uint CLS_MASK = CLS_N - 1u;
constant uint FINITE_MAX = 0x7F7FFFFFu;
constant uint K0[4] = {0x9C08B7u, 0x21C301u, 0xBE79B1u, 0x93FDEDu};
constant uint K1[4] = {0xA3BAE7u, 0x541CA5u, 0x64AA37u, 0xB0A0D3u};
constant int CB3_A[8] = {-38, -20, -10, -3, 3, 10, 20, 38};
constant int CB3_B[8] = {-21, -11, -5, -1, 1, 5, 11, 21};
constant int CB4_A[16] = {-54, -40, -30, -23, -17, -12, -7, -2,
                          2, 7, 12, 17, 23, 30, 40, 54};
constant int CB4_B[16] = {-26, -18, -14, -10, -7, -5, -3, -1,
                          1, 3, 5, 7, 10, 14, 18, 26};
constant int OCP_E2M1_X2_LUT[16] = {0, 1, 2, 3, 4, 6, 8, 12,
                                    0, -1, -2, -3, -4, -6, -8, -12};

#if KIR_KS < 6 || KIR_KS > 12
#error "viterbi_u24_generic supports KIR_KS 6..12"
#endif
#if KIR_FB > 4
#error "viterbi_u24_generic supports KIR_FB 0..4"
#endif
#if KIR_FAM != 0 && KIR_FAM != 1 && KIR_FAM != 3 && KIR_FAM != 4 && KIR_FAM != 9
#error "viterbi_u24_generic supports KIR_FAM 0, 1, 3, 4, 9 or plain8 (6)"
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
#elif KIR_FAM == 9
    (void)k1;
    for (uint v = 0u; v < 4u; v++) {
        const uint idx = (a >> (8u * v + 4u)) & 0xFu;
        base[v] = OCP_E2M1_X2_LUT[idx];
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


#if KIR_KS <= 9
#define KIR_HIST_BINS 256u
#else
#define KIR_HIST_BINS 128u
#endif
constant uint HIST_BINS = KIR_HIST_BINS;
#if KIR_KS <= 9 || KIR_FAM != 4
#define KIR_USE_SD_LUT 1
#if KIR_FAM == 0 || KIR_FAM == 9
constant uint SD_LEN = 128u;
#elif KIR_FAM == 1 || KIR_FAM == 3
constant uint SD_LEN = 256u;
#else
constant uint SD_LEN = 1024u;
#endif
static inline float kir_tot_from_c(int c, float yv) {
#if KIR_FB == 0
    (void)yv;
    return (float)c;
#elif KIR_FB == 1
    const int f = (yv > (float)c) ? 1 : 0;
    return (float)kir_clamp_int(c + (int)DELTA * (2 * f - 1), -127, 127);
#elif KIR_FB == 2
    const float dscale = (float)DELTA;
    const float arg = (yv - (float)c) / (2.0f * dscale) + 1.5f;
    float r = kir_round_even_f32(arg);
    if (r < 0.0f) r = 0.0f;
    if (r > 3.0f) r = 3.0f;
    const int f = (int)r;
    return (float)kir_clamp_int(c + (int)DELTA * (2 * f - 3), -127, 127);
#else
    const int fmax = (1 << KIR_FB) - 1;
    const int bias = 1 << (KIR_FB - 1);
    const float arg = (yv - (float)c) / (float)DELTA;
    float r = kir_round_even_f32(arg) + (float)bias;
    if (r < 0.0f) r = 0.0f;
    if (r > (float)fmax) r = (float)fmax;
    const int f = (int)r;
    return (float)kir_clamp_int(c + (int)DELTA * (f - bias), -127, 127);
#endif
}
static inline void fill_sd(uint tid, threadgroup const float* yt, threadgroup float* s_d) {
#if KIR_FAM == 0
    if (tid < 124u) {
        const uint v = tid / 31u;
        const int c = (int)(tid % 31u) - 15;
        s_d[v * 32u + (uint)(c + 15)] = kir_tot_from_c(c, yt[v]) - yt[v];
    }
#elif KIR_FAM == 1
    if (tid < 244u) {
        const uint v = tid / 61u;
        const int c = (int)(tid % 61u) - 30;
        s_d[v * 64u + (uint)(c + 30)] = kir_tot_from_c(c, yt[v]) - yt[v];
    }
#elif KIR_FAM == 3
    {
        const uint v = tid >> 6u;
        const uint idx6 = tid & 63u;
        const int c = CB3_A[idx6 >> 3u] + CB3_B[idx6 & 7u];
        s_d[tid] = kir_tot_from_c(c, yt[v]) - yt[v];
    }
#elif KIR_FAM == 9
    if (tid < 64u) {
        const uint v = tid >> 4u;
        const int c = OCP_E2M1_X2_LUT[tid & 15u];
        s_d[tid] = (float)c - yt[v];
    }
#else
    for (uint v = 0u; v < 4u; v++) {
        const int c = CB4_A[(tid >> 4u) & 15u] + CB4_B[tid & 15u];
        s_d[v * 256u + tid] = kir_tot_from_c(c, yt[v]) - yt[v];
    }
#endif
}
static inline float eval_lut_prod(uint a_cur, uint b_cur, threadgroup const float* s_d) {
#if KIR_FAM == 0
    (void)b_cur;
    const uint hi = (a_cur >> 4u) & 0x0F0F0F0Fu;
    const uint lo = a_cur & 0x0F0F0F0Fu;
    const uint u = (hi + 0x0F0F0F0Fu) - lo;
    const float d0 = s_d[u & 0x1Fu];
    const float d1 = s_d[32u + ((u >> 8u) & 0x1Fu)];
    const float d2 = s_d[64u + ((u >> 16u) & 0x1Fu)];
    const float d3 = s_d[96u + (u >> 24u)];
#elif KIR_FAM == 1
    const uint pos = (a_cur & 0x0F0F0F0Fu) + ((a_cur >> 4u) & 0x0F0F0F0Fu);
    const uint neg = (b_cur & 0x0F0F0F0Fu) + ((b_cur >> 4u) & 0x0F0F0F0Fu);
    const uint u = (pos + 0x1E1E1E1Eu) - neg;
    const float d0 = s_d[u & 0x3Fu];
    const float d1 = s_d[64u + ((u >> 8u) & 0x3Fu)];
    const float d2 = s_d[128u + ((u >> 16u) & 0x3Fu)];
    const float d3 = s_d[192u + (u >> 24u)];
#elif KIR_FAM == 3
    (void)b_cur;
    const float d0 = s_d[((a_cur >> 2u) & 0x38u) | ((a_cur >> 1u) & 0x7u)];
    const float d1 = s_d[64u + (((a_cur >> 10u) & 0x38u) | ((a_cur >> 9u) & 0x7u))];
    const float d2 = s_d[128u + (((a_cur >> 18u) & 0x38u) | ((a_cur >> 17u) & 0x7u))];
    const float d3 = s_d[192u + (((a_cur >> 26u) & 0x38u) | ((a_cur >> 25u) & 0x7u))];
#elif KIR_FAM == 9
    (void)b_cur;
    const float d0 = s_d[(a_cur >> 4u) & 0xFu];
    const float d1 = s_d[16u + ((a_cur >> 12u) & 0xFu)];
    const float d2 = s_d[32u + ((a_cur >> 20u) & 0xFu)];
    const float d3 = s_d[48u + ((a_cur >> 28u) & 0xFu)];
#else
    (void)b_cur;
    const float d0 = s_d[a_cur & 0xFFu];
    const float d1 = s_d[256u + ((a_cur >> 8u) & 0xFFu)];
    const float d2 = s_d[512u + ((a_cur >> 16u) & 0xFFu)];
    const float d3 = s_d[768u + (a_cur >> 24u)];
#endif
    float err = d0 * d0;
    err += d1 * d1;
    err += d2 * d2;
    err += d3 * d3;
    return err;
}
#else
#define KIR_USE_SD_LUT 0
#endif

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

template <bool BY_COST, bool TOP>
static void sort512_slow(thread uint& c0, thread uint& s0, thread uint& c1, thread uint& s1,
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


// Rank of a selected element inside its histogram bin and its store into beam slot lo + rank.
static inline bool place_ranked(uint c, uint sm, uint bin, uint idx, uint t, uint pass,
                                threadgroup uint* s_c, threadgroup uint* s_sm,
                                threadgroup const uint* s_off, threadgroup atomic_uint* s_hist,
#if KIR_KS <= 9
                                threadgroup ushort* s_bt
#else
                                threadgroup uchar* s_prev, threadgroup ushort* s_br
#endif
                                ) {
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
    // Equal costs only matter if they reach the beam (both share rank r).
    tie = tie && p < 128u;
    if (p < 128u) {
        s_c[p] = c;
        s_sm[p] = sm;
        if (pass == 1u) {
            const uint mt = sm & ((1u << (7u + KIR_KS)) - 1u);
#if KIR_KS <= 9
            s_bt[t * 128u + p] = (ushort)mt;
#else
            s_prev[t * 128u + p] = (uchar)(mt & 0x7Fu);
            s_br[t * 128u + p] = (ushort)((mt >> 7) & 0xFFFu);
#endif
        }
    }
    return tie;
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

[[max_total_threads_per_threadgroup(256)]]
kernel void kir_metal_viterbi_u24_generic(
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
#if KIR_USE_SD_LUT
#if KIR_KS == 10
    threadgroup float* const s_d = (threadgroup float*)(s_c + 256u);
#else
    threadgroup float s_d[SD_LEN];
#endif
#endif
#if KIR_KS <= 10
    threadgroup atomic_uint s_head[CLS_N];
    threadgroup uchar s_next[BEAM];
    threadgroup uint s_flag;
    threadgroup atomic_uint s_hist[HIST_BINS];
    threadgroup uint s_off[HIST_BINS];
    threadgroup uint s_tot[8];
    threadgroup uint s_B;
#endif
    threadgroup ushort s_win[64];
    threadgroup uint s_fw[64];
    threadgroup uint s_s0;

    const uint tile = gid;
    s_y[tid] = src[tile * 256u + tid];
    if (tid == 0u) {
        s_s0 = 0u;
#if KIR_KS <= 10
        s_flag = 0u;
#endif
    }
#if KIR_KS <= 10
    for (uint i = tid; i < CLS_N; i += 256u) atomic_store_explicit(&s_head[i], 0u, memory_order_relaxed);
#endif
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

#if KIR_USE_SD_LUT
            if (t > 0u) fill_sd(tid, s_y + t * 4u, s_d);
#endif
            uint64_t cur_key = 0u;
            uint base = 0u;
            if (t > 0u) {
                cur_key = key_make(sm_state(s_sm[tid >> 1u]), as_type<float>(s_c[tid >> 1u]));
                base = s_c[0];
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
                    const uint base_win = (ps << KS) & 0xFFFFFFu;
                    uint a_cur = (base_win + b_start) * k0;
                    uint b_cur = (base_win + b_start) * k1;
                    if (req_mask == 0u) {
#if KIR_FAM == 0 || KIR_KS <= 8
                        for (uint b = 0u; b < HALF_N; b += 2u, a_cur += 2u * k0, b_cur += 2u * k1) {
                            const uint br0 = b_start + b;
                            const uint br1 = br0 + 1u;
#if KIR_USE_SD_LUT
                            const float t_a = pc + eval_lut_prod(a_cur, b_cur, s_d);
                            const float t_b = pc + eval_lut_prod(a_cur + k0, b_cur + k1, s_d);
#else
                            const float t_a = pc + eval_step(base_win | br0, k0, k1, s_y + t * 4u, nullptr, 0u, nullptr);
                            const float t_b = pc + eval_step(base_win | br1, k0, k1, s_y + t * 4u, nullptr, 0u, nullptr);
#endif
                            if (t_a < c0) { c1 = c0; b1 = b0; c0 = t_a; b0 = br0; }
                            else if (t_a < c1) { c1 = t_a; b1 = br0; }
                            if (t_b < c0) { c1 = c0; b1 = b0; c0 = t_b; b0 = br1; }
                            else if (t_b < c1) { c1 = t_b; b1 = br1; }
                        }
#else
                        for (uint b = 0u; b < HALF_N; b++, a_cur += k0, b_cur += k1) {
                            const uint branch = b_start + b;
#if KIR_USE_SD_LUT
                            const float tot = pc + eval_lut_prod(a_cur, b_cur, s_d);
#else
                            const uint win = base_win | branch;
                            const float tot = pc + eval_step(win, k0, k1, s_y + t * 4u, nullptr, 0u, nullptr);
#endif
                            if (tot < c0) { c1 = c0; b1 = b0; c0 = tot; b0 = branch; }
                            else if (tot < c1) { c1 = tot; b1 = branch; }
                        }
#endif
                    } else {
                        for (uint b = 0u; b < HALF_N; b++, a_cur += k0, b_cur += k1) {
                            const uint branch = b_start + b;
                            if ((branch & req_mask) != req_val) continue;
#if KIR_USE_SD_LUT
                            const float tot = pc + eval_lut_prod(a_cur, b_cur, s_d);
#else
                            const uint win = base_win | branch;
                            const float tot = pc + eval_step(win, k0, k1, s_y + t * 4u, nullptr, 0u, nullptr);
#endif
                            if (tot < c0) { c1 = c0; b1 = b0; c0 = tot; b0 = branch; }
                            else if (tot < c1) { c1 = tot; b1 = branch; }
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
#if KIR_KS == 10 && KIR_USE_SD_LUT
            threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
#if KIR_KS <= 10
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
                if (tid < HIST_BINS) atomic_store_explicit(&s_hist[tid], 0u, memory_order_relaxed);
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
                const uint bin_shift_log = (HIST_BINS == 256u) ? 8u : 7u;
                const uint sh = (span >> bin_shift_log) == 0u ? 0u : 32u - clz(span >> bin_shift_log);
                const bool fa = fca <= FINITE_MAX, fb = fcb <= FINITE_MAX;
                const uint bin_a = fa ? min((fca - base) >> sh, HIST_BINS - 1u) : HIST_BINS;
                const uint bin_b = fb ? min((fcb - base) >> sh, HIST_BINS - 1u) : HIST_BINS;
                uint ia = 0u, ib = 0u;
                if (fa) ia = atomic_fetch_add_explicit(&s_hist[bin_a], 1u, memory_order_relaxed);
                if (fb) ib = atomic_fetch_add_explicit(&s_hist[bin_b], 1u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint lane = tid & 31u;
                const uint w = tid >> 5u;
                const uint cnt = (tid < HIST_BINS) ? atomic_load_explicit(&s_hist[tid], memory_order_relaxed) : 0u;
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
                if (tid < HIST_BINS) s_off[tid] = off;
                if (tid < HIST_BINS && cnt != 0u && off < BEAM && off + cnt >= BEAM) s_B = tid;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint B = (total >= BEAM) ? s_B : (HIST_BINS - 1u);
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
#if KIR_KS <= 9
#define KIR_BT_ARGS s_bt
#else
#define KIR_BT_ARGS s_prev, s_br
#endif
                    if (bin_a <= B) tq |= place_ranked(fca, sa, bin_a, ia, t, pass, s_c, s_sm, s_off, s_hist, KIR_BT_ARGS);
                    if (bin_b <= B) tq |= place_ranked(fcb, sb, bin_b, ib, t, pass, s_c, s_sm, s_off, s_hist, KIR_BT_ARGS);
#undef KIR_BT_ARGS
                    if (tid >= n && tid < BEAM) s_c[tid] = 0x7F800000u;
                    if (tq) s_flag = tag;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    slow = (s_flag == tag);
                    if (slow) threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            if (slow) {
                to_pair_layout(ca, sa, cb, sb, s_c, s_sm, tid);
                sort512_slow<false, false>(ca, sa, cb, sb, s_c, s_sm, tid);
                dedup_states(ca, sa, cb, sb, s_edge, tid);
                sort512_slow<true, true>(ca, sa, cb, sb, s_c, s_sm, tid);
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
            }
#else
            to_pair_layout(ca, sa, cb, sb, s_c, s_sm, tid);
            sort512<false, false>(ca, sa, cb, sb, s_c, s_sm, tid);
            dedup_states(ca, sa, cb, sb, s_edge, tid);
            sort512<true, true>(ca, sa, cb, sb, s_c, s_sm, tid);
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
#endif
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

#ifndef KIR_BEAM
#define KIR_BEAM 128u
#endif
#ifndef KIR_HT_N
#define KIR_HT_N 1024u
#endif
#ifndef KIR_NSG
#if KIR_FAM == 4
#define KIR_NSG 2u
#else
#define KIR_NSG 3u
#endif
#endif
#ifndef KIR_WEIGHTED
#define KIR_WEIGHTED 0u
#endif

constant uint S32_BEAM = KIR_BEAM;
constant uint S32_HT_N = KIR_HT_N;
constant uint S32_HT_MASK = S32_HT_N - 1u;
constant uint S32_NSG = KIR_NSG;
constant uint S32_S_PER_LANE = S32_BEAM / 32u;
constant uint S32_C_PER_LANE = 4u * S32_S_PER_LANE;
#if KIR_FAM == 0 || KIR_FAM == 9
constant uint S32_SD_LEN = 128u;
#elif KIR_FAM == 1 || KIR_FAM == 3
constant uint S32_SD_LEN = 256u;
#else
constant uint S32_SD_LEN = 1024u;
#endif

static inline float s32_tot_from_c(int c, float yv) {
#if KIR_FB == 0
    (void)yv;
    return (float)c;
#elif KIR_FB == 1
    const int f = (yv > (float)c) ? 1 : 0;
    return (float)kir_clamp_int(c + (int)DELTA * (2 * f - 1), -127, 127);
#elif KIR_FB == 2
    const float dscale = (float)DELTA;
    const float arg = (yv - (float)c) / (2.0f * dscale) + 1.5f;
    float r = kir_round_even_f32(arg);
    if (r < 0.0f) r = 0.0f;
    if (r > 3.0f) r = 3.0f;
    const int f = (int)r;
    return (float)kir_clamp_int(c + (int)DELTA * (2 * f - 3), -127, 127);
#else
    const int fmax = (1 << KIR_FB) - 1;
    const int bias = 1 << (KIR_FB - 1);
    const float arg = (yv - (float)c) / (float)DELTA;
    float r = kir_round_even_f32(arg) + (float)bias;
    if (r < 0.0f) r = 0.0f;
    if (r > (float)fmax) r = (float)fmax;
    const int f = (int)r;
    return (float)kir_clamp_int(c + (int)DELTA * (f - bias), -127, 127);
#endif
}

static inline float s32_eval_step_vec(uint win, uint k0, uint k1,
                                      float4 y, float4 wt,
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
#elif KIR_FAM == 9
    (void)k1;
    for (uint v = 0u; v < 4u; v++) {
        const uint idx = (a >> (8u * v + 4u)) & 0xFu;
        base[v] = OCP_E2M1_X2_LUT[idx];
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
#if KIR_WEIGHTED
        err += wt[v] * d * d;
#else
        (void)wt;
        err += d * d;
#endif
    }
    if (fw_out != nullptr) *fw_out = fw;
    return err;
}

static inline void s32_fill_sd_sq(uint lane, float4 yt, float4 wt, threadgroup float* s_d2) {
#if KIR_FAM == 0
    for (uint idx = lane; idx < 124u; idx += 32u) {
        const uint v = idx / 31u;
        const int c = (int)(idx % 31u) - 15;
        const float d = s32_tot_from_c(c, yt[v]) - yt[v];
#if KIR_WEIGHTED
        s_d2[v * 32u + (uint)(c + 15)] = wt[v] * d * d;
#else
        (void)wt;
        s_d2[v * 32u + (uint)(c + 15)] = d * d;
#endif
    }
#elif KIR_FAM == 1
    for (uint idx = lane; idx < 244u; idx += 32u) {
        const uint v = idx / 61u;
        const int c = (int)(idx % 61u) - 30;
        const float d = s32_tot_from_c(c, yt[v]) - yt[v];
#if KIR_WEIGHTED
        s_d2[v * 64u + (uint)(c + 30)] = wt[v] * d * d;
#else
        (void)wt;
        s_d2[v * 64u + (uint)(c + 30)] = d * d;
#endif
    }
#elif KIR_FAM == 3
    for (uint idx = lane; idx < 256u; idx += 32u) {
        const uint v = idx >> 6u;
        const uint idx6 = idx & 63u;
        const int c = CB3_A[idx6 >> 3u] + CB3_B[idx6 & 7u];
        const float d = s32_tot_from_c(c, yt[v]) - yt[v];
#if KIR_WEIGHTED
        s_d2[idx] = wt[v] * d * d;
#else
        (void)wt;
        s_d2[idx] = d * d;
#endif
    }
#elif KIR_FAM == 9
    for (uint idx = lane; idx < 64u; idx += 32u) {
        const uint v = idx >> 4u;
        const int c = OCP_E2M1_X2_LUT[idx & 15u];
        const float d = (float)c - yt[v];
#if KIR_WEIGHTED
        s_d2[idx] = wt[v] * d * d;
#else
        (void)wt;
        s_d2[idx] = d * d;
#endif
    }
#else
    for (uint idx = lane; idx < 256u; idx += 32u) {
        const int c = CB4_A[(idx >> 4u) & 15u] + CB4_B[idx & 15u];
        for (uint v = 0u; v < 4u; v++) {
            const float d = s32_tot_from_c(c, yt[v]) - yt[v];
#if KIR_WEIGHTED
            s_d2[v * 256u + idx] = wt[v] * d * d;
#else
            (void)wt;
            s_d2[v * 256u + idx] = d * d;
#endif
        }
    }
#endif
}

static inline float s32_eval_lut_sq(uint a_cur, uint b_cur, threadgroup const float* s_d2) {
#if KIR_FAM == 0
    (void)b_cur;
    const uint hi = (a_cur >> 4u) & 0x0F0F0F0Fu;
    const uint lo = a_cur & 0x0F0F0F0Fu;
    const uint u = (hi + 0x0F0F0F0Fu) - lo;
    const float e0 = s_d2[u & 0x1Fu];
    const float e1 = s_d2[32u + ((u >> 8u) & 0x1Fu)];
    const float e2 = s_d2[64u + ((u >> 16u) & 0x1Fu)];
    const float e3 = s_d2[96u + (u >> 24u)];
#elif KIR_FAM == 1
    const uint pos = (a_cur & 0x0F0F0F0Fu) + ((a_cur >> 4u) & 0x0F0F0F0Fu);
    const uint neg = (b_cur & 0x0F0F0F0Fu) + ((b_cur >> 4u) & 0x0F0F0F0Fu);
    const uint u = (pos + 0x1E1E1E1Eu) - neg;
    const float e0 = s_d2[u & 0x3Fu];
    const float e1 = s_d2[64u + ((u >> 8u) & 0x3Fu)];
    const float e2 = s_d2[128u + ((u >> 16u) & 0x3Fu)];
    const float e3 = s_d2[192u + (u >> 24u)];
#elif KIR_FAM == 3
    (void)b_cur;
    const float e0 = s_d2[((a_cur >> 2u) & 0x38u) | ((a_cur >> 1u) & 0x7u)];
    const float e1 = s_d2[64u + (((a_cur >> 10u) & 0x38u) | ((a_cur >> 9u) & 0x7u))];
    const float e2 = s_d2[128u + (((a_cur >> 18u) & 0x38u) | ((a_cur >> 17u) & 0x7u))];
    const float e3 = s_d2[192u + (((a_cur >> 26u) & 0x38u) | ((a_cur >> 25u) & 0x7u))];
#elif KIR_FAM == 9
    (void)b_cur;
    const float e0 = s_d2[(a_cur >> 4u) & 0xFu];
    const float e1 = s_d2[16u + ((a_cur >> 12u) & 0xFu)];
    const float e2 = s_d2[32u + ((a_cur >> 20u) & 0xFu)];
    const float e3 = s_d2[48u + ((a_cur >> 28u) & 0xFu)];
#else
    (void)b_cur;
    const float e0 = s_d2[a_cur & 0xFFu];
    const float e1 = s_d2[256u + ((a_cur >> 8u) & 0xFFu)];
    const float e2 = s_d2[512u + ((a_cur >> 16u) & 0xFFu)];
    const float e3 = s_d2[768u + (a_cur >> 24u)];
#endif
    return (e0 + e1) + (e2 + e3);
}

struct S32SgScratch {
    // d2 is >= 128 floats (512 B): reused as tie_c[64]+tie_sm[64] in Top-K
    // and as win[64] (128 B) + fw[64] (256 B) after pass 1 backtrace.
    float d2[S32_SD_LEN];
    atomic_uint ht_st[S32_HT_N];
    atomic_uint ht_min[S32_HT_N];
    atomic_uint hist[64];
    uint beam_c[S32_BEAM];
    uint beam_sm[S32_BEAM];
};

// One 32-lane Metal simdgroup per 16x16 tile for generic u24 families 0,1,3,4.
kernel void kir_metal_viterbi_u24_generic_simd32(
    device const float* src [[buffer(0)]],
    device int8_t* qout [[buffer(1)]],
    device uint* words [[buffer(2)]],
    device uint* bt_scratch [[buffer(3)]],
    constant uint& n_tiles [[buffer(4)]],
#if KIR_WEIGHTED
    device const float* weights [[buffer(5)]],
#endif
    uint tid [[thread_position_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]],
    uint n_tgs [[threadgroups_per_grid]])
{
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint total_sg = n_tgs * S32_NSG;
    const uint sg_global = gid * S32_NSG + sg;

    threadgroup S32SgScratch s_all[S32_NSG];
    threadgroup S32SgScratch* s = &s_all[sg];
    device uint* bt_buf = bt_scratch + (size_t)sg_global * (64u * S32_BEAM);
    threadgroup atomic_uint* ht_st = s->ht_st;
    threadgroup atomic_uint* ht_min = s->ht_min;
    threadgroup ushort* win_buf = (threadgroup ushort*)s->d2;
    threadgroup uint* fw_buf = (threadgroup uint*)(s->d2 + 32u);

    for (uint i = lane; i < S32_HT_N; i += 32u) {
        atomic_store_explicit(&ht_st[i], 0u, memory_order_relaxed);
    }

    const float inf = as_type<float>(0x7F800000u);
    uint tag_seq = 1u;

    for (uint tile = sg_global; tile < n_tiles; tile += total_sg) {
        device const float* ysrc = src + (size_t)tile * 256u;
        const float4 y_lo = ((device const float4*)ysrc)[lane];
        const float4 y_hi = ((device const float4*)ysrc)[32u + lane];
#if KIR_WEIGHTED
        device const float* wsrc = weights + (size_t)tile * 256u;
        const float4 w_lo = ((device const float4*)wsrc)[lane];
        const float4 w_hi = ((device const float4*)wsrc)[32u + lane];
#else
        const float4 w_lo = float4(1.0f);
        const float4 w_hi = float4(1.0f);
#endif

        uint s0_state = 0u;
        for (uint pass = 0u; pass < 2u; pass++) {
            const uint start_state = (pass == 0u) ? 0u : s0_state;
            uint beam_c[4];
            uint beam_sm[4];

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

                const float4 yt_src = (t < 32u) ? y_lo : y_hi;
                const float4 wt_src = (t < 32u) ? w_lo : w_hi;
                const ushort owner_lane = (ushort)(t & 31u);
                const float4 yt = float4(
                    simd_shuffle(yt_src.x, owner_lane),
                    simd_shuffle(yt_src.y, owner_lane),
                    simd_shuffle(yt_src.z, owner_lane),
                    simd_shuffle(yt_src.w, owner_lane));
                const float4 wt = float4(
                    simd_shuffle(wt_src.x, owner_lane),
                    simd_shuffle(wt_src.y, owner_lane),
                    simd_shuffle(wt_src.z, owner_lane),
                    simd_shuffle(wt_src.w, owner_lane));
                const uint k0 = K0[t & 3u];
                const uint k1 = K1[t & 3u];

                if (t > 0u) {
                    s32_fill_sd_sq(lane, yt, wt, s->d2);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }

                uint cc[16];
                uint sm[16];
                _Pragma("clang loop unroll(full)")
                for (uint k = 0u; k < S32_C_PER_LANE; k++) {
                    cc[k] = 0x7F800000u;
                    sm[k] = sm_make(STATE_MASK, 0u);
                }

                if (t == 0u) {
                    const uint reps = BRANCH_N / 32u;
                    const uint base_win = (start_state & STATE_MASK) << KS;
                    if (reps <= S32_C_PER_LANE) {
                        for (uint k = 0u; k < reps; k++) {
                            const uint branch = (k << 5u) | lane;
                            if ((branch & req_mask) == req_val) {
                                const uint win = (base_win | branch) & 0xFFFFFFu;
                                cc[k] = as_type<uint>(s32_eval_step_vec(win, k0, k1, yt, wt, nullptr, 0u, nullptr));
                                sm[k] = sm_make(win & STATE_MASK, meta_pack(0u, branch));
                            }
                        }
                    } else {
                        uint filled = 0u;
                        float worst_c = inf;
                        uint worst_k = 0u;
                        for (uint k = 0u; k < reps; k++) {
                            const uint branch = (k << 5u) | lane;
                            if ((branch & req_mask) != req_val) continue;
                            const uint win = (base_win | branch) & 0xFFFFFFu;
                            const float c_val = s32_eval_step_vec(win, k0, k1, yt, wt, nullptr, 0u, nullptr);
                            const uint cand_sm = sm_make(win & STATE_MASK, meta_pack(0u, branch));
                            if (filled < S32_C_PER_LANE) {
                                cc[filled] = as_type<uint>(c_val);
                                sm[filled] = cand_sm;
                                filled++;
                                if (filled == S32_C_PER_LANE) {
                                    worst_c = -1.0f;
                                    for (uint i = 0u; i < S32_C_PER_LANE; i++) {
                                        const float ci = as_type<float>(cc[i]);
                                        if (ci > worst_c) { worst_c = ci; worst_k = i; }
                                    }
                                }
                            } else if (c_val < worst_c) {
                                cc[worst_k] = as_type<uint>(c_val);
                                sm[worst_k] = cand_sm;
                                worst_c = -1.0f;
                                for (uint i = 0u; i < S32_C_PER_LANE; i++) {
                                    const float ci = as_type<float>(cc[i]);
                                    if (ci > worst_c) { worst_c = ci; worst_k = i; }
                                }
                            }
                        }
                    }
                } else {
                    _Pragma("clang loop unroll(full)")
                    for (uint s_idx = 0u; s_idx < S32_S_PER_LANE; s_idx++) {
                        const uint pi = lane + s_idx * 32u;
                        const float pc = as_type<float>(beam_c[s_idx]);
                        if (pc < 1e29f) {
                            const uint ps = sm_state(beam_sm[s_idx]);
                            const uint base_win = (ps << KS) & 0xFFFFFFu;
#if KIR_FAM == 9 && KIR_KS == 8
                            {
                                uint a_cur = base_win * k0;
                                float e0 = inf, e1 = inf, e2 = inf, e3 = inf;
                                uint b0 = 0xFFFFFFFFu, b1 = 0xFFFFFFFFu, b2 = 0xFFFFFFFFu, b3 = 0xFFFFFFFFu;
                                for (uint br = 0u; br < BRANCH_N; br++, a_cur += k0) {
                                    if (req_mask != 0u && ((br & req_mask) != req_val)) continue;
                                    const float ea = s32_eval_lut_sq(a_cur, 0u, s->d2);
                                    if (ea < e3) {
                                        if (ea < e2) {
                                            e3 = e2; b3 = b2;
                                            if (ea < e1) {
                                                e2 = e1; b2 = b1;
                                                if (ea < e0) { e1 = e0; b1 = b0; e0 = ea; b0 = br; }
                                                else { e1 = ea; b1 = br; }
                                            } else { e2 = ea; b2 = br; }
                                        } else { e3 = ea; b3 = br; }
                                    }
                                }
                                const uint out_base = s_idx * 4u;
                                if (b0 != 0xFFFFFFFFu) { cc[out_base + 0u] = as_type<uint>(pc + e0); sm[out_base + 0u] = sm_make((base_win | b0) & STATE_MASK, meta_pack(pi, b0)); }
                                if (b1 != 0xFFFFFFFFu) { cc[out_base + 1u] = as_type<uint>(pc + e1); sm[out_base + 1u] = sm_make((base_win | b1) & STATE_MASK, meta_pack(pi, b1)); }
                                if (b2 != 0xFFFFFFFFu) { cc[out_base + 2u] = as_type<uint>(pc + e2); sm[out_base + 2u] = sm_make((base_win | b2) & STATE_MASK, meta_pack(pi, b2)); }
                                if (b3 != 0xFFFFFFFFu) { cc[out_base + 3u] = as_type<uint>(pc + e3); sm[out_base + 3u] = sm_make((base_win | b3) & STATE_MASK, meta_pack(pi, b3)); }
                            }
#else
                            _Pragma("clang loop unroll(full)")
                            for (uint h = 0u; h < 2u; h++) {
                                const uint b_start = h * HALF_N;
                                uint a_cur = (base_win + b_start) * k0;
                                uint b_cur = (base_win + b_start) * k1;
                                float e0 = inf, e1 = inf;
                                uint b0 = 0xFFFFFFFFu, b1 = 0xFFFFFFFFu;
                                if (req_mask == 0u) {
                                    for (uint b = 0u; b < HALF_N; b += 2u, a_cur += 2u * k0, b_cur += 2u * k1) {
                                        const float ea = s32_eval_lut_sq(a_cur, b_cur, s->d2);
                                        if (ea < e1) {
                                            const uint br0 = b_start + b;
                                            if (ea < e0) { e1 = e0; b1 = b0; e0 = ea; b0 = br0; }
                                            else { e1 = ea; b1 = br0; }
                                        }
                                        const float eb = s32_eval_lut_sq(a_cur + k0, b_cur + k1, s->d2);
                                        if (eb < e1) {
                                            const uint br1 = b_start + b + 1u;
                                            if (eb < e0) { e1 = e0; b1 = b0; e0 = eb; b0 = br1; }
                                            else { e1 = eb; b1 = br1; }
                                        }
                                    }
                                } else {
                                    for (uint b = 0u; b < HALF_N; b++, a_cur += k0, b_cur += k1) {
                                        const uint branch = b_start + b;
                                        if ((branch & req_mask) != req_val) continue;
                                        const float ea = s32_eval_lut_sq(a_cur, b_cur, s->d2);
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
#endif
                        }
                    }
                }

                if (tag_seq >= 16383u) {
                    for (uint i = lane; i < S32_HT_N; i += 32u) {
                        atomic_store_explicit(&ht_st[i], 0u, memory_order_relaxed);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    tag_seq = 1u;
                }
                const uint tag = tag_seq++;

                ushort slot[16];
                _Pragma("clang loop unroll(full)")
                for (uint k = 0u; k < S32_C_PER_LANE; k++) {
                    slot[k] = 0xFFFFu;
                    if (cc[k] <= FINITE_MAX) {
                        const uint st = sm_state(sm[k]);
                        const uint tagged_st = (tag << 18u) | st;
                        uint h = ((st * 0x9E3779B1u) >> 22u) & S32_HT_MASK;
                        for (uint p = 0u; p < S32_HT_N; p++) {
                            uint cur = atomic_load_explicit(&ht_st[h], memory_order_relaxed);
                            if (cur == tagged_st) { slot[k] = (ushort)h; break; }
                            if ((cur >> 18u) != tag) {
                                if (atomic_compare_exchange_weak_explicit(
                                        &ht_st[h], &cur, tagged_st,
                                        memory_order_relaxed, memory_order_relaxed)) {
                                    atomic_store_explicit(&ht_min[h], 0x7F800000u, memory_order_relaxed);
                                    slot[k] = (ushort)h;
                                    break;
                                }
                                if (cur == tagged_st) { slot[k] = (ushort)h; break; }
                            }
                            h = (h + 1u) & S32_HT_MASK;
                        }
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                _Pragma("clang loop unroll(full)")
                for (uint k = 0u; k < S32_C_PER_LANE; k++) {
                    if (slot[k] != 0xFFFFu) {
                        atomic_fetch_min_explicit(&ht_min[slot[k]], cc[k], memory_order_relaxed);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                uint local_alive = 0u;
                uint lmin = 0x7F800000u;
                uint lmax = 0u;
                _Pragma("clang loop unroll(full)")
                for (uint k = 0u; k < S32_C_PER_LANE; k++) {
                    if (slot[k] != 0xFFFFu) {
                        const uint sl = (uint)slot[k];
                        const uint mc = atomic_load_explicit(&ht_min[sl], memory_order_relaxed);
                        if (cc[k] == mc) {
                            const uint tagged_st = (tag << 18u) | sm_state(sm[k]);
                            uint expected = tagged_st;
                            bool won = false;
                            while (expected == tagged_st) {
                                if (atomic_compare_exchange_weak_explicit(
                                        &ht_st[sl], &expected, 0u,
                                        memory_order_relaxed, memory_order_relaxed)) {
                                    won = true;
                                    break;
                                }
                            }
                            if (won) {
                                local_alive++;
                                lmin = min(lmin, cc[k]);
                                lmax = max(lmax, cc[k]);
                                continue;
                            }
                        }
                        cc[k] = 0x7F800000u;
                    }
                }

                const uint total_alive = simd_sum(local_alive);
                if (total_alive <= S32_BEAM) {
                    uint out_p = simd_prefix_exclusive_sum(local_alive);
                    _Pragma("clang loop unroll(full)")
                    for (uint k = 0u; k < S32_C_PER_LANE; k++) {
                        if (cc[k] <= FINITE_MAX) {
                            s->beam_c[out_p] = cc[k];
                            s->beam_sm[out_p] = sm[k];
                            out_p++;
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint s_idx = 0u; s_idx < S32_S_PER_LANE; s_idx++) {
                        const uint bi = lane + s_idx * 32u;
                        if (bi >= total_alive) {
                            s->beam_c[bi] = 0x7F800000u;
                            s->beam_sm[bi] = sm_make(STATE_MASK, 0u);
                        }
                    }
                } else {
                    threadgroup uint* tie_c = (threadgroup uint*)s->d2;
                    threadgroup uint* tie_sm = tie_c + 64u;
                    uint cmin = simd_min(lmin);
                    uint cmax = simd_max(lmax);
                    uint write_base = 0u;
                    uint rem = S32_BEAM;
                    for (uint iter = 0u; iter < 6u && rem > 0u; iter++) {
                        if (cmin == cmax) {
                            uint lcnt = 0u;
                            _Pragma("clang loop unroll(full)")
                            for (uint k = 0u; k < S32_C_PER_LANE; k++) { if (cc[k] <= FINITE_MAX) lcnt++; }
                            uint off = simd_prefix_exclusive_sum(lcnt);
                            _Pragma("clang loop unroll(full)")
                            for (uint k = 0u; k < S32_C_PER_LANE; k++) {
                                if (cc[k] <= FINITE_MAX) {
                                    if (off < rem) {
                                        s->beam_c[write_base + off] = cc[k];
                                        s->beam_sm[write_base + off] = sm[k];
                                    }
                                    off++;
                                }
                            }
                            rem = 0u;
                            break;
                        }
                        const uint span = cmax - cmin;
                        const uint sh = (span >> 6u) == 0u ? 0u : (32u - clz(span >> 6u));
                        atomic_store_explicit(&s->hist[lane], 0u, memory_order_relaxed);
                        atomic_store_explicit(&s->hist[lane + 32u], 0u, memory_order_relaxed);
                        simdgroup_barrier(mem_flags::mem_threadgroup);

                        uchar bins[16];
                        _Pragma("clang loop unroll(full)")
                        for (uint k = 0u; k < S32_C_PER_LANE; k++) {
                            if (cc[k] <= FINITE_MAX) {
                                const uint bin = min((cc[k] - cmin) >> sh, 63u);
                                bins[k] = (uchar)bin;
                                atomic_fetch_add_explicit(&s->hist[bin], 1u, memory_order_relaxed);
                            } else {
                                bins[k] = 64u;
                            }
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);

                        const uint c0 = atomic_load_explicit(&s->hist[lane], memory_order_relaxed);
                        const uint c1 = atomic_load_explicit(&s->hist[lane + 32u], memory_order_relaxed);
                        const uint sum0 = simd_sum(c0);
                        const uint off0 = simd_prefix_exclusive_sum(c0);
                        const uint off1 = sum0 + simd_prefix_exclusive_sum(c1);

                        const bool is_B0 = (c0 != 0u) && (off0 < rem) && (off0 + c0 >= rem);
                        const bool is_B1 = (c1 != 0u) && (off1 < rem) && (off1 + c1 >= rem);
                        const uint m0 = (uint)(simd_vote::vote_t)simd_ballot(is_B0);
                        const uint m1 = (uint)(simd_vote::vote_t)simd_ballot(is_B1);
                        const uint B = (m0 != 0u) ? (uint)ctz(m0) : (32u + (uint)ctz(m1));
                        const uint base_B = (B < 32u) ? simd_shuffle(off0, (ushort)B) : simd_shuffle(off1, (ushort)(B - 32u));
                        const uint cnt_B  = (B < 32u) ? simd_shuffle(c0, (ushort)B)   : simd_shuffle(c1, (ushort)(B - 32u));

                        uint local_lt = 0u;
                        uint local_eq = 0u;
                        _Pragma("clang loop unroll(full)")
                        for (uint k = 0u; k < S32_C_PER_LANE; k++) {
                            if ((uint)bins[k] < B) local_lt++;
                            else if ((uint)bins[k] == B) local_eq++;
                        }
                        uint out_lt = write_base + simd_prefix_exclusive_sum(local_lt);
                        _Pragma("clang loop unroll(full)")
                        for (uint k = 0u; k < S32_C_PER_LANE; k++) {
                            if ((uint)bins[k] < B) {
                                s->beam_c[out_lt] = cc[k];
                                s->beam_sm[out_lt] = sm[k];
                                out_lt++;
                                cc[k] = 0x7F800000u;
                            } else if ((uint)bins[k] > B) {
                                cc[k] = 0x7F800000u;
                            }
                        }
                        write_base += base_B;
                        rem -= base_B;
                        if (cnt_B <= 64u) {
                            uint tie_p = simd_prefix_exclusive_sum(local_eq);
                            _Pragma("clang loop unroll(full)")
                            for (uint k = 0u; k < S32_C_PER_LANE; k++) {
                                if ((uint)bins[k] == B) {
                                    tie_c[tie_p] = cc[k];
                                    tie_sm[tie_p] = sm[k];
                                    tie_p++;
                                }
                            }
                            simdgroup_barrier(mem_flags::mem_threadgroup);
                            for (uint j = lane; j < cnt_B; j += 32u) {
                                const uint my_c = tie_c[j];
                                uint r = 0u;
                                for (uint m = 0u; m < cnt_B; m++) {
                                    const uint oc = tie_c[m];
                                    if (oc < my_c || (oc == my_c && m < j)) r++;
                                }
                                if (r < rem) {
                                    s->beam_c[write_base + r] = my_c;
                                    s->beam_sm[write_base + r] = tie_sm[j];
                                }
                            }
                            rem = 0u;
                            break;
                        }
                        uint bmin = 0x7F800000u, bmax = 0u;
                        _Pragma("clang loop unroll(full)")
                        for (uint k = 0u; k < S32_C_PER_LANE; k++) {
                            if (cc[k] <= FINITE_MAX) {
                                bmin = min(bmin, cc[k]);
                                bmax = max(bmax, cc[k]);
                            }
                        }
                        cmin = simd_min(bmin);
                        cmax = simd_max(bmax);
                    }
                    if (rem > 0u) {
                        uint lcnt = 0u;
                        _Pragma("clang loop unroll(full)")
                        for (uint k = 0u; k < S32_C_PER_LANE; k++) { if (cc[k] <= FINITE_MAX) lcnt++; }
                        uint off = simd_prefix_exclusive_sum(lcnt);
                        _Pragma("clang loop unroll(full)")
                        for (uint k = 0u; k < S32_C_PER_LANE; k++) {
                            if (cc[k] <= FINITE_MAX) {
                                if (off < rem) {
                                    s->beam_c[write_base + off] = cc[k];
                                    s->beam_sm[write_base + off] = sm[k];
                                }
                                off++;
                            }
                        }
                    }
                }

                simdgroup_barrier(mem_flags::mem_threadgroup);
                _Pragma("clang loop unroll(full)")
                for (uint s_idx = 0u; s_idx < S32_S_PER_LANE; s_idx++) {
                    const uint bi = lane + s_idx * 32u;
                    beam_c[s_idx] = s->beam_c[bi];
                    beam_sm[s_idx] = s->beam_sm[bi];
                    if (pass == 1u) {
                        bt_buf[t * S32_BEAM + bi] = sm_meta(beam_sm[s_idx]);
                    }
                }
            }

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
                // Ensure no lane is still reading s->d2 (tie_c/tie_sm) before aliasing win_buf/fw_buf.
                simdgroup_barrier(mem_flags::mem_threadgroup);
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

        for (uint h = 0u; h < 2u; h++) {
            const uint step = lane + h * 32u;
            uint win = 0u;
            for (int k = 3; k >= 0; k--) {
                const uint st = (step + 64u - (uint)k) & 63u;
                win = (win << KS) | (uint)win_buf[st];
            }
            win &= 0xFFFFFFu;
            const float4 yt = (h == 0u) ? y_lo : y_hi;
            const float4 wt = (h == 0u) ? w_lo : w_hi;
            (void)s32_eval_step_vec(win, K0[step & 3u], K1[step & 3u], yt, wt,
                                    qout + (size_t)tile * 256u, step, fw_buf + step);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (lane < WC) {
            uint cw = 0u;
            for (uint bit = 0u; bit < 32u; bit++) {
                const uint pos = lane * 32u + bit;
                if (pos >= 64u * KS) break;
                const uint st = pos / KS;
                const uint j = pos % KS;
                const uint b = ((uint)win_buf[st] >> (KS - 1u - j)) & 1u;
                cw |= b << (31u - bit);
            }
            words[(size_t)tile * NW + lane] = cw;
        }
#if KIR_FB > 0
        if (lane < (NW - WC)) {
            const uint f = lane;
            uint fw_word = 0u;
            for (uint b = 0u; b < 8u; b++) {
                const uint pos = f * 8u + b;
                const uint step = pos / FB;
                const uint sub = pos % FB;
                const uint bit = ((fw_buf[step] >> sub) & 0x01010101u) << b;
                fw_word |= bit;
            }
            words[(size_t)tile * NW + WC + f] = fw_word;
        }
#endif
    }
}

#endif
