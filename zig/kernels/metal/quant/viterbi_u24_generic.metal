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

static void bitonic(threadgroup uint64_t* key, threadgroup uint* meta, uint tid) {
    for (uint k = 2u; k <= CAND; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            for (uint h = 0u; h < 2u; h++) {
                const uint idx = tid + h * 256u;
                const uint i = idx ^ j;
                if (i > idx) {
                    const bool up = ((idx & k) == 0u);
                    const bool gt = key[idx] > key[i];
                    if (gt == up) {
                        const uint64_t tk = key[idx];
                        key[idx] = key[i];
                        key[i] = tk;
                        const uint tm = meta[idx];
                        meta[idx] = meta[i];
                        meta[i] = tm;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

static void bitonic_cost(threadgroup uint64_t* key, threadgroup uint* meta, uint tid) {
    for (uint k = 2u; k <= CAND; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            for (uint h = 0u; h < 2u; h++) {
                const uint idx = tid + h * 256u;
                const uint i = idx ^ j;
                if (i > idx) {
                    const bool up = ((idx & k) == 0u);
                    const bool gt = key_cost(key[idx]) > key_cost(key[i]);
                    if (gt == up) {
                        const uint64_t tk = key[idx];
                        key[idx] = key[i];
                        key[i] = tk;
                        const uint tm = meta[idx];
                        meta[idx] = meta[i];
                        meta[i] = tm;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void kir_metal_viterbi_u24_generic(
    device const float* src [[buffer(0)]],
    device int8_t* qout [[buffer(1)]],
    device uint* words [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]])
{
    threadgroup float s_y[64 * 4];
    threadgroup uint64_t s_key[CAND];
    threadgroup uint s_meta[CAND];
    threadgroup uchar s_prev[64 * BEAM];
    threadgroup ushort s_br[64 * BEAM];
    threadgroup ushort s_win[64];
    threadgroup uint s_fw[64];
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
            const uint k1 = K1[t & 3u];

            uint64_t cur_key = 0u;
            if (t > 0u) {
                cur_key = s_key[tid >> 1u];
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
                    for (uint b = 0u; b < HALF_N; b++) {
                        const uint branch = b_start + b;
                        if ((branch & req_mask) != req_val) continue;
                        const uint win = ((ps << KS) | branch) & 0xFFFFFFu;
                        const float tot = pc + eval_step(win, k0, k1, s_y + t * 4u, nullptr, 0u, nullptr);
                        const uint nst = win & STATE_MASK;
                        const uint meta = meta_pack(pi, branch);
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
            }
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
