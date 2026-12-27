// HIX2-KIR-METAL: generic u24 trellis families `u24_tri` (0), `u24_ih4s`
// (1), `u24_p3sum` (3), `u24_p4sum` (4) with 0..4 fine bits per weight, plus
// `plain8` (fam 6) and `v7_mxfp_e2m1` (fam 9). One 256-thread threadgroup per
// 16x16 tile. Scalar compute, not NAX. Top-128 beam, 512 candidates, matching
// the CPU reference search in src/quantizer/hi2_v62.zig.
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

#if KIR_KS < 6 || KIR_KS > 12
#error "viterbi_u24_generic supports KIR_KS 6..12"
#endif
#if KIR_FB > 4
#error "viterbi_u24_generic supports KIR_FB 0..4"
#endif
#if KIR_FAM != 0 && KIR_FAM != 1 && KIR_FAM != 3 && KIR_FAM != 4 && KIR_FAM != 9
#error "viterbi_u24_generic supports KIR_FAM 0, 1, 3, 4, 9 or plain8 (6)"
#endif

#if KIR_KS <= 9
#define KIR_HIST_BINS 256u
#define KIR_SORT_UNROLL _Pragma("clang loop unroll(full)")
#define KIR_SORT_SLOW_UNROLL _Pragma("clang loop unroll(full)")
#else
#define KIR_HIST_BINS 128u
#define KIR_SORT_UNROLL
#define KIR_SORT_SLOW_UNROLL
#endif

#ifndef KIR_NSG
#if KIR_FAM == 4
#define KIR_NSG 2u
#else
#define KIR_NSG 3u
#endif
#endif

#include "viterbi_u24_common.h"

constant uint FB = KIR_FB;
constant uint DELTA = KIR_DELTA;
constant uint K1[4] = {0xA3BAE7u, 0x541CA5u, 0x64AA37u, 0xB0A0D3u};
constant int CB3_A[8] = {-38, -20, -10, -3, 3, 10, 20, 38};
constant int CB3_B[8] = {-21, -11, -5, -1, 1, 5, 11, 21};
constant int CB4_A[16] = {-54, -40, -30, -23, -17, -12, -7, -2,
                          2, 7, 12, 17, 23, 30, 40, 54};
constant int CB4_B[16] = {-26, -18, -14, -10, -7, -5, -3, -1,
                          1, 3, 5, 7, 10, 14, 18, 26};
constant int OCP_E2M1_X2_LUT[16] = {0, 1, 2, 3, 4, 6, 8, 12,
                                    0, -1, -2, -3, -4, -6, -8, -12};

#ifndef KIR_WEIGHTED
#define KIR_WEIGHTED 0u
#endif

#if KIR_KS <= 9 || KIR_FAM != 4
#define KIR_USE_SD_LUT 1
#else
#define KIR_USE_SD_LUT 0
#endif

#if KIR_FAM == 0 || KIR_FAM == 9
constant uint SD_LEN = 128u;
#elif KIR_FAM == 1 || KIR_FAM == 3
constant uint SD_LEN = 256u;
#else
constant uint SD_LEN = 1024u;
#endif

static inline int kir_fine_tot(int c, float yv, thread uint* fw_acc, uint v) {
#if KIR_FB == 0
    (void)yv; (void)fw_acc; (void)v;
    return c;
#elif KIR_FB == 1
    const int f = (yv > (float)c) ? 1 : 0;
    if (fw_acc != nullptr) *fw_acc |= ((uint)f) << (8u * v);
    return kir_clamp_int(c + (int)DELTA * (2 * f - 1), -127, 127);
#elif KIR_FB == 2
    const float dscale = (float)DELTA;
    const float arg = (yv - (float)c) / (2.0f * dscale) + 1.5f;
    float r = kir_round_even_f32(arg);
    if (r < 0.0f) r = 0.0f;
    if (r > 3.0f) r = 3.0f;
    const int f = (int)r;
    if (fw_acc != nullptr) *fw_acc |= ((uint)f) << (8u * v);
    return kir_clamp_int(c + (int)DELTA * (2 * f - 3), -127, 127);
#else
    const int fmax = (1 << KIR_FB) - 1;
    const int bias = 1 << (KIR_FB - 1);
    const float arg = (yv - (float)c) / (float)DELTA;
    float r = kir_round_even_f32(arg) + (float)bias;
    if (r < 0.0f) r = 0.0f;
    if (r > (float)fmax) r = (float)fmax;
    const int f = (int)r;
    if (fw_acc != nullptr) *fw_acc |= ((uint)f) << (8u * v);
    return kir_clamp_int(c + (int)DELTA * (f - bias), -127, 127);
#endif
}

static inline void kir_decode_base4(uint win, uint k0, uint k1, thread int* base) {
    const uint x = win & 0xFFFFFFu;
    const uint a = x * k0;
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
        const uint bk = (a >> (8u * v)) & 0xFFu;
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
        const uint bk = (a >> (8u * v)) & 0xFFu;
        base[v] = CB4_A[(bk >> 4u) & 15u] + CB4_B[bk & 15u];
    }
#endif
}

template <bool WEIGHTED>
static inline float eval_step_impl(uint win, uint k0, uint k1,
                                   float4 y, float4 wt,
                                   device int8_t* q, uint lane,
                                   threadgroup uint* fw_out) {
    int base[4];
    kir_decode_base4(win, k0, k1, base);
    float err = 0.0f;
    uint fw = 0u;
    for (uint v = 0u; v < 4u; v++) {
        const float yv = y[v];
        const int tot = kir_fine_tot(base[v], yv, &fw, v);
        if (q != nullptr) q[lane * 4u + v] = (int8_t)tot;
        const float d = (float)tot - yv;
        if (WEIGHTED) err += wt[v] * d * d;
        else { (void)wt; err += d * d; }
    }
    if (fw_out != nullptr) *fw_out = fw;
    return err;
}

static inline float eval_step(uint win, uint k0, uint k1,
                              threadgroup const float* y,
                              device int8_t* q, uint lane,
                              threadgroup uint* fw_out) {
    return eval_step_impl<false>(win, k0, k1, float4(y[0], y[1], y[2], y[3]),
                                 float4(1.0f), q, lane, fw_out);
}

static inline void fill_sd(uint tid, threadgroup const float* yt, threadgroup float* s_d) {
#if KIR_FAM == 0
    if (tid < 124u) {
        const uint v = tid / 31u;
        const int c = (int)(tid % 31u) - 15;
        s_d[v * 32u + (uint)(c + 15)] = (float)kir_fine_tot(c, yt[v], nullptr, 0u) - yt[v];
    }
#elif KIR_FAM == 1
    if (tid < 244u) {
        const uint v = tid / 61u;
        const int c = (int)(tid % 61u) - 30;
        s_d[v * 64u + (uint)(c + 30)] = (float)kir_fine_tot(c, yt[v], nullptr, 0u) - yt[v];
    }
#elif KIR_FAM == 3
    {
        const uint v = tid >> 6u;
        const uint idx6 = tid & 63u;
        const int c = CB3_A[idx6 >> 3u] + CB3_B[idx6 & 7u];
        s_d[tid] = (float)kir_fine_tot(c, yt[v], nullptr, 0u) - yt[v];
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
        s_d[v * 256u + tid] = (float)kir_fine_tot(c, yt[v], nullptr, 0u) - yt[v];
    }
#endif
}

template <bool SQUARED, bool P3SUM_128 = false>
static inline float eval_lut_fam(uint a_cur, uint b_cur, threadgroup const float* s_d) {
#if KIR_FAM == 0
    (void)b_cur;
    return SQUARED ? kir_tri_eval_lut_sq(a_cur, s_d) : kir_tri_eval_lut<false>(a_cur, s_d);
#else
#if KIR_FAM == 1
    const uint pos = (a_cur & 0x0F0F0F0Fu) + ((a_cur >> 4u) & 0x0F0F0F0Fu);
    const uint neg = (b_cur & 0x0F0F0F0Fu) + ((b_cur >> 4u) & 0x0F0F0F0Fu);
    const uint u = (pos + 0x1E1E1E1Eu) - neg;
    const float d0 = s_d[u & 0x3Fu];
    const float d1 = s_d[64u + ((u >> 8u) & 0x3Fu)];
    const float d2 = s_d[128u + ((u >> 16u) & 0x3Fu)];
    const float d3 = s_d[192u + (u >> 24u)];
#elif KIR_FAM == 3
    (void)b_cur;
    float d0, d1, d2, d3;
    if (P3SUM_128) {
        const uint a1 = a_cur >> 1u;
        d0 = s_d[a1 & 0x7Fu];
        d1 = s_d[128u + ((a1 >> 8u) & 0x7Fu)];
        d2 = s_d[256u + ((a1 >> 16u) & 0x7Fu)];
        d3 = s_d[384u + ((a1 >> 24u) & 0x7Fu)];
    } else {
        d0 = s_d[((a_cur >> 2u) & 0x38u) | ((a_cur >> 1u) & 0x7u)];
        d1 = s_d[64u + (((a_cur >> 10u) & 0x38u) | ((a_cur >> 9u) & 0x7u))];
        d2 = s_d[128u + (((a_cur >> 18u) & 0x38u) | ((a_cur >> 17u) & 0x7u))];
        d3 = s_d[192u + (((a_cur >> 26u) & 0x38u) | ((a_cur >> 25u) & 0x7u))];
    }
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
    if (SQUARED) return (d0 + d1) + (d2 + d3);
    float err = d0 * d0;
    err += d1 * d1;
    err += d2 * d2;
    err += d3 * d3;
    return err;
#endif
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
    KIR_BT_DECL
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
            uint req_mask, req_val;
            kir_closing_mask(t, pass, start_state, req_mask, req_val);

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
                            c1 = c0; st1 = st0; mt1 = mt0; c0 = tot; st0 = nst; mt0 = meta;
                        } else if (tot < c1) {
                            c1 = tot; st1 = nst; mt1 = meta;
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
                            const float t_a = pc + eval_lut_fam<false>(a_cur, b_cur, s_d);
                            const float t_b = pc + eval_lut_fam<false>(a_cur + k0, b_cur + k1, s_d);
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
                            const float tot = pc + eval_lut_fam<false>(a_cur, b_cur, s_d);
#else
                            const float tot = pc + eval_step(base_win | branch, k0, k1, s_y + t * 4u, nullptr, 0u, nullptr);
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
                            const float tot = pc + eval_lut_fam<false>(a_cur, b_cur, s_d);
#else
                            const float tot = pc + eval_step(base_win | branch, k0, k1, s_y + t * 4u, nullptr, 0u, nullptr);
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
            kir_tg_fast_prune_step<HIST_BINS>(ca, sa, cb, sb, cur_key, base, tid, t, pass,
                                              s_c, s_sm, s_edge, s_head, s_next, s_flag,
                                              s_hist, s_off, s_tot, s_B, KIR_BT_ARGS);
#else
            kir_tg_sort_dedup_store<false>(ca, sa, cb, sb, s_c, s_sm, s_edge, tid, t, pass, KIR_BT_ARGS);
#endif
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (pass == 0u && tid == 0u) s_s0 = sm_state(s_sm[0]) & STATE_MASK;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        kir_bt_trace(s_win, KIR_BT_ARGS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        const uint win = kir_assemble_win(tid, s_win);
        (void)eval_step(win, K0[tid & 3u], K1[tid & 3u],
                        s_y + tid * 4u, qout + tile * 256u, tid, s_fw + tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < WC) {
        words[tile * NW + tid] = kir_pack_coarse_word(tid, s_win);
#if KIR_FB > 0
    } else if (tid < NW) {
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

static inline void s32_fill_sd_sq(uint lane, float4 yt, float4 wt, threadgroup float* s_d2) {
#if KIR_FAM == 0
    for (uint idx = lane; idx < 124u; idx += 32u) {
        const uint v = idx / 31u;
        const int c = (int)(idx % 31u) - 15;
        const float d = (float)kir_fine_tot(c, yt[v], nullptr, 0u) - yt[v];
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
        const float d = (float)kir_fine_tot(c, yt[v], nullptr, 0u) - yt[v];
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
        const uint a_hi = idx6 >> 3u;
        const uint b_lo = idx6 & 7u;
        const int c = CB3_A[a_hi] + CB3_B[b_lo];
        const float d = (float)kir_fine_tot(c, yt[v], nullptr, 0u) - yt[v];
#if KIR_WEIGHTED
        const float e = wt[v] * d * d;
#else
        (void)wt;
        const float e = d * d;
#endif
        const uint slot = (v << 7u) | (a_hi << 4u) | b_lo;
        s_d2[slot] = e;
        s_d2[slot | 8u] = e;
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
            const float d = (float)kir_fine_tot(c, yt[v], nullptr, 0u) - yt[v];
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

#if KIR_FAM == 3
constant uint S32_SD_LEN = 512u;
struct S32SgScratch {
    // Overlap 128-entry-per-lane p3sum LUT (2048 B) with Top-K selection scratch
    // (tie[128]+beam_c[<=128]+beam_sm[<=128]+hist[64] <= 1792 B) and post-backtrace
    // win[64]+fw[64] (384 B). Total for BEAM=128 is 10,240 B (3 * 10,240 = 30,720 B < 32 KB).
    union {
        float d2[S32_SD_LEN];
        struct {
            uint tie[128];
            uint beam_c[S32_BEAM];
            uint beam_sm[S32_BEAM];
            atomic_uint hist[64];
        } sel;
    } u;
    atomic_uint ht_st[S32_HT_N];
    atomic_uint ht_min[S32_HT_N];
};
#define KIR_S32_D2(S) ((S)->u.d2)
#define KIR_S32_BEAM_C(S) ((S)->u.sel.beam_c)
#define KIR_S32_BEAM_SM(S) ((S)->u.sel.beam_sm)
#define KIR_S32_HIST(S) ((S)->u.sel.hist)
#else
struct S32SgScratch {
    // d2 is >= 128 floats (512 B): reused as tie_c[64]+tie_sm[64] in Top-K
    // and as win[64] (128 B) + fw[64] (256 B) after pass 1 backtrace.
    float d2[SD_LEN];
    atomic_uint ht_st[S32_HT_N];
    atomic_uint ht_min[S32_HT_N];
    atomic_uint hist[64];
    uint beam_c[S32_BEAM];
    uint beam_sm[S32_BEAM];
};
#define KIR_S32_D2(S) ((S)->d2)
#define KIR_S32_BEAM_C(S) ((S)->beam_c)
#define KIR_S32_BEAM_SM(S) ((S)->beam_sm)
#define KIR_S32_HIST(S) ((S)->hist)
#endif
static_assert(sizeof(S32SgScratch) * S32_NSG <= 32768u,
              "S32SgScratch threadgroup memory exceeds 32 KB");

// One 32-lane Metal simdgroup per 16x16 tile for generic u24 families 0,1,3,4,9.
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
    threadgroup ushort* win_buf = (threadgroup ushort*)KIR_S32_D2(s);
    threadgroup uint* fw_buf = (threadgroup uint*)(KIR_S32_D2(s) + 32u);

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
                uint req_mask, req_val;
                kir_closing_mask(t, pass, start_state, req_mask, req_val);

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
#if KIR_FAM == 1
                const uint k1 = K1[t & 3u];
#else
                const uint k1 = 0u;
#endif

                if (t > 0u) {
#if KIR_FAM == 3
                    // Separate prior step's u.sel.beam_c/beam_sm reads from u.d2 writes.
                    simdgroup_barrier(mem_flags::mem_threadgroup);
#endif
                    s32_fill_sd_sq(lane, yt, wt, KIR_S32_D2(s));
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
                    KIR_S32_T0_EVAL(eval_step_impl<(KIR_WEIGHTED != 0u)>(win, k0, k1, yt, wt, nullptr, 0u, nullptr));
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
                                    const float ea = eval_lut_fam<true, false>(a_cur, 0u, KIR_S32_D2(s));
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
#if KIR_FAM == 1
                                uint b_cur = (base_win + b_start) * k1;
#endif
                                float e0 = inf, e1 = inf;
                                uint b0 = 0xFFFFFFFFu, b1 = 0xFFFFFFFFu;
                                if (req_mask == 0u) {
#if KIR_FAM == 1
                                    for (uint b = 0u; b < HALF_N; b += 2u, a_cur += 2u * k0, b_cur += 2u * k1) {
                                        const float ea = eval_lut_fam<true, false>(a_cur, b_cur, KIR_S32_D2(s));
                                        if (ea < e1) {
                                            const uint br0 = b_start + b;
                                            if (ea < e0) { e1 = e0; b1 = b0; e0 = ea; b0 = br0; }
                                            else { e1 = ea; b1 = br0; }
                                        }
                                        const float eb = eval_lut_fam<true, false>(a_cur + k0, b_cur + k1, KIR_S32_D2(s));
                                        if (eb < e1) {
                                            const uint br1 = b_start + b + 1u;
                                            if (eb < e0) { e1 = e0; b1 = b0; e0 = eb; b0 = br1; }
                                            else { e1 = eb; b1 = br1; }
                                        }
                                    }
#else
                                    // HALF_N >= 32 (KIR_KS >= 6), always divisible by 4.
                                    for (uint b = 0u; b < HALF_N; b += 4u, a_cur += 4u * k0) {
                                        const float e_0 = eval_lut_fam<true, (KIR_FAM == 3)>(a_cur, 0u, KIR_S32_D2(s));
                                        const float e_1 = eval_lut_fam<true, (KIR_FAM == 3)>(a_cur + k0, 0u, KIR_S32_D2(s));
                                        const float e_2 = eval_lut_fam<true, (KIR_FAM == 3)>(a_cur + 2u * k0, 0u, KIR_S32_D2(s));
                                        const float e_3 = eval_lut_fam<true, (KIR_FAM == 3)>(a_cur + 3u * k0, 0u, KIR_S32_D2(s));
                                        if (e_0 < e1) {
                                            const uint br = b_start + b;
                                            if (e_0 < e0) { e1 = e0; b1 = b0; e0 = e_0; b0 = br; }
                                            else { e1 = e_0; b1 = br; }
                                        }
                                        if (e_1 < e1) {
                                            const uint br = b_start + b + 1u;
                                            if (e_1 < e0) { e1 = e0; b1 = b0; e0 = e_1; b0 = br; }
                                            else { e1 = e_1; b1 = br; }
                                        }
                                        if (e_2 < e1) {
                                            const uint br = b_start + b + 2u;
                                            if (e_2 < e0) { e1 = e0; b1 = b0; e0 = e_2; b0 = br; }
                                            else { e1 = e_2; b1 = br; }
                                        }
                                        if (e_3 < e1) {
                                            const uint br = b_start + b + 3u;
                                            if (e_3 < e0) { e1 = e0; b1 = b0; e0 = e_3; b0 = br; }
                                            else { e1 = e_3; b1 = br; }
                                        }
                                    }
#endif
                                } else {
#if KIR_FAM == 1
                                    for (uint b = 0u; b < HALF_N; b++, a_cur += k0, b_cur += k1) {
                                        const uint branch = b_start + b;
                                        if ((branch & req_mask) != req_val) continue;
                                        const float ea = eval_lut_fam<true, false>(a_cur, b_cur, KIR_S32_D2(s));
                                        if (ea < e1) {
                                            if (ea < e0) { e1 = e0; b1 = b0; e0 = ea; b0 = branch; }
                                            else { e1 = ea; b1 = branch; }
                                        }
                                    }
#else
                                    for (uint b = 0u; b < HALF_N; b++, a_cur += k0) {
                                        const uint branch = b_start + b;
                                        if ((branch & req_mask) != req_val) continue;
                                        const float ea = eval_lut_fam<true, (KIR_FAM == 3)>(a_cur, 0u, KIR_S32_D2(s));
                                        if (ea < e1) {
                                            if (ea < e0) { e1 = e0; b1 = b0; e0 = ea; b0 = branch; }
                                            else { e1 = ea; b1 = branch; }
                                        }
                                    }
#endif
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

                KIR_S32_DEDUP_SELECT_STORE(lane, t, pass, tag_seq, cc, sm, beam_c, beam_sm,
                                           KIR_S32_D2(s), KIR_S32_BEAM_C(s), KIR_S32_BEAM_SM(s), KIR_S32_HIST(s),
                                           ht_st, ht_min, bt_buf);
            }

            kir_s32_finish_pass<true>(lane, pass, beam_c, beam_sm, bt_buf, s0_state, win_buf);
        }

        for (uint h = 0u; h < 2u; h++) {
            const uint step = lane + h * 32u;
            const uint win = kir_assemble_win(step, win_buf);
            const float4 yt = (h == 0u) ? y_lo : y_hi;
            const float4 wt = (h == 0u) ? w_lo : w_hi;
            (void)eval_step_impl<(KIR_WEIGHTED != 0u)>(win, K0[step & 3u], K1[step & 3u], yt, wt,
                                                       qout + (size_t)tile * 256u, step, fw_buf + step);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (lane < WC) {
            words[(size_t)tile * NW + lane] = kir_pack_coarse_word(lane, win_buf);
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
