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

#include "viterbi_u24_common.h"

constant uint DELTA = 4u;

// Evaluate one 4-weight step with per-weight fine-bit selection matching the
// CPU scalar/KIR path: f = (y > c), tot = clamp(c + delta*(2f-1), -127, 127),
// then squared error. Select f from the threshold before clamping so words/q
// match CPU scalar/KIR at the +/-127 saturation boundary.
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
        if (f != 0) fw |= 1u << v;
        if (q != nullptr) q[lane * 4u + v] = (int8_t)tot;
        float d = (float)tot - y[v];
        err += d * d;
    }
    if (fw_out != nullptr) *fw_out = (uchar)fw;
    return err;
}

[[max_total_threads_per_threadgroup(256)]]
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
    KIR_BT_DECL
    threadgroup uint s_edge[16];
    threadgroup atomic_uint s_head[CLS_N];
    threadgroup uchar s_next[BEAM];
    threadgroup uint s_flag;
    threadgroup float s_d[128];
    threadgroup atomic_uint s_hist[256];
    threadgroup uint s_off[256];
    threadgroup uint s_tot[8];
    threadgroup uint s_B;
    threadgroup ushort s_win[64];
    threadgroup uchar s_fw[64];
    threadgroup uint s_s0;

    const uint tile = gid;
    s_y[tid] = src[tile * 256u + tid];
    if (tid == 0u) { s_s0 = 0u; s_flag = 0u; }
    for (uint i = tid; i < CLS_N; i += 256u) atomic_store_explicit(&s_head[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inf = as_type<float>(0x7F800000u);
    for (uint pass = 0u; pass < 2u; pass++) {
        const uint start_state = (pass == 0u) ? 0u : s_s0;
        for (uint t = 0u; t < 64u; t++) {
            uint req_mask, req_val;
            kir_closing_mask(t, pass, start_state, req_mask, req_val);

            const uint k0 = K0[t & 3u];

            if (tid < 124u) {
                const uint v = tid / 31u;
                const int c = (int)(tid % 31u) - 15;
                const float yv = s_y[t * 4u + v];
                const int f = (yv > (float)c) ? 1 : 0;
                const int tot = c + (int)DELTA * (2 * f - 1);
                s_d[v * 32u + (uint)(c + 15)] = (float)tot - yv;
            }
            uint64_t cur_key = 0u;
            uint base = 0u;
            if (t > 0u) {
                cur_key = key_make(sm_state(s_sm[tid >> 1u]), as_type<float>(s_c[tid >> 1u]));
                base = s_c[0];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            const uint pi = tid >> 1u;
            const uint hsel = tid & 1u;
            const uint ps = key_state(cur_key);
            const float pc = key_cost(cur_key);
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
            } else if (pc < 1e29f) {
                const uint b_start = hsel * HALF_N;
                const uint base_win = (ps << KS) & 0xFFFFFFu;
                uint a = (base_win + b_start) * k0;
                uint b0 = 0xFFFFFFFFu, b1 = 0xFFFFFFFFu;
                if (req_mask == 0u) {
                    for (uint b = 0u; b < HALF_N; b += 2u, a += 2u * k0) {
                        const uint br0 = b_start + b;
                        const uint br1 = br0 + 1u;
                        const float t_a = pc + kir_tri_eval_lut<false>(a, s_d);
                        const float t_b = pc + kir_tri_eval_lut<false>(a + k0, s_d);
                        if (t_a < c0) { c1 = c0; b1 = b0; c0 = t_a; b0 = br0; }
                        else if (t_a < c1) { c1 = t_a; b1 = br0; }
                        if (t_b < c0) { c1 = c0; b1 = b0; c0 = t_b; b0 = br1; }
                        else if (t_b < c1) { c1 = t_b; b1 = br1; }
                    }
                } else {
                    for (uint b = 0u; b < HALF_N; b++, a += k0) {
                        const uint branch = b_start + b;
                        if ((branch & req_mask) != req_val) continue;
                        const float tot = pc + kir_tri_eval_lut<false>(a, s_d);
                        if (tot < c0) { c1 = c0; b1 = b0; c0 = tot; b0 = branch; }
                        else if (tot < c1) { c1 = tot; b1 = branch; }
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
            uint ca = as_type<uint>(c0);
            uint sa = sm_make(st0, mt0);
            uint cb = as_type<uint>(c1);
            uint sb = sm_make(st1, mt1);
            kir_tg_fast_prune_step<256u>(ca, sa, cb, sb, cur_key, base, tid, t, pass,
                                         s_c, s_sm, s_edge, s_head, s_next, s_flag,
                                         s_hist, s_off, s_tot, s_B, KIR_BT_ARGS);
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
        (void)eval_step(win, K0[tid & 3u], s_y + tid * 4u,
                        qout + tile * 256u, tid, s_fw + tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < WC) {
        words[tile * NW + tid] = kir_pack_coarse_word(tid, s_win);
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

static inline float s32_eval_step_f1(uint win, uint k0, float4 y,
                                     device int8_t* q, uint lane,
                                     threadgroup uchar* fw_out) {
    const uint a = (win & 0xFFFFFFu) * k0;
    const uint hi = (a >> 4u) & 0x0F0F0F0Fu;
    const uint lo = a & 0x0F0F0F0Fu;
    float err = 0.0f;
    uint fw = 0u;
    for (uint v = 0u; v < 4u; v++) {
        const int hv = (int)((hi >> (8u * v)) & 0x0Fu);
        const int lv = (int)((lo >> (8u * v)) & 0x0Fu);
        const int c = hv - lv;
        const int f = (y[v] > (float)c) ? 1 : 0;
        const int tot = max(-127, min(127, c + (int)DELTA * (2 * f - 1)));
        if (f != 0) fw |= 1u << v;
        if (q != nullptr) q[lane * 4u + v] = (int8_t)tot;
        const float d = (float)tot - y[v];
        err += d * d;
    }
    if (fw_out != nullptr) *fw_out = (uchar)fw;
    return err;
}

struct S32SgScratch {
    float d2[128];
    atomic_uint ht_st[S32_HT_N];
    atomic_uint ht_min[S32_HT_N];
    atomic_uint hist[64];
    uint beam_c[S32_BEAM];
    uint beam_sm[S32_BEAM];
    ushort win[64];
    uchar fw[64];
};

// One 32-lane Metal simdgroup per 16x16 tile, packing S32_NSG simdgroups per
// threadgroup with lock-free threadgroup hash dedup and 64-bin fused top-k.
kernel void kir_metal_viterbi_u24_f1_k2p75_simd32(
    device const float* src [[buffer(0)]],
    device int8_t* qout [[buffer(1)]],
    device uint* words [[buffer(2)]],
    device uint* bt_scratch [[buffer(3)]],
    constant uint& n_tiles [[buffer(4)]],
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

    for (uint i = lane; i < S32_HT_N; i += 32u) {
        atomic_store_explicit(&ht_st[i], 0u, memory_order_relaxed);
    }

    const float inf = as_type<float>(0x7F800000u);
    uint tag_seq = 1u;

    for (uint tile = sg_global; tile < n_tiles; tile += total_sg) {
        device const float* ysrc = src + (size_t)tile * 256u;
        const float4 y_lo = ((device const float4*)ysrc)[lane];
        const float4 y_hi = ((device const float4*)ysrc)[32u + lane];

        uint s0_state = 0u;
        for (uint pass = 0u; pass < 2u; pass++) {
            const uint start_state = (pass == 0u) ? 0u : s0_state;
            uint beam_c[4];
            uint beam_sm[4];

            for (uint t = 0u; t < 64u; t++) {
                uint req_mask, req_val;
                kir_closing_mask(t, pass, start_state, req_mask, req_val);

                const float4 yt_src = (t < 32u) ? y_lo : y_hi;
                const ushort owner_lane = (ushort)(t & 31u);
                const float4 yt = float4(
                    simd_shuffle(yt_src.x, owner_lane),
                    simd_shuffle(yt_src.y, owner_lane),
                    simd_shuffle(yt_src.z, owner_lane),
                    simd_shuffle(yt_src.w, owner_lane));
                const uint k0 = K0[t & 3u];

                if (t > 0u) {
                    if (lane < 31u) {
                        const int c = (int)lane - 15;
                        for (uint v = 0u; v < 4u; v++) {
                            const float yv = yt[v];
                            const int f = (yv > (float)c) ? 1 : 0;
                            const int tot = c + (int)DELTA * (2 * f - 1);
                            const float d = (float)tot - yv;
                            s->d2[v * 32u + lane] = d * d;
                        }
                    }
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
                    KIR_S32_T0_EVAL(s32_eval_step_f1(win, k0, yt, nullptr, 0u, nullptr));
                } else {
                    kir_s32_expand_tri(lane, k0, req_mask, req_val, inf, s->d2,
                                       beam_c, beam_sm, cc, sm);
                }

                KIR_S32_DEDUP_SELECT_STORE(lane, t, pass, tag_seq, cc, sm, beam_c, beam_sm,
                                           s->d2, s->beam_c, s->beam_sm, s->hist,
                                           ht_st, ht_min, bt_buf);
            }

            kir_s32_finish_pass<false>(lane, pass, beam_c, beam_sm, bt_buf, s0_state, s->win);
        }

        for (uint h = 0u; h < 2u; h++) {
            const uint step = lane + h * 32u;
            const uint win = kir_assemble_win(step, s->win);
            const float4 yt = (h == 0u) ? y_lo : y_hi;
            (void)s32_eval_step_f1(win, K0[step & 3u], yt,
                                   qout + (size_t)tile * 256u, step, s->fw + step);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (lane < WC) {
            words[(size_t)tile * NW + lane] = kir_pack_coarse_word(lane, s->win);
        }
        if (lane < (NW - WC)) {
            const uint f = lane;
            uint fw_word = 0u;
            for (uint j = 0u; j < 8u; j++) {
                const uint m = (uint)s->fw[f * 8u + j];
                for (uint v = 0u; v < 4u; v++) {
                    fw_word |= ((m >> v) & 1u) << (8u * v + j);
                }
            }
            words[(size_t)tile * NW + WC + f] = fw_word;
        }
    }
}
