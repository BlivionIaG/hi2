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

#include "viterbi_u24_common.h"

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

[[max_total_threads_per_threadgroup(256)]]
kernel void kir_metal_viterbi_u24_k2p5(
    device const float* src [[buffer(0)]],
    device int8_t* qout [[buffer(1)]],
    device uint* words [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]])
{
    threadgroup float s_d[128];
    threadgroup uint s_c[CAND];
    threadgroup uint s_sm[CAND];
    KIR_BT_DECL
    threadgroup uint s_edge[16];
#if KIR_KS <= 10
    threadgroup atomic_uint s_head[CLS_N];
    threadgroup uchar s_next[BEAM];
    threadgroup uint s_flag;
    threadgroup atomic_uint s_hist[256];
    threadgroup uint s_off[256];
    threadgroup uint s_tot[8];
    threadgroup uint s_B;
#endif
    threadgroup ushort s_win[64];
    threadgroup uint s_s0;

    const uint tile = gid;
    device const float* ysrc = src + tile * 256u;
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

            uint64_t cur_key = 0u;
            uint base = 0u;
            if (t > 0u) {
                if (tid < 124u) {
                    const uint v = tid / 31u;
                    const int c = (int)(tid % 31u) - 15;
                    s_d[v * 32u + (uint)(c + 15)] = (float)c - ysrc[t * 4u + v];
                }
                cur_key = key_make(sm_state(s_sm[tid >> 1u]), as_type<float>(s_c[tid >> 1u]));
                base = s_c[0];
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
                        c1 = c0; st1 = st0; c0 = tot; st0 = nst;
                    } else if (tot < c1) {
                        c1 = tot; st1 = nst;
                    }
                }
            } else {
                prev_idx = tid >> 1u;
                const uint hsel = tid & 1u;
                const uint ps = key_state(cur_key);
                const float pc = key_cost(cur_key);
                const bool active = (pc < 1e29f);
                const uint b_start = hsel * HALF_N;
                uint nst = ((ps << KS) & STATE_MASK) | b_start;
                uint a = (((ps << KS) | b_start) & 0xFFFFFFu) * k0;
                if (req_mask == 0u) {
                    if (active) {
                        for (uint b = 0u; b < HALF_N; b += 2u, a += 2u * k0, nst += 2u) {
                            const float t_a = pc + kir_tri_eval_lut<true>(a, s_d);
                            const float t_b = pc + kir_tri_eval_lut<true>(a + k0, s_d);
                            if (t_a < c0) { c1 = c0; st1 = st0; c0 = t_a; st0 = nst; }
                            else if (t_a < c1) { c1 = t_a; st1 = nst; }
                            if (t_b < c0) { c1 = c0; st1 = st0; c0 = t_b; st0 = nst + 1u; }
                            else if (t_b < c1) { c1 = t_b; st1 = nst + 1u; }
                        }
                    }
                } else if (active) {
                    uint branch = b_start;
                    for (uint b = 0u; b < HALF_N; b++) {
                        if ((branch & req_mask) == req_val) {
                            const float tot = pc + kir_tri_eval_lut<true>(a, s_d);
                            if (tot < c0) {
                                c1 = c0; st1 = st0; c0 = tot; st0 = nst;
                            } else if (tot < c1) {
                                c1 = tot; st1 = nst;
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
#if KIR_KS <= 10
            kir_tg_fast_prune_step<256u>(ca, sa, cb, sb, cur_key, base, tid, t, pass,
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
        (void)eval_step(win, K0[tid & 3u], ysrc + tid * 4u, qout + tile * 256u, tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < NW) {
        words[tile * NW + tid] = kir_pack_coarse_word(tid, s_win);
    }
}

static inline float s32_eval_step_fb0(uint win, uint k0, float4 y,
                                      device int8_t* q, uint lane) {
    const uint a = (win & 0xFFFFFFu) * k0;
    const uint hi = (a >> 4u) & 0x0F0F0F0Fu;
    const uint lo = a & 0x0F0F0F0Fu;
    const uint qs = ((hi | 0x80808080u) - lo) ^ 0x80808080u;
    const char4 c4 = as_type<char4>(qs);
    if (q != nullptr) {
        q[lane * 4u + 0u] = c4.x;
        q[lane * 4u + 1u] = c4.y;
        q[lane * 4u + 2u] = c4.z;
        q[lane * 4u + 3u] = c4.w;
    }
    const float4 d = float4(c4) - y;
    return ((d.x * d.x + d.y * d.y) + d.z * d.z) + d.w * d.w;
}

struct S32SgScratch {
    float d2[128];
    atomic_uint ht_st[S32_HT_N];
    atomic_uint ht_min[S32_HT_N];
    atomic_uint hist[64];
    uint beam_c[S32_BEAM];
    uint beam_sm[S32_BEAM];
    ushort win[64];
};

// One 32-lane Metal simdgroup per 16x16 tile for u24_tri FB=0 (KS=10/12).
kernel void kir_metal_viterbi_u24_k2p5_simd32(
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
                            const float d = (float)c - yt[v];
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
                    KIR_S32_T0_EVAL(s32_eval_step_fb0(win, k0, yt, nullptr, 0u));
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
            (void)s32_eval_step_fb0(win, K0[step & 3u], yt,
                                    qout + (size_t)tile * 256u, step);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (lane < NW) {
            words[(size_t)tile * NW + lane] = kir_pack_coarse_word(lane, s->win);
        }
    }
}
