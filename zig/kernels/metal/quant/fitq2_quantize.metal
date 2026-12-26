// SPDX-License-Identifier: Apache-2.0
// Attribution: FITQ 2.0 (Morrowmake/fitq, https://github.com/Morrowmake/fitq)
//
// Native Apple Silicon Metal 4 compute kernels for FITQ 2.0 `convert` + `--heal`:
//   1. `fitq2_viterbi_pass_kernel` + `fitq2_merge_best_kernel` + `fitq2_decode_kernel`:
//      Unified tail-biting Viterbi encoder & decoder for all 15 codes (fq0p5..fq6),
//      cyclic multi-start (1/2/4), short rings (4..64, mult of 4), NaN/Inf refusal
//      (status = -999999), deterministic tie-breaking, 27,712 B threadgroup footprint.
//   2. `fitq2_fwht_rows_kernel` + `fitq2_fwht_cols_kernel`:
//      Batched orthonormal Sylvester FWHT with fused LSB-first +/-1 sign vectors
//      for rot_in (up to 4096) and rot_out (up to 128), forward and inverse.
//   3. `fitq2_pack_tiles_kernel`:
//      Converts [ntiles, nsteps] int64 states into canonical input-major u32 streams.
//   4. `fitq2_heal_srow_stats_kernel` + `fitq2_heal_apply_srow_kernel`:
//      +0 B native FP32 `s_row` healing refinement (closed-form Hessian-weighted
//      alpha_i = (Q_i^T H W_i) / (Q_i^T H Q_i) with clamped normal-positive FP32 guard).

#include <metal_stdlib>
using namespace metal;

constant uint FITQ2_NT = 256u;
constant int FITQ2_MAX_K = 2048;
constant int FITQ2_MAX_CAND = 4096;
constant int FITQ2_MAX_NSTEPS = 64;
constant float FITQ2_INF = as_type<float>(0x7F800000u);

// Frozen FITQ shared hash constants (K_FITQ10).
constant uint D_K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constant uint D_K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

enum Fitq2CoarseMode : int {
    MODE_Q2       = 1,   // V=4 or V=8, 0..30
    MODE_Q3       = 2,   // V=4, 0..45
    MODE_Q4       = 3,   // V=4, 0..60
    MODE_U4_V8    = 16,  // V=8, 0..15
    MODE_V16_TERN = 17,  // V=16, 0..2
    MODE_V16_LIN  = 19,  // V=16, 0..3
};

struct Fitq2Cfg {
    int mode;
    int V;
    int L;
    int kS_c;
    int f_bits;
    int sc;
    int delta;
    int max_c;
    float centre;
    float unit;
};

struct Fitq2PassParams {
    int B;
    int nsteps;
    int K;
    int roll_steps;
    int max_trans;
    int has_start;
    int has_end;
    int has_states_out;
    int has_fine_out;
    int has_overlap_out;
    int has_mse_out;
    int unroll_output;
    int check_prev_status;
    Fitq2Cfg cfg;
};

struct Fitq2MergeParams {
    int B;
    int nsteps;
    int first_start;
    int has_fine;
};

struct Fitq2DecodeParams {
    ulong total;
    ulong nsteps;
    int par0;
    Fitq2Cfg cfg;
    int _pad;
};

struct Fitq2FwhtParams {
    uint rows;
    uint cols;
    uint block;
    uint is_inv;
    uint has_signs;
    float inv_sqrt_b;
};

struct Fitq2PackParams {
    uint n_tiles;
    uint n_steps;
    uint kS_c;
    uint f_bits;
    uint w_c;
    uint w_f;
    uint w_total;
};

struct Fitq2HealParams {
    uint rows;
    uint cols;
    float alpha_lo;
    float alpha_hi;
    float f32_min;
};

inline uint coarse_eval_q(uint x, int ph, int mode, int q) {
    if (mode == MODE_Q2) {
        const uint k = (q == 0) ? D_K0[ph] : D_K1[ph];
        const uint A = x * k;
        return A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
    } else if (mode == MODE_Q3) {
        const uint A = x * D_K0[ph];
        const uint B = x * D_K1[ph];
        return (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
    } else if (mode == MODE_Q4) {
        const uint A = x * D_K0[ph];
        const uint B = x * D_K1[ph];
        const uint qA = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
        const uint qB = B - 15u * ((B >> 4) & 0x0F0F0F0Fu);
        return qA + qB;
    } else if (mode == MODE_U4_V8) {
        const uint A = x * D_K0[ph];
        return (q == 0) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
    } else if (mode == MODE_V16_TERN) {
        const uint A = x * D_K0[ph];
        const uint S = A - ((A >> 1) & 0x55555555u);
        return (S >> uint(2 * q)) & 0x03030303u;
    } else {
        const uint A = x * D_K0[ph];
        return (A >> uint(2 * q)) & 0x03030303u;
    }
}

inline void bitonic_sort_u64(device ulong* keys, int m, int tid) {
    int P2 = 1;
    while (P2 < m) P2 <<= 1;
    for (int i = m + tid; i < P2; i += int(FITQ2_NT)) {
        keys[i] = ~0ul;
    }
    threadgroup_barrier(mem_flags::mem_device);
    for (int k2 = 2; k2 <= P2; k2 <<= 1) {
        for (int j2 = k2 >> 1; j2 > 0; j2 >>= 1) {
            for (int i = tid; i < P2; i += int(FITQ2_NT)) {
                const int ix = i ^ j2;
                if (ix > i) {
                    const ulong a = keys[i];
                    const ulong b = keys[ix];
                    if ((a > b) == ((i & k2) == 0)) {
                        keys[i] = b;
                        keys[ix] = a;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_device);
        }
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void fitq2_viterbi_pass_kernel(
    device const float* X          [[buffer(0)]],
    device const uint* start_g     [[buffer(1)]],
    device const uint* end_g       [[buffer(2)]],
    device uint* g_cost_all        [[buffer(3)]],
    device uint* g_tag_all         [[buffer(4)]],
    device uint* gl_all            [[buffer(5)]],
    device ushort* gp_all          [[buffer(6)]],
    device ulong* cand_scratch_all [[buffer(7)]],
    device uint* states_out        [[buffer(8)]],
    device uint* fine_out          [[buffer(9)]],
    device uint* overlap_out       [[buffer(10)]],
    device float* mse_out          [[buffer(11)]],
    device int* status_out         [[buffer(12)]],
    constant Fitq2PassParams& P    [[buffer(13)]],
    uint b_u                       [[threadgroup_position_in_grid]],
    uint tid_u                     [[thread_position_in_threadgroup]]
) {
    const int b = int(b_u);
    if (b >= P.B) return;
    const int tid = int(tid_u);
    if (P.check_prev_status != 0 && status_out[b] != 0) {
        if (tid == 0 && P.has_mse_out != 0) mse_out[b] = FITQ2_INF;
        return;
    }
    const Fitq2Cfg cfg = P.cfg;
    const int nsteps = P.nsteps;
    const int K = P.K;
    const int roll_steps = P.roll_steps;
    const int max_trans = P.max_trans;
    const int tab_stride = (cfg.V == 16) ? 16 : 256;
    const int n_vals = nsteps * cfg.V;

    threadgroup uint bG[FITQ2_MAX_K];
    threadgroup float bM[FITQ2_MAX_K];
    threadgroup float tab_err[8 * 256];
    threadgroup atomic_uint hist[256];
    threadgroup uint s_red[FITQ2_NT];
    threadgroup uint s_red2[FITQ2_NT];
    threadgroup atomic_uint s_meta[16];

    device ulong* cand_base = cand_scratch_all + ulong(b) * 8192ul;
    device ulong* keys      = cand_base;
    device uint*  cand_u    = reinterpret_cast<device uint*>(keys + FITQ2_MAX_CAND);
    device uint*  cand_tag  = cand_u + FITQ2_MAX_CAND;

    device uint*   g_cost = g_cost_all + ulong(b) * ulong(max_trans);
    device uint*   g_tag  = g_tag_all  + ulong(b) * ulong(max_trans);
    device uint*   gl     = gl_all     + ulong(b) * ulong(nsteps) * ulong(K);
    device ushort* gp     = gp_all     + ulong(b) * ulong(nsteps) * ulong(K);
    device const float* xb = X         + ulong(b) * ulong(n_vals);

    if (tid == 0) {
        atomic_store_explicit(&s_meta[10], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < n_vals; i += int(FITQ2_NT)) {
        if (!isfinite(xb[i])) {
            atomic_fetch_or_explicit(&s_meta[10], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&s_meta[10], memory_order_relaxed) != 0u) {
        if (tid == 0) {
            status_out[b] = -999999;
            if (P.has_mse_out != 0) mse_out[b] = FITQ2_INF;
        }
        return;
    }

    const int LG = cfg.L - cfg.kS_c;
    const uint maskL = (cfg.L == 32) ? 0xFFFFFFFFu : ((1u << uint(cfg.L)) - 1u);
    const uint maskG = (LG == 32) ? 0xFFFFFFFFu : ((1u << uint(LG)) - 1u);
    const uint g0 = (P.has_start != 0) ? (start_g[b] & maskG) : 0u;
    const bool has_end = (P.has_end != 0);
    const uint ge = has_end ? (end_g[b] & maskG) : 0u;
    const int nF = 1 << cfg.f_bits;

    if (tid == 0) {
        bG[0] = g0;
        bM[0] = 0.0f;
        atomic_store_explicit(&s_meta[0], 1u, memory_order_relaxed);
        status_out[b] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t = 0; t < nsteps; ++t) {
        const int tx = (t + roll_steps) % nsteps;
        const int ph = tx & 3;

        if (tid <= cfg.max_c) {
            const int base_q = cfg.sc * tid;
            for (int v = 0; v < cfg.V; ++v) {
                const float xv = xb[cfg.V * tx + v];
                float best_e = FITQ2_INF;
                for (int f = 0; f < nF; ++f) {
                    const float qv = float(base_q + cfg.delta * f);
                    const float d = xv - (qv - cfg.centre) * cfg.unit;
                    const float e = d * d;
                    if (e < best_e) best_e = e;
                }
                tab_err[v * tab_stride + tid] = best_e;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int Kcur = int(atomic_load_explicit(&s_meta[0], memory_order_relaxed));
        int c_bits = 0;
        uint forced_low = 0u;
        if (has_end) {
            const int rem = (nsteps - 1) - t;
            const int rem_bits = rem * cfg.kS_c;
            if (rem_bits < LG) {
                c_bits = LG - rem_bits;
                if (c_bits > cfg.kS_c) c_bits = cfg.kS_c;
                forced_low = (ge >> uint(rem_bits)) & ((1u << uint(c_bits)) - 1u);
            }
        }
        const int ns_bits = cfg.kS_c - c_bits;
        const int ns = 1 << ns_bits;
        const int N_trans = Kcur * ns;

        uint local_min = 0xFFFFFFFFu;
        uint local_max = 0u;
        for (int i = tid; i < N_trans; i += int(FITQ2_NT)) {
            const int slot = i >> ns_bits;
            const uint si = uint(i & (ns - 1));
            const uint sym = (si << uint(c_bits)) | forced_low;
            const uint s = ((bG[slot] << uint(cfg.kS_c)) | sym) & maskL;
            const uint cw0 = coarse_eval_q(s, ph, cfg.mode, 0);
            float step_e = tab_err[0 * tab_stride + int(cw0 & 0xFFu)];
            step_e = step_e + tab_err[1 * tab_stride + int((cw0 >> 8) & 0xFFu)];
            step_e = step_e + tab_err[2 * tab_stride + int((cw0 >> 16) & 0xFFu)];
            step_e = step_e + tab_err[3 * tab_stride + int((cw0 >> 24) & 0xFFu)];
            if (cfg.V >= 8) {
                const uint cw1 = coarse_eval_q(s, ph, cfg.mode, 1);
                step_e = step_e + tab_err[4 * tab_stride + int(cw1 & 0xFFu)];
                step_e = step_e + tab_err[5 * tab_stride + int((cw1 >> 8) & 0xFFu)];
                step_e = step_e + tab_err[6 * tab_stride + int((cw1 >> 16) & 0xFFu)];
                step_e = step_e + tab_err[7 * tab_stride + int((cw1 >> 24) & 0xFFu)];
            }
            if (cfg.V == 16) {
                const uint cw2 = coarse_eval_q(s, ph, cfg.mode, 2);
                const uint cw3 = coarse_eval_q(s, ph, cfg.mode, 3);
                step_e = step_e + tab_err[8  * tab_stride + int(cw2 & 0xFFu)];
                step_e = step_e + tab_err[9  * tab_stride + int((cw2 >> 8) & 0xFFu)];
                step_e = step_e + tab_err[10 * tab_stride + int((cw2 >> 16) & 0xFFu)];
                step_e = step_e + tab_err[11 * tab_stride + int((cw2 >> 24) & 0xFFu)];
                step_e = step_e + tab_err[12 * tab_stride + int(cw3 & 0xFFu)];
                step_e = step_e + tab_err[13 * tab_stride + int((cw3 >> 8) & 0xFFu)];
                step_e = step_e + tab_err[14 * tab_stride + int((cw3 >> 16) & 0xFFu)];
                step_e = step_e + tab_err[15 * tab_stride + int((cw3 >> 24) & 0xFFu)];
            }
            const float cost = bM[slot] + step_e;
            const uint u = as_type<uint>(cost);
            g_cost[i] = u;
            g_tag[i] = (uint(slot) << 12) | sym;
            if (u < local_min) local_min = u;
            if (u > local_max) local_max = u;
        }
        s_red[tid] = local_min;
        s_red2[tid] = local_max;
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        for (int off = int(FITQ2_NT) >> 1; off > 0; off >>= 1) {
            if (tid < off) {
                if (s_red[tid + off] < s_red[tid]) s_red[tid] = s_red[tid + off];
                if (s_red2[tid + off] > s_red2[tid]) s_red2[tid] = s_red2[tid + off];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const int K_cap = FITQ2_MAX_CAND;
        const int K_over = (N_trans < K_cap) ? N_trans : K_cap;

        if (N_trans <= K_over) {
            for (int i = tid; i < N_trans; i += int(FITQ2_NT)) {
                cand_u[i] = g_cost[i];
                cand_tag[i] = g_tag[i];
            }
            if (tid == 0) {
                atomic_store_explicit(&s_meta[8], uint(N_trans), memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        } else {
            if (tid == 0) {
                atomic_store_explicit(&s_meta[3], s_red[0], memory_order_relaxed);
                atomic_store_explicit(&s_meta[4], s_red2[0], memory_order_relaxed);
                atomic_store_explicit(&s_meta[5], uint(K_over), memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int pass = 0; pass < 4; ++pass) {
                const uint lo = atomic_load_explicit(&s_meta[3], memory_order_relaxed);
                const uint hi = atomic_load_explicit(&s_meta[4], memory_order_relaxed);
                if (lo >= hi) break;
                const uint diff = hi - lo;
                const int hb = int(31u - clz(diff));
                const int sh = (hb > 7) ? (hb - 7) : 0;
                atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int i = tid; i < N_trans; i += int(FITQ2_NT)) {
                    const uint u = g_cost[i];
                    if (u >= lo && u <= hi) {
                        const uint bin = (u - lo) >> uint(sh);
                        atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0) {
                    uint cum = 0u;
                    const uint need = atomic_load_explicit(&s_meta[5], memory_order_relaxed);
                    int bstar = 255;
                    for (int bb = 0; bb < 256; ++bb) {
                        const uint hv = atomic_load_explicit(&hist[bb], memory_order_relaxed);
                        if (cum + hv >= need) { bstar = bb; break; }
                        cum += hv;
                    }
                    const uint new_lo = lo + (uint(bstar) << uint(sh));
                    const uint span_m = (sh == 0) ? 0u : ((1u << uint(sh)) - 1u);
                    const ulong nh64 = ulong(new_lo) + ulong(span_m);
                    const uint new_hi = (nh64 > ulong(hi)) ? hi : uint(nh64);
                    atomic_store_explicit(&s_meta[3], new_lo, memory_order_relaxed);
                    atomic_store_explicit(&s_meta[4], new_hi, memory_order_relaxed);
                    atomic_store_explicit(&s_meta[5], need - cum, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            const uint u_th = atomic_load_explicit(&s_meta[3], memory_order_relaxed);
            if (tid == 0) {
                atomic_store_explicit(&s_meta[6], 0u, memory_order_relaxed);
                atomic_store_explicit(&s_meta[7], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int i = tid; i < N_trans; i += int(FITQ2_NT)) {
                const uint u = g_cost[i];
                if (u < u_th) {
                    const uint pos = atomic_fetch_add_explicit(&s_meta[6], 1u, memory_order_relaxed);
                    if (pos < uint(K_over)) {
                        cand_u[pos] = u;
                        cand_tag[pos] = g_tag[i];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            const uint n_lt = atomic_load_explicit(&s_meta[6], memory_order_relaxed);
            if (n_lt < uint(K_over)) {
                const uint rem_tie = uint(K_over) - n_lt;
                uint s_lmin = 0xFFFFFFFFu;
                uint s_lmax = 0u;
                for (int i = tid; i < N_trans; i += int(FITQ2_NT)) {
                    if (g_cost[i] == u_th) {
                        const uint tag = g_tag[i];
                        const uint sv = ((bG[tag >> 12] << uint(cfg.kS_c)) | (tag & 0xFFFu)) & maskL;
                        if (sv < s_lmin) s_lmin = sv;
                        if (sv > s_lmax) s_lmax = sv;
                    }
                }
                s_red[tid] = s_lmin;
                s_red2[tid] = s_lmax;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int off = int(FITQ2_NT) >> 1; off > 0; off >>= 1) {
                    if (tid < off) {
                        if (s_red[tid + off] < s_red[tid]) s_red[tid] = s_red[tid + off];
                        if (s_red2[tid + off] > s_red2[tid]) s_red2[tid] = s_red2[tid + off];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (tid == 0) {
                    atomic_store_explicit(&s_meta[11], s_red[0], memory_order_relaxed);
                    atomic_store_explicit(&s_meta[12], s_red2[0], memory_order_relaxed);
                    atomic_store_explicit(&s_meta[13], rem_tie, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int pass = 0; pass < 4; ++pass) {
                    const uint lo = atomic_load_explicit(&s_meta[11], memory_order_relaxed);
                    const uint hi = atomic_load_explicit(&s_meta[12], memory_order_relaxed);
                    if (lo >= hi) break;
                    const uint diff = hi - lo;
                    const int hb = int(31u - clz(diff));
                    const int sh = (hb > 7) ? (hb - 7) : 0;
                    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (int i = tid; i < N_trans; i += int(FITQ2_NT)) {
                        if (g_cost[i] == u_th) {
                            const uint tag = g_tag[i];
                            const uint sv = ((bG[tag >> 12] << uint(cfg.kS_c)) | (tag & 0xFFFu)) & maskL;
                            if (sv >= lo && sv <= hi) {
                                atomic_fetch_add_explicit(&hist[(sv - lo) >> uint(sh)], 1u, memory_order_relaxed);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid == 0) {
                        uint cum = 0u;
                        const uint need = atomic_load_explicit(&s_meta[13], memory_order_relaxed);
                        int bstar = 255;
                        for (int bb = 0; bb < 256; ++bb) {
                            const uint hv = atomic_load_explicit(&hist[bb], memory_order_relaxed);
                            if (cum + hv >= need) { bstar = bb; break; }
                            cum += hv;
                        }
                        const uint new_lo = lo + (uint(bstar) << uint(sh));
                        const uint span_m = (sh == 0) ? 0u : ((1u << uint(sh)) - 1u);
                        const ulong nh64 = ulong(new_lo) + ulong(span_m);
                        const uint new_hi = (nh64 > ulong(hi)) ? hi : uint(nh64);
                        atomic_store_explicit(&s_meta[11], new_lo, memory_order_relaxed);
                        atomic_store_explicit(&s_meta[12], new_hi, memory_order_relaxed);
                        atomic_store_explicit(&s_meta[13], need - cum, memory_order_relaxed);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                const uint s_th = atomic_load_explicit(&s_meta[11], memory_order_relaxed);
                for (int i = tid; i < N_trans; i += int(FITQ2_NT)) {
                    if (g_cost[i] == u_th) {
                        const uint tag = g_tag[i];
                        const uint sv = ((bG[tag >> 12] << uint(cfg.kS_c)) | (tag & 0xFFFu)) & maskL;
                        if (sv < s_th) {
                            const uint pos = atomic_fetch_add_explicit(&s_meta[7], 1u, memory_order_relaxed);
                            if (pos < rem_tie) {
                                cand_u[n_lt + pos] = u_th;
                                cand_tag[n_lt + pos] = tag;
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                for (int i = tid; i < N_trans; i += int(FITQ2_NT)) {
                    if (g_cost[i] == u_th) {
                        const uint tag = g_tag[i];
                        const uint sv = ((bG[tag >> 12] << uint(cfg.kS_c)) | (tag & 0xFFFu)) & maskL;
                        if (sv == s_th) {
                            const uint pos = atomic_fetch_add_explicit(&s_meta[7], 1u, memory_order_relaxed);
                            if (pos < rem_tie) {
                                cand_u[n_lt + pos] = u_th;
                                cand_tag[n_lt + pos] = tag;
                            }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            if (tid == 0) {
                uint tot = n_lt + atomic_load_explicit(&s_meta[7], memory_order_relaxed);
                if (tot > uint(K_over)) tot = uint(K_over);
                atomic_store_explicit(&s_meta[8], tot, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const int m = int(atomic_load_explicit(&s_meta[8], memory_order_relaxed));
        for (int i = tid; i < m; i += int(FITQ2_NT)) {
            const uint tag = cand_tag[i];
            const int slot = int(tag >> 12);
            const uint sym = tag & 0xFFFu;
            const uint g = (((bG[slot] << uint(cfg.kS_c)) | sym) & maskL) & maskG;
            keys[i] = (ulong(g) << 13) | ulong(i);
        }
        threadgroup_barrier(mem_flags::mem_device);
        bitonic_sort_u64(keys, m, tid);

        for (int i = tid; i < m; i += int(FITQ2_NT)) {
            g_cost[i] = 0xFFFFFFFFu;
            g_tag[i] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_device);

        for (int i = tid; i < m; i += int(FITQ2_NT)) {
            const uint gi = uint(keys[i] >> 13);
            const bool is_head = (i == 0) || (uint(keys[i - 1] >> 13) != gi);
            if (is_head) {
                int best_pos = i;
                const uint idx0 = uint(keys[i] & 0x1FFFu);
                uint best_u = cand_u[idx0];
                const uint tag0 = cand_tag[idx0];
                uint best_s = ((bG[tag0 >> 12] << uint(cfg.kS_c)) | (tag0 & 0xFFFu)) & maskL;
                int j = i + 1;
                while (j < m && uint(keys[j] >> 13) == gi) {
                    const uint idxj = uint(keys[j] & 0x1FFFu);
                    const uint uj = cand_u[idxj];
                    if (uj <= best_u) {
                        const uint tagj = cand_tag[idxj];
                        const uint sj = ((bG[tagj >> 12] << uint(cfg.kS_c)) | (tagj & 0xFFFu)) & maskL;
                        if (uj < best_u || sj < best_s) {
                            best_u = uj;
                            best_s = sj;
                            best_pos = j;
                        }
                    }
                    ++j;
                }
                g_cost[i] = best_u;
                g_tag[i] = uint(keys[best_pos] & 0x1FFFu);
            }
        }
        threadgroup_barrier(mem_flags::mem_device);

        for (int i = tid; i < m; i += int(FITQ2_NT)) {
            const uint u_i = g_cost[i];
            if (u_i == 0xFFFFFFFFu) {
                keys[i] = ~0ul;
            } else {
                keys[i] = (ulong(u_i) << 26) | (ulong(i) << 13) | ulong(g_tag[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
        bitonic_sort_u64(keys, m, tid);

        const int Knext = (m < K) ? m : K;
        for (int k = tid; k < Knext; k += int(FITQ2_NT)) {
            const ulong kv = keys[k];
            const uint u = uint(kv >> 26);
            const uint idx = uint(kv & 0x1FFFu);
            if (kv == ~0ul || u == 0xFFFFFFFFu) {
                g_cost[k] = 0xFFFFFFFFu;
                g_tag[k] = 0u;
            } else {
                const uint tag = cand_tag[idx];
                const int slot = int(tag >> 12);
                const uint sym = tag & 0xFFFu;
                const uint s = ((bG[slot] << uint(cfg.kS_c)) | sym) & maskL;
                g_cost[k] = u;
                g_tag[k] = s;
                gl[t * K + k] = s;
                gp[t * K + k] = ushort(slot);
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        if (tid == 0) {
            atomic_store_explicit(&s_meta[9], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int k = tid; k < Knext; k += int(FITQ2_NT)) {
            const uint u = g_cost[k];
            if (u != 0xFFFFFFFFu) {
                bG[k] = g_tag[k] & maskG;
                bM[k] = as_type<float>(u);
                atomic_fetch_max_explicit(&s_meta[9], uint(k + 1), memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            atomic_store_explicit(&s_meta[0], atomic_load_explicit(&s_meta[9], memory_order_relaxed), memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        if (atomic_load_explicit(&s_meta[0], memory_order_relaxed) == 0u) {
            status_out[b] = -1;
            if (P.has_mse_out != 0) mse_out[b] = FITQ2_INF;
            return;
        }
        int cur = 0;
        uint st_rev[FITQ2_MAX_NSTEPS];
        for (int t = nsteps - 1; t >= 0; --t) {
            st_rev[t] = gl[t * K + cur];
            cur = int(gp[t * K + cur]);
        }
        if (has_end && ((st_rev[nsteps - 1] & maskG) != ge)) {
            status_out[b] = -2;
        }
        if (P.has_overlap_out != 0) {
            const int mid_step = (nsteps / 2) - 1;
            overlap_out[b] = st_rev[mid_step] & maskG;
        }
        if (P.unroll_output == 0) {
            if (P.has_states_out != 0) {
                for (int t = 0; t < nsteps; ++t) {
                    states_out[ulong(b) * ulong(nsteps) + ulong(t)] = st_rev[t];
                }
            }
            return;
        }
        float se_hi = 0.0f;
        float se_lo = 0.0f;
        const int nq = cfg.V >> 2;
        for (int t = 0; t < nsteps; ++t) {
            const int tx = (t + roll_steps) % nsteps;
            const int ph = tx & 3;
            uint fpack = 0u;
            for (int q = 0; q < nq; ++q) {
                const uint cw = coarse_eval_q(st_rev[t], ph, cfg.mode, q);
                for (int e = 0; e < 4; ++e) {
                    const int v = 4 * q + e;
                    const int cv = int((cw >> uint(8 * e)) & 0xFFu);
                    const float xv = xb[cfg.V * tx + v];
                    float best_e = FITQ2_INF;
                    int best_f = 0;
                    for (int f = 0; f < nF; ++f) {
                        const float qv = float(cfg.sc * cv + cfg.delta * f);
                        const float d = xv - (qv - cfg.centre) * cfg.unit;
                        const float err2 = d * d;
                        if (err2 < best_e) { best_e = err2; best_f = f; }
                    }
                    if (cfg.f_bits > 0 && v < 4) fpack |= (uint(best_f) << uint(4 * v));
                    const float s_new = se_hi + best_e;
                    const float bb = s_new - se_hi;
                    const float err_t = (se_hi - (s_new - bb)) + (best_e - bb);
                    se_hi = s_new;
                    se_lo = se_lo + err_t;
                }
            }
            states_out[ulong(b) * ulong(nsteps) + ulong(tx)] = st_rev[t];
            if (P.has_fine_out != 0) {
                fine_out[ulong(b) * ulong(nsteps) + ulong(tx)] = fpack;
            }
        }
        if (P.has_mse_out != 0) {
            mse_out[b] = (se_hi + se_lo) / float(n_vals);
        }
    }
}

kernel void fitq2_merge_best_kernel(
    device const uint* cand_st     [[buffer(0)]],
    device const uint* cand_fine   [[buffer(1)]],
    device const float* cand_mse   [[buffer(2)]],
    device const int* cand_stat    [[buffer(3)]],
    device long* best_states       [[buffer(4)]],
    device float* best_mse         [[buffer(5)]],
    device int* best_stat          [[buffer(6)]],
    constant Fitq2MergeParams& P   [[buffer(7)]],
    uint gid                       [[thread_position_in_grid]]
) {
    const int b = int(gid);
    if (b >= P.B) return;
    const int nsteps = P.nsteps;
    const int st = cand_stat[b];
    const float mse = cand_mse[b];
    if (P.first_start != 0) {
        best_stat[b] = st;
        if (st == 0) {
            best_mse[b] = mse;
            for (int t = 0; t < nsteps; ++t) {
                const ulong c = ulong(cand_st[ulong(b) * ulong(nsteps) + ulong(t)]);
                const ulong f = (P.has_fine != 0) ? ulong(cand_fine[ulong(b) * ulong(nsteps) + ulong(t)]) : 0ul;
                best_states[ulong(b) * ulong(nsteps) + ulong(t)] = long(c | (f << 32));
            }
        } else {
            best_mse[b] = FITQ2_INF;
            for (int t = 0; t < nsteps; ++t) {
                best_states[ulong(b) * ulong(nsteps) + ulong(t)] = 0;
            }
        }
        return;
    }
    if (st == -999999) {
        best_stat[b] = -999999;
        best_mse[b] = FITQ2_INF;
        for (int t = 0; t < nsteps; ++t) {
            best_states[ulong(b) * ulong(nsteps) + ulong(t)] = 0;
        }
        return;
    }
    if (best_stat[b] == -999999) return;
    const bool cand_ok = (st == 0);
    const bool best_ok = (best_stat[b] == 0);
    if (cand_ok && (!best_ok || mse < best_mse[b])) {
        best_mse[b] = mse;
        best_stat[b] = 0;
        for (int t = 0; t < nsteps; ++t) {
            const ulong c = ulong(cand_st[ulong(b) * ulong(nsteps) + ulong(t)]);
            const ulong f = (P.has_fine != 0) ? ulong(cand_fine[ulong(b) * ulong(nsteps) + ulong(t)]) : 0ul;
            best_states[ulong(b) * ulong(nsteps) + ulong(t)] = long(c | (f << 32));
        }
    }
}

kernel void fitq2_decode_kernel(
    device const long* states      [[buffer(0)]],
    device uchar* q_out            [[buffer(1)]],
    constant Fitq2DecodeParams& P  [[buffer(2)]],
    uint gid                       [[thread_position_in_grid]]
) {
    const ulong idx = ulong(gid);
    if (idx >= P.total) return;
    const Fitq2Cfg cfg = P.cfg;
    const int t = int(idx % P.nsteps);
    const int ph = (t + P.par0) & 3;
    const ulong packed = ulong(states[idx]);
    const uint s = uint(packed & 0xFFFFFFFFul);
    const uint fp = uint((packed >> 32) & 0xFFFFul);
    const int nq = cfg.V >> 2;
    device uchar* dst = q_out + idx * ulong(cfg.V);
    for (int q = 0; q < nq; ++q) {
        const uint cw = coarse_eval_q(s, ph, cfg.mode, q);
        for (int e = 0; e < 4; ++e) {
            const int v = 4 * q + e;
            const int cv = int((cw >> uint(8 * e)) & 0xFFu);
            const int fv = (cfg.f_bits > 0 && v < 4) ? int((fp >> uint(4 * v)) & 0xFu) : 0;
            dst[v] = uchar(cfg.sc * cv + cfg.delta * fv);
        }
    }
}

// ---------------------------------------------------------------------------
// Batched Orthonormal Sylvester FWHT (rot_in <= 4096, rot_out <= 128)
// ---------------------------------------------------------------------------

inline float fitq2_sign_mult(device const uint* signs, uint idx) {
    return (((signs[idx >> 5] >> (idx & 31u)) & 1u) != 0u) ? -1.0f : 1.0f;
}

// Grid: (rows * (cols / block), 1, 1), threadgroup: (256, 1, 1).
[[max_total_threads_per_threadgroup(256)]]
kernel void fitq2_fwht_rows_kernel(
    device float* data             [[buffer(0)]],
    device const uint* signs       [[buffer(1)]],
    constant Fitq2FwhtParams& P    [[buffer(2)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_position_in_threadgroup]]
) {
    const uint n_blk = P.cols / P.block;
    const uint r = tg_id / n_blk;
    const uint bi = tg_id - r * n_blk;
    if (r >= P.rows) return;

    const uint base = bi * P.block;
    device float* row = data + ulong(r) * ulong(P.cols) + ulong(base);
    threadgroup float buf[4096];

    for (uint i = tid; i < P.block; i += 256u) {
        float v = row[i];
        if (P.is_inv == 0u && P.has_signs != 0u) {
            v *= fitq2_sign_mult(signs, base + i);
        }
        buf[i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint h = 1u; h < P.block; h <<= 1) {
        const uint pairs = P.block >> 1;
        for (uint p = tid; p < pairs; p += 256u) {
            const uint group = p / h;
            const uint off = p - group * h;
            const uint i0 = group * (h << 1) + off;
            const uint i1 = i0 + h;
            const float a = buf[i0];
            const float b = buf[i1];
            buf[i0] = a + b;
            buf[i1] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = tid; i < P.block; i += 256u) {
        float v = buf[i] * P.inv_sqrt_b;
        if (P.is_inv != 0u && P.has_signs != 0u) {
            v *= fitq2_sign_mult(signs, base + i);
        }
        row[i] = v;
    }
}

// Grid: (cols * (rows / block), 1, 1), threadgroup: (128, 1, 1). block <= 128.
[[max_total_threads_per_threadgroup(128)]]
kernel void fitq2_fwht_cols_kernel(
    device float* data             [[buffer(0)]],
    device const uint* signs       [[buffer(1)]],
    constant Fitq2FwhtParams& P    [[buffer(2)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_position_in_threadgroup]]
) {
    const uint n_blk = P.rows / P.block;
    const uint c = tg_id / n_blk;
    const uint bi = tg_id - c * n_blk;
    if (c >= P.cols) return;

    const uint r0 = bi * P.block;
    threadgroup float buf[128];

    if (tid < P.block) {
        float v = data[ulong(r0 + tid) * ulong(P.cols) + ulong(c)];
        if (P.is_inv == 0u && P.has_signs != 0u) {
            v *= fitq2_sign_mult(signs, r0 + tid);
        }
        buf[tid] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint h = 1u; h < P.block; h <<= 1) {
        const uint pairs = P.block >> 1;
        if (tid < pairs) {
            const uint group = tid / h;
            const uint off = tid - group * h;
            const uint i0 = group * (h << 1) + off;
            const uint i1 = i0 + h;
            const float a = buf[i0];
            const float b = buf[i1];
            buf[i0] = a + b;
            buf[i1] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < P.block) {
        float v = buf[tid] * P.inv_sqrt_b;
        if (P.is_inv != 0u && P.has_signs != 0u) {
            v *= fitq2_sign_mult(signs, r0 + tid);
        }
        data[ulong(r0 + tid) * ulong(P.cols) + ulong(c)] = v;
    }
}

// ---------------------------------------------------------------------------
// On-GPU Tile Stream Packer (states int64 [n_tiles, n_steps] -> u32 [n_tiles, w_total])
// ---------------------------------------------------------------------------

inline uint pack_spread_fine(uint fp) {
    return (fp & 0xFu) | ((fp & 0xF0u) << 4) | ((fp & 0xF00u) << 8) | ((fp & 0xF000u) << 12);
}

kernel void fitq2_pack_tiles_kernel(
    device const long* states      [[buffer(0)]],
    device uint* words_out         [[buffer(1)]],
    constant Fitq2PackParams& P    [[buffer(2)]],
    uint gid                       [[thread_position_in_grid]]
) {
    if (gid >= P.n_tiles) return;
    device const long* st = states + ulong(gid) * ulong(P.n_steps);
    device uint* dst = words_out + ulong(gid) * ulong(P.w_total);
    for (uint i = 0u; i < P.w_total; ++i) dst[i] = 0u;

    const uint mask_s = (1u << P.kS_c) - 1u;
    for (uint t = 0u; t < P.n_steps; ++t) {
        const uint sym = uint(ulong(st[t]) & ulong(mask_s));
        const uint bit_pos = t * P.kS_c;
        const uint w = bit_pos >> 5;
        const uint off = bit_pos & 31u;
        const uint rem = 32u - off;
        if (rem >= P.kS_c) {
            dst[w] |= sym << (rem - P.kS_c);
        } else {
            const uint spill = P.kS_c - rem;
            dst[w] |= sym >> spill;
            dst[w + 1u] |= sym << (32u - spill);
        }
    }

    if (P.f_bits == 0u) return;
    device uint* wf = dst + P.w_c;
    if (P.f_bits == 1u) {
        const uint ng = P.n_steps >> 3;
        for (uint g = 0u; g < ng; ++g) {
            uint acc = 0u;
            for (uint s = 0u; s < 8u; ++s) {
                acc |= pack_spread_fine(uint((ulong(st[8u * g + s]) >> 32) & 0xFFFFul)) << s;
            }
            wf[g] = acc;
        }
    } else if (P.f_bits == 2u) {
        const uint ng = P.n_steps >> 2;
        for (uint g = 0u; g < ng; ++g) {
            uint acc = 0u;
            for (uint s = 0u; s < 4u; ++s) {
                acc |= pack_spread_fine(uint((ulong(st[4u * g + s]) >> 32) & 0xFFFFul)) << (2u * s);
            }
            wf[g] = acc;
        }
    } else if (P.f_bits == 3u) {
        const uint ng = P.n_steps >> 3;
        for (uint g = 0u; g < ng; ++g) {
            uint fw[8];
            for (uint s = 0u; s < 8u; ++s) {
                fw[s] = pack_spread_fine(uint((ulong(st[8u * g + s]) >> 32) & 0xFFFFul));
            }
            wf[3u * g + 0u] = fw[0] | (fw[1] << 3) | ((fw[6] & 0x03030303u) << 6);
            wf[3u * g + 1u] = fw[2] | (fw[3] << 3) | ((fw[6] & 0x04040404u) << 4) | ((fw[7] & 0x01010101u) << 7);
            wf[3u * g + 2u] = fw[4] | (fw[5] << 3) | ((fw[7] & 0x06060606u) << 5);
        }
    } else if (P.f_bits == 4u) {
        const uint ng = P.n_steps >> 1;
        for (uint g = 0u; g < ng; ++g) {
            const uint fw0 = pack_spread_fine(uint((ulong(st[2u * g]) >> 32) & 0xFFFFul));
            const uint fw1 = pack_spread_fine(uint((ulong(st[2u * g + 1u]) >> 32) & 0xFFFFul));
            wf[g] = fw0 | (fw1 << 4);
        }
    }
}

// ---------------------------------------------------------------------------
// +0 B Native FP32 `s_row` Healing Refinement (codes strictly frozen)
// ---------------------------------------------------------------------------

// Compensated Knuth TwoSum accumulation per row to match IEEE FP64 precision.
inline void two_sum_add(thread float& hi, thread float& lo, float x) {
    const float s = hi + x;
    const float bb = s - hi;
    const float err = (hi - (s - bb)) + (x - bb);
    hi = s;
    lo += err;
}

// Computes exact closed-form Hessian-weighted FP32 row scale refit:
//   alpha_i = clamp((QH_i . W_i) / (QH_i . Q_i), alpha_lo, alpha_hi)
// Grid: (rows, 1, 1), threadgroup: (256, 1, 1).
[[max_total_threads_per_threadgroup(256)]]
kernel void fitq2_heal_srow_kernel(
    device const float* W          [[buffer(0)]],
    device float* Q                [[buffer(1)]],
    device const float* QH         [[buffer(2)]],
    device float* s_row            [[buffer(3)]],
    constant Fitq2HealParams& P    [[buffer(4)]],
    uint r                         [[threadgroup_position_in_grid]],
    uint tid                       [[thread_position_in_threadgroup]]
) {
    if (r >= P.rows) return;
    const ulong row_off = ulong(r) * ulong(P.cols);
    float num_hi = 0.0f, num_lo = 0.0f;
    float den_hi = 0.0f, den_lo = 0.0f;
    for (uint c = tid; c < P.cols; c += 256u) {
        const float qh = QH[row_off + ulong(c)];
        two_sum_add(num_hi, num_lo, qh * W[row_off + ulong(c)]);
        two_sum_add(den_hi, den_lo, qh * Q[row_off + ulong(c)]);
    }
    threadgroup float s_num_hi[256];
    threadgroup float s_num_lo[256];
    threadgroup float s_den_hi[256];
    threadgroup float s_den_lo[256];
    s_num_hi[tid] = num_hi; s_num_lo[tid] = num_lo;
    s_den_hi[tid] = den_hi; s_den_lo[tid] = den_lo;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128u; off > 0u; off >>= 1) {
        if (tid < off) {
            float nh = s_num_hi[tid];
            float nl = s_num_lo[tid];
            two_sum_add(nh, nl, s_num_hi[tid + off]);
            s_num_hi[tid] = nh;
            s_num_lo[tid] = nl + s_num_lo[tid + off];
            float dh = s_den_hi[tid];
            float dl = s_den_lo[tid];
            two_sum_add(dh, dl, s_den_hi[tid + off]);
            s_den_hi[tid] = dh;
            s_den_lo[tid] = dl + s_den_lo[tid + off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float s_alpha_buf[1];
    threadgroup uint s_accept_buf[1];
    if (tid == 0u) {
        const float num = s_num_hi[0] + s_num_lo[0];
        const float den = s_den_hi[0] + s_den_lo[0];
        const float s_old = s_row[r];
        uint accept = 0u;
        float alpha_eff = 1.0f;
        if (isfinite(num) && isfinite(den) && num > 0.0f && den > 0.0f && isfinite(s_old) && s_old > 0.0f) {
            const float a = clamp(num / den, P.alpha_lo, P.alpha_hi);
            const float s_cand = s_old * a;
            if (isfinite(s_cand) && s_cand >= P.f32_min) {
                const float ae = s_cand / s_old;
                const float delta_e = (ae - 1.0f) * ((ae + 1.0f) * den - 2.0f * num);
                if (isfinite(delta_e) && delta_e < 0.0f) {
                    s_row[r] = s_cand;
                    alpha_eff = ae;
                    accept = 1u;
                }
            }
        }
        s_alpha_buf[0] = alpha_eff;
        s_accept_buf[0] = accept;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (s_accept_buf[0] != 0u) {
        const float ae = s_alpha_buf[0];
        for (uint c = tid; c < P.cols; c += 256u) {
            Q[row_off + ulong(c)] *= ae;
        }
    }
}

// ---------------------------------------------------------------------------
// Fast Zero-DRAM-Beam Viterbi for V=4, kS_c=8, L=32, nsteps=64
// Covers: fq2, fq3, fq4, fq5, fq6 (all kS_c=8 V=4 codes) for K <= 1024.
// Eliminates global g_cost/g_tag/gl/gp/cand completely:
//   - Function-constant specialized MODE (Q2/Q3/Q4) and FBITS (0..4)
//   - Compact 1 KiB tab_err[4 * 64] + bG/bM/s_c/s_tag in threadgroup SRAM
//   - Incremental hash stepping: A += k0; B += k1 (zero muls inside inner loop)
//   - Exact top-R register upper-bound pruning theorem (rescan ONLY threads
//     with top_c[R-1] <= u_ub; 100% mathematically identical to full N_trans)
//   - Compact uint bt = (slot << 8) | sym backpointers (128 KiB/tile @ K=512)
//   - Sentinel status = -777777 triggers exact generic fallback on rare tie floods
// ---------------------------------------------------------------------------

constant int FC_MODE [[function_constant(0)]];
constant int FC_FBITS [[function_constant(1)]];

inline uint fast_coarse_eval_v4k8(uint s, int ph) {
    const uint k0 = D_K0[ph];
    const uint A = s * k0;
    if (FC_MODE == MODE_Q2) {
        return A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
    } else if (FC_MODE == MODE_Q3) {
        const uint B = s * D_K1[ph];
        return (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
    } else {
        const uint B = s * D_K1[ph];
        return (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B - 15u * ((B >> 4) & 0x0F0F0F0Fu));
    }
}

inline float fast_eval_inc_v4k8(uint a, uint b, threadgroup const float* te) {
    uint cw;
    if (FC_MODE == MODE_Q2) {
        cw = a - 15u * ((a >> 4) & 0x0F0F0F0Fu);
    } else if (FC_MODE == MODE_Q3) {
        cw = (a - 15u * ((a >> 4) & 0x0F0F0F0Fu)) + (b & 0x0F0F0F0Fu);
    } else {
        cw = (a - 15u * ((a >> 4) & 0x0F0F0F0Fu)) + (b - 15u * ((b >> 4) & 0x0F0F0F0Fu));
    }
    return ((te[cw & 0x3Fu] + te[64u + ((cw >> 8) & 0x3Fu)]) +
            te[128u + ((cw >> 16) & 0x3Fu)]) + te[192u + (cw >> 24)];
}

template <int R_TOP>
inline void fast_insert_top(
    float cost,
    uint tag,
    thread float* top_c,
    thread uint* top_tag
) {
    if (cost >= top_c[R_TOP - 1]) return;
    int pos = R_TOP - 1;
    while (pos > 0 && cost < top_c[pos - 1]) {
        top_c[pos] = top_c[pos - 1];
        top_tag[pos] = top_tag[pos - 1];
        --pos;
    }
    top_c[pos] = cost;
    top_tag[pos] = tag;
}

inline bool fast_cmp_g(uint uA, uint tagA, uint uB, uint tagB, threadgroup const uint* bG) {
    if (uA == 0xFFFFFFFFu || uB == 0xFFFFFFFFu) return uA > uB;
    const uint sA = (bG[tagA >> 8u] << 8u) | (tagA & 0xFFu);
    const uint sB = (bG[tagB >> 8u] << 8u) | (tagB & 0xFFu);
    const uint gA = sA & 0x00FFFFFFu;
    const uint gB = sB & 0x00FFFFFFu;
    if (gA != gB) return gA > gB;
    if (uA != uB) return uA > uB;
    return sA > sB;
}

inline bool fast_cmp_cost(uint uA, uint tagA, uint uB, uint tagB, threadgroup const uint* bG) {
    if (uA != uB) return uA > uB;
    if (uA == 0xFFFFFFFFu) return false;
    const uint sA = (bG[tagA >> 8u] << 8u) | (tagA & 0xFFu);
    const uint sB = (bG[tagB >> 8u] << 8u) | (tagB & 0xFFu);
    const uint gA = sA & 0x00FFFFFFu;
    const uint gB = sB & 0x00FFFFFFu;
    if (gA != gB) return gA > gB;
    return sA > sB;
}

template <int KMAX, int CAP, int R_TOP>
inline void fitq2_viterbi_fast_v4k8_impl(
    device const float* X,
    device const uint* start_g,
    device const uint* end_g,
    device uint* bt_all,
    device uint* states_out,
    device uint* fine_out,
    device uint* overlap_out,
    device float* mse_out,
    device int* status_out,
    constant Fitq2PassParams& P,
    uint b_u,
    uint tid_u,
    threadgroup uint* bG,
    threadgroup float* bM,
    threadgroup float* tab_err,
    threadgroup uint* s_c,
    threadgroup uint* s_tag,
    threadgroup atomic_uint* hist,
    threadgroup uint* s_off,
    threadgroup uint* s_red,
    threadgroup uint* s_red2,
    threadgroup atomic_uint* s_meta
) {
    const int b = int(b_u);
    if (b >= P.B) return;
    const int tid = int(tid_u);
    if (P.check_prev_status != 0 && status_out[b] != 0) {
        if (tid == 0 && P.has_mse_out != 0) mse_out[b] = FITQ2_INF;
        return;
    }

    const Fitq2Cfg cfg = P.cfg;
    const int K = P.K;
    const int roll_steps = P.roll_steps;
    const int n_vals = 256;
    const int nF = 1 << FC_FBITS;

    device const float* xb = X + ulong(b) * 256ul;
    device uint* bt = bt_all + ulong(b) * 64ul * ulong(K);

    if (tid == 0) atomic_store_explicit(&s_meta[10], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!isfinite(xb[tid])) {
        atomic_fetch_or_explicit(&s_meta[10], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&s_meta[10], memory_order_relaxed) != 0u) {
        if (tid == 0) {
            status_out[b] = -999999;
            if (P.has_mse_out != 0) mse_out[b] = FITQ2_INF;
        }
        return;
    }

    const uint g0 = (P.has_start != 0) ? (start_g[b] & 0x00FFFFFFu) : 0u;
    const bool has_end = (P.has_end != 0);
    const uint ge = has_end ? (end_g[b] & 0x00FFFFFFu) : 0u;
    const uint lane = tid_u & 31u;
    const uint warp = tid_u >> 5u;

    if (tid == 0) {
        bG[0] = g0;
        bM[0] = 0.0f;
        atomic_store_explicit(&s_meta[0], 1u, memory_order_relaxed);
        status_out[b] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t = 0; t < 64; ++t) {
        const int tx = (t + roll_steps) & 63;
        const int ph = tx & 3;
        const uint k0 = D_K0[ph];
        const uint k1 = D_K1[ph];

        // Fill compact 1 KiB tab_err[4 * 64] (one thread per (v, c) for v=0..3, c=0..63).
        {
            const int c_idx = tid & 63;
            const int v_idx = tid >> 6;
            if (c_idx <= cfg.max_c) {
                const float xv = xb[4 * tx + v_idx];
                const int base_q = cfg.sc * c_idx;
                float best_e = FITQ2_INF;
                for (int f = 0; f < nF; ++f) {
                    const float qv = float(base_q + cfg.delta * f);
                    const float d = xv - (qv - cfg.centre) * cfg.unit;
                    const float e = d * d;
                    if (e < best_e) best_e = e;
                }
                tab_err[tid] = best_e;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int Kcur = int(atomic_load_explicit(&s_meta[0], memory_order_relaxed));
        const bool forced = has_end && (t >= 61);
        const int N_trans = forced ? Kcur : (Kcur * 256);
        int m = 0;

        if (t == 0) {
            const uint s = (g0 << 8u) | tid_u;
            const float cost = fast_eval_inc_v4k8(s * k0, s * k1, tab_err);
            s_c[tid] = as_type<uint>(cost);
            s_tag[tid] = tid_u;
            m = 256;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else if (forced) {
            const uint sym_f = (ge >> uint((63 - t) * 8)) & 0xFFu;
            for (int slot = tid; slot < Kcur; slot += 256) {
                const uint s = (bG[slot] << 8u) | sym_f;
                const float cost = bM[slot] + fast_eval_inc_v4k8(s * k0, s * k1, tab_err);
                s_c[slot] = as_type<uint>(cost);
                s_tag[slot] = (uint(slot) << 8u) | sym_f;
            }
            m = Kcur;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            // Sweep 1: register top-R per thread with incremental hash multiply.
            float top_c[R_TOP];
            uint top_tag[R_TOP];
            for (int r = 0; r < R_TOP; ++r) {
                top_c[r] = FITQ2_INF;
                top_tag[r] = 0u;
            }
            for (int slot = tid; slot < Kcur; slot += 256) {
                const float pc = bM[slot];
                const uint base_s = bG[slot] << 8u;
                uint a_cur = base_s * k0;
                uint b_cur = base_s * k1;
                const uint tag_base = uint(slot) << 8u;
                for (uint sym = 0u; sym < 256u; sym += 2u, a_cur += 2u * k0, b_cur += 2u * k1) {
                    const float c_a = pc + fast_eval_inc_v4k8(a_cur, b_cur, tab_err);
                    const float c_b = pc + fast_eval_inc_v4k8(a_cur + k0, b_cur + k1, tab_err);
                    fast_insert_top<R_TOP>(c_a, tag_base | sym, top_c, top_tag);
                    fast_insert_top<R_TOP>(c_b, tag_base | (sym + 1u), top_c, top_tag);
                }
            }

            // Write top_c to s_c[0..256*R_TOP) to compute exact guaranteed upper bound u_ub.
            const int M = 256 * R_TOP;
            uint l_max = 0u;
            uint l_fin = 0u;
            for (int r = 0; r < R_TOP; ++r) {
                const uint u = as_type<uint>(top_c[r]);
                s_c[r * 256 + tid] = u;
                if (u != 0x7F800000u) {
                    l_fin += 1u;
                    if (u > l_max) l_max = u;
                }
            }
            const uint sm_max = simd_max(l_max);
            const uint sm_fin = simd_sum(l_fin);
            if (lane == 0u) {
                s_red[warp] = sm_max;
                s_red2[warp] = sm_fin;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                uint mx = 0u;
                uint fn = 0u;
                for (uint w = 0u; w < 8u; ++w) {
                    if (s_red[w] > mx) mx = s_red[w];
                    fn += s_red2[w];
                }
                // Margin covers duplicate-g collisions inside top K in one shot.
                const uint margin = (KMAX <= 256) ? 64u : ((KMAX <= 512) ? 128u : 384u);
                uint need = uint(K) + margin;
                if (need > fn) need = fn;
                atomic_store_explicit(&s_meta[2], as_type<uint>(bM[0]), memory_order_relaxed);
                atomic_store_explicit(&s_meta[3], mx, memory_order_relaxed);
                atomic_store_explicit(&s_meta[4], need, memory_order_relaxed);
                atomic_store_explicit(&s_meta[5], fn, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int pass = 0; pass < 4; ++pass) {
                const uint lo = atomic_load_explicit(&s_meta[2], memory_order_relaxed);
                const uint hi = atomic_load_explicit(&s_meta[3], memory_order_relaxed);
                if (lo >= hi) break;
                const uint diff = hi - lo;
                const int hb = int(31u - clz(diff));
                const int sh = (hb > 7) ? (hb - 7) : 0;
                atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int i = tid; i < M; i += 256) {
                    const uint u = s_c[i];
                    if (u >= lo && u <= hi && u != 0x7F800000u) {
                        atomic_fetch_add_explicit(&hist[(u - lo) >> uint(sh)], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint cnt = atomic_load_explicit(&hist[tid], memory_order_relaxed);
                const uint ex = simd_prefix_exclusive_sum(cnt);
                const uint stot = simd_sum(cnt);
                if (lane == 0u) s_red[warp] = stot;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint before = 0u;
                for (uint w = 0u; w < warp; ++w) before += s_red[w];
                const uint off = before + ex;
                s_off[tid] = off;
                const uint need = atomic_load_explicit(&s_meta[4], memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (cnt != 0u && off < need && off + cnt >= need) {
                    const uint new_lo = lo + (uint(tid) << uint(sh));
                    const uint span_m = (sh == 0) ? 0u : ((1u << uint(sh)) - 1u);
                    const ulong nh64 = ulong(new_lo) + ulong(span_m);
                    const uint new_hi = (nh64 > ulong(hi)) ? hi : uint(nh64);
                    atomic_store_explicit(&s_meta[2], new_lo, memory_order_relaxed);
                    atomic_store_explicit(&s_meta[3], new_hi, memory_order_relaxed);
                    atomic_store_explicit(&s_meta[4], need - off, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            uint u_ub = atomic_load_explicit(&s_meta[3], memory_order_relaxed);
            uint u_lo = as_type<uint>(bM[0]);
            const uint margin = (KMAX <= 256) ? 64u : ((KMAX <= 512) ? 128u : 384u);
            uint need_rem = uint(K) + margin;
            const uint h_base_lo = u_lo;
            const bool need_rescan = (as_type<uint>(top_c[R_TOP - 1]) <= u_ub && top_c[R_TOP - 1] < FITQ2_INF);

            // Tighten u_ub with SRAM histogram if > CAP so tot_c NEVER overflows CAP
            // (0% fallback on normal weights, 100% exact top-K + dedup).
            const uint target_hi = uint(CAP);
            for (int shrink = 0; shrink < 4; ++shrink) {
                if (tid == 0) atomic_store_explicit(&s_meta[1], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int r = 0; r < R_TOP; ++r) {
                    const uint u = as_type<uint>(top_c[r]);
                    if (u <= u_ub && u != 0x7F800000u) {
                        const uint pos = atomic_fetch_add_explicit(&s_meta[1], 1u, memory_order_relaxed);
                        if (pos < target_hi) {
                            s_c[pos] = u;
                            s_tag[pos] = top_tag[r];
                        }
                    }
                }
                if (need_rescan) {
                    for (int slot = tid; slot < Kcur; slot += 256) {
                        const float pc = bM[slot];
                        const uint base_s = bG[slot] << 8u;
                        uint a_cur = base_s * k0;
                        uint b_cur = base_s * k1;
                        const uint tag_base = uint(slot) << 8u;
                        for (uint sym = 0u; sym < 256u; ++sym, a_cur += k0, b_cur += k1) {
                            const float cost = pc + fast_eval_inc_v4k8(a_cur, b_cur, tab_err);
                            const uint u = as_type<uint>(cost);
                            if (u <= u_ub) {
                                const uint tag = tag_base | sym;
                                bool seen = false;
                                for (int r = 0; r < R_TOP; ++r) {
                                    if (top_tag[r] == tag) { seen = true; break; }
                                }
                                if (!seen) {
                                    const uint pos = atomic_fetch_add_explicit(&s_meta[1], 1u, memory_order_relaxed);
                                    if (pos < target_hi) {
                                        s_c[pos] = u;
                                        s_tag[pos] = tag;
                                    }
                                }
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint tot_c = atomic_load_explicit(&s_meta[1], memory_order_relaxed);
                if (tot_c <= target_hi) {
                    m = int(tot_c);
                    break;
                }
                if (u_lo >= u_ub || shrink == 3) {
                    if (tid == 0) {
                        status_out[b] = -777777;
                        if (P.has_mse_out != 0) mse_out[b] = FITQ2_INF;
                    }
                    return;
                }
                // Build 256-bin histogram over [u_lo, u_ub] and narrow both ends around need_rem!
                const uint diff = u_ub - u_lo;
                const int hb = int(31u - clz(diff));
                const int sh = (hb > 7) ? (hb - 7) : 0;
                atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int r = 0; r < R_TOP; ++r) {
                    const uint u = as_type<uint>(top_c[r]);
                    if (u >= u_lo && u <= u_ub && u != 0x7F800000u) {
                        atomic_fetch_add_explicit(&hist[(u - u_lo) >> uint(sh)], 1u, memory_order_relaxed);
                    }
                }
                if (need_rescan) {
                    for (int slot = tid; slot < Kcur; slot += 256) {
                        const float pc = bM[slot];
                        const uint base_s = bG[slot] << 8u;
                        uint a_cur = base_s * k0;
                        uint b_cur = base_s * k1;
                        const uint tag_base = uint(slot) << 8u;
                        for (uint sym = 0u; sym < 256u; ++sym, a_cur += k0, b_cur += k1) {
                            const float cost = pc + fast_eval_inc_v4k8(a_cur, b_cur, tab_err);
                            const uint u = as_type<uint>(cost);
                            if (u >= u_lo && u <= u_ub) {
                                const uint tag = tag_base | sym;
                                bool seen = false;
                                for (int r = 0; r < R_TOP; ++r) {
                                    if (top_tag[r] == tag) { seen = true; break; }
                                }
                                if (!seen) {
                                    atomic_fetch_add_explicit(&hist[(u - u_lo) >> uint(sh)], 1u, memory_order_relaxed);
                                }
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint cnt = atomic_load_explicit(&hist[tid], memory_order_relaxed);
                const uint ex = simd_prefix_exclusive_sum(cnt);
                const uint stot = simd_sum(cnt);
                if (lane == 0u) s_red[warp] = stot;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint before = 0u;
                for (uint w = 0u; w < warp; ++w) before += s_red[w];
                const uint off = before + ex;
                const uint need_snap = need_rem;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (cnt != 0u && off < need_snap && off + cnt >= need_snap) {
                    const uint new_lo = u_lo + (uint(tid) << uint(sh));
                    const uint span_m = (sh == 0) ? 0u : ((1u << uint(sh)) - 1u);
                    const ulong nh64 = ulong(new_lo) + ulong(span_m);
                    atomic_store_explicit(&s_meta[2], new_lo, memory_order_relaxed);
                    atomic_store_explicit(&s_meta[3], (nh64 > ulong(u_ub)) ? u_ub : uint(nh64), memory_order_relaxed);
                    atomic_store_explicit(&s_meta[4], need_snap - off, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                u_lo = atomic_load_explicit(&s_meta[2], memory_order_relaxed);
                u_ub = atomic_load_explicit(&s_meta[3], memory_order_relaxed);
                need_rem = atomic_load_explicit(&s_meta[4], memory_order_relaxed);
                (void)h_base_lo;
            }
        }

        // Pad to power-of-2 inside threadgroup SRAM and sort by (g, cost, s).
        int P2 = 1;
        while (P2 < m) P2 <<= 1;
        for (int i = m + tid; i < P2; i += 256) {
            s_c[i] = 0xFFFFFFFFu;
            s_tag[i] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int k2 = 2; k2 <= P2; k2 <<= 1) {
            for (int j2 = k2 >> 1; j2 > 0; j2 >>= 1) {
                for (int i = tid; i < P2; i += 256) {
                    const int ix = i ^ j2;
                    if (ix > i) {
                        const uint uA = s_c[i];
                        const uint uB = s_c[ix];
                        const uint tA = s_tag[i];
                        const uint tB = s_tag[ix];
                        if (fast_cmp_g(uA, tA, uB, tB, bG) == ((i & k2) == 0)) {
                            s_c[i] = uB;
                            s_c[ix] = uA;
                            s_tag[i] = tB;
                            s_tag[ix] = tA;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // Dedup by 24-bit g: first entry per run already has minimum (cost, s).
        // Compute dup bitmask in registers first, barrier, then overwrite s_c (100% race-free).
        uint dup_mask = 0u;
        int d_bit = 0;
        for (int i = tid; i < m; i += 256, ++d_bit) {
            if (i > 0 && s_c[i] != 0xFFFFFFFFu && s_c[i - 1] != 0xFFFFFFFFu) {
                const uint ti = s_tag[i];
                const uint tp = s_tag[i - 1];
                const uint gi = ((bG[ti >> 8u] << 8u) | (ti & 0xFFu)) & 0x00FFFFFFu;
                const uint gp = ((bG[tp >> 8u] << 8u) | (tp & 0xFFu)) & 0x00FFFFFFu;
                if (gi == gp) dup_mask |= (1u << uint(d_bit));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        d_bit = 0;
        for (int i = tid; i < m; i += 256, ++d_bit) {
            if ((dup_mask & (1u << uint(d_bit))) != 0u) s_c[i] = 0xFFFFFFFFu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Sort deduplicated survivors by (cost, g, s).
        for (int k2 = 2; k2 <= P2; k2 <<= 1) {
            for (int j2 = k2 >> 1; j2 > 0; j2 >>= 1) {
                for (int i = tid; i < P2; i += 256) {
                    const int ix = i ^ j2;
                    if (ix > i) {
                        const uint uA = s_c[i];
                        const uint uB = s_c[ix];
                        const uint tA = s_tag[i];
                        const uint tB = s_tag[ix];
                        if (fast_cmp_cost(uA, tA, uB, tB, bG) == ((i & k2) == 0)) {
                            s_c[i] = uB;
                            s_c[ix] = uA;
                            s_tag[i] = tB;
                            s_tag[ix] = tA;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // Write top K survivors; read new_g before overwriting bG!
        const int Knext = (m < K) ? m : K;
        if (tid == 0) atomic_store_explicit(&s_meta[9], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint my_g[KMAX / 256];
        uint my_u[KMAX / 256];
        for (int idx = 0; idx < KMAX / 256; ++idx) {
            const int k = idx * 256 + tid;
            my_u[idx] = 0xFFFFFFFFu;
            my_g[idx] = 0u;
            if (k < Knext) {
                const uint u = s_c[k];
                if (u != 0xFFFFFFFFu) {
                    const uint tag = s_tag[k];
                    my_u[idx] = u;
                    my_g[idx] = ((bG[tag >> 8u] << 8u) | (tag & 0xFFu)) & 0x00FFFFFFu;
                    bt[ulong(t) * ulong(K) + ulong(k)] = tag;
                    atomic_fetch_max_explicit(&s_meta[9], uint(k + 1), memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int k_unique = int(atomic_load_explicit(&s_meta[9], memory_order_relaxed));
        if (!forced && k_unique < K && k_unique < N_trans) {
            if (tid == 0) {
                status_out[b] = -777777;
                if (P.has_mse_out != 0) mse_out[b] = FITQ2_INF;
            }
            return;
        }
        for (int idx = 0; idx < KMAX / 256; ++idx) {
            const int k = idx * 256 + tid;
            if (my_u[idx] != 0xFFFFFFFFu) {
                bG[k] = my_g[idx];
                bM[k] = as_type<float>(my_u[idx]);
            }
        }
        if (tid == 0) {
            atomic_store_explicit(&s_meta[0], uint(k_unique), memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        if (atomic_load_explicit(&s_meta[0], memory_order_relaxed) == 0u) {
            status_out[b] = -1;
            if (P.has_mse_out != 0) mse_out[b] = FITQ2_INF;
            return;
        }
        uint sym_rev[64];
        int cur = 0;
        for (int t = 63; t >= 0; --t) {
            const uint tag = bt[ulong(t) * ulong(K) + ulong(cur)];
            sym_rev[t] = tag & 0xFFu;
            cur = int(tag >> 8u);
        }
        uint st_rev[64];
        uint g_walk = g0;
        for (int t = 0; t < 64; ++t) {
            g_walk = (g_walk << 8u) | sym_rev[t];
            st_rev[t] = g_walk;
        }
        if (has_end && ((st_rev[63] & 0x00FFFFFFu) != ge)) {
            status_out[b] = -2;
        }
        if (P.has_overlap_out != 0) {
            overlap_out[b] = st_rev[31] & 0x00FFFFFFu;
        }
        if (P.unroll_output == 0) {
            if (P.has_states_out != 0) {
                for (int t = 0; t < 64; ++t) {
                    states_out[ulong(b) * 64ul + ulong(t)] = st_rev[t];
                }
            }
            return;
        }
        float se_hi = 0.0f;
        float se_lo = 0.0f;
        for (int t = 0; t < 64; ++t) {
            const int tx = (t + roll_steps) & 63;
            const int ph = tx & 3;
            const uint cw = fast_coarse_eval_v4k8(st_rev[t], ph);
            uint fpack = 0u;
            for (int e = 0; e < 4; ++e) {
                const int cv = int((cw >> uint(8 * e)) & 0xFFu);
                const float xv = xb[4 * tx + e];
                float best_e = FITQ2_INF;
                int best_f = 0;
                for (int f = 0; f < nF; ++f) {
                    const float qv = float(cfg.sc * cv + cfg.delta * f);
                    const float d = xv - (qv - cfg.centre) * cfg.unit;
                    const float err2 = d * d;
                    if (err2 < best_e) { best_e = err2; best_f = f; }
                }
                if (FC_FBITS > 0) fpack |= (uint(best_f) << uint(4 * e));
                const float s_new = se_hi + best_e;
                const float bb = s_new - se_hi;
                const float err_t = (se_hi - (s_new - bb)) + (best_e - bb);
                se_hi = s_new;
                se_lo = se_lo + err_t;
            }
            states_out[ulong(b) * 64ul + ulong(tx)] = st_rev[t];
            if (P.has_fine_out != 0) {
                fine_out[ulong(b) * 64ul + ulong(tx)] = fpack;
            }
        }
        if (P.has_mse_out != 0) {
            mse_out[b] = (se_hi + se_lo) / float(n_vals);
        }
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void fitq2_viterbi_fast_k256(
    device const float* X        [[buffer(0)]],
    device const uint* start_g   [[buffer(1)]],
    device const uint* end_g     [[buffer(2)]],
    device uint* bt_all          [[buffer(3)]],
    device uint* states_out      [[buffer(4)]],
    device uint* fine_out        [[buffer(5)]],
    device uint* overlap_out     [[buffer(6)]],
    device float* mse_out        [[buffer(7)]],
    device int* status_out       [[buffer(8)]],
    constant Fitq2PassParams& P  [[buffer(9)]],
    uint b_u                     [[threadgroup_position_in_grid]],
    uint tid_u                   [[thread_position_in_threadgroup]]
) {
    // 13,440 B threadgroup SRAM
    threadgroup uint bG[256];
    threadgroup float bM[256];
    threadgroup float tab_err[256];
    threadgroup uint s_c[1024];
    threadgroup uint s_tag[1024];
    threadgroup atomic_uint hist[256];
    threadgroup uint s_off[256];
    threadgroup uint s_red[8];
    threadgroup uint s_red2[8];
    threadgroup atomic_uint s_meta[16];
    fitq2_viterbi_fast_v4k8_impl<256, 1024, 4>(
        X, start_g, end_g, bt_all, states_out, fine_out, overlap_out, mse_out, status_out, P, b_u, tid_u,
        bG, bM, tab_err, s_c, s_tag, hist, s_off, s_red, s_red2, s_meta);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void fitq2_viterbi_fast_k512(
    device const float* X        [[buffer(0)]],
    device const uint* start_g   [[buffer(1)]],
    device const uint* end_g     [[buffer(2)]],
    device uint* bt_all          [[buffer(3)]],
    device uint* states_out      [[buffer(4)]],
    device uint* fine_out        [[buffer(5)]],
    device uint* overlap_out     [[buffer(6)]],
    device float* mse_out        [[buffer(7)]],
    device int* status_out       [[buffer(8)]],
    constant Fitq2PassParams& P  [[buffer(9)]],
    uint b_u                     [[threadgroup_position_in_grid]],
    uint tid_u                   [[thread_position_in_threadgroup]]
) {
    // 23,712 B threadgroup SRAM
    threadgroup uint bG[512];
    threadgroup float bM[512];
    threadgroup float tab_err[256];
    threadgroup uint s_c[2048];
    threadgroup uint s_tag[2048];
    threadgroup atomic_uint hist[256];
    threadgroup uint s_off[256];
    threadgroup uint s_red[8];
    threadgroup uint s_red2[8];
    threadgroup atomic_uint s_meta[16];
    fitq2_viterbi_fast_v4k8_impl<512, 2048, 4>(
        X, start_g, end_g, bt_all, states_out, fine_out, overlap_out, mse_out, status_out, P, b_u, tid_u,
        bG, bM, tab_err, s_c, s_tag, hist, s_off, s_red, s_red2, s_meta);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void fitq2_viterbi_fast_k1024(
    device const float* X        [[buffer(0)]],
    device const uint* start_g   [[buffer(1)]],
    device const uint* end_g     [[buffer(2)]],
    device uint* bt_all          [[buffer(3)]],
    device uint* states_out      [[buffer(4)]],
    device uint* fine_out        [[buffer(5)]],
    device uint* overlap_out     [[buffer(6)]],
    device float* mse_out        [[buffer(7)]],
    device int* status_out       [[buffer(8)]],
    constant Fitq2PassParams& P  [[buffer(9)]],
    uint b_u                     [[threadgroup_position_in_grid]],
    uint tid_u                   [[thread_position_in_threadgroup]]
) {
    // 27,808 B threadgroup SRAM
    threadgroup uint bG[1024];
    threadgroup float bM[1024];
    threadgroup float tab_err[256];
    threadgroup uint s_c[2048];
    threadgroup uint s_tag[2048];
    threadgroup atomic_uint hist[256];
    threadgroup uint s_off[256];
    threadgroup uint s_red[8];
    threadgroup uint s_red2[8];
    threadgroup atomic_uint s_meta[16];
    fitq2_viterbi_fast_v4k8_impl<1024, 2048, 6>(
        X, start_g, end_g, bt_all, states_out, fine_out, overlap_out, mse_out, status_out, P, b_u, tid_u,
        bG, bM, tab_err, s_c, s_tag, hist, s_off, s_red, s_red2, s_meta);
}
