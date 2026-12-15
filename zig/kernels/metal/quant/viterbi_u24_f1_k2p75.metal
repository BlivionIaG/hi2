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

static inline uint meta_pack(uint prev, uint branch) { return (prev & 0x7Fu) | ((branch & 0xFFFu) << 7); }
static inline uint meta_prev(uint meta) { return meta & 0x7Fu; }
static inline uint meta_branch(uint meta) { return (meta >> 7) & 0xFFFu; }
static inline uint key_state(uint64_t key) { return (uint)(key >> 32); }
static inline float key_cost(uint64_t key) { return as_type<float>((uint)key); }
static inline uint64_t key_make(uint state, float cost) { return ((uint64_t)state << 32) | (uint)as_type<uint>(cost); }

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

kernel void kir_metal_viterbi_u24_f1_k2p75(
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
                cur_key = s_key[tid >> 1u];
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
                    for (uint b = 0u; b < HALF_N; b++) {
                        const uint branch = b_start + b;
                        if ((branch & req_mask) != req_val) continue;
                        const uint win = ((ps << KS) | branch) & 0xFFFFFFu;
                        const float tot = pc + eval_step(win, k0, s_y + t * 4u, nullptr, 0u, nullptr);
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
