// SPDX-License-Identifier: Apache-2.0
// Fast RDNA2 (gfx1030) u24 True Top-128 LDS Bitonic-Sort 2-pass tail-biting Viterbi encoder.
// Uses full-rate 1-cycle v_mul_u32_u24 (__umul24), 0 global temp_edges writes, ~32.6 KB LDS.

#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

__device__ __constant__ uint32_t U24_K0[4] = {
    0x9C08B7u, 0x21C301u, 0xBE79B1u, 0x93FDEDu
};

__device__ __constant__ uint32_t U24_K1[4] = {
    0xA3BAE7u, 0x541CA5u, 0x64AA37u, 0xB0A0D3u
};

__device__ __constant__ int32_t CB3_A[8] = {-38, -20, -10, -3, 3, 10, 20, 38};
__device__ __constant__ int32_t CB3_B[8] = {-21, -11, -5, -1, 1, 5, 11, 21};

template <int CODE_ID>
struct CodecTrait;

// 0: u24_tri_k1p5 (1.5 bpw)
template <> struct CodecTrait<0> {
    static constexpr int KS_C = 6;
    static constexpr int FINE_BITS = 0;
    static constexpr int IH4_MODE = 0;
    static constexpr int DELTA = 0;
    static constexpr int TOTAL_WORDS = 12;
};

// 1: u24_tri_k2 (2.0 bpw)
template <> struct CodecTrait<1> {
    static constexpr int KS_C = 8;
    static constexpr int FINE_BITS = 0;
    static constexpr int IH4_MODE = 0;
    static constexpr int DELTA = 0;
    static constexpr int TOTAL_WORDS = 16;
};

// 2: u24_tri_k2p5 (2.5 bpw)
template <> struct CodecTrait<2> {
    static constexpr int KS_C = 10;
    static constexpr int FINE_BITS = 0;
    static constexpr int IH4_MODE = 0;
    static constexpr int DELTA = 0;
    static constexpr int TOTAL_WORDS = 20;
};

// 3: u24_tri_f1_k3 (3.0 bpw winner, d=6)
template <> struct CodecTrait<3> {
    static constexpr int KS_C = 8;
    static constexpr int FINE_BITS = 1;
    static constexpr int IH4_MODE = 0;
    static constexpr int DELTA = 6;
    static constexpr int TOTAL_WORDS = 24;
};

// 4: u24_ih4s_k3p5 (3.5 bpw winner, d=4)
template <> struct CodecTrait<4> {
    static constexpr int KS_C = 6;
    static constexpr int FINE_BITS = 2;
    static constexpr int IH4_MODE = 1;
    static constexpr int DELTA = 4;
    static constexpr int TOTAL_WORDS = 28;
};

// 5: u24_q2z_k4 (4.0 bpw winner, d=4)
template <> struct CodecTrait<5> {
    static constexpr int KS_C = 8;
    static constexpr int FINE_BITS = 2;
    static constexpr int IH4_MODE = 2;
    static constexpr int DELTA = 4;
    static constexpr int TOTAL_WORDS = 32;
};

// 6: u24_tri_f1_k2p5 (2.5 bpw fast variant, d=4)
template <> struct CodecTrait<6> {
    static constexpr int KS_C = 6;
    static constexpr int FINE_BITS = 1;
    static constexpr int IH4_MODE = 0;
    static constexpr int DELTA = 4;
    static constexpr int TOTAL_WORDS = 20;
};

// 7: u24_tri_f1_k3_d3 (3.0 bpw preferred low-VALU, d=3)
template <> struct CodecTrait<7> {
    static constexpr int KS_C = 8;
    static constexpr int FINE_BITS = 1;
    static constexpr int IH4_MODE = 0;
    static constexpr int DELTA = 3;
    static constexpr int TOTAL_WORDS = 24;
};

// 8: u24_tri_f1_k2p5_d6 (2.5 bpw upgraded delta=6)
template <> struct CodecTrait<8> {
    static constexpr int KS_C = 6;
    static constexpr int FINE_BITS = 1;
    static constexpr int IH4_MODE = 0;
    static constexpr int DELTA = 6;
    static constexpr int TOTAL_WORDS = 20;
};

// 9: u24_p3sum_k2 (2.0 bpw v_perm_b32 Gaussian)
template <> struct CodecTrait<9> {
    static constexpr int KS_C = 8;
    static constexpr int FINE_BITS = 0;
    static constexpr int IH4_MODE = 3;
    static constexpr int DELTA = 0;
    static constexpr int TOTAL_WORDS = 16;
};

// 10: u24_p3sum_k3 (3.0 bpw v_perm_b32 Gaussian, d=20)
template <> struct CodecTrait<10> {
    static constexpr int KS_C = 8;
    static constexpr int FINE_BITS = 1;
    static constexpr int IH4_MODE = 3;
    static constexpr int DELTA = 20;
    static constexpr int TOTAL_WORDS = 24;
};

template <int IH4_MODE, int FINE_BITS, int DELTA>
__device__ __forceinline__ float eval_step_cost(
    uint32_t win,
    uint32_t k0,
    uint32_t k1,
    const float* __restrict__ y,
    uint8_t& out_fpack
) {
    uint32_t a = __umul24(win, k0);
    float err = 0.0f;
    uint8_t fpack = 0u;

    if constexpr (IH4_MODE == 0) {
        uint32_t hi = (a >> 4) & 0x0F0F0F0Fu;
        uint32_t lo = a & 0x0F0F0F0Fu;
        uint32_t q_s = ((hi | 0x80808080u) - lo) ^ 0x80808080u;
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            int c = static_cast<int>(static_cast<int8_t>((q_s >> (8 * v)) & 0xFFu));
            float total = static_cast<float>(c);
            if constexpr (FINE_BITS == 1) {
                int f = (y[v] > total) ? 1 : 0;
                total = static_cast<float>(c + DELTA * (2 * f - 1));
                fpack |= static_cast<uint8_t>(f << (2 * v));
            }
            float d = total - y[v];
            err += d * d;
        }
    } else if constexpr (IH4_MODE == 1) {
        uint32_t b = __umul24(win, k1);
        uint32_t pos = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
        uint32_t neg = (b & 0x0F0F0F0Fu) + ((b >> 4) & 0x0F0F0F0Fu);
        uint32_t q_s = ((pos | 0x80808080u) - neg) ^ 0x80808080u;
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            int c = static_cast<int>(static_cast<int8_t>((q_s >> (8 * v)) & 0xFFu));
            float fc = static_cast<float>(c);
            int f = __float2int_rn(((y[v] - fc) * (1.0f / (2.0f * static_cast<float>(DELTA)))) + 1.5f);
            f = f < 0 ? 0 : (f > 3 ? 3 : f);
            float d = static_cast<float>(c + DELTA * (2 * f - 3)) - y[v];
            err += d * d;
            fpack |= static_cast<uint8_t>(f << (2 * v));
        }
    } else if constexpr (IH4_MODE == 2) {
        uint32_t cw = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            int c = static_cast<int>((cw >> (8 * v)) & 0xFFu);
            float yb = y[v] + 21.0f;
            int f = __float2int_rn((yb - static_cast<float>(c)) * 0.25f);
            f = f < 0 ? 0 : (f > 3 ? 3 : f);
            float d = static_cast<float>(c + 4 * f - 21) - y[v];
            err += d * d;
            fpack |= static_cast<uint8_t>(f << (2 * v));
        }
    } else {
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            uint32_t bk = (a >> (8 * v)) & 0xFFu;
            int c = CB3_A[(bk >> 5) & 7u] + CB3_B[(bk >> 1) & 7u];
            float total = static_cast<float>(c);
            if constexpr (FINE_BITS == 1) {
                int f = (y[v] > total) ? 1 : 0;
                total = static_cast<float>(c + DELTA * (2 * f - 1));
                fpack |= static_cast<uint8_t>(f << (2 * v));
            }
            float d = total - y[v];
            err += d * d;
        }
    }

    out_fpack = fpack;
    return err;
}

__device__ __forceinline__ uint32_t pack_meta(uint32_t prev, uint32_t branch, uint8_t fpack) {
    return (prev & 0x7Fu) | ((branch & 0x3FFu) << 7) | (static_cast<uint32_t>(fpack) << 17);
}

__device__ __forceinline__ void dedup_and_sort_top128(
    int tid,
    float* s_cost,
    uint32_t* s_state,
    uint32_t* s_meta,
    uint64_t* s_key
) {
    // Pass A: key = (state << 32) | float_as_uint(cost); sort ascending by key so identical states group with min cost first
    s_key[tid] = (static_cast<uint64_t>(s_state[tid]) << 32) | static_cast<uint64_t>(__float_as_uint(s_cost[tid]));
    s_key[tid + 256] = (static_cast<uint64_t>(s_state[tid + 256]) << 32) | static_cast<uint64_t>(__float_as_uint(s_cost[tid + 256]));
    __syncthreads();
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int lo = tid & (j - 1);
            int i = ((tid - lo) << 1) | lo;
            int ixj = i | j;
            bool dir = ((i & k) == 0);
            uint64_t ki = s_key[i];
            uint64_t kx = s_key[ixj];
            if (dir ? (ki > kx) : (ki < kx)) {
                s_key[i] = kx;
                s_key[ixj] = ki;
                uint32_t mi = s_meta[i];
                s_meta[i] = s_meta[ixj];
                s_meta[ixj] = mi;
            }
            __syncthreads();
        }
    }

    // Read out sorted keys; mask duplicate states (non-first element with same upper 32 bits) to 1e30f
    uint64_t k_a = s_key[tid];
    uint64_t k_b = s_key[tid + 256];
    uint32_t st_a = static_cast<uint32_t>(k_a >> 32);
    uint32_t st_b = static_cast<uint32_t>(k_b >> 32);
    float c_a = __uint_as_float(static_cast<uint32_t>(k_a & 0xFFFFFFFFu));
    float c_b = __uint_as_float(static_cast<uint32_t>(k_b & 0xFFFFFFFFu));
    bool dup_a = (tid > 0) && (st_a == static_cast<uint32_t>(s_key[tid - 1] >> 32));
    bool dup_b = (st_b == static_cast<uint32_t>(s_key[tid + 255] >> 32));
    __syncthreads();
    s_cost[tid] = dup_a ? 1e30f : c_a;
    s_state[tid] = st_a;
    s_cost[tid + 256] = dup_b ? 1e30f : c_b;
    s_state[tid + 256] = st_b;
    __syncthreads();

    // Pass B: sort ascending by cost to get exact top-128 unique next_states
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int lo = tid & (j - 1);
            int i = ((tid - lo) << 1) | lo;
            int ixj = i | j;
            bool dir = ((i & k) == 0);
            float ci = s_cost[i];
            float cx = s_cost[ixj];
            if (dir ? (ci > cx) : (ci < cx)) {
                s_cost[i] = cx;
                s_cost[ixj] = ci;
                uint32_t si = s_state[i];
                s_state[i] = s_state[ixj];
                s_state[ixj] = si;
                uint32_t mi = s_meta[i];
                s_meta[i] = s_meta[ixj];
                s_meta[ixj] = mi;
            }
            __syncthreads();
        }
    }
}

template <int CODE_ID>
__global__ __launch_bounds__(256) void hi2v6_viterbi_encode_kernel(
    const float* __restrict__ target_tiles,  // [N, 256]
    int8_t* __restrict__ out_q_i8,           // [N, 256]
    uint32_t* __restrict__ out_words,        // [N, TOTAL_WORDS] (may be nullptr)
    int n_tiles
) {
    using Trait = CodecTrait<CODE_ID>;
    constexpr int KS_C = Trait::KS_C;
    constexpr int FINE_BITS = Trait::FINE_BITS;
    constexpr int IH4_MODE = Trait::IH4_MODE;
    constexpr int DELTA = Trait::DELTA;
    constexpr int TOTAL_WORDS = Trait::TOTAL_WORDS;
    constexpr int M_BITS = 24 - KS_C;
    constexpr uint32_t STATE_MASK = (1u << M_BITS) - 1u;
    constexpr int N_CLOSE = (M_BITS + KS_C - 1) / KS_C;
    constexpr int TOTAL_C_BITS = 64 * KS_C;
    constexpr int WC = (TOTAL_C_BITS + 31) / 32;
    constexpr uint32_t N_BRANCHES = 1u << KS_C;

    const int tile = blockIdx.x;
    if (tile >= n_tiles) return;
    const int tid = threadIdx.x;  // 0..255

    __shared__ float s_target[64][4];
    __shared__ float s_cur_cost[128];
    __shared__ uint32_t s_cur_state[128];
    __shared__ float s_cand_cost[512];
    __shared__ uint32_t s_cand_state[512];
    __shared__ uint32_t s_cand_meta[512];
    __shared__ uint64_t s_cand_key[512];

    __shared__ uint8_t s_prev[64][128];
    __shared__ uint8_t s_br_lo[64][128];
    __shared__ uint8_t s_aux[64][128];

    __shared__ uint32_t s_s0;
    __shared__ uint16_t s_win_branch[64];
    __shared__ uint32_t s_win_fine32[64];
    __shared__ uint32_t s_win_state[64];

    {
        float val = target_tiles[tile * 256 + tid];
        s_target[tid >> 2][tid & 3] = val;
    }
    __syncthreads();

    // -----------------------------------------------------------------------
    // Two-pass loop (pass=0 discovers s0, pass=1 tail-bites s0 -> s0)
    // -----------------------------------------------------------------------
    for (int pass = 0; pass < 2; ++pass) {
        const uint32_t start_state = (pass == 0) ? 0u : s_s0;
        if (tid < 128) {
            s_cur_cost[tid] = (tid == 0) ? 0.0f : 1e30f;
            s_cur_state[tid] = start_state;
        }
        __syncthreads();

        for (int t = 0; t < 64; ++t) {
            uint32_t req_mask = 0u;
            uint32_t req_val = 0u;
            if (pass == 1 && t >= 64 - N_CLOSE) {
                for (int j = 0; j < KS_C; ++j) {
                    int pos = t * KS_C + j;
                    if (pos >= TOTAL_C_BITS - M_BITS) {
                        int s0_bit = TOTAL_C_BITS - 1 - pos;
                        uint32_t b_bit = 1u << (KS_C - 1 - j);
                        req_mask |= b_bit;
                        if ((start_state >> s0_bit) & 1u) req_val |= b_bit;
                    }
                }
            }

            const uint32_t k0 = U24_K0[t & 3];
            const uint32_t k1 = U24_K1[t & 3];
            const float y[4] = {
                s_target[t][0], s_target[t][1], s_target[t][2], s_target[t][3]
            };

            float c0 = 1e30f, c1 = 1e30f;
            uint32_t st0 = 0u, st1 = 0u;
            uint32_t m0 = 0u, m1 = 0u;

            if (t == 0) {
                // Only parent slot 0 is active at t=0.
                const uint32_t ps = start_state;
                if constexpr (KS_C <= 8) {
                    uint32_t b = static_cast<uint32_t>(tid);
                    if (b < N_BRANCHES && ((b & req_mask) == req_val)) {
                        uint32_t win = ((ps << KS_C) | b) & 0xFFFFFFu;
                        uint8_t fp = 0u;
                        c0 = eval_step_cost<IH4_MODE, FINE_BITS, DELTA>(win, k0, k1, y, fp);
                        st0 = win & STATE_MASK;
                        m0 = pack_meta(0u, b, fp);
                    }
                } else {
                    // KS_C == 10: 4 branches per thread
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        uint32_t b = (k << 8) | static_cast<uint32_t>(tid);
                        if ((b & req_mask) != req_val) continue;
                        uint32_t win = ((ps << 10) | b) & 0xFFFFFFu;
                        uint8_t fp = 0u;
                        float tot = eval_step_cost<IH4_MODE, FINE_BITS, DELTA>(win, k0, k1, y, fp);
                        uint32_t nst = win & STATE_MASK;
                        uint32_t meta = pack_meta(0u, b, fp);
                        if (tot < c0) {
                            c1 = c0; st1 = st0; m1 = m0;
                            c0 = tot; st0 = nst; m0 = meta;
                        } else if (tot < c1) {
                            c1 = tot; st1 = nst; m1 = meta;
                        }
                    }
                }
            } else {
                // 2 threads per active parent slot in [0..127]
                const uint32_t prev = static_cast<uint32_t>(tid >> 1);
                const uint32_t half = static_cast<uint32_t>(tid & 1);
                const float pc = s_cur_cost[prev];
                if (pc < 1e29f) {
                    const uint32_t ps = s_cur_state[prev];
                    constexpr uint32_t HALF_B = N_BRANCHES >> 1;
                    const uint32_t b_start = half * HALF_B;
                    const uint32_t b_end = b_start + HALF_B;
                    for (uint32_t b = b_start; b < b_end; ++b) {
                        if ((b & req_mask) != req_val) continue;
                        uint32_t win = ((ps << KS_C) | b) & 0xFFFFFFu;
                        uint8_t fp = 0u;
                        float tot = pc + eval_step_cost<IH4_MODE, FINE_BITS, DELTA>(win, k0, k1, y, fp);
                        uint32_t nst = win & STATE_MASK;
                        uint32_t meta = pack_meta(prev, b, fp);
                        if (tot < c0) {
                            c1 = c0; st1 = st0; m1 = m0;
                            c0 = tot; st0 = nst; m0 = meta;
                        } else if (tot < c1) {
                            c1 = tot; st1 = nst; m1 = meta;
                        }
                    }
                }
            }

            s_cand_cost[tid] = c0;
            s_cand_state[tid] = st0;
            s_cand_meta[tid] = m0;
            s_cand_cost[tid + 256] = c1;
            s_cand_state[tid + 256] = st1;
            s_cand_meta[tid + 256] = m1;

            dedup_and_sort_top128(tid, s_cand_cost, s_cand_state, s_cand_meta, s_cand_key);

            if (tid < 128) {
                s_cur_cost[tid] = s_cand_cost[tid];
                s_cur_state[tid] = s_cand_state[tid];
                if (pass == 1) {
                    uint32_t meta = s_cand_meta[tid];
                    uint32_t prev = meta & 0x7Fu;
                    uint32_t branch = (meta >> 7) & 0x3FFu;
                    uint32_t fp = (meta >> 17) & 0xFFu;
                    s_prev[t][tid] = static_cast<uint8_t>(prev);
                    s_br_lo[t][tid] = static_cast<uint8_t>(branch & 0xFFu);
                    s_aux[t][tid] = static_cast<uint8_t>((KS_C == 10) ? (branch >> 8) : fp);
                }
            }
            __syncthreads();
        }

        if (pass == 0) {
            if (tid == 0) {
                s_s0 = s_cur_state[0] & STATE_MASK;
            }
            __syncthreads();
        }
    }

    // Backtrack from slot 0 (globally minimum seam-closed path ending at s0)
    if (tid == 0) {
        int cur = 0;
        for (int t = 63; t >= 0; --t) {
            uint32_t br_lo = static_cast<uint32_t>(s_br_lo[t][cur]);
            uint32_t aux = static_cast<uint32_t>(s_aux[t][cur]);
            s_win_branch[t] = static_cast<uint16_t>((KS_C == 10) ? ((aux << 8) | br_lo) : br_lo);
            uint32_t f32 = (aux & 3u) | (((aux >> 2) & 3u) << 8) | (((aux >> 4) & 3u) << 16) | (((aux >> 6) & 3u) << 24);
            s_win_fine32[t] = f32;
            cur = static_cast<int>(s_prev[t][cur]);
        }
        uint32_t st = s_s0;
        for (int t = 0; t < 64; ++t) {
            uint32_t win = ((st << KS_C) | static_cast<uint32_t>(s_win_branch[t])) & 0xFFFFFFu;
            s_win_state[t] = win;
            st = win & STATE_MASK;
        }
    }
    __syncthreads();

    if (tid < 64) {
        const int t = tid;
        const uint32_t win = s_win_state[t];
        const uint32_t k0 = U24_K0[t & 3];
        const uint32_t k1 = U24_K1[t & 3];
        int8_t* dst = out_q_i8 + tile * 256 + t * 4;

        if constexpr (IH4_MODE == 0) {
            uint32_t a = __umul24(win, k0);
            uint32_t hi = (a >> 4) & 0x0F0F0F0Fu;
            uint32_t lo = a & 0x0F0F0F0Fu;
            uint32_t q_s = ((hi | 0x80808080u) - lo) ^ 0x80808080u;
            if constexpr (FINE_BITS == 1) {
                uint32_t fw = s_win_fine32[t];
                uint32_t dmask = 0x01010101u * static_cast<uint32_t>(DELTA);
                uint32_t sh = fw * (2u * static_cast<uint32_t>(DELTA));
                uint32_t hi_t = ((a >> 4) & 0x0F0F0F0Fu) + sh + 0x80808080u;
                uint32_t lo_t = (a & 0x0F0F0F0Fu) + dmask;
                q_s = (hi_t - lo_t) ^ 0x80808080u;
            }
            *reinterpret_cast<uint32_t*>(dst) = q_s;
        } else if constexpr (IH4_MODE == 1) {
            uint32_t a = __umul24(win, k0);
            uint32_t b = __umul24(win, k1);
            uint32_t pos = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
            uint32_t neg = (b & 0x0F0F0F0Fu) + ((b >> 4) & 0x0F0F0F0Fu);
            uint32_t fw = s_win_fine32[t];
            uint32_t hi_t = pos + (fw << 3) + 0x80808080u;
            uint32_t lo_t = neg + 0x0C0C0C0Cu;
            uint32_t q_s = (hi_t - lo_t) ^ 0x80808080u;
            *reinterpret_cast<uint32_t*>(dst) = q_s;
        } else if constexpr (IH4_MODE == 2) {
            uint32_t a = __umul24(win, k0);
            uint32_t c = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
            uint32_t fw = s_win_fine32[t];
            uint32_t r = c + (fw << 2);
            uint32_t q_s = ((r | 0x80808080u) - 0x15151515u) ^ 0x80808080u;
            *reinterpret_cast<uint32_t*>(dst) = q_s;
        } else {
            uint32_t a = __umul24(win, k0);
            uint32_t fw = (FINE_BITS == 1) ? s_win_fine32[t] : 0u;
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                uint32_t bk = (a >> (8 * v)) & 0xFFu;
                int val = CB3_A[(bk >> 5) & 7u] + CB3_B[(bk >> 1) & 7u];
                if constexpr (FINE_BITS == 1) {
                    int f = static_cast<int>((fw >> (8 * v)) & 1u);
                    val += DELTA * (2 * f - 1);
                }
                dst[v] = static_cast<int8_t>(val);
            }
        }
    }

    if (out_words != nullptr) {
        if (tid < WC) {
            uint32_t wval = 0u;
            for (int bit = 0; bit < 32; ++bit) {
                int pos = tid * 32 + bit;
                if (pos < TOTAL_C_BITS) {
                    int st_idx = pos / KS_C;
                    int j = pos % KS_C;
                    uint32_t b = (static_cast<uint32_t>(s_win_branch[st_idx]) >> (KS_C - 1 - j)) & 1u;
                    wval |= b << (31 - bit);
                }
            }
            out_words[tile * TOTAL_WORDS + tid] = wval;
        }
        if constexpr (FINE_BITS == 1) {
            if (tid >= WC && tid < WC + 8) {
                int fw_idx = tid - WC;
                uint32_t wval = 0u;
                for (int s = 0; s < 8; ++s) {
                    wval |= s_win_fine32[fw_idx * 8 + s] << s;
                }
                out_words[tile * TOTAL_WORDS + tid] = wval;
            }
        } else if constexpr (FINE_BITS == 2) {
            if (tid >= WC && tid < WC + 16) {
                int fw_idx = tid - WC;
                uint32_t wval = 0u;
                for (int s = 0; s < 4; ++s) {
                    wval |= s_win_fine32[fw_idx * 4 + s] << (2 * s);
                }
                out_words[tile * TOTAL_WORDS + tid] = wval;
            }
        }
    }
}

}  // namespace

extern "C" int hi2v6_viterbi_encode(
    int code_id,
    const float* target_tiles,
    int8_t* out_q_i8,
    uint32_t* out_words,
    int n_tiles,
    hipStream_t stream
) {
    if (n_tiles <= 0) return 0;
    dim3 grid(static_cast<unsigned>(n_tiles), 1, 1);
    dim3 block(256, 1, 1);
    switch (code_id) {
        case 0:
            hipLaunchKernelGGL(hi2v6_viterbi_encode_kernel<0>, grid, block, 0, stream, target_tiles, out_q_i8, out_words, n_tiles);
            break;
        case 1:
            hipLaunchKernelGGL(hi2v6_viterbi_encode_kernel<1>, grid, block, 0, stream, target_tiles, out_q_i8, out_words, n_tiles);
            break;
        case 2:
            hipLaunchKernelGGL(hi2v6_viterbi_encode_kernel<2>, grid, block, 0, stream, target_tiles, out_q_i8, out_words, n_tiles);
            break;
        case 3:
            hipLaunchKernelGGL(hi2v6_viterbi_encode_kernel<3>, grid, block, 0, stream, target_tiles, out_q_i8, out_words, n_tiles);
            break;
        case 4:
            hipLaunchKernelGGL(hi2v6_viterbi_encode_kernel<4>, grid, block, 0, stream, target_tiles, out_q_i8, out_words, n_tiles);
            break;
        case 5:
            hipLaunchKernelGGL(hi2v6_viterbi_encode_kernel<5>, grid, block, 0, stream, target_tiles, out_q_i8, out_words, n_tiles);
            break;
        case 6:
            hipLaunchKernelGGL(hi2v6_viterbi_encode_kernel<6>, grid, block, 0, stream, target_tiles, out_q_i8, out_words, n_tiles);
            break;
        case 7:
            hipLaunchKernelGGL(hi2v6_viterbi_encode_kernel<7>, grid, block, 0, stream, target_tiles, out_q_i8, out_words, n_tiles);
            break;
        case 8:
            hipLaunchKernelGGL(hi2v6_viterbi_encode_kernel<8>, grid, block, 0, stream, target_tiles, out_q_i8, out_words, n_tiles);
            break;
        case 9:
            hipLaunchKernelGGL(hi2v6_viterbi_encode_kernel<9>, grid, block, 0, stream, target_tiles, out_q_i8, out_words, n_tiles);
            break;
        case 10:
            hipLaunchKernelGGL(hi2v6_viterbi_encode_kernel<10>, grid, block, 0, stream, target_tiles, out_q_i8, out_words, n_tiles);
            break;
        default:
            return -1;
    }
    return static_cast<int>(hipGetLastError());
}

template <int CODE_ID>
__global__ __launch_bounds__(64) void hi2v6_decode_p3_idx6_kernel(
    const uint32_t* __restrict__ in_words,
    uint8_t* __restrict__ out_idx6,
    int8_t* __restrict__ out_f1_signed,
    int n_tiles
) {
    using Trait = CodecTrait<CODE_ID>;
    constexpr int KS_C = Trait::KS_C;
    constexpr int FINE_BITS = Trait::FINE_BITS;
    constexpr int TOTAL_WORDS = Trait::TOTAL_WORDS;
    constexpr int WC = (64 * KS_C + 31) / 32;
    constexpr int BC = 64 * KS_C;

    const int tile = blockIdx.x;
    const int t = threadIdx.x;
    if (tile >= n_tiles || t >= 64) return;

    const uint32_t* tw = in_words + static_cast<size_t>(tile) * TOTAL_WORDS;
    uint32_t win = 0u;
    #pragma unroll
    for (int off = 0; off < 24; ++off) {
        int pos = ((t + 1) * KS_C - 24 + off + BC) % BC;
        uint32_t b = (tw[pos >> 5] >> (31 - (pos & 31))) & 1u;
        win = (win << 1) | b;
    }
    uint32_t a = __umul24(win, U24_K0[t & 3]);
    uint32_t fw = (FINE_BITS == 1) ? ((tw[WC + (t >> 3)] >> (t & 7)) & 0x01010101u) : 0u;
    size_t base_out = static_cast<size_t>(tile) * 256 + static_cast<size_t>(t) * 4;
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        uint32_t bk = (a >> (8 * v)) & 0xFFu;
        out_idx6[base_out + v] = static_cast<uint8_t>((((bk >> 5) & 7u) << 3) | ((bk >> 1) & 7u));
        if (out_f1_signed != nullptr) {
            if constexpr (FINE_BITS == 1) {
                int f = static_cast<int>((fw >> (8 * v)) & 1u);
                out_f1_signed[base_out + v] = static_cast<int8_t>(2 * f - 1);
            } else {
                out_f1_signed[base_out + v] = static_cast<int8_t>(0);
            }
        }
    }
}

extern "C" int hi2v6_decode_p3_idx6(
    int code_id,
    const uint32_t* in_words,
    uint8_t* out_idx6,
    int8_t* out_f1_signed,
    int n_tiles,
    hipStream_t stream
) {
    if (n_tiles <= 0) return 0;
    dim3 grid(static_cast<unsigned>(n_tiles), 1, 1);
    dim3 block(64, 1, 1);
    switch (code_id) {
        case 9:
            hipLaunchKernelGGL(hi2v6_decode_p3_idx6_kernel<9>, grid, block, 0, stream, in_words, out_idx6, out_f1_signed, n_tiles);
            break;
        case 10:
            hipLaunchKernelGGL(hi2v6_decode_p3_idx6_kernel<10>, grid, block, 0, stream, in_words, out_idx6, out_f1_signed, n_tiles);
            break;
        default:
            return -1;
    }
    return static_cast<int>(hipGetLastError());
}

__device__ __constant__ int8_t V5_CB2[4] = {-127, -38, 38, 127};
__device__ __constant__ int8_t V5_CB3[8] = {-127, -79, -45, -14, 14, 45, 79, 127};
__device__ __constant__ int8_t V5_CB4[16] = {
    -127, -96, -75, -58, -44, -31, -18, -6, 6, 18, 31, 44, 58, 75, 96, 127
};

__global__ __launch_bounds__(256) void hi2v5_gptq_block_kernel(
    float* __restrict__ W_blk,          // [R, B], row-major, updated in-place
    const float* __restrict__ U_blk,    // [B, B], row-major upper triangular
    const float* __restrict__ row_scale,// [R]
    const uint8_t* __restrict__ row_nb, // [R], 2, 3, or 4
    int8_t* __restrict__ Q_out,         // [R, B]
    float* __restrict__ E_out,          // [R, B]
    int R,
    int B
) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R) return;

    const float rs = row_scale[r];
    const uint8_t nb = row_nb[r];
    float* w_row = W_blk + static_cast<size_t>(r) * B;
    int8_t* q_row = Q_out + static_cast<size_t>(r) * B;
    float* e_row = E_out + static_cast<size_t>(r) * B;

    const int n_lv = (nb == 2) ? 4 : ((nb == 3) ? 8 : 16);
    const int8_t* cb = (nb == 2) ? V5_CB2 : ((nb == 3) ? V5_CB3 : V5_CB4);

    for (int j = 0; j < B; ++j) {
        const float w = w_row[j];
        float best_d = 1e38f;
        int8_t best_q = 0;
        for (int c = 0; c < n_lv; ++c) {
            float diff = w - rs * static_cast<float>(cb[c]);
            float d2 = diff * diff;
            if (d2 < best_d) {
                best_d = d2;
                best_q = cb[c];
            }
        }
        q_row[j] = best_q;
        const float u_jj = U_blk[j * B + j];
        const float err = (w - rs * static_cast<float>(best_q)) / (u_jj > 1e-8f ? u_jj : 1e-8f);
        e_row[j] = err;
        const float* u_row = U_blk + j * B;
        for (int k = j + 1; k < B; ++k) {
            w_row[k] -= err * u_row[k];
        }
    }
}

extern "C" int hi2v5_gptq_block(
    float* W_blk,
    const float* U_blk,
    const float* row_scale,
    const uint8_t* row_nb,
    int8_t* Q_out,
    float* E_out,
    int R,
    int B,
    hipStream_t stream
) {
    if (R <= 0 || B <= 0) return 0;
    dim3 grid(static_cast<unsigned>((R + 255) / 256), 1, 1);
    dim3 block(256, 1, 1);
    hipLaunchKernelGGL(
        hi2v5_gptq_block_kernel, grid, block, 0, stream,
        W_blk, U_blk, row_scale, row_nb, Q_out, E_out, R, B
    );
    return static_cast<int>(hipGetLastError());
}
