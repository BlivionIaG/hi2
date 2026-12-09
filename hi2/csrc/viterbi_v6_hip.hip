// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hi2 project
// RDNA2 (gfx1030) u24 True Top-128 LDS Bitonic-Sort 2-pass tail-biting Viterbi encoder.
// Uses unsigned 24-bit multiply (__umul24 -> v_mul_u32_u24), 0 global temp_edges, 0 spills.

#include <stdint.h>

#ifdef __HIP_PLATFORM_AMD__
#include <hip/hip_runtime.h>
#define HI2_GET_LAST_ERROR() static_cast<int>(hipGetLastError())
#define HI2_LAUNCH_KERNEL(kern, grid, block, smem, stream, ...) \
    hipLaunchKernelGGL(kern, grid, block, smem, stream, __VA_ARGS__)
using hi2_stream_t = hipStream_t;
#else
#include <cuda_runtime.h>
#define HI2_GET_LAST_ERROR() static_cast<int>(cudaGetLastError())
#define HI2_LAUNCH_KERNEL(kern, grid, block, smem, stream, ...) \
    kern<<<grid, block, smem, stream>>>(__VA_ARGS__)
using hi2_stream_t = cudaStream_t;
#endif

#ifdef TORCH_EXTENSION_NAME
#include <torch/extension.h>
#ifdef __HIP_PLATFORM_AMD__
#include <c10/hip/HIPStream.h>
#define HI2_CURRENT_STREAM() c10::hip::getCurrentHIPStream().stream()
#else
#include <c10/cuda/CUDAStream.h>
#define HI2_CURRENT_STREAM() c10::cuda::getCurrentCUDAStream().stream()
#endif
#endif

namespace {

__device__ __constant__ uint32_t U24_K0[4] = {
    0x9C08B7u, 0x21C301u, 0xBE79B1u, 0x93FDEDu
};

__device__ __constant__ uint32_t U24_K1[4] = {
    0xA3BAE7u, 0x541CA5u, 0x64AA37u, 0xB0A0D3u
};

__device__ __constant__ int32_t CB3_A[8] = {-38, -20, -10, -3, 3, 10, 20, 38};
__device__ __constant__ int32_t CB3_B[8] = {-21, -11, -5, -1, 1, 5, 11, 21};

__device__ __constant__ int32_t CB4_A[16] = {
    -54, -40, -30, -23, -17, -12, -7, -2, 2, 7, 12, 17, 23, 30, 40, 54
};
__device__ __constant__ int32_t CB4_B[16] = {
    -26, -18, -14, -10, -7, -5, -3, -1, 1, 3, 5, 7, 10, 14, 18, 26
};

template <int CODE_ID>
struct CodecTrait;

// Modes 0..10 (verified in studies/hi2_v6_spec/hi2v6_viterbi_hip.hip)
template <> struct CodecTrait<0> {
    static constexpr int KS_C = 12; static constexpr int FINE_BITS = 0; static constexpr int IH4_MODE = 0; static constexpr int DELTA = 0; static constexpr int CB_PCT = 100; static constexpr int TOTAL_WORDS = 24;
};
template <> struct CodecTrait<1> {
    static constexpr int KS_C = 8; static constexpr int FINE_BITS = 0; static constexpr int IH4_MODE = 0; static constexpr int DELTA = 0; static constexpr int CB_PCT = 100; static constexpr int TOTAL_WORDS = 16;
};
template <> struct CodecTrait<2> {
    static constexpr int KS_C = 10; static constexpr int FINE_BITS = 0; static constexpr int IH4_MODE = 0; static constexpr int DELTA = 0; static constexpr int CB_PCT = 100; static constexpr int TOTAL_WORDS = 20;
};
template <> struct CodecTrait<3> {
    static constexpr int KS_C = 8; static constexpr int FINE_BITS = 1; static constexpr int IH4_MODE = 0; static constexpr int DELTA = 6; static constexpr int CB_PCT = 100; static constexpr int TOTAL_WORDS = 24;
};
template <> struct CodecTrait<4> {
    static constexpr int KS_C = 6; static constexpr int FINE_BITS = 2; static constexpr int IH4_MODE = 1; static constexpr int DELTA = 4; static constexpr int CB_PCT = 100; static constexpr int TOTAL_WORDS = 28;
};
template <> struct CodecTrait<5> {
    static constexpr int KS_C = 8; static constexpr int FINE_BITS = 2; static constexpr int IH4_MODE = 2; static constexpr int DELTA = 4; static constexpr int CB_PCT = 100; static constexpr int TOTAL_WORDS = 32;
};
template <> struct CodecTrait<6> {
    static constexpr int KS_C = 6; static constexpr int FINE_BITS = 1; static constexpr int IH4_MODE = 0; static constexpr int DELTA = 4; static constexpr int CB_PCT = 100; static constexpr int TOTAL_WORDS = 20;
};
template <> struct CodecTrait<7> {
    static constexpr int KS_C = 8; static constexpr int FINE_BITS = 1; static constexpr int IH4_MODE = 0; static constexpr int DELTA = 3; static constexpr int CB_PCT = 100; static constexpr int TOTAL_WORDS = 24;
};
template <> struct CodecTrait<8> {
    static constexpr int KS_C = 6; static constexpr int FINE_BITS = 1; static constexpr int IH4_MODE = 0; static constexpr int DELTA = 6; static constexpr int CB_PCT = 100; static constexpr int TOTAL_WORDS = 20;
};
template <> struct CodecTrait<9> {
    static constexpr int KS_C = 8; static constexpr int FINE_BITS = 0; static constexpr int IH4_MODE = 3; static constexpr int DELTA = 0; static constexpr int CB_PCT = 100; static constexpr int TOTAL_WORDS = 16;
};
template <> struct CodecTrait<10> {
    static constexpr int KS_C = 8; static constexpr int FINE_BITS = 1; static constexpr int IH4_MODE = 3; static constexpr int DELTA = 20; static constexpr int CB_PCT = 100; static constexpr int TOTAL_WORDS = 24;
};
// Modes 11..21 covering 1.5..4.25 bpw matrix
template <> struct CodecTrait<11> { // u24_tri_k1p5
    static constexpr int KS_C = 6; static constexpr int FINE_BITS = 0; static constexpr int IH4_MODE = 0; static constexpr int DELTA = 0; static constexpr int CB_PCT = 100; static constexpr int TOTAL_WORDS = 12;
};
template <> struct CodecTrait<12> { // u24_tri_f1_k2p75_d4
    static constexpr int KS_C = 7; static constexpr int FINE_BITS = 1; static constexpr int IH4_MODE = 0; static constexpr int DELTA = 4; static constexpr int CB_PCT = 100; static constexpr int TOTAL_WORDS = 22;
};
template <> struct CodecTrait<13> { // u24_tri_f2_k4_d2
    static constexpr int KS_C = 8; static constexpr int FINE_BITS = 2; static constexpr int IH4_MODE = 0; static constexpr int DELTA = 2; static constexpr int CB_PCT = 100; static constexpr int TOTAL_WORDS = 32;
};
template <> struct CodecTrait<14> { // u24_tri_f2_k4p25_d2
    static constexpr int KS_C = 9; static constexpr int FINE_BITS = 2; static constexpr int IH4_MODE = 0; static constexpr int DELTA = 2; static constexpr int CB_PCT = 100; static constexpr int TOTAL_WORDS = 34;
};
template <> struct CodecTrait<15> { // u24_ih4s_k3p5_d3
    static constexpr int KS_C = 6; static constexpr int FINE_BITS = 2; static constexpr int IH4_MODE = 1; static constexpr int DELTA = 3; static constexpr int CB_PCT = 100; static constexpr int TOTAL_WORDS = 28;
};
template <> struct CodecTrait<16> { // u24_p3sum_k2p75
    static constexpr int KS_C = 7; static constexpr int FINE_BITS = 1; static constexpr int IH4_MODE = 3; static constexpr int DELTA = 16; static constexpr int CB_PCT = 100; static constexpr int TOTAL_WORDS = 22;
};
template <> struct CodecTrait<17> { // u24_p3sum_k3p25
    static constexpr int KS_C = 9; static constexpr int FINE_BITS = 1; static constexpr int IH4_MODE = 3; static constexpr int DELTA = 16; static constexpr int CB_PCT = 100; static constexpr int TOTAL_WORDS = 26;
};
template <> struct CodecTrait<18> { // u24_p3sum_k3p75
    static constexpr int KS_C = 7; static constexpr int FINE_BITS = 2; static constexpr int IH4_MODE = 3; static constexpr int DELTA = 10; static constexpr int CB_PCT = 100; static constexpr int TOTAL_WORDS = 30;
};
template <> struct CodecTrait<19> { // u24_p4sum_k3
    static constexpr int KS_C = 8; static constexpr int FINE_BITS = 1; static constexpr int IH4_MODE = 4; static constexpr int DELTA = 20; static constexpr int CB_PCT = 100; static constexpr int TOTAL_WORDS = 24;
};
template <> struct CodecTrait<20> { // u24_p4sum_k3p25
    static constexpr int KS_C = 9; static constexpr int FINE_BITS = 1; static constexpr int IH4_MODE = 4; static constexpr int DELTA = 16; static constexpr int CB_PCT = 100; static constexpr int TOTAL_WORDS = 26;
};
template <> struct CodecTrait<21> { // u24_p4sum_k4p25
    static constexpr int KS_C = 9; static constexpr int FINE_BITS = 2; static constexpr int IH4_MODE = 4; static constexpr int DELTA = 10; static constexpr int CB_PCT = 100; static constexpr int TOTAL_WORDS = 34;
};
// Modes 22..29 covering empirically verified 5.0..7.0 bpw p3sum/p4sum codecs
template <> struct CodecTrait<22> { // u24_p3sum_f3
    static constexpr int KS_C = 8; static constexpr int FINE_BITS = 3; static constexpr int IH4_MODE = 3; static constexpr int DELTA = 6; static constexpr int CB_PCT = 100; static constexpr int TOTAL_WORDS = 40;
};
template <> struct CodecTrait<23> { // u24_p4sum_f3
    static constexpr int KS_C = 8; static constexpr int FINE_BITS = 3; static constexpr int IH4_MODE = 4; static constexpr int DELTA = 8; static constexpr int CB_PCT = 100; static constexpr int TOTAL_WORDS = 40;
};
template <> struct CodecTrait<24> { // u24_p3sum_f3_k5p25
    static constexpr int KS_C = 9; static constexpr int FINE_BITS = 3; static constexpr int IH4_MODE = 3; static constexpr int DELTA = 6; static constexpr int CB_PCT = 125; static constexpr int TOTAL_WORDS = 42;
};
template <> struct CodecTrait<25> { // u24_p4sum_f3_k5p25
    static constexpr int KS_C = 9; static constexpr int FINE_BITS = 3; static constexpr int IH4_MODE = 4; static constexpr int DELTA = 8; static constexpr int CB_PCT = 100; static constexpr int TOTAL_WORDS = 42;
};
template <> struct CodecTrait<26> { // u24_p3sum_f4
    static constexpr int KS_C = 8; static constexpr int FINE_BITS = 4; static constexpr int IH4_MODE = 3; static constexpr int DELTA = 3; static constexpr int CB_PCT = 100; static constexpr int TOTAL_WORDS = 48;
};
template <> struct CodecTrait<27> { // u24_p4sum_f4
    static constexpr int KS_C = 8; static constexpr int FINE_BITS = 4; static constexpr int IH4_MODE = 4; static constexpr int DELTA = 4; static constexpr int CB_PCT = 100; static constexpr int TOTAL_WORDS = 48;
};
template <> struct CodecTrait<28> { // u24_p3sum_f5
    static constexpr int KS_C = 8; static constexpr int FINE_BITS = 5; static constexpr int IH4_MODE = 3; static constexpr int DELTA = 2; static constexpr int CB_PCT = 150; static constexpr int TOTAL_WORDS = 56;
};
template <> struct CodecTrait<29> { // u24_p4sum_f5
    static constexpr int KS_C = 8; static constexpr int FINE_BITS = 5; static constexpr int IH4_MODE = 4; static constexpr int DELTA = 2; static constexpr int CB_PCT = 100; static constexpr int TOTAL_WORDS = 56;
};

template <int CB_PCT>
__device__ __forceinline__ int scale_cb(int32_t v) {
    if constexpr (CB_PCT == 100) {
        return static_cast<int>(v);
    } else if constexpr (CB_PCT == 125) {
        int s = __float2int_rn(static_cast<float>(v) * 1.25f);
        return s < -127 ? -127 : (s > 127 ? 127 : s);
    } else {
        int s = __float2int_rn(static_cast<float>(v) * 1.50f);
        return s < -127 ? -127 : (s > 127 ? 127 : s);
    }
}

template <int FINE_BITS, int DELTA>
__device__ __forceinline__ float add_fine_and_err(
    int c, float yv, int lane, uint32_t& fw, int8_t* out_q
) {
    if constexpr (FINE_BITS == 0) {
        int tot = c < -127 ? -127 : (c > 127 ? 127 : c);
        if (out_q) out_q[lane] = static_cast<int8_t>(tot);
        float d = static_cast<float>(tot) - yv;
        return d * d;
    } else if constexpr (FINE_BITS <= 2) {
        constexpr int SYM = (1 << FINE_BITS) - 1;
        constexpr float INV_STEP = 1.0f / static_cast<float>(2 * DELTA);
        int f = __float2int_rn((yv - static_cast<float>(c - DELTA * SYM)) * INV_STEP);
        f = f < 0 ? 0 : (f > SYM ? SYM : f);
        int tot = c + DELTA * (2 * f - SYM);
        tot = tot < -127 ? -127 : (tot > 127 ? 127 : tot);
        fw |= (static_cast<uint32_t>(f) << (8 * lane));
        if (out_q) out_q[lane] = static_cast<int8_t>(tot);
        float d = static_cast<float>(tot) - yv;
        return d * d;
    } else {
        constexpr int FMAX = (1 << FINE_BITS) - 1;
        constexpr int BIAS = 1 << (FINE_BITS - 1);
        constexpr float INV_DELTA = 1.0f / static_cast<float>(DELTA);
        int f = __float2int_rn((yv - static_cast<float>(c)) * INV_DELTA) + BIAS;
        f = f < 0 ? 0 : (f > FMAX ? FMAX : f);
        int tot = c + DELTA * (f - BIAS);
        tot = tot < -127 ? -127 : (tot > 127 ? 127 : tot);
        fw |= (static_cast<uint32_t>(f) << (8 * lane));
        if (out_q) out_q[lane] = static_cast<int8_t>(tot);
        float d = static_cast<float>(tot) - yv;
        return d * d;
    }
}

template <int IH4_MODE, int FINE_BITS, int DELTA, int CB_PCT>
__device__ __forceinline__ float eval_step_cost(
    uint32_t win,
    uint32_t k0,
    uint32_t k1,
    const float* __restrict__ y,
    uint32_t& out_fw,
    int8_t* out_q
) {
    uint32_t a = __umul24(win, k0);
    float err = 0.0f;
    uint32_t fw = 0u;

    if constexpr (IH4_MODE == 0) {
        uint32_t hi = (a >> 4) & 0x0F0F0F0Fu;
        uint32_t lo = a & 0x0F0F0F0Fu;
        uint32_t q_s = ((hi | 0x80808080u) - lo) ^ 0x80808080u;
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            int c = static_cast<int>(static_cast<int8_t>((q_s >> (8 * v)) & 0xFFu));
            err += add_fine_and_err<FINE_BITS, DELTA>(c, y[v], v, fw, out_q);
        }
    } else if constexpr (IH4_MODE == 1) {
        uint32_t b = __umul24(win, k1);
        uint32_t pos = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
        uint32_t neg = (b & 0x0F0F0F0Fu) + ((b >> 4) & 0x0F0F0F0Fu);
        uint32_t q_s = ((pos | 0x80808080u) - neg) ^ 0x80808080u;
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            int c = static_cast<int>(static_cast<int8_t>((q_s >> (8 * v)) & 0xFFu));
            err += add_fine_and_err<FINE_BITS, DELTA>(c, y[v], v, fw, out_q);
        }
    } else if constexpr (IH4_MODE == 2) {
        uint32_t cw = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            int c = static_cast<int>((cw >> (8 * v)) & 0xFFu);
            float yb = y[v] + 21.0f;
            int f = __float2int_rn((yb - static_cast<float>(c)) * 0.25f);
            f = f < 0 ? 0 : (f > 3 ? 3 : f);
            int tot = c + 4 * f - 21;
            tot = tot < -127 ? -127 : (tot > 127 ? 127 : tot);
            float d = static_cast<float>(tot) - y[v];
            err += d * d;
            fw |= (static_cast<uint32_t>(f) << (8 * v));
            if (out_q) out_q[v] = static_cast<int8_t>(tot);
        }
    } else if constexpr (IH4_MODE == 3) {
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            uint32_t bk = (a >> (8 * v)) & 0xFFu;
            int c = scale_cb<CB_PCT>(CB3_A[(bk >> 5) & 7u]) + scale_cb<CB_PCT>(CB3_B[(bk >> 1) & 7u]);
            err += add_fine_and_err<FINE_BITS, DELTA>(c, y[v], v, fw, out_q);
        }
    } else {
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            uint32_t bk = (a >> (8 * v)) & 0xFFu;
            int c = scale_cb<CB_PCT>(CB4_A[(bk >> 4) & 15u]) + scale_cb<CB_PCT>(CB4_B[bk & 15u]);
            err += add_fine_and_err<FINE_BITS, DELTA>(c, y[v], v, fw, out_q);
        }
    }

    out_fw = fw;
    return err;
}

__device__ __forceinline__ uint32_t pack_meta(uint32_t prev, uint32_t branch) {
    return (prev & 0x7Fu) | ((branch & 0xFFFu) << 7);
}

__device__ __forceinline__ void dedup_and_sort_top128(
    int tid,
    float* s_cost,
    uint32_t* s_state,
    uint32_t* s_meta,
    uint64_t* s_key
) {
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
    const float* __restrict__ target_tiles,
    int8_t* __restrict__ out_q_i8,
    uint32_t* __restrict__ out_words,
    int n_tiles
) {
    using Trait = CodecTrait<CODE_ID>;
    constexpr int KS_C = Trait::KS_C;
    constexpr int FINE_BITS = Trait::FINE_BITS;
    constexpr int IH4_MODE = Trait::IH4_MODE;
    constexpr int DELTA = Trait::DELTA;
    constexpr int CB_PCT = Trait::CB_PCT;
    constexpr int TOTAL_WORDS = Trait::TOTAL_WORDS;
    constexpr int M_BITS = 24 - KS_C;
    constexpr uint32_t STATE_MASK = (1u << M_BITS) - 1u;
    constexpr int N_CLOSE = (M_BITS + KS_C - 1) / KS_C;
    constexpr int TOTAL_C_BITS = 64 * KS_C;
    constexpr int WC = (TOTAL_C_BITS + 31) / 32;
    constexpr uint32_t N_BRANCHES = 1u << KS_C;

    const int tile = blockIdx.x;
    if (tile >= n_tiles) return;
    const int tid = threadIdx.x;

    __shared__ float s_target[64][4];
    __shared__ float s_cur_cost[128];
    __shared__ uint32_t s_cur_state[128];
    __shared__ float s_cand_cost[512];
    __shared__ uint32_t s_cand_state[512];
    __shared__ uint32_t s_cand_meta[512];
    __shared__ uint64_t s_cand_key[512];

    __shared__ uint8_t s_prev[64][128];
    __shared__ uint16_t s_br[64][128];

    __shared__ uint32_t s_s0;
    __shared__ uint16_t s_win_branch[64];
    __shared__ uint32_t s_win_fw[64];

    s_target[tid >> 2][tid & 3] = target_tiles[tile * 256 + tid];
    __syncthreads();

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
                #pragma unroll
                for (int j = 0; j < KS_C; ++j) {
                    int pos = t * KS_C + j;
                    if (pos >= TOTAL_C_BITS - M_BITS) {
                        int s0_bit = TOTAL_C_BITS - 1 - pos;
                        uint32_t b_bit = 1u << (KS_C - 1 - j);
                        req_mask |= b_bit;
                        req_val |= ((start_state >> s0_bit) & 1u) * b_bit;
                    }
                }
            }

            const uint32_t k0 = U24_K0[t & 3];
            const uint32_t k1 = U24_K1[t & 3];
            const float y[4] = {
                s_target[t][0], s_target[t][1], s_target[t][2], s_target[t][3]
            };

            float c0 = 1e30f, c1 = 1e30f;
            uint32_t st0 = 0xFFFFFFFFu, st1 = 0xFFFFFFFFu;
            uint32_t m0 = 0u, m1 = 0u;
            uint32_t dummy_fw = 0u;

            if (t == 0) {
                const uint32_t ps = start_state;
                if constexpr (KS_C <= 8) {
                    uint32_t b = static_cast<uint32_t>(tid);
                    if (b < N_BRANCHES && ((b & req_mask) == req_val)) {
                        uint32_t win = ((ps << KS_C) | b) & 0xFFFFFFu;
                        c0 = eval_step_cost<IH4_MODE, FINE_BITS, DELTA, CB_PCT>(
                            win, k0, k1, y, dummy_fw, nullptr);
                        st0 = win & STATE_MASK;
                        m0 = pack_meta(0u, b);
                    }
                } else {
                    constexpr uint32_t REPS = N_BRANCHES >> 8;
                    for (uint32_t k = 0u; k < REPS; ++k) {
                        uint32_t b = (k << 8) | static_cast<uint32_t>(tid);
                        if ((b & req_mask) != req_val) continue;
                        uint32_t win = ((ps << KS_C) | b) & 0xFFFFFFu;
                        float tot = eval_step_cost<IH4_MODE, FINE_BITS, DELTA, CB_PCT>(
                            win, k0, k1, y, dummy_fw, nullptr);
                        uint32_t nst = win & STATE_MASK;
                        uint32_t meta = pack_meta(0u, b);
                        if (tot < c0) {
                            c1 = c0; st1 = st0; m1 = m0;
                            c0 = tot; st0 = nst; m0 = meta;
                        } else if (tot < c1) {
                            c1 = tot; st1 = nst; m1 = meta;
                        }
                    }
                }
            } else {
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
                        float tot = pc + eval_step_cost<IH4_MODE, FINE_BITS, DELTA, CB_PCT>(
                            win, k0, k1, y, dummy_fw, nullptr);
                        uint32_t nst = win & STATE_MASK;
                        uint32_t meta = pack_meta(prev, b);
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
                    s_prev[t][tid] = static_cast<uint8_t>(meta & 0x7Fu);
                    s_br[t][tid] = static_cast<uint16_t>((meta >> 7) & 0xFFFu);
                }
            }
            __syncthreads();
        }

        if (pass == 0) {
            if (tid == 0) s_s0 = s_cur_state[0] & STATE_MASK;
            __syncthreads();
        } else {
            if (tid == 0) {
                uint32_t cur_idx = 0u;
                for (int t = 63; t >= 0; --t) {
                    s_win_branch[t] = s_br[t][cur_idx];
                    cur_idx = s_prev[t][cur_idx];
                }
            }
            __syncthreads();

            if (tid < 64) {
                uint32_t win = 0u;
                #pragma unroll
                for (int k = 3; k >= 0; --k) {
                    int st = (tid - k) & 63;
                    win = (win << KS_C) | static_cast<uint32_t>(s_win_branch[st]);
                }
                win &= 0xFFFFFFu;

                uint32_t fw = 0u;
                int8_t q_vals[4];
                (void)eval_step_cost<IH4_MODE, FINE_BITS, DELTA, CB_PCT>(
                    win, U24_K0[tid & 3], U24_K1[tid & 3], s_target[tid], fw, q_vals);
                s_win_fw[tid] = fw;

                size_t q_base = static_cast<size_t>(tile) * 256 + static_cast<size_t>(tid) * 4;
                #pragma unroll
                for (int v = 0; v < 4; ++v) out_q_i8[q_base + v] = q_vals[v];
            }
            __syncthreads();

            if (out_words != nullptr) {
                size_t w_base = static_cast<size_t>(tile) * TOTAL_WORDS;

                if (tid < WC) {
                    int bit_start = tid * 32;
                    int bit_end = bit_start + 32;
                    if (bit_end > TOTAL_C_BITS) bit_end = TOTAL_C_BITS;
                    uint32_t cw = 0u;
                    int t_first = bit_start / KS_C;
                    int t_last = (bit_end - 1) / KS_C;
                    for (int ts = t_first; ts <= t_last; ++ts) {
                        uint32_t br = static_cast<uint32_t>(s_win_branch[ts]);
                        int s_lo = ts * KS_C;
                        int s_hi = s_lo + KS_C;
                        int ov_lo = (s_lo > bit_start) ? s_lo : bit_start;
                        int ov_hi = (s_hi < bit_end) ? s_hi : bit_end;
                        for (int p = ov_lo; p < ov_hi; ++p) {
                            uint32_t b = (br >> (s_hi - 1 - p)) & 1u;
                            cw |= (b << (bit_start + 31 - p));
                        }
                    }
                    out_words[w_base + tid] = cw;
                }

                if constexpr (FINE_BITS == 1) {
                    if (tid < 8) {
                        uint32_t fw_out = 0u;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) fw_out |= (s_win_fw[tid * 8 + k] << k);
                        out_words[w_base + WC + tid] = fw_out;
                    }
                } else if constexpr (FINE_BITS == 2) {
                    if (tid < 16) {
                        uint32_t fw_out = 0u;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) fw_out |= (s_win_fw[tid * 4 + k] << (2 * k));
                        out_words[w_base + WC + tid] = fw_out;
                    }
                } else if constexpr (FINE_BITS == 3) {
                    if (tid < 8) {
                        uint32_t w0 = 0u, w1 = 0u, w2 = 0u;
                        for (int k = 0; k < 8; ++k) {
                            uint32_t fw = s_win_fw[tid * 8 + k];
                            int bit_off = k * 3;
                            int ib = bit_off >> 3;
                            int sb = bit_off & 7;
                            #pragma unroll
                            for (int v = 0; v < 4; ++v) {
                                uint32_t f = (fw >> (8 * v)) & 7u;
                                uint32_t lo = ((f << sb) & 0xFFu) << (8 * v);
                                if (ib == 0) w0 |= lo;
                                else if (ib == 1) w1 |= lo;
                                else w2 |= lo;
                                if (sb > 5) {
                                    uint32_t hi = (f >> (8 - sb)) << (8 * v);
                                    if (ib == 0) w1 |= hi;
                                    else w2 |= hi;
                                }
                            }
                        }
                        out_words[w_base + WC + 3 * tid + 0] = w0;
                        out_words[w_base + WC + 3 * tid + 1] = w1;
                        out_words[w_base + WC + 3 * tid + 2] = w2;
                    }
                } else if constexpr (FINE_BITS == 4) {
                    if (tid < 32) {
                        uint32_t w = s_win_fw[2 * tid] | (s_win_fw[2 * tid + 1] << 4);
                        out_words[w_base + WC + tid] = w;
                    }
                } else if constexpr (FINE_BITS == 5) {
                    if (tid < 8) {
                        uint32_t w[5] = {0u, 0u, 0u, 0u, 0u};
                        for (int k = 0; k < 8; ++k) {
                            uint32_t fw = s_win_fw[tid * 8 + k];
                            int bit_off = k * 5;
                            int ib = bit_off >> 3;
                            int sb = bit_off & 7;
                            #pragma unroll
                            for (int v = 0; v < 4; ++v) {
                                uint32_t f = (fw >> (8 * v)) & 0x1Fu;
                                w[ib] |= ((f << sb) & 0xFFu) << (8 * v);
                                if (sb > 3) {
                                    w[ib + 1] |= (f >> (8 - sb)) << (8 * v);
                                }
                            }
                        }
                        #pragma unroll
                        for (int j = 0; j < 5; ++j) out_words[w_base + WC + 5 * tid + j] = w[j];
                    }
                }
            }
        }
    }
}

template <int CODE_ID>
__global__ __launch_bounds__(64) void hi2v6_decode_p3_idx6_kernel(
    const uint32_t* __restrict__ in_words,
    uint8_t* __restrict__ out_idx6,
    int8_t* __restrict__ out_f_signed,
    int n_tiles
) {
    using Trait = CodecTrait<CODE_ID>;
    constexpr int KS_C = Trait::KS_C;
    constexpr int FINE_BITS = Trait::FINE_BITS;
    constexpr int TOTAL_WORDS = Trait::TOTAL_WORDS;
    constexpr int WC = (64 * KS_C + 31) / 32;
    constexpr int BC = 64 * KS_C;
    constexpr int SYM = (FINE_BITS > 0) ? ((1 << FINE_BITS) - 1) : 0;
    constexpr int BIAS_ASYM = (FINE_BITS >= 3) ? (1 << (FINE_BITS - 1)) : 0;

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
    uint32_t fw = 0u;
    if constexpr (FINE_BITS > 0) {
        int bit_pos = t * FINE_BITS;
        int wi = bit_pos >> 3;
        int sb = bit_pos & 7;
        int lo_b = (8 - sb < FINE_BITS) ? (8 - sb) : FINE_BITS;
        uint32_t lo_m = ((1u << lo_b) - 1u) * 0x01010101u;
        fw = (tw[WC + wi] >> sb) & lo_m;
        if (lo_b < FINE_BITS) {
            uint32_t hi_m = (((1u << (FINE_BITS - lo_b)) - 1u) << lo_b) * 0x01010101u;
            fw |= (tw[WC + wi + 1] << lo_b) & hi_m;
        }
    }
    size_t base_out = static_cast<size_t>(tile) * 256 + static_cast<size_t>(t) * 4;
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        uint32_t bk = (a >> (8 * v)) & 0xFFu;
        out_idx6[base_out + v] = static_cast<uint8_t>((((bk >> 5) & 7u) << 3) | ((bk >> 1) & 7u));
        if (out_f_signed != nullptr) {
            if constexpr (FINE_BITS >= 3) {
                int f = static_cast<int>((fw >> (8 * v)) & static_cast<uint32_t>(SYM));
                out_f_signed[base_out + v] = static_cast<int8_t>(f - BIAS_ASYM);
            } else if constexpr (FINE_BITS > 0) {
                int f = static_cast<int>((fw >> (8 * v)) & static_cast<uint32_t>(SYM));
                out_f_signed[base_out + v] = static_cast<int8_t>(2 * f - SYM);
            } else {
                out_f_signed[base_out + v] = static_cast<int8_t>(0);
            }
        }
    }
}

}  // namespace

#define LAUNCH_VITERBI_CASE(CID) \
    case CID: \
        HI2_LAUNCH_KERNEL(hi2v6_viterbi_encode_kernel<CID>, grid, block, 0, stream, target_tiles, out_q_i8, out_words, n_tiles); \
        break

extern "C" int hi2v6_viterbi_encode(
    int mode_id,
    const float* target_tiles,
    int8_t* out_q_i8,
    uint32_t* out_words,
    int n_tiles,
    hi2_stream_t stream
) {
    if (n_tiles <= 0) return 0;
    dim3 grid(static_cast<unsigned>(n_tiles), 1, 1);
    dim3 block(256, 1, 1);
    switch (mode_id) {
        LAUNCH_VITERBI_CASE(0);
        LAUNCH_VITERBI_CASE(1);
        LAUNCH_VITERBI_CASE(2);
        LAUNCH_VITERBI_CASE(3);
        LAUNCH_VITERBI_CASE(4);
        LAUNCH_VITERBI_CASE(5);
        LAUNCH_VITERBI_CASE(6);
        LAUNCH_VITERBI_CASE(7);
        LAUNCH_VITERBI_CASE(8);
        LAUNCH_VITERBI_CASE(9);
        LAUNCH_VITERBI_CASE(10);
        LAUNCH_VITERBI_CASE(11);
        LAUNCH_VITERBI_CASE(12);
        LAUNCH_VITERBI_CASE(13);
        LAUNCH_VITERBI_CASE(14);
        LAUNCH_VITERBI_CASE(15);
        LAUNCH_VITERBI_CASE(16);
        LAUNCH_VITERBI_CASE(17);
        LAUNCH_VITERBI_CASE(18);
        LAUNCH_VITERBI_CASE(19);
        LAUNCH_VITERBI_CASE(20);
        LAUNCH_VITERBI_CASE(21);
        LAUNCH_VITERBI_CASE(22);
        LAUNCH_VITERBI_CASE(23);
        LAUNCH_VITERBI_CASE(24);
        LAUNCH_VITERBI_CASE(25);
        LAUNCH_VITERBI_CASE(26);
        LAUNCH_VITERBI_CASE(27);
        LAUNCH_VITERBI_CASE(28);
        LAUNCH_VITERBI_CASE(29);
        default:
            return -1;
    }
    return HI2_GET_LAST_ERROR();
}

#define LAUNCH_IDX6_CASE(CID) \
    case CID: \
        HI2_LAUNCH_KERNEL(hi2v6_decode_p3_idx6_kernel<CID>, grid, block, 0, stream, in_words, out_idx6, out_f_signed, n_tiles); \
        break

extern "C" int hi2v6_decode_p3_idx6(
    int mode_id,
    const uint32_t* in_words,
    uint8_t* out_idx6,
    int8_t* out_f_signed,
    int n_tiles,
    hi2_stream_t stream
) {
    if (n_tiles <= 0) return 0;
    dim3 grid(static_cast<unsigned>(n_tiles), 1, 1);
    dim3 block(64, 1, 1);
    switch (mode_id) {
        LAUNCH_IDX6_CASE(9);
        LAUNCH_IDX6_CASE(10);
        LAUNCH_IDX6_CASE(16);
        LAUNCH_IDX6_CASE(17);
        LAUNCH_IDX6_CASE(18);
        LAUNCH_IDX6_CASE(22);
        LAUNCH_IDX6_CASE(24);
        LAUNCH_IDX6_CASE(26);
        LAUNCH_IDX6_CASE(28);
        default:
            return -1;
    }
    return HI2_GET_LAST_ERROR();
}

#ifdef TORCH_EXTENSION_NAME

static void viterbi_encode_v6(
    int64_t mode_id,
    torch::Tensor target_tiles,
    torch::Tensor out_q_i8,
    c10::optional<torch::Tensor> out_words
) {
    TORCH_CHECK(target_tiles.is_cuda(), "target_tiles must be CUDA/HIP");
    TORCH_CHECK(target_tiles.is_contiguous() && target_tiles.dtype() == torch::kFloat32);
    TORCH_CHECK(target_tiles.dim() == 2 && target_tiles.size(1) == 256);
    TORCH_CHECK(out_q_i8.is_contiguous() && out_q_i8.dtype() == torch::kInt8);
    uint32_t* wptr = nullptr;
    if (out_words.has_value()) {
        TORCH_CHECK(out_words->is_contiguous() && out_words->dtype() == torch::kInt32);
        wptr = reinterpret_cast<uint32_t*>(out_words->data_ptr<int32_t>());
    }
    int rc = hi2v6_viterbi_encode(
        static_cast<int>(mode_id),
        target_tiles.data_ptr<float>(),
        out_q_i8.data_ptr<int8_t>(),
        wptr,
        static_cast<int>(target_tiles.size(0)),
        HI2_CURRENT_STREAM()
    );
    TORCH_CHECK(rc == 0, "hi2v6_viterbi_encode failed with rc=", rc);
}

static void decode_p3_idx6_v6(
    int64_t mode_id,
    torch::Tensor in_words,
    torch::Tensor out_idx6,
    c10::optional<torch::Tensor> out_f_signed
) {
    TORCH_CHECK(in_words.is_cuda(), "in_words must be CUDA/HIP");
    TORCH_CHECK(in_words.is_contiguous() && in_words.dtype() == torch::kInt32);
    TORCH_CHECK(out_idx6.is_contiguous() && out_idx6.dtype() == torch::kUInt8);
    int8_t* fptr = nullptr;
    if (out_f_signed.has_value()) {
        TORCH_CHECK(out_f_signed->is_contiguous() && out_f_signed->dtype() == torch::kInt8);
        fptr = out_f_signed->data_ptr<int8_t>();
    }
    int rc = hi2v6_decode_p3_idx6(
        static_cast<int>(mode_id),
        reinterpret_cast<const uint32_t*>(in_words.data_ptr<int32_t>()),
        out_idx6.data_ptr<uint8_t>(),
        fptr,
        static_cast<int>(in_words.size(0)),
        HI2_CURRENT_STREAM()
    );
    TORCH_CHECK(rc == 0, "hi2v6_decode_p3_idx6 failed with rc=", rc);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("viterbi_encode_v6", &viterbi_encode_v6, "HI2 v6 u24 Viterbi tile encoder");
    m.def("decode_p3_idx6_v6", &decode_p3_idx6_v6, "HI2 v6 p3sum idx6 LUT extractor");
}

#endif
