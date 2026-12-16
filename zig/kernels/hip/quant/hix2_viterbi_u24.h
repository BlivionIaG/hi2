// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// HIX2-KIR: shared u24 top-128 tail-biting Viterbi trellis encoder templates
// for the KFD quantizer path (V620 / gfx1030, wave32).
//
// Step semantics and q/words packing match src/quantizer/hi2_v62.zig and the
// Metal kernels under kernels/metal/quant/:
//   src:   contiguous F32 [num_tiles * 256], one 16x16 tile per workgroup.
//   qout:  contiguous i8  [num_tiles * 256], clipped to [-127, 127].
//   words: contiguous u32 [num_tiles * NW].
//          words[0..WC) MSB-first coarse branch bits (64 * KS bits);
//          words[WC..NW) byte-lane LSB-first fine bits (8 * FB words).
//
// Families: FAM 0 = u24_tri, FAM 1 = u24_ih4s, FAM 3 = u24_p3sum,
// FAM 4 = u24_p4sum. Fine modes: FB 0, 1, 2, 3, 4 with per-weight delta
// (FB >= 3 use the asymmetric round + 2^(FB-1) mapping). This header depends
// only on the KIR ABI/arch headers and clang device builtins so it compiles
// offline with -nogpuinc -nogpulib via tools/quantizer/build_kfd_hsaco.sh.

#pragma once

#include <stdint.h>

#include "hix2_abi.h"
#include "hix2_arch_spec.h"

struct Hix2ViterbiU24Args {
    uint64_t src_va;
    uint64_t qout_va;
    uint64_t words_va;
    uint32_t num_tiles;
    uint32_t pad;
};
static_assert(sizeof(Hix2ViterbiU24Args) == 32, "Hix2ViterbiU24Args must be 32 bytes");

namespace hix2_kir {

static constexpr uint32_t kHix2ViterbiThreads = 256u;
/// KIR launch-bound occupancy floor matching kir_plan.LaunchBounds on gfx1030:
/// two 8-wave workgroups per CU (2 SIMDs) = 8 waves/SIMD.
static constexpr uint32_t kHix2ViterbiMinWavesPerSimd = 8u;
static constexpr uint32_t kHix2ViterbiBeam = 128u;
static constexpr uint32_t kHix2ViterbiCand = 512u;
static constexpr uint32_t kHix2ViterbiSteps = 64u;
static constexpr uint32_t kHix2ViterbiTileElems = 256u;

static_assert(HIX2_WAVE == 32u, "HIX2 Viterbi requires wave32");
static_assert(kTargetArch.wave_size == 32, "HIX2 Viterbi requires wave32 target");
static_assert(kHix2ViterbiThreads % static_cast<uint32_t>(kTargetArch.wave_size) == 0u,
              "HIX2 Viterbi block must be a whole number of waves");
static_assert(kHix2ViterbiThreads / static_cast<uint32_t>(kTargetArch.wave_size) == 8u,
              "HIX2 Viterbi uses 8 waves (256 threads) per tile");
static_assert(kHix2ViterbiMinWavesPerSimd <= static_cast<uint32_t>(kTargetArch.max_waves_per_simd),
              "HIX2 Viterbi launch-bound occupancy exceeds target");

// Static LDS footprint of one workgroup (bytes). Must fit the target budget.
static constexpr uint32_t kHix2ViterbiLdsBytes =
    kHix2ViterbiTileElems * 4u +              // s_y
    kHix2ViterbiCand * 8u +                   // s_key
    kHix2ViterbiCand * 4u +                   // s_meta
    kHix2ViterbiSteps * kHix2ViterbiBeam +    // s_prev (u8)
    kHix2ViterbiSteps * kHix2ViterbiBeam * 2u + // s_br (u16)
    kHix2ViterbiSteps * 2u +                  // s_win (u16)
    kHix2ViterbiSteps * 4u +                  // s_fw (u32)
    4u;                                       // s_s0
static_assert(kHix2ViterbiLdsBytes <= static_cast<uint32_t>(kTargetArch.lds_per_cu_bytes),
              "HIX2 Viterbi LDS exceeds target budget");

#if defined(__HIP_DEVICE_COMPILE__)
#define HIX2_VITERBI_GPTR(T) T __attribute__((address_space(1))) *
#define HIX2_VITERBI_GCPTR(T) const T __attribute__((address_space(1))) *
#else
#define HIX2_VITERBI_GPTR(T) T*
#define HIX2_VITERBI_GCPTR(T) const T*
#endif

__device__ __forceinline__ uint32_t kir_viterbi_u24_k0(uint32_t phase) {
    switch (phase & 3u) {
    case 0u: return 0x9C08B7u;
    case 1u: return 0x21C301u;
    case 2u: return 0xBE79B1u;
    default: return 0x93FDEDu;
    }
}

__device__ __forceinline__ uint32_t kir_viterbi_u24_k1(uint32_t phase) {
    switch (phase & 3u) {
    case 0u: return 0xA3BAE7u;
    case 1u: return 0x541CA5u;
    case 2u: return 0x64AA37u;
    default: return 0xB0A0D3u;
    }
}

// DEFAULT_CB3_A / DEFAULT_CB3_B (cb_pct = 100) packed little-endian by index.
__device__ __forceinline__ int32_t kir_viterbi_u24_cb3_a(uint32_t idx) {
    const uint64_t packed = 0x26140A03FDF6ECDAULL;
    const uint8_t byte = static_cast<uint8_t>(packed >> (8u * (idx & 7u)));
    return static_cast<int32_t>(static_cast<int8_t>(byte));
}

__device__ __forceinline__ int32_t kir_viterbi_u24_cb3_b(uint32_t idx) {
    const uint64_t packed = 0x150B0501FFFBF5EBULL;
    const uint8_t byte = static_cast<uint8_t>(packed >> (8u * (idx & 7u)));
    return static_cast<int32_t>(static_cast<int8_t>(byte));
}

// DEFAULT_CB4_A / DEFAULT_CB4_B packed little-endian by index.
__device__ __forceinline__ int32_t kir_viterbi_u24_cb4_a(uint32_t idx) {
    const uint64_t lo = 0xFEF9F4EFE9E2D8CAULL;
    const uint64_t hi = 0x36281E17110C0702ULL;
    const uint32_t i = idx & 15u;
    const uint64_t word = (i < 8u) ? lo : hi;
    const uint8_t byte = static_cast<uint8_t>(word >> (8u * (i & 7u)));
    return static_cast<int32_t>(static_cast<int8_t>(byte));
}

__device__ __forceinline__ int32_t kir_viterbi_u24_cb4_b(uint32_t idx) {
    const uint64_t lo = 0xFFFDFBF9F6F2EEE6ULL;
    const uint64_t hi = 0x1A120E0A07050301ULL;
    const uint32_t i = idx & 15u;
    const uint64_t word = (i < 8u) ? lo : hi;
    const uint8_t byte = static_cast<uint8_t>(word >> (8u * (i & 7u)));
    return static_cast<int32_t>(static_cast<int8_t>(byte));
}

__device__ __forceinline__ float kir_viterbi_u24_round_even_f32(float x) {
    const float lo = __builtin_floorf(x);
    const float frac = x - lo;
    if (frac == 0.5f) {
        if (__builtin_floorf(lo * 0.5f) == lo * 0.5f) return lo;
        return lo + 1.0f;
    }
    return __builtin_rintf(x);
}

__device__ __forceinline__ int32_t kir_viterbi_u24_clamp_i8(int32_t v) {
    return (v < -127) ? -127 : ((v > 127) ? 127 : v);
}

__device__ __forceinline__ uint64_t kir_viterbi_u24_key_make(uint32_t state, float cost) {
    return (static_cast<uint64_t>(state) << 32) |
        static_cast<uint64_t>(__builtin_bit_cast(uint32_t, cost));
}

__device__ __forceinline__ uint32_t kir_viterbi_u24_key_state(uint64_t key) {
    return static_cast<uint32_t>(key >> 32);
}

__device__ __forceinline__ float kir_viterbi_u24_key_cost(uint64_t key) {
    return __builtin_bit_cast(float, static_cast<uint32_t>(key));
}

__device__ __forceinline__ uint32_t kir_viterbi_u24_meta_pack(uint32_t prev, uint32_t branch) {
    return (prev & 0x7Fu) | ((branch & 0xFFFu) << 7);
}

__device__ __forceinline__ uint32_t kir_viterbi_u24_meta_prev(uint32_t meta) {
    return meta & 0x7Fu;
}

__device__ __forceinline__ uint32_t kir_viterbi_u24_meta_branch(uint32_t meta) {
    return (meta >> 7) & 0xFFFu;
}

template <uint32_t FAM, uint32_t LANE>
__device__ __forceinline__ int32_t kir_viterbi_u24_base(uint32_t a, uint32_t b) {
    constexpr uint32_t sh = 8u * LANE;
    if constexpr (FAM == 0u) {
        const uint32_t hi = (a >> 4) & 0x0F0F0F0Fu;
        const uint32_t lo = a & 0x0F0F0F0Fu;
        return static_cast<int32_t>((hi >> sh) & 0x0Fu) -
            static_cast<int32_t>((lo >> sh) & 0x0Fu);
    } else if constexpr (FAM == 1u) {
        const uint32_t pos = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
        const uint32_t neg = (b & 0x0F0F0F0Fu) + ((b >> 4) & 0x0F0F0F0Fu);
        return static_cast<int32_t>((pos >> sh) & 0xFFu) -
            static_cast<int32_t>((neg >> sh) & 0xFFu);
    } else if constexpr (FAM == 3u) {
        const uint32_t bk = (a >> sh) & 0xFFu;
        return kir_viterbi_u24_cb3_a((bk >> 5u) & 7u) +
            kir_viterbi_u24_cb3_b((bk >> 1u) & 7u);
    } else {
        static_assert(FAM == 4u, "unsupported HIX2 Viterbi u24 family");
        const uint32_t bk = (a >> sh) & 0xFFu;
        return kir_viterbi_u24_cb4_a((bk >> 4u) & 15u) +
            kir_viterbi_u24_cb4_b(bk & 15u);
    }
}

template <uint32_t FB, uint32_t DELTA, uint32_t LANE, bool EMIT>
__device__ __forceinline__ float kir_viterbi_u24_lane(
    int32_t c,
    float y,
    uint32_t& fw_out,
    int32_t& q_out) {
    int32_t tot;
    uint32_t f = 0u;
    if constexpr (FB == 0u) {
        tot = c;
    } else if constexpr (FB == 1u) {
        f = (y > static_cast<float>(c)) ? 1u : 0u;
        tot = c + static_cast<int32_t>(DELTA) * (2 * static_cast<int32_t>(f) - 1);
    } else if constexpr (FB == 2u) {
        const float delta_f = static_cast<float>(DELTA);
        const float arg = (y - static_cast<float>(c)) / (2.0f * delta_f) + 1.5f;
        float r = kir_viterbi_u24_round_even_f32(arg);
        r = (r < 0.0f) ? 0.0f : ((r > 3.0f) ? 3.0f : r);
        f = static_cast<uint32_t>(static_cast<int32_t>(r));
        tot = c + static_cast<int32_t>(DELTA) * (2 * static_cast<int32_t>(f) - 3);
    } else {
        static_assert(FB == 3u || FB == 4u, "unsupported HIX2 Viterbi u24 fine bits");
        constexpr int32_t fmax = (1 << FB) - 1;
        constexpr int32_t bias = 1 << (FB - 1);
        const float delta_f = static_cast<float>(DELTA);
        const float arg = (y - static_cast<float>(c)) / delta_f;
        float r = kir_viterbi_u24_round_even_f32(arg) + static_cast<float>(bias);
        r = (r < 0.0f) ? 0.0f : ((r > static_cast<float>(fmax)) ? static_cast<float>(fmax) : r);
        f = static_cast<uint32_t>(static_cast<int32_t>(r));
        tot = c + static_cast<int32_t>(DELTA) * (static_cast<int32_t>(f) - bias);
    }
    tot = kir_viterbi_u24_clamp_i8(tot);
    if constexpr (EMIT) {
        fw_out |= f << (8u * LANE);
        q_out = tot;
    }
    const float d = static_cast<float>(tot) - y;
    return d * d;
}

template <uint32_t FAM, uint32_t FB, uint32_t DELTA, bool EMIT>
__device__ __forceinline__ float kir_viterbi_u24_eval(
    uint32_t win,
    uint32_t k0,
    uint32_t k1,
    float y0,
    float y1,
    float y2,
    float y3,
    int32_t& q0,
    int32_t& q1,
    int32_t& q2,
    int32_t& q3,
    uint32_t& fw_out) {
    const uint32_t x = win & 0xFFFFFFu;
    const uint32_t a = x * k0;
    uint32_t b = 0u;
    if constexpr (FAM == 1u) {
        b = x * k1;
    }
    const int32_t base0 = kir_viterbi_u24_base<FAM, 0u>(a, b);
    const int32_t base1 = kir_viterbi_u24_base<FAM, 1u>(a, b);
    const int32_t base2 = kir_viterbi_u24_base<FAM, 2u>(a, b);
    const int32_t base3 = kir_viterbi_u24_base<FAM, 3u>(a, b);
    uint32_t fw = 0u;
    float err = 0.0f;
    err += kir_viterbi_u24_lane<FB, DELTA, 0u, EMIT>(base0, y0, fw, q0);
    err += kir_viterbi_u24_lane<FB, DELTA, 1u, EMIT>(base1, y1, fw, q1);
    err += kir_viterbi_u24_lane<FB, DELTA, 2u, EMIT>(base2, y2, fw, q2);
    err += kir_viterbi_u24_lane<FB, DELTA, 3u, EMIT>(base3, y3, fw, q3);
    if constexpr (EMIT) {
        fw_out = fw;
    }
    return err;
}

template <uint32_t FAM, uint32_t FB, uint32_t DELTA>
__device__ __forceinline__ float kir_viterbi_u24_eval_cost(
    uint32_t win,
    uint32_t k0,
    uint32_t k1,
    float y0,
    float y1,
    float y2,
    float y3) {
    int32_t q0, q1, q2, q3;
    uint32_t fw = 0u;
    return kir_viterbi_u24_eval<FAM, FB, DELTA, false>(
        win, k0, k1, y0, y1, y2, y3, q0, q1, q2, q3, fw);
}

__device__ __forceinline__ void kir_viterbi_u24_bitonic(
    uint64_t* key,
    uint32_t* meta,
    uint32_t tid) {
    for (uint32_t k = 2u; k <= kHix2ViterbiCand; k <<= 1u) {
        for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
#pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint32_t idx = tid + h * kHix2ViterbiThreads;
                const uint32_t i = idx ^ j;
                if (i > idx) {
                    const bool up = ((idx & k) == 0u);
                    const bool gt = key[idx] > key[i];
                    if (gt == up) {
                        const uint64_t tk = key[idx];
                        key[idx] = key[i];
                        key[i] = tk;
                        const uint32_t tm = meta[idx];
                        meta[idx] = meta[i];
                        meta[i] = tm;
                    }
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ void kir_viterbi_u24_bitonic_cost(
    uint64_t* key,
    uint32_t* meta,
    uint32_t tid) {
    for (uint32_t k = 2u; k <= kHix2ViterbiCand; k <<= 1u) {
        for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
#pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint32_t idx = tid + h * kHix2ViterbiThreads;
                const uint32_t i = idx ^ j;
                if (i > idx) {
                    const bool up = ((idx & k) == 0u);
                    const bool gt = kir_viterbi_u24_key_cost(key[idx]) >
                        kir_viterbi_u24_key_cost(key[i]);
                    if (gt == up) {
                        const uint64_t tk = key[idx];
                        key[idx] = key[i];
                        key[i] = tk;
                        const uint32_t tm = meta[idx];
                        meta[idx] = meta[i];
                        meta[i] = tm;
                    }
                }
            }
            __syncthreads();
        }
    }
}

template <uint32_t KS, uint32_t NW, uint32_t FAM, uint32_t FB, uint32_t DELTA>
struct KirViterbiU24Spec {
    static constexpr uint32_t kStride = KS;
    static constexpr uint32_t kNw = NW;
    static constexpr uint32_t kFam = FAM;
    static constexpr uint32_t kFb = FB;
    static constexpr uint32_t kDelta = DELTA;
    static constexpr uint32_t kBranchN = 1u << KS;
    static constexpr uint32_t kHalfN = kBranchN / 2u;
    static constexpr uint32_t kWc = (64u * KS + 31u) / 32u;
    static constexpr uint32_t kStateMask = (1u << (24u - KS)) - 1u;

    static_assert(KS >= 6u && KS <= 12u, "HIX2 Viterbi u24 supports KS 6..12");
    static_assert(FAM == 0u || FAM == 1u || FAM == 3u || FAM == 4u,
                  "unsupported HIX2 Viterbi u24 family");
    static_assert(FB <= 4u, "unsupported HIX2 Viterbi u24 fine-bit count");
    static_assert(kWc + 8u * FB == NW, "NW must match coarse + fine word layout");
    static_assert(kWc <= 32u, "word packing uses one thread per word");
};

template <class Spec>
__device__ __forceinline__ void kir_viterbi_u24_run(const Hix2ViterbiU24Args& args) {
    constexpr uint32_t KS = Spec::kStride;
    constexpr uint32_t NW = Spec::kNw;
    constexpr uint32_t FAM = Spec::kFam;
    constexpr uint32_t FB = Spec::kFb;
    constexpr uint32_t DELTA = Spec::kDelta;
    constexpr uint32_t BRANCH_N = Spec::kBranchN;
    constexpr uint32_t HALF_N = Spec::kHalfN;
    constexpr uint32_t WC = Spec::kWc;
    constexpr uint32_t STATE_MASK = Spec::kStateMask;

    const uint32_t tile = static_cast<uint32_t>(blockIdx.x);
    if (tile >= args.num_tiles) {
        return;
    }
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);

    __shared__ __attribute__((aligned(16))) float s_y[kHix2ViterbiTileElems];
    __shared__ __attribute__((aligned(16))) uint64_t s_key[kHix2ViterbiCand];
    __shared__ __attribute__((aligned(16))) uint32_t s_meta[kHix2ViterbiCand];
    __shared__ __attribute__((aligned(16))) uint8_t s_prev[kHix2ViterbiSteps * kHix2ViterbiBeam];
    __shared__ __attribute__((aligned(16))) uint16_t s_br[kHix2ViterbiSteps * kHix2ViterbiBeam];
    __shared__ __attribute__((aligned(16))) uint16_t s_win[kHix2ViterbiSteps];
    __shared__ __attribute__((aligned(16))) uint32_t s_fw[(FB > 0u) ? kHix2ViterbiSteps : 1u];
    __shared__ uint32_t s_s0;

    HIX2_VITERBI_GCPTR(float) src = reinterpret_cast<HIX2_VITERBI_GCPTR(float)>(args.src_va);
    HIX2_VITERBI_GPTR(int8_t) qout = reinterpret_cast<HIX2_VITERBI_GPTR(int8_t)>(args.qout_va);
    HIX2_VITERBI_GPTR(uint32_t) words =
        reinterpret_cast<HIX2_VITERBI_GPTR(uint32_t)>(args.words_va);

    s_y[tid] = src[tile * kHix2ViterbiTileElems + tid];
    if (tid == 0u) {
        s_s0 = 0u;
    }
    __syncthreads();

    const float inf = __builtin_bit_cast(float, 0x7F800000u);

    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t start_state = (pass == 0u) ? 0u : s_s0;

        for (uint32_t t = 0u; t < kHix2ViterbiSteps; ++t) {
            uint32_t req_mask = 0u;
            uint32_t req_val = 0u;
            if (pass == 1u) {
                const uint32_t m_bits = 24u - KS;
                const uint32_t bc = kHix2ViterbiSteps * KS;
                const uint32_t n_close = (m_bits + KS - 1u) / KS;
                if (t >= kHix2ViterbiSteps - n_close) {
                    for (uint32_t b = 0u; b < KS; ++b) {
                        const uint32_t pos = t * KS + b;
                        if (pos >= bc - m_bits) {
                            const uint32_t s0_bit = bc - 1u - pos;
                            const uint32_t bbit = 1u << (KS - 1u - b);
                            req_mask |= bbit;
                            if ((start_state & (1u << s0_bit)) != 0u) {
                                req_val |= bbit;
                            }
                        }
                    }
                }
            }

            const uint32_t k0 = kir_viterbi_u24_k0(t & 3u);
            const uint32_t k1 = kir_viterbi_u24_k1(t & 3u);
            const float y0 = s_y[t * 4u + 0u];
            const float y1 = s_y[t * 4u + 1u];
            const float y2 = s_y[t * 4u + 2u];
            const float y3 = s_y[t * 4u + 3u];

            uint64_t cur_key = 0ull;
            if (t > 0u) {
                cur_key = s_key[tid >> 1u];
                __syncthreads();
            }

            float c0 = inf;
            float c1 = inf;
            uint32_t st0 = 0xFFFFFFFFu;
            uint32_t st1 = 0xFFFFFFFFu;
            uint32_t mt0 = 0u;
            uint32_t mt1 = 0u;

            if (t == 0u) {
                if constexpr (KS <= 8u) {
                    if (tid < BRANCH_N) {
                        const uint32_t branch = tid;
                        if ((branch & req_mask) == req_val) {
                            const uint32_t win =
                                (((start_state & STATE_MASK) << KS) | branch) & 0xFFFFFFu;
                            c0 = kir_viterbi_u24_eval_cost<FAM, FB, DELTA>(
                                win, k0, k1, y0, y1, y2, y3);
                            st0 = win & STATE_MASK;
                            mt0 = kir_viterbi_u24_meta_pack(0u, branch);
                        }
                    }
                } else {
                    constexpr uint32_t reps = BRANCH_N / kHix2ViterbiThreads;
                    for (uint32_t k = 0u; k < reps; ++k) {
                        const uint32_t branch = (k << 8u) | tid;
                        if ((branch & req_mask) != req_val) {
                            continue;
                        }
                        const uint32_t win =
                            (((start_state & STATE_MASK) << KS) | branch) & 0xFFFFFFu;
                        const float tot = kir_viterbi_u24_eval_cost<FAM, FB, DELTA>(
                            win, k0, k1, y0, y1, y2, y3);
                        const uint32_t nst = win & STATE_MASK;
                        const uint32_t meta = kir_viterbi_u24_meta_pack(0u, branch);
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
                const uint32_t pi = tid >> 1u;
                const uint32_t hsel = tid & 1u;
                const uint32_t ps = kir_viterbi_u24_key_state(cur_key);
                const float pc = kir_viterbi_u24_key_cost(cur_key);
                if (pc < 1e29f) {
                    const uint32_t b_start = hsel * HALF_N;
                    for (uint32_t b = 0u; b < HALF_N; ++b) {
                        const uint32_t branch = b_start + b;
                        if ((branch & req_mask) != req_val) {
                            continue;
                        }
                        const uint32_t win = ((ps << KS) | branch) & 0xFFFFFFu;
                        const float tot = pc + kir_viterbi_u24_eval_cost<FAM, FB, DELTA>(
                            win, k0, k1, y0, y1, y2, y3);
                        const uint32_t nst = win & STATE_MASK;
                        const uint32_t meta = kir_viterbi_u24_meta_pack(pi, branch);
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

            s_key[tid] = kir_viterbi_u24_key_make(st0, c0);
            s_meta[tid] = mt0;
            s_key[tid + kHix2ViterbiThreads] = kir_viterbi_u24_key_make(st1, c1);
            s_meta[tid + kHix2ViterbiThreads] = mt1;
            __syncthreads();

            kir_viterbi_u24_bitonic(s_key, s_meta, tid);

            const uint32_t st_a = kir_viterbi_u24_key_state(s_key[tid]);
            const uint32_t st_b =
                kir_viterbi_u24_key_state(s_key[tid + kHix2ViterbiThreads]);
            bool dup_a = false;
            if (tid > 0u) {
                dup_a = (st_a == kir_viterbi_u24_key_state(s_key[tid - 1u]));
            }
            const bool dup_b =
                (st_b ==
                 kir_viterbi_u24_key_state(s_key[tid + kHix2ViterbiThreads - 1u]));
            __syncthreads();
            if (dup_a) {
                s_key[tid] = kir_viterbi_u24_key_make(st_a, inf);
            }
            if (dup_b) {
                s_key[tid + kHix2ViterbiThreads] =
                    kir_viterbi_u24_key_make(st_b, inf);
            }
            __syncthreads();

            kir_viterbi_u24_bitonic_cost(s_key, s_meta, tid);

            if (pass == 1u && tid < kHix2ViterbiBeam) {
                const uint32_t meta = s_meta[tid];
                s_prev[t * kHix2ViterbiBeam + tid] =
                    static_cast<uint8_t>(kir_viterbi_u24_meta_prev(meta));
                s_br[t * kHix2ViterbiBeam + tid] =
                    static_cast<uint16_t>(kir_viterbi_u24_meta_branch(meta));
            }
            __syncthreads();
        }

        if (pass == 0u && tid == 0u) {
            s_s0 = kir_viterbi_u24_key_state(s_key[0]) & STATE_MASK;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        uint32_t cur = 0u;
        for (int t = static_cast<int>(kHix2ViterbiSteps) - 1; t >= 0; --t) {
            const uint32_t ut = static_cast<uint32_t>(t);
            s_win[ut] = s_br[ut * kHix2ViterbiBeam + cur];
            cur = static_cast<uint32_t>(s_prev[ut * kHix2ViterbiBeam + cur]);
        }
    }
    __syncthreads();

    if (tid < 64u) {
        uint32_t win = 0u;
        for (int k = 3; k >= 0; --k) {
            const uint32_t st =
                (tid + 64u - static_cast<uint32_t>(k)) & 63u;
            win = (win << KS) | static_cast<uint32_t>(s_win[st]);
        }
        win &= 0xFFFFFFu;
        int32_t q0, q1, q2, q3;
        uint32_t fw = 0u;
        (void)kir_viterbi_u24_eval<FAM, FB, DELTA, true>(
            win,
            kir_viterbi_u24_k0(tid & 3u),
            kir_viterbi_u24_k1(tid & 3u),
            s_y[tid * 4u + 0u],
            s_y[tid * 4u + 1u],
            s_y[tid * 4u + 2u],
            s_y[tid * 4u + 3u],
            q0,
            q1,
            q2,
            q3,
            fw);
        const uint64_t q_base = static_cast<uint64_t>(tile) * kHix2ViterbiTileElems +
            tid * 4u;
        qout[q_base + 0u] = static_cast<int8_t>(q0);
        qout[q_base + 1u] = static_cast<int8_t>(q1);
        qout[q_base + 2u] = static_cast<int8_t>(q2);
        qout[q_base + 3u] = static_cast<int8_t>(q3);
        if constexpr (FB > 0u) {
            s_fw[tid] = fw;
        }
    }
    __syncthreads();

    const uint64_t word_base = static_cast<uint64_t>(tile) * NW;
    if (tid < WC) {
        uint32_t cw = 0u;
        for (uint32_t bit = 0u; bit < 32u; ++bit) {
            const uint32_t pos = tid * 32u + bit;
            if (pos >= kHix2ViterbiSteps * KS) {
                break;
            }
            const uint32_t st = pos / KS;
            const uint32_t j = pos % KS;
            const uint32_t b =
                (static_cast<uint32_t>(s_win[st]) >> (KS - 1u - j)) & 1u;
            cw |= b << (31u - bit);
        }
        words[word_base + tid] = cw;
    } else if constexpr (FB > 0u) {
        if (tid < NW) {
            const uint32_t f = tid - WC;
            uint32_t fw_word = 0u;
            // Fine words are a per-lane bitstream: word f carries per-lane
            // bit positions 8f..8f+7 of the 64-step FB-bit sequence.
            for (uint32_t b = 0u; b < 8u; ++b) {
                const uint32_t pos = f * 8u + b;
                const uint32_t step = pos / FB;
                const uint32_t sub = pos % FB;
                const uint32_t bit = ((s_fw[step] >> sub) & 0x01010101u) << b;
                fw_word |= bit;
            }
            words[word_base + tid] = fw_word;
        }
    }
}

#undef HIX2_VITERBI_GPTR
#undef HIX2_VITERBI_GCPTR

} // namespace hix2_kir
