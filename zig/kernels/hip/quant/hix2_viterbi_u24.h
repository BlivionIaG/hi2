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
    kHix2ViterbiTileElems * 4u +                    // s_y
    256u * 4u +                                     // s_e0
    kHix2ViterbiCand * 4u +                         // s_c
    kHix2ViterbiCand * 4u +                         // s_sm
    kHix2ViterbiSteps * kHix2ViterbiBeam * 3u +     // s_prev (u8) + s_br (u16) for KS >= 10
    16u * 4u +                                      // s_edge
    kHix2ViterbiSteps * 2u +                        // s_win (u16)
    kHix2ViterbiSteps * 4u +                        // s_fw (u32)
    4u;                                             // s_s0
static_assert(kHix2ViterbiLdsBytes <= static_cast<uint32_t>(kTargetArch.lds_per_cu_bytes),
              "HIX2 Viterbi LDS exceeds target budget");
static_assert(kHix2ViterbiLdsBytes <= 32768u,
              "HIX2 Viterbi LDS must allow 2 workgroups per CU (8 waves/SIMD)");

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

// Lower bound used to skip branches: lane 0's error depends only on the low
// byte of the window (the low byte of win * k0 and win * k1 depends only on
// the low byte of win). Same arithmetic as lane 0 of eval_step; E0_GUARD
// absorbs any last-bit difference. Since every lane error is >= 0 and float
// addition is monotone, pc + s_e0[win & 255] <= pc + eval_step(win), so a
// branch with pc + s_e0 >= c1 cannot change the thread's top two.
static constexpr float kHix2ViterbiE0Guard = 1.0f - 1.0f / 4096.0f;

template <uint32_t FAM, uint32_t FB, uint32_t DELTA>
__device__ __forceinline__ float kir_viterbi_u24_lane0_err(
    uint32_t x,
    uint32_t k0,
    uint32_t k1,
    float y0) {
    const uint32_t x0 = x & 0xFFu;
    const uint32_t a = x0 * k0;
    uint32_t b = 0u;
    if constexpr (FAM == 1u) {
        b = x0 * k1;
    }
    const int32_t base0 = kir_viterbi_u24_base<FAM, 0u>(a, b);
    uint32_t fw = 0u;
    int32_t q0 = 0;
    return kir_viterbi_u24_lane<FB, DELTA, 0u, false>(base0, y0, fw, q0);
}

// Sort element: c = cost bits, sm = (is_c1 << 31) | (state << MW) | meta.
// state needs 24 - KS bits and meta 7 + KS bits, so (state, meta) fits 31
// bits and bit 31 preserves c0 vs c1 provenance for exact tie parity with
// hi2_v62. Invalid candidates (state 0xFFFFFFFF, cost +inf) store STATE_MASK;
// they still order after every finite-cost entry, keep cost +inf through
// dedup, and are skipped by the next step (cost >= 1e29).
template <uint32_t STATE_MASK, uint32_t MW, uint32_t IS_C1>
__device__ __forceinline__ uint32_t kir_viterbi_u24_sm_make(uint32_t state, uint32_t meta) {
    return (IS_C1 << 31u) | ((state & STATE_MASK) << MW) | meta;
}

template <uint32_t STATE_MASK, uint32_t MW>
__device__ __forceinline__ uint32_t kir_viterbi_u24_sm_state(uint32_t sm) {
    return (sm >> MW) & STATE_MASK;
}

template <uint32_t META_MASK>
__device__ __forceinline__ uint32_t kir_viterbi_u24_sm_meta(uint32_t sm) {
    return sm & META_MASK;
}

// Same predicate as hi2_v62.zig selectTopUnique / sortTopFull:
// state pass orders by (state, cost, is_c1, prev, hsel) to keep the earliest
// cands[0..511] entry on equal (state, cost); cost pass orders by (cost, state).
template <bool BY_COST, uint32_t STATE_MASK, uint32_t MW, uint32_t KS>
__device__ __forceinline__ bool kir_viterbi_u24_el_is_gt(
    uint32_t oc,
    uint32_t osm,
    uint32_t tc,
    uint32_t tsm) {
    if constexpr (BY_COST) {
        const float fc = __builtin_bit_cast(float, oc);
        const float ft = __builtin_bit_cast(float, tc);
        if (fc != ft) return fc > ft;
        return kir_viterbi_u24_sm_state<STATE_MASK, MW>(osm) >
            kir_viterbi_u24_sm_state<STATE_MASK, MW>(tsm);
    } else {
        const uint32_t so = kir_viterbi_u24_sm_state<STATE_MASK, MW>(osm);
        const uint32_t st = kir_viterbi_u24_sm_state<STATE_MASK, MW>(tsm);
        if (so != st) return so > st;
        if (oc != tc) return oc > tc;
        const uint32_t c1o = osm >> 31u;
        const uint32_t c1t = tsm >> 31u;
        if (c1o != c1t) return c1o > c1t;
        const uint32_t po = osm & 0x7Fu;
        const uint32_t pt = tsm & 0x7Fu;
        if (po != pt) return po > pt;
        const uint32_t ho = (osm >> (6u + KS)) & 1u;
        const uint32_t ht = (tsm >> (6u + KS)) & 1u;
        return ho > ht;
    }
}

// One compare/swap stage of the 512-way bitonic network for the element with
// global index `idx`. Its partner idx ^ j lives in the same register slot of
// wave32 lane (lane ^ lane_mask). Both lanes of a pair evaluate the
// identical lower-index comparison, so the result (including ties) equals
// the original LDS network.
template <bool BY_COST, uint32_t STATE_MASK, uint32_t MW, uint32_t KS>
__device__ __forceinline__ void kir_viterbi_u24_lane_cx(
    uint32_t& c,
    uint32_t& sm,
    uint32_t idx,
    uint32_t j,
    uint32_t k,
    uint32_t lane_mask) {
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
    const int src_addr = static_cast<int>((lane ^ lane_mask) << 2u);
    const uint32_t pc = static_cast<uint32_t>(
        __builtin_amdgcn_ds_bpermute(src_addr, static_cast<int>(c)));
    const uint32_t psm = static_cast<uint32_t>(
        __builtin_amdgcn_ds_bpermute(src_addr, static_cast<int>(sm)));
    const bool owner = ((idx & j) == 0u);
    const bool up = ((idx & k) == 0u);
    const bool gt = owner ? kir_viterbi_u24_el_is_gt<BY_COST, STATE_MASK, MW, KS>(c, sm, pc, psm)
                          : kir_viterbi_u24_el_is_gt<BY_COST, STATE_MASK, MW, KS>(pc, psm, c, sm);
    const bool sw = (gt == up);
    c = sw ? pc : c;
    sm = sw ? psm : sm;
}

// Transposed element layout for the j = 32/64/128 stages: index bits 5..7
// sit in lane bits 0..2, so those stages are wave32 bpermute shuffles too.
__device__ __forceinline__ uint32_t kir_viterbi_u24_sort_idx_t(uint32_t tid, uint32_t h) {
    const uint32_t lane = tid & 31u;
    return (h << 8u) | ((lane & 7u) << 5u) | ((lane >> 3u) & 3u) | ((tid >> 5u) << 2u);
}

// Register-resident 512-way bitonic sort with the same compare/swap network
// and tie behavior as the original LDS sort. Thread tid holds global
// elements tid (c0/s0) and tid + 256 (c1/s1) on entry and exit.
// s_c/s_sm are scratch for the two layout transposes per k >= 64; the caller
// orders earlier reads of them with a barrier.
template <bool BY_COST, uint32_t STATE_MASK, uint32_t MW, uint32_t KS>
__device__ __forceinline__ void kir_viterbi_u24_sort512(
    uint32_t& c0,
    uint32_t& s0,
    uint32_t& c1,
    uint32_t& s1,
    uint32_t* s_c,
    uint32_t* s_sm,
    uint32_t tid) {
    const uint32_t n0 = tid;
    const uint32_t n1 = tid + 256u;
    const uint32_t t0 = kir_viterbi_u24_sort_idx_t(tid, 0u);
    const uint32_t t1 = kir_viterbi_u24_sort_idx_t(tid, 1u);
    for (uint32_t k = 2u; k <= kHix2ViterbiCand; k <<= 1u) {
        uint32_t j = k >> 1u;
        if (j == 256u) {
            // Partner is the thread's own second element.
            const bool up = ((n0 & k) == 0u);
            const bool gt = kir_viterbi_u24_el_is_gt<BY_COST, STATE_MASK, MW, KS>(c0, s0, c1, s1);
            if (gt == up) {
                const uint32_t tc = c0;
                c0 = c1;
                c1 = tc;
                const uint32_t ts = s0;
                s0 = s1;
                s1 = ts;
            }
            j >>= 1u;
        }
        if (j >= 32u) {
            s_c[n0] = c0;
            s_c[n1] = c1;
            s_sm[n0] = s0;
            s_sm[n1] = s1;
            __syncthreads();
            c0 = s_c[t0];
            c1 = s_c[t1];
            s0 = s_sm[t0];
            s1 = s_sm[t1];
            for (; j >= 32u; j >>= 1u) {
                kir_viterbi_u24_lane_cx<BY_COST, STATE_MASK, MW, KS>(c0, s0, t0, j, k, j >> 5u);
                kir_viterbi_u24_lane_cx<BY_COST, STATE_MASK, MW, KS>(c1, s1, t1, j, k, j >> 5u);
            }
            // Each slot is read by exactly one thread per layout, so the
            // write-back needs no barrier before it.
            s_c[t0] = c0;
            s_c[t1] = c1;
            s_sm[t0] = s0;
            s_sm[t1] = s1;
            __syncthreads();
            c0 = s_c[n0];
            c1 = s_c[n1];
            s0 = s_sm[n0];
            s1 = s_sm[n1];
        }
        for (; j > 0u; j >>= 1u) {
            kir_viterbi_u24_lane_cx<BY_COST, STATE_MASK, MW, KS>(c0, s0, n0, j, k, j);
            kir_viterbi_u24_lane_cx<BY_COST, STATE_MASK, MW, KS>(c1, s1, n1, j, k, j);
        }
    }
}

// Mark every element whose state equals its predecessor's (sorted by
// (state, cost), so the first copy has the lowest cost) with cost +inf.
// Wave32 edges cross through s_edge.
template <uint32_t STATE_MASK, uint32_t MW>
__device__ __forceinline__ void kir_viterbi_u24_dedup_states(
    uint32_t& c0,
    uint32_t s0,
    uint32_t& c1,
    uint32_t s1,
    uint32_t* s_edge,
    uint32_t tid) {
    const uint32_t lane = tid & 31u;
    const uint32_t w = tid >> 5u;
    const uint32_t st_a = kir_viterbi_u24_sm_state<STATE_MASK, MW>(s0);
    const uint32_t st_b = kir_viterbi_u24_sm_state<STATE_MASK, MW>(s1);
    const uint32_t prev_lane = (lane - 1u) & 31u;
    const int up_addr = static_cast<int>(prev_lane << 2u);
    const uint32_t up_a = static_cast<uint32_t>(
        __builtin_amdgcn_ds_bpermute(up_addr, static_cast<int>(st_a)));
    const uint32_t up_b = static_cast<uint32_t>(
        __builtin_amdgcn_ds_bpermute(up_addr, static_cast<int>(st_b)));
    if (lane == 31u) {
        s_edge[w] = st_a;
        s_edge[8u + w] = st_b;
    }
    __syncthreads();
    bool dup_a = false;
    bool dup_b;
    if (lane != 0u) {
        dup_a = (st_a == up_a);
        dup_b = (st_b == up_b);
    } else {
        if (w > 0u) {
            dup_a = (st_a == s_edge[w - 1u]);
        }
        dup_b = (st_b == ((w > 0u) ? s_edge[8u + w - 1u] : s_edge[7u]));
    }
    if (dup_a) c0 = 0x7F800000u;
    if (dup_b) c1 = 0x7F800000u;
}

template <bool Packed>
struct KirViterbiBtStorage {
    uint16_t bt[kHix2ViterbiSteps * kHix2ViterbiBeam];
};

template <>
struct KirViterbiBtStorage<false> {
    uint8_t prev[kHix2ViterbiSteps * kHix2ViterbiBeam];
    uint16_t br[kHix2ViterbiSteps * kHix2ViterbiBeam];
};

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
    static constexpr uint32_t kMw = 7u + KS;
    static constexpr uint32_t kMetaMask = (1u << kMw) - 1u;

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
    constexpr uint32_t MW = Spec::kMw;
    constexpr uint32_t META_MASK = Spec::kMetaMask;

    const uint32_t tile = static_cast<uint32_t>(blockIdx.x);
    if (tile >= args.num_tiles) {
        return;
    }
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);

    __shared__ __attribute__((aligned(16))) float s_y[kHix2ViterbiTileElems];
    __shared__ __attribute__((aligned(16))) float s_e0[256];
    __shared__ __attribute__((aligned(16))) uint32_t s_c[kHix2ViterbiCand];
    __shared__ __attribute__((aligned(16))) uint32_t s_sm[kHix2ViterbiCand];
    __shared__ __attribute__((aligned(16))) KirViterbiBtStorage<(KS <= 9u)> s_bt_store;
    __shared__ __attribute__((aligned(16))) uint32_t s_edge[16];
    __shared__ __attribute__((aligned(16))) uint16_t s_win[kHix2ViterbiSteps];
    __shared__ __attribute__((aligned(16))) uint32_t s_fw[(FB > 0u) ? kHix2ViterbiSteps : 1u];
    __shared__ uint32_t s_s0;

    HIX2_VITERBI_GCPTR(float) src = reinterpret_cast<HIX2_VITERBI_GCPTR(float)>(args.src_va);
    HIX2_VITERBI_GPTR(int8_t) qout = reinterpret_cast<HIX2_VITERBI_GPTR(int8_t)>(args.qout_va);
    HIX2_VITERBI_GPTR(uint32_t) words =
        reinterpret_cast<HIX2_VITERBI_GPTR(uint32_t)>(args.words_va);

    s_y[tid] = src[tile * kHix2ViterbiTileElems + tid];
    s_e0[tid] = kir_viterbi_u24_lane0_err<FAM, FB, DELTA>(
                    tid,
                    kir_viterbi_u24_k0(0u),
                    kir_viterbi_u24_k1(0u),
                    src[tile * kHix2ViterbiTileElems]) *
        kHix2ViterbiE0Guard;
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
                cur_key = kir_viterbi_u24_key_make(
                    kir_viterbi_u24_sm_state<STATE_MASK, MW>(s_sm[tid >> 1u]),
                    __builtin_bit_cast(float, s_c[tid >> 1u]));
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
                        if (pc + s_e0[win & 0xFFu] >= c1) {
                            continue;
                        }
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

            uint32_t ca = __builtin_bit_cast(uint32_t, c0);
            uint32_t sa = kir_viterbi_u24_sm_make<STATE_MASK, MW, 0u>(st0, mt0);
            uint32_t cb = __builtin_bit_cast(uint32_t, c1);
            uint32_t sb = kir_viterbi_u24_sm_make<STATE_MASK, MW, 1u>(st1, mt1);
            kir_viterbi_u24_sort512<false, STATE_MASK, MW, KS>(ca, sa, cb, sb, s_c, s_sm, tid);
            kir_viterbi_u24_dedup_states<STATE_MASK, MW>(ca, sa, cb, sb, s_edge, tid);
            kir_viterbi_u24_sort512<true, STATE_MASK, MW, KS>(ca, sa, cb, sb, s_c, s_sm, tid);

            // Slots 0..BEAM-1 now hold the beam for the next step; slot tid
            // is this thread's own transpose slot, so no barrier is needed.
            if (tid < kHix2ViterbiBeam) {
                s_c[tid] = ca;
                s_sm[tid] = sa;
            }
            if (pass == 1u && tid < kHix2ViterbiBeam) {
                const uint32_t ma = kir_viterbi_u24_sm_meta<META_MASK>(sa);
                if constexpr (KS <= 9u) {
                    s_bt_store.bt[t * kHix2ViterbiBeam + tid] = static_cast<uint16_t>(ma);
                } else {
                    s_bt_store.prev[t * kHix2ViterbiBeam + tid] =
                        static_cast<uint8_t>(kir_viterbi_u24_meta_prev(ma));
                    s_bt_store.br[t * kHix2ViterbiBeam + tid] =
                        static_cast<uint16_t>(kir_viterbi_u24_meta_branch(ma));
                }
            }
            {
                // s_e0 is read only during this step's branch loop, which
                // every thread has left (sort barriers), so refresh it here.
                const uint32_t nt = (t + 1u) & 63u;
                s_e0[tid] = kir_viterbi_u24_lane0_err<FAM, FB, DELTA>(
                                tid,
                                kir_viterbi_u24_k0(nt & 3u),
                                kir_viterbi_u24_k1(nt & 3u),
                                s_y[nt * 4u]) *
                    kHix2ViterbiE0Guard;
            }
            __syncthreads();
        }

        if (pass == 0u && tid == 0u) {
            s_s0 = kir_viterbi_u24_sm_state<STATE_MASK, MW>(s_sm[0]);
        }
        __syncthreads();
    }

    if (tid == 0u) {
        uint32_t cur = 0u;
        for (int t = static_cast<int>(kHix2ViterbiSteps) - 1; t >= 0; --t) {
            const uint32_t ut = static_cast<uint32_t>(t);
            if constexpr (KS <= 9u) {
                const uint32_t bt = static_cast<uint32_t>(
                    s_bt_store.bt[ut * kHix2ViterbiBeam + cur]);
                s_win[ut] = static_cast<uint16_t>(kir_viterbi_u24_meta_branch(bt));
                cur = kir_viterbi_u24_meta_prev(bt);
            } else {
                s_win[ut] = s_bt_store.br[ut * kHix2ViterbiBeam + cur];
                cur = static_cast<uint32_t>(s_bt_store.prev[ut * kHix2ViterbiBeam + cur]);
            }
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
