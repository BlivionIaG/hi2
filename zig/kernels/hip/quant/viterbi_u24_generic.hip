// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// HIX2-KIR-HIP: generic u24 trellis families and plain8 batch kernels for
// the KFD quantizer path. Covers every codec in the v6.2 fast/quality ladder
// descriptor table (src/quantizer/kir_viterbi_codecs.inc) plus legacy cids
// 11, 12, and 15. Matches kernels/metal/quant/viterbi_u24_generic.metal and
// the top-128 scalar reference in src/quantizer/hi2_v62.zig.

#include "hix2_viterbi_u24.h"

#define HIX2_DEFINE_U24_KERNEL(NAME, KS, NW, FAM, FB, DELTA)                    \
    using Hix2ViterbiU24_##NAME##_Spec =                                        \
        hix2_kir::KirViterbiU24Spec<(KS), (NW), (FAM), (FB), (DELTA)>;          \
    extern "C" __global__                                                       \
        __launch_bounds__(hix2_kir::kHix2ViterbiThreads,                        \
                          hix2_kir::kHix2ViterbiMinWavesPerSimd)                 \
        void NAME(Hix2ViterbiU24Args args) {                                    \
        hix2_kir::kir_viterbi_u24_run<Hix2ViterbiU24_##NAME##_Spec>(args);      \
    }

// Legacy/generic symbols already loaded by the KFD encoder.
HIX2_DEFINE_U24_KERNEL(kir_hip_viterbi_u24_ih4s_k3p5_d3, 6u, 28u, 1u, 2u, 3u)
HIX2_DEFINE_U24_KERNEL(kir_hip_viterbi_u24_ih4s_k3p5, 6u, 28u, 1u, 2u, 4u)
HIX2_DEFINE_U24_KERNEL(kir_hip_viterbi_u24_p3sum_k2p75, 7u, 22u, 3u, 1u, 16u)

// Full v6.2 ladder coverage (1.5-8.0 bpw).
HIX2_DEFINE_U24_KERNEL(kir_hip_viterbi_u24_tri_k1p5, 6u, 12u, 0u, 0u, 0u)
HIX2_DEFINE_U24_KERNEL(kir_hip_viterbi_u24_tri_k2, 8u, 16u, 0u, 0u, 0u)
HIX2_DEFINE_U24_KERNEL(kir_hip_viterbi_u24_tri_k2p25, 9u, 18u, 0u, 0u, 0u)
HIX2_DEFINE_U24_KERNEL(kir_hip_viterbi_u24_tri_f1_k2p5_d6, 6u, 20u, 0u, 1u, 6u)
HIX2_DEFINE_U24_KERNEL(kir_hip_viterbi_u24_tri_f1_k3_d3, 8u, 24u, 0u, 1u, 3u)
HIX2_DEFINE_U24_KERNEL(kir_hip_viterbi_u24_tri_f2_k4_d2, 8u, 32u, 0u, 2u, 2u)
HIX2_DEFINE_U24_KERNEL(kir_hip_viterbi_u24_tri_f2_k4p25_d2, 9u, 34u, 0u, 2u, 2u)
HIX2_DEFINE_U24_KERNEL(kir_hip_viterbi_u24_tri_f2_k4p5_d2, 10u, 36u, 0u, 2u, 2u)
HIX2_DEFINE_U24_KERNEL(kir_hip_viterbi_u24_tri_f2_k4p75_d2, 11u, 38u, 0u, 2u, 2u)
HIX2_DEFINE_U24_KERNEL(kir_hip_viterbi_u24_p3sum_k2, 8u, 16u, 3u, 0u, 0u)
HIX2_DEFINE_U24_KERNEL(kir_hip_viterbi_u24_p3sum_k3p25, 9u, 26u, 3u, 1u, 16u)
HIX2_DEFINE_U24_KERNEL(kir_hip_viterbi_u24_p3sum_k3p5, 10u, 28u, 3u, 1u, 12u)
HIX2_DEFINE_U24_KERNEL(kir_hip_viterbi_u24_p3sum_k3p75, 7u, 30u, 3u, 2u, 10u)
HIX2_DEFINE_U24_KERNEL(kir_hip_viterbi_u24_p4sum_k3, 8u, 24u, 4u, 1u, 20u)
HIX2_DEFINE_U24_KERNEL(kir_hip_viterbi_u24_p4sum_k3p25, 9u, 26u, 4u, 1u, 16u)
HIX2_DEFINE_U24_KERNEL(kir_hip_viterbi_u24_p3sum_f3, 8u, 40u, 3u, 3u, 6u)
HIX2_DEFINE_U24_KERNEL(kir_hip_viterbi_u24_p4sum_f3, 8u, 40u, 4u, 3u, 8u)
HIX2_DEFINE_U24_KERNEL(kir_hip_viterbi_u24_p4sum_f3_k5p25, 9u, 42u, 4u, 3u, 8u)
HIX2_DEFINE_U24_KERNEL(kir_hip_viterbi_u24_p4sum_f3_k5p5, 10u, 44u, 4u, 3u, 8u)
HIX2_DEFINE_U24_KERNEL(kir_hip_viterbi_u24_p4sum_f3_k5p75, 11u, 46u, 4u, 3u, 8u)
HIX2_DEFINE_U24_KERNEL(kir_hip_viterbi_u24_p3sum_f4, 8u, 48u, 3u, 4u, 3u)
HIX2_DEFINE_U24_KERNEL(kir_hip_viterbi_u24_p4sum_f4, 8u, 48u, 4u, 4u, 4u)

#undef HIX2_DEFINE_U24_KERNEL

#if defined(__HIP_DEVICE_COMPILE__)
#define HIX2_VITERBI_PLAIN8_GPTR(T) T __attribute__((address_space(1))) *
#define HIX2_VITERBI_PLAIN8_GCPTR(T) const T __attribute__((address_space(1))) *
#else
#define HIX2_VITERBI_PLAIN8_GPTR(T) T*
#define HIX2_VITERBI_PLAIN8_GCPTR(T) const T*
#endif

extern "C" __global__ __launch_bounds__(hix2_kir::kHix2ViterbiThreads, hix2_kir::kHix2ViterbiMinWavesPerSimd)
void kir_hip_viterbi_plain8(Hix2ViterbiU24Args args) {
    const uint32_t tile = static_cast<uint32_t>(blockIdx.x);
    if (tile >= args.num_tiles) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    if (tid >= 64u) return;
    HIX2_VITERBI_PLAIN8_GCPTR(float) src =
        reinterpret_cast<HIX2_VITERBI_PLAIN8_GCPTR(float)>(args.src_va);
    HIX2_VITERBI_PLAIN8_GPTR(int8_t) qout =
        reinterpret_cast<HIX2_VITERBI_PLAIN8_GPTR(int8_t)>(args.qout_va);
    HIX2_VITERBI_PLAIN8_GPTR(uint32_t) words =
        reinterpret_cast<HIX2_VITERBI_PLAIN8_GPTR(uint32_t)>(args.words_va);
    const uint64_t base = static_cast<uint64_t>(tile) * 256u + tid * 4u;
    uint32_t w = 0u;
    for (uint32_t v = 0u; v < 4u; ++v) {
        float r = hix2_kir::kir_viterbi_u24_round_even_f32(src[base + v]);
        r = (r < -127.0f) ? -127.0f : ((r > 127.0f) ? 127.0f : r);
        const int8_t q = static_cast<int8_t>(static_cast<int32_t>(r));
        qout[base + v] = q;
        w |= static_cast<uint32_t>(static_cast<uint8_t>(q)) << (8u * v);
    }
    words[static_cast<uint64_t>(tile) * 64u + tid] = w;
}

#undef HIX2_VITERBI_PLAIN8_GPTR
#undef HIX2_VITERBI_PLAIN8_GCPTR
