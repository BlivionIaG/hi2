// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// HIX2-KIR-HIP: generic u24 trellis families u24_ih4s (FAM=1) and u24_p3sum
// (FAM=3) for the KFD quantizer codecs:
//   cid 11: u24_ih4s_k3p5_d3  (KS=6, NW=28, FB=2, DELTA=3)
//   cid 12: u24_ih4s_k3p5     (KS=6, NW=28, FB=2, DELTA=4)
//   cid 15: u24_p3sum_k2p75   (KS=7, NW=22, FB=1, DELTA=16)
// Matches kernels/metal/quant/viterbi_u24_generic.metal and src/quantizer/hi2_v62.zig.

#include "hix2_viterbi_u24.h"

using Hix2ViterbiU24Ih4sD3Spec =
    hix2_kir::KirViterbiU24Spec<6u, 28u, 1u, 2u, 3u>;
using Hix2ViterbiU24Ih4sSpec =
    hix2_kir::KirViterbiU24Spec<6u, 28u, 1u, 2u, 4u>;
using Hix2ViterbiU24P3sumSpec =
    hix2_kir::KirViterbiU24Spec<7u, 22u, 3u, 1u, 16u>;

extern "C" __global__ __launch_bounds__(hix2_kir::kHix2ViterbiThreads, hix2_kir::kHix2ViterbiMinWavesPerSimd)
void kir_hip_viterbi_u24_ih4s_k3p5_d3(Hix2ViterbiU24Args args) {
    hix2_kir::kir_viterbi_u24_run<Hix2ViterbiU24Ih4sD3Spec>(args);
}

extern "C" __global__ __launch_bounds__(hix2_kir::kHix2ViterbiThreads, hix2_kir::kHix2ViterbiMinWavesPerSimd)
void kir_hip_viterbi_u24_ih4s_k3p5(Hix2ViterbiU24Args args) {
    hix2_kir::kir_viterbi_u24_run<Hix2ViterbiU24Ih4sSpec>(args);
}

extern "C" __global__ __launch_bounds__(hix2_kir::kHix2ViterbiThreads, hix2_kir::kHix2ViterbiMinWavesPerSimd)
void kir_hip_viterbi_u24_p3sum_k2p75(Hix2ViterbiU24Args args) {
    hix2_kir::kir_viterbi_u24_run<Hix2ViterbiU24P3sumSpec>(args);
}
