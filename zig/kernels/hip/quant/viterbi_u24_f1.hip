// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// HIX2-KIR-HIP: u24_tri_f1_k2p75_d4 (cid 5, KS=7, NW=22, FB=1, DELTA=4)
// tail-biting Viterbi encoder. Top-128 beam / 512 candidates, matching
// kernels/metal/quant/viterbi_u24_f1_k2p75.metal and the hi2_v62 search.

#include "hix2_viterbi_u24.h"

using Hix2ViterbiU24F1Spec = hix2_kir::KirViterbiU24Spec<7u, 22u, 0u, 1u, 4u>;

extern "C" __global__ __launch_bounds__(hix2_kir::kHix2ViterbiThreads, hix2_kir::kHix2ViterbiMinWavesPerSimd)
void kir_hip_viterbi_u24_f1_k2p75(Hix2ViterbiU24Args args) {
    hix2_kir::kir_viterbi_u24_run<Hix2ViterbiU24F1Spec>(args);
}
