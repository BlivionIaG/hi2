// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// HIX2-KIR-HIP: u24_tri_k3 (cid 8, KS=12, NW=24) tail-biting Viterbi encoder.
// Top-128 beam / 512 candidates, matching kernels/metal/quant/viterbi_u24_k2p5.metal
// and the hi2_v62 reference search.

#include "hix2_viterbi_u24.h"

using Hix2ViterbiU24K3Spec = hix2_kir::KirViterbiU24Spec<12u, 24u, 0u, 0u, 0u>;

extern "C" __global__ __launch_bounds__(hix2_kir::kHix2ViterbiThreads, hix2_kir::kHix2ViterbiMinWavesPerSimd)
void kir_hip_viterbi_u24_k3(Hix2ViterbiU24Args args) {
    hix2_kir::kir_viterbi_u24_run<Hix2ViterbiU24K3Spec>(args);
}
