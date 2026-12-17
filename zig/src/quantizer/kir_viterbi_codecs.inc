// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// Shared HIX2-KIR u24/plain8 Viterbi batch codec descriptor table.
//
// This file is intentionally plain text with one X-macro call per supported
// codec so it can be consumed by both:
//   - Zig (`src/quantizer/kir_viterbi_codecs.zig`, comptime-parsed) for the
//     KIR planner and KFD quantizer host path.
//   - Objective-C (`tools/kir-metal/metal_batch.m`) for the Metal batch path.
//
// Fields:
//   cid, family, ks, f_bits, delta, n_words,
//   metal_msl_file, metal_kernel_name, hip_hsaco_file, hip_kernel_name
//
// Family IDs match `src/loader/hi2_v6.zig`:
//   0 = u24_tri, 1 = u24_ih4s, 3 = u24_p3sum, 4 = u24_p4sum, 6 = plain8
//
// Covers every codec used by V6_FAST_LADDER and V6_QUALITY_LADDER from 1.5 to
// 8.0 bpw, plus the legacy batch-supported cids 2, 8, and 12. All ladder
// codecs use cb_pct = 100 (default codebooks).
HIX2_KIR_CODEC(0, 0, 6, 0, 0, 12, "viterbi_u24_generic.metal", "kir_metal_viterbi_u24_generic", "viterbi_u24_generic.hsaco", "kir_hip_viterbi_u24_tri_k1p5")
HIX2_KIR_CODEC(1, 0, 8, 0, 0, 16, "viterbi_u24_generic.metal", "kir_metal_viterbi_u24_generic", "viterbi_u24_generic.hsaco", "kir_hip_viterbi_u24_tri_k2")
HIX2_KIR_CODEC(2, 0, 10, 0, 0, 20, "viterbi_u24_k2p5.metal", "kir_metal_viterbi_u24_k2p5", "viterbi_u24_k2p5.hsaco", "kir_hip_viterbi_u24_k2p5")
HIX2_KIR_CODEC(4, 0, 6, 1, 6, 20, "viterbi_u24_generic.metal", "kir_metal_viterbi_u24_generic", "viterbi_u24_generic.hsaco", "kir_hip_viterbi_u24_tri_f1_k2p5_d6")
HIX2_KIR_CODEC(5, 0, 7, 1, 4, 22, "viterbi_u24_f1_k2p75.metal", "kir_metal_viterbi_u24_f1_k2p75", "viterbi_u24_f1.hsaco", "kir_hip_viterbi_u24_f1_k2p75")
HIX2_KIR_CODEC(6, 0, 8, 1, 3, 24, "viterbi_u24_generic.metal", "kir_metal_viterbi_u24_generic", "viterbi_u24_generic.hsaco", "kir_hip_viterbi_u24_tri_f1_k3_d3")
HIX2_KIR_CODEC(8, 0, 12, 0, 0, 24, "viterbi_u24_k2p5.metal", "kir_metal_viterbi_u24_k2p5", "viterbi_u24_k3.hsaco", "kir_hip_viterbi_u24_k3")
HIX2_KIR_CODEC(9, 0, 8, 2, 2, 32, "viterbi_u24_generic.metal", "kir_metal_viterbi_u24_generic", "viterbi_u24_generic.hsaco", "kir_hip_viterbi_u24_tri_f2_k4_d2")
HIX2_KIR_CODEC(10, 0, 9, 2, 2, 34, "viterbi_u24_generic.metal", "kir_metal_viterbi_u24_generic", "viterbi_u24_generic.hsaco", "kir_hip_viterbi_u24_tri_f2_k4p25_d2")
HIX2_KIR_CODEC(11, 1, 6, 2, 3, 28, "viterbi_u24_generic.metal", "kir_metal_viterbi_u24_generic", "viterbi_u24_generic.hsaco", "kir_hip_viterbi_u24_ih4s_k3p5_d3")
HIX2_KIR_CODEC(12, 1, 6, 2, 4, 28, "viterbi_u24_generic.metal", "kir_metal_viterbi_u24_generic", "viterbi_u24_generic.hsaco", "kir_hip_viterbi_u24_ih4s_k3p5")
HIX2_KIR_CODEC(14, 3, 8, 0, 0, 16, "viterbi_u24_generic.metal", "kir_metal_viterbi_u24_generic", "viterbi_u24_generic.hsaco", "kir_hip_viterbi_u24_p3sum_k2")
HIX2_KIR_CODEC(15, 3, 7, 1, 16, 22, "viterbi_u24_generic.metal", "kir_metal_viterbi_u24_generic", "viterbi_u24_generic.hsaco", "kir_hip_viterbi_u24_p3sum_k2p75")
HIX2_KIR_CODEC(17, 3, 9, 1, 16, 26, "viterbi_u24_generic.metal", "kir_metal_viterbi_u24_generic", "viterbi_u24_generic.hsaco", "kir_hip_viterbi_u24_p3sum_k3p25")
HIX2_KIR_CODEC(18, 3, 7, 2, 10, 30, "viterbi_u24_generic.metal", "kir_metal_viterbi_u24_generic", "viterbi_u24_generic.hsaco", "kir_hip_viterbi_u24_p3sum_k3p75")
HIX2_KIR_CODEC(38, 3, 10, 1, 12, 28, "viterbi_u24_generic.metal", "kir_metal_viterbi_u24_generic", "viterbi_u24_generic.hsaco", "kir_hip_viterbi_u24_p3sum_k3p5")
HIX2_KIR_CODEC(19, 4, 8, 1, 20, 24, "viterbi_u24_generic.metal", "kir_metal_viterbi_u24_generic", "viterbi_u24_generic.hsaco", "kir_hip_viterbi_u24_p4sum_k3")
HIX2_KIR_CODEC(20, 4, 9, 1, 16, 26, "viterbi_u24_generic.metal", "kir_metal_viterbi_u24_generic", "viterbi_u24_generic.hsaco", "kir_hip_viterbi_u24_p4sum_k3p25")
HIX2_KIR_CODEC(23, 6, 0, 0, 0, 64, "viterbi_u24_generic.metal", "kir_metal_viterbi_plain8", "viterbi_u24_generic.hsaco", "kir_hip_viterbi_plain8")
HIX2_KIR_CODEC(24, 3, 8, 3, 6, 40, "viterbi_u24_generic.metal", "kir_metal_viterbi_u24_generic", "viterbi_u24_generic.hsaco", "kir_hip_viterbi_u24_p3sum_f3")
HIX2_KIR_CODEC(25, 4, 8, 3, 8, 40, "viterbi_u24_generic.metal", "kir_metal_viterbi_u24_generic", "viterbi_u24_generic.hsaco", "kir_hip_viterbi_u24_p4sum_f3")
HIX2_KIR_CODEC(27, 4, 9, 3, 8, 42, "viterbi_u24_generic.metal", "kir_metal_viterbi_u24_generic", "viterbi_u24_generic.hsaco", "kir_hip_viterbi_u24_p4sum_f3_k5p25")
HIX2_KIR_CODEC(28, 3, 8, 4, 3, 48, "viterbi_u24_generic.metal", "kir_metal_viterbi_u24_generic", "viterbi_u24_generic.hsaco", "kir_hip_viterbi_u24_p3sum_f4")
HIX2_KIR_CODEC(29, 4, 8, 4, 4, 48, "viterbi_u24_generic.metal", "kir_metal_viterbi_u24_generic", "viterbi_u24_generic.hsaco", "kir_hip_viterbi_u24_p4sum_f4")
HIX2_KIR_CODEC(33, 0, 9, 0, 0, 18, "viterbi_u24_generic.metal", "kir_metal_viterbi_u24_generic", "viterbi_u24_generic.hsaco", "kir_hip_viterbi_u24_tri_k2p25")
HIX2_KIR_CODEC(34, 0, 10, 2, 2, 36, "viterbi_u24_generic.metal", "kir_metal_viterbi_u24_generic", "viterbi_u24_generic.hsaco", "kir_hip_viterbi_u24_tri_f2_k4p5_d2")
HIX2_KIR_CODEC(35, 0, 11, 2, 2, 38, "viterbi_u24_generic.metal", "kir_metal_viterbi_u24_generic", "viterbi_u24_generic.hsaco", "kir_hip_viterbi_u24_tri_f2_k4p75_d2")
HIX2_KIR_CODEC(36, 4, 10, 3, 8, 44, "viterbi_u24_generic.metal", "kir_metal_viterbi_u24_generic", "viterbi_u24_generic.hsaco", "kir_hip_viterbi_u24_p4sum_f3_k5p5")
HIX2_KIR_CODEC(37, 4, 11, 3, 8, 46, "viterbi_u24_generic.metal", "kir_metal_viterbi_u24_generic", "viterbi_u24_generic.hsaco", "kir_hip_viterbi_u24_p4sum_f3_k5p75")
