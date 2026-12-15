#pragma once
// Thin compatibility bridge onto HIX2-KIR headers (hix2_kir_*.h).
// Preserves exact hix2_gemm_detail API for dense_gemm, qwen4_hc, lfm3_block, inkling2_vit, qwen4_vision.

#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_kir_gemm.h"
#include "hix2_wmma.h"

namespace hix2_gemm_detail {

using u32x2 = hix2_kir::u32x2;
using u32x4 = hix2_kir::u32x4;
using DenseGemmStoreEpilogue = hix2_kir::KirDenseStoreEpilogue;
using VitGemmEpilogue = hix2_kir::KirVitEpilogue;
using Hix2DenseGemmSkReduceArgs = hix2_kir::DenseGemmSkReduceArgs;

template <
    int BM_, int BN_, int BK_, int TM_, int TN_,
    int NBUF_, int PAD_, int RAST_, bool SWZ_, int BROT_, int SRP_OVERRIDE_ = 0>
using GemmDesign = hix2_kir::KirTileSchedule<
    BM_, BN_, BK_, TM_, TN_, NBUF_, PAD_, RAST_, SWZ_, BROT_, SRP_OVERRIDE_>;

__device__ __forceinline__ float gelu_erf(float x) {
    return hix2_kir::kir_gelu_erf(x);
}

template <class P, bool KTailed, class Epilogue>
__device__ __forceinline__ void hix2_dense_gemm_run(
    int M, int N, int K,
    int lda, int ldw,
    int tm, int tn,
    uint64_t a_va, uint64_t w_va,
    const Epilogue& ep,
    int kt_begin = 0,
    int kt_end = -1) {
    hix2_kir::kir_dense_gemm_run<P, KTailed>(
        M, N, K, lda, ldw, tm, tn, a_va, w_va, ep, kt_begin, kt_end);
}

template <class P, int = 4>
__device__ __forceinline__ void hix2_hc_up_gate_mix_tiled_run(
    const Hix2Qwen4HcUpGateMixArgs& args) {
    const int M = static_cast<int>(args.m_tokens);
    const int H = static_cast<int>(args.hidden_size);
    const int HC = static_cast<int>(args.hc_count);
    const int K = static_cast<int>(args.r_hc);
    if (M <= 0 || H <= 0 || HC <= 0 || K <= 0) return;

    const int m0 = static_cast<int>(blockIdx.x) * P::BM;
    const int n0 = static_cast<int>(blockIdx.y) * P::BN;
    if (m0 >= M || n0 >= H) return;

    const int nk = (K + P::BK - 1) / P::BK;
    const bool k_tail = (K & (P::BK - 1)) != 0;
    __shared__ __attribute__((aligned(16))) char lds[P::LDS_BYTES];

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid % P::TX;
    const int ty = tid / P::TX;
    const int swa = P::SWZ ? ((ty / P::SRP) & (P::CPR - 1)) : 0;
    const int swb = P::SWZ ? ((tx / P::SRP) & (P::CPR - 1)) : 0;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int wm = wave / P::NWAVES;
    const int wn = wave % P::NWAVES;
#if defined(HIX2_RDNA3)
    const bool wave_live = (m0 + wm * (P::BM / P::MWAVES) < M) && (n0 + wn * (P::BN / P::NWAVES) < H);
#else
    const int w0 = __builtin_amdgcn_readfirstlane(tid) & ~31;
    const bool wave_live = (m0 + w0 / P::TX < M) && (n0 + ((P::TX >= 32) ? (w0 % P::TX) : 0) < H);
#endif

    uint32_t aoff[P::A_PER_T], boff[P::B_PER_T];
    #pragma unroll
    for (int v = 0; v < P::A_PER_T; ++v) {
        const int c = tid + v * P::T;
        const int row = ((c / P::CPR) < (P::BM - 1)) ? (c / P::CPR) : (P::BM - 1);
        const int grow = ((m0 + row) < (M - 1)) ? (m0 + row) : (M - 1);
        aoff[v] = static_cast<uint32_t>((grow * K + (c % P::CPR) * P::CH) * 2);
    }
    #pragma unroll
    for (int v = 0; v < P::B_PER_T; ++v) {
        const int c = tid + v * P::T;
        const int row = ((c / P::CPR) < (P::BN - 1)) ? (c / P::CPR) : (P::BN - 1);
        const int grow = ((n0 + row) < (H - 1)) ? (n0 + row) : (H - 1);
        boff[v] = static_cast<uint32_t>((grow * K + (c % P::CPR) * P::CH) * 2);
    }

    const auto rsa = hix2_kir::kir_make_buffer_rsrc(
        args.hc_u_va, static_cast<uint32_t>(M) * static_cast<uint32_t>(K) * 2u);
    u32x4 ra[P::A_PER_T], rb[P::B_PER_T];

    hix2_kir::KirMmaTile<P, true> acc;
    hix2_kir::KirMmaTile<P, true> mix_acc;
    mix_acc.zero();

    G_CPTR(uint16_t) s_hat_base = reinterpret_cast<G_CPTR(uint16_t)>(args.s_hat_va);
    G_PTR(uint16_t) out_base = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);

    for (int hc = 0; hc < HC; ++hc) {
        acc.zero();
        const uint64_t up_c_va = args.up_w_va + static_cast<uint64_t>(hc) * static_cast<uint64_t>(H) * static_cast<uint64_t>(K) * 2ull;
        const auto rsw = hix2_kir::kir_make_buffer_rsrc(
            up_c_va, static_cast<uint32_t>(H) * static_cast<uint32_t>(K) * 2u);

        hix2_kir::kir_run_k_loop<64, P::NBUF>(
            0,
            nk,
            [&](int kt) {
                hix2_kir::kir_load_tile_ab<P, 0, 0, true>(rsa, rsw, aoff, boff, ra, rb, tid, kt, K, k_tail);
            },
            [&](int buf) { hix2_kir::kir_store_tile_ab_lds<P>(lds, buf, ra, rb, tid); },
            [&](int buf) {
                if (!wave_live) return;
                const char* as = lds + buf * P::STAGE * 2;
                const char* bs = as + P::A_LDS * 2;
                acc.compute_stage(as, bs, wm, wn, l16, ty, tx, swa, swb);
            });

        acc.for_each_with(mix_acc, M, H, m0, n0, wm, wn, lane, tx, ty,
            [&](int row, int col, float g, float m_acc) -> float {
                const float gl = hix2_round_f16_f(g);
                const float sig = 1.0f / (1.0f + hw_exp2_f32(-gl * HIX2_LOG2E));
                const uint64_t sh_off = (static_cast<uint64_t>(row) * HC + hc) * H + col;
                return m_acc + sig * hix2_h_bits2f(s_hat_base[sh_off]);
            });
        if (hc + 1 < HC) __syncthreads();
    }

    mix_acc.for_each_elem(M, H, m0, n0, wm, wn, lane, tx, ty, [&](int row, int col, float v) {
        out_base[static_cast<uint64_t>(row) * H + col] = hix2_f2h_bits(v * args.inv_hc);
    });
}

} // namespace hix2_gemm_detail
