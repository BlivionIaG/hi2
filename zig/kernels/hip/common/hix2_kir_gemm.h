#pragma once
// HIX2-KIR Header-Only Tiled Dense GEMM & Split-K Reduction Templates

#include "hix2_kir_epilogue.h"
#include "hix2_kir_mma.h"
#include "hix2_kir_sched.h"

namespace hix2_kir {

struct DenseGemmSkReduceArgs {
    uint64_t partial_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t n_rows;
    uint32_t ldo;
    uint32_t split_k;
    uint32_t out_f32;
    uint32_t apply_silu_scale;
    float inv_scale;
    uint32_t pad;
};

template <class P, bool KTailed, int AuxA = 0, int AuxB = 0, class Epilogue>
__device__ __forceinline__ void kir_dense_gemm_run(
    int M,
    int N,
    int K,
    int lda,
    int ldw,
    int tm,
    int tn,
    uint64_t a_va,
    uint64_t w_va,
    const Epilogue& ep,
    int kt_begin = 0,
    int kt_end = -1) {
    __shared__ __attribute__((aligned(16))) char lds[P::LDS_BYTES];

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid % P::TX;
    const int ty = tid / P::TX;
    const int swa = P::SWZ ? ((ty / P::SRP) & (P::CPR - 1)) : 0;
    const int swb = P::SWZ ? ((tx / P::SRP) & (P::CPR - 1)) : 0;

    const int m0 = tm * P::BM;
    const int n0 = tn * P::BN;
    const int nk_total = KTailed ? ((K + P::BK - 1) / P::BK) : (K / P::BK);
    const int kt0 = (kt_end >= 0) ? kt_begin : 0;
    const int kt1 = (kt_end >= 0) ? kt_end : nk_total;
    const bool k_tail = KTailed ? ((K & (P::BK - 1)) != 0) : false;

    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int wm = wave / P::NWAVES;
    const int wn = wave % P::NWAVES;
#if defined(HIX2_RDNA3)
    const bool wave_live = (m0 + wm * (P::BM / P::MWAVES) < M) && (n0 + wn * (P::BN / P::NWAVES) < N);
#else
    const int w0 = __builtin_amdgcn_readfirstlane(tid) & ~31;
    const bool wave_live = (m0 + w0 / P::TX < M) && (n0 + ((P::TX >= 32) ? (w0 % P::TX) : 0) < N);
#endif

    uint32_t aoff[P::A_PER_T], boff[P::B_PER_T];
    #pragma unroll
    for (int v = 0; v < P::A_PER_T; ++v) {
        const int c = tid + v * P::T;
        const int row = ((c / P::CPR) < (P::BM - 1)) ? (c / P::CPR) : (P::BM - 1);
        const int kc = (c % P::CPR) * P::CH;
        const int grow = ((m0 + row) < (M - 1)) ? (m0 + row) : (M - 1);
        aoff[v] = static_cast<uint32_t>((grow * lda + kc) * 2);
    }
    #pragma unroll
    for (int v = 0; v < P::B_PER_T; ++v) {
        const int c = tid + v * P::T;
        const int row = ((c / P::CPR) < (P::BN - 1)) ? (c / P::CPR) : (P::BN - 1);
        const int kc = (c % P::CPR) * P::CH;
        const int grow = ((n0 + row) < (N - 1)) ? (n0 + row) : (N - 1);
        boff[v] = static_cast<uint32_t>((grow * ldw + kc) * 2);
    }

    u32x4 ra[P::A_PER_T], rb[P::B_PER_T];
    const auto rsa = kir_make_buffer_rsrc(a_va, static_cast<uint32_t>(M) * static_cast<uint32_t>(lda) * 2u);
    const auto rsw = kir_make_buffer_rsrc(w_va, static_cast<uint32_t>(N) * static_cast<uint32_t>(ldw) * 2u);

    KirMmaTile<P> mma;
    mma.zero();

    kir_run_k_loop<P::BM, P::NBUF>(
        kt0,
        kt1,
        [&](int kt) {
            kir_load_tile_ab<P, AuxA, AuxB, KTailed>(rsa, rsw, aoff, boff, ra, rb, tid, kt, K, k_tail);
        },
        [&](int buf) { kir_store_tile_ab_lds<P>(lds, buf, ra, rb, tid); },
        [&](int buf) {
            if (!wave_live) return;
            const char* as = lds + buf * P::STAGE * 2;
            const char* bs = as + P::A_LDS * 2;
            mma.compute_stage(as, bs, wm, wn, l16, ty, tx, swa, swb);
        });

    mma.emit_outputs(M, N, m0, n0, wm, wn, lane, tx, ty, ep);
}

template <class P, bool SplitK = false>
__device__ __forceinline__ void kir_dense_gemm_dispatch(const Hix2DenseGemmArgs& p) {
    const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
    uint32_t s = 0u;
    #pragma unroll
    for (uint32_t i = 0u; i < HIX2_PREFILL_MAX_GEMM_SEG; ++i) {
        if (i < p.n_seg && bid >= p.seg[i].g_begin && bid < p.seg[i].g_end) s = i;
    }
    const Hix2DenseGemmSeg& sg = p.seg[s];
    if (s >= p.n_seg || bid < sg.g_begin || bid >= sg.g_end) return;

    const int M = static_cast<int>(p.m_tokens);
    const int K = static_cast<int>(p.k_cols);
    const int N = static_cast<int>(sg.n_rows);
    if (M <= 0 || K <= 0 || N <= 0) return;

    const int ntm = (M + P::BM - 1) / P::BM;
    const int ntn = (N + P::BN - 1) / P::BN;
    int tm = 0, tn = 0;
    kir_rasterize_tile<P::RAST>(static_cast<int>(bid - sg.g_begin), ntm, ntn, tm, tn);

    int kt0 = 0;
    int kt1 = -1;
    uint64_t out_va = sg.out_va;
    bool out_f32 = (sg.out_f32 != 0u);
    const int ldo = static_cast<int>(sg.ldo);
    if constexpr (SplitK) {
        const int z = static_cast<int>(blockIdx.y);
        const int nk_total = (K + P::BK - 1) / P::BK;
        kir_split_k_range(nk_total, static_cast<int>(gridDim.y), z, kt0, kt1);
        out_va = sg.out_va + static_cast<uint64_t>(z) * static_cast<uint64_t>(M) * static_cast<uint64_t>(ldo) * sizeof(float);
        out_f32 = true;
    }

    const KirDenseStoreEpilogue ep{
        reinterpret_cast<G_PTR(float)>(out_va),
        reinterpret_cast<G_PTR(uint16_t)>(out_va),
        ldo,
        out_f32,
    };
    kir_dense_gemm_run<P, true>(
        M, N, K, static_cast<int>(sg.ldx), K, tm, tn, sg.x_va, sg.w_va, ep, kt0, kt1);
}

__device__ __forceinline__ void kir_dense_gemm_sk_reduce_run(const DenseGemmSkReduceArgs& args) {
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    if (m >= args.m_tokens) return;

    G_CPTR(float) part = reinterpret_cast<G_CPTR(float)>(args.partial_va);
    const uint64_t plane_stride = static_cast<uint64_t>(args.m_tokens) * args.n_rows;

    if (args.pad == 1u && (args.n_rows & 3u) == 0u && (args.ldo & 3u) == 0u &&
        ((args.partial_va | args.out_va) & 15ull) == 0ull) {
        const uint32_t col = (static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x)) * 4u;
        if (col >= args.n_rows) return;
        const uint64_t elem_off = static_cast<uint64_t>(m) * args.n_rows + col;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t z = 0u; z < args.split_k; ++z) {
            const float4 pv = *reinterpret_cast<G_CPTR(float4)>(part + static_cast<uint64_t>(z) * plane_stride + elem_off);
            acc.x += pv.x;
            acc.y += pv.y;
            acc.z += pv.z;
            acc.w += pv.w;
        }
        if (args.apply_silu_scale != 0u) {
            acc.x = kir_silu_round_f16(acc.x, args.inv_scale);
            acc.y = kir_silu_round_f16(acc.y, args.inv_scale);
            acc.z = kir_silu_round_f16(acc.z, args.inv_scale);
            acc.w = kir_silu_round_f16(acc.w, args.inv_scale);
        }
        const uint64_t out_off = static_cast<uint64_t>(m) * args.ldo + col;
        if (args.out_f32 != 0u) {
            *reinterpret_cast<G_PTR(float4)>(reinterpret_cast<G_PTR(float)>(args.out_va) + out_off) = acc;
        } else {
            const uint32_t p0 = hix2_pack_h2_bits(acc.x, acc.y);
            const uint32_t p1 = hix2_pack_h2_bits(acc.z, acc.w);
            *reinterpret_cast<G_PTR(uint2)>(reinterpret_cast<G_PTR(uint16_t)>(args.out_va) + out_off) = make_uint2(p0, p1);
        }
        return;
    }

    const uint32_t col = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (col >= args.n_rows) return;
    const uint64_t elem_off = static_cast<uint64_t>(m) * args.n_rows + col;
    float acc = 0.0f;
    for (uint32_t z = 0u; z < args.split_k; ++z) {
        acc += part[static_cast<uint64_t>(z) * plane_stride + elem_off];
    }
    if (args.apply_silu_scale != 0u) acc = kir_silu_round_f16(acc, args.inv_scale);

    const uint64_t out_off = static_cast<uint64_t>(m) * args.ldo + col;
    if (args.out_f32 != 0u) {
        reinterpret_cast<G_PTR(float)>(args.out_va)[out_off] = acc;
    } else {
        reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[out_off] = hix2_f2h_bits(acc);
    }
}

} // namespace hix2_kir
