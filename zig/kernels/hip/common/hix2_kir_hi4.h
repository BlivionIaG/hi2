#pragma once
// HIX2-KIR HI4 prefill tile.
//
// LDS-staged W4A4 GEMM: BM=64 tokens x BN=128 rows per block, 256 threads.
// wave = 8-token group, lane = one of 32 row lanes. Each thread owns 8 tokens x
// 4 rows (lane, lane+32, lane+64, lane+96) and keeps 32 dot8 accumulators.
// Each K chunk stages int4 weight/activation words and the g32 scale, sum and
// asymmetric activation terms in shared memory; the inner loop is dot8 only.
#include "hix2_kir_quant.h"
#include "hix2_kir_sched.h"
#include "hix2_rdna.h"

namespace hix2_kir {

__device__ __forceinline__ void kir_hi4_gemm_bm64(const Hix2Hi4GemvArgs& p) {
    if (p.group != 32u) return;
    constexpr uint32_t BM = 64u;
    constexpr uint32_t BN = 128u;
    constexpr uint32_t CH = 16u;   // words per K chunk (=4 g32 groups)
    constexpr uint32_t CG = 4u;    // groups per chunk
    constexpr uint32_t WPAD = 17u;
    constexpr uint32_t APAD = 17u;
    __shared__ uint32_t sw[BN * WPAD];
    __shared__ uint32_t sa[BM * APAD];
    __shared__ float sws[BN * CG];
    __shared__ int ssq[BN * CG];
    __shared__ float sas[BM * CG];
    __shared__ float szp[BM * CG];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t tok0 = static_cast<uint32_t>(blockIdx.y) * BM;
    const uint32_t row0 = static_cast<uint32_t>(blockIdx.x) * BN;
    if (tok0 >= p.m_tokens) return;
    const uint32_t groups = p.k_cols / 32u;
    const uint32_t k_words = p.k_cols >> 3;
    G_CPTR(uint32_t) wq = (G_CPTR(uint32_t))p.wq_va;
    G_CPTR(uint32_t) aq = (G_CPTR(uint32_t))p.aq_va;
    G_CPTR(uint16_t) s1 = (G_CPTR(uint16_t))p.s1_va;
    G_CPTR(unsigned char) s2 = (G_CPTR(unsigned char))p.s2_va;
    G_CPTR(int) sumq = (G_CPTR(int))p.sumq_va;
    G_CPTR(float) sa_g = (G_CPTR(float))p.sa_va;
    G_CPTR(float) zp_g = (G_CPTR(float))p.zp_va;

    float acc[8][4];
    #pragma unroll
    for (uint32_t t = 0; t < 8u; ++t)
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) acc[t][i] = 0.0f;

    for (uint32_t k0 = 0; k0 < k_words; k0 += CH) {
        for (uint32_t idx = tid; idx < BN * CH; idx += 256u) {
            const uint32_t lr = idx / CH;
            const uint32_t cw = idx - lr * CH;
            const uint32_t row = row0 + lr;
            uint32_t v = 0u;
            if (row < p.n_rows && k0 + cw < k_words) v = wq[row * k_words + k0 + cw];
            sw[lr * WPAD + cw] = v;
        }
        for (uint32_t idx = tid; idx < BM * CH; idx += 256u) {
            const uint32_t lt = idx / CH;
            const uint32_t cw = idx - lt * CH;
            const uint32_t tok = tok0 + lt;
            uint32_t v = 0u;
            if (tok < p.m_tokens && k0 + cw < k_words) v = aq[tok * k_words + k0 + cw];
            sa[lt * APAD + cw] = v;
        }
        for (uint32_t idx = tid; idx < BN * CG; idx += 256u) {
            const uint32_t lr = idx / CG;
            const uint32_t gg = idx - lr * CG;
            const uint32_t row = row0 + lr;
            const uint32_t g = k0 / 4u + gg;
            float ws = 0.0f;
            int sq = 0;
            if (row < p.n_rows && g < groups) {
                ws = hix2_h_bits2f(s1[row]) * hi4_e4m3_to_f32(s2[row * groups + g]);
                sq = sumq[row * groups + g];
            }
            sws[lr * CG + gg] = ws;
            ssq[lr * CG + gg] = sq;
        }
        for (uint32_t idx = tid; idx < BM * CG; idx += 256u) {
            const uint32_t lt = idx / CG;
            const uint32_t gg = idx - lt * CG;
            const uint32_t tok = tok0 + lt;
            const uint32_t g = k0 / 4u + gg;
            float as = 0.0f, az = 0.0f;
            if (tok < p.m_tokens && g < groups) {
                as = sa_g[tok * groups + g];
                az = zp_g[tok * groups + g];
            }
            sas[lt * CG + gg] = as;
            szp[lt * CG + gg] = az;
        }
        __syncthreads();

        const uint32_t ng = (k_words - k0 >= CH) ? CG : ((k_words - k0) / 4u);
        for (uint32_t gl = 0; gl < ng; ++gl) {
            const uint32_t aw = gl * 4u;
            float as[8], az[8];
            #pragma unroll
            for (uint32_t t = 0; t < 8u; ++t) {
                const uint32_t lt = wave * 8u + t;
                as[t] = sas[lt * CG + gl];
                az[t] = szp[lt * CG + gl];
            }
            #pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) {
                const uint32_t lr = lane + i * 32u;
                if (row0 + lr >= p.n_rows) continue;
                const uint32_t wb = lr * WPAD + aw;
                const u32x4 wv = u32x4{sw[wb], sw[wb + 1u], sw[wb + 2u], sw[wb + 3u]};
                const float ws = sws[lr * CG + gl];
                const float sq = static_cast<float>(ssq[lr * CG + gl]);
                #pragma unroll
                for (uint32_t t = 0; t < 8u; ++t) {
                    const uint32_t ab = (wave * 8u + t) * APAD + aw;
                    int d = 0;
                    d = hi4_dot8(sa[ab], wv[0], d);
                    d = hi4_dot8(sa[ab + 1u], wv[1], d);
                    d = hi4_dot8(sa[ab + 2u], wv[2], d);
                    d = hi4_dot8(sa[ab + 3u], wv[3], d);
                    acc[t][i] = fmaf(ws * as[t], static_cast<float>(d), acc[t][i] + ws * az[t] * sq);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t t = 0; t < 8u; ++t) {
        const uint32_t tok = tok0 + wave * 8u + t;
        if (tok >= p.m_tokens) continue;
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            const uint32_t row = row0 + lane + i * 32u;
            if (row >= p.n_rows) continue;
            const uint64_t off = static_cast<uint64_t>(tok) * p.ldo + row;
            if (p.out_f32 != 0u) ((G_PTR(float))p.out_va)[off] = acc[t][i];
            else ((G_PTR(uint16_t))p.out_va)[off] = hix2_f2h_bits(acc[t][i]);
        }
    }
}

} // namespace hix2_kir
