#pragma once
// HIX2-KIR Header-Only Unified MMA Tile (RDNA2 v_dot2_f32_f16 / RDNA3+ v_wmma_f32_16x16x16_f16)

#include "hix2_kir_sched.h"
#include "hix2_wmma.h"

namespace hix2_kir {

template <class P, bool LowRegA = false>
struct KirMmaTile {
#if defined(HIX2_RDNA3)
    hix2_f32x8 acc[P::WM][P::WN];

    __device__ __forceinline__ void zero() {
        #pragma unroll
        for (int mi = 0; mi < P::WM; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < P::WN; ++ni) {
                acc[mi][ni] = hix2_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
            }
        }
    }

    __device__ __forceinline__ void compute_stage(
        const char* as,
        const char* bs,
        int wm,
        int wn,
        int l16,
        int,
        int,
        int,
        int) {
        const int m_base = wm * (P::BM / P::MWAVES) + l16;
        const int n_base = wn * (P::BN / P::NWAVES) + l16;
        #pragma unroll 1
        for (int kk = 0; kk < P::BK; kk += 16) {
            const int kcc = kk >> 3;
            hix2_f16x16 af[P::WM];
            #pragma unroll
            for (int mi = 0; mi < P::WM; ++mi) {
                const int r = m_base + mi * 16;
                const v4u32 lo = *reinterpret_cast<const v4u32*>(as + P::store_off(r, kcc));
                const v4u32 hi = *reinterpret_cast<const v4u32*>(as + P::store_off(r, kcc + 1));
                af[mi] = hix2_wmma_pack_f16x16(lo, hi);
            }
            #pragma unroll
            for (int ni = 0; ni < P::WN; ++ni) {
                const int r = n_base + ni * 16;
                const v4u32 lo = *reinterpret_cast<const v4u32*>(bs + P::store_off(r, kcc));
                const v4u32 hi = *reinterpret_cast<const v4u32*>(bs + P::store_off(r, kcc + 1));
                const hix2_f16x16 bf = hix2_wmma_pack_f16x16(lo, hi);
                #pragma unroll
                for (int mi = 0; mi < P::WM; ++mi) {
                    acc[mi][ni] = hix2_wmma_f32_f16(af[mi], bf, acc[mi][ni]);
                }
            }
        }
    }

    template <class Epilogue>
    __device__ __forceinline__ void emit_outputs(
        int M,
        int N,
        int m0,
        int n0,
        int wm,
        int wn,
        int lane,
        int,
        int,
        const Epilogue& ep) const {
        const int c_row_base = m0 + wm * (P::BM / P::MWAVES);
        const int c_col_base = n0 + wn * (P::BN / P::NWAVES) + hix2_wmma_col(lane);
        typename Epilogue::ColData cd[P::WN];
        #pragma unroll
        for (int ni = 0; ni < P::WN; ++ni) {
            cd[ni] = ep.load_col(c_col_base + ni * 16, N);
        }
        #pragma unroll
        for (int ni = 0; ni < P::WN; ++ni) {
            const int col = c_col_base + ni * 16;
            if (col < N) {
                #pragma unroll
                for (int mi = 0; mi < P::WM; ++mi) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int row = c_row_base + mi * 16 + hix2_wmma_row(lane, i);
                        if (row < M) ep.store(row, col, acc[mi][ni][i], cd[ni]);
                    }
                }
            }
        }
    }

    template <class Fn>
    __device__ __forceinline__ void for_each_elem(
        int M,
        int N,
        int m0,
        int n0,
        int wm,
        int wn,
        int lane,
        int,
        int,
        Fn&& fn) {
        const int c_row_base = m0 + wm * (P::BM / P::MWAVES);
        const int c_col_base = n0 + wn * (P::BN / P::NWAVES) + hix2_wmma_col(lane);
        #pragma unroll
        for (int ni = 0; ni < P::WN; ++ni) {
            const int col = c_col_base + ni * 16;
            if (col < N) {
                #pragma unroll
                for (int mi = 0; mi < P::WM; ++mi) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int row = c_row_base + mi * 16 + hix2_wmma_row(lane, i);
                        if (row < M) fn(row, col, acc[mi][ni][i]);
                    }
                }
            }
        }
    }

    template <class Fn>
    __device__ __forceinline__ void for_each_with(
        KirMmaTile& other,
        int M,
        int N,
        int m0,
        int n0,
        int wm,
        int wn,
        int lane,
        int,
        int,
        Fn&& fn) {
        const int c_row_base = m0 + wm * (P::BM / P::MWAVES);
        const int c_col_base = n0 + wn * (P::BN / P::NWAVES) + hix2_wmma_col(lane);
        #pragma unroll
        for (int ni = 0; ni < P::WN; ++ni) {
            const int col = c_col_base + ni * 16;
            if (col < N) {
                #pragma unroll
                for (int mi = 0; mi < P::WM; ++mi) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int row = c_row_base + mi * 16 + hix2_wmma_row(lane, i);
                        if (row < M) {
                            other.acc[mi][ni][i] = fn(row, col, acc[mi][ni][i], other.acc[mi][ni][i]);
                        }
                    }
                }
            }
        }
    }
#else
    using Frag = uint32_t __attribute__((ext_vector_type(P::ND)));
    float acc[P::TM][P::TN];

    __device__ __forceinline__ void zero() {
        #pragma unroll
        for (int i = 0; i < P::TM; ++i) {
            #pragma unroll
            for (int j = 0; j < P::TN; ++j) acc[i][j] = 0.0f;
        }
    }

    __device__ __forceinline__ void compute_stage(
        const char* as,
        const char* bs,
        int,
        int,
        int,
        int ty,
        int tx,
        int swa,
        int swb) {
        #pragma unroll 1
        for (int kk = 0; kk < P::BK; kk += P::KSTEP) {
            if constexpr (LowRegA && P::BM <= 32) {
                Frag bf[P::TN];
                #pragma unroll
                for (int j = 0; j < P::TN; ++j) {
                    bf[j] = *reinterpret_cast<const Frag*>(bs + (tx + P::TX * j) * P::LD * 2 + P::frag_off(kk, swb));
                }
                #pragma unroll
                for (int i = 0; i < P::TM; ++i) {
                    const Frag af = *reinterpret_cast<const Frag*>(as + (ty + P::TY * i) * P::LD * 2 + P::frag_off(kk, swa));
                    #pragma unroll
                    for (int j = 0; j < P::TN; ++j) {
                        #pragma unroll
                        for (int t = 0; t < P::ND; ++t) {
                            acc[i][j] = hix2_dot2_u32(
                                af[t],
                                bf[j][P::BROT ? ((P::ND == 2) ? (1 - t) : (t ^ 1)) : t],
                                acc[i][j]);
                        }
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            } else {
                Frag af[P::TM], bf[P::TN];
                #pragma unroll
                for (int i = 0; i < P::TM; ++i) {
                    af[i] = *reinterpret_cast<const Frag*>(as + (ty + P::TY * i) * P::LD * 2 + P::frag_off(kk, swa));
                }
                #pragma unroll
                for (int j = 0; j < P::TN; ++j) {
                    bf[j] = *reinterpret_cast<const Frag*>(bs + (tx + P::TX * j) * P::LD * 2 + P::frag_off(kk, swb));
                }
                #pragma unroll
                for (int i = 0; i < P::TM; ++i) {
                    #pragma unroll
                    for (int j = 0; j < P::TN; ++j) {
                        #pragma unroll
                        for (int t = 0; t < P::ND; ++t) {
                            acc[i][j] = hix2_dot2_u32(
                                af[i][t],
                                bf[j][P::BROT ? ((P::ND == 2) ? (1 - t) : (t ^ 1)) : t],
                                acc[i][j]);
                        }
                    }
                }
            }
        }
    }

    template <class Epilogue>
    __device__ __forceinline__ void emit_outputs(
        int M,
        int N,
        int m0,
        int n0,
        int,
        int,
        int,
        int tx,
        int ty,
        const Epilogue& ep) const {
        typename Epilogue::ColData cd[P::TN];
        #pragma unroll
        for (int j = 0; j < P::TN; ++j) cd[j] = ep.load_col(n0 + tx + P::TX * j, N);

        #pragma unroll
        for (int i = 0; i < P::TM; ++i) {
            const int row = m0 + ty + P::TY * i;
            if (row < M) {
                #pragma unroll
                for (int j = 0; j < P::TN; ++j) {
                    const int col = n0 + tx + P::TX * j;
                    if (col < N) ep.store(row, col, acc[i][j], cd[j]);
                }
            }
        }
    }

    template <class Fn>
    __device__ __forceinline__ void for_each_elem(
        int M,
        int N,
        int m0,
        int n0,
        int,
        int,
        int,
        int tx,
        int ty,
        Fn&& fn) {
        #pragma unroll
        for (int i = 0; i < P::TM; ++i) {
            const int row = m0 + ty + P::TY * i;
            if (row < M) {
                #pragma unroll
                for (int j = 0; j < P::TN; ++j) {
                    const int col = n0 + tx + P::TX * j;
                    if (col < N) fn(row, col, acc[i][j]);
                }
            }
        }
    }

    template <class Fn>
    __device__ __forceinline__ void for_each_with(
        KirMmaTile& other,
        int M,
        int N,
        int m0,
        int n0,
        int,
        int,
        int,
        int tx,
        int ty,
        Fn&& fn) {
        #pragma unroll
        for (int i = 0; i < P::TM; ++i) {
            const int row = m0 + ty + P::TY * i;
            if (row < M) {
                #pragma unroll
                for (int j = 0; j < P::TN; ++j) {
                    const int col = n0 + tx + P::TX * j;
                    if (col < N) {
                        other.acc[i][j] = fn(row, col, acc[i][j], other.acc[i][j]);
                    }
                }
            }
        }
    }
#endif
};

} // namespace hix2_kir
