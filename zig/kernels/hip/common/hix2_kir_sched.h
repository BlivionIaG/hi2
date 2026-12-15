#pragma once
// HIX2-KIR Header-Only Scheduling, Buffer Load, Rasterization & Double-Buffer Primitives

#include "hix2_arch_spec.h"
#include "hix2_common.h"

namespace hix2_kir {

using u32x2 = uint32_t __attribute__((ext_vector_type(2)));
using u32x4 = uint32_t __attribute__((ext_vector_type(4)));

template <
    int BM_,
    int BN_,
    int BK_,
    int TM_,
    int TN_,
    int NBUF_,
    int PAD_,
    int RAST_,
    bool SWZ_,
    int BROT_,
    int SRP_OVERRIDE_ = 0>
struct KirTileSchedule {
    static constexpr int BM = BM_;
    static constexpr int BN = BN_;
    static constexpr int BK = BK_;
    static constexpr int TM = TM_;
    static constexpr int TN = TN_;
    static constexpr int NBUF = NBUF_;
    static constexpr int PAD = PAD_;
    static constexpr int RAST = RAST_;
    static constexpr bool SWZ = SWZ_;
    static constexpr int BROT = BROT_;

    static constexpr int TX = BN / TN;
    static constexpr int TY = BM / TM;
    static constexpr int T = TX * TY;
    static constexpr int WAVES = T / kTargetArch.wave_size;
    static constexpr int MWAVES = (WAVES == 8 && BM >= BN) ? 4 : 2;
    static constexpr int NWAVES = WAVES / MWAVES;
    static constexpr int WM = (BM / MWAVES) / 16;
    static constexpr int WN = (BN / NWAVES) / 16;

    static constexpr int LD = BK + PAD;
    static constexpr int CH = 8;
    static constexpr int CPR = BK / CH;
    static constexpr int A_CHUNKS = BM * CPR;
    static constexpr int B_CHUNKS = BN * CPR;
    static constexpr int A_PER_T = (A_CHUNKS + T - 1) / T;
    static constexpr int B_PER_T = (B_CHUNKS + T - 1) / T;
    static constexpr int A_LDS = BM * LD;
    static constexpr int B_LDS = BN * LD;
    static constexpr int STAGE = A_LDS + B_LDS;
    static constexpr int KSTEP = (SRP_OVERRIDE_ > 0) ? 8 : 4;
    static constexpr int ND = KSTEP / 2;
    static constexpr int SRP = (SRP_OVERRIDE_ > 0) ? SRP_OVERRIDE_ : ((CPR <= 8) ? (8 / CPR) : 1);
    static constexpr int LDS_BYTES = NBUF * STAGE * 2;

    static_assert(!SWZ || (PAD == 0 && (CPR == 2 || CPR == 4 || CPR == 8) && (TX % 8 == 0) && (TY % 8 == 0)), "SWZ constraints");
    static_assert((BK % KSTEP == 0) && (BK % CH == 0) && (LD % 8 == 0), "BK/LD alignment");
    static_assert((BM % TM == 0) && (BN % TN == 0), "tile divisibility");
    static_assert(T >= 32 && T <= 1024 && (T % kTargetArch.wave_size == 0), "Wave32 block size");
    static_assert(WAVES == 4 || WAVES == 8, "Wave32 count must be 4 or 8");
    static_assert(NBUF == 1 || NBUF == 2, "NBUF");
    static_assert(LDS_BYTES <= kTargetArch.lds_per_cu_bytes, "LDS exceeds arch budget");

    __device__ __forceinline__ static int store_off(int r, int kcc) {
        if constexpr (SWZ) {
            return r * LD * 2 + ((kcc ^ ((r / SRP) & (CPR - 1))) << 4);
        } else {
            return (r * LD + kcc * CH) * 2;
        }
    }

    __device__ __forceinline__ static int frag_off(int kk, int sw) {
        if constexpr (SWZ) {
            return (((kk >> 3) ^ sw) << 4) + ((kk & 7) << 1);
        } else {
            return kk * 2;
        }
    }
};

template <int RAST>
__device__ __forceinline__ void kir_rasterize_tile(int lb, int ntm, int ntn, int& tm, int& tn) {
    if constexpr (RAST == 0) {
        tn = lb % ntn;
        tm = lb / ntn;
    } else {
        const int per_group = RAST * ntn;
        const int group = lb / per_group;
        const int first_m = group * RAST;
        const int rem = ntm - first_m;
        const int gsz = (rem < RAST) ? rem : RAST;
        const int in_grp = lb % per_group;
        tm = first_m + (in_grp % gsz);
        tn = in_grp / gsz;
    }
}

__device__ __forceinline__ void kir_split_k_range(int nk_total, int split_k, int z, int& kt0, int& kt1) {
    kt0 = (z * nk_total) / split_k;
    kt1 = ((z + 1) * nk_total) / split_k;
}

__device__ __forceinline__ __amdgpu_buffer_rsrc_t kir_make_buffer_rsrc(uint64_t va, uint32_t size_bytes) {
    return __builtin_amdgcn_make_buffer_rsrc(
        const_cast<void*>(reinterpret_cast<const void*>(va)),
        static_cast<short>(0),
        static_cast<int>(size_bytes),
        0x31014000);
}

template <int Aux = 0>
__device__ __forceinline__ u32x4 kir_buffer_load_b128(
    const __amdgpu_buffer_rsrc_t& rsrc,
    uint32_t voff,
    uint32_t soff,
    bool valid) {
    const u32x4 q = __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff, soff, Aux);
    return valid ? q : u32x4{0u, 0u, 0u, 0u};
}

template <class P, int AuxA = 0, int AuxB = 0, bool KTailed = true>
__device__ __forceinline__ void kir_load_tile_ab(
    const __amdgpu_buffer_rsrc_t& rsa,
    const __amdgpu_buffer_rsrc_t& rsb,
    const uint32_t (&aoff)[P::A_PER_T],
    const uint32_t (&boff)[P::B_PER_T],
    u32x4 (&ra)[P::A_PER_T],
    u32x4 (&rb)[P::B_PER_T],
    int tid,
    int kt,
    int K,
    bool k_tail) {
    const uint32_t kb = static_cast<uint32_t>(kt * P::BK * 2);
    #pragma unroll
    for (int v = 0; v < P::A_PER_T; ++v) {
        if (P::A_PER_T * P::T == P::A_CHUNKS || tid + v * P::T < P::A_CHUNKS) {
            const int kc = ((tid + v * P::T) % P::CPR) * P::CH;
            const bool ok = !KTailed || !k_tail || (kt * P::BK + kc < K);
            ra[v] = kir_buffer_load_b128<AuxA>(rsa, aoff[v], kb, ok);
        }
    }
    #pragma unroll
    for (int v = 0; v < P::B_PER_T; ++v) {
        if (P::B_PER_T * P::T == P::B_CHUNKS || tid + v * P::T < P::B_CHUNKS) {
            const int kc = ((tid + v * P::T) % P::CPR) * P::CH;
            const bool ok = !KTailed || !k_tail || (kt * P::BK + kc < K);
            rb[v] = kir_buffer_load_b128<AuxB>(rsb, boff[v], kb, ok);
        }
    }
}

template <class P>
__device__ __forceinline__ void kir_store_tile_ab_lds(
    char* lds_base,
    int buf,
    const u32x4 (&ra)[P::A_PER_T],
    const u32x4 (&rb)[P::B_PER_T],
    int tid) {
    char* as = lds_base + buf * P::STAGE * 2;
    char* bs = as + P::A_LDS * 2;
    #pragma unroll
    for (int v = 0; v < P::A_PER_T; ++v) {
        const int c = tid + v * P::T;
        if (P::A_PER_T * P::T == P::A_CHUNKS || c < P::A_CHUNKS) {
            *reinterpret_cast<u32x4*>(as + P::store_off(c / P::CPR, c % P::CPR)) = ra[v];
        }
    }
    #pragma unroll
    for (int v = 0; v < P::B_PER_T; ++v) {
        const int c = tid + v * P::T;
        if (P::B_PER_T * P::T == P::B_CHUNKS || c < P::B_CHUNKS) {
            char* dst = bs + P::store_off(c / P::CPR, c % P::CPR);
#if defined(HIX2_RDNA3)
            *reinterpret_cast<u32x4*>(dst) = rb[v];
#else
            if constexpr (P::BROT == 0) {
                *reinterpret_cast<u32x4*>(dst) = rb[v];
            } else {
                const u32x4 q = rb[v];
                *reinterpret_cast<u32x4*>(dst) = u32x4{q[1], q[0], q[3], q[2]};
            }
#endif
        }
    }
}

template <int BM, int NBUF, class GLoadFn, class LStoreFn, class ComputeFn>
__device__ __forceinline__ void kir_run_k_loop(
    int kt0,
    int kt1,
    GLoadFn&& gload,
    LStoreFn&& lstore,
    ComputeFn&& compute) {
    if constexpr (NBUF == 2) {
        if (kt0 >= kt1) return;
        gload(kt0);
        lstore(0);
        __syncthreads();
        int kt = kt0;
        if constexpr (BM >= 128) {
            for (; kt + 1 < kt1; kt += 2) {
                gload(kt + 1);
                compute(0);
                lstore(1);
                __syncthreads();
                if (kt + 2 < kt1) gload(kt + 2);
                compute(1);
                if (kt + 2 < kt1) lstore(0);
                __syncthreads();
            }
            if (kt < kt1) compute(0);
        } else {
            for (; kt + 2 < kt1; kt += 2) {
                gload(kt + 1);
                compute(0);
                lstore(1);
                __syncthreads();
                gload(kt + 2);
                compute(1);
                lstore(0);
                __syncthreads();
            }
            if (kt + 1 < kt1) {
                gload(kt + 1);
                compute(0);
                lstore(1);
                __syncthreads();
                compute(1);
            } else {
                compute(0);
            }
        }
    } else {
        for (int kt = kt0; kt < kt1; ++kt) {
            gload(kt);
            lstore(0);
            __syncthreads();
            compute(0);
            if (kt + 1 < kt1) __syncthreads();
        }
    }
}

} // namespace hix2_kir
