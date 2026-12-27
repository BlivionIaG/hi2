#pragma once
// HIX2-KIR Quantized Decoder Templates (shared split-K reduce and unrot helpers).

#include "hix2_fwht.h"
#include "hix2_hi4_codec.h"
#include "hix2_kir_sched.h"

namespace hix2_kir {

// ---------------------------------------------------------------------------
// Shared quant kernel helpers (dedup HI2 v5/v6 and HI4 wrappers)
// ---------------------------------------------------------------------------

// Split-K partial reduction shared by HI2 v5 (int32 partials, mandatory scales)
// and HI2 v6 (float partials, optional null scales). Both share the same
// `Hix2V5SplitKReduceArgs` layout.
template <typename ArgsT, bool Int32Partial, bool NullSafeScales>
__device__ __forceinline__ void kir_splitk_reduce_impl(const ArgsT& args) {
    const uint32_t row = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    if (row >= args.r_total || m >= args.m_tokens) return;
    const uint64_t plane_stride = static_cast<uint64_t>(args.m_tokens) * args.r_total;
    const uint64_t elem_off = static_cast<uint64_t>(m) * args.r_total + row;

    if constexpr (Int32Partial) {
        G_CPTR(int32_t) part = reinterpret_cast<G_CPTR(int32_t)>(args.partial_va);
        int32_t acc = 0;
        for (uint32_t z = 0u; z < args.split_k; ++z) {
            acc += part[static_cast<uint64_t>(z) * plane_stride + elem_off];
        }
        const float rs = reinterpret_cast<G_CPTR(float)>(args.row_scale_va)[row];
        const float xm = reinterpret_cast<G_CPTR(float)>(args.x_sc_va)[m];
        const uint64_t out_off = static_cast<uint64_t>(m) * args.out_stride + row;
        if (args.out_f32 != 0u) {
            reinterpret_cast<G_PTR(float)>(args.out_va)[out_off] = static_cast<float>(acc) * (rs * xm);
        } else {
            float prod = static_cast<float>(acc) * (rs * xm);
            asm volatile("" : "+v"(prod));
            reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[out_off] = hix2_f2h_bits(prod);
        }
    } else {
        G_CPTR(float) part = reinterpret_cast<G_CPTR(float)>(args.partial_va);
        float acc = 0.0f;
        for (uint32_t z = 0u; z < args.split_k; ++z) {
            acc += part[static_cast<uint64_t>(z) * plane_stride + elem_off];
        }
        const float rs = NullSafeScales
            ? ((args.row_scale_va != 0ull) ? reinterpret_cast<G_CPTR(float)>(args.row_scale_va)[row] : 1.0f)
            : reinterpret_cast<G_CPTR(float)>(args.row_scale_va)[row];
        const float xm = NullSafeScales
            ? ((args.x_sc_va != 0ull) ? reinterpret_cast<G_CPTR(float)>(args.x_sc_va)[m] : 1.0f)
            : reinterpret_cast<G_CPTR(float)>(args.x_sc_va)[m];
        const uint64_t out_off = static_cast<uint64_t>(m) * args.out_stride + row;
        float prod = acc * (rs * xm);
        asm volatile("" : "+v"(prod));
        if (args.out_f32 != 0u) {
            reinterpret_cast<G_PTR(float)>(args.out_va)[out_off] = prod;
        } else {
            reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[out_off] = hix2_f2h_bits(prod);
        }
    }
}

// Shared 128-column output unrotation (D_out * H_128), 0 LDS, supports in-place.
// HasRowScale=false preserves HI2 v5's no-row-scale path; HasRowScale=true adds
// the optional HI2 v6 per-column row-scale multiply when row_scale != nullptr.
template <bool HasRowScale>
__device__ __forceinline__ void kir_unrot_out_128_tile(
    uint64_t in_va,
    uint64_t out_va,
    G_CPTR(float) row_scale,
    uint64_t off,
    uint32_t tile_col,
    uint32_t row_off,
    uint32_t seed,
    uint32_t is_f32,
    uint32_t lane) {
    float a[4];
    if (is_f32 != 0u) {
        const float4 iv = *reinterpret_cast<G_CPTR(float4)>(reinterpret_cast<G_CPTR(float)>(in_va) + off);
        a[0] = iv.x;
        a[1] = iv.y;
        a[2] = iv.z;
        a[3] = iv.w;
    } else {
        const uint2 iv = *reinterpret_cast<G_CPTR(uint2)>(reinterpret_cast<G_CPTR(uint16_t)>(in_va) + off);
        const uint16_t* ih = reinterpret_cast<const uint16_t*>(&iv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) a[i] = hix2_h_bits2f(ih[i]);
    }

    hix2_fwht128_wave32_regs(a, lane);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        a[i] *= hix2_rademacher_sign(seed, row_off + tile_col + static_cast<uint32_t>(i));
    }
    if constexpr (HasRowScale) {
        if (row_scale != nullptr) {
            const float4 rs = *reinterpret_cast<G_CPTR(float4)>(row_scale + tile_col);
            a[0] *= rs.x;
            a[1] *= rs.y;
            a[2] *= rs.z;
            a[3] *= rs.w;
        }
    }

    if (is_f32 != 0u) {
        *reinterpret_cast<G_PTR(float4)>(reinterpret_cast<G_PTR(float)>(out_va) + off) =
            make_float4(a[0], a[1], a[2], a[3]);
    } else {
        const uint32_t lo = hix2_pack_h2_bits(a[0], a[1]);
        const uint32_t hi = hix2_pack_h2_bits(a[2], a[3]);
        *reinterpret_cast<G_PTR(uint2)>(reinterpret_cast<G_PTR(uint16_t)>(out_va) + off) = make_uint2(lo, hi);
    }
}

template <uint32_t CtaSk, uint32_t N>
__device__ __forceinline__ void kir_v5_cta_sk_reduce_core(
    uint32_t tid,
    uint32_t sub_tid,
    uint32_t sk_idx,
    uint32_t count,
    int32_t (&acc)[N]) {
    __shared__ int32_t s_red[N][CtaSk * 64u];
    #pragma unroll
    for (uint32_t m = 0u; m < N; ++m) {
        if (m < count) s_red[m][tid] = acc[m];
    }
    __syncthreads();
    if (sk_idx == 0u) {
        #pragma unroll
        for (uint32_t m = 0u; m < N; ++m) {
            if (m < count) {
                if constexpr (CtaSk == 4u) {
                    acc[m] += s_red[m][64u + sub_tid] + s_red[m][128u + sub_tid] + s_red[m][192u + sub_tid];
                } else {
                    acc[m] += s_red[m][64u + sub_tid];
                }
            }
        }
    }
}

template <uint32_t CtaSk>
__device__ __forceinline__ void kir_v5_cta_sk_reduce(
    uint32_t tid,
    uint32_t sub_tid,
    uint32_t sk_idx,
    uint32_t n_m,
    int32_t& acc0,
    int32_t& acc1,
    int32_t& acc2,
    int32_t& acc3) {
    int32_t acc[4] = { acc0, acc1, acc2, acc3 };
    kir_v5_cta_sk_reduce_core<CtaSk, 4u>(tid, sub_tid, sk_idx, n_m, acc);
    acc0 = acc[0];
    acc1 = acc[1];
    acc2 = acc[2];
    acc3 = acc[3];
}

template <uint32_t CtaSk>
__device__ __forceinline__ void kir_v5_cta_sk_reduce(
    uint32_t tid,
    uint32_t sub_tid,
    uint32_t sk_idx,
    uint32_t count,
    int32_t (&acc)[8]) {
    kir_v5_cta_sk_reduce_core<CtaSk, 8u>(tid, sub_tid, sk_idx, count, acc);
}

} // namespace hix2_kir
