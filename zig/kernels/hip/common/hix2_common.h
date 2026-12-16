#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#include "hix2_rdna.h"

static constexpr int HIX2_WAVE_SIZE = 32;

#ifndef HIX2_LOG2E
#define HIX2_LOG2E 1.44269504088896340736f
#endif

using v2h = __fp16 __attribute__((ext_vector_type(2)));
using v4u32 = uint32_t __attribute__((ext_vector_type(4)));
using f32x4 = float __attribute__((ext_vector_type(4)));

__device__ __forceinline__ v2h hix2_as_v2h(uint32_t x) {
    return __builtin_bit_cast(v2h, x);
}

__device__ __forceinline__ uint16_t hix2_f2h_bits(float v) {
    return __builtin_bit_cast(uint16_t, __float2half_rn(v));
}

__device__ __forceinline__ float hix2_h_bits2f(uint16_t b) {
    return __half2float(__builtin_bit_cast(__half, b));
}

__device__ __forceinline__ float hix2_round_f16_f(float v) {
    return hix2_h_bits2f(hix2_f2h_bits(v));
}

__device__ __forceinline__ uint32_t hix2_pack_h2_bits(float lo, float hi) {
    return static_cast<uint32_t>(hix2_f2h_bits(lo)) |
           (static_cast<uint32_t>(hix2_f2h_bits(hi)) << 16);
}

__device__ __forceinline__ void hix2_unpack_h2_word(uint32_t word, float& lo, float& hi) {
    lo = hix2_h_bits2f(static_cast<uint16_t>(word & 0xFFFFu));
    hi = hix2_h_bits2f(static_cast<uint16_t>(word >> 16));
}

__device__ __forceinline__ uint16_t hix2_f2bf16_rtne_bits(float v) {
    uint32_t bits = __builtin_bit_cast(uint32_t, v);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

template <int Mask>
__device__ __forceinline__ float hix2_shfl_xor_f32(float v) {
    return __builtin_bit_cast(
        float,
        __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), (Mask << 10) | 0x1F));
}

template <int Mask>
__device__ __forceinline__ int hix2_shfl_xor_i32(int v) {
    return __builtin_amdgcn_ds_swizzle(v, (Mask << 10) | 0x1F);
}

template <int Mask>
__device__ __forceinline__ uint32_t hix2_shfl_xor_u32(uint32_t v) {
    return static_cast<uint32_t>(
        __builtin_amdgcn_ds_swizzle(static_cast<int>(v), (Mask << 10) | 0x1F));
}

__device__ __forceinline__ float hix2_wave_sum_f32(float v) {
    v += hix2_shfl_xor_f32<16>(v);
    v += hix2_shfl_xor_f32<8>(v);
    v += hix2_shfl_xor_f32<4>(v);
    v += hix2_shfl_xor_f32<2>(v);
    v += hix2_shfl_xor_f32<1>(v);
    return v;
}

__device__ __forceinline__ void hix2_wave_sum2_f32(float& a, float& b) {
    a += hix2_shfl_xor_f32<16>(a); b += hix2_shfl_xor_f32<16>(b);
    a += hix2_shfl_xor_f32<8>(a);  b += hix2_shfl_xor_f32<8>(b);
    a += hix2_shfl_xor_f32<4>(a);  b += hix2_shfl_xor_f32<4>(b);
    a += hix2_shfl_xor_f32<2>(a);  b += hix2_shfl_xor_f32<2>(b);
    a += hix2_shfl_xor_f32<1>(a);  b += hix2_shfl_xor_f32<1>(b);
}

__device__ __forceinline__ void hix2_wave_sum4_f32(float& a0, float& a1, float& a2, float& a3) {
    a0 += hix2_shfl_xor_f32<16>(a0); a1 += hix2_shfl_xor_f32<16>(a1);
    a2 += hix2_shfl_xor_f32<16>(a2); a3 += hix2_shfl_xor_f32<16>(a3);
    a0 += hix2_shfl_xor_f32<8>(a0);  a1 += hix2_shfl_xor_f32<8>(a1);
    a2 += hix2_shfl_xor_f32<8>(a2);  a3 += hix2_shfl_xor_f32<8>(a3);
    a0 += hix2_shfl_xor_f32<4>(a0);  a1 += hix2_shfl_xor_f32<4>(a1);
    a2 += hix2_shfl_xor_f32<4>(a2);  a3 += hix2_shfl_xor_f32<4>(a3);
    a0 += hix2_shfl_xor_f32<2>(a0);  a1 += hix2_shfl_xor_f32<2>(a1);
    a2 += hix2_shfl_xor_f32<2>(a2);  a3 += hix2_shfl_xor_f32<2>(a3);
    a0 += hix2_shfl_xor_f32<1>(a0);  a1 += hix2_shfl_xor_f32<1>(a1);
    a2 += hix2_shfl_xor_f32<1>(a2);  a3 += hix2_shfl_xor_f32<1>(a3);
}

__device__ __forceinline__ void hix2_wave_sum5_f32(
    float& a0, float& a1, float& a2, float& a3, float& a4) {
    a0 += hix2_shfl_xor_f32<16>(a0); a1 += hix2_shfl_xor_f32<16>(a1);
    a2 += hix2_shfl_xor_f32<16>(a2); a3 += hix2_shfl_xor_f32<16>(a3);
    a4 += hix2_shfl_xor_f32<16>(a4);
    a0 += hix2_shfl_xor_f32<8>(a0);  a1 += hix2_shfl_xor_f32<8>(a1);
    a2 += hix2_shfl_xor_f32<8>(a2);  a3 += hix2_shfl_xor_f32<8>(a3);
    a4 += hix2_shfl_xor_f32<8>(a4);
    a0 += hix2_shfl_xor_f32<4>(a0);  a1 += hix2_shfl_xor_f32<4>(a1);
    a2 += hix2_shfl_xor_f32<4>(a2);  a3 += hix2_shfl_xor_f32<4>(a3);
    a4 += hix2_shfl_xor_f32<4>(a4);
    a0 += hix2_shfl_xor_f32<2>(a0);  a1 += hix2_shfl_xor_f32<2>(a1);
    a2 += hix2_shfl_xor_f32<2>(a2);  a3 += hix2_shfl_xor_f32<2>(a3);
    a4 += hix2_shfl_xor_f32<2>(a4);
    a0 += hix2_shfl_xor_f32<1>(a0);  a1 += hix2_shfl_xor_f32<1>(a1);
    a2 += hix2_shfl_xor_f32<1>(a2);  a3 += hix2_shfl_xor_f32<1>(a3);
    a4 += hix2_shfl_xor_f32<1>(a4);
}

__device__ __forceinline__ float hix2_wave_max_f32(float v) {
    v = fmaxf(v, hix2_shfl_xor_f32<16>(v));
    v = fmaxf(v, hix2_shfl_xor_f32<8>(v));
    v = fmaxf(v, hix2_shfl_xor_f32<4>(v));
    v = fmaxf(v, hix2_shfl_xor_f32<2>(v));
    v = fmaxf(v, hix2_shfl_xor_f32<1>(v));
    return v;
}

__device__ __forceinline__ uint32_t hix2_v_perm_u32(uint32_t src0, uint32_t src1, uint32_t sel) {
    return __builtin_amdgcn_perm(src0, src1, sel);
}

__device__ __forceinline__ float hix2_dot2_u32(uint32_t a, uint32_t b, float acc) {
    return __builtin_amdgcn_fdot2(hix2_as_v2h(a), hix2_as_v2h(b), acc, false);
}

__device__ __forceinline__ uint32_t hix2_readfirst_u32(uint32_t v) {
    return __builtin_amdgcn_readfirstlane(v);
}

__device__ __forceinline__ void hix2_store_nt_f32(float* p, float v) {
    __builtin_nontemporal_store(v, reinterpret_cast<G_PTR(float)>(reinterpret_cast<uint64_t>(p)));
}

__device__ __forceinline__ void hix2_store_nt_f4(float* p, float a, float b, float c, float d) {
    const f32x4 v = f32x4{a, b, c, d};
    __builtin_nontemporal_store(v, reinterpret_cast<G_PTR(f32x4)>(reinterpret_cast<uint64_t>(p)));
}

__device__ __forceinline__ uint4 hix2_load_uint4_slc(const uint4* __restrict__ p, uint32_t use_slc) {
    if (use_slc != 0u) {
        const v4u32 v = __builtin_nontemporal_load(
            reinterpret_cast<G_CPTR(v4u32)>(reinterpret_cast<uint64_t>(p)));
        return make_uint4(v[0], v[1], v[2], v[3]);
    }
    return *reinterpret_cast<G_CPTR(uint4)>(reinterpret_cast<uint64_t>(p));
}

#if defined(HIX2_RDNA)
__device__ __forceinline__ void hix2_store_nt_f32(G_PTR(float) p, float v) {
    __builtin_nontemporal_store(v, p);
}

__device__ __forceinline__ void hix2_store_nt_f4(G_PTR(float) p, float a, float b, float c, float d) {
    const f32x4 v = f32x4{a, b, c, d};
    __builtin_nontemporal_store(v, reinterpret_cast<G_PTR(f32x4)>(p));
}

__device__ __forceinline__ uint4 hix2_load_uint4_slc(G_CPTR(uint4) __restrict__ p, uint32_t use_slc) {
    if (use_slc != 0u) {
        const v4u32 v = __builtin_nontemporal_load(reinterpret_cast<G_CPTR(v4u32)>(p));
        return make_uint4(v[0], v[1], v[2], v[3]);
    }
    return *p;
}
#endif

__device__ __forceinline__ float hix2_block_sum_256_f32(float v, float* lds_red) {
    v = hix2_wave_sum_f32(v);
    uint32_t tid_u = static_cast<uint32_t>(threadIdx.x);
    asm volatile("" : "+v"(tid_u));
    const int tid = static_cast<int>(tid_u);
    const int lane = tid & (HIX2_WAVE_SIZE - 1);
    const int wave = tid >> 5;
    __syncthreads();
    if (lane == 0) {
        lds_red[wave] = v;
    }
    __syncthreads();
    float acc = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        acc += lds_red[w];
    }
    return acc;
}

__device__ __forceinline__ float hix2_block_sum_128_f32(
    float v,
    int wave,
    int lane,
    float* s_red) {
    v = hix2_wave_sum_f32(v);
    if (lane == 0) {
        s_red[wave] = v;
    }
    __syncthreads();
    const float sum = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    __syncthreads();
    return sum;
}

__device__ __forceinline__ float hix2_block_sum_288_f32(float s, float (&red)[9]) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    s = hix2_wave_sum_f32(s);
    if (lane == 0u) {
        red[wave] = s;
    }
    __syncthreads();
    float total = 0.0f;
    #pragma unroll
    for (int w = 0; w < 9; ++w) {
        total += red[w];
    }
    __syncthreads();
    return total;
}

__device__ __forceinline__ float hix2_bf16_bits2f(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t hix2_f2h_sat_bits(float v) {
    constexpr float kHalfMax = 65504.0f;
    v = (v > kHalfMax) ? kHalfMax : ((v < -kHalfMax) ? -kHalfMax : v);
    return hix2_f2h_bits(v);
}

__device__ __forceinline__ uint32_t hix2_pack_h2_sat_bits(float lo, float hi) {
    return static_cast<uint32_t>(hix2_f2h_sat_bits(lo)) |
           (static_cast<uint32_t>(hix2_f2h_sat_bits(hi)) << 16);
}

__device__ __forceinline__ uint32_t hix2_group8_absmax_and_sum(
    float v0,
    float v1,
    float v2,
    float v3,
    float& out_fsum) {
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    float fsum = v0 + v1 + v2 + v3;
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, o, HIX2_WAVE_SIZE));
        fsum += __shfl_xor(fsum, o, HIX2_WAVE_SIZE);
    }
    out_fsum = fsum;
    return __builtin_bit_cast(uint32_t, amax);
}

__device__ __forceinline__ uint32_t hix2_pack_i8x4_from_f(
    float v0,
    float v1,
    float v2,
    float v3,
    float inv) {
    auto clamp_b = [inv](float x) -> uint32_t {
        int q = static_cast<int>(rintf(x * inv));
        q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
        return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
    };
    return clamp_b(v0) | (clamp_b(v1) << 8) | (clamp_b(v2) << 16) | (clamp_b(v3) << 24);
}

template <int Mask>
__device__ __forceinline__ void hix2_argmax_step(float& bv, uint32_t& bi) {
    const float ov = hix2_shfl_xor_f32<Mask>(bv);
    const uint32_t oi = hix2_shfl_xor_u32<Mask>(bi);
    if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
    }
}

// Requires s_val[8] and s_idx[8] (64 B LDS total). Result written to s_val[0], s_idx[0] for tid==0.
__device__ __forceinline__ void hix2_block_argmax_256(
    float bv,
    uint32_t bi,
    uint32_t tid,
    float* s_val,
    uint32_t* s_idx) {
    hix2_argmax_step<16>(bv, bi);
    hix2_argmax_step<8>(bv, bi);
    hix2_argmax_step<4>(bv, bi);
    hix2_argmax_step<2>(bv, bi);
    hix2_argmax_step<1>(bv, bi);
    if ((tid & 31u) == 0u) {
        s_val[tid >> 5] = bv;
        s_idx[tid >> 5] = bi;
    }
    __syncthreads();
    if (tid < 32u) {
        float wv = (tid < 8u) ? s_val[tid] : -__builtin_huge_valf();
        uint32_t wi = (tid < 8u) ? s_idx[tid] : 0xFFFFFFFFu;
        hix2_argmax_step<4>(wv, wi);
        hix2_argmax_step<2>(wv, wi);
        hix2_argmax_step<1>(wv, wi);
        if (tid == 0u) {
            s_val[0] = wv;
            s_idx[0] = wi;
        }
    }
}

__device__ __forceinline__ void hix2_kv_quant_group32_dual_write(
    float val,
    uint32_t grp,
    uint32_t lane,
    uint32_t meta_byte_off,
    G_PTR(uint8_t) rec,
    G_PTR(uint8_t) rec2) {
    float lo = val;
    float hi = val;
    lo = fminf(lo, hix2_shfl_xor_f32<16>(lo)); hi = fmaxf(hi, hix2_shfl_xor_f32<16>(hi));
    lo = fminf(lo, hix2_shfl_xor_f32<8>(lo));  hi = fmaxf(hi, hix2_shfl_xor_f32<8>(hi));
    lo = fminf(lo, hix2_shfl_xor_f32<4>(lo));  hi = fmaxf(hi, hix2_shfl_xor_f32<4>(hi));
    lo = fminf(lo, hix2_shfl_xor_f32<2>(lo));  hi = fmaxf(hi, hix2_shfl_xor_f32<2>(hi));
    lo = fminf(lo, hix2_shfl_xor_f32<1>(lo));  hi = fmaxf(hi, hix2_shfl_xor_f32<1>(hi));

    const float zero = 0.5f * (lo + hi);
    const float scale = fmaxf((hi - lo) * (1.0f / 254.0f), 1.0e-6f);
    const uint32_t meta_word = hix2_pack_h2_bits(scale, zero);
    float s_q = 0.0f, z_q = 0.0f;
    hix2_unpack_h2_word(meta_word, s_q, z_q);
    int qi = static_cast<int>(rintf((val - z_q) / s_q));
    qi = (qi < -127) ? -127 : ((qi > 127) ? 127 : qi);
    const uint32_t qb = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));

    const uint32_t base_l = (lane & 7u) * 4u;
    const uint32_t packed4 =
        __shfl(qb, static_cast<int>(base_l + 0u), HIX2_WAVE_SIZE) |
        (__shfl(qb, static_cast<int>(base_l + 1u), HIX2_WAVE_SIZE) << 8) |
        (__shfl(qb, static_cast<int>(base_l + 2u), HIX2_WAVE_SIZE) << 16) |
        (__shfl(qb, static_cast<int>(base_l + 3u), HIX2_WAVE_SIZE) << 24);

    if (lane < 8u) {
        if (rec != nullptr) {
            reinterpret_cast<G_PTR(uint32_t)>(rec + grp * 32u)[lane] = packed4;
        }
        if (rec2 != nullptr) {
            reinterpret_cast<G_PTR(uint32_t)>(rec2 + grp * 32u)[lane] = packed4;
        }
    }
    if (lane == 0u) {
        if (rec != nullptr) {
            *reinterpret_cast<G_PTR(uint32_t)>(rec + meta_byte_off + grp * 4u) = meta_word;
        }
        if (rec2 != nullptr) {
            *reinterpret_cast<G_PTR(uint32_t)>(rec2 + meta_byte_off + grp * 4u) = meta_word;
        }
    }
}

__device__ __forceinline__ void hix2_kv_quant_group32_write(
    float val,
    uint32_t grp,
    uint32_t lane,
    uint32_t meta_byte_off,
    G_PTR(uint8_t) rec) {
    hix2_kv_quant_group32_dual_write(val, grp, lane, meta_byte_off, rec, nullptr);
}

__device__ __forceinline__ uint32_t hix2_block256_exc_scan_u32(
    uint32_t val,
    uint32_t tid,
    uint32_t* s_wave_Scratch8,
    uint32_t* out_total) {
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    uint32_t w_inc = val;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up = static_cast<uint32_t>(__shfl_up(static_cast<int>(w_inc), off, HIX2_WAVE_SIZE));
        if (lane >= static_cast<uint32_t>(off)) w_inc += up;
    }
    if (lane == 31u) s_wave_Scratch8[wave] = w_inc;
    __syncthreads();
    uint32_t base = 0u;
    uint32_t total = 0u;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
        const uint32_t wt = s_wave_Scratch8[w];
        if (w < wave) base += wt;
        total += wt;
    }
    __syncthreads();
    if (out_total != nullptr) *out_total = total;
    return base + w_inc - val;
}

template <typename KeyFn>
__device__ __forceinline__ uint32_t hix2_radix_select_u32_256(
    KeyFn key_fn,
    uint32_t n,
    uint32_t top_k,
    uint32_t tid,
    uint32_t* s_hist,
    uint32_t* s_prefix_ok,
    uint32_t* s_thresh) {
    if (tid == 0u) {
        *s_prefix_ok = 0u;
        *s_thresh = 0u;
    }
    __syncthreads();

    const uint32_t lane = tid & 31u;
    uint32_t rem_k = top_k;
    uint32_t prefix = 0u;
    for (int pass = 0; pass < 4; ++pass) {
        const uint32_t shift = static_cast<uint32_t>((3 - pass) * 8);
        const uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8u));
        s_hist[tid] = 0u;
        __syncthreads();

        const uint32_t n_round = (n + 255u) & ~255u;
        for (uint32_t i = tid; i < n_round; i += 256u) {
            bool match = false;
            uint32_t bkt = 0u;
            if (i < n) {
                const uint32_t key = key_fn(i);
                match = ((key & mask) == prefix);
                bkt = (key >> shift) & 0xFFu;
            }
            uint32_t pending = static_cast<uint32_t>(__ballot(match ? 1 : 0));
            while (pending != 0u) {
                const uint32_t lead = static_cast<uint32_t>(__ffs(static_cast<int>(pending)) - 1);
                const uint32_t target = static_cast<uint32_t>(
                    __shfl(static_cast<int>(bkt), static_cast<int>(lead), HIX2_WAVE_SIZE));
                const uint32_t eq_mask = static_cast<uint32_t>(__ballot((match && bkt == target) ? 1 : 0));
                if (lane == lead) {
                    atomicAdd(&s_hist[target], static_cast<uint32_t>(__popc(eq_mask)));
                }
                pending &= ~eq_mask;
            }
        }
        __syncthreads();

        const uint32_t rev_bkt = 255u - tid;
        const uint32_t c = s_hist[rev_bkt];
        __syncthreads();
        uint32_t total = 0u;
        const uint32_t exc = hix2_block256_exc_scan_u32(c, tid, s_hist, &total);
        const uint32_t inc = exc + c;
        if (exc < rem_k && inc >= rem_k) {
            *s_thresh = prefix | (rev_bkt << shift);
            *s_prefix_ok = rem_k - exc;
        } else if (tid == 255u && inc < rem_k) {
            *s_thresh = prefix;
            *s_prefix_ok = 0u;
        }
        __syncthreads();
        prefix = *s_thresh;
        rem_k = *s_prefix_ok;
    }
    return *s_thresh;
}

__device__ __forceinline__ void hix2_radix_topk_compact_u32_256(
    G_CPTR(uint32_t) keys,
    uint32_t n,
    uint32_t top_k,
    uint32_t tid,
    G_PTR(uint32_t) out_idx,
    G_PTR(uint32_t) out_cnt,
    uint32_t* s_hist,
    uint32_t* s_prefix_ok,
    uint32_t* s_thresh,
    uint32_t* s_gt_count) {
    const uint32_t thresh = hix2_radix_select_u32_256(
        [keys](uint32_t i) { return keys[i]; },
        n, top_k, tid, s_hist, s_prefix_ok, s_thresh);

    uint32_t local_gt = 0u;
    uint32_t local_eq = 0u;
    for (uint32_t i = tid; i < n; i += 256u) {
        const uint32_t k = keys[i];
        if (k > thresh) {
            ++local_gt;
        } else if (k == thresh) {
            ++local_eq;
        }
    }

    uint32_t total_gt = 0u;
    uint32_t total_eq = 0u;
    uint32_t gt_pos = hix2_block256_exc_scan_u32(local_gt, tid, s_hist, &total_gt);
    uint32_t eq_pos = total_gt + hix2_block256_exc_scan_u32(local_eq, tid, s_hist, &total_eq);
    if (tid == 0u) {
        *s_gt_count = total_gt;
        *out_cnt = (total_gt + total_eq < top_k) ? (total_gt + total_eq) : top_k;
    }
    __syncthreads();

    for (uint32_t i = tid; i < n; i += 256u) {
        const uint32_t k = keys[i];
        if (k > thresh) {
            if (gt_pos < top_k) out_idx[gt_pos++] = i;
        } else if (k == thresh) {
            if (eq_pos < top_k) out_idx[eq_pos++] = i;
        }
    }
}

// Fast 256-thread Attention Residual (5-way wave reduction, 1 barrier/state, VGPR cache for H <= 3072).
// lds2 needs 5*8 = 40 floats; lds_inv needs MaxStates floats; lds_w needs 4*MaxStates floats.
template <uint32_t MaxStates>
__device__ __forceinline__ void hix2_compute_attn_res_256(
    G_CPTR(float) block_states,
    uint64_t state_stride_elems,
    uint32_t n_blocks,
    G_CPTR(float) partial,
    G_CPTR(float) query,
    G_CPTR(float) norm_w,
    G_PTR(float) out_f32,
    uint64_t out_q_stride_elems,
    G_PTR(uint16_t) out_f16,
    uint32_t num_queries,
    uint32_t hidden_size,
    float eps,
    float* lds2,
    float* lds_inv,
    float* lds_w) {
    constexpr uint32_t kThreads = 256u;
    constexpr uint32_t kWaves = 8u;
    constexpr float kLog2E_AR = 1.4426950408889634f;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_states = n_blocks + 1u;
    const uint32_t h4_cnt = hidden_size >> 2;
    const float scaling = rsqrtf(static_cast<float>(hidden_size));

    G_CPTR(float4) q0 = reinterpret_cast<G_CPTR(float4)>(query + 0u * hidden_size);
    G_CPTR(float4) q1 = reinterpret_cast<G_CPTR(float4)>(query + 1u * hidden_size);
    G_CPTR(float4) q2 = reinterpret_cast<G_CPTR(float4)>(query + 2u * hidden_size);
    G_CPTR(float4) q3 = reinterpret_cast<G_CPTR(float4)>(query + 3u * hidden_size);

    #pragma nounroll
    for (uint32_t s = 0u; s < n_states; ++s) {
        G_CPTR(float4) st_ptr = reinterpret_cast<G_CPTR(float4)>((s < n_blocks)
            ? (block_states + static_cast<uint64_t>(s) * state_stride_elems)
            : partial);

        float sq = 0.0f;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (uint32_t h4 = tid; h4 < h4_cnt; h4 += kThreads) {
            const float4 x = st_ptr[h4];
            sq += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
            const float4 y0 = q0[h4];
            d0 += x.x * y0.x + x.y * y0.y + x.z * y0.z + x.w * y0.w;
            if (num_queries > 1u) {
                const float4 y1 = q1[h4];
                d1 += x.x * y1.x + x.y * y1.y + x.z * y1.z + x.w * y1.w;
            }
            if (num_queries > 2u) {
                const float4 y2 = q2[h4];
                d2 += x.x * y2.x + x.y * y2.y + x.z * y2.z + x.w * y2.w;
            }
            if (num_queries > 3u) {
                const float4 y3 = q3[h4];
                d3 += x.x * y3.x + x.y * y3.y + x.z * y3.z + x.w * y3.w;
            }
        }
        if (num_queries <= 1u) {
            hix2_wave_sum2_f32(sq, d0);
        } else if (num_queries <= 3u) {
            hix2_wave_sum4_f32(sq, d0, d1, d2);
        } else {
            hix2_wave_sum5_f32(sq, d0, d1, d2, d3);
        }
        __syncthreads();
        if (lane == 0u) {
            lds2[0u * kWaves + wave] = sq;
            lds2[1u * kWaves + wave] = d0;
            if (num_queries > 1u) lds2[2u * kWaves + wave] = d1;
            if (num_queries > 2u) lds2[3u * kWaves + wave] = d2;
            if (num_queries > 3u) lds2[4u * kWaves + wave] = d3;
        }
        __syncthreads();
        if (tid == 0u) {
            float tot_sq = 0.0f, tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < kWaves; ++w) {
                tot_sq += lds2[0u * kWaves + w];
                tot0 += lds2[1u * kWaves + w];
                if (num_queries > 1u) tot1 += lds2[2u * kWaves + w];
                if (num_queries > 2u) tot2 += lds2[3u * kWaves + w];
                if (num_queries > 3u) tot3 += lds2[4u * kWaves + w];
            }
            const float inv_rms = rsqrtf(tot_sq / static_cast<float>(hidden_size) + eps);
            lds_inv[s] = inv_rms;
            lds_w[0u * MaxStates + s] = tot0 * inv_rms * scaling;
            if (num_queries > 1u) lds_w[1u * MaxStates + s] = tot1 * inv_rms * scaling;
            if (num_queries > 2u) lds_w[2u * MaxStates + s] = tot2 * inv_rms * scaling;
            if (num_queries > 3u) lds_w[3u * MaxStates + s] = tot3 * inv_rms * scaling;
        }
    }
    __syncthreads();

    if (tid == 0u) {
        #pragma nounroll
        for (uint32_t q = 0u; q < num_queries; ++q) {
            float mv = lds_w[q * MaxStates];
            for (uint32_t s = 1u; s < n_states; ++s) {
                mv = fmaxf(mv, lds_w[q * MaxStates + s]);
            }
            float denom = 0.0f;
            for (uint32_t s = 0u; s < n_states; ++s) {
                const float e = hw_exp2_f32((lds_w[q * MaxStates + s] - mv) * kLog2E_AR);
                lds_w[q * MaxStates + s] = e;
                denom += e;
            }
            const float inv_d = 1.0f / denom;
            for (uint32_t s = 0u; s < n_states; ++s) {
                lds_w[q * MaxStates + s] *= inv_d;
            }
        }
    }
    __syncthreads();

    if (norm_w == nullptr && out_f32 != nullptr && num_queries > 1u && num_queries <= 4u) {
        for (uint32_t h4 = tid; h4 < h4_cnt; h4 += kThreads) {
            float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 acc2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 acc3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint32_t s = 0u; s < n_states; ++s) {
                G_CPTR(float4) st_ptr = reinterpret_cast<G_CPTR(float4)>((s < n_blocks)
                    ? (block_states + static_cast<uint64_t>(s) * state_stride_elems)
                    : partial);
                const float inv_s = lds_inv[s];
                const float w0 = lds_w[0u * MaxStates + s] * inv_s;
                const float w1 = lds_w[1u * MaxStates + s] * inv_s;
                const float w2 = (num_queries > 2u) ? (lds_w[2u * MaxStates + s] * inv_s) : 0.0f;
                const float w3 = (num_queries > 3u) ? (lds_w[3u * MaxStates + s] * inv_s) : 0.0f;
                const float4 v = st_ptr[h4];
                acc0.x += w0 * v.x; acc0.y += w0 * v.y; acc0.z += w0 * v.z; acc0.w += w0 * v.w;
                acc1.x += w1 * v.x; acc1.y += w1 * v.y; acc1.z += w1 * v.z; acc1.w += w1 * v.w;
                if (num_queries > 2u) {
                    acc2.x += w2 * v.x; acc2.y += w2 * v.y; acc2.z += w2 * v.z; acc2.w += w2 * v.w;
                }
                if (num_queries > 3u) {
                    acc3.x += w3 * v.x; acc3.y += w3 * v.y; acc3.z += w3 * v.z; acc3.w += w3 * v.w;
                }
            }
            reinterpret_cast<G_PTR(float4)>(out_f32 + 0u * out_q_stride_elems)[h4] = acc0;
            reinterpret_cast<G_PTR(float4)>(out_f32 + 1u * out_q_stride_elems)[h4] = acc1;
            if (num_queries > 2u) reinterpret_cast<G_PTR(float4)>(out_f32 + 2u * out_q_stride_elems)[h4] = acc2;
            if (num_queries > 3u) reinterpret_cast<G_PTR(float4)>(out_f32 + 3u * out_q_stride_elems)[h4] = acc3;
        }
        return;
    }

    #pragma nounroll
    for (uint32_t q = 0u; q < num_queries; ++q) {
        const uint64_t q_out_off = static_cast<uint64_t>(q) * out_q_stride_elems;
        float out_sq = 0.0f;
        if (h4_cnt <= 3u * kThreads) {
            float4 ab0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 ab1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 ab2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            uint32_t idx = 0u;
            for (uint32_t h4 = tid; h4 < h4_cnt; h4 += kThreads, ++idx) {
                float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (uint32_t s = 0u; s < n_states; ++s) {
                    G_CPTR(float4) st_ptr = reinterpret_cast<G_CPTR(float4)>((s < n_blocks)
                        ? (block_states + static_cast<uint64_t>(s) * state_stride_elems)
                        : partial);
                    const float wt = lds_w[q * MaxStates + s] * lds_inv[s];
                    const float4 v = st_ptr[h4];
                    acc.x += wt * v.x;
                    acc.y += wt * v.y;
                    acc.z += wt * v.z;
                    acc.w += wt * v.w;
                }
                if (idx == 0u) ab0 = acc;
                else if (idx == 1u) ab1 = acc;
                else ab2 = acc;
                if (out_f32 != nullptr) {
                    reinterpret_cast<G_PTR(float4)>(out_f32 + q_out_off)[h4] = acc;
                }
                out_sq += acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
            }
            if (norm_w != nullptr && out_f16 != nullptr) {
                const float inv_o = rsqrtf(hix2_block_sum_256_f32(out_sq, lds2) / static_cast<float>(hidden_size) + eps);
                G_CPTR(float4) nw4 = reinterpret_cast<G_CPTR(float4)>(norm_w + static_cast<uint64_t>(q) * hidden_size);
                G_PTR(uint2) dst2 = reinterpret_cast<G_PTR(uint2)>(out_f16 + q_out_off);
                uint32_t idx2 = 0u;
                for (uint32_t h4 = tid; h4 < h4_cnt; h4 += kThreads, ++idx2) {
                    const float4 v = (idx2 == 0u) ? ab0 : ((idx2 == 1u) ? ab1 : ab2);
                    const float4 w = nw4[h4];
                    dst2[h4] = make_uint2(
                        hix2_pack_h2_bits(v.x * inv_o * w.x, v.y * inv_o * w.y),
                        hix2_pack_h2_bits(v.z * inv_o * w.z, v.w * inv_o * w.w));
                }
            }
        } else {
            for (uint32_t h4 = tid; h4 < h4_cnt; h4 += kThreads) {
                float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (uint32_t s = 0u; s < n_states; ++s) {
                    G_CPTR(float4) st_ptr = reinterpret_cast<G_CPTR(float4)>((s < n_blocks)
                        ? (block_states + static_cast<uint64_t>(s) * state_stride_elems)
                        : partial);
                    const float wt = lds_w[q * MaxStates + s] * lds_inv[s];
                    const float4 v = st_ptr[h4];
                    acc.x += wt * v.x;
                    acc.y += wt * v.y;
                    acc.z += wt * v.z;
                    acc.w += wt * v.w;
                }
                if (out_f32 != nullptr) {
                    reinterpret_cast<G_PTR(float4)>(out_f32 + q_out_off)[h4] = acc;
                }
                out_sq += acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
            }
            if (norm_w != nullptr && out_f16 != nullptr) {
                const float inv_o = rsqrtf(hix2_block_sum_256_f32(out_sq, lds2) / static_cast<float>(hidden_size) + eps);
                G_CPTR(float4) nw4 = reinterpret_cast<G_CPTR(float4)>(norm_w + static_cast<uint64_t>(q) * hidden_size);
                G_PTR(uint2) dst2 = reinterpret_cast<G_PTR(uint2)>(out_f16 + q_out_off);
                if (out_f32 != nullptr) {
                    G_CPTR(float4) src4 = reinterpret_cast<G_CPTR(float4)>(out_f32 + q_out_off);
                    for (uint32_t h4 = tid; h4 < h4_cnt; h4 += kThreads) {
                        const float4 v = src4[h4];
                        const float4 w = nw4[h4];
                        dst2[h4] = make_uint2(
                            hix2_pack_h2_bits(v.x * inv_o * w.x, v.y * inv_o * w.y),
                            hix2_pack_h2_bits(v.z * inv_o * w.z, v.w * inv_o * w.w));
                    }
                } else {
                    for (uint32_t h4 = tid; h4 < h4_cnt; h4 += kThreads) {
                        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        for (uint32_t s = 0u; s < n_states; ++s) {
                            G_CPTR(float4) st_ptr = reinterpret_cast<G_CPTR(float4)>((s < n_blocks)
                                ? (block_states + static_cast<uint64_t>(s) * state_stride_elems)
                                : partial);
                            const float wt = lds_w[q * MaxStates + s] * lds_inv[s];
                            const float4 v = st_ptr[h4];
                            acc.x += wt * v.x;
                            acc.y += wt * v.y;
                            acc.z += wt * v.z;
                            acc.w += wt * v.w;
                        }
                        const float4 w = nw4[h4];
                        dst2[h4] = make_uint2(
                            hix2_pack_h2_bits(acc.x * inv_o * w.x, acc.y * inv_o * w.y),
                            hix2_pack_h2_bits(acc.z * inv_o * w.z, acc.w * inv_o * w.w));
                    }
                }
            }
        }
    }
}
