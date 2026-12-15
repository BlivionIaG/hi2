#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_mega_sample.h"

namespace {

__device__ __forceinline__ void softcap_argmax_impl(
    G_PTR(float) __restrict__ logits,
    uint32_t n,
    float softcap,
    G_PTR(float) __restrict__ out_val,
    G_PTR(uint32_t) __restrict__ out_idx) {
    __shared__ float s_val[8];
    __shared__ uint32_t s_idx[8];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    float bv = -1.0e30f;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = tid; i < n; i += 256u) {
        float v = logits[i];
        if (softcap > 0.0f) {
            v = tanhf(v / softcap) * softcap;
            logits[i] = v;
        }
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
    hix2_block_argmax_256(bv, bi, tid, s_val, s_idx);
    if (tid == 0u) {
        if (out_val != nullptr) *out_val = s_val[0];
        if (out_idx != nullptr) *out_idx = s_idx[0];
    }
}

} // namespace

// ---------------------------------------------------------------------------
// 1. RMSNorm (FP32 -> FP16 / optional FP32): grid=(m_tokens), block=(256)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_rms_norm_f32_to_f16(
    const float* __restrict__ x0,
    const float* __restrict__ x1,
    const float* __restrict__ weight,
    uint16_t* __restrict__ out_f16,
    float* __restrict__ out_f32,
    uint32_t m_tokens,
    uint32_t hidden_size,
    float eps,
    uint32_t pad) {
    (void)pad;
    __shared__ float lds_red[8];
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= m_tokens) {
        return;
    }
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint64_t off = static_cast<uint64_t>(t) * hidden_size;
    G_CPTR(float) x0_g = reinterpret_cast<G_CPTR(float)>(reinterpret_cast<uint64_t>(x0));
    G_CPTR(float) x1_g = reinterpret_cast<G_CPTR(float)>(reinterpret_cast<uint64_t>(x1));
    G_CPTR(float) w_g = reinterpret_cast<G_CPTR(float)>(reinterpret_cast<uint64_t>(weight));
    G_PTR(uint16_t) out16_g = reinterpret_cast<G_PTR(uint16_t)>(reinterpret_cast<uint64_t>(out_f16));
    G_PTR(float) out32_g = reinterpret_cast<G_PTR(float)>(reinterpret_cast<uint64_t>(out_f32));

    const uint64_t align_mask =
        reinterpret_cast<uint64_t>(x0) | reinterpret_cast<uint64_t>(x1) |
        reinterpret_cast<uint64_t>(weight) | reinterpret_cast<uint64_t>(out_f32) |
        reinterpret_cast<uint64_t>(out_f16);
    if (hidden_size <= 3072u && (hidden_size & 3u) == 0u && (align_mask & 15ull) == 0ull) {
        const uint32_t h4_cnt = hidden_size >> 2;
        G_CPTR(float4) x0_4 = reinterpret_cast<G_CPTR(float4)>(x0_g + off);
        G_CPTR(float4) x1_4 = reinterpret_cast<G_CPTR(float4)>(x1_g + off);
        G_CPTR(float4) w_4 = reinterpret_cast<G_CPTR(float4)>(w_g);
        G_PTR(float4) o32_4 = reinterpret_cast<G_PTR(float4)>(out32_g + off);
        G_PTR(uint2) o16_2 = reinterpret_cast<G_PTR(uint2)>(out16_g + off);

        float4 xv[3];
        float sq = 0.0f;
        #pragma unroll
        for (uint32_t slot = 0u; slot < 3u; ++slot) {
            const uint32_t h4 = tid + slot * 256u;
            if (h4 < h4_cnt) {
                float4 v = x0_4[h4];
                if (x1 != nullptr) {
                    const float4 b = x1_4[h4];
                    v.x += b.x; v.y += b.y; v.z += b.z; v.w += b.w;
                }
                xv[slot] = v;
                sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
        const float mean_sq = hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(hidden_size);
        const float inv_rms = rsqrtf(mean_sq + eps);

        #pragma unroll
        for (uint32_t slot = 0u; slot < 3u; ++slot) {
            const uint32_t h4 = tid + slot * 256u;
            if (h4 < h4_cnt) {
                float4 y = make_float4(
                    xv[slot].x * inv_rms, xv[slot].y * inv_rms,
                    xv[slot].z * inv_rms, xv[slot].w * inv_rms);
                if (weight != nullptr) {
                    const float4 wv = w_4[h4];
                    y.x *= wv.x; y.y *= wv.y; y.z *= wv.z; y.w *= wv.w;
                }
                if (out_f32 != nullptr) o32_4[h4] = y;
                if (out_f16 != nullptr) {
                    o16_2[h4] = make_uint2(hix2_pack_h2_bits(y.x, y.y), hix2_pack_h2_bits(y.z, y.w));
                }
            }
        }
        return;
    }

    float sq = 0.0f;
    for (uint32_t h = tid; h < hidden_size; h += 256u) {
        float v = x0_g[off + h];
        if (x1 != nullptr) {
            v += x1_g[off + h];
        }
        sq += v * v;
    }
    const float mean_sq = hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(hidden_size);
    const float inv_rms = rsqrtf(mean_sq + eps);

    for (uint32_t h = tid; h < hidden_size; h += 256u) {
        float v = x0_g[off + h];
        if (x1 != nullptr) {
            v += x1_g[off + h];
        }
        float y = v * inv_rms;
        if (weight != nullptr) {
            y *= w_g[h];
        }
        if (out_f32 != nullptr) {
            out32_g[off + h] = y;
        }
        if (out_f16 != nullptr) {
            out16_g[off + h] = hix2_f2h_bits(y);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Dense FP16 GEMV: grid=((n_rows + 1)/2, m_tokens), block=(64)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(64)
void hix2_dense_gemv_f16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out_f16,
    float* __restrict__ out_f32,
    uint32_t m_tokens,
    uint32_t n_rows,
    uint32_t k_cols,
    uint32_t use_slc) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.y);
    if (t >= m_tokens) {
        return;
    }
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & (HIX2_WAVE_SIZE - 1u);
    const uint32_t row = static_cast<uint32_t>(blockIdx.x) * 2u + wave;
    if (row >= n_rows) {
        return;
    }

    G_CPTR(uint16_t) x_row_g = reinterpret_cast<G_CPTR(uint16_t)>(reinterpret_cast<uint64_t>(x)) + static_cast<uint64_t>(t) * k_cols;
    G_CPTR(uint16_t) w_row_g = reinterpret_cast<G_CPTR(uint16_t)>(reinterpret_cast<uint64_t>(w)) + static_cast<uint64_t>(row) * k_cols;
    G_PTR(uint16_t) out16_g = reinterpret_cast<G_PTR(uint16_t)>(reinterpret_cast<uint64_t>(out_f16));
    G_PTR(float) out32_g = reinterpret_cast<G_PTR(float)>(reinterpret_cast<uint64_t>(out_f32));

    float acc = 0.0f;
    if ((k_cols & 7u) == 0u &&
        ((reinterpret_cast<uint64_t>(x_row_g) | reinterpret_cast<uint64_t>(w_row_g)) & 15ull) == 0ull) {
        G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(x_row_g);
        G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(w_row_g);
        const uint32_t n_v4 = k_cols >> 3;
        float s0 = 0.0f;
        float s1 = 0.0f;
        uint32_t k = 0u;
        for (; k + 64u <= n_v4; k += 64u) {
            const uint4 wv0 = hix2_load_uint4_slc(w4 + k + lane, use_slc);
            const uint4 wv1 = hix2_load_uint4_slc(w4 + k + lane + 32u, use_slc);
            const uint4 xv0 = x4[k + lane];
            const uint4 xv1 = x4[k + lane + 32u];
            s0 = hix2_dot2_u32(xv0.x, wv0.x, s0);
            s0 = hix2_dot2_u32(xv0.y, wv0.y, s0);
            s0 = hix2_dot2_u32(xv0.z, wv0.z, s0);
            s0 = hix2_dot2_u32(xv0.w, wv0.w, s0);
            s1 = hix2_dot2_u32(xv1.x, wv1.x, s1);
            s1 = hix2_dot2_u32(xv1.y, wv1.y, s1);
            s1 = hix2_dot2_u32(xv1.z, wv1.z, s1);
            s1 = hix2_dot2_u32(xv1.w, wv1.w, s1);
        }
        for (; k + lane < n_v4; k += 32u) {
            const uint4 wv = hix2_load_uint4_slc(w4 + k + lane, use_slc);
            const uint4 xv = x4[k + lane];
            s0 = hix2_dot2_u32(xv.x, wv.x, s0);
            s0 = hix2_dot2_u32(xv.y, wv.y, s0);
            s0 = hix2_dot2_u32(xv.z, wv.z, s0);
            s0 = hix2_dot2_u32(xv.w, wv.w, s0);
        }
        acc = s0 + s1;
    } else {
        G_CPTR(uint32_t) x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(x_row_g);
        G_CPTR(uint32_t) w_u32 = reinterpret_cast<G_CPTR(uint32_t)>(w_row_g);
        const uint32_t n_pairs = k_cols / 2u;
        if (use_slc != 0u) {
            for (uint32_t p = lane; p < n_pairs; p += HIX2_WAVE_SIZE) {
                const uint32_t wv = __builtin_nontemporal_load(w_u32 + p);
                acc = __builtin_amdgcn_fdot2(hix2_as_v2h(x_u32[p]), hix2_as_v2h(wv), acc, false);
            }
        } else {
            for (uint32_t p = lane; p < n_pairs; p += HIX2_WAVE_SIZE) {
                acc = __builtin_amdgcn_fdot2(hix2_as_v2h(x_u32[p]), hix2_as_v2h(w_u32[p]), acc, false);
            }
        }
    }
    acc = hix2_wave_sum_f32(acc);
    if (lane == 0u) {
        const uint64_t out_idx = static_cast<uint64_t>(t) * n_rows + row;
        if (out_f32 != nullptr) {
            out32_g[out_idx] = acc;
        }
        if (out_f16 != nullptr) {
            out16_g[out_idx] = hix2_f2h_bits(acc);
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Batched Multi-Segment Dense GEMV (FP16 & W8A16 shared weights)
// ---------------------------------------------------------------------------
namespace {

template <bool UseSlc>
__device__ __forceinline__ uint4 hix2_gload_u4(G_CPTR(uint4) p) {
    if constexpr (UseSlc) {
        const v4u32 v = __builtin_nontemporal_load(reinterpret_cast<G_CPTR(v4u32)>(p));
        return make_uint4(v[0], v[1], v[2], v[3]);
    } else {
        return *p;
    }
}

__device__ __forceinline__ float hix2_dot_u4_f16(uint4 a, uint4 b, float s) {
    s = hix2_dot2_u32(a.x, b.x, s);
    s = hix2_dot2_u32(a.y, b.y, s);
    s = hix2_dot2_u32(a.z, b.z, s);
    return hix2_dot2_u32(a.w, b.w, s);
}

__device__ __forceinline__ uint32_t hix2_locate_dense_seg(const Hix2BatchedDenseMultiArgs& args, uint32_t& tile_idx) {
    uint32_t seg_i = 0u;
    for (; seg_i < args.num_segs; ++seg_i) {
        const uint32_t seg_tiles = (args.segs[seg_i].n_rows + 3u) >> 2;
        if (tile_idx < seg_tiles) break;
        tile_idx -= seg_tiles;
    }
    return seg_i;
}

__device__ __forceinline__ void hix2_store_dense_out(
    const Hix2BatchedDenseSeg& seg,
    uint32_t b_base,
    uint32_t row,
    uint32_t b,
    float tot) {
    const uint64_t off = static_cast<uint64_t>(b_base + b) * seg.ldo + row;
    if (seg.out_f32 != 0u) {
        reinterpret_cast<G_PTR(float)>(seg.out_va)[off] = tot;
    } else {
        reinterpret_cast<G_PTR(uint16_t)>(seg.out_va)[off] = hix2_f2h_bits(tot);
    }
}

template <uint32_t BFixed, bool UseSlc>
__device__ __forceinline__ void hix2_batched_fp16_loop(
    const Hix2BatchedDenseSeg& seg,
    uint32_t b_base,
    uint32_t B_dyn,
    uint32_t k_cols,
    uint32_t row,
    bool row_valid,
    uint32_t tid,
    uint32_t lane,
    uint4 (&x_lds)[HIX2_MAX_BATCH_DECODE][64],
    float (&acc)[HIX2_MAX_BATCH_DECODE]) {
    const uint32_t B = (BFixed != 0u) ? BFixed : B_dyn;
    const uint32_t n_v4_tot = (k_cols + 7u) >> 3;
    G_CPTR(uint16_t) x_base = reinterpret_cast<G_CPTR(uint16_t)>(seg.x_va) + static_cast<uint64_t>(b_base) * seg.ldx;
    G_CPTR(uint4) w_row = reinterpret_cast<G_CPTR(uint4)>(
        reinterpret_cast<G_CPTR(uint16_t)>(seg.w_va) + static_cast<uint64_t>(row) * k_cols);

    for (uint32_t k_v4_base = 0u; k_v4_base < n_v4_tot; k_v4_base += 64u) {
        const uint32_t total_items = B * 64u;
        for (uint32_t idx = tid; idx < total_items; idx += 128u) {
            const uint32_t b = idx >> 6;
            const uint32_t lv4 = idx & 63u;
            const uint32_t gv4 = k_v4_base + lv4;
            x_lds[b][lv4] = (gv4 < n_v4_tot)
                ? hix2_gload_u4<false>(reinterpret_cast<G_CPTR(uint4)>(x_base + static_cast<uint64_t>(b) * seg.ldx) + gv4)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        const uint32_t g0 = k_v4_base + lane;
        const uint32_t g1 = g0 + 32u;
        const bool ok0 = row_valid && (g0 < n_v4_tot);
        const bool ok1 = row_valid && (g1 < n_v4_tot);
        const uint4 w0 = ok0 ? hix2_gload_u4<UseSlc>(w_row + g0) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 w1 = ok1 ? hix2_gload_u4<UseSlc>(w_row + g1) : make_uint4(0u, 0u, 0u, 0u);

        if (ok0) {
            if constexpr (BFixed != 0u) {
                #pragma unroll
                for (uint32_t b = 0u; b < BFixed; ++b) {
                    const uint4 x0 = x_lds[b][lane];
                    const uint4 x1 = x_lds[b][lane + 32u];
                    float s = hix2_dot_u4_f16(x0, w0, acc[b]);
                    if (ok1) s = hix2_dot_u4_f16(x1, w1, s);
                    acc[b] = s;
                }
            } else {
                #pragma unroll
                for (uint32_t b = 0u; b < HIX2_MAX_BATCH_DECODE; ++b) {
                    if (b < B_dyn) {
                        const uint4 x0 = x_lds[b][lane];
                        const uint4 x1 = x_lds[b][lane + 32u];
                        float s = hix2_dot_u4_f16(x0, w0, acc[b]);
                        if (ok1) s = hix2_dot_u4_f16(x1, w1, s);
                        acc[b] = s;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row_valid) {
        if constexpr (BFixed != 0u) {
            #pragma unroll
            for (uint32_t b = 0u; b < BFixed; ++b) {
                const float tot = hix2_wave_sum_f32(acc[b]);
                if (lane == 0u) hix2_store_dense_out(seg, b_base, row, b, tot);
            }
        } else {
            #pragma unroll
            for (uint32_t b = 0u; b < HIX2_MAX_BATCH_DECODE; ++b) {
                if (b < B_dyn) {
                    const float tot = hix2_wave_sum_f32(acc[b]);
                    if (lane == 0u) hix2_store_dense_out(seg, b_base, row, b, tot);
                }
            }
        }
    }
}

template <bool UseSlc>
__device__ __forceinline__ void hix2_batched_w8_loop(
    const Hix2BatchedDenseSeg& seg,
    uint32_t b_base,
    uint32_t B,
    uint32_t k_cols,
    uint32_t row,
    bool row_valid,
    uint32_t tid,
    uint32_t lane,
    uint4 (&x_lds)[HIX2_MAX_BATCH_DECODE][64],
    float (&acc)[HIX2_MAX_BATCH_DECODE]) {
    const uint32_t n_v4_w = (k_cols + 15u) >> 4;
    const uint32_t n_v4_x = (k_cols + 7u) >> 3;
    G_CPTR(uint16_t) x_base = reinterpret_cast<G_CPTR(uint16_t)>(seg.x_va) + static_cast<uint64_t>(b_base) * seg.ldx;
    G_CPTR(uint4) w_row = reinterpret_cast<G_CPTR(uint4)>(
        reinterpret_cast<G_CPTR(uint8_t)>(seg.w_va) + static_cast<uint64_t>(row) * k_cols);

    for (uint32_t k_v4_base = 0u; k_v4_base < n_v4_w; k_v4_base += 32u) {
        const uint32_t x_v4_base = k_v4_base * 2u;
        const uint32_t total_items = B * 64u;
        for (uint32_t idx = tid; idx < total_items; idx += 128u) {
            const uint32_t b = idx >> 6;
            const uint32_t lv4 = idx & 63u;
            const uint32_t gxv4 = x_v4_base + lv4;
            x_lds[b][lv4] = (gxv4 < n_v4_x)
                ? hix2_gload_u4<false>(reinterpret_cast<G_CPTR(uint4)>(x_base + static_cast<uint64_t>(b) * seg.ldx) + gxv4)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        const uint32_t gv4_w = k_v4_base + lane;
        const bool active_k = row_valid && (gv4_w < n_v4_w);
        if (active_k) {
            const uint4 w4 = hix2_gload_u4<UseSlc>(w_row + gv4_w);
            const uint32_t neg1152 = 0xE480E480u;
            auto dec_pair = [&](uint32_t w_u8_4, uint32_t sel) -> uint32_t {
                const __half2 h = __hadd2(
                    __builtin_bit_cast(__half2, hix2_v_perm_u32(0x64646464u, w_u8_4, sel)),
                    __builtin_bit_cast(__half2, neg1152));
                return __builtin_bit_cast(uint32_t, h);
            };
            const uint32_t d0 = dec_pair(w4.x, 0x04010400u);
            const uint32_t d1 = dec_pair(w4.x, 0x04030402u);
            const uint32_t d2 = dec_pair(w4.y, 0x04010400u);
            const uint32_t d3 = dec_pair(w4.y, 0x04030402u);
            const uint32_t d4 = dec_pair(w4.z, 0x04010400u);
            const uint32_t d5 = dec_pair(w4.z, 0x04030402u);
            const uint32_t d6 = dec_pair(w4.w, 0x04010400u);
            const uint32_t d7 = dec_pair(w4.w, 0x04030402u);

            #pragma unroll
            for (uint32_t b = 0u; b < HIX2_MAX_BATCH_DECODE; ++b) {
                if (b < B) {
                    const uint4 xa = x_lds[b][lane * 2u + 0u];
                    const uint4 xb = x_lds[b][lane * 2u + 1u];
                    float s = acc[b];
                    s = hix2_dot2_u32(xa.x, d0, s);
                    s = hix2_dot2_u32(xa.y, d1, s);
                    s = hix2_dot2_u32(xa.z, d2, s);
                    s = hix2_dot2_u32(xa.w, d3, s);
                    s = hix2_dot2_u32(xb.x, d4, s);
                    s = hix2_dot2_u32(xb.y, d5, s);
                    s = hix2_dot2_u32(xb.z, d6, s);
                    s = hix2_dot2_u32(xb.w, d7, s);
                    acc[b] = s;
                }
            }
        }
        __syncthreads();
    }

    if (row_valid) {
        const float row_sc = reinterpret_cast<G_CPTR(float)>(seg.w_scale_va)[row];
        #pragma unroll
        for (uint32_t b = 0u; b < HIX2_MAX_BATCH_DECODE; ++b) {
            if (b < B) {
                const float tot = hix2_wave_sum_f32(acc[b]) * row_sc;
                if (lane == 0u) hix2_store_dense_out(seg, b_base, row, b, tot);
            }
        }
    }
}

template <bool UseSlc>
__device__ __forceinline__ void hix2_gemv_f16_multi_impl(const Hix2BatchedDenseMultiArgs& args) {
    uint32_t tile_idx = static_cast<uint32_t>(blockIdx.x);
    const uint32_t seg_i = hix2_locate_dense_seg(args, tile_idx);
    if (seg_i >= args.num_segs) return;
    const Hix2BatchedDenseSeg seg = args.segs[seg_i];
    if (seg.w_scale_va != 0u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = tile_idx * 4u + wave;
    if (row >= seg.n_rows) return;

    const uint32_t k_cols = args.k_cols;
    const uint32_t n_v4_tot = (k_cols + 7u) >> 3;
    G_CPTR(uint4) x4_base = reinterpret_cast<G_CPTR(uint4)>(seg.x_va);
    G_CPTR(uint4) w_row = reinterpret_cast<G_CPTR(uint4)>(
        reinterpret_cast<G_CPTR(uint16_t)>(seg.w_va) + static_cast<uint64_t>(row) * k_cols);

    float s0 = 0.0f;
    float s1 = 0.0f;
    uint32_t k_v4_base = 0u;
    for (; k_v4_base + 128u <= n_v4_tot; k_v4_base += 128u) {
        const uint32_t g0 = k_v4_base + lane;
        const uint32_t g1 = g0 + 32u;
        const uint32_t g2 = g0 + 64u;
        const uint32_t g3 = g0 + 96u;
        const uint4 w0 = hix2_gload_u4<UseSlc>(w_row + g0);
        const uint4 w1 = hix2_gload_u4<UseSlc>(w_row + g1);
        const uint4 w2 = hix2_gload_u4<UseSlc>(w_row + g2);
        const uint4 w3 = hix2_gload_u4<UseSlc>(w_row + g3);
        const uint4 x0 = x4_base[g0];
        const uint4 x1 = x4_base[g1];
        const uint4 x2 = x4_base[g2];
        const uint4 x3 = x4_base[g3];
        s0 = hix2_dot_u4_f16(x0, w0, s0);
        s1 = hix2_dot_u4_f16(x1, w1, s1);
        s0 = hix2_dot_u4_f16(x2, w2, s0);
        s1 = hix2_dot_u4_f16(x3, w3, s1);
    }
    for (; k_v4_base < n_v4_tot; k_v4_base += 32u) {
        const uint32_t gv4 = k_v4_base + lane;
        if (gv4 < n_v4_tot) {
            s0 = hix2_dot_u4_f16(x4_base[gv4], hix2_gload_u4<UseSlc>(w_row + gv4), s0);
        }
    }
    const float tot = hix2_wave_sum_f32(s0 + s1);
    if (lane == 0u) hix2_store_dense_out(seg, 0u, row, 0u, tot);
}

__device__ __forceinline__ void hix2_store_gemv_out(
    G_PTR(uint16_t) out16_g,
    G_PTR(float) out32_g,
    uint32_t m_idx,
    uint32_t n_rows,
    uint32_t row,
    float val) {
    const uint64_t out_idx = static_cast<uint64_t>(m_idx) * n_rows + row;
    if (out32_g != nullptr) {
        out32_g[out_idx] = val;
    }
    if (out16_g != nullptr) {
        out16_g[out_idx] = hix2_f2h_bits(val);
    }
}

__device__ __forceinline__ uint4 hix2_load_u4_or_zero(
    G_CPTR(uint4) p,
    uint64_t off,
    bool cond) {
    if (cond) return p[off];
    return make_uint4(0u, 0u, 0u, 0u);
}

template <uint32_t NM, bool ExactM>
__device__ __forceinline__ void hix2_gemv_m8_dot_step(
    uint4 wv,
    G_CPTR(uint4) x4,
    uint32_t p,
    uint32_t n_v4,
    uint32_t rem_m,
    float (&acc)[NM]) {
    if constexpr (NM == 1u) {
        const uint4 xa = x4[p];
        acc[0] = hix2_dot_u4_f16(xa, wv, acc[0]);
    } else if constexpr (NM > 6u) {
        // Keep NM=7..8 inside <=80 VGPRs (without v_movrel) while preserving 2-accumulator parity.
        #pragma unroll
        for (uint32_t m = 0u; m < NM; ++m) {
            if (ExactM || m < rem_m) {
                const uint4 xcur = x4[static_cast<uint64_t>(m) * n_v4 + p];
                acc[m] = hix2_dot_u4_f16(xcur, wv, acc[m]);
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    } else {
        uint4 xa = x4[p];
        uint4 xb = hix2_load_u4_or_zero(x4, static_cast<uint64_t>(n_v4) + p, ExactM || rem_m > 1u);
        #pragma unroll
        for (uint32_t m = 0u; m < NM; ++m) {
            const uint4 xcur = ((m & 1u) == 0u) ? xa : xb;
            if (m + 2u < NM && (ExactM || (m + 2u) < rem_m)) {
                const uint4 xnxt = x4[static_cast<uint64_t>(m + 2u) * n_v4 + p];
                if ((m & 1u) == 0u) xa = xnxt;
                else xb = xnxt;
            }
            if (ExactM || m < rem_m) {
                acc[m] = hix2_dot_u4_f16(xcur, wv, acc[m]);
            }
        }
    }
}

template <uint32_t NM, bool ExactM>
__device__ __forceinline__ void hix2_dense_gemv_f16_m8_v4(
    G_CPTR(uint16_t) x_base_g,
    G_CPTR(uint16_t) w_row_g,
    G_PTR(uint16_t) out16_g,
    G_PTR(float) out32_g,
    uint32_t m_base,
    uint32_t rem_m,
    uint32_t n_rows,
    uint32_t k_cols,
    uint32_t eff_slc,
    uint32_t lane,
    uint32_t row) {
    const uint32_t n_v4 = k_cols >> 3;
    G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(x_base_g);
    G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(w_row_g);

    // Match hix2_dense_gemv_f16's 2-accumulator (s0+s1, k+=64) reduction order for all M<=8
    // so ragged/batched prefills (rem_m=7..8) are bit-identical to solo M<=6 and M=1.
    float acc0[NM];
    float acc1[NM];
    #pragma unroll
    for (uint32_t m = 0u; m < NM; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }
    uint32_t k = 0u;
    for (; k + 64u <= n_v4; k += 64u) {
        {
            const uint4 wv0 = hix2_load_uint4_slc(w4 + k + lane, eff_slc);
            hix2_gemv_m8_dot_step<NM, ExactM>(wv0, x4, k + lane, n_v4, rem_m, acc0);
        }
        {
            const uint4 wv1 = hix2_load_uint4_slc(w4 + k + lane + 32u, eff_slc);
            hix2_gemv_m8_dot_step<NM, ExactM>(wv1, x4, k + lane + 32u, n_v4, rem_m, acc1);
        }
    }
    for (; k + lane < n_v4; k += 32u) {
        const uint4 wv = hix2_load_uint4_slc(w4 + k + lane, eff_slc);
        hix2_gemv_m8_dot_step<NM, ExactM>(wv, x4, k + lane, n_v4, rem_m, acc0);
    }
    #pragma unroll
    for (uint32_t m = 0u; m < NM; ++m) acc0[m] += acc1[m];

    if constexpr (NM == 1u) {
        acc0[0] = hix2_wave_sum_f32(acc0[0]);
    } else if constexpr (NM == 2u) {
        hix2_wave_sum2_f32(acc0[0], acc0[1]);
    } else if constexpr (NM == 4u) {
        hix2_wave_sum4_f32(acc0[0], acc0[1], acc0[2], acc0[3]);
    } else if constexpr (NM == 6u) {
        hix2_wave_sum4_f32(acc0[0], acc0[1], acc0[2], acc0[3]);
        hix2_wave_sum2_f32(acc0[4], acc0[5]);
    } else {
        hix2_wave_sum4_f32(acc0[0], acc0[1], acc0[2], acc0[3]);
        hix2_wave_sum4_f32(acc0[4], acc0[5], acc0[6], acc0[7]);
    }

    if (lane == 0u) {
        #pragma unroll
        for (uint32_t ti = 0u; ti < NM; ++ti) {
            if (ExactM || ti < rem_m) {
                hix2_store_gemv_out(out16_g, out32_g, m_base + ti, n_rows, row, acc0[ti]);
            }
        }
    }
}

__device__ __forceinline__ void hix2_dense_gemv_f16_m8_dispatch_m(
    G_CPTR(uint16_t) x_base_g,
    G_CPTR(uint16_t) w_row_g,
    G_PTR(uint16_t) out16_g,
    G_PTR(float) out32_g,
    uint32_t m_base,
    uint32_t rem_m,
    uint32_t n_rows,
    uint32_t k_cols,
    uint32_t eff_slc,
    uint32_t lane,
    uint32_t row) {
    switch (rem_m) {
        case 1u:
            hix2_dense_gemv_f16_m8_v4<1u, true>(
                x_base_g, w_row_g, out16_g, out32_g, m_base, 1u, n_rows, k_cols, eff_slc, lane, row);
            break;
        case 2u:
            hix2_dense_gemv_f16_m8_v4<2u, true>(
                x_base_g, w_row_g, out16_g, out32_g, m_base, 2u, n_rows, k_cols, eff_slc, lane, row);
            break;
        case 4u:
            hix2_dense_gemv_f16_m8_v4<4u, true>(
                x_base_g, w_row_g, out16_g, out32_g, m_base, 4u, n_rows, k_cols, eff_slc, lane, row);
            break;
        case 6u:
            hix2_dense_gemv_f16_m8_v4<6u, true>(
                x_base_g, w_row_g, out16_g, out32_g, m_base, 6u, n_rows, k_cols, eff_slc, lane, row);
            break;
        case 8u:
            hix2_dense_gemv_f16_m8_v4<8u, true>(
                x_base_g, w_row_g, out16_g, out32_g, m_base, 8u, n_rows, k_cols, eff_slc, lane, row);
            break;
        default:
            if (rem_m <= 6u) {
                hix2_dense_gemv_f16_m8_v4<6u, false>(
                    x_base_g, w_row_g, out16_g, out32_g, m_base, rem_m, n_rows, k_cols, eff_slc, lane, row);
            } else {
                hix2_dense_gemv_f16_m8_v4<8u, false>(
                    x_base_g, w_row_g, out16_g, out32_g, m_base, rem_m, n_rows, k_cols, eff_slc, lane, row);
            }
            break;
    }
}

} // namespace

// Fast zero-LDS 1-row/wave FP16 GEMV for M=1: grid=(sum((n_rows+3)/4), 1, 1), block=(128).
extern "C" __global__ __launch_bounds__(128)
void hix2_gemv_f16_multi(Hix2BatchedDenseMultiArgs args) {
    if (args.m_batch == 0u || args.num_segs == 0u) return;
    if (args.use_slc != 0u) {
        hix2_gemv_f16_multi_impl<true>(args);
    } else {
        hix2_gemv_f16_multi_impl<false>(args);
    }
}

// Multi-M FP16 GEMV reading weights once per up to 8 tokens (4 rows/CTA, 1 wave/row):
//   grid = ((n_rows + 3)/4, (m_tokens + 7)/8, 1)
//   block = (128, 1, 1)
extern "C" __global__ __launch_bounds__(128)
void hix2_dense_gemv_f16_m8(Hix2DenseGemvArgs args) {
    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * 8u;
    if (m_base >= args.m_tokens || args.n_rows == 0u || args.k_cols == 0u) return;
    const uint32_t rem_raw = args.m_tokens - m_base;
    const uint32_t rem_m = (rem_raw > 8u) ? 8u : rem_raw;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    if (row >= args.n_rows) return;

    const uint32_t eff_slc = (args.use_slc != 0u || static_cast<uint32_t>(gridDim.y) == 1u) ? 1u : 0u;
    G_CPTR(uint16_t) x_base_g = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(m_base) * args.k_cols;
    const uint64_t w_row_va = args.w_va + static_cast<uint64_t>(row) * args.k_cols * 2ull;
    const uint32_t w_lo = hix2_readfirst_u32(static_cast<uint32_t>(w_row_va));
    const uint32_t w_hi = hix2_readfirst_u32(static_cast<uint32_t>(w_row_va >> 32));
    G_CPTR(uint16_t) w_row_g = reinterpret_cast<G_CPTR(uint16_t)>(
        static_cast<uint64_t>(w_lo) | (static_cast<uint64_t>(w_hi) << 32));
    G_PTR(uint16_t) out16_g = reinterpret_cast<G_PTR(uint16_t)>(args.out_f16_va);
    G_PTR(float) out32_g = reinterpret_cast<G_PTR(float)>(args.out_f32_va);

    const bool can_v4 = ((args.k_cols & 7u) == 0u) &&
        (((reinterpret_cast<uint64_t>(x_base_g) | reinterpret_cast<uint64_t>(w_row_g)) & 15ull) == 0ull);
    if (can_v4) {
        hix2_dense_gemv_f16_m8_dispatch_m(
            x_base_g, w_row_g, out16_g, out32_g, m_base, rem_m, args.n_rows, args.k_cols, eff_slc, lane, row);
        return;
    }

    float acc[8];
    #pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) acc[m] = 0.0f;
    const bool can_u32 = ((args.k_cols & 1u) == 0u) &&
        (((reinterpret_cast<uint64_t>(x_base_g) | reinterpret_cast<uint64_t>(w_row_g)) & 3ull) == 0ull);
    if (can_u32) {
        G_CPTR(uint32_t) x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(x_base_g);
        G_CPTR(uint32_t) w_u32 = reinterpret_cast<G_CPTR(uint32_t)>(w_row_g);
        const uint32_t n_pairs = args.k_cols >> 1;
        for (uint32_t p = lane; p < n_pairs; p += 32u) {
            const uint32_t wv = (eff_slc != 0u) ? __builtin_nontemporal_load(w_u32 + p) : w_u32[p];
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < rem_m) {
                    acc[m] = hix2_dot2_u32(x_u32[static_cast<uint64_t>(m) * n_pairs + p], wv, acc[m]);
                }
            }
        }
    } else {
        for (uint32_t p = lane; p < args.k_cols; p += 32u) {
            const float wv = hix2_h_bits2f(w_row_g[p]);
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < rem_m) {
                    acc[m] += hix2_h_bits2f(x_base_g[static_cast<uint64_t>(m) * args.k_cols + p]) * wv;
                }
            }
        }
    }

    hix2_wave_sum4_f32(acc[0], acc[1], acc[2], acc[3]);
    hix2_wave_sum4_f32(acc[4], acc[5], acc[6], acc[7]);
    if (lane == 0u) {
        #pragma unroll
        for (uint32_t m = 0u; m < 8u; ++m) {
            if (m < rem_m) {
                hix2_store_gemv_out(out16_g, out32_g, m_base + m, args.n_rows, row, acc[m]);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128)
void hix2_batched_dense_multi(Hix2BatchedDenseMultiArgs args) {
    __shared__ uint4 x_lds[HIX2_MAX_BATCH_DECODE][64];

    const uint32_t b_base = static_cast<uint32_t>(blockIdx.y) * HIX2_MAX_BATCH_DECODE;
    if (args.m_batch == 0u || b_base >= args.m_batch) return;
    const uint32_t B_rem = args.m_batch - b_base;
    const uint32_t B = (B_rem > HIX2_MAX_BATCH_DECODE) ? HIX2_MAX_BATCH_DECODE : B_rem;

    uint32_t tile_idx = static_cast<uint32_t>(blockIdx.x);
    const uint32_t seg_i = hix2_locate_dense_seg(args, tile_idx);
    if (seg_i >= args.num_segs) return;

    const Hix2BatchedDenseSeg seg = args.segs[seg_i];
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = tile_idx * 4u + wave;
    const bool row_valid = (row < seg.n_rows);
    const uint32_t k_cols = args.k_cols;

    float acc[HIX2_MAX_BATCH_DECODE];
    #pragma unroll
    for (uint32_t b = 0u; b < HIX2_MAX_BATCH_DECODE; ++b) acc[b] = 0.0f;

    const bool use_slc = (args.use_slc != 0u);
    if (seg.w_scale_va == 0u) {
        switch (B) {
            case 1u:
                if (use_slc) hix2_batched_fp16_loop<1u, true>(seg, b_base, B, k_cols, row, row_valid, tid, lane, x_lds, acc);
                else hix2_batched_fp16_loop<1u, false>(seg, b_base, B, k_cols, row, row_valid, tid, lane, x_lds, acc);
                break;
            case 2u:
                if (use_slc) hix2_batched_fp16_loop<2u, true>(seg, b_base, B, k_cols, row, row_valid, tid, lane, x_lds, acc);
                else hix2_batched_fp16_loop<2u, false>(seg, b_base, B, k_cols, row, row_valid, tid, lane, x_lds, acc);
                break;
            case 4u:
                if (use_slc) hix2_batched_fp16_loop<4u, true>(seg, b_base, B, k_cols, row, row_valid, tid, lane, x_lds, acc);
                else hix2_batched_fp16_loop<4u, false>(seg, b_base, B, k_cols, row, row_valid, tid, lane, x_lds, acc);
                break;
            case 8u:
                if (use_slc) hix2_batched_fp16_loop<8u, true>(seg, b_base, B, k_cols, row, row_valid, tid, lane, x_lds, acc);
                else hix2_batched_fp16_loop<8u, false>(seg, b_base, B, k_cols, row, row_valid, tid, lane, x_lds, acc);
                break;
            default:
                if (use_slc) hix2_batched_fp16_loop<0u, true>(seg, b_base, B, k_cols, row, row_valid, tid, lane, x_lds, acc);
                else hix2_batched_fp16_loop<0u, false>(seg, b_base, B, k_cols, row, row_valid, tid, lane, x_lds, acc);
                break;
        }
    } else {
        if (use_slc) {
            hix2_batched_w8_loop<true>(seg, b_base, B, k_cols, row, row_valid, tid, lane, x_lds, acc);
        } else {
            hix2_batched_w8_loop<false>(seg, b_base, B, k_cols, row, row_valid, tid, lane, x_lds, acc);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. MoE Weighted Accumulation Helpers
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_moe_weighted_accum_f32(
    const uint16_t* __restrict__ expert_outs,
    const float* __restrict__ topk_weights,
    float* __restrict__ out_f32,
    uint32_t m_tokens,
    uint32_t hidden_size,
    uint32_t top_k,
    uint32_t pad) {
    (void)pad;
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256u + static_cast<uint64_t>(threadIdx.x);
    const uint64_t total = static_cast<uint64_t>(m_tokens) * hidden_size;
    if (idx >= total) {
        return;
    }
    G_CPTR(uint16_t) eo = reinterpret_cast<G_CPTR(uint16_t)>(reinterpret_cast<uint64_t>(expert_outs));
    G_CPTR(float) wts = reinterpret_cast<G_CPTR(float)>(reinterpret_cast<uint64_t>(topk_weights));
    G_PTR(float) dst = reinterpret_cast<G_PTR(float)>(reinterpret_cast<uint64_t>(out_f32));
    const uint64_t t = idx / hidden_size;
    const uint64_t h = idx - t * hidden_size;
    const uint64_t p_base = t * top_k;
    float acc = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        const float w = wts[p_base + k];
        const float v = hix2_h_bits2f(eo[(p_base + k) * hidden_size + h]);
        acc += w * v;
    }
    dst[idx] = acc;
}

extern "C" __global__ __launch_bounds__(256)
void hix2_moe_weighted_sum_f32(
    uint64_t expert_outs_va,
    uint64_t router_wts_va,
    uint64_t out_f32_va,
    uint32_t m_tokens,
    uint32_t hidden_size,
    uint32_t top_k) {
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * 32u;
    if (m_base >= m_tokens) return;
    const uint32_t m_end = ((m_base + 32u) < m_tokens) ? (m_base + 32u) : m_tokens;
    G_CPTR(uint16_t) eo = reinterpret_cast<G_CPTR(uint16_t)>(expert_outs_va);
    G_CPTR(float) wts = reinterpret_cast<G_CPTR(float)>(router_wts_va);
    G_PTR(float) dst = reinterpret_cast<G_PTR(float)>(out_f32_va);
    const uint32_t m_cnt = m_end - m_base;
    if (top_k <= 16u) {
        __shared__ float s_wts[32u * 16u];
        const uint32_t tot_w = m_cnt * top_k;
        for (uint32_t i = static_cast<uint32_t>(threadIdx.x); i < tot_w; i += 256u) {
            s_wts[i] = wts[static_cast<uint64_t>(m_base) * top_k + i];
        }
        __syncthreads();
        if (c >= hidden_size) return;
        for (uint32_t dm = 0u; dm < m_cnt; ++dm) {
            const uint32_t m = m_base + dm;
            const uint64_t p_base = static_cast<uint64_t>(m) * top_k;
            const uint32_t s_base = dm * top_k;
            float s = 0.0f;
            for (uint32_t k = 0u; k < top_k; ++k) {
                s += s_wts[s_base + k] * hix2_h_bits2f(eo[(p_base + k) * hidden_size + c]);
            }
            dst[static_cast<uint64_t>(m) * hidden_size + c] = s;
        }
        return;
    }
    if (c >= hidden_size) return;
    for (uint32_t m = m_base; m < m_end; ++m) {
        const uint64_t p_base = static_cast<uint64_t>(m) * top_k;
        float s = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            s += wts[p_base + k] * hix2_h_bits2f(eo[(p_base + k) * hidden_size + c]);
        }
        dst[static_cast<uint64_t>(m) * hidden_size + c] = s;
    }
}

// ---------------------------------------------------------------------------
// 5. Device Copy Helpers
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_copy_f32(uint64_t src_va, uint64_t dst_va, uint32_t count) {
    const uint32_t i = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (i < count) {
        reinterpret_cast<G_PTR(float)>(dst_va)[i] = reinterpret_cast<G_CPTR(float)>(src_va)[i];
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_copy_bytes_u32(Hix2CopyBytesU32Args args) {
    const uint32_t tid_g = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t stride_g = static_cast<uint32_t>(gridDim.x) * 256u;
    const uint32_t count = args.count_u32;
    const uint32_t vec_cnt = count >> 2;
    G_CPTR(uint4) src4 = reinterpret_cast<G_CPTR(uint4)>(args.src_va);
    G_PTR(uint4) dst4 = reinterpret_cast<G_PTR(uint4)>(args.dst_va);
    for (uint32_t i = tid_g; i < vec_cnt; i += stride_g) {
        dst4[i] = src4[i];
    }
    const uint32_t tail_base = vec_cnt << 2;
    G_CPTR(uint32_t) src1 = reinterpret_cast<G_CPTR(uint32_t)>(args.src_va);
    G_PTR(uint32_t) dst1 = reinterpret_cast<G_PTR(uint32_t)>(args.dst_va);
    for (uint32_t i = tail_base + tid_g; i < count; i += stride_g) {
        dst1[i] = src1[i];
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_batch_copy_u32(Hix2BatchCopyArgs args) {
    const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
    if (bid >= args.num_descs) return;
    const Hix2BatchCopyDesc d = reinterpret_cast<G_CPTR(Hix2BatchCopyDesc)>(args.descs_va)[bid];
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t count = d.count_u32;
    const uint32_t vec_cnt = (((d.dst_va | d.src_va) & 15ull) == 0ull) ? (count >> 2) : 0u;
    G_PTR(uint4) dst4 = reinterpret_cast<G_PTR(uint4)>(d.dst_va);
    if (d.src_va == 0ull) {
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        for (uint32_t i = tid; i < vec_cnt; i += 256u) {
            dst4[i] = zero4;
        }
        G_PTR(uint32_t) dst1 = reinterpret_cast<G_PTR(uint32_t)>(d.dst_va);
        for (uint32_t i = (vec_cnt << 2) + tid; i < count; i += 256u) {
            dst1[i] = 0u;
        }
    } else {
        G_CPTR(uint4) src4 = reinterpret_cast<G_CPTR(uint4)>(d.src_va);
        for (uint32_t i = tid; i < vec_cnt; i += 256u) {
            dst4[i] = src4[i];
        }
        G_CPTR(uint32_t) src1 = reinterpret_cast<G_CPTR(uint32_t)>(d.src_va);
        G_PTR(uint32_t) dst1 = reinterpret_cast<G_PTR(uint32_t)>(d.dst_va);
        for (uint32_t i = (vec_cnt << 2) + tid; i < count; i += 256u) {
            dst1[i] = src1[i];
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Softcap + Deterministic Argmax & Seeded Top-K/Top-P Logit Samplers
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_softcap_argmax_f32(Hix2SoftcapArgmaxArgs args) {
    softcap_argmax_impl(
        reinterpret_cast<G_PTR(float)>(args.logits_va),
        args.vocab_size,
        args.softcap,
        nullptr,
        reinterpret_cast<G_PTR(uint32_t)>(args.out_tok_va));
}

extern "C" __global__ __launch_bounds__(256)
void hix2_softcap_argmax_val_f32(
    uint64_t logits_va,
    uint64_t out_val_va,
    uint64_t out_idx_va,
    uint32_t vocab_size,
    float softcap) {
    softcap_argmax_impl(
        reinterpret_cast<G_PTR(float)>(logits_va),
        vocab_size,
        softcap,
        reinterpret_cast<G_PTR(float)>(out_val_va),
        reinterpret_cast<G_PTR(uint32_t)>(out_idx_va));
}

extern "C" __global__ __launch_bounds__(256)
void hix2_batched_softcap_argmax(Hix2BatchedSoftcapArgmaxArgs args) {
    const uint32_t b = static_cast<uint32_t>(blockIdx.x);
    if (b >= args.m_batch) return;
    G_PTR(float) logits = reinterpret_cast<G_PTR(float)>(args.logits_va) + static_cast<uint64_t>(b) * args.vocab_size;
    G_PTR(uint32_t) out_tok = reinterpret_cast<G_PTR(uint32_t)>(args.out_tok_va) + b;
    softcap_argmax_impl(logits, args.vocab_size, args.softcap, nullptr, out_tok);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_softcap_argmax_part_f32(Hix2SoftcapArgmaxPartArgs args) {
    __shared__ float s_val[8];
    __shared__ uint32_t s_idx[8];

    const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t stride_g = static_cast<uint32_t>(gridDim.x) * 256u;
    const uint32_t n = args.vocab_size;
    G_PTR(float) logits = reinterpret_cast<G_PTR(float)>(args.logits_va);

    float bv = -1.0e30f;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = bid * 256u + tid; i < n; i += stride_g) {
        float v = logits[i];
        if (args.softcap > 0.0f) {
            v = tanhf(v / args.softcap) * args.softcap;
            logits[i] = v;
        }
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
    hix2_block_argmax_256(bv, bi, tid, s_val, s_idx);
    if (tid == 0u) {
        reinterpret_cast<G_PTR(float)>(args.part_val_va)[bid] = s_val[0];
        reinterpret_cast<G_PTR(uint32_t)>(args.part_idx_va)[bid] = s_idx[0];
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_softcap_argmax_final_f32(Hix2SoftcapArgmaxFinalArgs args) {
    __shared__ float s_val[8];
    __shared__ uint32_t s_idx[8];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t n = args.num_parts;
    G_CPTR(float) part_val = reinterpret_cast<G_CPTR(float)>(args.part_val_va);
    G_CPTR(uint32_t) part_idx = reinterpret_cast<G_CPTR(uint32_t)>(args.part_idx_va);

    float bv = -1.0e30f;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = tid; i < n; i += 256u) {
        const float v = part_val[i];
        const uint32_t idx = part_idx[i];
        if (v > bv || (v == bv && idx < bi)) {
            bv = v;
            bi = idx;
        }
    }
    hix2_block_argmax_256(bv, bi, tid, s_val, s_idx);
    if (tid == 0u) {
        *reinterpret_cast<G_PTR(uint32_t)>(args.out_tok_va) = s_idx[0];
        if (args.out_val_va != 0ull) {
            *reinterpret_cast<G_PTR(float)>(args.out_val_va) = s_val[0];
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_sample_logits_f32(Hix2SampleLogitsArgs args) {
    __shared__ Hix2SampleSmem sm;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    if (args.vocab_size == 0u) return;
    const uint32_t tok = hix2_sample_logits_block256<true>(
        reinterpret_cast<G_PTR(float)>(args.logits_va),
        args.vocab_size, args.softcap, args.temperature, args.top_p,
        args.top_k, args.rand_u01, tid, &sm);
    if (tid == 0u) *reinterpret_cast<G_PTR(uint32_t)>(args.out_tok_va) = tok;
}
