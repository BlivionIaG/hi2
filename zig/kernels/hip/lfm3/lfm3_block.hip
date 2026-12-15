// LFM block primitives shared by every LFM3-Omni stack (backbone, audio encoder,
// depthformer, vision tower, codec decoder). FP16 activations, FP32 accumulation.
#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_wmma.h"
#include "hix2_dense_gemm.h"
#include "hix2_mega_sync.h"

namespace {

__device__ __forceinline__ float lfm3_block_sum_256(float v, float* s_red) {
    v = hix2_wave_sum_f32(v);
    const uint32_t wave = threadIdx.x >> 5;
    if ((threadIdx.x & 31u) == 0u) s_red[wave] = v;
    __syncthreads();
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sum += s_red[i];
    __syncthreads();
    return sum;
}

} // namespace

// out[t,:] = embed[ids[t],:]      grid=(M), block=(256); hidden even.
extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_embed_gather_f16(Hix2Lfm3EmbedArgs a) {
    G_CPTR(uint32_t) __restrict__ ids = reinterpret_cast<G_CPTR(uint32_t)>(a.ids_va);
    const uint32_t id = ids[blockIdx.x];
    if ((a.hidden & 7u) == 0u && ((a.embed_va | a.out_va) & 15u) == 0u) {
        G_CPTR(uint4) __restrict__ src4 = reinterpret_cast<G_CPTR(uint4)>(a.embed_va);
        G_PTR(uint4) __restrict__ dst4 = reinterpret_cast<G_PTR(uint4)>(a.out_va);
        const uint32_t v4s = a.hidden >> 3;
        const uint64_t row = static_cast<uint64_t>(id) * v4s;
        const uint64_t o = static_cast<uint64_t>(blockIdx.x) * v4s;
        for (uint32_t i = threadIdx.x; i < v4s; i += 256u) dst4[o + i] = src4[row + i];
        return;
    }
    G_CPTR(uint32_t) __restrict__ src = reinterpret_cast<G_CPTR(uint32_t)>(a.embed_va);
    G_PTR(uint32_t) __restrict__ dst = reinterpret_cast<G_PTR(uint32_t)>(a.out_va);
    const uint32_t words = a.hidden / 2u;
    const uint64_t row = static_cast<uint64_t>(id) * words;
    const uint64_t o = static_cast<uint64_t>(blockIdx.x) * words;
    for (uint32_t i = threadIdx.x; i < words; i += 256u) dst[o + i] = src[row + i];
}

// out[t,:] = (resid ? resid[t,:] : 0) + rmsnorm(x[t,:]) * w      grid=(M), block=(256)
// resid may alias out (in-place residual add). Sandwich norms use resid != null.
extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_rmsnorm_f16(Hix2Lfm3RmsNormArgs a) {
    G_CPTR(uint16_t) x = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va);
    G_CPTR(uint16_t) w = reinterpret_cast<G_CPTR(uint16_t)>(a.w_va);
    G_CPTR(uint16_t) resid = reinterpret_cast<G_CPTR(uint16_t)>(a.resid_va);
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    const uint32_t hidden = a.hidden;
    const float eps = a.eps;
    __shared__ float s_red[8];
    const uint64_t off = static_cast<uint64_t>(blockIdx.x) * hidden;

    if (hidden <= 2048u && (hidden & 7u) == 0u &&
        ((a.x_va | a.w_va | a.out_va | a.resid_va) & 15u) == 0u) {
        const uint32_t nv4 = hidden >> 3;
        const bool active = threadIdx.x < nv4;
        float xv[8];
        float sq = 0.0f;
        if (active) {
            const uint4 x4 = reinterpret_cast<G_CPTR(uint4)>(x + off)[threadIdx.x];
            const uint32_t words[4] = { x4.x, x4.y, x4.z, x4.w };
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                hix2_unpack_h2_word(words[k], xv[2 * k], xv[2 * k + 1]);
                sq += xv[2 * k] * xv[2 * k] + xv[2 * k + 1] * xv[2 * k + 1];
            }
        }
        const float inv = rsqrtf(lfm3_block_sum_256(sq, s_red) / static_cast<float>(hidden) + eps);
        if (active) {
            const uint4 w4 = reinterpret_cast<G_CPTR(uint4)>(w)[threadIdx.x];
            const uint32_t ww[4] = { w4.x, w4.y, w4.z, w4.w };
            uint4 r4 = make_uint4(0u, 0u, 0u, 0u);
            if (resid != nullptr) r4 = reinterpret_cast<G_CPTR(uint4)>(resid + off)[threadIdx.x];
            const uint32_t rw[4] = { r4.x, r4.y, r4.z, r4.w };
            uint32_t ow[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float w0, w1;
                hix2_unpack_h2_word(ww[k], w0, w1);
                float y0 = hix2_round_f16_f(xv[2 * k] * inv) * w0;
                float y1 = hix2_round_f16_f(xv[2 * k + 1] * inv) * w1;
                if (resid != nullptr) {
                    float r0, r1;
                    hix2_unpack_h2_word(rw[k], r0, r1);
                    y0 = hix2_round_f16_f(y0) + r0;
                    y1 = hix2_round_f16_f(y1) + r1;
                }
                ow[k] = hix2_pack_h2_bits(y0, y1);
            }
            reinterpret_cast<G_PTR(uint4)>(out + off)[threadIdx.x] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
        return;
    }

    float sq = 0.0f;
    for (uint32_t h = threadIdx.x; h < hidden; h += 256u) {
        const float v = hix2_h_bits2f(x[off + h]);
        sq += v * v;
    }
    const float inv = rsqrtf(lfm3_block_sum_256(sq, s_red) / static_cast<float>(hidden) + eps);
    for (uint32_t h = threadIdx.x; h < hidden; h += 256u) {
        // HF Lfm RMSNorm: normalize in fp32, round to fp16, then scale by weight.
        float y = hix2_round_f16_f(hix2_h_bits2f(x[off + h]) * inv) * hix2_h_bits2f(w[h]);
        if (resid != nullptr) y = hix2_round_f16_f(y) + hix2_h_bits2f(resid[off + h]);
        out[off + h] = hix2_f2h_bits(y);
    }
}

// Fused sandwich boundary: resid += rmsnorm(x) * w_post; out_next = rmsnorm(resid) * w_next.
// Eliminates an AQL drain and hidden-state round-trip between post_norm and next op/ffn norm.
extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_post_add_rmsnorm_f16(Hix2Lfm3PostAddRmsNormArgs a) {
    G_CPTR(uint16_t) __restrict__ x = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va);
    G_CPTR(uint16_t) __restrict__ wp = reinterpret_cast<G_CPTR(uint16_t)>(a.w_post_va);
    G_PTR(uint16_t) __restrict__ resid = reinterpret_cast<G_PTR(uint16_t)>(a.resid_va);
    G_CPTR(uint16_t) __restrict__ wn = reinterpret_cast<G_CPTR(uint16_t)>(a.w_next_va);
    G_PTR(uint16_t) __restrict__ out_next = reinterpret_cast<G_PTR(uint16_t)>(a.out_next_va);
    const uint32_t hidden = a.hidden;
    const float eps = a.eps;
    __shared__ float s_red[8];
    const uint64_t off = static_cast<uint64_t>(blockIdx.x) * hidden;

    if (hidden <= 2048u && (hidden & 7u) == 0u &&
        ((a.x_va | a.w_post_va | a.resid_va | a.w_next_va | a.out_next_va) & 15u) == 0u) {
        const uint32_t nv4 = hidden >> 3;
        const bool active = threadIdx.x < nv4;
        float xv[8];
        float sq1 = 0.0f;
        if (active) {
            const uint4 x4 = reinterpret_cast<G_CPTR(uint4)>(x + off)[threadIdx.x];
            const uint32_t words[4] = { x4.x, x4.y, x4.z, x4.w };
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                hix2_unpack_h2_word(words[k], xv[2 * k], xv[2 * k + 1]);
                sq1 += xv[2 * k] * xv[2 * k] + xv[2 * k + 1] * xv[2 * k + 1];
            }
        }
        const float inv1 = rsqrtf(lfm3_block_sum_256(sq1, s_red) / static_cast<float>(hidden) + eps);
        float sq2 = 0.0f;
        if (active) {
            const uint4 wp4 = reinterpret_cast<G_CPTR(uint4)>(wp)[threadIdx.x];
            const uint4 r4 = reinterpret_cast<G_CPTR(uint4)>(resid + off)[threadIdx.x];
            const uint32_t wpw[4] = { wp4.x, wp4.y, wp4.z, wp4.w };
            const uint32_t rw[4] = { r4.x, r4.y, r4.z, r4.w };
            uint32_t hw[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float w0, w1, r0, r1;
                hix2_unpack_h2_word(wpw[k], w0, w1);
                hix2_unpack_h2_word(rw[k], r0, r1);
                const float y0 = hix2_round_f16_f(hix2_round_f16_f(xv[2 * k] * inv1) * w0) + r0;
                const float y1 = hix2_round_f16_f(hix2_round_f16_f(xv[2 * k + 1] * inv1) * w1) + r1;
                hw[k] = hix2_pack_h2_bits(y0, y1);
                hix2_unpack_h2_word(hw[k], xv[2 * k], xv[2 * k + 1]);
                sq2 += xv[2 * k] * xv[2 * k] + xv[2 * k + 1] * xv[2 * k + 1];
            }
            reinterpret_cast<G_PTR(uint4)>(resid + off)[threadIdx.x] = make_uint4(hw[0], hw[1], hw[2], hw[3]);
        }
        const float inv2 = rsqrtf(lfm3_block_sum_256(sq2, s_red) / static_cast<float>(hidden) + eps);
        if (active) {
            const uint4 wn4 = reinterpret_cast<G_CPTR(uint4)>(wn)[threadIdx.x];
            const uint32_t wnw[4] = { wn4.x, wn4.y, wn4.z, wn4.w };
            uint32_t ow[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float w0, w1;
                hix2_unpack_h2_word(wnw[k], w0, w1);
                const float n0 = hix2_round_f16_f(xv[2 * k] * inv2) * w0;
                const float n1 = hix2_round_f16_f(xv[2 * k + 1] * inv2) * w1;
                ow[k] = hix2_pack_h2_bits(n0, n1);
            }
            reinterpret_cast<G_PTR(uint4)>(out_next + off)[threadIdx.x] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
        return;
    }

    float sq1 = 0.0f;
    for (uint32_t h = threadIdx.x; h < hidden; h += 256u) {
        const float v = hix2_h_bits2f(x[off + h]);
        sq1 += v * v;
    }
    const float inv1 = rsqrtf(lfm3_block_sum_256(sq1, s_red) / static_cast<float>(hidden) + eps);
    float sq2 = 0.0f;
    for (uint32_t h = threadIdx.x; h < hidden; h += 256u) {
        const float y = hix2_round_f16_f(hix2_round_f16_f(hix2_h_bits2f(x[off + h]) * inv1) * hix2_h_bits2f(wp[h])) + hix2_h_bits2f(resid[off + h]);
        const uint16_t hb = hix2_f2h_bits(y);
        resid[off + h] = hb;
        const float hf = hix2_h_bits2f(hb);
        sq2 += hf * hf;
    }
    const float inv2 = rsqrtf(lfm3_block_sum_256(sq2, s_red) / static_cast<float>(hidden) + eps);
    for (uint32_t h = threadIdx.x; h < hidden; h += 256u) {
        const float n = hix2_round_f16_f(hix2_h_bits2f(resid[off + h]) * inv2) * hix2_h_bits2f(wn[h]);
        out_next[off + h] = hix2_f2h_bits(n);
    }
}

// out[i] = a[i] + b[i]            grid=(ceil(n/256)), block=(256)
extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_add_f16(Hix2Lfm3AddArgs a) {
    G_CPTR(uint16_t) __restrict__ pa = reinterpret_cast<G_CPTR(uint16_t)>(a.a_va);
    G_CPTR(uint16_t) __restrict__ pb = reinterpret_cast<G_CPTR(uint16_t)>(a.b_va);
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256u + threadIdx.x;
    if (i >= a.n) return;
    out[i] = hix2_f2h_bits(hix2_h_bits2f(pa[i]) + hix2_h_bits2f(pb[i]));
}

// out[r,:] = LayerNorm(x[r,:]) * w + b (fp32 statistics)   grid=(rows), block=(256)
extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_layernorm_f16(Hix2Lfm3LayerNormArgs a) {
    G_CPTR(uint16_t) __restrict__ x = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va);
    G_CPTR(uint16_t) __restrict__ w = reinterpret_cast<G_CPTR(uint16_t)>(a.w_va);
    G_CPTR(uint16_t) __restrict__ b = reinterpret_cast<G_CPTR(uint16_t)>(a.b_va);
    G_PTR(uint16_t) __restrict__ out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    const uint32_t width = a.width;
    __shared__ float s_red[8];
    const uint64_t off = static_cast<uint64_t>(blockIdx.x) * width;

    if (width <= 2048u && (width & 7u) == 0u &&
        ((a.x_va | a.w_va | a.b_va | a.out_va) & 15u) == 0u) {
        const uint32_t nv4 = width >> 3;
        const bool active = threadIdx.x < nv4;
        float xv[8];
        float sum = 0.0f;
        if (active) {
            const uint4 x4 = reinterpret_cast<G_CPTR(uint4)>(x + off)[threadIdx.x];
            const uint32_t words[4] = { x4.x, x4.y, x4.z, x4.w };
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                hix2_unpack_h2_word(words[k], xv[2 * k], xv[2 * k + 1]);
                sum += xv[2 * k] + xv[2 * k + 1];
            }
        }
        const float inv_w = 1.0f / static_cast<float>(width);
        const float mean = lfm3_block_sum_256(sum, s_red) * inv_w;
        float sq = 0.0f;
        if (active) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float d = xv[k] - mean;
                xv[k] = d;
                sq += d * d;
            }
        }
        const float inv = rsqrtf(lfm3_block_sum_256(sq, s_red) * inv_w + a.eps);
        if (active) {
            const uint4 w4 = reinterpret_cast<G_CPTR(uint4)>(w)[threadIdx.x];
            const uint4 b4 = reinterpret_cast<G_CPTR(uint4)>(b)[threadIdx.x];
            const uint32_t ww[4] = { w4.x, w4.y, w4.z, w4.w };
            const uint32_t bw[4] = { b4.x, b4.y, b4.z, b4.w };
            uint32_t ow[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float w0, w1, b0, b1;
                hix2_unpack_h2_word(ww[k], w0, w1);
                hix2_unpack_h2_word(bw[k], b0, b1);
                ow[k] = hix2_pack_h2_bits(
                    xv[2 * k] * inv * w0 + b0,
                    xv[2 * k + 1] * inv * w1 + b1);
            }
            reinterpret_cast<G_PTR(uint4)>(out + off)[threadIdx.x] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
        return;
    }

    float sum = 0.0f;
    for (uint32_t h = threadIdx.x; h < width; h += 256u) sum += hix2_h_bits2f(x[off + h]);
    const float mean = lfm3_block_sum_256(sum, s_red) / static_cast<float>(width);
    float sq = 0.0f;
    for (uint32_t h = threadIdx.x; h < width; h += 256u) {
        const float d = hix2_h_bits2f(x[off + h]) - mean;
        sq += d * d;
    }
    const float inv = rsqrtf(lfm3_block_sum_256(sq, s_red) / static_cast<float>(width) + a.eps);
    for (uint32_t h = threadIdx.x; h < width; h += 256u) {
        out[off + h] = hix2_f2h_bits((hix2_h_bits2f(x[off + h]) - mean) * inv * hix2_h_bits2f(w[h]) + hix2_h_bits2f(b[h]));
    }
}

// out[i] = act(x[i] + bias[i % width])   grid=(ceil(n/256)), block=(256); act 0 = none, 1 = GELU (erf)
extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_bias_act_f16(Hix2Lfm3BiasActArgs a) {
    G_CPTR(uint16_t) __restrict__ x = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va);
    G_CPTR(uint16_t) __restrict__ bias = reinterpret_cast<G_CPTR(uint16_t)>(a.bias_va);
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256u + threadIdx.x;
    if (i >= a.n) return;
    const uint32_t col = (a.n <= 0xFFFFFFFFull)
        ? (static_cast<uint32_t>(i) % a.width)
        : static_cast<uint32_t>(i % a.width);
    float v = hix2_round_f16_f(hix2_h_bits2f(x[i]) + hix2_h_bits2f(bias[col]));
    if (a.act == 1u) v = 0.5f * v * (1.0f + erff(v * 0.70710678118654752f));
    else if (a.act == 2u) v = v / (1.0f + hw_exp2_f32(-v * HIX2_LOG2E));
    out[i] = hix2_f2h_bits(v);
}

// out[i] = silu(a[i]) * b[i]       grid=(ceil(n/256)), block=(256)
extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_swiglu_f16(Hix2Lfm3SwigluArgs a) {
    G_CPTR(uint16_t) __restrict__ pa = reinterpret_cast<G_CPTR(uint16_t)>(a.a_va);
    G_CPTR(uint16_t) __restrict__ b = reinterpret_cast<G_CPTR(uint16_t)>(a.b_va);
    G_PTR(uint16_t) __restrict__ out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    const uint64_t n = a.n;
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256u + threadIdx.x;
    if (i >= n) return;
    const float g = hix2_h_bits2f(pa[i]);
    out[i] = hix2_f2h_bits((g / (1.0f + hw_exp2_f32(-g * HIX2_LOG2E))) * hix2_h_bits2f(b[i]));
}

namespace {

template <uint32_t KSize>
__device__ __forceinline__ void lfm3_short_conv_run(
    G_CPTR(uint16_t) __restrict__ bcx,
    G_CPTR(uint16_t) __restrict__ w,
    G_PTR(uint16_t) state,
    G_PTR(uint16_t) __restrict__ out,
    uint32_t hidden, uint32_t m_tokens, uint32_t t0, uint32_t t1, uint32_t update_state, uint32_t c) {
    constexpr uint32_t kHist = KSize - 1u;
    float wk[KSize];
    float h[kHist];
#pragma unroll
    for (uint32_t k = 0; k < KSize; ++k) wk[k] = hix2_h_bits2f(w[static_cast<uint64_t>(c) * KSize + k]);
    const uint64_t row = 3ull * hidden;
    if (t0 == 0u) {
#pragma unroll
        for (uint32_t k = 0; k < kHist; ++k) h[k] = hix2_h_bits2f(state[static_cast<uint64_t>(c) * kHist + k]);
    } else {
        // Prefill tile boundary (t0 >= 64 >= kHist): seed ring directly from preceding bcx tokens.
#pragma unroll
        for (uint32_t k = 0; k < kHist; ++k) {
            const uint64_t base = static_cast<uint64_t>(t0 - kHist + k) * row;
            const float bv = hix2_h_bits2f(bcx[base + c]);
            const float xv = hix2_h_bits2f(bcx[base + 2ull * hidden + c]);
            h[k] = hix2_round_f16_f(bv * xv);
        }
    }

    for (uint32_t t = t0; t < t1; ++t) {
        const uint64_t base = static_cast<uint64_t>(t) * row;
        const float bv = hix2_h_bits2f(bcx[base + c]);
        const float cv = hix2_h_bits2f(bcx[base + hidden + c]);
        const float xv = hix2_h_bits2f(bcx[base + 2ull * hidden + c]);
        const float u = hix2_round_f16_f(bv * xv);
        float acc = wk[kHist] * u;
#pragma unroll
        for (uint32_t k = 0; k < kHist; ++k) acc += wk[k] * h[k];
#pragma unroll
        for (uint32_t k = 0; k + 1u < kHist; ++k) h[k] = h[k + 1u];
        h[kHist - 1u] = u;
        out[static_cast<uint64_t>(t) * hidden + c] = hix2_f2h_bits(cv * hix2_round_f16_f(acc));
    }
    if (update_state != 0u && t1 == m_tokens) {
#pragma unroll
        for (uint32_t k = 0; k < kHist; ++k) state[static_cast<uint64_t>(c) * kHist + k] = hix2_f2h_bits(h[k]);
    }
}

} // namespace

// Gated short conv (LFM2 ShortConv core), kernel size K <= 8, one thread per channel:
//   bcx[t] = [B | C | x] (3H wide);  u = B*x;  y = C * sum_k w[c,k] * u[t-(K-1)+k]
// state is a per-sequence ring of the last K-1 values of u, laid out [H][K-1].
// grid=(ceil(H/128), tile_y), block=(128). When desc_va==0 && gridDim.y > 1, blockIdx.y tiles M in 64-token chunks.
extern "C" __global__ __launch_bounds__(128)
void hix2_lfm3_short_conv_f16(Hix2Lfm3ShortConvArgs a) {
    const bool bd = a.desc_va != 0u;
    const uint32_t sq = bd ? blockIdx.y : 0u;
    G_CPTR(uint16_t) __restrict__ bcx = reinterpret_cast<G_CPTR(uint16_t)>(a.bcx_va) + static_cast<uint64_t>(sq) * 3u * a.hidden;
    G_CPTR(uint16_t) __restrict__ w = reinterpret_cast<G_CPTR(uint16_t)>(a.w_va);
    G_PTR(uint16_t) state = reinterpret_cast<G_PTR(uint16_t)>(bd ? reinterpret_cast<G_CPTR(Hix2Lfm3SeqDesc)>(a.desc_va)[sq].conv_state[a.layer] : a.state_va);
    G_PTR(uint16_t) __restrict__ out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) + static_cast<uint64_t>(sq) * a.hidden;
    const uint32_t hidden = a.hidden, m_tokens = a.m_tokens, ksize = a.ksize, update_state = a.update_state;
    const uint32_t c = blockIdx.x * 128u + threadIdx.x;
    if (c >= hidden || ksize > 8u || ksize < 2u) return;
    uint32_t t0 = 0u;
    uint32_t t1 = m_tokens;
    if (!bd && gridDim.y > 1u) {
        t0 = blockIdx.y * 64u;
        if (t0 >= m_tokens) return;
        t1 = (t0 + 64u < m_tokens) ? (t0 + 64u) : m_tokens;
    }
    switch (ksize) {
        case 2u: lfm3_short_conv_run<2u>(bcx, w, state, out, hidden, m_tokens, t0, t1, update_state, c); break;
        case 3u: lfm3_short_conv_run<3u>(bcx, w, state, out, hidden, m_tokens, t0, t1, update_state, c); break;
        case 4u: lfm3_short_conv_run<4u>(bcx, w, state, out, hidden, m_tokens, t0, t1, update_state, c); break;
        case 5u: lfm3_short_conv_run<5u>(bcx, w, state, out, hidden, m_tokens, t0, t1, update_state, c); break;
        case 6u: lfm3_short_conv_run<6u>(bcx, w, state, out, hidden, m_tokens, t0, t1, update_state, c); break;
        case 7u: lfm3_short_conv_run<7u>(bcx, w, state, out, hidden, m_tokens, t0, t1, update_state, c); break;
        default: lfm3_short_conv_run<8u>(bcx, w, state, out, hidden, m_tokens, t0, t1, update_state, c); break;
    }
}

// ---------------------------------------------------------------------------
// Gated GQA attention (LFM3 Attention): per-head Q/K RMSNorm, zero-tail partial RoPE
// (rotate_half pairing over the full head dim, only the first `rope_angles` pairs rotate),
// paged K/V cache, optional sliding window, per-head sigmoid output gate.
// One wave (32 lanes) per (token, head); head_dim in {32,64,96,128}.
// ---------------------------------------------------------------------------
namespace {

typedef uint32_t lfm3_u32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ int32_t lfm3_slot(G_CPTR(int32_t) __restrict__ block_table, uint32_t pos, uint32_t page_size) {
    return block_table[pos / page_size] * static_cast<int32_t>(page_size) + static_cast<int32_t>(pos % page_size);
}

} // namespace

// grid=(M, n_q + 2*n_kv), block=(32). y < n_q: Q head -> q_out; next n_kv: K head -> cache; rest: V -> cache.
// q/k/v are the raw projection outputs [M, n*hd]; positions are start_pos + t.
extern "C" __global__ __launch_bounds__(32)
void hix2_lfm3_qk_prep_f16(Hix2Lfm3QkPrepArgs a) {
    const bool bd = a.desc_va != 0u;
    G_CPTR(Hix2Lfm3SeqDesc) dsc = reinterpret_cast<G_CPTR(Hix2Lfm3SeqDesc)>(a.desc_va) + (bd ? blockIdx.x : 0u);
    G_CPTR(uint16_t) __restrict__ q = reinterpret_cast<G_CPTR(uint16_t)>(a.q_va);
    G_CPTR(uint16_t) __restrict__ k = reinterpret_cast<G_CPTR(uint16_t)>(a.k_va);
    G_CPTR(uint16_t) __restrict__ v = reinterpret_cast<G_CPTR(uint16_t)>(a.v_va);
    G_CPTR(uint16_t) __restrict__ q_norm_w = reinterpret_cast<G_CPTR(uint16_t)>(a.q_norm_w_va);
    G_CPTR(uint16_t) __restrict__ k_norm_w = reinterpret_cast<G_CPTR(uint16_t)>(a.k_norm_w_va);
    G_PTR(uint16_t) __restrict__ q_out = reinterpret_cast<G_PTR(uint16_t)>(a.q_out_va);
    G_PTR(uint16_t) __restrict__ k_cache = reinterpret_cast<G_PTR(uint16_t)>(bd ? dsc->k_cache[a.layer] : a.k_cache_va);
    G_PTR(uint16_t) __restrict__ v_cache = reinterpret_cast<G_PTR(uint16_t)>(bd ? dsc->v_cache[a.layer] : a.v_cache_va);
    G_CPTR(int32_t) __restrict__ block_table = reinterpret_cast<G_CPTR(int32_t)>(bd ? dsc->block_table : a.block_table_va);
    const uint32_t page_size = a.page_size, start_pos = bd ? dsc->start_pos : a.start_pos, n_q = a.n_q, n_kv = a.n_kv;
    const uint32_t head_dim = a.head_dim, rope_angles = a.rope_angles;
    const float rope_theta = a.rope_theta, eps = a.eps;
    const uint32_t t = blockIdx.x;
    const uint32_t h = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t pos = bd ? start_pos : start_pos + t; // batched: token t is sequence t, at its own position
    const uint32_t kind = h < n_q ? 0u : (h < n_q + n_kv ? 1u : 2u);
    const uint32_t hh = kind == 0u ? h : (kind == 1u ? h - n_q : h - n_q - n_kv);
    G_CPTR(uint16_t) src = (kind == 0u ? q : (kind == 1u ? k : v)) +
        (static_cast<uint64_t>(t) * (kind == 0u ? n_q : n_kv) + hh) * head_dim;
    const uint64_t slot = static_cast<uint64_t>(lfm3_slot(block_table, pos, page_size)) * n_kv * head_dim + static_cast<uint64_t>(hh) * head_dim;

    if (kind == 2u) {
        if ((head_dim & 7u) == 0u && ((reinterpret_cast<uint64_t>(src) | reinterpret_cast<uint64_t>(v_cache + slot)) & 15ull) == 0ull) {
            const uint32_t nv4 = head_dim >> 3;
            for (uint32_t c = lane; c < nv4; c += 32u) {
                reinterpret_cast<G_PTR(lfm3_u32x4)>(v_cache + slot)[c] = reinterpret_cast<G_CPTR(lfm3_u32x4)>(src)[c];
            }
            return;
        }
        for (uint32_t d = lane; d < head_dim; d += 32u) v_cache[slot + d] = src[d];
        return;
    }
    G_CPTR(uint16_t) nw = kind == 0u ? q_norm_w : k_norm_w;
    const uint32_t half = head_dim / 2u;
    float a0[2] = {0.0f, 0.0f};
    float a1[2] = {0.0f, 0.0f};
    float sq = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < 2u; ++j) {
        const uint32_t i = lane + 32u * j;
        if (i < half) {
            a0[j] = hix2_h_bits2f(src[i]);
            a1[j] = hix2_h_bits2f(src[i + half]);
            sq += a0[j] * a0[j] + a1[j] * a1[j];
        }
    }
    const float inv = rsqrtf(hix2_wave_sum_f32(sq) / static_cast<float>(head_dim) + eps);
    const float neg2_log2_theta_over_hd = (-2.0f / static_cast<float>(head_dim)) * log2f(rope_theta);
    G_PTR(uint16_t) dst = kind == 0u ? (q_out + (static_cast<uint64_t>(t) * n_q + hh) * head_dim) : (k_cache + slot);
#pragma unroll
    for (uint32_t j = 0; j < 2u; ++j) {
        const uint32_t i = lane + 32u * j;
        if (i < half) {
            const float x0 = hix2_round_f16_f(hix2_round_f16_f(a0[j] * inv) * hix2_h_bits2f(nw[i]));
            const float x1 = hix2_round_f16_f(hix2_round_f16_f(a1[j] * inv) * hix2_h_bits2f(nw[i + half]));
            float cs = 1.0f, sn = 0.0f;
            if (i < rope_angles) {
                const float freq = exp2f(static_cast<float>(i) * neg2_log2_theta_over_hd);
                const float ang = static_cast<float>(pos) * freq;
                sincosf(ang, &sn, &cs);
                cs = hix2_round_f16_f(cs);
                sn = hix2_round_f16_f(sn);
            }
            dst[i] = hix2_f2h_bits(x0 * cs - x1 * sn);
            dst[i + half] = hix2_f2h_bits(x1 * cs + x0 * sn);
        }
    }
}

// Decode / small-batch attention, split over the key axis. Pass 1: grid=(n_splits, n_kv, M), block=(32*G),
// G = n_q/n_kv <= 8: one wave per q head, lane = key within a 32-key tile staged in LDS (scores via V_DOT2,
// one wave max/sum per tile instead of per key). Each block writes {max, sum, acc[hd]} for its key chunk to
// `partial`; pass 2 (hix2_lfm3_attn_combine_f16) merges the chunks and applies the sigmoid gate.
// head_dim in {32, 64, 128}. window==0 -> full causal. gate is [M, n_q] raw gate_proj logits.
extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_attn_split_f16(Hix2Lfm3AttnArgs a) {
    const uint32_t t = blockIdx.z, kvh = blockIdx.y, split = blockIdx.x;
    const bool bd = a.desc_va != 0u;
    G_CPTR(Hix2Lfm3SeqDesc) dsc = reinterpret_cast<G_CPTR(Hix2Lfm3SeqDesc)>(a.desc_va) + (bd ? t : 0u);
    G_CPTR(uint16_t) __restrict__ q = reinterpret_cast<G_CPTR(uint16_t)>(a.q_va);
    G_CPTR(uint16_t) __restrict__ k_cache = reinterpret_cast<G_CPTR(uint16_t)>(bd ? dsc->k_cache[a.layer] : a.k_cache_va);
    G_CPTR(uint16_t) __restrict__ v_cache = reinterpret_cast<G_CPTR(uint16_t)>(bd ? dsc->v_cache[a.layer] : a.v_cache_va);
    G_PTR(float) __restrict__ partial = reinterpret_cast<G_PTR(float)>(a.partial_va);
    G_CPTR(int32_t) __restrict__ block_table = reinterpret_cast<G_CPTR(int32_t)>(bd ? dsc->block_table : a.block_table_va);
    const uint32_t page_size = a.page_size, n_q = a.n_q, n_kv = a.n_kv, hd = a.head_dim, window = a.window;
    const uint32_t G = n_q / n_kv;
    const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
    const uint32_t nthr = 32u * G;
    const uint32_t h = kvh * G + wave;
    const uint32_t pos = bd ? dsc->start_pos : a.start_pos + t;
    const uint32_t lo = (window != 0u && pos + 1u > window) ? pos + 1u - window : 0u;
    const uint32_t len = pos + 1u - lo;
    uint32_t chunk = (len + a.n_splits - 1u) / a.n_splits;
    chunk = (chunk + 31u) & ~31u;
    const uint32_t c0 = lo + split * chunk;
    const uint32_t c1 = min(pos + 1u, c0 + chunk);
    const uint32_t epl = hd / 32u;
    const uint32_t cpr = hd / 8u; // 16-byte chunks per row
    const float scale = rsqrtf(static_cast<float>(hd));
    G_PTR(float) po = partial + ((static_cast<uint64_t>(t) * n_q + h) * a.n_splits + split) * (hd + 2u);

    __shared__ __attribute__((aligned(16))) uint16_t Qs[8 * 136];
    __shared__ __attribute__((aligned(16))) uint16_t Ks[32 * 136];
    __shared__ __attribute__((aligned(16))) uint16_t Vs[32 * 128];

    for (uint32_t i = tid; i < G * cpr; i += nthr) {
        const uint32_t row = i / cpr, ch = i % cpr;
        *reinterpret_cast<lfm3_u32x4*>(&Qs[row * 136u + ch * 8u]) =
            *reinterpret_cast<G_CPTR(lfm3_u32x4)>(q + (static_cast<uint64_t>(t) * n_q + kvh * G + row) * hd + ch * 8u);
    }
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_run = -INFINITY, l_run = 0.0f;
    for (uint32_t tile0 = c0; tile0 < c1; tile0 += 32u) {
        __syncthreads();
        for (uint32_t i = tid; i < 32u * cpr; i += nthr) {
            const uint32_t key = i / cpr, ch = i % cpr;
            lfm3_u32x4 kv = {0u, 0u, 0u, 0u}, vv = {0u, 0u, 0u, 0u};
            if (tile0 + key < c1) {
                const uint64_t base = (static_cast<uint64_t>(lfm3_slot(block_table, tile0 + key, page_size)) * n_kv + kvh) * hd + ch * 8u;
                kv = *reinterpret_cast<G_CPTR(lfm3_u32x4)>(k_cache + base);
                vv = *reinterpret_cast<G_CPTR(lfm3_u32x4)>(v_cache + base);
            }
            *reinterpret_cast<lfm3_u32x4*>(&Ks[key * 136u + ch * 8u]) = kv;
            *reinterpret_cast<lfm3_u32x4*>(&Vs[key * hd + ch * 8u]) = vv;
        }
        __syncthreads();
        float s = 0.0f;
        for (uint32_t c = 0; c < cpr; ++c) {
            const lfm3_u32x4 qv = *reinterpret_cast<const lfm3_u32x4*>(&Qs[wave * 136u + c * 8u]);
            const lfm3_u32x4 kv = *reinterpret_cast<const lfm3_u32x4*>(&Ks[lane * 136u + c * 8u]);
            s = hix2_dot2_u32(qv[0], kv[0], s);
            s = hix2_dot2_u32(qv[1], kv[1], s);
            s = hix2_dot2_u32(qv[2], kv[2], s);
            s = hix2_dot2_u32(qv[3], kv[3], s);
        }
        const bool valid = tile0 + lane < c1;
        s = valid ? s * scale : -INFINITY;
        const float m_new = fmaxf(m_run, hix2_wave_max_f32(s));
        const float corr = expf(m_run - m_new); // m_new is finite: every tile holds >= 1 valid key
        const float p = valid ? expf(s - m_new) : 0.0f;
        l_run = l_run * corr + hix2_wave_sum_f32(p);
        m_run = m_new;
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) acc[j] *= corr;
        const uint32_t p_u32 = __float_as_uint(p);
        for (uint32_t key = 0; key < 32u; ++key) {
            const float pk = __uint_as_float(__builtin_amdgcn_readlane(p_u32, key));
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                if (j < epl) acc[j] += pk * hix2_h_bits2f(Vs[key * hd + lane + 32u * j]);
            }
        }
    }
    if (a.n_splits == 1u && a.partial_va == 0u) {
        const float g = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(a.gate_va)[static_cast<uint64_t>(t) * n_q + h]);
        const float sg = hix2_round_f16_f(1.0f / (1.0f + expf(-g)));
        G_PTR(uint16_t) op = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) + (static_cast<uint64_t>(t) * n_q + h) * hd;
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            if (j < epl) op[lane + 32u * j] = hix2_f2h_bits(hix2_round_f16_f(acc[j] / l_run) * sg);
        }
        return;
    }
    if (lane == 0u) {
        po[0] = m_run;
        po[1] = l_run;
    }
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
        if (j < epl) po[2u + lane + 32u * j] = acc[j];
    }
}

// grid=(M, n_q), block=(32). Merges the split-K chunks, applies sigmoid(gate): out = round_f16(acc/l) * sigmoid.
extern "C" __global__ __launch_bounds__(32)
void hix2_lfm3_attn_combine_f16(Hix2Lfm3AttnArgs a) {
    G_CPTR(float) __restrict__ partial = reinterpret_cast<G_CPTR(float)>(a.partial_va);
    G_CPTR(uint16_t) __restrict__ gate = reinterpret_cast<G_CPTR(uint16_t)>(a.gate_va);
    G_PTR(uint16_t) __restrict__ out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    const uint32_t n_q = a.n_q, hd = a.head_dim, ns = a.n_splits;
    const uint32_t t = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    const uint32_t epl = hd / 32u;
    G_CPTR(float) ps = partial + (static_cast<uint64_t>(t) * n_q + h) * ns * (hd + 2u);
    float mx = -INFINITY;
    for (uint32_t s = 0; s < ns; ++s) mx = fmaxf(mx, ps[s * (hd + 2u)]);
    float l = 0.0f, acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t s = 0; s < ns; ++s) {
        const float ms = ps[s * (hd + 2u)];
        if (ms == -INFINITY) continue;
        const float w = expf(ms - mx);
        l += w * ps[s * (hd + 2u) + 1u];
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            if (j < epl) acc[j] += w * ps[s * (hd + 2u) + 2u + lane + 32u * j];
        }
    }
    const float g = hix2_h_bits2f(gate[static_cast<uint64_t>(t) * n_q + h]);
    const float sg = hix2_round_f16_f(1.0f / (1.0f + expf(-g)));
    G_PTR(uint16_t) op = out + (static_cast<uint64_t>(t) * n_q + h) * hd;
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
        if (j < epl) op[lane + 32u * j] = hix2_f2h_bits(hix2_round_f16_f(acc[j] / l) * sg);
    }
}

// ---------------------------------------------------------------------------------------------------
// Tiled prefill attention. grid=(ceil(M/BQ), n_kv), block=(128), head_dim == 128, BQ = 32 / (n_q/n_kv).
// One block = BQ tokens x the G heads of one KV head = 32 "rows"; K/V tiles of 32 keys are staged once in
// LDS and shared by all rows. Thread (r = tid/4, g = tid%4): scores for row r, keys g+4j (V_DOT2 over LDS),
// then PV for row r, dims g+4j (V_DOT2 over key pairs, V staged transposed, P rounded to f16).
// Same math as hix2_lfm3_attn_f16 up to the f16 rounding of P (l accumulates the rounded values).
// ---------------------------------------------------------------------------------------------------
namespace {

constexpr uint32_t kTRows = 32u;   // rows per block
constexpr uint32_t kTKeys = 32u;   // keys per tile
constexpr uint32_t kTHd = 128u;
constexpr uint32_t kQKStride = kTHd + 8u;   // halves; 272 B keeps b128 alignment and spreads banks
#if defined(HIX2_RDNA3)
constexpr uint32_t kVtStride = kTKeys + 8u; // halves; 16B aligned for v4u32 WMMA B loads
constexpr uint32_t kPStride = kTKeys + 8u;
#else
constexpr uint32_t kVtStride = kTKeys + 2u; // halves per transposed V row (17 dwords)
constexpr uint32_t kPStride = kTKeys + 2u;
#endif

} // namespace

extern "C" __global__ __launch_bounds__(128)
void hix2_lfm3_attn_tiled_f16(Hix2Lfm3AttnArgs a) {
    G_CPTR(uint16_t) __restrict__ q = reinterpret_cast<G_CPTR(uint16_t)>(a.q_va);
    G_CPTR(uint16_t) __restrict__ k_cache = reinterpret_cast<G_CPTR(uint16_t)>(a.k_cache_va);
    G_CPTR(uint16_t) __restrict__ v_cache = reinterpret_cast<G_CPTR(uint16_t)>(a.v_cache_va);
    G_CPTR(uint16_t) __restrict__ gate = reinterpret_cast<G_CPTR(uint16_t)>(a.gate_va);
    G_PTR(uint16_t) __restrict__ out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    G_CPTR(int32_t) __restrict__ block_table = reinterpret_cast<G_CPTR(int32_t)>(a.block_table_va);
    const uint32_t page_size = a.page_size, start_pos = a.start_pos, n_q = a.n_q, n_kv = a.n_kv;
    const uint32_t window = a.window, M = a.m_tokens;
    const uint32_t G = n_q / n_kv;
    const uint32_t BQ = kTRows / G;
    const uint32_t t0 = blockIdx.x * BQ;
    const uint32_t kvh = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t r = tid >> 2, g = tid & 3u;
    const uint32_t tok = t0 + r / G;
    const uint32_t head = kvh * G + r % G;
    const bool row_ok = tok < M;
    const uint32_t pos = start_pos + tok;
    const uint32_t row_lo = (window != 0u && pos + 1u > window) ? pos + 1u - window : 0u;
    const float scale = rsqrtf(static_cast<float>(kTHd));

    __shared__ __attribute__((aligned(16))) uint16_t Qs[kTRows * kQKStride];
    __shared__ __attribute__((aligned(16))) uint16_t Ks[kTKeys * kQKStride];
    __shared__ __attribute__((aligned(16))) uint16_t Vt[kTHd * kVtStride];
    __shared__ __attribute__((aligned(16))) uint16_t Ps[kTRows * kPStride];
#if defined(HIX2_RDNA3)
    __shared__ float s_mx[kTRows][2];
    __shared__ float s_lsum[kTRows][2];
#endif

    for (uint32_t c = tid; c < kTRows * 16u; c += 128u) {
        const uint32_t row = c >> 4, ch = c & 15u;
        const uint32_t tk = t0 + row / G;
        const uint32_t hd = kvh * G + row % G;
        lfm3_u32x4 v = {0u, 0u, 0u, 0u};
        if (tk < M) v = *reinterpret_cast<G_CPTR(lfm3_u32x4)>(q + (static_cast<uint64_t>(tk) * n_q + hd) * kTHd + ch * 8u);
        *reinterpret_cast<lfm3_u32x4*>(&Qs[row * kQKStride + ch * 8u]) = v;
    }

    const uint32_t first_pos = start_pos + t0;
    const uint32_t last_tok = (t0 + BQ < M ? t0 + BQ : M) - 1u;
    const uint32_t kv_hi = start_pos + last_tok;
    const uint32_t kv_lo = (window != 0u && first_pos + 1u > window) ? first_pos + 1u - window : 0u;

#if defined(HIX2_RDNA3)
    const int wave = static_cast<int>(tid >> 5);
    const int lane = static_cast<int>(tid & 31u);
    const int wg_m = wave >> 1;      // 0..1 -> 16 Q rows each
    const int wg_kn = wave & 1;      // QK^T key tile (0..1) and PV N-half (0..1)
    const uint32_t row_base = static_cast<uint32_t>(wg_m) * 16u;
    const uint32_t key_base = static_cast<uint32_t>(wg_kn) * 16u;
    const int lane_rc = lane & 15;

    hix2_f32x8 o_acc[4];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        o_acc[ni] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }
    float m_run[8], l_run[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_run[i] = -INFINITY;
        l_run[i] = 0.0f;
    }

    for (uint32_t tile0 = kv_lo; tile0 <= kv_hi; tile0 += kTKeys) {
        __syncthreads();
        for (uint32_t c = tid; c < kTKeys * 16u; c += 128u) {
            const uint32_t key = c >> 4, ch = c & 15u;
            const uint32_t kp = tile0 + key;
            lfm3_u32x4 kv = {0u, 0u, 0u, 0u}, vv = {0u, 0u, 0u, 0u};
            if (kp <= kv_hi) {
                const uint64_t base = (static_cast<uint64_t>(lfm3_slot(block_table, kp, page_size)) * n_kv + kvh) * kTHd + ch * 8u;
                kv = *reinterpret_cast<G_CPTR(lfm3_u32x4)>(k_cache + base);
                vv = *reinterpret_cast<G_CPTR(lfm3_u32x4)>(v_cache + base);
            }
            *reinterpret_cast<lfm3_u32x4*>(&Ks[key * kQKStride + ch * 8u]) = kv;
#pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) {
                const uint32_t w = vv[i];
                Vt[(ch * 8u + 2u * i) * kVtStride + key] = static_cast<uint16_t>(w & 0xFFFFu);
                Vt[(ch * 8u + 2u * i + 1u) * kVtStride + key] = static_cast<uint16_t>(w >> 16);
            }
        }
        __syncthreads();

        // QK^T via Wave32 WMMA: each wave computes one 16x16 tile of S.
        hix2_f32x8 s_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const uint32_t q_row = row_base + static_cast<uint32_t>(lane_rc);
        const uint32_t k_row = key_base + static_cast<uint32_t>(lane_rc);
#pragma unroll 1
        for (uint32_t kt = 0; kt < kTHd; kt += 16u) {
            const v4u32 q_lo = *reinterpret_cast<const v4u32*>(&Qs[q_row * kQKStride + kt]);
            const v4u32 q_hi = *reinterpret_cast<const v4u32*>(&Qs[q_row * kQKStride + kt + 8u]);
            const v4u32 k_lo = *reinterpret_cast<const v4u32*>(&Ks[k_row * kQKStride + kt]);
            const v4u32 k_hi = *reinterpret_cast<const v4u32*>(&Ks[k_row * kQKStride + kt + 8u]);
            s_acc = hix2_wmma_f32_f16(hix2_wmma_pack_f16x16(q_lo, q_hi),
                                      hix2_wmma_pack_f16x16(k_lo, k_hi),
                                      s_acc);
        }

        const uint32_t kp = tile0 + key_base + static_cast<uint32_t>(hix2_wmma_col(lane));
        float row_mx[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t rr = row_base + static_cast<uint32_t>(hix2_wmma_row(lane, i));
            const uint32_t r_tok = t0 + rr / G;
            const uint32_t r_pos = start_pos + r_tok;
            const uint32_t r_lo = (window != 0u && r_pos + 1u > window) ? r_pos + 1u - window : 0u;
            const bool valid = (r_tok < M) && (kp <= r_pos) && (kp >= r_lo);
            s_acc[i] = valid ? (s_acc[i] * scale) : -INFINITY;
            float mx = s_acc[i];
            mx = fmaxf(mx, hix2_shfl_xor_f32<1>(mx));
            mx = fmaxf(mx, hix2_shfl_xor_f32<2>(mx));
            mx = fmaxf(mx, hix2_shfl_xor_f32<4>(mx));
            mx = fmaxf(mx, hix2_shfl_xor_f32<8>(mx));
            row_mx[i] = mx;
            if (lane_rc == 0) s_mx[rr][wg_kn] = mx;
        }
        __syncthreads();

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t rr = row_base + static_cast<uint32_t>(hix2_wmma_row(lane, i));
            const float mx = fmaxf(s_mx[rr][0], s_mx[rr][1]);
            const float m_new = fmaxf(m_run[i], mx);
            const bool live = m_new != -INFINITY;
            const float corr = live ? hw_exp2_f32((m_run[i] - m_new) * HIX2_LOG2E) : 1.0f;
            const float p = live ? hw_exp2_f32((s_acc[i] - m_new) * HIX2_LOG2E) : 0.0f;
            const uint16_t ph = hix2_f2h_bits(p);
            Ps[rr * kPStride + key_base + static_cast<uint32_t>(hix2_wmma_col(lane))] = ph;

            float ls = hix2_h_bits2f(ph);
            ls += hix2_shfl_xor_f32<1>(ls);
            ls += hix2_shfl_xor_f32<2>(ls);
            ls += hix2_shfl_xor_f32<4>(ls);
            ls += hix2_shfl_xor_f32<8>(ls);
            if (lane_rc == 0) s_lsum[rr][wg_kn] = ls;

            row_mx[i] = corr;
            m_run[i] = m_new;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) o_acc[ni][i] *= corr;
        }
        __syncthreads();

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t rr = row_base + static_cast<uint32_t>(hix2_wmma_row(lane, i));
            l_run[i] = l_run[i] * row_mx[i] + s_lsum[rr][0] + s_lsum[rr][1];
        }

        // PV via Wave32 WMMA: each wave computes 4 N-tiles (64 output dims) over K=32 keys.
        const v4u32 p0_lo = *reinterpret_cast<const v4u32*>(&Ps[q_row * kPStride + 0u]);
        const v4u32 p0_hi = *reinterpret_cast<const v4u32*>(&Ps[q_row * kPStride + 8u]);
        const v4u32 p1_lo = *reinterpret_cast<const v4u32*>(&Ps[q_row * kPStride + 16u]);
        const v4u32 p1_hi = *reinterpret_cast<const v4u32*>(&Ps[q_row * kPStride + 24u]);
        const hix2_f16x16 a0 = hix2_wmma_pack_f16x16(p0_lo, p0_hi);
        const hix2_f16x16 a1 = hix2_wmma_pack_f16x16(p1_lo, p1_hi);
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t d_row = (static_cast<uint32_t>(wg_kn) * 4u + static_cast<uint32_t>(ni)) * 16u
                                   + static_cast<uint32_t>(lane_rc);
            const v4u32 v0_lo = *reinterpret_cast<const v4u32*>(&Vt[d_row * kVtStride + 0u]);
            const v4u32 v0_hi = *reinterpret_cast<const v4u32*>(&Vt[d_row * kVtStride + 8u]);
            const v4u32 v1_lo = *reinterpret_cast<const v4u32*>(&Vt[d_row * kVtStride + 16u]);
            const v4u32 v1_hi = *reinterpret_cast<const v4u32*>(&Vt[d_row * kVtStride + 24u]);
            o_acc[ni] = hix2_wmma_f32_f16(a0, hix2_wmma_pack_f16x16(v0_lo, v0_hi), o_acc[ni]);
            o_acc[ni] = hix2_wmma_f32_f16(a1, hix2_wmma_pack_f16x16(v1_lo, v1_hi), o_acc[ni]);
        }
    }

    const uint32_t d_col = static_cast<uint32_t>(hix2_wmma_col(lane));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t rr = row_base + static_cast<uint32_t>(hix2_wmma_row(lane, i));
        const uint32_t r_tok = t0 + rr / G;
        if (r_tok >= M) continue;
        const uint32_t r_head = kvh * G + rr % G;
        const float gl = hix2_h_bits2f(gate[static_cast<uint64_t>(r_tok) * n_q + r_head]);
        const float sg = hix2_round_f16_f(1.0f / (1.0f + hw_exp2_f32(-gl * HIX2_LOG2E)));
        const float inv_l = 1.0f / l_run[i];
        G_PTR(uint16_t) op = out + (static_cast<uint64_t>(r_tok) * n_q + r_head) * kTHd;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t d = (static_cast<uint32_t>(wg_kn) * 4u + static_cast<uint32_t>(ni)) * 16u + d_col;
            op[d] = hix2_f2h_bits(hix2_round_f16_f(o_acc[ni][i] * inv_l) * sg);
        }
    }
#else
    float acc[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) acc[j] = 0.0f;
    float m_run = -INFINITY, l_run = 0.0f;

    for (uint32_t tile0 = kv_lo; tile0 <= kv_hi; tile0 += kTKeys) {
        __syncthreads();
        for (uint32_t c = tid; c < kTKeys * 16u; c += 128u) {
            const uint32_t key = c >> 4, ch = c & 15u;
            const uint32_t kp = tile0 + key;
            lfm3_u32x4 kv = {0u, 0u, 0u, 0u}, vv = {0u, 0u, 0u, 0u};
            if (kp <= kv_hi) {
                const uint64_t base = (static_cast<uint64_t>(lfm3_slot(block_table, kp, page_size)) * n_kv + kvh) * kTHd + ch * 8u;
                kv = *reinterpret_cast<G_CPTR(lfm3_u32x4)>(k_cache + base);
                vv = *reinterpret_cast<G_CPTR(lfm3_u32x4)>(v_cache + base);
            }
            *reinterpret_cast<lfm3_u32x4*>(&Ks[key * kQKStride + ch * 8u]) = kv;
#pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) {
                const uint32_t w = vv[i];
                Vt[(ch * 8u + 2u * i) * kVtStride + key] = static_cast<uint16_t>(w & 0xFFFFu);
                Vt[(ch * 8u + 2u * i + 1u) * kVtStride + key] = static_cast<uint16_t>(w >> 16);
            }
        }
        __syncthreads();

        float s[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j] = 0.0f;
#pragma unroll 1
        for (uint32_t c = 0; c < 16u; ++c) {
            const lfm3_u32x4 qv = *reinterpret_cast<const lfm3_u32x4*>(&Qs[r * kQKStride + c * 8u]);
#pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) {
                const lfm3_u32x4 kv = *reinterpret_cast<const lfm3_u32x4*>(&Ks[(g + 4u * j) * kQKStride + c * 8u]);
                s[j] = hix2_dot2_u32(qv[0], kv[0], s[j]);
                s[j] = hix2_dot2_u32(qv[1], kv[1], s[j]);
                s[j] = hix2_dot2_u32(qv[2], kv[2], s[j]);
                s[j] = hix2_dot2_u32(qv[3], kv[3], s[j]);
            }
        }
        float mx = -INFINITY;
#pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint32_t kp = tile0 + g + 4u * j;
            const bool valid = row_ok && kp <= pos && kp >= row_lo;
            s[j] = valid ? s[j] * scale : -INFINITY;
            mx = fmaxf(mx, s[j]);
        }
        mx = fmaxf(mx, hix2_shfl_xor_f32<1>(mx));
        mx = fmaxf(mx, hix2_shfl_xor_f32<2>(mx));
        const float m_new = fmaxf(m_run, mx);
        const bool live = m_new != -INFINITY;
        const float corr = live ? hw_exp2_f32((m_run - m_new) * HIX2_LOG2E) : 1.0f;
        float lsum = 0.0f;
#pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint16_t ph = hix2_f2h_bits(live ? hw_exp2_f32((s[j] - m_new) * HIX2_LOG2E) : 0.0f);
            lsum += hix2_h_bits2f(ph);
            Ps[r * kPStride + g + 4u * j] = ph;
        }
        lsum += hix2_shfl_xor_f32<1>(lsum);
        lsum += hix2_shfl_xor_f32<2>(lsum);
        l_run = l_run * corr + lsum;
        m_run = m_new;
#pragma unroll
        for (int j = 0; j < 32; ++j) acc[j] *= corr;
        __syncthreads();

#pragma unroll 1
        for (uint32_t i = 0; i < kTKeys / 2u; ++i) {
            const uint32_t pp = *reinterpret_cast<const uint32_t*>(&Ps[r * kPStride + 2u * i]);
#pragma unroll
            for (uint32_t j = 0; j < 32u; ++j) {
                const uint32_t vv = *reinterpret_cast<const uint32_t*>(&Vt[(g + 4u * j) * kVtStride + 2u * i]);
                acc[j] = hix2_dot2_u32(pp, vv, acc[j]);
            }
        }
    }

    if (!row_ok) return;
    const float gl = hix2_h_bits2f(gate[static_cast<uint64_t>(tok) * n_q + head]);
    const float sg = hix2_round_f16_f(1.0f / (1.0f + hw_exp2_f32(-gl * HIX2_LOG2E)));
    G_PTR(uint16_t) op = out + (static_cast<uint64_t>(tok) * n_q + head) * kTHd;
#pragma unroll
    for (uint32_t j = 0; j < 32u; ++j) op[g + 4u * j] = hix2_f2h_bits(hix2_round_f16_f(acc[j] / l_run) * sg);
#endif
}

// ---------------------------------------------------------------------------
// Fused LFM3 Prefill MLP Up+Gate+SwiGLU GEMM:
//   out[M, N] = silu(round_f16(x[M, K] * W1^T)) * round_f16(x[M, K] * W3^T)
// Loads A (x) once into LDS per K-tile alongside W1 and W3 (double-buffered, 24 KiB LDS).
// grid=(ceil(M/64)*ceil(N/64)), block=(128).
// ---------------------------------------------------------------------------
namespace {

using Lfm3MlpP = hix2_gemm_detail::GemmDesign<64, 64, 32, 8, 4, 2, 0, 8, true, 0, 1>;

} // namespace

extern "C" __global__ __launch_bounds__(Lfm3MlpP::T)
void hix2_lfm3_mlp_swiglu_gemm_64x64(Hix2Lfm3MlpSwigluGemmArgs p) {
    using P = Lfm3MlpP;
    using u32x4 = hix2_gemm_detail::u32x4;
    constexpr int BM = P::BM;
    constexpr int BN = P::BN;
    constexpr int BK = P::BK;
    constexpr int TM = P::TM;
    constexpr int TN = P::TN;
    constexpr int TX = P::TX;
    constexpr int TY = P::TY;
    constexpr int T = P::T;
    constexpr int LD = P::LD;
    constexpr int CH = P::CH;
    constexpr int CPR = P::CPR;
    constexpr int A_PER_T = P::A_PER_T;
    constexpr int B_PER_T = P::B_PER_T;
    constexpr int STAGE_HALVES = P::A_LDS + 2 * P::B_LDS;

    const int M = static_cast<int>(p.m_tokens);
    const int N = static_cast<int>(p.n_rows);
    const int K = static_cast<int>(p.k_cols);
    if (M <= 0 || N <= 0 || K <= 0) return;

    const int ntm = (M + BM - 1) / BM;
    const int ntn = (N + BN - 1) / BN;
    const int lb = static_cast<int>(blockIdx.x);
    if (lb >= ntm * ntn) return;

    constexpr int GM = P::RAST;
    const int per_group = GM * ntn;
    const int group = lb / per_group;
    const int first_m = group * GM;
    const int gsz = (ntm - first_m < GM) ? (ntm - first_m) : GM;
    const int tm = first_m + (lb % per_group) % gsz;
    const int tn = (lb % per_group) / gsz;
    const int m0 = tm * BM;
    const int n0 = tn * BN;

    __shared__ __attribute__((aligned(16))) char lds[2 * STAGE_HALVES * 2];

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid % TX;
    const int ty = tid / TX;
    const int swa = (ty / P::SRP) & (CPR - 1);
    const int swb = (tx / P::SRP) & (CPR - 1);

    auto store_off = [](int r, int kcc) -> int {
        return r * LD * 2 + ((kcc ^ ((r / P::SRP) & (CPR - 1))) << 4);
    };
    auto frag_off = [](int kk, int sw) -> int {
        return (((kk >> 3) ^ sw) << 4) + ((kk & 7) << 1);
    };

    const int nk = (K + BK - 1) / BK;
    const bool k_tail = (K & (BK - 1)) != 0;

    const int w0 = __builtin_amdgcn_readfirstlane(tid) & ~31;
#if defined(HIX2_RDNA3)
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int wm = wave / P::NWAVES;
    const int wn = wave % P::NWAVES;
    constexpr int WM = P::WM;
    constexpr int WN = P::WN;
    const bool wave_live = (m0 + wm * (BM / P::MWAVES) < M) && (n0 + wn * (BN / P::NWAVES) < N);
    (void)w0; (void)swa; (void)swb; (void)frag_off;
#else
    const bool wave_live = (m0 + w0 / TX < M) && (n0 + ((TX >= 32) ? (w0 % TX) : 0) < N);
#endif

    uint32_t aoff[A_PER_T], boff[B_PER_T];
#pragma unroll
    for (int v = 0; v < A_PER_T; ++v) {
        const int c = tid + v * T;
        const int row = ((c / CPR) < (BM - 1)) ? (c / CPR) : (BM - 1);
        const int kc = (c % CPR) * CH;
        const int grow = ((m0 + row) < (M - 1)) ? (m0 + row) : (M - 1);
        aoff[v] = static_cast<uint32_t>((grow * K + kc) * 2);
    }
#pragma unroll
    for (int v = 0; v < B_PER_T; ++v) {
        const int c = tid + v * T;
        const int row = ((c / CPR) < (BN - 1)) ? (c / CPR) : (BN - 1);
        const int kc = (c % CPR) * CH;
        const int grow = ((n0 + row) < (N - 1)) ? (n0 + row) : (N - 1);
        boff[v] = static_cast<uint32_t>((grow * K + kc) * 2);
    }

    const __amdgpu_buffer_rsrc_t rsa = __builtin_amdgcn_make_buffer_rsrc(
        const_cast<void*>(reinterpret_cast<const void*>(p.x_va)),
        static_cast<short>(0),
        static_cast<int>(static_cast<uint32_t>(M) * static_cast<uint32_t>(K) * 2u),
        0x31014000);
    const __amdgpu_buffer_rsrc_t rsw1 = __builtin_amdgcn_make_buffer_rsrc(
        const_cast<void*>(reinterpret_cast<const void*>(p.w1_va)),
        static_cast<short>(0),
        static_cast<int>(static_cast<uint32_t>(N) * static_cast<uint32_t>(K) * 2u),
        0x31014000);
    const __amdgpu_buffer_rsrc_t rsw3 = __builtin_amdgcn_make_buffer_rsrc(
        const_cast<void*>(reinterpret_cast<const void*>(p.w3_va)),
        static_cast<short>(0),
        static_cast<int>(static_cast<uint32_t>(N) * static_cast<uint32_t>(K) * 2u),
        0x31014000);

    u32x4 ra[A_PER_T], rb1[B_PER_T], rb3[B_PER_T];
    auto gload = [&](int kt) {
        const uint32_t kb = static_cast<uint32_t>(kt * BK * 2);
#pragma unroll
        for (int v = 0; v < A_PER_T; ++v) {
            if (A_PER_T * T == P::A_CHUNKS || tid + v * T < P::A_CHUNKS) {
                const u32x4 q = __builtin_amdgcn_raw_buffer_load_b128(rsa, aoff[v], kb, 0);
                if (k_tail) {
                    const int kc = ((tid + v * T) % CPR) * CH;
                    ra[v] = (kt * BK + kc < K) ? q : u32x4{0u, 0u, 0u, 0u};
                } else {
                    ra[v] = q;
                }
            }
        }
#pragma unroll
        for (int v = 0; v < B_PER_T; ++v) {
            if (B_PER_T * T == P::B_CHUNKS || tid + v * T < P::B_CHUNKS) {
                const u32x4 q1 = __builtin_amdgcn_raw_buffer_load_b128(rsw1, boff[v], kb, 0);
                const u32x4 q3 = __builtin_amdgcn_raw_buffer_load_b128(rsw3, boff[v], kb, 0);
                if (k_tail) {
                    const int kc = ((tid + v * T) % CPR) * CH;
                    const bool ok = (kt * BK + kc < K);
                    rb1[v] = ok ? q1 : u32x4{0u, 0u, 0u, 0u};
                    rb3[v] = ok ? q3 : u32x4{0u, 0u, 0u, 0u};
                } else {
                    rb1[v] = q1;
                    rb3[v] = q3;
                }
            }
        }
    };

    auto lstore = [&](int buf) {
        char* as = lds + buf * STAGE_HALVES * 2;
        char* b1s = as + P::A_LDS * 2;
        char* b3s = b1s + P::B_LDS * 2;
#pragma unroll
        for (int v = 0; v < A_PER_T; ++v) {
            const int c = tid + v * T;
            if (A_PER_T * T == P::A_CHUNKS || c < P::A_CHUNKS) {
                *reinterpret_cast<u32x4*>(as + store_off(c / CPR, c % CPR)) = ra[v];
            }
        }
#pragma unroll
        for (int v = 0; v < B_PER_T; ++v) {
            const int c = tid + v * T;
            if (B_PER_T * T == P::B_CHUNKS || c < P::B_CHUNKS) {
                const int off = store_off(c / CPR, c % CPR);
                *reinterpret_cast<u32x4*>(b1s + off) = rb1[v];
                *reinterpret_cast<u32x4*>(b3s + off) = rb3[v];
            }
        }
    };

#if defined(HIX2_RDNA3)
    hix2_f32x8 acc1[WM][WN];
    hix2_f32x8 acc3[WM][WN];
#pragma unroll
    for (int mi = 0; mi < WM; ++mi) {
#pragma unroll
        for (int ni = 0; ni < WN; ++ni) {
            acc1[mi][ni] = hix2_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
            acc3[mi][ni] = hix2_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }
    auto compute = [&](int buf) {
        const char* as = lds + buf * STAGE_HALVES * 2;
        const char* b1s = as + P::A_LDS * 2;
        const char* b3s = b1s + P::B_LDS * 2;
        const int m_base = wm * (BM / P::MWAVES) + l16;
        const int n_base = wn * (BN / P::NWAVES) + l16;
#pragma unroll 1
        for (int kk = 0; kk < BK; kk += 16) {
            const int kcc = kk >> 3;
            hix2_f16x16 af[WM];
#pragma unroll
            for (int mi = 0; mi < WM; ++mi) {
                const int r = m_base + mi * 16;
                af[mi] = hix2_wmma_pack_f16x16(
                    *reinterpret_cast<const v4u32*>(as + store_off(r, kcc)),
                    *reinterpret_cast<const v4u32*>(as + store_off(r, kcc + 1)));
            }
#pragma unroll
            for (int ni = 0; ni < WN; ++ni) {
                const int r = n_base + ni * 16;
                const hix2_f16x16 bf1 = hix2_wmma_pack_f16x16(
                    *reinterpret_cast<const v4u32*>(b1s + store_off(r, kcc)),
                    *reinterpret_cast<const v4u32*>(b1s + store_off(r, kcc + 1)));
#pragma unroll
                for (int mi = 0; mi < WM; ++mi) acc1[mi][ni] = hix2_wmma_f32_f16(af[mi], bf1, acc1[mi][ni]);
                const hix2_f16x16 bf3 = hix2_wmma_pack_f16x16(
                    *reinterpret_cast<const v4u32*>(b3s + store_off(r, kcc)),
                    *reinterpret_cast<const v4u32*>(b3s + store_off(r, kcc + 1)));
#pragma unroll
                for (int mi = 0; mi < WM; ++mi) acc3[mi][ni] = hix2_wmma_f32_f16(af[mi], bf3, acc3[mi][ni]);
            }
        }
    };
#else
    using Frag = uint32_t __attribute__((ext_vector_type(P::ND)));
    float acc1[TM][TN];
    float acc3[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            acc1[i][j] = 0.0f;
            acc3[i][j] = 0.0f;
        }
    }
    auto compute = [&](int buf) {
        const char* as = lds + buf * STAGE_HALVES * 2;
        const char* b1s = as + P::A_LDS * 2;
        const char* b3s = b1s + P::B_LDS * 2;
#pragma unroll 1
        for (int kk = 0; kk < BK; kk += P::KSTEP) {
            Frag af[TM], bf[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                af[i] = *reinterpret_cast<const Frag*>(as + (ty + TY * i) * LD * 2 + frag_off(kk, swa));
            }
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                bf[j] = *reinterpret_cast<const Frag*>(b1s + (tx + TX * j) * LD * 2 + frag_off(kk, swb));
            }
#pragma unroll
            for (int i = 0; i < TM; ++i) {
#pragma unroll
                for (int j = 0; j < TN; ++j) {
#pragma unroll
                    for (int t = 0; t < P::ND; ++t) {
                        acc1[i][j] = hix2_dot2_u32(af[i][t], bf[j][t], acc1[i][j]);
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                bf[j] = *reinterpret_cast<const Frag*>(b3s + (tx + TX * j) * LD * 2 + frag_off(kk, swb));
            }
#pragma unroll
            for (int i = 0; i < TM; ++i) {
#pragma unroll
                for (int j = 0; j < TN; ++j) {
#pragma unroll
                    for (int t = 0; t < P::ND; ++t) {
                        acc3[i][j] = hix2_dot2_u32(af[i][t], bf[j][t], acc3[i][j]);
                    }
                }
            }
        }
    };
#endif

    auto run = [&](int buf) {
        if (!wave_live) return;
        compute(buf);
    };

    if (nk > 0) {
        gload(0);
        lstore(0);
        __syncthreads();
        int kt = 0;
        for (; kt + 2 < nk; kt += 2) {
            gload(kt + 1);
            run(0);
            lstore(1);
            __syncthreads();
            gload(kt + 2);
            run(1);
            lstore(0);
            __syncthreads();
        }
        if (kt + 1 < nk) {
            gload(kt + 1);
            run(0);
            lstore(1);
            __syncthreads();
            run(1);
        } else {
            run(0);
        }
    }

    G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(p.out_va);
#if defined(HIX2_RDNA3)
    const int c_row_base = m0 + wm * (BM / P::MWAVES);
    const int c_col_base = n0 + wn * (BN / P::NWAVES) + hix2_wmma_col(lane);
#pragma unroll
    for (int ni = 0; ni < WN; ++ni) {
        const int col = c_col_base + ni * 16;
        if (col < N) {
#pragma unroll
            for (int mi = 0; mi < WM; ++mi) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = c_row_base + mi * 16 + hix2_wmma_row(lane, i);
                    if (row < M) {
                        const float a = hix2_round_f16_f(acc1[mi][ni][i]);
                        const float b = hix2_round_f16_f(acc3[mi][ni][i]);
                        const float v = (a / (1.0f + hw_exp2_f32(-a * HIX2_LOG2E))) * b;
                        out_p[static_cast<size_t>(row) * N + col] = hix2_f2h_bits(v);
                    }
                }
            }
        }
    }
#else
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int row = m0 + ty + TY * i;
        if (row < M) {
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int col = n0 + tx + TX * j;
                if (col < N) {
                    const float a = hix2_round_f16_f(acc1[i][j]);
                    const float b = hix2_round_f16_f(acc3[i][j]);
                    const float v = (a / (1.0f + hw_exp2_f32(-a * HIX2_LOG2E))) * b;
                    out_p[static_cast<size_t>(row) * N + col] = hix2_f2h_bits(v);
                }
            }
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// Persistent Decode Megakernel Helpers & Kernels (B=1 and B=2..16)
// Eliminates ~218 AQL barriers + host blits, fuses embed + norms + w1/w3/swiglu
// + lm_head/argmax across all 24 layers in a single launch.
// ---------------------------------------------------------------------------
namespace {

__device__ __forceinline__ uint4 lfm3_mega_load_u4_slc(G_CPTR(uint4) p) {
    const v4u32 v = __builtin_nontemporal_load(reinterpret_cast<G_CPTR(v4u32)>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ float lfm3_mega_dot_u4(uint4 a, uint4 b, float s) {
    s = hix2_dot2_u32(a.x, b.x, s);
    s = hix2_dot2_u32(a.y, b.y, s);
    s = hix2_dot2_u32(a.z, b.z, s);
    return hix2_dot2_u32(a.w, b.w, s);
}

__device__ __forceinline__ void lfm3_mega_clear_barrier_slot(
    uint64_t ctr_va,
    uint64_t gen_va,
    uint32_t other_slot,
    uint32_t tid) {
    const uint64_t off = static_cast<uint64_t>(other_slot & 1u) * 1024ull;
    G_PTR(uint32_t) oc = reinterpret_cast<G_PTR(uint32_t)>(ctr_va + off);
    G_PTR(uint32_t) og = reinterpret_cast<G_PTR(uint32_t)>(gen_va + off);
    if (tid < 130u) {
        hix2_store_u32_glc(oc + tid, 0u);
        hix2_store_u32_glc(og + tid, 0u);
    }
}

__device__ __forceinline__ void lfm3_mega_rmsnorm_row(
    G_CPTR(uint16_t) __restrict__ x,
    G_CPTR(uint16_t) __restrict__ w,
    G_CPTR(uint16_t) __restrict__ resid,
    G_PTR(uint16_t) __restrict__ out,
    uint32_t hidden,
    float eps,
    uint32_t tid,
    float* s_red) {
    const uint32_t nv4 = hidden >> 3;
    const bool active = tid < nv4;
    float xv[8];
    float sq = 0.0f;
    if (active) {
        const uint4 x4 = reinterpret_cast<G_CPTR(uint4)>(x)[tid];
        const uint32_t words[4] = { x4.x, x4.y, x4.z, x4.w };
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            hix2_unpack_h2_word(words[k], xv[2 * k], xv[2 * k + 1]);
            sq += xv[2 * k] * xv[2 * k] + xv[2 * k + 1] * xv[2 * k + 1];
        }
    }
    const float inv = rsqrtf(lfm3_block_sum_256(sq, s_red) / static_cast<float>(hidden) + eps);
    if (active) {
        const uint4 w4 = reinterpret_cast<G_CPTR(uint4)>(w)[tid];
        const uint32_t ww[4] = { w4.x, w4.y, w4.z, w4.w };
        uint4 r4 = make_uint4(0u, 0u, 0u, 0u);
        if (resid != nullptr) r4 = reinterpret_cast<G_CPTR(uint4)>(resid)[tid];
        const uint32_t rw[4] = { r4.x, r4.y, r4.z, r4.w };
        uint32_t ow[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float w0, w1;
            hix2_unpack_h2_word(ww[k], w0, w1);
            float y0 = hix2_round_f16_f(xv[2 * k] * inv) * w0;
            float y1 = hix2_round_f16_f(xv[2 * k + 1] * inv) * w1;
            if (resid != nullptr) {
                float r0, r1;
                hix2_unpack_h2_word(rw[k], r0, r1);
                y0 = hix2_round_f16_f(y0) + r0;
                y1 = hix2_round_f16_f(y1) + r1;
            }
            ow[k] = hix2_pack_h2_bits(y0, y1);
        }
        reinterpret_cast<G_PTR(uint4)>(out)[tid] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
}

__device__ __forceinline__ void lfm3_mega_embed_rmsnorm_row(
    G_CPTR(uint16_t) __restrict__ embed_row,
    G_CPTR(uint16_t) __restrict__ w,
    G_PTR(uint16_t) __restrict__ h_out,
    G_PTR(uint16_t) __restrict__ n_out,
    uint32_t hidden,
    float eps,
    uint32_t tid,
    float* s_red) {
    const uint32_t nv4 = hidden >> 3;
    const bool active = tid < nv4;
    float xv[8];
    float sq = 0.0f;
    if (active) {
        const uint4 x4 = reinterpret_cast<G_CPTR(uint4)>(embed_row)[tid];
        reinterpret_cast<G_PTR(uint4)>(h_out)[tid] = x4;
        const uint32_t words[4] = { x4.x, x4.y, x4.z, x4.w };
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            hix2_unpack_h2_word(words[k], xv[2 * k], xv[2 * k + 1]);
            sq += xv[2 * k] * xv[2 * k] + xv[2 * k + 1] * xv[2 * k + 1];
        }
    }
    const float inv = rsqrtf(lfm3_block_sum_256(sq, s_red) / static_cast<float>(hidden) + eps);
    if (active) {
        const uint4 w4 = reinterpret_cast<G_CPTR(uint4)>(w)[tid];
        const uint32_t ww[4] = { w4.x, w4.y, w4.z, w4.w };
        uint32_t ow[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float w0, w1;
            hix2_unpack_h2_word(ww[k], w0, w1);
            ow[k] = hix2_pack_h2_bits(hix2_round_f16_f(xv[2 * k] * inv) * w0, hix2_round_f16_f(xv[2 * k + 1] * inv) * w1);
        }
        reinterpret_cast<G_PTR(uint4)>(n_out)[tid] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
}

__device__ __forceinline__ void lfm3_mega_post_add_rmsnorm_impl(
    G_CPTR(uint16_t) __restrict__ x,
    G_CPTR(uint16_t) __restrict__ wp,
    G_CPTR(uint16_t) __restrict__ resid_in,
    G_PTR(uint16_t) __restrict__ resid_out,
    G_CPTR(uint16_t) __restrict__ wn,
    G_PTR(uint16_t) __restrict__ g_out,
    uint4* s_out,
    uint32_t hidden,
    float eps,
    uint32_t tid,
    float* s_red) {
    const uint32_t nv4 = hidden >> 3;
    const bool active = tid < nv4;
    float xv[8];
    float sq1 = 0.0f;
    if (active) {
        const uint4 x4 = reinterpret_cast<G_CPTR(uint4)>(x)[tid];
        const uint32_t words[4] = { x4.x, x4.y, x4.z, x4.w };
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            hix2_unpack_h2_word(words[k], xv[2 * k], xv[2 * k + 1]);
            sq1 += xv[2 * k] * xv[2 * k] + xv[2 * k + 1] * xv[2 * k + 1];
        }
    }
    const float inv1 = rsqrtf(lfm3_block_sum_256(sq1, s_red) / static_cast<float>(hidden) + eps);
    float sq2 = 0.0f;
    if (active) {
        const uint4 wp4 = reinterpret_cast<G_CPTR(uint4)>(wp)[tid];
        const uint4 r4 = reinterpret_cast<G_CPTR(uint4)>(resid_in)[tid];
        const uint32_t wpw[4] = { wp4.x, wp4.y, wp4.z, wp4.w };
        const uint32_t rw[4] = { r4.x, r4.y, r4.z, r4.w };
        uint32_t hw[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float w0, w1, r0, r1;
            hix2_unpack_h2_word(wpw[k], w0, w1);
            hix2_unpack_h2_word(rw[k], r0, r1);
            const float y0 = hix2_round_f16_f(hix2_round_f16_f(xv[2 * k] * inv1) * w0) + r0;
            const float y1 = hix2_round_f16_f(hix2_round_f16_f(xv[2 * k + 1] * inv1) * w1) + r1;
            hw[k] = hix2_pack_h2_bits(y0, y1);
            hix2_unpack_h2_word(hw[k], xv[2 * k], xv[2 * k + 1]);
            sq2 += xv[2 * k] * xv[2 * k] + xv[2 * k + 1] * xv[2 * k + 1];
        }
        if (resid_out != nullptr) {
            reinterpret_cast<G_PTR(uint4)>(resid_out)[tid] = make_uint4(hw[0], hw[1], hw[2], hw[3]);
        }
    }
    const float inv2 = rsqrtf(lfm3_block_sum_256(sq2, s_red) / static_cast<float>(hidden) + eps);
    if (active) {
        const uint4 wn4 = reinterpret_cast<G_CPTR(uint4)>(wn)[tid];
        const uint32_t wnw[4] = { wn4.x, wn4.y, wn4.z, wn4.w };
        uint32_t ow[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float w0, w1;
            hix2_unpack_h2_word(wnw[k], w0, w1);
            ow[k] = hix2_pack_h2_bits(hix2_round_f16_f(xv[2 * k] * inv2) * w0, hix2_round_f16_f(xv[2 * k + 1] * inv2) * w1);
        }
        const uint4 res = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        if (s_out != nullptr) s_out[tid] = res;
        if (g_out != nullptr) reinterpret_cast<G_PTR(uint4)>(g_out)[tid] = res;
    }
    if (s_out != nullptr) __syncthreads();
}

__device__ __forceinline__ void lfm3_mega_post_add_rmsnorm_row(
    G_CPTR(uint16_t) __restrict__ x,
    G_CPTR(uint16_t) __restrict__ wp,
    G_PTR(uint16_t) __restrict__ resid,
    G_CPTR(uint16_t) __restrict__ wn,
    G_PTR(uint16_t) __restrict__ out_next,
    uint32_t hidden,
    float eps,
    uint32_t tid,
    float* s_red) {
    lfm3_mega_post_add_rmsnorm_impl(x, wp, resid, resid, wn, out_next, nullptr, hidden, eps, tid, s_red);
}

__device__ __forceinline__ void lfm3_mega_post_add_rmsnorm_sx(
    G_CPTR(uint16_t) __restrict__ x,
    G_CPTR(uint16_t) __restrict__ wp,
    G_CPTR(uint16_t) __restrict__ resid_in,
    G_PTR(uint16_t) __restrict__ resid_out,
    G_CPTR(uint16_t) __restrict__ wn,
    uint4* s_out,
    uint32_t hidden,
    float eps,
    uint32_t tid,
    float* s_red) {
    lfm3_mega_post_add_rmsnorm_impl(x, wp, resid_in, resid_out, wn, nullptr, s_out, hidden, eps, tid, s_red);
}

__device__ __forceinline__ void lfm3_mega_qk_prep_head(
    G_CPTR(uint16_t) __restrict__ q,
    G_CPTR(uint16_t) __restrict__ k,
    G_CPTR(uint16_t) __restrict__ v,
    G_CPTR(uint16_t) __restrict__ q_norm_w,
    G_CPTR(uint16_t) __restrict__ k_norm_w,
    G_PTR(uint16_t) __restrict__ q_out,
    G_PTR(uint16_t) __restrict__ k_cache,
    G_PTR(uint16_t) __restrict__ v_cache,
    G_CPTR(int32_t) __restrict__ block_table,
    uint32_t page_size,
    uint32_t pos,
    uint32_t sq,
    uint32_t h,
    uint32_t lane,
    uint32_t n_q,
    uint32_t n_kv,
    uint32_t head_dim,
    uint32_t rope_angles,
    float rope_theta,
    float eps) {
    const uint32_t kind = h < n_q ? 0u : (h < n_q + n_kv ? 1u : 2u);
    const uint32_t hh = kind == 0u ? h : (kind == 1u ? h - n_q : h - n_q - n_kv);
    G_CPTR(uint16_t) src = (kind == 0u ? q : (kind == 1u ? k : v)) +
        (static_cast<uint64_t>(sq) * (kind == 0u ? n_q : n_kv) + hh) * head_dim;
    const uint64_t slot = static_cast<uint64_t>(lfm3_slot(block_table, pos, page_size)) * n_kv * head_dim + static_cast<uint64_t>(hh) * head_dim;

    if (kind == 2u) {
        const uint32_t nv4 = head_dim >> 3;
        if (lane < nv4) {
            reinterpret_cast<G_PTR(uint4)>(v_cache + slot)[lane] = reinterpret_cast<G_CPTR(uint4)>(src)[lane];
        }
        return;
    }
    G_CPTR(uint16_t) nw = kind == 0u ? q_norm_w : k_norm_w;
    const uint32_t half = head_dim / 2u;
    float a0[2] = {0.0f, 0.0f};
    float a1[2] = {0.0f, 0.0f};
    float sqv = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < 2u; ++j) {
        const uint32_t i = lane + 32u * j;
        if (i < half) {
            a0[j] = hix2_h_bits2f(src[i]);
            a1[j] = hix2_h_bits2f(src[i + half]);
            sqv += a0[j] * a0[j] + a1[j] * a1[j];
        }
    }
    const float inv = rsqrtf(hix2_wave_sum_f32(sqv) / static_cast<float>(head_dim) + eps);
    const float neg2_log2_theta_over_hd = (-2.0f / static_cast<float>(head_dim)) * log2f(rope_theta);
    G_PTR(uint16_t) dst = kind == 0u ? (q_out + (static_cast<uint64_t>(sq) * n_q + hh) * head_dim) : (k_cache + slot);
#pragma unroll
    for (uint32_t j = 0; j < 2u; ++j) {
        const uint32_t i = lane + 32u * j;
        if (i < half) {
            const float x0 = hix2_round_f16_f(hix2_round_f16_f(a0[j] * inv) * hix2_h_bits2f(nw[i]));
            const float x1 = hix2_round_f16_f(hix2_round_f16_f(a1[j] * inv) * hix2_h_bits2f(nw[i + half]));
            float cs = 1.0f, sn = 0.0f;
            if (i < rope_angles) {
                const float freq = exp2f(static_cast<float>(i) * neg2_log2_theta_over_hd);
                const float ang = static_cast<float>(pos) * freq;
                sincosf(ang, &sn, &cs);
                cs = hix2_round_f16_f(cs);
                sn = hix2_round_f16_f(sn);
            }
            dst[i] = hix2_f2h_bits(x0 * cs - x1 * sn);
            dst[i + half] = hix2_f2h_bits(x1 * cs + x0 * sn);
        }
    }
}

// Streaming register-based GQA split over keys: each lane holds 4 dims (hd=128 = 32*4).
__device__ __forceinline__ void lfm3_mega_attn_split_wave(
    G_CPTR(uint16_t) __restrict__ q,
    G_CPTR(uint16_t) __restrict__ k_cache,
    G_CPTR(uint16_t) __restrict__ v_cache,
    G_CPTR(int32_t) __restrict__ block_table,
    G_PTR(float) __restrict__ partial,
    uint32_t page_size,
    uint32_t pos,
    uint32_t window,
    uint32_t sq,
    uint32_t kvh,
    uint32_t q_local,
    uint32_t split,
    uint32_t n_splits,
    uint32_t lane,
    uint32_t n_q,
    uint32_t n_kv) {
    const uint32_t G = n_q / n_kv;
    const uint32_t h = kvh * G + q_local;
    const uint32_t hd = 128u;
    const uint32_t lo = (window != 0u && pos + 1u > window) ? pos + 1u - window : 0u;
    const uint32_t len = pos + 1u - lo;
    const uint32_t chunk = (len + n_splits - 1u) / n_splits;
    const uint32_t c0 = lo + split * chunk;
    const uint32_t c1 = (c0 + chunk < pos + 1u) ? (c0 + chunk) : (pos + 1u);
    const float scale = rsqrtf(128.0f);

    G_PTR(float) po = partial + ((static_cast<uint64_t>(sq) * n_q + h) * n_splits + split) * (hd + 2u);
    if (c0 >= c1) {
        if (lane == 0u) {
            po[0] = -INFINITY;
            po[1] = 0.0f;
        }
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) po[2u + lane * 4u + j] = 0.0f;
        return;
    }

    const uint2 q_u2 = reinterpret_cast<G_CPTR(uint2)>(q + (static_cast<uint64_t>(sq) * n_q + h) * hd)[lane];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_run = -INFINITY;
    float l_run = 0.0f;

    for (uint32_t kp = c0; kp < c1; ++kp) {
        const uint64_t base = (static_cast<uint64_t>(lfm3_slot(block_table, kp, page_size)) * n_kv + kvh) * hd;
        const uint2 k_u2 = reinterpret_cast<G_CPTR(uint2)>(k_cache + base)[lane];
        const uint2 v_u2 = reinterpret_cast<G_CPTR(uint2)>(v_cache + base)[lane];
        float s = hix2_dot2_u32(q_u2.x, k_u2.x, 0.0f);
        s = hix2_dot2_u32(q_u2.y, k_u2.y, s);
        s = hix2_wave_sum_f32(s) * scale;
        const float m_new = fmaxf(m_run, s);
        const float corr = expf(m_run - m_new);
        const float p = expf(s - m_new);
        l_run = l_run * corr + p;
        m_run = m_new;
        float v0, v1, v2, v3;
        hix2_unpack_h2_word(v_u2.x, v0, v1);
        hix2_unpack_h2_word(v_u2.y, v2, v3);
        acc[0] = acc[0] * corr + p * v0;
        acc[1] = acc[1] * corr + p * v1;
        acc[2] = acc[2] * corr + p * v2;
        acc[3] = acc[3] * corr + p * v3;
    }
    if (lane == 0u) {
        po[0] = m_run;
        po[1] = l_run;
    }
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) po[2u + lane * 4u + j] = acc[j];
}

__device__ __forceinline__ void lfm3_mega_attn_combine_wave(
    G_CPTR(float) __restrict__ partial,
    G_CPTR(uint16_t) __restrict__ gate,
    G_PTR(uint16_t) __restrict__ out,
    uint32_t sq,
    uint32_t h,
    uint32_t n_splits,
    uint32_t lane,
    uint32_t n_q) {
    const uint32_t hd = 128u;
    G_CPTR(float) ps = partial + (static_cast<uint64_t>(sq) * n_q + h) * n_splits * (hd + 2u);
    float mx = -INFINITY;
    for (uint32_t s = 0u; s < n_splits; ++s) mx = fmaxf(mx, ps[s * (hd + 2u)]);
    float l = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t s = 0u; s < n_splits; ++s) {
        const float ms = ps[s * (hd + 2u)];
        if (ms == -INFINITY) continue;
        const float w = expf(ms - mx);
        l += w * ps[s * (hd + 2u) + 1u];
        const float4 pv = *reinterpret_cast<G_CPTR(float4)>(&ps[s * (hd + 2u) + 2u + lane * 4u]);
        acc[0] += w * pv.x;
        acc[1] += w * pv.y;
        acc[2] += w * pv.z;
        acc[3] += w * pv.w;
    }
    const float g = hix2_h_bits2f(gate[static_cast<uint64_t>(sq) * n_q + h]);
    const float sg = hix2_round_f16_f(1.0f / (1.0f + expf(-g)));
    const uint32_t p0 = hix2_pack_h2_bits(hix2_round_f16_f(acc[0] / l) * sg, hix2_round_f16_f(acc[1] / l) * sg);
    const uint32_t p1 = hix2_pack_h2_bits(hix2_round_f16_f(acc[2] / l) * sg, hix2_round_f16_f(acc[3] / l) * sg);
    reinterpret_cast<G_PTR(uint2)>(out + (static_cast<uint64_t>(sq) * n_q + h) * hd)[lane] = make_uint2(p0, p1);
}

// B=1 GEMV reading x from LDS `xs4`, templated on WavesPerRow (1, 2, 4, or 8 within CTA).
template <uint32_t WavesPerRow>
__device__ __forceinline__ void lfm3_mega_b1_gemv_f16(
    const uint4* xs4,
    uint64_t w_va,
    uint64_t out_va,
    uint32_t n_rows,
    uint32_t k_cols,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t wave,
    uint32_t lane,
    float* s_red) {
    const uint32_t n_v4 = k_cols >> 3;
    G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(out_va);
    if constexpr (WavesPerRow == 1u) {
        const uint32_t gw = cta * 8u + wave;
        const uint32_t tw = mega_ctas * 8u;
        for (uint32_t r = gw; r < n_rows; r += tw) {
            G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(w_va) + static_cast<uint64_t>(r) * n_v4;
            float s0 = 0.0f, s1 = 0.0f;
            uint32_t p = 0u;
            for (; p + 128u <= n_v4; p += 128u) {
                const uint4 wv0 = lfm3_mega_load_u4_slc(&w4[p + lane]);
                const uint4 wv1 = lfm3_mega_load_u4_slc(&w4[p + lane + 32u]);
                const uint4 wv2 = lfm3_mega_load_u4_slc(&w4[p + lane + 64u]);
                const uint4 wv3 = lfm3_mega_load_u4_slc(&w4[p + lane + 96u]);
                const uint4 x0 = xs4[p + lane];
                const uint4 x1 = xs4[p + lane + 32u];
                const uint4 x2 = xs4[p + lane + 64u];
                const uint4 x3 = xs4[p + lane + 96u];
                s0 = lfm3_mega_dot_u4(x0, wv0, s0);
                s1 = lfm3_mega_dot_u4(x1, wv1, s1);
                s0 = lfm3_mega_dot_u4(x2, wv2, s0);
                s1 = lfm3_mega_dot_u4(x3, wv3, s1);
            }
            for (; p + lane < n_v4; p += 32u) {
                s0 = lfm3_mega_dot_u4(xs4[p + lane], lfm3_mega_load_u4_slc(&w4[p + lane]), s0);
            }
            const float tot = hix2_wave_sum_f32(s0 + s1);
            if (lane == 0u) out_p[r] = hix2_f2h_bits(tot);
        }
    } else if constexpr (WavesPerRow == 2u) {
        const uint32_t pair = wave >> 1;
        const uint32_t w_in = wave & 1u;
        const uint32_t th = mega_ctas * 4u;
        const uint32_t half_v4 = n_v4 >> 1;
        for (uint32_t r_base = cta * 4u; r_base < n_rows; r_base += th) {
            const uint32_t r = r_base + pair;
            const bool valid = (r < n_rows);
            float ws = 0.0f;
            if (valid) {
                G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(w_va) + static_cast<uint64_t>(r) * n_v4;
                const uint32_t p0 = w_in * half_v4;
                const uint32_t p1 = (w_in == 0u) ? half_v4 : n_v4;
                float s0 = 0.0f;
                for (uint32_t p = p0; p + lane < p1; p += 32u) {
                    s0 = lfm3_mega_dot_u4(xs4[p + lane], lfm3_mega_load_u4_slc(&w4[p + lane]), s0);
                }
                ws = hix2_wave_sum_f32(s0);
            }
            if (lane == 0u) s_red[wave] = ws;
            __syncthreads();
            if (valid && w_in == 0u && lane == 0u) {
                const uint32_t b = pair * 2u;
                out_p[r] = hix2_f2h_bits(s_red[b] + s_red[b + 1u]);
            }
            __syncthreads();
        }
    } else if constexpr (WavesPerRow == 4u) {
        const uint32_t half_cta = wave >> 2;
        const uint32_t w_in = wave & 3u;
        const uint32_t th = mega_ctas * 2u;
        const uint32_t chunk = (n_v4 / 4u);
        for (uint32_t r_base = cta * 2u; r_base < n_rows; r_base += th) {
            const uint32_t r = r_base + half_cta;
            const bool valid = (r < n_rows);
            float ws = 0.0f;
            if (valid) {
                G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(w_va) + static_cast<uint64_t>(r) * n_v4;
                const uint32_t p0 = w_in * chunk;
                const uint32_t p1 = (w_in == 3u) ? n_v4 : (p0 + chunk);
                float s0 = 0.0f;
                for (uint32_t p = p0; p + lane < p1; p += 32u) {
                    s0 = lfm3_mega_dot_u4(xs4[p + lane], lfm3_mega_load_u4_slc(&w4[p + lane]), s0);
                }
                ws = hix2_wave_sum_f32(s0);
            }
            if (lane == 0u) s_red[wave] = ws;
            __syncthreads();
            if (valid && w_in == 0u && lane == 0u) {
                const uint32_t b = half_cta * 4u;
                out_p[r] = hix2_f2h_bits(s_red[b] + s_red[b + 1u] + s_red[b + 2u] + s_red[b + 3u]);
            }
            __syncthreads();
        }
    } else {
        // WavesPerRow == 8: 1 row per CTA
        const uint32_t chunk = n_v4 / 8u;
        for (uint32_t r = cta; r < n_rows; r += mega_ctas) {
            G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(w_va) + static_cast<uint64_t>(r) * n_v4;
            const uint32_t p0 = wave * chunk;
            const uint32_t p1 = (wave == 7u) ? n_v4 : (p0 + chunk);
            float s0 = 0.0f, s1 = 0.0f;
            uint32_t p = p0;
            for (; p + 64u <= p1; p += 64u) {
                const uint4 wv0 = lfm3_mega_load_u4_slc(&w4[p + lane]);
                const uint4 wv1 = lfm3_mega_load_u4_slc(&w4[p + lane + 32u]);
                const uint4 x0 = xs4[p + lane];
                const uint4 x1 = xs4[p + lane + 32u];
                s0 = lfm3_mega_dot_u4(x0, wv0, s0);
                s1 = lfm3_mega_dot_u4(x1, wv1, s1);
            }
            for (; p + lane < p1; p += 32u) {
                s0 = lfm3_mega_dot_u4(xs4[p + lane], lfm3_mega_load_u4_slc(&w4[p + lane]), s0);
            }
            const float ws = hix2_wave_sum_f32(s0 + s1);
            if (lane == 0u) s_red[wave] = ws;
            __syncthreads();
            if (wave == 0u && lane == 0u) {
                float tot = 0.0f;
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) tot += s_red[i];
                out_p[r] = hix2_f2h_bits(tot);
            }
            __syncthreads();
        }
    }
}

} // namespace

// Persistent B=1 Decode Megakernel: grid=(mega_ctas, 1, 1), block=(256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_decode_mega_b1_f16(Hix2Lfm3DecodeMegaArgs a) {
    G_CPTR(Hix2Lfm3MegaState) st = reinterpret_cast<G_CPTR(Hix2Lfm3MegaState)>(hix2_uniform_u64<false>(a.state_va));
    G_CPTR(Hix2Lfm3MegaLayerDesc) layers = reinterpret_cast<G_CPTR(Hix2Lfm3MegaLayerDesc)>(st->layers_va);
    G_CPTR(Hix2Lfm3SeqDesc) dsc = reinterpret_cast<G_CPTR(Hix2Lfm3SeqDesc)>(a.seq_desc_va);

    const uint32_t cta = hix2_uniform_u32(static_cast<uint32_t>(blockIdx.x));
    const uint32_t tid = hix2_phase_u32(static_cast<uint32_t>(threadIdx.x));
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t mega_ctas = hix2_uniform_u32(st->mega_ctas);
    const uint32_t global_wave = cta * 8u + wave;
    const uint32_t total_waves = mega_ctas * 8u;
    const uint32_t hidden = st->hidden;
    const uint32_t inter = st->inter;
    const float eps = st->eps;

    __shared__ __attribute__((aligned(16))) uint4 s_x[960]; // 15,360 B (up to K=7680)
    __shared__ float s_red[32];
    __shared__ float s_amax_v[8];
    __shared__ uint32_t s_amax_i[8];
    __shared__ uint32_t s_gen;

    if (tid == 0u) s_gen = 0u;
    __syncthreads();

    const uint64_t slot_off = static_cast<uint64_t>(a.barrier_slot & 1u) * 1024ull;
    G_PTR(uint32_t) b_ctr = reinterpret_cast<G_PTR(uint32_t)>(st->barrier_ctr_va + slot_off);
    G_PTR(uint32_t) b_gen = reinterpret_cast<G_PTR(uint32_t)>(st->barrier_gen_va + slot_off);
    auto mega_sync = [&]() {
        hix2_mega_barrier_sync_striped<true, true, false>(b_ctr, b_gen, cta, mega_ctas, &s_gen);
    };

    if (cta == 0u) {
        lfm3_mega_clear_barrier_slot(st->barrier_ctr_va, st->barrier_gen_va, 1u - (a.barrier_slot & 1u), tid);
        if ((a.embed_mask & 1u) != 0u) {
            G_CPTR(uint16_t) emb_row = reinterpret_cast<G_CPTR(uint16_t)>(st->embed_va) + static_cast<uint64_t>(a.in_tok[0]) * hidden;
            lfm3_mega_embed_rmsnorm_row(emb_row, reinterpret_cast<G_CPTR(uint16_t)>(layers[0].op_norm),
                                        reinterpret_cast<G_PTR(uint16_t)>(a.h_va), reinterpret_cast<G_PTR(uint16_t)>(st->n_va),
                                        hidden, eps, tid, s_red);
        } else {
            lfm3_mega_rmsnorm_row(reinterpret_cast<G_CPTR(uint16_t)>(a.h_va), reinterpret_cast<G_CPTR(uint16_t)>(layers[0].op_norm),
                                  nullptr, reinterpret_cast<G_PTR(uint16_t)>(st->n_va), hidden, eps, tid, s_red);
        }
    }
    mega_sync();

    const uint32_t nv4_h = hidden >> 3;
    const uint32_t nv4_i = inter >> 3;
    const uint32_t pos = a.start_pos[0];

    for (uint32_t li = 0u; li < HIX2_LFM3_DESC_LAYERS; ++li) {
        if (hix2_mega_sync_aborted(s_gen)) return;
        const Hix2Lfm3MegaLayerDesc& l = layers[li];

        // Load n[hidden] into s_x on layer 0 only (subsequent layers populate s_x in post_ffn_norm)
        if (li == 0u) {
            G_CPTR(uint4) n4 = reinterpret_cast<G_CPTR(uint4)>(st->n_va);
            if (tid < nv4_h) s_x[tid] = n4[tid];
            __syncthreads();
        }

        if (l.kind == 0u) {
            // Conv layer: in_proj (3H x H)
            lfm3_mega_b1_gemv_f16<1u>(s_x, l.in_proj, st->bcx_va, 3u * hidden, hidden, cta, mega_ctas, wave, lane, s_red);
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            const uint32_t c = cta * 256u + tid;
            if (c < hidden) {
                lfm3_short_conv_run<7u>(
                    reinterpret_cast<G_CPTR(uint16_t)>(st->bcx_va),
                    reinterpret_cast<G_CPTR(uint16_t)>(l.conv_w),
                    reinterpret_cast<G_PTR(uint16_t)>(dsc[0].conv_state[li]),
                    reinterpret_cast<G_PTR(uint16_t)>(st->t1_va),
                    hidden, 1u, 0u, 1u, a.update_state, c);
            }
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            {
                G_CPTR(uint4) t4 = reinterpret_cast<G_CPTR(uint4)>(st->t1_va);
                if (tid < nv4_h) s_x[tid] = t4[tid];
                __syncthreads();
            }
            lfm3_mega_b1_gemv_f16<8u>(s_x, l.out_proj, st->ao_va, hidden, hidden, cta, mega_ctas, wave, lane, s_red);
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            lfm3_mega_post_add_rmsnorm_sx(
                reinterpret_cast<G_CPTR(uint16_t)>(st->ao_va),
                reinterpret_cast<G_CPTR(uint16_t)>(l.post_op_norm),
                reinterpret_cast<G_CPTR(uint16_t)>(a.h_va),
                (cta == 0u) ? reinterpret_cast<G_PTR(uint16_t)>(st->n_va) : nullptr,
                reinterpret_cast<G_CPTR(uint16_t)>(l.ffn_norm),
                s_x,
                hidden, eps, tid, s_red);
        } else {
            // Attention layer: fused q, k, v, gate projections sharing n in s_x
            const uint32_t qd = st->n_q * st->head_dim;
            const uint32_t kd = st->n_kv * st->head_dim;
            const uint32_t tot_rows = qd + 2u * kd + st->n_q;
            // Use 4 waves per row (2 rows/CTA) with uniform CTA loop bounds for barrier safety
            {
                const uint32_t half_cta = wave >> 2;
                const uint32_t w_in = wave & 3u;
                const uint32_t th = mega_ctas * 2u;
                const uint32_t chunk = nv4_h / 4u;
                for (uint32_t r_base = cta * 2u; r_base < tot_rows; r_base += th) {
                    const uint32_t r = r_base + half_cta;
                    const bool valid = (r < tot_rows);
                    uint64_t w_base = l.q_proj;
                    uint64_t o_base = st->qb_va;
                    uint32_t rr = r;
                    if (valid) {
                        if (rr >= qd + 2u * kd) {
                            w_base = l.gate_proj;
                            o_base = st->gate_va;
                            rr -= (qd + 2u * kd);
                        } else if (rr >= qd + kd) {
                            w_base = l.v_proj;
                            o_base = st->vb_va;
                            rr -= (qd + kd);
                        } else if (rr >= qd) {
                            w_base = l.k_proj;
                            o_base = st->kb_va;
                            rr -= qd;
                        }
                    }
                    float ws = 0.0f;
                    if (valid) {
                        G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(w_base) + static_cast<uint64_t>(rr) * nv4_h;
                        const uint32_t p0 = w_in * chunk;
                        const uint32_t p1 = (w_in == 3u) ? nv4_h : (p0 + chunk);
                        float s0 = 0.0f, s1 = 0.0f;
                        uint32_t p = p0;
                        for (; p + 64u <= p1; p += 64u) {
                            const uint4 wv0 = lfm3_mega_load_u4_slc(&w4[p + lane]);
                            const uint4 wv1 = lfm3_mega_load_u4_slc(&w4[p + lane + 32u]);
                            s0 = lfm3_mega_dot_u4(s_x[p + lane], wv0, s0);
                            s1 = lfm3_mega_dot_u4(s_x[p + lane + 32u], wv1, s1);
                        }
                        for (; p + lane < p1; p += 32u) {
                            s0 = lfm3_mega_dot_u4(s_x[p + lane], lfm3_mega_load_u4_slc(&w4[p + lane]), s0);
                        }
                        ws = hix2_wave_sum_f32(s0 + s1);
                    }
                    if (lane == 0u) s_red[wave] = ws;
                    __syncthreads();
                    if (valid && w_in == 0u && lane == 0u) {
                        const uint32_t b = half_cta * 4u;
                        reinterpret_cast<G_PTR(uint16_t)>(o_base)[rr] = hix2_f2h_bits(s_red[b] + s_red[b + 1u] + s_red[b + 2u] + s_red[b + 3u]);
                    }
                    __syncthreads();
                }
            }
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            if (global_wave < st->n_q + 2u * st->n_kv) {
                lfm3_mega_qk_prep_head(
                    reinterpret_cast<G_CPTR(uint16_t)>(st->qb_va),
                    reinterpret_cast<G_CPTR(uint16_t)>(st->kb_va),
                    reinterpret_cast<G_CPTR(uint16_t)>(st->vb_va),
                    reinterpret_cast<G_CPTR(uint16_t)>(l.q_norm),
                    reinterpret_cast<G_CPTR(uint16_t)>(l.k_norm),
                    reinterpret_cast<G_PTR(uint16_t)>(st->qo_va),
                    reinterpret_cast<G_PTR(uint16_t)>(dsc[0].k_cache[li]),
                    reinterpret_cast<G_PTR(uint16_t)>(dsc[0].v_cache[li]),
                    reinterpret_cast<G_CPTR(int32_t)>(dsc[0].block_table),
                    st->page_size, pos, 0u, global_wave, lane,
                    st->n_q, st->n_kv, st->head_dim, l.rope_angles, l.rope_theta, eps);
            }
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            const uint32_t lo = (l.window != 0u && pos + 1u > l.window) ? pos + 1u - l.window : 0u;
            const uint32_t len = pos + 1u - lo;
            const uint32_t avail_splits = (mega_ctas >> 2) * 2u;
            const uint32_t max_sp = st->max_attn_splits;
            const uint32_t cap_sp = (avail_splits < max_sp) ? avail_splits : max_sp;
            const uint32_t need_sp = (len + 15u) / 16u;
            uint32_t n_splits = (need_sp < cap_sp) ? need_sp : cap_sp;
            if (n_splits == 0u) n_splits = 1u;

            if (cta < (mega_ctas & ~3u)) {
                const uint32_t kvh = cta & 3u;
                const uint32_t split = (cta >> 2) * 2u + (wave >> 2);
                const uint32_t q_local = wave & 3u;
                if (split < n_splits) {
                    lfm3_mega_attn_split_wave(
                        reinterpret_cast<G_CPTR(uint16_t)>(st->qo_va),
                        reinterpret_cast<G_CPTR(uint16_t)>(dsc[0].k_cache[li]),
                        reinterpret_cast<G_CPTR(uint16_t)>(dsc[0].v_cache[li]),
                        reinterpret_cast<G_CPTR(int32_t)>(dsc[0].block_table),
                        reinterpret_cast<G_PTR(float)>(st->attn_partial_va),
                        st->page_size, pos, l.window, 0u, kvh, q_local, split, n_splits, lane, st->n_q, st->n_kv);
                }
            }
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            if (global_wave < st->n_q) {
                lfm3_mega_attn_combine_wave(
                    reinterpret_cast<G_CPTR(float)>(st->attn_partial_va),
                    reinterpret_cast<G_CPTR(uint16_t)>(st->gate_va),
                    reinterpret_cast<G_PTR(uint16_t)>(st->ao_va),
                    0u, global_wave, n_splits, lane, st->n_q);
            }
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            {
                G_CPTR(uint4) a4 = reinterpret_cast<G_CPTR(uint4)>(st->ao_va);
                if (tid < nv4_h) s_x[tid] = a4[tid];
                __syncthreads();
            }
            lfm3_mega_b1_gemv_f16<8u>(s_x, l.o_proj, st->t1_va, hidden, hidden, cta, mega_ctas, wave, lane, s_red);
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            lfm3_mega_post_add_rmsnorm_sx(
                reinterpret_cast<G_CPTR(uint16_t)>(st->t1_va),
                reinterpret_cast<G_CPTR(uint16_t)>(l.post_op_norm),
                reinterpret_cast<G_CPTR(uint16_t)>(a.h_va),
                (cta == 0u) ? reinterpret_cast<G_PTR(uint16_t)>(st->n_va) : nullptr,
                reinterpret_cast<G_CPTR(uint16_t)>(l.ffn_norm),
                s_x,
                hidden, eps, tid, s_red);
        }
        if (hix2_mega_sync_aborted(s_gen)) return;

        // Fused MLP: w1 + w3 + SwiGLU in registers -> ms[inter] (s_x already populated above)
        {
            G_PTR(uint16_t) ms_p = reinterpret_cast<G_PTR(uint16_t)>(st->ms_va);
            for (uint32_t r = global_wave; r < inter; r += total_waves) {
                G_CPTR(uint4) w1_row = reinterpret_cast<G_CPTR(uint4)>(l.w1) + static_cast<uint64_t>(r) * nv4_h;
                G_CPTR(uint4) w3_row = reinterpret_cast<G_CPTR(uint4)>(l.w3) + static_cast<uint64_t>(r) * nv4_h;
                float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
                for (uint32_t p = 0u; p + 64u <= nv4_h; p += 64u) {
                    const uint4 x0 = s_x[p + lane];
                    const uint4 x1 = s_x[p + lane + 32u];
                    a0 = lfm3_mega_dot_u4(x0, lfm3_mega_load_u4_slc(&w1_row[p + lane]), a0);
                    b0 = lfm3_mega_dot_u4(x0, lfm3_mega_load_u4_slc(&w3_row[p + lane]), b0);
                    a1 = lfm3_mega_dot_u4(x1, lfm3_mega_load_u4_slc(&w1_row[p + lane + 32u]), a1);
                    b1 = lfm3_mega_dot_u4(x1, lfm3_mega_load_u4_slc(&w3_row[p + lane + 32u]), b1);
                }
                const float sa = hix2_wave_sum_f32(a0 + a1);
                const float sb = hix2_wave_sum_f32(b0 + b1);
                if (lane == 0u) {
                    const float ga = hix2_round_f16_f(sa);
                    const float gb = hix2_round_f16_f(sb);
                    ms_p[r] = hix2_f2h_bits((ga / (1.0f + hw_exp2_f32(-ga * HIX2_LOG2E))) * gb);
                }
            }
        }
        mega_sync();
        if (hix2_mega_sync_aborted(s_gen)) return;

        // w2: [hidden, inter]
        {
            G_CPTR(uint4) ms4 = reinterpret_cast<G_CPTR(uint4)>(st->ms_va);
            for (uint32_t i = tid; i < nv4_i; i += 256u) s_x[i] = ms4[i];
            __syncthreads();
        }
        lfm3_mega_b1_gemv_f16<8u>(s_x, l.w2, st->t1_va, hidden, inter, cta, mega_ctas, wave, lane, s_red);
        mega_sync();
        if (hix2_mega_sync_aborted(s_gen)) return;

        if (li + 1u < HIX2_LFM3_DESC_LAYERS) {
            lfm3_mega_post_add_rmsnorm_sx(
                reinterpret_cast<G_CPTR(uint16_t)>(st->t1_va),
                reinterpret_cast<G_CPTR(uint16_t)>(l.post_ffn_norm),
                reinterpret_cast<G_CPTR(uint16_t)>(st->n_va),
                (cta == 0u) ? reinterpret_cast<G_PTR(uint16_t)>(a.h_va) : nullptr,
                reinterpret_cast<G_CPTR(uint16_t)>(layers[li + 1u].op_norm),
                s_x,
                hidden, eps, tid, s_red);
        } else if (a.do_head != 0u) {
            lfm3_mega_post_add_rmsnorm_sx(
                reinterpret_cast<G_CPTR(uint16_t)>(st->t1_va),
                reinterpret_cast<G_CPTR(uint16_t)>(l.post_ffn_norm),
                reinterpret_cast<G_CPTR(uint16_t)>(st->n_va),
                (cta == 0u) ? reinterpret_cast<G_PTR(uint16_t)>(a.h_va) : nullptr,
                reinterpret_cast<G_CPTR(uint16_t)>(st->embed_norm_va),
                s_x,
                hidden, eps, tid, s_red);
        } else if (cta == 0u) {
            lfm3_mega_rmsnorm_row(
                reinterpret_cast<G_CPTR(uint16_t)>(st->t1_va),
                reinterpret_cast<G_CPTR(uint16_t)>(l.post_ffn_norm),
                reinterpret_cast<G_CPTR(uint16_t)>(st->n_va),
                reinterpret_cast<G_PTR(uint16_t)>(a.h_va),
                hidden, eps, tid, s_red);
        }
    }

    if (a.do_head == 0u || hix2_mega_sync_aborted(s_gen)) return;

    // lm_head + argmax (s_x already holds embed_norm(h) from final post_ffn_norm)
    const uint32_t vocab = st->vocab_size;
    G_PTR(float) logits_p = (a.do_head == 2u) ? reinterpret_cast<G_PTR(float)>(st->logits_va) : nullptr;
    float bv = -1.0e30f;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t r = global_wave; r < vocab; r += total_waves) {
        G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(st->embed_va) + static_cast<uint64_t>(r) * nv4_h;
        float s0 = 0.0f, s1 = 0.0f;
        uint32_t p = 0u;
        for (; p + 128u <= nv4_h; p += 128u) {
            const uint4 wv0 = lfm3_mega_load_u4_slc(&w4[p + lane]);
            const uint4 wv1 = lfm3_mega_load_u4_slc(&w4[p + lane + 32u]);
            const uint4 wv2 = lfm3_mega_load_u4_slc(&w4[p + lane + 64u]);
            const uint4 wv3 = lfm3_mega_load_u4_slc(&w4[p + lane + 96u]);
            const uint4 x0 = s_x[p + lane];
            const uint4 x1 = s_x[p + lane + 32u];
            const uint4 x2 = s_x[p + lane + 64u];
            const uint4 x3 = s_x[p + lane + 96u];
            s0 = lfm3_mega_dot_u4(x0, wv0, s0);
            s1 = lfm3_mega_dot_u4(x1, wv1, s1);
            s0 = lfm3_mega_dot_u4(x2, wv2, s0);
            s1 = lfm3_mega_dot_u4(x3, wv3, s1);
        }
        for (; p + 64u <= nv4_h; p += 64u) {
            s0 = lfm3_mega_dot_u4(s_x[p + lane], lfm3_mega_load_u4_slc(&w4[p + lane]), s0);
            s1 = lfm3_mega_dot_u4(s_x[p + lane + 32u], lfm3_mega_load_u4_slc(&w4[p + lane + 32u]), s1);
        }
        const float tot = hix2_wave_sum_f32(s0 + s1);
        if (lane == 0u) {
            if (logits_p != nullptr) logits_p[r] = tot;
            if (tot > bv || (tot == bv && r < bi)) {
                bv = tot;
                bi = r;
            }
        }
    }
    if (lane == 0u) {
        s_amax_v[wave] = bv;
        s_amax_i[wave] = bi;
    }
    __syncthreads();
    if (wave == 0u) {
        float wv = (lane < 8u) ? s_amax_v[lane] : -1.0e30f;
        uint32_t wi = (lane < 8u) ? s_amax_i[lane] : 0xFFFFFFFFu;
        for (int m = 4; m >= 1; m >>= 1) {
            const float ov = __shfl_xor(wv, m);
            const uint32_t oi = __shfl_xor(wi, m);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0u) {
            reinterpret_cast<G_PTR(float)>(st->argmax_val_va)[cta] = wv;
            reinterpret_cast<G_PTR(uint32_t)>(st->argmax_idx_va)[cta] = wi;
        }
    }
    mega_sync();
    if (hix2_mega_sync_aborted(s_gen)) return;
    if (cta == 0u && wave == 0u) {
        G_CPTR(float) av = reinterpret_cast<G_CPTR(float)>(st->argmax_val_va);
        G_CPTR(uint32_t) ai = reinterpret_cast<G_CPTR(uint32_t)>(st->argmax_idx_va);
        float gb = -1.0e30f;
        uint32_t gi = 0xFFFFFFFFu;
        for (uint32_t c = lane; c < mega_ctas; c += 32u) {
            const float v = av[c];
            const uint32_t idx = ai[c];
            if (v > gb || (v == gb && idx < gi)) { gb = v; gi = idx; }
        }
        for (int m = 16; m >= 1; m >>= 1) {
            const float ov = __shfl_xor(gb, m);
            const uint32_t oi = __shfl_xor(gi, m);
            if (ov > gb || (ov == gb && oi < gi)) { gb = ov; gi = oi; }
        }
        if (lane == 0u) {
            reinterpret_cast<G_PTR(uint32_t)>(st->out_tok_va)[0] = gi;
        }
    }
}

// Persistent Batched Decode Megakernel (B = 2..16): grid=(mega_ctas, 1, 1), block=(256, 1, 1).
namespace {

template <uint32_t StripB, bool PreloadK>
__device__ __forceinline__ void lfm3_mega_batch_gemv(
    uint4* s_xb,
    uint64_t x_va,
    uint32_t ldx,
    uint64_t w_va,
    uint64_t out_va,
    uint32_t ldo,
    uint32_t B,
    uint32_t n_rows,
    uint32_t k_cols,
    uint32_t cta,
    uint32_t tid,
    uint32_t wave,
    uint32_t total_waves,
    uint32_t lane) {
    const uint32_t n_v4 = k_cols >> 3;
    G_CPTR(uint16_t) x_base = reinterpret_cast<G_CPTR(uint16_t)>(x_va);
    G_PTR(uint16_t) out_base = reinterpret_cast<G_PTR(uint16_t)>(out_va);
    if constexpr (PreloadK) {
        const uint32_t total_items = B * n_v4;
        for (uint32_t idx = tid; idx < total_items; idx += 256u) {
            const uint32_t b = idx >> 8;
            const uint32_t lv = idx & 255u;
            s_xb[b * 256u + lv] = reinterpret_cast<G_CPTR(uint4)>(x_base + static_cast<uint64_t>(b) * ldx)[lv];
        }
        __syncthreads();
        for (uint32_t r0 = cta * 8u; r0 < n_rows; r0 += total_waves) {
            const uint32_t r = r0 + wave;
            if (r < n_rows) {
                G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(w_va) + static_cast<uint64_t>(r) * n_v4;
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                uint32_t p = lane;
                for (; p + 32u < n_v4; p += 64u) {
                    const uint4 wv0 = lfm3_mega_load_u4_slc(&w4[p]);
                    const uint4 wv1 = lfm3_mega_load_u4_slc(&w4[p + 32u]);
#pragma unroll
                    for (uint32_t b = 0u; b < 4u; ++b) {
                        if (b < B) {
                            acc[b] = lfm3_mega_dot_u4(s_xb[b * 256u + p], wv0, acc[b]);
                            acc[b] = lfm3_mega_dot_u4(s_xb[b * 256u + p + 32u], wv1, acc[b]);
                        }
                    }
                }
                for (; p < n_v4; p += 32u) {
                    const uint4 wv = lfm3_mega_load_u4_slc(&w4[p]);
#pragma unroll
                    for (uint32_t b = 0u; b < 4u; ++b) {
                        if (b < B) acc[b] = lfm3_mega_dot_u4(s_xb[b * 256u + p], wv, acc[b]);
                    }
                }
#pragma unroll
                for (uint32_t b = 0u; b < 4u; ++b) {
                    if (b < B) {
                        const float tot = hix2_wave_sum_f32(acc[b]);
                        if (lane == 0u) out_base[static_cast<uint64_t>(b) * ldo + r] = hix2_f2h_bits(tot);
                    }
                }
            }
        }
        __syncthreads();
        return;
    } else {
        constexpr uint32_t ChkV4 = (StripB == 4u) ? 256u : 128u;
        for (uint32_t b0 = 0u; b0 < B; b0 += StripB) {
            const uint32_t bc = (B - b0 > StripB) ? StripB : (B - b0);
            for (uint32_t r0 = cta * 8u; r0 < n_rows; r0 += total_waves) {
                const uint32_t r = r0 + wave;
                const bool valid = (r < n_rows);
                G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(w_va) + static_cast<uint64_t>(r) * n_v4;
                float acc[StripB];
#pragma unroll
                for (uint32_t b = 0u; b < StripB; ++b) acc[b] = 0.0f;
                for (uint32_t k_off = 0u; k_off < n_v4; k_off += ChkV4) {
                    const uint32_t chk_v4 = (n_v4 - k_off > ChkV4) ? ChkV4 : (n_v4 - k_off);
                    const uint32_t items = bc * chk_v4;
                    for (uint32_t idx = tid; idx < items; idx += 256u) {
                        const uint32_t b = idx / chk_v4;
                        const uint32_t lv = idx % chk_v4;
                        s_xb[b * ChkV4 + lv] = reinterpret_cast<G_CPTR(uint4)>(x_base + static_cast<uint64_t>(b0 + b) * ldx)[k_off + lv];
                    }
                    __syncthreads();
                    if (valid) {
                        for (uint32_t j = 0u; j < chk_v4; j += 32u) {
                            const uint4 wv = lfm3_mega_load_u4_slc(&w4[k_off + j + lane]);
#pragma unroll
                            for (uint32_t b = 0u; b < StripB; ++b) {
                                if (b < bc) acc[b] = lfm3_mega_dot_u4(s_xb[b * ChkV4 + j + lane], wv, acc[b]);
                            }
                        }
                    }
                    __syncthreads();
                }
                if (valid) {
#pragma unroll
                    for (uint32_t b = 0u; b < StripB; ++b) {
                        if (b < bc) {
                            const float tot = hix2_wave_sum_f32(acc[b]);
                            if (lane == 0u) out_base[static_cast<uint64_t>(b0 + b) * ldo + r] = hix2_f2h_bits(tot);
                        }
                    }
                }
            }
        }
    }
}

template <uint32_t StripB>
__device__ __forceinline__ void lfm3_decode_mega_batch_impl(Hix2Lfm3DecodeMegaArgs a) {
    G_CPTR(Hix2Lfm3MegaState) st = reinterpret_cast<G_CPTR(Hix2Lfm3MegaState)>(hix2_uniform_u64<false>(a.state_va));
    G_CPTR(Hix2Lfm3MegaLayerDesc) layers = reinterpret_cast<G_CPTR(Hix2Lfm3MegaLayerDesc)>(st->layers_va);
    G_CPTR(Hix2Lfm3SeqDesc) dsc = reinterpret_cast<G_CPTR(Hix2Lfm3SeqDesc)>(a.seq_desc_va);

    const uint32_t B = hix2_uniform_u32(a.batch_n);
    if (B == 0u || B > HIX2_LFM3_MEGA_MAX_B) return;
    const uint32_t cta = hix2_uniform_u32(static_cast<uint32_t>(blockIdx.x));
    const uint32_t tid = hix2_phase_u32(static_cast<uint32_t>(threadIdx.x));
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t mega_ctas = hix2_uniform_u32(st->mega_ctas);
    const uint32_t global_wave = cta * 8u + wave;
    const uint32_t total_waves = mega_ctas * 8u;
    const uint32_t hidden = st->hidden;
    const uint32_t inter = st->inter;
    const float eps = st->eps;

    __shared__ __attribute__((aligned(16))) uint4 s_xb[1024]; // 16,384 B (4x2048 f16 or 8x1024 f16)
    __shared__ uint32_t s_in_tok[16];
    __shared__ uint32_t s_pos[16];
    __shared__ float s_red[32];
    __shared__ float s_amax_v[8];
    __shared__ uint32_t s_amax_i[8];
    __shared__ uint32_t s_gen;

    if (tid == 0u) s_gen = 0u;
    if (tid < 16u) {
        s_in_tok[tid] = a.in_tok[tid];
        s_pos[tid] = a.start_pos[tid];
    }
    __syncthreads();

    const uint64_t slot_off = static_cast<uint64_t>(a.barrier_slot & 1u) * 1024ull;
    G_PTR(uint32_t) b_ctr = reinterpret_cast<G_PTR(uint32_t)>(st->barrier_ctr_va + slot_off);
    G_PTR(uint32_t) b_gen = reinterpret_cast<G_PTR(uint32_t)>(st->barrier_gen_va + slot_off);
    auto mega_sync = [&]() {
        hix2_mega_barrier_sync_striped<true, true, false>(b_ctr, b_gen, cta, mega_ctas, &s_gen);
    };

    if (cta == 0u) {
        lfm3_mega_clear_barrier_slot(st->barrier_ctr_va, st->barrier_gen_va, 1u - (a.barrier_slot & 1u), tid);
    }
    for (uint32_t sq = cta; sq < B; sq += mega_ctas) {
        G_PTR(uint16_t) h_row = reinterpret_cast<G_PTR(uint16_t)>(a.h_va) + static_cast<uint64_t>(sq) * hidden;
        G_PTR(uint16_t) n_row = reinterpret_cast<G_PTR(uint16_t)>(st->n_va) + static_cast<uint64_t>(sq) * hidden;
        if ((a.embed_mask & (1u << sq)) != 0u) {
            G_CPTR(uint16_t) emb_row = reinterpret_cast<G_CPTR(uint16_t)>(st->embed_va) + static_cast<uint64_t>(s_in_tok[sq]) * hidden;
            lfm3_mega_embed_rmsnorm_row(emb_row, reinterpret_cast<G_CPTR(uint16_t)>(layers[0].op_norm), h_row, n_row, hidden, eps, tid, s_red);
        } else {
            lfm3_mega_rmsnorm_row(h_row, reinterpret_cast<G_CPTR(uint16_t)>(layers[0].op_norm), nullptr, n_row, hidden, eps, tid, s_red);
        }
    }
    mega_sync();

    const uint32_t nv4_h = hidden >> 3;
    const uint32_t nv4_i = inter >> 3;

    for (uint32_t li = 0u; li < HIX2_LFM3_DESC_LAYERS; ++li) {
        if (hix2_mega_sync_aborted(s_gen)) return;
        const Hix2Lfm3MegaLayerDesc& l = layers[li];

        if (l.kind == 0u) {
            lfm3_mega_batch_gemv<StripB, (StripB == 4u)>(s_xb, st->n_va, hidden, l.in_proj, st->bcx_va, 3u * hidden, B, 3u * hidden, hidden, cta, tid, wave, total_waves, lane);
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            for (uint32_t idx = cta * 256u + tid; idx < B * hidden; idx += mega_ctas * 256u) {
                const uint32_t sq = idx / hidden;
                const uint32_t c = idx % hidden;
                lfm3_short_conv_run<7u>(
                    reinterpret_cast<G_CPTR(uint16_t)>(st->bcx_va) + static_cast<uint64_t>(sq) * 3u * hidden,
                    reinterpret_cast<G_CPTR(uint16_t)>(l.conv_w),
                    reinterpret_cast<G_PTR(uint16_t)>(dsc[sq].conv_state[li]),
                    reinterpret_cast<G_PTR(uint16_t)>(st->t1_va) + static_cast<uint64_t>(sq) * hidden,
                    hidden, 1u, 0u, 1u, a.update_state, c);
            }
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            lfm3_mega_batch_gemv<StripB, (StripB == 4u)>(s_xb, st->t1_va, hidden, l.out_proj, st->ao_va, hidden, B, hidden, hidden, cta, tid, wave, total_waves, lane);
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            for (uint32_t sq = cta; sq < B; sq += mega_ctas) {
                lfm3_mega_post_add_rmsnorm_row(
                    reinterpret_cast<G_CPTR(uint16_t)>(st->ao_va) + static_cast<uint64_t>(sq) * hidden,
                    reinterpret_cast<G_CPTR(uint16_t)>(l.post_op_norm),
                    reinterpret_cast<G_PTR(uint16_t)>(a.h_va) + static_cast<uint64_t>(sq) * hidden,
                    reinterpret_cast<G_CPTR(uint16_t)>(l.ffn_norm),
                    reinterpret_cast<G_PTR(uint16_t)>(st->n_va) + static_cast<uint64_t>(sq) * hidden,
                    hidden, eps, tid, s_red);
            }
            mega_sync();
        } else {
            const uint32_t qd = st->n_q * st->head_dim;
            const uint32_t kd = st->n_kv * st->head_dim;
            const uint32_t tot_rows = qd + 2u * kd + st->n_q;
            G_CPTR(uint16_t) n_base = reinterpret_cast<G_CPTR(uint16_t)>(st->n_va);
            if constexpr (StripB == 4u) {
                const uint32_t total_items = B * nv4_h;
                for (uint32_t idx = tid; idx < total_items; idx += 256u) {
                    const uint32_t b = idx >> 8;
                    const uint32_t lv = idx & 255u;
                    s_xb[b * 256u + lv] = reinterpret_cast<G_CPTR(uint4)>(n_base + static_cast<uint64_t>(b) * hidden)[lv];
                }
                __syncthreads();
                for (uint32_t r0 = cta * 8u; r0 < tot_rows; r0 += total_waves) {
                    const uint32_t r = r0 + wave;
                    if (r < tot_rows) {
                        uint64_t w_base = l.q_proj;
                        uint64_t o_base = st->qb_va;
                        uint32_t ldo = qd;
                        uint32_t rr = r;
                        if (rr >= qd + 2u * kd) {
                            w_base = l.gate_proj; o_base = st->gate_va; ldo = st->n_q; rr -= (qd + 2u * kd);
                        } else if (rr >= qd + kd) {
                            w_base = l.v_proj; o_base = st->vb_va; ldo = kd; rr -= (qd + kd);
                        } else if (rr >= qd) {
                            w_base = l.k_proj; o_base = st->kb_va; ldo = kd; rr -= qd;
                        }
                        G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(w_base) + static_cast<uint64_t>(rr) * nv4_h;
                        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (uint32_t p = lane; p < nv4_h; p += 32u) {
                            const uint4 wv = lfm3_mega_load_u4_slc(&w4[p]);
#pragma unroll
                            for (uint32_t b = 0u; b < 4u; ++b) {
                                if (b < B) acc[b] = lfm3_mega_dot_u4(s_xb[b * 256u + p], wv, acc[b]);
                            }
                        }
                        G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(o_base);
#pragma unroll
                        for (uint32_t b = 0u; b < 4u; ++b) {
                            if (b < B) {
                                const float tot = hix2_wave_sum_f32(acc[b]);
                                if (lane == 0u) out_p[static_cast<uint64_t>(b) * ldo + rr] = hix2_f2h_bits(tot);
                            }
                        }
                    }
                }
                __syncthreads();
            } else {
                for (uint32_t b0 = 0u; b0 < B; b0 += 8u) {
                    const uint32_t bc = (B - b0 > 8u) ? 8u : (B - b0);
                    for (uint32_t r0 = cta * 8u; r0 < tot_rows; r0 += total_waves) {
                        const uint32_t r = r0 + wave;
                        const bool valid = (r < tot_rows);
                        uint64_t w_base = l.q_proj;
                        uint64_t o_base = st->qb_va;
                        uint32_t ldo = qd;
                        uint32_t rr = r;
                        if (valid) {
                            if (rr >= qd + 2u * kd) {
                                w_base = l.gate_proj; o_base = st->gate_va; ldo = st->n_q; rr -= (qd + 2u * kd);
                            } else if (rr >= qd + kd) {
                                w_base = l.v_proj; o_base = st->vb_va; ldo = kd; rr -= (qd + kd);
                            } else if (rr >= qd) {
                                w_base = l.k_proj; o_base = st->kb_va; ldo = kd; rr -= qd;
                            }
                        }
                        G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(w_base) + static_cast<uint64_t>(rr) * nv4_h;
                        float acc[8];
#pragma unroll
                        for (uint32_t b = 0u; b < 8u; ++b) acc[b] = 0.0f;
                        for (uint32_t k_off = 0u; k_off < nv4_h; k_off += 128u) {
                            const uint32_t sub_items = bc * 128u;
                            for (uint32_t idx = tid; idx < sub_items; idx += 256u) {
                                const uint32_t b = idx >> 7;
                                const uint32_t lv = idx & 127u;
                                s_xb[b * 128u + lv] = reinterpret_cast<G_CPTR(uint4)>(n_base + static_cast<uint64_t>(b0 + b) * hidden)[k_off + lv];
                            }
                            __syncthreads();
                            if (valid) {
                                for (uint32_t j = 0u; j < 128u; j += 32u) {
                                    const uint4 wv = lfm3_mega_load_u4_slc(&w4[k_off + j + lane]);
#pragma unroll
                                    for (uint32_t b = 0u; b < 8u; ++b) {
                                        if (b < bc) acc[b] = lfm3_mega_dot_u4(s_xb[b * 128u + j + lane], wv, acc[b]);
                                    }
                                }
                            }
                            __syncthreads();
                        }
                        if (valid) {
                            G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(o_base);
#pragma unroll
                            for (uint32_t b = 0u; b < 8u; ++b) {
                                if (b < bc) {
                                    const float tot = hix2_wave_sum_f32(acc[b]);
                                    if (lane == 0u) out_p[static_cast<uint64_t>(b0 + b) * ldo + rr] = hix2_f2h_bits(tot);
                                }
                            }
                        }
                    }
                }
            }
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            const uint32_t heads_per_seq = st->n_q + 2u * st->n_kv;
            for (uint32_t gw = global_wave; gw < B * heads_per_seq; gw += total_waves) {
                const uint32_t sq = gw / heads_per_seq;
                const uint32_t hh = gw % heads_per_seq;
                lfm3_mega_qk_prep_head(
                    reinterpret_cast<G_CPTR(uint16_t)>(st->qb_va),
                    reinterpret_cast<G_CPTR(uint16_t)>(st->kb_va),
                    reinterpret_cast<G_CPTR(uint16_t)>(st->vb_va),
                    reinterpret_cast<G_CPTR(uint16_t)>(l.q_norm),
                    reinterpret_cast<G_CPTR(uint16_t)>(l.k_norm),
                    reinterpret_cast<G_PTR(uint16_t)>(st->qo_va),
                    reinterpret_cast<G_PTR(uint16_t)>(dsc[sq].k_cache[li]),
                    reinterpret_cast<G_PTR(uint16_t)>(dsc[sq].v_cache[li]),
                    reinterpret_cast<G_CPTR(int32_t)>(dsc[sq].block_table),
                    st->page_size, s_pos[sq], sq, hh, lane,
                    st->n_q, st->n_kv, st->head_dim, l.rope_angles, l.rope_theta, eps);
            }
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            const uint32_t n_pairs = B * st->n_kv;
            uint32_t splits_per_pair = (mega_ctas * 2u) / n_pairs;
            if (splits_per_pair == 0u) splits_per_pair = 1u;
            if (splits_per_pair > st->max_attn_splits) splits_per_pair = st->max_attn_splits;
            const uint32_t total_tasks = n_pairs * splits_per_pair;
            for (uint32_t task = cta * 2u + (wave >> 2); task < total_tasks; task += mega_ctas * 2u) {
                const uint32_t pair = task / splits_per_pair;
                const uint32_t split = task % splits_per_pair;
                const uint32_t sq = pair / st->n_kv;
                const uint32_t kvh = pair % st->n_kv;
                const uint32_t q_local = wave & 3u;
                lfm3_mega_attn_split_wave(
                    reinterpret_cast<G_CPTR(uint16_t)>(st->qo_va),
                    reinterpret_cast<G_CPTR(uint16_t)>(dsc[sq].k_cache[li]),
                    reinterpret_cast<G_CPTR(uint16_t)>(dsc[sq].v_cache[li]),
                    reinterpret_cast<G_CPTR(int32_t)>(dsc[sq].block_table),
                    reinterpret_cast<G_PTR(float)>(st->attn_partial_va),
                    st->page_size, s_pos[sq], l.window, sq, kvh, q_local, split, splits_per_pair, lane, st->n_q, st->n_kv);
            }
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            for (uint32_t gw = global_wave; gw < B * st->n_q; gw += total_waves) {
                const uint32_t sq = gw / st->n_q;
                const uint32_t h_idx = gw % st->n_q;
                lfm3_mega_attn_combine_wave(
                    reinterpret_cast<G_CPTR(float)>(st->attn_partial_va),
                    reinterpret_cast<G_CPTR(uint16_t)>(st->gate_va),
                    reinterpret_cast<G_PTR(uint16_t)>(st->ao_va),
                    sq, h_idx, splits_per_pair, lane, st->n_q);
            }
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            lfm3_mega_batch_gemv<StripB, (StripB == 4u)>(s_xb, st->ao_va, hidden, l.o_proj, st->t1_va, hidden, B, hidden, hidden, cta, tid, wave, total_waves, lane);
            mega_sync();
            if (hix2_mega_sync_aborted(s_gen)) return;

            for (uint32_t sq = cta; sq < B; sq += mega_ctas) {
                lfm3_mega_post_add_rmsnorm_row(
                    reinterpret_cast<G_CPTR(uint16_t)>(st->t1_va) + static_cast<uint64_t>(sq) * hidden,
                    reinterpret_cast<G_CPTR(uint16_t)>(l.post_op_norm),
                    reinterpret_cast<G_PTR(uint16_t)>(a.h_va) + static_cast<uint64_t>(sq) * hidden,
                    reinterpret_cast<G_CPTR(uint16_t)>(l.ffn_norm),
                    reinterpret_cast<G_PTR(uint16_t)>(st->n_va) + static_cast<uint64_t>(sq) * hidden,
                    hidden, eps, tid, s_red);
            }
            mega_sync();
        }
        if (hix2_mega_sync_aborted(s_gen)) return;

        // Fused batched w1 + w3 + SwiGLU
        {
            G_CPTR(uint16_t) n_base = reinterpret_cast<G_CPTR(uint16_t)>(st->n_va);
            G_PTR(uint16_t) ms_base = reinterpret_cast<G_PTR(uint16_t)>(st->ms_va);
            if constexpr (StripB == 4u) {
                const uint32_t total_items = B * nv4_h;
                for (uint32_t idx = tid; idx < total_items; idx += 256u) {
                    const uint32_t b = idx >> 8;
                    const uint32_t lv = idx & 255u;
                    s_xb[b * 256u + lv] = reinterpret_cast<G_CPTR(uint4)>(n_base + static_cast<uint64_t>(b) * hidden)[lv];
                }
                __syncthreads();
                for (uint32_t r0 = cta * 8u; r0 < inter; r0 += total_waves) {
                    const uint32_t r = r0 + wave;
                    if (r < inter) {
                        G_CPTR(uint4) w1_row = reinterpret_cast<G_CPTR(uint4)>(l.w1) + static_cast<uint64_t>(r) * nv4_h;
                        G_CPTR(uint4) w3_row = reinterpret_cast<G_CPTR(uint4)>(l.w3) + static_cast<uint64_t>(r) * nv4_h;
                        float a_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        float b_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (uint32_t p = lane; p < nv4_h; p += 32u) {
                            const uint4 wv1 = lfm3_mega_load_u4_slc(&w1_row[p]);
                            const uint4 wv3 = lfm3_mega_load_u4_slc(&w3_row[p]);
#pragma unroll
                            for (uint32_t b = 0u; b < 4u; ++b) {
                                if (b < B) {
                                    const uint4 xv = s_xb[b * 256u + p];
                                    a_acc[b] = lfm3_mega_dot_u4(xv, wv1, a_acc[b]);
                                    b_acc[b] = lfm3_mega_dot_u4(xv, wv3, b_acc[b]);
                                }
                            }
                        }
#pragma unroll
                        for (uint32_t b = 0u; b < 4u; ++b) {
                            if (b < B) {
                                const float sa = hix2_wave_sum_f32(a_acc[b]);
                                const float sb = hix2_wave_sum_f32(b_acc[b]);
                                if (lane == 0u) {
                                    const float ga = hix2_round_f16_f(sa);
                                    const float gb = hix2_round_f16_f(sb);
                                    ms_base[static_cast<uint64_t>(b) * inter + r] = hix2_f2h_bits((ga / (1.0f + hw_exp2_f32(-ga * HIX2_LOG2E))) * gb);
                                }
                            }
                        }
                    }
                }
                __syncthreads();
            } else {
                for (uint32_t b0 = 0u; b0 < B; b0 += 8u) {
                    const uint32_t bc = (B - b0 > 8u) ? 8u : (B - b0);
                    for (uint32_t r0 = cta * 8u; r0 < inter; r0 += total_waves) {
                        const uint32_t r = r0 + wave;
                        const bool valid = (r < inter);
                        G_CPTR(uint4) w1_row = reinterpret_cast<G_CPTR(uint4)>(l.w1) + static_cast<uint64_t>(r) * nv4_h;
                        G_CPTR(uint4) w3_row = reinterpret_cast<G_CPTR(uint4)>(l.w3) + static_cast<uint64_t>(r) * nv4_h;
                        float a_acc[8], b_acc[8];
#pragma unroll
                        for (uint32_t b = 0u; b < 8u; ++b) { a_acc[b] = 0.0f; b_acc[b] = 0.0f; }
                        for (uint32_t k_off = 0u; k_off < nv4_h; k_off += 128u) {
                            const uint32_t sub_items = bc * 128u;
                            for (uint32_t idx = tid; idx < sub_items; idx += 256u) {
                                const uint32_t b = idx >> 7;
                                const uint32_t lv = idx & 127u;
                                s_xb[b * 128u + lv] = reinterpret_cast<G_CPTR(uint4)>(n_base + static_cast<uint64_t>(b0 + b) * hidden)[k_off + lv];
                            }
                            __syncthreads();
                            if (valid) {
                                for (uint32_t j = 0u; j < 128u; j += 32u) {
                                    const uint4 wv1 = lfm3_mega_load_u4_slc(&w1_row[k_off + j + lane]);
                                    const uint4 wv3 = lfm3_mega_load_u4_slc(&w3_row[k_off + j + lane]);
#pragma unroll
                                    for (uint32_t b = 0u; b < 8u; ++b) {
                                        if (b < bc) {
                                            const uint4 xv = s_xb[b * 128u + j + lane];
                                            a_acc[b] = lfm3_mega_dot_u4(xv, wv1, a_acc[b]);
                                            b_acc[b] = lfm3_mega_dot_u4(xv, wv3, b_acc[b]);
                                        }
                                    }
                                }
                            }
                            __syncthreads();
                        }
                        if (valid) {
#pragma unroll
                            for (uint32_t b = 0u; b < 8u; ++b) {
                                if (b < bc) {
                                    const float sa = hix2_wave_sum_f32(a_acc[b]);
                                    const float sb = hix2_wave_sum_f32(b_acc[b]);
                                    if (lane == 0u) {
                                        const float ga = hix2_round_f16_f(sa);
                                        const float gb = hix2_round_f16_f(sb);
                                        ms_base[static_cast<uint64_t>(b0 + b) * inter + r] = hix2_f2h_bits((ga / (1.0f + hw_exp2_f32(-ga * HIX2_LOG2E))) * gb);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        mega_sync();
        if (hix2_mega_sync_aborted(s_gen)) return;

        lfm3_mega_batch_gemv<StripB, false>(s_xb, st->ms_va, inter, l.w2, st->t1_va, hidden, B, hidden, inter, cta, tid, wave, total_waves, lane);
        mega_sync();
        if (hix2_mega_sync_aborted(s_gen)) return;

        for (uint32_t sq = cta; sq < B; sq += mega_ctas) {
            G_CPTR(uint16_t) t_row = reinterpret_cast<G_CPTR(uint16_t)>(st->t1_va) + static_cast<uint64_t>(sq) * hidden;
            G_PTR(uint16_t) h_row = reinterpret_cast<G_PTR(uint16_t)>(a.h_va) + static_cast<uint64_t>(sq) * hidden;
            G_PTR(uint16_t) n_row = reinterpret_cast<G_PTR(uint16_t)>(st->n_va) + static_cast<uint64_t>(sq) * hidden;
            if (li + 1u < HIX2_LFM3_DESC_LAYERS) {
                lfm3_mega_post_add_rmsnorm_row(t_row, reinterpret_cast<G_CPTR(uint16_t)>(l.post_ffn_norm), h_row, reinterpret_cast<G_CPTR(uint16_t)>(layers[li + 1u].op_norm), n_row, hidden, eps, tid, s_red);
            } else if (a.do_head != 0u) {
                lfm3_mega_post_add_rmsnorm_row(t_row, reinterpret_cast<G_CPTR(uint16_t)>(l.post_ffn_norm), h_row, reinterpret_cast<G_CPTR(uint16_t)>(st->embed_norm_va), n_row, hidden, eps, tid, s_red);
            } else {
                lfm3_mega_rmsnorm_row(t_row, reinterpret_cast<G_CPTR(uint16_t)>(l.post_ffn_norm), h_row, h_row, hidden, eps, tid, s_red);
            }
        }
        if (li + 1u < HIX2_LFM3_DESC_LAYERS || a.do_head != 0u) {
            mega_sync();
        }
    }

    if (a.do_head == 0u || hix2_mega_sync_aborted(s_gen)) return;

    const uint32_t vocab = st->vocab_size;
    G_CPTR(uint16_t) n_base = reinterpret_cast<G_CPTR(uint16_t)>(st->n_va);
    G_PTR(float) logits_base = (a.do_head == 2u) ? reinterpret_cast<G_PTR(float)>(st->logits_va) : nullptr;
    if constexpr (StripB == 4u) {
        const uint32_t total_items = B * nv4_h;
        for (uint32_t idx = tid; idx < total_items; idx += 256u) {
            const uint32_t b = idx >> 8;
            const uint32_t lv = idx & 255u;
            s_xb[b * 256u + lv] = reinterpret_cast<G_CPTR(uint4)>(n_base + static_cast<uint64_t>(b) * hidden)[lv];
        }
        __syncthreads();
        float bv[4] = {-1.0e30f, -1.0e30f, -1.0e30f, -1.0e30f};
        uint32_t bi[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
        for (uint32_t r0 = cta * 8u; r0 < vocab; r0 += total_waves) {
            const uint32_t r = r0 + wave;
            if (r < vocab) {
                G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(st->embed_va) + static_cast<uint64_t>(r) * nv4_h;
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (uint32_t p = lane; p < nv4_h; p += 32u) {
                    const uint4 wv = lfm3_mega_load_u4_slc(&w4[p]);
#pragma unroll
                    for (uint32_t b = 0u; b < 4u; ++b) {
                        if (b < B) acc[b] = lfm3_mega_dot_u4(s_xb[b * 256u + p], wv, acc[b]);
                    }
                }
#pragma unroll
                for (uint32_t b = 0u; b < 4u; ++b) {
                    if (b < B) {
                        const float tot = hix2_wave_sum_f32(acc[b]);
                        if (lane == 0u) {
                            if (logits_base != nullptr) logits_base[static_cast<uint64_t>(b) * vocab + r] = tot;
                            if (tot > bv[b] || (tot == bv[b] && r < bi[b])) { bv[b] = tot; bi[b] = r; }
                        }
                    }
                }
            }
        }
#pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            if (b < B) {
                if (lane == 0u) { s_amax_v[wave] = bv[b]; s_amax_i[wave] = bi[b]; }
                __syncthreads();
                if (wave == 0u) {
                    float wv = (lane < 8u) ? s_amax_v[lane] : -1.0e30f;
                    uint32_t wi = (lane < 8u) ? s_amax_i[lane] : 0xFFFFFFFFu;
                    for (int m = 4; m >= 1; m >>= 1) {
                        const float ov = __shfl_xor(wv, m);
                        const uint32_t oi = __shfl_xor(wi, m);
                        if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
                    }
                    if (lane == 0u) {
                        reinterpret_cast<G_PTR(float)>(st->argmax_val_va)[static_cast<uint64_t>(b) * mega_ctas + cta] = wv;
                        reinterpret_cast<G_PTR(uint32_t)>(st->argmax_idx_va)[static_cast<uint64_t>(b) * mega_ctas + cta] = wi;
                    }
                }
                __syncthreads();
            }
        }
    } else {
        for (uint32_t b0 = 0u; b0 < B; b0 += 8u) {
            const uint32_t bc = (B - b0 > 8u) ? 8u : (B - b0);
            float bv[8];
            uint32_t bi[8];
#pragma unroll
            for (uint32_t b = 0u; b < 8u; ++b) { bv[b] = -1.0e30f; bi[b] = 0xFFFFFFFFu; }
            for (uint32_t r0 = cta * 8u; r0 < vocab; r0 += total_waves) {
                const uint32_t r = r0 + wave;
                const bool valid = (r < vocab);
                G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(st->embed_va) + static_cast<uint64_t>(r) * nv4_h;
                float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                for (uint32_t k_off = 0u; k_off < nv4_h; k_off += 128u) {
                    const uint32_t sub_items = bc * 128u;
                    for (uint32_t idx = tid; idx < sub_items; idx += 256u) {
                        const uint32_t b = idx >> 7;
                        const uint32_t lv = idx & 127u;
                        s_xb[b * 128u + lv] = reinterpret_cast<G_CPTR(uint4)>(n_base + static_cast<uint64_t>(b0 + b) * hidden)[k_off + lv];
                    }
                    __syncthreads();
                    if (valid) {
                        for (uint32_t j = 0u; j < 128u; j += 32u) {
                            const uint4 wv = lfm3_mega_load_u4_slc(&w4[k_off + j + lane]);
#pragma unroll
                            for (uint32_t b = 0u; b < 8u; ++b) {
                                if (b < bc) acc[b] = lfm3_mega_dot_u4(s_xb[b * 128u + j + lane], wv, acc[b]);
                            }
                        }
                    }
                    __syncthreads();
                }
                if (valid) {
#pragma unroll
                    for (uint32_t b = 0u; b < 8u; ++b) {
                        if (b < bc) {
                            const float tot = hix2_wave_sum_f32(acc[b]);
                            if (lane == 0u) {
                                if (logits_base != nullptr) logits_base[static_cast<uint64_t>(b0 + b) * vocab + r] = tot;
                                if (tot > bv[b] || (tot == bv[b] && r < bi[b])) { bv[b] = tot; bi[b] = r; }
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (uint32_t b = 0u; b < 8u; ++b) {
                if (b < bc) {
                    if (lane == 0u) { s_amax_v[wave] = bv[b]; s_amax_i[wave] = bi[b]; }
                    __syncthreads();
                    if (wave == 0u) {
                        float wv = (lane < 8u) ? s_amax_v[lane] : -1.0e30f;
                        uint32_t wi = (lane < 8u) ? s_amax_i[lane] : 0xFFFFFFFFu;
                        for (int m = 4; m >= 1; m >>= 1) {
                            const float ov = __shfl_xor(wv, m);
                            const uint32_t oi = __shfl_xor(wi, m);
                            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
                        }
                        if (lane == 0u) {
                            reinterpret_cast<G_PTR(float)>(st->argmax_val_va)[static_cast<uint64_t>(b0 + b) * mega_ctas + cta] = wv;
                            reinterpret_cast<G_PTR(uint32_t)>(st->argmax_idx_va)[static_cast<uint64_t>(b0 + b) * mega_ctas + cta] = wi;
                        }
                    }
                    __syncthreads();
                }
            }
        }
    }
    mega_sync();
    if (hix2_mega_sync_aborted(s_gen)) return;

    for (uint32_t b = cta; b < B; b += mega_ctas) {
        if (wave == 0u) {
            G_CPTR(float) av = reinterpret_cast<G_CPTR(float)>(st->argmax_val_va) + static_cast<uint64_t>(b) * mega_ctas;
            G_CPTR(uint32_t) ai = reinterpret_cast<G_CPTR(uint32_t)>(st->argmax_idx_va) + static_cast<uint64_t>(b) * mega_ctas;
            float gb = -1.0e30f;
            uint32_t gi = 0xFFFFFFFFu;
            for (uint32_t c = lane; c < mega_ctas; c += 32u) {
                const float v = av[c];
                const uint32_t idx = ai[c];
                if (v > gb || (v == gb && idx < gi)) { gb = v; gi = idx; }
            }
            for (int m = 16; m >= 1; m >>= 1) {
                const float ov = __shfl_xor(gb, m);
                const uint32_t oi = __shfl_xor(gi, m);
                if (ov > gb || (ov == gb && oi < gi)) { gb = ov; gi = oi; }
            }
            if (lane == 0u) reinterpret_cast<G_PTR(uint32_t)>(st->out_tok_va)[b] = gi;
        }
    }
}

} // namespace

extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_decode_mega_b4_f16(Hix2Lfm3DecodeMegaArgs a) {
    lfm3_decode_mega_batch_impl<4u>(a);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_decode_mega_batch_f16(Hix2Lfm3DecodeMegaArgs a) {
    lfm3_decode_mega_batch_impl<8u>(a);
}
