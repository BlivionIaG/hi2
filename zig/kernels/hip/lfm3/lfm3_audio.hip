// LFM3 audio encoder kernels: mel front end, conv2d downsampler pieces, sliding-window attention (head_dim 96).
#include "hix2_abi.h"
#include "hix2_common.h"

// One block per frame: windowed DFT power (fp32, table in global memory), slaney mel, log10, (x+4)/4.
// grid=(n_frames), block=(256).
extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_mel_f16(Hix2Lfm3MelArgs a) {
    __shared__ float frame[512];
    __shared__ float pw[256];
    G_CPTR(float) __restrict__ pcm = reinterpret_cast<G_CPTR(float)>(a.pcm_va) + static_cast<uint64_t>(blockIdx.x) * a.hop;
    G_CPTR(float) __restrict__ dft = reinterpret_cast<G_CPTR(float)>(a.dft_va);
    G_CPTR(float) __restrict__ fb = reinterpret_cast<G_CPTR(float)>(a.fb_va);
    G_PTR(uint16_t) __restrict__ out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    const uint32_t tid = threadIdx.x, win = a.win, nb = a.n_bins, nm = a.n_mels;
    for (uint32_t i = tid; i < win; i += 256u) frame[i] = pcm[i];
    __syncthreads();
    // thread handles outputs b = tid and b = tid + 256 of the 2*nb cos|sin columns
    float re0 = 0.0f, re1 = 0.0f;
    const uint32_t c0 = tid, c1 = tid + 256u, ncol = 2u * nb;
    for (uint32_t i = 0; i < win; ++i) {
        const float x = frame[i];
        if (c0 < ncol) re0 += x * dft[static_cast<uint64_t>(i) * ncol + c0];
        if (c1 < ncol) re1 += x * dft[static_cast<uint64_t>(i) * ncol + c1];
    }
    // power of bin b = cos_col^2 + sin_col^2: cos columns are [0, nb), sin columns [nb, 2nb)
    __shared__ float colv[512];
    colv[c0] = re0;
    colv[c1] = re1;
    __syncthreads();
    for (uint32_t b = tid; b < nb; b += 256u) {
        const float cr = colv[b], ci = colv[nb + b];
        pw[b] = cr * cr + ci * ci;
    }
    __syncthreads();
    for (uint32_t m = tid; m < nm; m += 256u) {
        float acc = 0.0f;
        G_CPTR(float) row = fb + static_cast<uint64_t>(m) * nb;
        for (uint32_t b = 0; b < nb; ++b) acc += row[b] * pw[b];
        const float v = (log10f(fmaxf(acc, 1e-12f)) + 4.0f) * 0.25f;
        out[static_cast<uint64_t>(blockIdx.x) * nm + m] = hix2_f2h_bits(v);
    }
}

// grid=(out_h*out_w), block=(channels<=256)
extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_ds_in_f16(Hix2Lfm3DsInArgs a) {
    G_CPTR(uint16_t) __restrict__ in = reinterpret_cast<G_CPTR(uint16_t)>(a.in_va);
    G_CPTR(uint16_t) __restrict__ w = reinterpret_cast<G_CPTR(uint16_t)>(a.w_va);
    G_CPTR(uint16_t) __restrict__ bias = reinterpret_cast<G_CPTR(uint16_t)>(a.b_va);
    G_PTR(uint16_t) __restrict__ out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    const uint32_t c = threadIdx.x, pix = blockIdx.x;
    if (c >= a.channels) return;
    const uint32_t oh = pix / a.out_w, ow = pix - oh * a.out_w;
    float acc = hix2_h_bits2f(bias[c]);
#pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
#pragma unroll
        for (int kw = 0; kw < 3; ++kw) {
            const int ih = static_cast<int>(oh) * 2 - 1 + kh, iw = static_cast<int>(ow) * 2 - 1 + kw;
            if (ih < 0 || iw < 0 || ih >= static_cast<int>(a.in_h) || iw >= static_cast<int>(a.in_w)) continue;
            acc += hix2_h_bits2f(w[c * 9u + kh * 3 + kw]) * hix2_h_bits2f(in[static_cast<uint64_t>(iw) * a.in_h + ih]);
        }
    }
    acc = hix2_round_f16_f(acc);
    out[static_cast<uint64_t>(pix) * a.channels + c] = hix2_f2h_bits(acc / (1.0f + expf(-acc)));
}

// grid=(out_h*out_w), block=(channels<=256)
extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_ds_dw_f16(Hix2Lfm3DsDwArgs a) {
    G_CPTR(uint16_t) __restrict__ in = reinterpret_cast<G_CPTR(uint16_t)>(a.in_va);
    G_CPTR(uint16_t) __restrict__ w = reinterpret_cast<G_CPTR(uint16_t)>(a.w_va);
    G_CPTR(uint16_t) __restrict__ bias = reinterpret_cast<G_CPTR(uint16_t)>(a.b_va);
    G_PTR(uint16_t) __restrict__ out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    const uint32_t c = threadIdx.x, pix = blockIdx.x;
    if (c >= a.channels) return;
    const uint32_t oh = pix / a.out_w, ow = pix - oh * a.out_w;
    float acc = hix2_h_bits2f(bias[c]);
#pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
#pragma unroll
        for (int kw = 0; kw < 3; ++kw) {
            const int ih = static_cast<int>(oh) * 2 - 1 + kh, iw = static_cast<int>(ow) * 2 - 1 + kw;
            if (ih < 0 || iw < 0 || ih >= static_cast<int>(a.in_h) || iw >= static_cast<int>(a.in_w)) continue;
            acc += hix2_h_bits2f(w[c * 9u + kh * 3 + kw]) * hix2_h_bits2f(in[(static_cast<uint64_t>(ih) * a.in_w + iw) * a.channels + c]);
        }
    }
    out[static_cast<uint64_t>(pix) * a.channels + c] = hix2_f2h_bits(acc);
}

// out[t][c*h + m] = in[(m*w + t)*C + c];  grid=(ceil(w*C*h/256)), block=256
extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_ds_flatten_f16(Hix2Lfm3DsFlattenArgs a) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256u + threadIdx.x;
    const uint64_t row = static_cast<uint64_t>(a.channels) * a.h;
    if (i >= row * a.w) return;
    const uint32_t t = static_cast<uint32_t>(i / row), r = static_cast<uint32_t>(i - static_cast<uint64_t>(t) * row);
    const uint32_t c = r / a.h, m = r - c * a.h;
    reinterpret_cast<G_PTR(uint16_t)>(a.out_va)[i] = reinterpret_cast<G_CPTR(uint16_t)>(a.in_va)[(static_cast<uint64_t>(m) * a.w + t) * a.channels + c];
}

// grid=(tokens, n_q+n_kv), block=32. head_dim 32/64/96 (hd/32 values per lane), rotate_half pairs (i, i+hd/2).
namespace {

template <uint32_t Per>
__device__ __forceinline__ void lfm3_aqk_prep_run(
    G_PTR(uint16_t) p, G_CPTR(uint16_t) w, uint32_t lane, uint32_t tok, float eps, float rope_theta) {
    constexpr uint32_t hd = Per * 32u;
    const float inv_hd = 1.0f / static_cast<float>(hd);
    const float tok_f = static_cast<float>(tok);
    const float neg_log2_theta = -log2f(rope_theta);
    const float scale = 2.0f * inv_hd;

    auto rot_freq = [&](uint32_t fi, float nv, float other) -> uint16_t {
        const float ang = tok_f * exp2f(neg_log2_theta * (static_cast<float>(fi) * scale));
        float sn, cs;
        sincosf(ang, &sn, &cs);
        return hix2_f2h_bits(nv * cs + other * sn);
    };

    if constexpr (Per == 1u) {
        const float x0 = hix2_h_bits2f(p[lane]);
        const float inv = rsqrtf(hix2_wave_sum_f32(x0 * x0) * inv_hd + eps);
        const float nv0 = hix2_round_f16_f(hix2_round_f16_f(x0 * inv) * hix2_h_bits2f(w[lane]));
        const float peer = hix2_shfl_xor_f32<16>(nv0);
        const float other = (lane < 16u) ? -peer : peer;
        p[lane] = rot_freq(lane & 15u, nv0, other);
    } else if constexpr (Per == 2u) {
        const float x0 = hix2_h_bits2f(p[lane]);
        const float x1 = hix2_h_bits2f(p[lane + 32u]);
        const float inv = rsqrtf(hix2_wave_sum_f32(x0 * x0 + x1 * x1) * inv_hd + eps);
        const float nv0 = hix2_round_f16_f(hix2_round_f16_f(x0 * inv) * hix2_h_bits2f(w[lane]));
        const float nv1 = hix2_round_f16_f(hix2_round_f16_f(x1 * inv) * hix2_h_bits2f(w[lane + 32u]));
        const float ang = tok_f * exp2f(neg_log2_theta * (static_cast<float>(lane) * scale));
        float sn, cs;
        sincosf(ang, &sn, &cs);
        p[lane] = hix2_f2h_bits(nv0 * cs - nv1 * sn);
        p[lane + 32u] = hix2_f2h_bits(nv1 * cs + nv0 * sn);
    } else {
        const float x0 = hix2_h_bits2f(p[lane]);
        const float x1 = hix2_h_bits2f(p[lane + 32u]);
        const float x2 = hix2_h_bits2f(p[lane + 64u]);
        const float inv = rsqrtf(hix2_wave_sum_f32(x0 * x0 + x1 * x1 + x2 * x2) * inv_hd + eps);
        const float nv0 = hix2_round_f16_f(hix2_round_f16_f(x0 * inv) * hix2_h_bits2f(w[lane]));
        const float nv1 = hix2_round_f16_f(hix2_round_f16_f(x1 * inv) * hix2_h_bits2f(w[lane + 32u]));
        const float nv2 = hix2_round_f16_f(hix2_round_f16_f(x2 * inv) * hix2_h_bits2f(w[lane + 64u]));
        const float s0 = hix2_shfl_xor_f32<16>(nv0);
        const float s1 = hix2_shfl_xor_f32<16>(nv1);
        const float s2 = hix2_shfl_xor_f32<16>(nv2);
        const uint16_t r0 = rot_freq(lane, nv0, (lane < 16u) ? -s1 : -s2);
        const uint16_t r1 = rot_freq((lane < 16u) ? (lane + 32u) : (lane - 16u), nv1, (lane < 16u) ? -s2 : s0);
        const uint16_t r2 = rot_freq(lane + 16u, nv2, (lane < 16u) ? s0 : s1);
        p[lane] = r0;
        p[lane + 32u] = r1;
        p[lane + 64u] = r2;
    }
}

} // namespace

extern "C" __global__ __launch_bounds__(32)
void hix2_lfm3_aqk_prep_f16(Hix2Lfm3AQkPrepArgs a) {
    const uint32_t tok = blockIdx.x, hh = blockIdx.y, lane = threadIdx.x;
    const bool is_q = hh < a.n_q;
    const uint32_t nh = is_q ? a.n_q : a.n_kv, h = is_q ? hh : hh - a.n_q;
    const uint32_t per = a.head_dim / 32u;
    G_PTR(uint16_t) p = reinterpret_cast<G_PTR(uint16_t)>(is_q ? a.q_va : a.k_va) + (static_cast<uint64_t>(tok) * nh + h) * a.head_dim;
    G_CPTR(uint16_t) w = reinterpret_cast<G_CPTR(uint16_t)>(is_q ? a.q_norm_w_va : a.k_norm_w_va);
    if (per == 1u) lfm3_aqk_prep_run<1u>(p, w, lane, tok, a.eps, a.rope_theta);
    else if (per == 2u) lfm3_aqk_prep_run<2u>(p, w, lane, tok, a.eps, a.rope_theta);
    else if (per == 3u) lfm3_aqk_prep_run<3u>(p, w, lane, tok, a.eps, a.rope_theta);
}

// One wave per (token, q head): lane l scores key (t - window + 1 + l) (causal) or key l (full). grid=(tokens, n_q), block=32.
extern "C" __global__ __launch_bounds__(32)
void hix2_lfm3_aattn_f16(Hix2Lfm3AAttnArgs a) {
    G_CPTR(uint16_t) __restrict__ q = reinterpret_cast<G_CPTR(uint16_t)>(a.q_va);
    G_CPTR(uint16_t) __restrict__ k = reinterpret_cast<G_CPTR(uint16_t)>(a.k_va);
    G_CPTR(uint16_t) __restrict__ v = reinterpret_cast<G_CPTR(uint16_t)>(a.v_va);
    G_PTR(uint16_t) __restrict__ out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    const uint32_t t = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    const uint32_t hd = a.head_dim, per = hd / 32u;
    const uint32_t kvh = h / (a.n_q / a.n_kv);
    const bool causal = a.causal != 0u;
    const int base = causal ? static_cast<int>(t) - static_cast<int>(a.window) + 1 : 0;
    const uint32_t span = causal ? a.window : a.tokens;
    const int kpos = base + static_cast<int>(lane);
    const bool valid = lane < span && kpos >= 0 && kpos < static_cast<int>(a.tokens);
    float s = -INFINITY;
    if (valid) {
        G_CPTR(uint16_t) qp = q + (static_cast<uint64_t>(t) * a.n_q + h) * hd;
        G_CPTR(uint16_t) kp = k + (static_cast<uint64_t>(kpos) * a.n_kv + kvh) * hd;
        float acc = 0.0f;
        if ((hd & 1u) == 0u) {
            G_CPTR(uint32_t) q2 = reinterpret_cast<G_CPTR(uint32_t)>(qp);
            G_CPTR(uint32_t) k2 = reinterpret_cast<G_CPTR(uint32_t)>(kp);
            for (uint32_t d = 0; d < (hd >> 1); ++d) acc = hix2_dot2_u32(q2[d], k2[d], acc);
        } else {
            for (uint32_t d = 0; d < hd; ++d) acc += hix2_h_bits2f(qp[d]) * hix2_h_bits2f(kp[d]);
        }
        s = acc * rsqrtf(static_cast<float>(hd));
    }
    const float mx = hix2_wave_max_f32(s);
    float p = valid ? hw_exp2_f32((s - mx) * HIX2_LOG2E) : 0.0f;
    const float sum = hix2_wave_sum_f32(p);
    p = hix2_round_f16_f(p / sum);
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;
    for (uint32_t j = 0; j < 32u; ++j) {
        const float pj = __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(p), j));
        const int kj = base + static_cast<int>(j);
        if (kj < 0 || kj >= static_cast<int>(a.tokens) || j >= span) continue;
        G_CPTR(uint16_t) vp = v + (static_cast<uint64_t>(kj) * a.n_kv + kvh) * hd;
        o0 += pj * hix2_h_bits2f(vp[lane]);
        if (per > 1u) o1 += pj * hix2_h_bits2f(vp[lane + 32u]);
        if (per > 2u) o2 += pj * hix2_h_bits2f(vp[lane + 64u]);
    }
    float g = 1.0f;
    if (a.gate_va != 0) {
        const float gl = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(a.gate_va)[static_cast<uint64_t>(t) * a.n_q + h]);
        g = hix2_round_f16_f(1.0f / (1.0f + hw_exp2_f32(-gl * HIX2_LOG2E)));
    }
    G_PTR(uint16_t) op = out + (static_cast<uint64_t>(t) * a.n_q + h) * hd;
    op[lane] = hix2_f2h_bits(o0 * g);
    if (per > 1u) op[lane + 32u] = hix2_f2h_bits(o1 * g);
    if (per > 2u) op[lane + 64u] = hix2_f2h_bits(o2 * g);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_repeat_rows_f16(Hix2Lfm3RepeatRowsArgs a) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256u + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(a.rows) * a.rep * a.cols;
    if (i >= total) return;
    const uint64_t row = i / a.cols, c = i - row * a.cols;
    reinterpret_cast<G_PTR(uint16_t)>(a.out_va)[i] = reinterpret_cast<G_CPTR(uint16_t)>(a.in_va)[(row / a.rep) * a.cols + c];
}

// grid=(12), block=256.
extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_depth_z_f16(Hix2Lfm3DepthZArgs a) {
    const uint32_t k = blockIdx.x;
    const int32_t code = reinterpret_cast<G_CPTR(int32_t)>(a.codes_va)[k];
    G_CPTR(uint16_t) src = code < 0 ? reinterpret_cast<G_CPTR(uint16_t)>(a.mask_va)
                                    : reinterpret_cast<G_CPTR(uint16_t)>(a.emb_va[k]) + static_cast<uint64_t>(code) * a.width;
    G_CPTR(uint16_t) s = reinterpret_cast<G_CPTR(uint16_t)>(a.s_va) + static_cast<uint64_t>(k) * a.width;
    G_PTR(uint16_t) o = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) + static_cast<uint64_t>(k) * a.width;
    for (uint32_t i = threadIdx.x; i < a.width; i += 256u) o[i] = hix2_f2h_bits(hix2_h_bits2f(s[i]) + hix2_h_bits2f(src[i]));
}

// grid=(ceil(hidden/256)), block=256.
extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_codebook_sum_f16(Hix2Lfm3CodebookSumArgs a) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= a.hidden) return;
    G_CPTR(int32_t) codes = reinterpret_cast<G_CPTR(int32_t)>(a.codes_va);
    G_CPTR(uint16_t) tab = reinterpret_cast<G_CPTR(uint16_t)>(a.table_va);
    float acc = 0.0f;
    for (uint32_t k = 0; k < a.n; ++k) acc += hix2_h_bits2f(tab[(static_cast<uint64_t>(codes[k]) + static_cast<uint64_t>(a.vocab) * k) * a.hidden + i]);
    reinterpret_cast<G_PTR(uint16_t)>(a.out_va)[i] = hix2_f2h_bits(acc);
}
