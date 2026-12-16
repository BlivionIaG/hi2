#include "hix2_abi.h"
#include "hix2_common.h"

static constexpr int kWave = 32;
static constexpr int kGlueThreads = 256;
static constexpr int kGlueWaves = kGlueThreads / kWave;
static constexpr int kMaxBlocks = 64;

#define as_v2h hix2_as_v2h
#define f2h_bits hix2_f2h_bits
#define h_bits2f hix2_h_bits2f
#define pack_h2_bits hix2_pack_h2_bits
#define wave_sum hix2_wave_sum_f32
#define block_sum_256 hix2_block_sum_256_f32

extern "C" __global__ __launch_bounds__(kGlueThreads)
void hix2_attn_res_f32(
    const float* __restrict__ block_states,
    const float* __restrict__ partial,
    const float* __restrict__ query,
    const float* __restrict__ norm_w,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    uint32_t m_tokens,
    uint32_t n_blocks,
    uint32_t num_queries,
    uint32_t hidden_size,
    float eps,
    uint32_t pad) {
    (void)pad;
    __shared__ float lds_red[5 * kGlueWaves];
    __shared__ float lds_inv_rms[kMaxBlocks];
    __shared__ float lds_w[4 * kMaxBlocks];

    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= m_tokens) {
        return;
    }

    G_CPTR(float) bs_g = reinterpret_cast<G_CPTR(float)>(reinterpret_cast<uint64_t>(block_states));
    G_CPTR(float) part_g = reinterpret_cast<G_CPTR(float)>(reinterpret_cast<uint64_t>(partial));
    G_CPTR(float) query_g = reinterpret_cast<G_CPTR(float)>(reinterpret_cast<uint64_t>(query));
    G_CPTR(float) nw_g = reinterpret_cast<G_CPTR(float)>(reinterpret_cast<uint64_t>(norm_w));
    G_PTR(float) out32_g = reinterpret_cast<G_PTR(float)>(reinterpret_cast<uint64_t>(out_f32));
    G_PTR(uint16_t) out16_g = reinterpret_cast<G_PTR(uint16_t)>(reinterpret_cast<uint64_t>(out_f16));

    if ((hidden_size & 3u) == 0u &&
        ((reinterpret_cast<uint64_t>(block_states) | reinterpret_cast<uint64_t>(partial) |
          reinterpret_cast<uint64_t>(query) | reinterpret_cast<uint64_t>(norm_w) |
          reinterpret_cast<uint64_t>(out_f32) | reinterpret_cast<uint64_t>(out_f16)) & 15ull) == 0ull) {
        hix2_compute_attn_res_256<kMaxBlocks>(
            bs_g + static_cast<uint64_t>(t) * n_blocks * hidden_size,
            static_cast<uint64_t>(hidden_size),
            n_blocks,
            part_g + static_cast<uint64_t>(t) * hidden_size,
            query_g,
            nw_g,
            (out_f32 != nullptr) ? (out32_g + static_cast<uint64_t>(t) * num_queries * hidden_size) : nullptr,
            static_cast<uint64_t>(hidden_size),
            (out_f16 != nullptr) ? (out16_g + static_cast<uint64_t>(t) * num_queries * hidden_size) : nullptr,
            num_queries,
            hidden_size,
            eps,
            lds_red,
            lds_inv_rms,
            lds_w);
        return;
    }

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t n_states = n_blocks + 1u;
    const float scaling = rsqrtf(static_cast<float>(hidden_size));

    for (uint32_t s = 0u; s < n_states; ++s) {
        G_CPTR(float) st_ptr = (s < n_blocks)
            ? (bs_g + (static_cast<uint64_t>(t) * n_blocks + s) * hidden_size)
            : (part_g + static_cast<uint64_t>(t) * hidden_size);

        float sq = 0.0f;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (uint32_t h = tid; h < hidden_size; h += kGlueThreads) {
            const float x = st_ptr[h];
            sq += x * x;
            d0 += x * query_g[0u * hidden_size + h];
            if (num_queries > 1u) d1 += x * query_g[1u * hidden_size + h];
            if (num_queries > 2u) d2 += x * query_g[2u * hidden_size + h];
            if (num_queries > 3u) d3 += x * query_g[3u * hidden_size + h];
        }
        const float mean_sq = block_sum_256(sq, lds_red) / static_cast<float>(hidden_size);
        const float inv_rms = rsqrtf(mean_sq + eps);
        const float s0 = block_sum_256(d0, lds_red) * inv_rms * scaling;
        const float s1 = (num_queries > 1u) ? (block_sum_256(d1, lds_red) * inv_rms * scaling) : 0.0f;
        const float s2 = (num_queries > 2u) ? (block_sum_256(d2, lds_red) * inv_rms * scaling) : 0.0f;
        const float s3 = (num_queries > 3u) ? (block_sum_256(d3, lds_red) * inv_rms * scaling) : 0.0f;
        if (tid == 0u) {
            lds_inv_rms[s] = inv_rms;
            lds_w[0u * kMaxBlocks + s] = s0;
            if (num_queries > 1u) lds_w[1u * kMaxBlocks + s] = s1;
            if (num_queries > 2u) lds_w[2u * kMaxBlocks + s] = s2;
            if (num_queries > 3u) lds_w[3u * kMaxBlocks + s] = s3;
        }
    }
    __syncthreads();

    if (tid == 0u) {
        for (uint32_t q = 0u; q < num_queries; ++q) {
            float mval = lds_w[q * kMaxBlocks + 0u];
            for (uint32_t s = 1u; s < n_states; ++s) {
                mval = fmaxf(mval, lds_w[q * kMaxBlocks + s]);
            }
            float denom = 0.0f;
            for (uint32_t s = 0u; s < n_states; ++s) {
                const float e = expf(lds_w[q * kMaxBlocks + s] - mval);
                lds_w[q * kMaxBlocks + s] = e;
                denom += e;
            }
            const float inv_denom = 1.0f / denom;
            for (uint32_t s = 0u; s < n_states; ++s) {
                lds_w[q * kMaxBlocks + s] *= inv_denom * lds_inv_rms[s];
            }
        }
    }
    __syncthreads();

    for (uint32_t q = 0u; q < num_queries; ++q) {
        float sq_out = 0.0f;
        const uint64_t out_off = (static_cast<uint64_t>(t) * num_queries + q) * hidden_size;
        for (uint32_t h = tid; h < hidden_size; h += kGlueThreads) {
            float acc = 0.0f;
            for (uint32_t s = 0u; s < n_states; ++s) {
                G_CPTR(float) st_ptr = (s < n_blocks)
                    ? (bs_g + (static_cast<uint64_t>(t) * n_blocks + s) * hidden_size)
                    : (part_g + static_cast<uint64_t>(t) * hidden_size);
                acc += lds_w[q * kMaxBlocks + s] * st_ptr[h];
            }
            if (out_f32 != nullptr) {
                out32_g[out_off + h] = acc;
            }
            sq_out += acc * acc;
        }
        if (norm_w != nullptr && out_f16 != nullptr) {
            const float inv_out = rsqrtf(block_sum_256(sq_out, lds_red) / static_cast<float>(hidden_size) + eps);
            for (uint32_t h = tid; h < hidden_size; h += kGlueThreads) {
                float acc = 0.0f;
                for (uint32_t s = 0u; s < n_states; ++s) {
                    G_CPTR(float) st_ptr = (s < n_blocks)
                        ? (bs_g + (static_cast<uint64_t>(t) * n_blocks + s) * hidden_size)
                        : (part_g + static_cast<uint64_t>(t) * hidden_size);
                    acc += lds_w[q * kMaxBlocks + s] * st_ptr[h];
                }
                const float y = nw_g[q * hidden_size + h] * (acc * inv_out);
                out16_g[out_off + h] = f2h_bits(y);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(kGlueThreads)
void hix2_msg_gate_down_f32(
    const float* __restrict__ hidden,
    const float* __restrict__ msg,
    const uint16_t* __restrict__ w_down,
    float* __restrict__ g_low,
    uint32_t m_tokens,
    uint32_t hidden_size,
    uint32_t gate_rank,
    float eps) {
    __shared__ float lds_red[kGlueWaves];
    __shared__ uint32_t lds_x[2304];

    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= m_tokens) {
        return;
    }
    G_CPTR(float) hidden_g = reinterpret_cast<G_CPTR(float)>(reinterpret_cast<uint64_t>(hidden));
    G_CPTR(float) msg_g = reinterpret_cast<G_CPTR(float)>(reinterpret_cast<uint64_t>(msg));
    G_PTR(float) g_low_g = reinterpret_cast<G_PTR(float)>(reinterpret_cast<uint64_t>(g_low));
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint64_t off = static_cast<uint64_t>(t) * hidden_size;

    float sq_h = 0.0f;
    float sq_m = 0.0f;
    for (uint32_t h = tid; h < hidden_size; h += kGlueThreads) {
        const float vh = hidden_g[off + h];
        const float vm = msg_g[off + h];
        sq_h += vh * vh;
        sq_m += vm * vm;
    }
    const float inv_h = rsqrtf(block_sum_256(sq_h, lds_red) / static_cast<float>(hidden_size) + eps);
    const float inv_m = rsqrtf(block_sum_256(sq_m, lds_red) / static_cast<float>(hidden_size) + eps);

    const uint32_t half_h = hidden_size / 2u;
    for (uint32_t p = tid; p < half_h; p += kGlueThreads) {
        const uint32_t c0 = p * 2u;
        lds_x[p] = pack_h2_bits(hidden_g[off + c0] * inv_h, hidden_g[off + c0 + 1u] * inv_h);
        lds_x[half_h + p] = pack_h2_bits(msg_g[off + c0] * inv_m, msg_g[off + c0 + 1u] * inv_m);
    }
    __syncthreads();

    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = tid >> 5;
    const uint32_t total_pairs = hidden_size; // (2 * hidden_size) / 2
    G_CPTR(uint32_t) w_u32 = reinterpret_cast<G_CPTR(uint32_t)>(reinterpret_cast<uint64_t>(w_down));
    for (uint32_t r = wave; r < gate_rank; r += kGlueWaves) {
        float acc = 0.0f;
        const uint64_t w_row = static_cast<uint64_t>(r) * total_pairs;
        for (uint32_t p = lane; p < total_pairs; p += kWave) {
            acc = __builtin_amdgcn_fdot2(as_v2h(lds_x[p]), as_v2h(w_u32[w_row + p]), acc, false);
        }
        acc = wave_sum(acc);
        if (lane == 0u) {
            g_low_g[static_cast<uint64_t>(t) * gate_rank + r] = acc;
        }
    }
}

extern "C" __global__ __launch_bounds__(kGlueThreads)
void hix2_msg_gate_mix_f32(
    const float* __restrict__ hidden,
    const float* __restrict__ msg,
    const float* __restrict__ g_low,
    const float* __restrict__ w_forget,
    const float* __restrict__ w_msg,
    float* __restrict__ out_f32,
    uint32_t m_tokens,
    uint32_t hidden_size,
    uint32_t gate_rank,
    uint32_t pad) {
    (void)pad;
    __shared__ float lds_g[128];
    const uint32_t t = static_cast<uint32_t>(blockIdx.y);
    if (t >= m_tokens) {
        return;
    }
    G_CPTR(float) hidden_g = reinterpret_cast<G_CPTR(float)>(reinterpret_cast<uint64_t>(hidden));
    G_CPTR(float) msg_g = reinterpret_cast<G_CPTR(float)>(reinterpret_cast<uint64_t>(msg));
    G_CPTR(float) g_low_g = reinterpret_cast<G_CPTR(float)>(reinterpret_cast<uint64_t>(g_low));
    G_CPTR(float) wf_g = reinterpret_cast<G_CPTR(float)>(reinterpret_cast<uint64_t>(w_forget));
    G_CPTR(float) wm_g = reinterpret_cast<G_CPTR(float)>(reinterpret_cast<uint64_t>(w_msg));
    G_PTR(float) out_g = reinterpret_cast<G_PTR(float)>(reinterpret_cast<uint64_t>(out_f32));

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    if (tid < gate_rank) {
        lds_g[tid] = g_low_g[static_cast<uint64_t>(t) * gate_rank + tid];
    }
    __syncthreads();

    const uint32_t h = static_cast<uint32_t>(blockIdx.x) * kGlueThreads + tid;
    if (h >= hidden_size) {
        return;
    }
    float df = 0.0f;
    float dm = 0.0f;
    const uint64_t w_off = static_cast<uint64_t>(h) * gate_rank;
    for (uint32_t r = 0u; r < gate_rank; ++r) {
        const float g = lds_g[r];
        df += wf_g[w_off + r] * g;
        dm += wm_g[w_off + r] * g;
    }
    const float fg = tanhf(df);
    const float mg = tanhf(dm);
    const uint64_t idx = static_cast<uint64_t>(t) * hidden_size + h;
    out_g[idx] = (1.0f - fg) * hidden_g[idx] + mg * msg_g[idx];
}

extern "C" __global__ __launch_bounds__(kGlueThreads)
void hix2_sconv_f32(
    const void* __restrict__ x_void,
    float* __restrict__ state,
    const float* __restrict__ weight,
    const float* __restrict__ dyn_w,
    float* __restrict__ out_f32,
    uint32_t m_tokens,
    uint32_t channels,
    uint32_t num_heads,
    uint32_t is_dynamic,
    uint32_t x_is_f16,
    uint32_t seq_pos) {
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * kGlueThreads + static_cast<uint32_t>(threadIdx.x);
    if (c >= channels) {
        return;
    }
    G_CPTR(float) x_f32 = reinterpret_cast<G_CPTR(float)>(reinterpret_cast<uint64_t>(x_void));
    G_CPTR(uint16_t) x_f16 = reinterpret_cast<G_CPTR(uint16_t)>(reinterpret_cast<uint64_t>(x_void));
    G_PTR(float) state_g = reinterpret_cast<G_PTR(float)>(reinterpret_cast<uint64_t>(state));
    G_CPTR(float) weight_g = reinterpret_cast<G_CPTR(float)>(reinterpret_cast<uint64_t>(weight));
    G_CPTR(float) dyn_g = reinterpret_cast<G_CPTR(float)>(reinterpret_cast<uint64_t>(dyn_w));
    G_PTR(float) out_g = reinterpret_cast<G_PTR(float)>(reinterpret_cast<uint64_t>(out_f32));

    float h1 = (seq_pos >= 1u) ? state_g[0u * channels + c] : 0.0f;
    float h2 = (seq_pos >= 2u) ? state_g[1u * channels + c] : 0.0f;
    float h3 = (seq_pos >= 3u) ? state_g[2u * channels + c] : 0.0f;

    const uint32_t head_dim = (num_heads > 0u) ? (channels / num_heads) : channels;
    const uint32_t head = (head_dim > 0u) ? (c / head_dim) : 0u;

    for (uint32_t t = 0u; t < m_tokens; ++t) {
        const uint64_t idx = static_cast<uint64_t>(t) * channels + c;
        const float x0 = x_is_f16 ? h_bits2f(x_f16[idx]) : x_f32[idx];
        const uint32_t pos = seq_pos + t;
        const float tap0 = x0;
        const float tap1 = (pos >= 1u) ? h1 : 0.0f;
        const float tap2 = (pos >= 2u) ? h2 : 0.0f;
        const float tap3 = (pos >= 3u) ? h3 : 0.0f;

        float conv_val = 0.0f;
        if (is_dynamic == 0u) {
            const float w0 = weight_g[static_cast<uint64_t>(c) * 4u + 3u];
            const float w1 = weight_g[static_cast<uint64_t>(c) * 4u + 2u];
            const float w2 = weight_g[static_cast<uint64_t>(c) * 4u + 1u];
            const float w3 = weight_g[static_cast<uint64_t>(c) * 4u + 0u];
            conv_val = (tap0 * w0 + tap1 * w1 + tap2 * w2 + tap3 * w3 + tap0) * rsqrtf(5.0f);
        } else {
            const uint64_t d_off = (static_cast<uint64_t>(t) * num_heads + head) * 4u;
            const float w0 = weight_g[0u * channels + c] + dyn_g[d_off + 0u];
            const float w1 = weight_g[1u * channels + c] + dyn_g[d_off + 1u];
            const float w2 = weight_g[2u * channels + c] + dyn_g[d_off + 2u];
            const float w3 = weight_g[3u * channels + c] + dyn_g[d_off + 3u];
            conv_val = (tap0 * w0 + tap1 * w1 + tap2 * w2 + tap3 * w3 + tap0) * (1.0f / 3.0f);
        }
        out_g[idx] = conv_val;
        h3 = h2;
        h2 = h1;
        h1 = x0;
    }
    state_g[0u * channels + c] = h1;
    state_g[1u * channels + c] = h2;
    state_g[2u * channels + c] = h3;
}
