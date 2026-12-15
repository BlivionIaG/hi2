#include "hix2_abi.h"
#include "hix2_common.h"

static constexpr int kWave = 32;
static constexpr int kRouterThreads = 128;
static constexpr int kRouterWaves = kRouterThreads / kWave;
static constexpr int kSwiGluThreads = 256;

#define f2h_bits hix2_f2h_bits
#define h_bits2f hix2_h_bits2f
#define wave_sum hix2_wave_sum_f32

extern "C" __global__ __launch_bounds__(kRouterThreads)
void hix2_moe_router_topk8_f32(
    const uint16_t* __restrict__ x,
    const float* __restrict__ w_router,
    const float* __restrict__ bias,
    uint32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    uint32_t m_tokens,
    uint32_t hidden_size,
    uint32_t num_experts,
    uint32_t top_k,
    float route_scale,
    uint32_t pad) {
    (void)pad;
    __shared__ float lds_scores[256];
    __shared__ uint8_t lds_used[256];

    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= m_tokens) {
        return;
    }
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & (kWave - 1u);
    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(reinterpret_cast<uint64_t>(x)) + static_cast<uint64_t>(t) * hidden_size;

    for (uint32_t e = wave; e < num_experts; e += kRouterWaves) {
        G_CPTR(float) w_row = reinterpret_cast<G_CPTR(float)>(reinterpret_cast<uint64_t>(w_router)) + static_cast<uint64_t>(e) * hidden_size;
        float dot = 0.0f;
        for (uint32_t h = lane * 4u; h < hidden_size; h += kWave * 4u) {
            const float4 w4 = *reinterpret_cast<G_CPTR(float4)>(w_row + h);
            dot += h_bits2f(x_row[h + 0u]) * w4.x;
            dot += h_bits2f(x_row[h + 1u]) * w4.y;
            dot += h_bits2f(x_row[h + 2u]) * w4.z;
            dot += h_bits2f(x_row[h + 3u]) * w4.w;
        }
        dot = wave_sum(dot);
        if (lane == 0u) {
            lds_scores[e] = 1.0f / (1.0f + expf(-dot));
        }
    }
    __syncthreads();

    if (tid == 0u) {
        G_CPTR(float) bias_g = reinterpret_cast<G_CPTR(float)>(reinterpret_cast<uint64_t>(bias));
        G_PTR(uint32_t) out_ids_g = reinterpret_cast<G_PTR(uint32_t)>(reinterpret_cast<uint64_t>(out_ids));
        G_PTR(float) out_wts_g = reinterpret_cast<G_PTR(float)>(reinterpret_cast<uint64_t>(out_weights));
        for (uint32_t e = 0u; e < num_experts; ++e) {
            lds_used[e] = 0u;
        }
        const uint64_t out_off = static_cast<uint64_t>(t) * top_k;
        float sum_w = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            float best_val = -1.0e30f;
            uint32_t best_e = 0u;
            for (uint32_t e = 0u; e < num_experts; ++e) {
                if (lds_used[e] != 0u) {
                    continue;
                }
                const float v = lds_scores[e] + bias_g[e];
                if (v > best_val) {
                    best_val = v;
                    best_e = e;
                }
            }
            lds_used[best_e] = 1u;
            const float s_best = lds_scores[best_e];
            out_ids_g[out_off + k] = best_e;
            out_wts_g[out_off + k] = s_best;
            sum_w += s_best;
        }
        const float inv_sum = route_scale / (sum_w + 1.0e-20f);
        for (uint32_t k = 0u; k < top_k; ++k) {
            out_wts_g[out_off + k] *= inv_sum;
        }
    }
}

extern "C" __global__ __launch_bounds__(kSwiGluThreads)
void hix2_softcapped_swiglu_f16(
    const uint16_t* __restrict__ gate_up,
    uint16_t* __restrict__ out,
    uint32_t n_rows,
    uint32_t inter_size,
    float gate_cap,
    float up_cap) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * kSwiGluThreads + static_cast<uint64_t>(threadIdx.x);
    const uint64_t total = static_cast<uint64_t>(n_rows) * inter_size;
    if (idx >= total) {
        return;
    }
    const uint64_t row = idx / inter_size;
    const uint64_t col = idx - row * inter_size;
    G_CPTR(uint16_t) gu_g = reinterpret_cast<G_CPTR(uint16_t)>(reinterpret_cast<uint64_t>(gate_up));
    G_PTR(uint16_t) out_g = reinterpret_cast<G_PTR(uint16_t)>(reinterpret_cast<uint64_t>(out));
    const float g = h_bits2f(gu_g[row * (2u * inter_size) + col]);
    const float u = h_bits2f(gu_g[row * (2u * inter_size) + inter_size + col]);
    const float y = (tanhf(g / gate_cap) * gate_cap) * (1.0f / (1.0f + expf(-g))) * (tanhf(u / up_cap) * up_cap);
    out_g[idx] = f2h_bits(y);
}
