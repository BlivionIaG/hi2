#include "hix2_abi.h"
#include "hix2_common.h"

static constexpr int kWave = 32;
static constexpr int kKvPrepThreads = 128;

#define as_v2h hix2_as_v2h
#define f2h_bits hix2_f2h_bits
#define h_bits2f hix2_h_bits2f
#define round_f16_f hix2_round_f16_f
#define pack_h2_bits hix2_pack_h2_bits
#define wave_sum hix2_wave_sum_f32

extern "C" __global__ __launch_bounds__(kKvPrepThreads)
void hix2_kv_prep_f16(
    const uint16_t* __restrict__ k_raw,
    const uint16_t* __restrict__ v_raw,
    float* __restrict__ k_state,
    float* __restrict__ v_state,
    const float* __restrict__ k_w,
    const float* __restrict__ v_w,
    const float* __restrict__ dyn_k,
    const float* __restrict__ dyn_v,
    uint16_t* __restrict__ kv_cache,
    uint32_t m_tokens,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t is_dynamic,
    uint32_t seq_pos,
    float qk_clip,
    float rms_eps,
    uint32_t pad) {
    (void)pad;
    __shared__ float lds_sq[4];

    const uint32_t kv_h = static_cast<uint32_t>(blockIdx.x);
    const uint32_t d = static_cast<uint32_t>(threadIdx.x);
    if (kv_h >= num_kv_heads || d >= head_dim) {
        return;
    }
    const uint32_t wave = d >> 5;
    const uint32_t lane = d & (kWave - 1u);
    const uint32_t channels = num_kv_heads * head_dim;
    const uint32_t ch = kv_h * head_dim + d;

    for (uint32_t side = 0u; side < 2u; ++side) {
        G_CPTR(uint16_t) __restrict__ raw_ptr = reinterpret_cast<G_CPTR(uint16_t)>(reinterpret_cast<uint64_t>((side == 0u) ? k_raw : v_raw));
        G_PTR(float) __restrict__ st_ptr = reinterpret_cast<G_PTR(float)>(reinterpret_cast<uint64_t>((side == 0u) ? k_state : v_state));
        G_CPTR(float) __restrict__ w_ptr = reinterpret_cast<G_CPTR(float)>(reinterpret_cast<uint64_t>((side == 0u) ? k_w : v_w));
        G_CPTR(float) __restrict__ dyn_ptr = reinterpret_cast<G_CPTR(float)>(reinterpret_cast<uint64_t>((side == 0u) ? dyn_k : dyn_v));
        G_PTR(uint16_t) __restrict__ kv_out = reinterpret_cast<G_PTR(uint16_t)>(reinterpret_cast<uint64_t>(kv_cache));

        float h1 = (seq_pos >= 1u) ? st_ptr[0u * channels + ch] : 0.0f;
        float h2 = (seq_pos >= 2u) ? st_ptr[1u * channels + ch] : 0.0f;
        float h3 = (seq_pos >= 3u) ? st_ptr[2u * channels + ch] : 0.0f;

        for (uint32_t t = 0u; t < m_tokens; ++t) {
            const uint32_t pos = seq_pos + t;
            const float x0 = h_bits2f(raw_ptr[static_cast<uint64_t>(t) * channels + ch]);
            const float t1 = (pos >= 1u) ? h1 : 0.0f;
            const float t2 = (pos >= 2u) ? h2 : 0.0f;
            const float t3 = (pos >= 3u) ? h3 : 0.0f;

            float val;
            if (is_dynamic == 0u) {
                val = (x0 * w_ptr[ch * 4u + 3u] + t1 * w_ptr[ch * 4u + 2u] +
                       t2 * w_ptr[ch * 4u + 1u] + t3 * w_ptr[ch * 4u + 0u] + x0) * rsqrtf(5.0f);
            } else {
                const uint64_t d_off = (static_cast<uint64_t>(t) * num_kv_heads + kv_h) * 4u;
                val = (x0 * (w_ptr[0u * channels + ch] + dyn_ptr[d_off + 0u]) +
                       t1 * (w_ptr[1u * channels + ch] + dyn_ptr[d_off + 1u]) +
                       t2 * (w_ptr[2u * channels + ch] + dyn_ptr[d_off + 2u]) +
                       t3 * (w_ptr[3u * channels + ch] + dyn_ptr[d_off + 3u]) + x0) * (1.0f / 3.0f);
            }
            h3 = h2; h2 = h1; h1 = x0;

            const float wsum = wave_sum(val * val);
            __syncthreads();
            if (lane == 0u) {
                lds_sq[wave] = wsum;
            }
            __syncthreads();
            const float tot_sq = lds_sq[0] + lds_sq[1] + lds_sq[2] + lds_sq[3];
            const float mul = (side == 0u)
                ? fminf(1.0f, qk_clip / (sqrtf(tot_sq) + 1.0e-6f))
                : rsqrtf(tot_sq / static_cast<float>(head_dim) + rms_eps);
            const uint64_t cache_base = (static_cast<uint64_t>(pos) * num_kv_heads + kv_h) * (2u * head_dim);
            kv_out[cache_base + side * head_dim + d] = f2h_bits(val * mul);
        }

        st_ptr[0u * channels + ch] = h1;
        st_ptr[1u * channels + ch] = h2;
        st_ptr[2u * channels + ch] = h3;
    }
}

extern "C" __global__ __launch_bounds__(kWave)
void hix2_rel_attn_decode_f16(
    const uint16_t* __restrict__ q_raw,
    const float* __restrict__ q_scale,
    const uint16_t* __restrict__ rel_raw,
    const float* __restrict__ rel_scale,
    const uint16_t* __restrict__ rel_proj_t,
    const float* __restrict__ sinks,
    const uint16_t* __restrict__ gate_raw,
    const uint16_t* __restrict__ kv_cache,
    uint16_t* __restrict__ out,
    uint32_t m_tokens,
    uint32_t seq_pos,
    uint32_t num_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t d_rel,
    uint32_t rel_extent,
    uint32_t window,
    float qk_clip,
    float rel_clip,
    float log_alpha,
    float log_n_floor) {
    __shared__ uint32_t rel_lds[8];

    const uint32_t q_h = static_cast<uint32_t>(blockIdx.x);
    const uint32_t t = static_cast<uint32_t>(blockIdx.y);
    if (q_h >= num_heads || t >= m_tokens) {
        return;
    }
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    const uint32_t pos = seq_pos + t;
    const uint32_t groups = num_heads / num_kv_heads;
    const uint32_t kv_h = q_h / groups;
    const float tau = (window == 0u)
        ? (1.0f + log_alpha * logf(fmaxf(static_cast<float>(pos + 1u) / log_n_floor, 1.0f)))
        : 1.0f;

    // 1. Q ScaledL2Clip (+ LogScale if full)
    G_CPTR(uint16_t) q_raw_g = reinterpret_cast<G_CPTR(uint16_t)>(reinterpret_cast<uint64_t>(q_raw));
    G_CPTR(float) q_scale_g = reinterpret_cast<G_CPTR(float)>(reinterpret_cast<uint64_t>(q_scale));
    G_CPTR(uint16_t) rel_raw_g = reinterpret_cast<G_CPTR(uint16_t)>(reinterpret_cast<uint64_t>(rel_raw));
    G_CPTR(float) rel_scale_g = reinterpret_cast<G_CPTR(float)>(reinterpret_cast<uint64_t>(rel_scale));
    G_CPTR(float) sinks_g = reinterpret_cast<G_CPTR(float)>(reinterpret_cast<uint64_t>(sinks));
    G_CPTR(uint16_t) gate_raw_g = reinterpret_cast<G_CPTR(uint16_t)>(reinterpret_cast<uint64_t>(gate_raw));
    G_CPTR(uint16_t) kv_cache_g = reinterpret_cast<G_CPTR(uint16_t)>(reinterpret_cast<uint64_t>(kv_cache));
    G_PTR(uint16_t) out_g = reinterpret_cast<G_PTR(uint16_t)>(reinterpret_cast<uint64_t>(out));

    const uint64_t q_off = (static_cast<uint64_t>(t) * num_heads + q_h) * head_dim + lane * 4u;
    const uint64_t qs_off = static_cast<uint64_t>(q_h) * head_dim + lane * 4u;
    float qf[4];
    float q_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        qf[i] = h_bits2f(q_raw_g[q_off + i]) * q_scale_g[qs_off + i];
        q_sq += qf[i] * qf[i];
    }
    const float q_clip_mul = fminf(1.0f, qk_clip / (sqrtf(wave_sum(q_sq)) + 1.0e-6f));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float y = round_f16_f(qf[i] * q_clip_mul);
        if (window == 0u) {
            y = round_f16_f(y * tau);
        }
        qf[i] = y;
    }
    const uint32_t q_p0 = pack_h2_bits(qf[0], qf[1]);
    const uint32_t q_p1 = pack_h2_bits(qf[2], qf[3]);

    // 2. Rel features ScaledL2Clip (+ LogScale if full) -> rel_lds[0..7]
    const uint64_t r_off = (static_cast<uint64_t>(t) * num_heads + q_h) * d_rel;
    const uint64_t rs_off = static_cast<uint64_t>(q_h) * d_rel;
    const float rv = (lane < d_rel) ? (h_bits2f(rel_raw_g[r_off + lane]) * rel_scale_g[rs_off + lane]) : 0.0f;
    const float r_clip_mul = fminf(1.0f, rel_clip / (sqrtf(wave_sum(rv * rv)) + 1.0e-6f));
    float rv_norm = (lane < d_rel) ? round_f16_f(rv * r_clip_mul) : 0.0f;
    if (window == 0u && lane < d_rel) {
        rv_norm = round_f16_f(rv_norm * tau);
    }
    const float rv_hi = __shfl_xor(rv_norm, 1, kWave);
    if ((lane & 1u) == 0u && (lane >> 1) < 8u) {
        rel_lds[lane >> 1] = pack_h2_bits(rv_norm, rv_hi);
    }
    __syncthreads();

    // 3. Online softmax over fixed KV range (sink initialized as m=sink, l=1, o=0)
    const uint32_t lo = (window > 0u && pos >= window) ? (pos - window + 1u) : 0u;
    const uint32_t kv_row_stride = num_kv_heads * 2u * head_dim;
    const float attn_scale = rsqrtf(static_cast<float>(head_dim));
    G_CPTR(uint32_t) rel_proj_u32 = reinterpret_cast<G_CPTR(uint32_t)>(reinterpret_cast<uint64_t>(rel_proj_t));

    float m_max = sinks_g[static_cast<uint64_t>(t) * num_heads + q_h];
    float l_sum = 1.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (uint32_t p = lo; p <= pos; ++p) {
        const uint64_t kv_base = static_cast<uint64_t>(p) * kv_row_stride + static_cast<uint64_t>(kv_h) * 2u * head_dim;
        G_CPTR(uint32_t) k_u32 = reinterpret_cast<G_CPTR(uint32_t)>(kv_cache_g + kv_base);
        G_CPTR(uint32_t) v_u32 = reinterpret_cast<G_CPTR(uint32_t)>(kv_cache_g + kv_base + head_dim);

        const uint32_t kp0 = k_u32[lane * 2u + 0u];
        const uint32_t kp1 = k_u32[lane * 2u + 1u];
        float dot_qk = 0.0f;
        dot_qk = __builtin_amdgcn_fdot2(as_v2h(q_p0), as_v2h(kp0), dot_qk, false);
        dot_qk = __builtin_amdgcn_fdot2(as_v2h(q_p1), as_v2h(kp1), dot_qk, false);
        float score = wave_sum(dot_qk) * attn_scale;

        const uint32_t dist = pos - p;
        if (dist < rel_extent) {
            float rb_part = 0.0f;
            if (lane < (d_rel / 2u)) {
                const uint32_t r_w = rel_lds[lane];
                const uint32_t p_w = rel_proj_u32[static_cast<uint64_t>(dist) * (d_rel / 2u) + lane];
                rb_part = __builtin_amdgcn_fdot2(as_v2h(r_w), as_v2h(p_w), 0.0f, false);
            }
            rb_part += __shfl_xor(rb_part, 1, kWave);
            rb_part += __shfl_xor(rb_part, 2, kWave);
            rb_part += __shfl_xor(rb_part, 4, kWave);
            score += __shfl(rb_part, 0, kWave);
        }

        const float new_m = fmaxf(m_max, score);
        const float alpha = expf(m_max - new_m);
        const float pv = expf(score - new_m);
        l_sum = l_sum * alpha + pv;

        const uint32_t vp0 = v_u32[lane * 2u + 0u];
        const uint32_t vp1 = v_u32[lane * 2u + 1u];
        o0 = o0 * alpha + pv * h_bits2f(static_cast<uint16_t>(vp0 & 0xFFFFu));
        o1 = o1 * alpha + pv * h_bits2f(static_cast<uint16_t>(vp0 >> 16));
        o2 = o2 * alpha + pv * h_bits2f(static_cast<uint16_t>(vp1 & 0xFFFFu));
        o3 = o3 * alpha + pv * h_bits2f(static_cast<uint16_t>(vp1 >> 16));
        m_max = new_m;
    }

    const float inv_l = 1.0f / l_sum;
    const float g0 = 1.0f / (1.0f + expf(-h_bits2f(gate_raw_g[q_off + 0u])));
    const float g1 = 1.0f / (1.0f + expf(-h_bits2f(gate_raw_g[q_off + 1u])));
    const float g2 = 1.0f / (1.0f + expf(-h_bits2f(gate_raw_g[q_off + 2u])));
    const float g3 = 1.0f / (1.0f + expf(-h_bits2f(gate_raw_g[q_off + 3u])));

    out_g[q_off + 0u] = f2h_bits(o0 * inv_l * g0);
    out_g[q_off + 1u] = f2h_bits(o1 * inv_l * g1);
    out_g[q_off + 2u] = f2h_bits(o2 * inv_l * g2);
    out_g[q_off + 3u] = f2h_bits(o3 * inv_l * g3);
}
