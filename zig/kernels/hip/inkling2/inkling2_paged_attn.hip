#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_inkling2_attn.h"

static constexpr int kWave = 32;
static constexpr int kKvPrepThreads = 128;

extern "C" __global__ __launch_bounds__(kKvPrepThreads)
void hix2_kv_prep_paged_f16(
    const uint16_t* __restrict__ k_raw,
    const uint16_t* __restrict__ v_raw,
    float* __restrict__ k_state,
    float* __restrict__ v_state,
    const float* __restrict__ k_w,
    const float* __restrict__ v_w,
    const float* __restrict__ dyn_k,
    const float* __restrict__ dyn_v,
    uint8_t* __restrict__ kv_pool,
    const uint32_t* __restrict__ block_table,
    uint32_t m_tokens,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t is_dynamic,
    uint32_t seq_pos,
    uint32_t window,
    uint32_t kv_mode,
    uint32_t block_size,
    float qk_clip,
    float rms_eps) {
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
    G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(reinterpret_cast<uint64_t>(block_table));
    G_PTR(uint8_t) kv_p = reinterpret_cast<G_PTR(uint8_t)>(reinterpret_cast<uint64_t>(kv_pool));

    #pragma nounroll
    for (uint32_t side = 0u; side < 2u; ++side) {
        G_CPTR(uint16_t) raw_ptr = reinterpret_cast<G_CPTR(uint16_t)>(reinterpret_cast<uint64_t>((side == 0u) ? k_raw : v_raw));
        G_PTR(float) st_ptr = reinterpret_cast<G_PTR(float)>(reinterpret_cast<uint64_t>((side == 0u) ? k_state : v_state));
        G_CPTR(float) w_ptr = reinterpret_cast<G_CPTR(float)>(reinterpret_cast<uint64_t>((side == 0u) ? k_w : v_w));
        G_CPTR(float) dyn_ptr = reinterpret_cast<G_CPTR(float)>(reinterpret_cast<uint64_t>((side == 0u) ? dyn_k : dyn_v));

        float h1 = (seq_pos >= 1u) ? st_ptr[0u * channels + ch] : 0.0f;
        float h2 = (seq_pos >= 2u) ? st_ptr[1u * channels + ch] : 0.0f;
        float h3 = (seq_pos >= 3u) ? st_ptr[2u * channels + ch] : 0.0f;

        for (uint32_t t = 0u; t < m_tokens; ++t) {
            const uint32_t pos = seq_pos + t;
            const float x0 = hix2_h_bits2f(raw_ptr[static_cast<uint64_t>(t) * channels + ch]);
            const uint64_t d_off = (static_cast<uint64_t>(t) * num_kv_heads + kv_h) * 4u;
            hix2_inkling2_kv_prep_step(
                x0, h1, h2, h3, pos, w_ptr, dyn_ptr, d_off, blk_tbl,
                block_size, window, num_kv_heads, kv_h, head_dim, channels, ch, d,
                wave, lane, side, is_dynamic, kv_mode, qk_clip, rms_eps, kv_p, lds_sq);
            h3 = h2; h2 = h1; h1 = x0;
        }

        st_ptr[0u * channels + ch] = h1;
        st_ptr[1u * channels + ch] = h2;
        st_ptr[2u * channels + ch] = h3;
    }
}

extern "C" __global__ __launch_bounds__(kWave)
void hix2_rel_attn_split_paged(
    const uint16_t* __restrict__ q_raw,
    const float* __restrict__ q_scale,
    const uint16_t* __restrict__ rel_raw,
    const float* __restrict__ rel_scale,
    const uint16_t* __restrict__ rel_proj_t,
    const uint8_t* __restrict__ kv_pool,
    const uint32_t* __restrict__ block_table,
    float* __restrict__ split_m,
    float* __restrict__ split_l,
    float* __restrict__ split_o,
    uint32_t m_tokens,
    uint32_t seq_pos,
    uint32_t num_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t d_rel,
    uint32_t rel_extent,
    uint32_t window,
    uint32_t kv_mode,
    uint32_t block_size,
    uint32_t split_kv,
    uint32_t num_splits,
    float qk_clip,
    float rel_clip,
    float log_alpha,
    float log_n_floor) {
    __shared__ uint32_t rel_lds[8];

    const uint32_t q_h = static_cast<uint32_t>(blockIdx.x);
    const uint32_t s_idx = static_cast<uint32_t>(blockIdx.y);
    const uint32_t t = static_cast<uint32_t>(blockIdx.z);
    if (q_h >= num_heads || s_idx >= num_splits || t >= m_tokens) {
        return;
    }
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    const uint32_t pos = seq_pos + t;
    const uint32_t lo = (window > 0u && pos >= window) ? (pos - window + 1u) : 0u;
    const uint32_t base_lo = (window > 0u && seq_pos >= window) ? (((seq_pos - window + 1u) / split_kv) * split_kv) : 0u;
    const uint32_t chunk_lo = base_lo + s_idx * split_kv;
    const uint32_t chunk_hi = chunk_lo + split_kv;
    const uint32_t p_lo = (lo > chunk_lo) ? lo : chunk_lo;
    const uint32_t p_hi = ((pos + 1u) < chunk_hi) ? (pos + 1u) : chunk_hi;
    const uint64_t split_slot = (static_cast<uint64_t>(t) * num_heads + q_h) * num_splits + s_idx;

    hix2_inkling2_rel_attn_split_wave(
        reinterpret_cast<G_CPTR(uint16_t)>(reinterpret_cast<uint64_t>(q_raw)),
        reinterpret_cast<G_CPTR(float)>(reinterpret_cast<uint64_t>(q_scale)),
        reinterpret_cast<G_CPTR(uint16_t)>(reinterpret_cast<uint64_t>(rel_raw)),
        reinterpret_cast<G_CPTR(float)>(reinterpret_cast<uint64_t>(rel_scale)),
        reinterpret_cast<G_CPTR(uint32_t)>(reinterpret_cast<uint64_t>(rel_proj_t)),
        reinterpret_cast<G_CPTR(uint8_t)>(reinterpret_cast<uint64_t>(kv_pool)),
        reinterpret_cast<G_CPTR(uint32_t)>(reinterpret_cast<uint64_t>(block_table)),
        reinterpret_cast<G_PTR(float)>(reinterpret_cast<uint64_t>(split_m)),
        reinterpret_cast<G_PTR(float)>(reinterpret_cast<uint64_t>(split_l)),
        reinterpret_cast<G_PTR(float)>(reinterpret_cast<uint64_t>(split_o)),
        split_slot, t, pos, p_lo, p_hi,
        q_h, num_heads, num_kv_heads, head_dim, d_rel, rel_extent,
        window, kv_mode, block_size, qk_clip, rel_clip, log_alpha, log_n_floor,
        lane, rel_lds);
}

extern "C" __global__ __launch_bounds__(128)
void hix2_rel_attn_split_reduce(
    const float* __restrict__ split_m,
    const float* __restrict__ split_l,
    const float* __restrict__ split_o,
    const float* __restrict__ sinks,
    const uint16_t* __restrict__ gate_raw,
    uint16_t* __restrict__ out,
    uint32_t m_tokens,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t num_splits) {
    const uint32_t q_h = static_cast<uint32_t>(blockIdx.x);
    const uint32_t t = static_cast<uint32_t>(blockIdx.y);
    const uint32_t d = static_cast<uint32_t>(threadIdx.x);
    if (q_h >= num_heads || t >= m_tokens || d >= head_dim) {
        return;
    }

    const uint64_t head_slot = static_cast<uint64_t>(t) * num_heads + q_h;
    hix2_inkling2_rel_attn_reduce(
        reinterpret_cast<G_CPTR(float)>(reinterpret_cast<uint64_t>(split_m)),
        reinterpret_cast<G_CPTR(float)>(reinterpret_cast<uint64_t>(split_l)),
        reinterpret_cast<G_CPTR(float)>(reinterpret_cast<uint64_t>(split_o)),
        reinterpret_cast<G_CPTR(float)>(reinterpret_cast<uint64_t>(sinks)),
        reinterpret_cast<G_CPTR(uint16_t)>(reinterpret_cast<uint64_t>(gate_raw)),
        reinterpret_cast<G_PTR(uint16_t)>(reinterpret_cast<uint64_t>(out)),
        head_slot, num_splits, num_splits, head_dim, d);
}
