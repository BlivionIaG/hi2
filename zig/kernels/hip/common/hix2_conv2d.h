#pragma once

#include "hix2_common.h"

__device__ __forceinline__ float hix2_conv2d_silu_f32(float y) {
    return y / (1.0f + expf(-y));
}

__device__ __forceinline__ float hix2_conv2d_tap_f16(
    G_CPTR(uint16_t) src,
    G_CPTR(uint16_t) conv_state,
    int32_t src_t,
    uint32_t c,
    uint32_t channels,
    uint32_t state_len) {
    if (src_t >= 0) {
        return hix2_h_bits2f(src[static_cast<uint64_t>(src_t) * channels + c]);
    }
    const int32_t st_idx = static_cast<int32_t>(state_len) + src_t;
    if (st_idx >= 0 && conv_state != nullptr) {
        return hix2_h_bits2f(conv_state[static_cast<uint64_t>(c) * state_len + static_cast<uint32_t>(st_idx)]);
    }
    return 0.0f;
}

__device__ __forceinline__ void hix2_conv2d_causal_silu_f16_k4(
    uint64_t src_va,
    uint64_t dst_va,
    uint64_t conv_w_va,
    uint64_t conv_state_va,
    uint32_t m_tokens,
    uint32_t channels,
    uint32_t chunk_t) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t c0 = (static_cast<uint32_t>(blockIdx.x) * 256u + tid) * 2u;
    const uint32_t t_start = static_cast<uint32_t>(blockIdx.y) * chunk_t;
    if (c0 >= channels || t_start >= m_tokens) return;

    const uint32_t t_end = ((t_start + chunk_t) < m_tokens) ? (t_start + chunk_t) : m_tokens;
    G_CPTR(uint16_t) src16 = reinterpret_cast<G_CPTR(uint16_t)>(src_va);
    G_PTR(uint16_t) dst16 = reinterpret_cast<G_PTR(uint16_t)>(dst_va);
    G_CPTR(uint16_t) st16 = reinterpret_cast<G_CPTR(uint16_t)>(conv_state_va);

    const bool vec2_ok = (c0 + 1u < channels) &&
                         ((channels & 1u) == 0u) &&
                         ((src_va & 3ull) == 0ull) &&
                         ((dst_va & 3ull) == 0ull) &&
                         ((conv_w_va & 7ull) == 0ull);

    if (vec2_ok) {
        G_CPTR(uint32_t) src32 = reinterpret_cast<G_CPTR(uint32_t)>(src_va);
        G_PTR(uint32_t) dst32 = reinterpret_cast<G_PTR(uint32_t)>(dst_va);
        G_CPTR(uint2) cw2 = reinterpret_cast<G_CPTR(uint2)>(conv_w_va);
        const uint32_t c_pair = c0 >> 1;
        const uint32_t stride32 = channels >> 1;

        float w0a, w1a, w2a, w3a;
        float w0b, w1b, w2b, w3b;
        const uint2 wa = cw2[c0];
        const uint2 wb = cw2[c0 + 1u];
        hix2_unpack_h2_word(wa.x, w0a, w1a);
        hix2_unpack_h2_word(wa.y, w2a, w3a);
        hix2_unpack_h2_word(wb.x, w0b, w1b);
        hix2_unpack_h2_word(wb.y, w2b, w3b);

        float h0a, h1a, h2a;
        float h0b, h1b, h2b;
        if (t_start >= 3u) {
            hix2_unpack_h2_word(src32[static_cast<uint64_t>(t_start - 3u) * stride32 + c_pair], h0a, h0b);
            hix2_unpack_h2_word(src32[static_cast<uint64_t>(t_start - 2u) * stride32 + c_pair], h1a, h1b);
            hix2_unpack_h2_word(src32[static_cast<uint64_t>(t_start - 1u) * stride32 + c_pair], h2a, h2b);
        } else {
            const int32_t base = static_cast<int32_t>(t_start);
            h0a = hix2_conv2d_tap_f16(src16, st16, base - 3, c0, channels, 3u);
            h1a = hix2_conv2d_tap_f16(src16, st16, base - 2, c0, channels, 3u);
            h2a = hix2_conv2d_tap_f16(src16, st16, base - 1, c0, channels, 3u);
            h0b = hix2_conv2d_tap_f16(src16, st16, base - 3, c0 + 1u, channels, 3u);
            h1b = hix2_conv2d_tap_f16(src16, st16, base - 2, c0 + 1u, channels, 3u);
            h2b = hix2_conv2d_tap_f16(src16, st16, base - 1, c0 + 1u, channels, 3u);
        }

        for (uint32_t t = t_start; t < t_end; ++t) {
            const uint64_t idx32 = static_cast<uint64_t>(t) * stride32 + c_pair;
            float xa, xb;
            hix2_unpack_h2_word(src32[idx32], xa, xb);
            const float ya = w0a * h0a + w1a * h1a + w2a * h2a + w3a * xa;
            const float yb = w0b * h0b + w1b * h1b + w2b * h2b + w3b * xb;
            h0a = h1a; h1a = h2a; h2a = xa;
            h0b = h1b; h1b = h2b; h2b = xb;
            dst32[idx32] = hix2_pack_h2_bits(hix2_conv2d_silu_f32(ya), hix2_conv2d_silu_f32(yb));
        }
        return;
    }

    for (uint32_t ci = 0u; ci < 2u; ++ci) {
        const uint32_t c = c0 + ci;
        if (c >= channels) break;
        G_CPTR(uint16_t) cw = reinterpret_cast<G_CPTR(uint16_t)>(conv_w_va) + static_cast<uint64_t>(c) * 4u;
        const float w0 = hix2_h_bits2f(cw[0]);
        const float w1 = hix2_h_bits2f(cw[1]);
        const float w2 = hix2_h_bits2f(cw[2]);
        const float w3 = hix2_h_bits2f(cw[3]);

        const int32_t base = static_cast<int32_t>(t_start);
        float h0 = hix2_conv2d_tap_f16(src16, st16, base - 3, c, channels, 3u);
        float h1 = hix2_conv2d_tap_f16(src16, st16, base - 2, c, channels, 3u);
        float h2 = hix2_conv2d_tap_f16(src16, st16, base - 1, c, channels, 3u);

        for (uint32_t t = t_start; t < t_end; ++t) {
            const uint64_t idx = static_cast<uint64_t>(t) * channels + c;
            const float x = hix2_h_bits2f(src16[idx]);
            const float y = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
            h0 = h1; h1 = h2; h2 = x;
            dst16[idx] = hix2_f2h_bits(hix2_conv2d_silu_f32(y));
        }
    }
}

__device__ __forceinline__ void hix2_conv2d_state_commit_f16(
    uint64_t src_va,
    uint64_t conv_state_io_va,
    uint32_t m_tokens,
    uint32_t channels,
    uint32_t kernel_size,
    uint32_t dilation) {
    if (m_tokens == 0u || kernel_size <= 1u) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t c0 = (static_cast<uint32_t>(blockIdx.x) * 256u + tid) * 2u;
    if (c0 >= channels) return;

    const uint32_t state_len = (kernel_size - 1u) * dilation;
    G_CPTR(uint16_t) src16 = reinterpret_cast<G_CPTR(uint16_t)>(src_va);
    G_PTR(uint16_t) st_base = reinterpret_cast<G_PTR(uint16_t)>(conv_state_io_va);

    // Ascending j reads old_idx = j + m_tokens >= j + 1 when m_tokens < state_len, so zero overwrite hazard.
    if (kernel_size == 4u && dilation == 1u && m_tokens >= 3u &&
        (c0 + 1u < channels) && ((channels & 1u) == 0u) && ((src_va & 3ull) == 0ull)) {
        G_CPTR(uint32_t) src32 = reinterpret_cast<G_CPTR(uint32_t)>(src_va);
        const uint32_t c_pair = c0 >> 1;
        const uint32_t stride32 = channels >> 1;
        const uint32_t p0 = src32[static_cast<uint64_t>(m_tokens - 3u) * stride32 + c_pair];
        const uint32_t p1 = src32[static_cast<uint64_t>(m_tokens - 2u) * stride32 + c_pair];
        const uint32_t p2 = src32[static_cast<uint64_t>(m_tokens - 1u) * stride32 + c_pair];
        G_PTR(uint16_t) st_a = st_base + static_cast<uint64_t>(c0) * 3u;
        G_PTR(uint16_t) st_b = st_a + 3u;
        st_a[0] = static_cast<uint16_t>(p0 & 0xFFFFu);
        st_a[1] = static_cast<uint16_t>(p1 & 0xFFFFu);
        st_a[2] = static_cast<uint16_t>(p2 & 0xFFFFu);
        st_b[0] = static_cast<uint16_t>(p0 >> 16);
        st_b[1] = static_cast<uint16_t>(p1 >> 16);
        st_b[2] = static_cast<uint16_t>(p2 >> 16);
        return;
    }

    for (uint32_t ci = 0u; ci < 2u; ++ci) {
        const uint32_t c = c0 + ci;
        if (c >= channels) break;
        G_PTR(uint16_t) st = st_base + static_cast<uint64_t>(c) * state_len;
        for (uint32_t j = 0u; j < state_len; ++j) {
            const int32_t src_t = static_cast<int32_t>(m_tokens) - static_cast<int32_t>(state_len) + static_cast<int32_t>(j);
            uint16_t next_b = 0u;
            if (src_t < 0) {
                const int32_t old_idx = static_cast<int32_t>(state_len) + src_t;
                if (old_idx >= 0) next_b = st[old_idx];
            } else {
                next_b = src16[static_cast<uint64_t>(src_t) * channels + c];
            }
            st[j] = next_b;
        }
    }
}
