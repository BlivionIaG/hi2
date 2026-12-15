#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_hi2_v5.h"
#include "hix2_qwen4.h"

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_ple_gate_f16(Hix2Qwen4PleGateArgs args) {
    __shared__ float lds_red[8];
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t s = static_cast<uint32_t>(blockIdx.y);
    if (t >= args.m_tokens || s >= args.hc_count) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    const uint32_t HC = args.hc_count;
    const uint64_t stream_off = (static_cast<uint64_t>(t) * HC + s) * H;
    const uint64_t w_off = static_cast<uint64_t>(s) * H;

    hix2_qwen4_ple_gate_stream(
        reinterpret_cast<G_CPTR(uint16_t)>(args.h_in_va) + stream_off,
        reinterpret_cast<G_CPTR(uint16_t)>(args.key_va) + stream_off,
        reinterpret_cast<G_CPTR(uint16_t)>(args.value_va) + static_cast<uint64_t>(t) * H,
        reinterpret_cast<G_CPTR(uint16_t)>(args.norm_key_w_va) + w_off,
        reinterpret_cast<G_CPTR(uint16_t)>(args.norm_query_w_va) + w_off,
        reinterpret_cast<G_CPTR(uint16_t)>(args.norm_conv_w_va) + w_off,
        reinterpret_cast<G_PTR(uint16_t)>(args.gated_out_va) + stream_off,
        reinterpret_cast<G_PTR(uint16_t)>(args.conv_in_out_va) + stream_off,
        H, args.eps, tid, lds_red);
}

__device__ __forceinline__ void hix2_qwen4_ple_conv_write_state(
    G_CPTR(uint16_t) conv_in,
    G_PTR(uint16_t) conv_st,
    uint32_t c,
    uint32_t M,
    uint32_t D,
    uint32_t state_len) {
    // Ascending j reads old_idx = j + M >= j + 1 when reading from conv_st, so zero overwrite hazard.
    for (uint32_t j = 0u; j < state_len; ++j) {
        const int32_t src_t = static_cast<int32_t>(M) - static_cast<int32_t>(state_len) + static_cast<int32_t>(j);
        uint16_t next_b = 0u;
        if (src_t < 0) {
            const int32_t old_idx = static_cast<int32_t>(state_len) + src_t;
            if (old_idx >= 0) next_b = conv_st[old_idx];
        } else {
            next_b = conv_in[static_cast<uint64_t>(src_t) * D + c];
        }
        conv_st[j] = next_b;
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_ple_conv_add_f16(Hix2Qwen4PleConvAddArgs args) {
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (c >= args.total_dim) return;

    const uint32_t M = args.m_tokens;
    const uint32_t D = args.total_dim;
    const uint32_t K = args.kernel_size;
    const uint32_t dil = args.dilation;
    const uint32_t state_len = (K - 1u) * dil;
    const uint32_t gy = static_cast<uint32_t>(gridDim.y);
    const uint32_t by = static_cast<uint32_t>(blockIdx.y);
    const uint32_t chunk_t = (gy <= 1u) ? M : ((M + gy - 1u) / gy);
    const uint32_t t_begin = (gy <= 1u) ? 0u : (by * chunk_t);
    const uint32_t t_end = (gy <= 1u) ? M : ((t_begin + chunk_t < M) ? (t_begin + chunk_t) : M);

    G_PTR(uint16_t) h_io = reinterpret_cast<G_PTR(uint16_t)>(args.h_io_va);
    G_CPTR(uint16_t) gated = reinterpret_cast<G_CPTR(uint16_t)>(args.gated_va);
    G_CPTR(uint16_t) conv_in = reinterpret_cast<G_CPTR(uint16_t)>(args.conv_in_va);
    G_CPTR(uint16_t) conv_w = reinterpret_cast<G_CPTR(uint16_t)>(args.conv_w_va) + static_cast<uint64_t>(c) * K;
    G_PTR(uint16_t) conv_st = reinterpret_cast<G_PTR(uint16_t)>(args.conv_state_io_va) + static_cast<uint64_t>(c) * state_len;

    if (t_begin < t_end) {
        if (K == 4u) {
            float cw0, cw1, cw2, cw3;
            if ((reinterpret_cast<uint64_t>(conv_w) & 7ull) == 0ull) {
                const uint2 w2 = *reinterpret_cast<G_CPTR(uint2)>(conv_w);
                hix2_unpack_h2_word(w2.x, cw0, cw1);
                hix2_unpack_h2_word(w2.y, cw2, cw3);
            } else {
                cw0 = hix2_h_bits2f(conv_w[0]);
                cw1 = hix2_h_bits2f(conv_w[1]);
                cw2 = hix2_h_bits2f(conv_w[2]);
                cw3 = hix2_h_bits2f(conv_w[3]);
            }
            const uint64_t d_step = static_cast<uint64_t>(dil) * D;
            for (uint32_t t = t_begin; t < t_end; ++t) {
                float y = 0.0f;
                if (t >= state_len) {
                    const uint64_t t_off = static_cast<uint64_t>(t) * D + c;
                    y += cw0 * hix2_h_bits2f(conv_in[t_off - 3ull * d_step]);
                    y += cw1 * hix2_h_bits2f(conv_in[t_off - 2ull * d_step]);
                    y += cw2 * hix2_h_bits2f(conv_in[t_off - d_step]);
                    y += cw3 * hix2_h_bits2f(conv_in[t_off]);
                } else {
                    const float cws[4] = { cw0, cw1, cw2, cw3 };
                    #pragma unroll
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        const int32_t src_t = static_cast<int32_t>(t) - static_cast<int32_t>((3u - k) * dil);
                        float xv = 0.0f;
                        if (src_t < 0) {
                            const int32_t st_idx = static_cast<int32_t>(state_len) + src_t;
                            if (st_idx >= 0) xv = hix2_h_bits2f(conv_st[st_idx]);
                        } else {
                            xv = hix2_h_bits2f(conv_in[static_cast<uint64_t>(src_t) * D + c]);
                        }
                        y += cws[k] * xv;
                    }
                }
                const float yr = hix2_round_f16_f(y);
                const float act = yr / (1.0f + expf(-yr));
                const uint64_t idx = static_cast<uint64_t>(t) * D + c;
                const float cur = hix2_h_bits2f(h_io[idx]);
                const float gv = hix2_h_bits2f(gated[idx]);
                h_io[idx] = hix2_f2h_bits(cur + gv + act);
            }
        } else {
            for (uint32_t t = t_begin; t < t_end; ++t) {
                float y = 0.0f;
                for (uint32_t k = 0u; k < K; ++k) {
                    const int32_t src_t = static_cast<int32_t>(t) - static_cast<int32_t>((K - 1u - k) * dil);
                    float xv = 0.0f;
                    if (src_t < 0) {
                        const int32_t st_idx = static_cast<int32_t>(state_len) + src_t;
                        if (st_idx >= 0) xv = hix2_h_bits2f(conv_st[st_idx]);
                    } else {
                        xv = hix2_h_bits2f(conv_in[static_cast<uint64_t>(src_t) * D + c]);
                    }
                    y += hix2_h_bits2f(conv_w[k]) * xv;
                }
                const float yr = hix2_round_f16_f(y);
                const float act = yr / (1.0f + expf(-yr));
                const uint64_t idx = static_cast<uint64_t>(t) * D + c;
                const float cur = hix2_h_bits2f(h_io[idx]);
                const float gv = hix2_h_bits2f(gated[idx]);
                h_io[idx] = hix2_f2h_bits(cur + gv + act);
            }
        }
    }

    if (args.update_state != 0u && state_len > 0u && gy <= 1u) {
        hix2_qwen4_ple_conv_write_state(conv_in, conv_st, c, M, D, state_len);
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_ple_conv_update_state_f16(Hix2Qwen4PleConvAddArgs args) {
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (c >= args.total_dim) return;
    const uint32_t state_len = (args.kernel_size - 1u) * args.dilation;
    if (args.update_state == 0u || state_len == 0u) return;
    G_CPTR(uint16_t) conv_in = reinterpret_cast<G_CPTR(uint16_t)>(args.conv_in_va);
    G_PTR(uint16_t) conv_st = reinterpret_cast<G_PTR(uint16_t)>(args.conv_state_io_va) + static_cast<uint64_t>(c) * state_len;
    hix2_qwen4_ple_conv_write_state(conv_in, conv_st, c, args.m_tokens, args.total_dim, state_len);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_ple_conv_add_banked_f16(Hix2Qwen4PleConvAddBankedArgs args) {
    __shared__ uint16_t s_st[16][256];
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * 256u + tid;
    if (c >= args.total_dim || args.num_banks == 0u) return;

    const uint32_t M = args.m_tokens;
    const uint32_t D = args.total_dim;
    const uint32_t K = args.kernel_size;
    const uint32_t dil = args.dilation;
    const uint32_t state_len = (K - 1u) * dil;
    if (state_len > 16u) return;

    G_PTR(uint16_t) h_io = reinterpret_cast<G_PTR(uint16_t)>(args.h_io_va);
    G_CPTR(uint16_t) gated = reinterpret_cast<G_CPTR(uint16_t)>(args.gated_va);
    G_CPTR(uint16_t) conv_in = reinterpret_cast<G_CPTR(uint16_t)>(args.conv_in_va);
    G_CPTR(uint16_t) conv_w = reinterpret_cast<G_CPTR(uint16_t)>(args.conv_w_va) + static_cast<uint64_t>(c) * K;
    G_CPTR(uint16_t) conv_st_init = reinterpret_cast<G_CPTR(uint16_t)>(args.conv_state_bank_vas[args.base_bank]) +
                                    static_cast<uint64_t>(c) * state_len;

    for (uint32_t i = 0u; i < state_len; ++i) {
        s_st[i][tid] = conv_st_init[i];
    }

    if (K == 4u) {
        float cw0, cw1, cw2, cw3;
        if ((reinterpret_cast<uint64_t>(conv_w) & 7ull) == 0ull) {
            const uint2 w2 = *reinterpret_cast<G_CPTR(uint2)>(conv_w);
            hix2_unpack_h2_word(w2.x, cw0, cw1);
            hix2_unpack_h2_word(w2.y, cw2, cw3);
        } else {
            cw0 = hix2_h_bits2f(conv_w[0]);
            cw1 = hix2_h_bits2f(conv_w[1]);
            cw2 = hix2_h_bits2f(conv_w[2]);
            cw3 = hix2_h_bits2f(conv_w[3]);
        }
        const uint64_t d_step = static_cast<uint64_t>(dil) * D;
        const float cws[4] = { cw0, cw1, cw2, cw3 };
        for (uint32_t t = 0u; t < M; ++t) {
            float y = 0.0f;
            if (t >= state_len) {
                const uint64_t t_off = static_cast<uint64_t>(t) * D + c;
                y += cw0 * hix2_h_bits2f(conv_in[t_off - 3ull * d_step]);
                y += cw1 * hix2_h_bits2f(conv_in[t_off - 2ull * d_step]);
                y += cw2 * hix2_h_bits2f(conv_in[t_off - d_step]);
                y += cw3 * hix2_h_bits2f(conv_in[t_off]);
            } else {
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const int32_t src_t = static_cast<int32_t>(t) - static_cast<int32_t>((3u - k) * dil);
                    float xv = 0.0f;
                    if (src_t < 0) {
                        const int32_t st_idx = static_cast<int32_t>(state_len) + src_t;
                        if (st_idx >= 0) xv = hix2_h_bits2f(s_st[st_idx][tid]);
                    } else {
                        xv = hix2_h_bits2f(conv_in[static_cast<uint64_t>(src_t) * D + c]);
                    }
                    y += cws[k] * xv;
                }
            }
            const float yr = hix2_round_f16_f(y);
            const float act = yr / (1.0f + expf(-yr));
            const uint64_t idx = static_cast<uint64_t>(t) * D + c;
            const float cur = hix2_h_bits2f(h_io[idx]);
            const float gv = hix2_h_bits2f(gated[idx]);
            h_io[idx] = hix2_f2h_bits(cur + gv + act);

            if (state_len > 0u) {
                const uint32_t dst_bank = (args.base_bank + t) % args.num_banks;
                G_PTR(uint16_t) dst_st = reinterpret_cast<G_PTR(uint16_t)>(args.conv_state_bank_vas[dst_bank]) +
                                         static_cast<uint64_t>(c) * state_len;
                for (uint32_t s = 0u; s < state_len; ++s) {
                    const int32_t pt = static_cast<int32_t>(t + 1u) - static_cast<int32_t>(state_len) + static_cast<int32_t>(s);
                    dst_st[s] = (pt < 0)
                        ? s_st[static_cast<uint32_t>(static_cast<int32_t>(state_len) + pt)][tid]
                        : conv_in[static_cast<uint64_t>(pt) * D + c];
                }
            }
        }
    } else {
        for (uint32_t t = 0u; t < M; ++t) {
            float y = 0.0f;
            for (uint32_t k = 0u; k < K; ++k) {
                const int32_t src_t = static_cast<int32_t>(t) - static_cast<int32_t>((K - 1u - k) * dil);
                float xv = 0.0f;
                if (src_t < 0) {
                    const int32_t st_idx = static_cast<int32_t>(state_len) + src_t;
                    if (st_idx >= 0) xv = hix2_h_bits2f(s_st[st_idx][tid]);
                } else {
                    xv = hix2_h_bits2f(conv_in[static_cast<uint64_t>(src_t) * D + c]);
                }
                y += hix2_h_bits2f(conv_w[k]) * xv;
            }
            const float yr = hix2_round_f16_f(y);
            const float act = yr / (1.0f + expf(-yr));
            const uint64_t idx = static_cast<uint64_t>(t) * D + c;
            const float cur = hix2_h_bits2f(h_io[idx]);
            const float gv = hix2_h_bits2f(gated[idx]);
            h_io[idx] = hix2_f2h_bits(cur + gv + act);

            if (state_len > 0u) {
                const uint32_t dst_bank = (args.base_bank + t) % args.num_banks;
                G_PTR(uint16_t) dst_st = reinterpret_cast<G_PTR(uint16_t)>(args.conv_state_bank_vas[dst_bank]) +
                                         static_cast<uint64_t>(c) * state_len;
                for (uint32_t s = 0u; s < state_len; ++s) {
                    const int32_t pt = static_cast<int32_t>(t + 1u) - static_cast<int32_t>(state_len) + static_cast<int32_t>(s);
                    dst_st[s] = (pt < 0)
                        ? s_st[static_cast<uint32_t>(static_cast<int32_t>(state_len) + pt)][tid]
                        : conv_in[static_cast<uint64_t>(pt) * D + c];
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_ple_kv_proj_f16(Hix2Qwen4PleKvProjArgs args) {
    alignas(16) __shared__ uint4 s_x[256];
    const uint32_t M = args.m_tokens;
    const uint32_t K = args.k_cols;
    const uint32_t n_v4 = K >> 3;
    if (M == 0u || M > 8u || (K & 7u) != 0u || M * n_v4 > 256u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t global_wave = static_cast<uint32_t>(blockIdx.x) * 8u + wave;
    const uint32_t total_waves = static_cast<uint32_t>(gridDim.x) * 8u;

    G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(args.x_va);
    const uint32_t tot_x4 = M * n_v4;
    for (uint32_t p = tid; p < tot_x4; p += 256u) {
        s_x[p] = x4[p];
    }
    __syncthreads();

    const uint32_t key_rows = args.key_rows;
    const uint32_t total_rows = key_rows + args.val_rows;
    G_CPTR(uint16_t) kw_base = reinterpret_cast<G_CPTR(uint16_t)>(args.key_w_va);
    G_CPTR(uint16_t) vw_base = reinterpret_cast<G_CPTR(uint16_t)>(args.val_w_va);
    G_PTR(uint16_t) k_out = reinterpret_cast<G_PTR(uint16_t)>(args.key_out_va);
    G_PTR(uint16_t) v_out = reinterpret_cast<G_PTR(uint16_t)>(args.val_out_va);

    if (M == 1u) {
        if (n_v4 == 32u) {
            const uint4 xv_reg = s_x[lane];
            for (uint32_t row = global_wave; row < total_rows; row += total_waves) {
                const bool is_val = (row >= key_rows);
                const uint32_t w_row = is_val ? (row - key_rows) : row;
                G_CPTR(uint4) w_u4 = reinterpret_cast<G_CPTR(uint4)>(
                    (is_val ? vw_base : kw_base) + static_cast<uint64_t>(w_row) * K);
                const uint4 wv = hix2_load_u4_slc(&w_u4[lane]);
                float acc = 0.0f;
                acc = hix2_dot2_u32(xv_reg.x, wv.x, acc);
                acc = hix2_dot2_u32(xv_reg.y, wv.y, acc);
                acc = hix2_dot2_u32(xv_reg.z, wv.z, acc);
                acc = hix2_dot2_u32(xv_reg.w, wv.w, acc);
                acc = hix2_wave_sum_f32(acc);
                if (lane == 0u) {
                    if (is_val) v_out[w_row] = hix2_f2h_bits(acc);
                    else k_out[w_row] = hix2_f2h_bits(acc);
                }
            }
            return;
        }
        for (uint32_t row = global_wave; row < total_rows; row += total_waves) {
            const bool is_val = (row >= key_rows);
            const uint32_t w_row = is_val ? (row - key_rows) : row;
            G_CPTR(uint4) w_u4 = reinterpret_cast<G_CPTR(uint4)>(
                (is_val ? vw_base : kw_base) + static_cast<uint64_t>(w_row) * K);
            float s0 = 0.0f;
            float s1 = 0.0f;
            uint32_t k = 0u;
            for (; k + 64u <= n_v4; k += 64u) {
                const uint4 wv0 = hix2_load_u4_slc(&w_u4[k + lane]);
                const uint4 wv1 = hix2_load_u4_slc(&w_u4[k + lane + 32u]);
                const uint4 xv0 = s_x[k + lane];
                const uint4 xv1 = s_x[k + lane + 32u];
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
                const uint4 wv = hix2_load_u4_slc(&w_u4[k + lane]);
                const uint4 xv = s_x[k + lane];
                s0 = hix2_dot2_u32(xv.x, wv.x, s0);
                s0 = hix2_dot2_u32(xv.y, wv.y, s0);
                s0 = hix2_dot2_u32(xv.z, wv.z, s0);
                s0 = hix2_dot2_u32(xv.w, wv.w, s0);
            }
            const float acc = hix2_wave_sum_f32(s0 + s1);
            if (lane == 0u) {
                if (is_val) v_out[w_row] = hix2_f2h_bits(acc);
                else k_out[w_row] = hix2_f2h_bits(acc);
            }
        }
        return;
    }

    if (M <= 4u) {
        for (uint32_t row = global_wave; row < total_rows; row += total_waves) {
            const bool is_val = (row >= key_rows);
            const uint32_t w_row = is_val ? (row - key_rows) : row;
            const uint32_t row_stride = is_val ? args.val_rows : key_rows;
            G_CPTR(uint4) w_u4 = reinterpret_cast<G_CPTR(uint4)>(
                (is_val ? vw_base : kw_base) + static_cast<uint64_t>(w_row) * K);
            float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            for (uint32_t p = lane; p < n_v4; p += 32u) {
                const uint4 wv = hix2_load_u4_slc(&w_u4[p]);
                #pragma unroll
                for (uint32_t t = 0u; t < 4u; ++t) {
                    if (t < M) {
                        const uint4 xv = s_x[t * n_v4 + p];
                        acc[t] = hix2_dot2_u32(xv.x, wv.x, acc[t]);
                        acc[t] = hix2_dot2_u32(xv.y, wv.y, acc[t]);
                        acc[t] = hix2_dot2_u32(xv.z, wv.z, acc[t]);
                        acc[t] = hix2_dot2_u32(xv.w, wv.w, acc[t]);
                    }
                }
            }
            G_PTR(uint16_t) dst = is_val ? v_out : k_out;
            for (uint32_t t = 0u; t < M; ++t) {
                const float s = hix2_wave_sum_f32(acc[t]);
                if (lane == 0u) {
                    dst[static_cast<uint64_t>(t) * row_stride + w_row] = hix2_f2h_bits(s);
                }
            }
        }
        return;
    }

    for (uint32_t row = global_wave; row < total_rows; row += total_waves) {
        const bool is_val = (row >= key_rows);
        const uint32_t w_row = is_val ? (row - key_rows) : row;
        const uint32_t row_stride = is_val ? args.val_rows : key_rows;
        G_CPTR(uint4) w_u4 = reinterpret_cast<G_CPTR(uint4)>(
            (is_val ? vw_base : kw_base) + static_cast<uint64_t>(w_row) * K);
        float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint32_t p = lane; p < n_v4; p += 32u) {
            const uint4 wv = hix2_load_u4_slc(&w_u4[p]);
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                if (t < M) {
                    const uint4 xv = s_x[t * n_v4 + p];
                    acc[t] = hix2_dot2_u32(xv.x, wv.x, acc[t]);
                    acc[t] = hix2_dot2_u32(xv.y, wv.y, acc[t]);
                    acc[t] = hix2_dot2_u32(xv.z, wv.z, acc[t]);
                    acc[t] = hix2_dot2_u32(xv.w, wv.w, acc[t]);
                }
            }
        }
        G_PTR(uint16_t) dst = is_val ? v_out : k_out;
        #pragma unroll
        for (uint32_t t = 0u; t < 8u; ++t) {
            if (t < M) {
                const float s = hix2_wave_sum_f32(acc[t]);
                if (lane == 0u) {
                    dst[static_cast<uint64_t>(t) * row_stride + w_row] = hix2_f2h_bits(s);
                }
            }
        }
    }
}
