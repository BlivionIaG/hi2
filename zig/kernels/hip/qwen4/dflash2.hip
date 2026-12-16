#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_qwen4.h"

namespace {

__device__ __forceinline__ uint32_t dflash2_dec_u8_pair_f16(uint32_t w_u8_4, uint32_t sel) {
    constexpr uint32_t neg1152 = 0xE480E480u;
    const __half2 h = __hadd2(
        __builtin_bit_cast(__half2, hix2_v_perm_u32(0x64646464u, w_u8_4, sel)),
        __builtin_bit_cast(__half2, neg1152));
    return __builtin_bit_cast(uint32_t, h);
}

__device__ __forceinline__ float dflash2_dot_w8_u4_x2(uint4 w4, uint4 xa, uint4 xb, float acc) {
    acc = hix2_dot2_u32(xa.x, dflash2_dec_u8_pair_f16(w4.x, 0x04010400u), acc);
    acc = hix2_dot2_u32(xa.y, dflash2_dec_u8_pair_f16(w4.x, 0x04030402u), acc);
    acc = hix2_dot2_u32(xa.z, dflash2_dec_u8_pair_f16(w4.y, 0x04010400u), acc);
    acc = hix2_dot2_u32(xa.w, dflash2_dec_u8_pair_f16(w4.y, 0x04030402u), acc);
    acc = hix2_dot2_u32(xb.x, dflash2_dec_u8_pair_f16(w4.z, 0x04010400u), acc);
    acc = hix2_dot2_u32(xb.y, dflash2_dec_u8_pair_f16(w4.z, 0x04030402u), acc);
    acc = hix2_dot2_u32(xb.z, dflash2_dec_u8_pair_f16(w4.w, 0x04010400u), acc);
    acc = hix2_dot2_u32(xb.w, dflash2_dec_u8_pair_f16(w4.w, 0x04030402u), acc);
    return acc;
}

__device__ __forceinline__ float dflash2_dot_f16_u4(uint4 w4, uint4 x4, float acc) {
    acc = hix2_dot2_u32(x4.x, w4.x, acc);
    acc = hix2_dot2_u32(x4.y, w4.y, acc);
    acc = hix2_dot2_u32(x4.z, w4.z, acc);
    acc = hix2_dot2_u32(x4.w, w4.w, acc);
    return acc;
}

__device__ __forceinline__ float dflash2_silu_f32(float x) {
    return x / (1.0f + hw_exp2_f32(-x * HIX2_LOG2E));
}

__device__ __forceinline__ float dflash2_tanh_f32(float x) {
    if (x > 10.0f) return 1.0f;
    if (x < -10.0f) return -1.0f;
    return 1.0f - 2.0f / (hw_exp2_f32((2.0f * HIX2_LOG2E) * x) + 1.0f);
}

__device__ __forceinline__ float dflash2_block_sum_64_f32(float v, int wave, int lane, float* s_red) {
    v = hix2_wave_sum_f32(v);
    if (lane == 0) s_red[wave] = v;
    __syncthreads();
    const float tot = s_red[0] + s_red[1];
    __syncthreads();
    return tot;
}

}  // namespace

// ---------------------------------------------------------------------------
// 1. Target HC stream mean capture: out[t, aux_slot, h] = mean_c(s[t, c, h])
//    Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_dflash2_hc_mean_f16(Hix2Dflash2HcMeanArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens || args.hidden_size == 0u || args.hc_count == 0u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    const uint32_t HC = args.hc_count;
    const float inv_hc = 1.0f / static_cast<float>(HC);

    G_CPTR(uint16_t) s_tok = reinterpret_cast<G_CPTR(uint16_t)>(args.s_va) +
                             static_cast<uint64_t>(t) * HC * H;
    G_PTR(uint16_t) out_tok = reinterpret_cast<G_PTR(uint16_t)>(args.out_va) +
                              (static_cast<uint64_t>(t) * args.num_aux + args.aux_slot) * H;

    if ((H & 7u) == 0u &&
        (((reinterpret_cast<uint64_t>(s_tok) | reinterpret_cast<uint64_t>(out_tok)) & 15ull) == 0ull)) {
        const uint32_t nv4 = H >> 3;
        G_PTR(uint4) o4 = reinterpret_cast<G_PTR(uint4)>(out_tok);
        for (uint32_t i = tid; i < nv4; i += 256u) {
            float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
            for (uint32_t c = 0u; c < HC; ++c) {
                const uint4 v4 = reinterpret_cast<G_CPTR(uint4)>(s_tok + static_cast<uint64_t>(c) * H)[i];
                const uint32_t w[4] = { v4.x, v4.y, v4.z, v4.w };
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float a, b;
                    hix2_unpack_h2_word(w[p], a, b);
                    acc[2 * p + 0] += a;
                    acc[2 * p + 1] += b;
                }
            }
            uint32_t ow[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                ow[p] = hix2_pack_h2_sat_bits(acc[2 * p + 0] * inv_hc, acc[2 * p + 1] * inv_hc);
            }
            o4[i] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
        return;
    }

    for (uint32_t i = tid; i < H; i += 256u) {
        float acc = 0.0f;
        for (uint32_t c = 0u; c < HC; ++c) {
            acc += hix2_h_bits2f(s_tok[static_cast<uint64_t>(c) * H + i]);
        }
        out_tok[i] = hix2_f2h_sat_bits(acc * inv_hc);
    }
}

// ---------------------------------------------------------------------------
// 2. Embed -> FP32 residual + standard RMSNorm FP16 out
//    Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_dflash2_embed_rmsnorm_f16(Hix2Dflash2EmbedRmsNormArgs args) {
    __shared__ float lds_red[8];
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    if (t >= args.m_tokens || H == 0u) return;

    G_CPTR(uint16_t) emb = reinterpret_cast<G_CPTR(uint16_t)>(args.embed_va) + static_cast<uint64_t>(t) * H;
    G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(args.norm_w_va);
    G_PTR(float) resid = reinterpret_cast<G_PTR(float)>(args.resid_f32_va) + static_cast<uint64_t>(t) * H;
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(args.out_f16_va) + static_cast<uint64_t>(t) * H;

    float sq = 0.0f;
    for (uint32_t i = tid; i < H; i += 256u) {
        const float r = hix2_h_bits2f(emb[i]) * args.scale;
        resid[i] = r;
        sq += r * r;
    }
    const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + args.eps);
    for (uint32_t i = tid; i < H; i += 256u) {
        const float r = resid[i];
        out[i] = hix2_f2h_sat_bits((r * inv_rms) * hix2_h_bits2f(nw[i]));
    }
}

// ---------------------------------------------------------------------------
// 3. Standard RMSNorm (FP16 or FP32 in -> FP16 out): y = (x / rms(x)) * w
//    Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_dflash2_rmsnorm_f16(Hix2Dflash2RmsNormArgs args) {
    __shared__ float lds_red[8];
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    if (t >= args.m_tokens || H == 0u) return;

    G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(args.norm_w_va);
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(args.out_f16_va) + static_cast<uint64_t>(t) * H;

    float sq = 0.0f;
    if (args.x_is_f32 != 0u) {
        G_CPTR(float) xf = reinterpret_cast<G_CPTR(float)>(args.x_va) + static_cast<uint64_t>(t) * H;
        for (uint32_t i = tid; i < H; i += 256u) {
            const float v = xf[i];
            sq += v * v;
        }
        const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + args.eps);
        for (uint32_t i = tid; i < H; i += 256u) {
            out[i] = hix2_f2h_sat_bits((xf[i] * inv_rms) * hix2_h_bits2f(nw[i]));
        }
    } else {
        G_CPTR(uint16_t) xh = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(t) * H;
        for (uint32_t i = tid; i < H; i += 256u) {
            const float v = hix2_h_bits2f(xh[i]);
            sq += v * v;
        }
        const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + args.eps);
        for (uint32_t i = tid; i < H; i += 256u) {
            out[i] = hix2_f2h_sat_bits((hix2_h_bits2f(xh[i]) * inv_rms) * hix2_h_bits2f(nw[i]));
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Fused FP32 residual add + standard RMSNorm -> FP16 out
//    Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_dflash2_add_rmsnorm_f32_to_f16(Hix2Dflash2AddRmsNormArgs args) {
    __shared__ float lds_red[8];
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    if (t >= args.m_tokens || H == 0u) return;

    G_CPTR(float) delta = reinterpret_cast<G_CPTR(float)>(args.delta_f32_va) + static_cast<uint64_t>(t) * H;
    G_PTR(float) resid = reinterpret_cast<G_PTR(float)>(args.resid_f32_va) + static_cast<uint64_t>(t) * H;
    G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(args.norm_w_va);
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(args.out_f16_va) + static_cast<uint64_t>(t) * H;

    float sq = 0.0f;
    for (uint32_t i = tid; i < H; i += 256u) {
        const float r = resid[i] + delta[i];
        resid[i] = r;
        sq += r * r;
    }
    const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + args.eps);
    for (uint32_t i = tid; i < H; i += 256u) {
        const float r = resid[i];
        out[i] = hix2_f2h_sat_bits((r * inv_rms) * hix2_h_bits2f(nw[i]));
    }
}

// ---------------------------------------------------------------------------
// 5. Wave32 W8A16 Dense GEMM (M tiled by 8, SLC streaming W)
//    Grid: ((n_rows + 3)/4, (m_tokens + 7)/8, 1), Block: (128, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128)
void hix2_dflash2_w8_gemm(Hix2Dflash2W8GemmArgs args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * 8u;
    if (r >= args.n_rows || m_base >= args.m_tokens) return;

    const uint32_t rem_m = args.m_tokens - m_base;
    const uint32_t m_cnt = (rem_m < 8u) ? rem_m : 8u;

    G_CPTR(uint16_t) x_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(m_base) * args.ldx;
    G_CPTR(uint8_t) w_row = reinterpret_cast<G_CPTR(uint8_t)>(args.w_u8_va) + static_cast<uint64_t>(r) * args.k_cols;
    const float scale = reinterpret_cast<G_CPTR(float)>(args.w_scale_va)[r];

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint32_t c = 0u; c < args.k_cols; c += 512u) {
        const uint32_t col = c + lane * 16u;
        if (col + 16u <= args.k_cols) {
            const uint4 w4 = hix2_load_uint4_slc(reinterpret_cast<G_CPTR(uint4)>(w_row + col), 1u);
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < m_cnt) {
                    G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(x_ptr + static_cast<uint64_t>(m) * args.ldx + col);
                    acc[m] = dflash2_dot_w8_u4_x2(w4, x4[0], x4[1], acc[m]);
                }
            }
        } else if (col < args.k_cols) {
            for (uint32_t k = col; k < args.k_cols; ++k) {
                const float wv = static_cast<float>(static_cast<int32_t>(w_row[k]) - 128);
                #pragma unroll
                for (uint32_t m = 0u; m < 8u; ++m) {
                    if (m < m_cnt) {
                        acc[m] += wv * hix2_h_bits2f(x_ptr[static_cast<uint64_t>(m) * args.ldx + k]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) {
        if (m < m_cnt) {
            const float sum = hix2_wave_sum_f32(acc[m]) * scale;
            if (lane == 0u) {
                const uint64_t idx = static_cast<uint64_t>(m_base + m) * args.ldo + r;
                if (args.out_is_f32 != 0u) {
                    reinterpret_cast<G_PTR(float)>(args.out_va)[idx] = sum;
                } else {
                    reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[idx] = hix2_f2h_sat_bits(sum);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Wave32 FP16 Dense GEMM (M tiled by 8, SLC streaming W)
//    Grid: ((n_rows + 3)/4, (m_tokens + 7)/8, 1), Block: (128, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128)
void hix2_dflash2_f16_gemm(Hix2Dflash2F16GemmArgs args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * 8u;
    if (r >= args.n_rows || m_base >= args.m_tokens) return;

    const uint32_t rem_m = args.m_tokens - m_base;
    const uint32_t m_cnt = (rem_m < 8u) ? rem_m : 8u;

    G_CPTR(uint16_t) x_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(m_base) * args.ldx;
    G_CPTR(uint16_t) w_row = reinterpret_cast<G_CPTR(uint16_t)>(args.w_va) + static_cast<uint64_t>(r) * args.k_cols;

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint32_t c = 0u; c < args.k_cols; c += 256u) {
        const uint32_t col = c + lane * 8u;
        if (col + 8u <= args.k_cols) {
            const uint4 w4 = hix2_load_uint4_slc(reinterpret_cast<G_CPTR(uint4)>(w_row + col), 1u);
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < m_cnt) {
                    const uint4 x4 = *reinterpret_cast<G_CPTR(uint4)>(x_ptr + static_cast<uint64_t>(m) * args.ldx + col);
                    acc[m] = dflash2_dot_f16_u4(w4, x4, acc[m]);
                }
            }
        } else if (col < args.k_cols) {
            for (uint32_t k = col; k < args.k_cols; ++k) {
                const float wv = hix2_h_bits2f(w_row[k]);
                #pragma unroll
                for (uint32_t m = 0u; m < 8u; ++m) {
                    if (m < m_cnt) {
                        acc[m] += wv * hix2_h_bits2f(x_ptr[static_cast<uint64_t>(m) * args.ldx + k]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) {
        if (m < m_cnt) {
            const float sum = hix2_wave_sum_f32(acc[m]);
            if (lane == 0u) {
                const uint64_t idx = static_cast<uint64_t>(m_base + m) * args.ldo + r;
                if (args.out_is_f32 != 0u) {
                    reinterpret_cast<G_PTR(float)>(args.out_va)[idx] = sum;
                } else {
                    reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[idx] = hix2_f2h_sat_bits(sum);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Two-Tap Grouped Dynamic Conv (causal within block_size=8, FP32 accum)
//    Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_dflash2_grouped_conv_f16(Hix2Dflash2GroupedConvArgs args) {
    const uint32_t row = static_cast<uint32_t>(blockIdx.x);
    if (row >= args.m_tokens || args.hidden_size == 0u || args.group_size == 0u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    const uint32_t num_groups = H / args.group_size;
    const uint32_t pos = row % args.block_size;

    G_CPTR(uint16_t) x_cur = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(row) * H;
    G_CPTR(uint16_t) x_prev = (pos >= 1u)
        ? (reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(row - 1u) * H)
        : x_cur;
    G_CPTR(uint16_t) delta_row = reinterpret_cast<G_CPTR(uint16_t)>(args.delta_va) +
                                 static_cast<uint64_t>(row) * args.delta_stride + args.delta_side_off;
    G_CPTR(uint16_t) base0 = reinterpret_cast<G_CPTR(uint16_t)>(args.base_va);
    G_CPTR(uint16_t) base1 = base0 + H;

    for (uint32_t ch = tid; ch < H; ch += 256u) {
        const uint32_t grp = ch / args.group_size;
        const float c0 = hix2_h_bits2f(base0[ch]) + hix2_h_bits2f(delta_row[grp]);
        float acc = c0 * hix2_h_bits2f(x_cur[ch]);
        if (pos >= 1u) {
            const float c1 = hix2_h_bits2f(base1[ch]) + hix2_h_bits2f(delta_row[num_groups + grp]);
            acc += c1 * hix2_h_bits2f(x_prev[ch]);
        }
        const uint64_t out_idx = static_cast<uint64_t>(row) * H + ch;
        if (args.out_is_f32 != 0u) {
            reinterpret_cast<G_PTR(float)>(args.out_va)[out_idx] = acc;
        } else {
            reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[out_idx] = hix2_f2h_sat_bits(acc);
        }
    }
}

// ---------------------------------------------------------------------------
// 8. Context K/V Prep: k_norm -> NeoX RoPE(128) -> paged sliding-window KV
//    Grid: (m_tokens, num_kv_heads, 1), Block: (64, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(64)
void hix2_dflash2_ctx_kv_prep_f16(Hix2Dflash2CtxKvPrepArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t kh = static_cast<uint32_t>(blockIdx.y);
    if (t >= args.m_tokens || kh >= args.num_kv_heads || args.head_dim != 128u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const int wave = static_cast<int>(tid >> 5);
    const int lane = static_cast<int>(tid & 31u);
    const uint32_t pos = args.pos_start + t;
    const uint32_t idx0 = tid;
    const uint32_t idx1 = tid + 64u;

    __shared__ float s_red[2];

    const uint64_t kv_in_off = (static_cast<uint64_t>(t) * args.num_kv_heads + kh) * 128u;
    G_CPTR(uint16_t) k_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.k_in_va) + kv_in_off;
    G_CPTR(uint16_t) v_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.v_in_va) + kv_in_off;
    G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(args.k_norm_w_va);
    G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(args.block_table_va);

    const float x0 = hix2_h_bits2f(k_ptr[idx0]);
    const float x1 = hix2_h_bits2f(k_ptr[idx1]);
    const float inv_rms = rsqrtf(dflash2_block_sum_64_f32(x0 * x0 + x1 * x1, wave, lane, s_red) / 128.0f + args.eps);
    float r0 = hix2_round_f16_f((x0 * inv_rms) * hix2_h_bits2f(nw[idx0]));
    float r1 = hix2_round_f16_f((x1 * inv_rms) * hix2_h_bits2f(nw[idx1]));
    hix2_apply_partial_neox_rope_128(tid, pos, 128u, args.rope_theta, r0, r1);

    const uint32_t eff_pos = (args.window_size > 0u) ? (pos & (args.window_size - 1u)) : pos;
    const uint32_t blk = blk_tbl[eff_pos / args.block_size];
    const uint32_t slot = eff_pos % args.block_size;
    const uint64_t pool_stride = static_cast<uint64_t>(args.num_kv_heads) * args.block_size * 128u;
    const uint64_t dst_off = static_cast<uint64_t>(blk) * 2u * pool_stride +
                             (static_cast<uint64_t>(kh) * args.block_size + slot) * 128u;
    G_PTR(uint16_t) k_dst = reinterpret_cast<G_PTR(uint16_t)>(args.kv_pool_va) + dst_off;
    G_PTR(uint16_t) v_dst = k_dst + pool_stride;

    k_dst[idx0] = hix2_f2h_sat_bits(r0);
    k_dst[idx1] = hix2_f2h_sat_bits(r1);
    v_dst[idx0] = v_ptr[idx0];
    v_dst[idx1] = v_ptr[idx1];
}

// ---------------------------------------------------------------------------
// 9. Query Q/K/V Prep: q_norm/k_norm -> NeoX RoPE(128) -> q_out + paged KV
//    Grid: (m_tokens, num_q_heads + num_kv_heads, 1), Block: (64, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(64)
void hix2_dflash2_qk_prep_f16(Hix2Dflash2QkPrepArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t by = static_cast<uint32_t>(blockIdx.y);
    if (t >= args.m_tokens || by >= (args.num_q_heads + args.num_kv_heads) || args.head_dim != 128u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const int wave = static_cast<int>(tid >> 5);
    const int lane = static_cast<int>(tid & 31u);
    const uint32_t pos = args.pos_start + t;
    const uint32_t idx0 = tid;
    const uint32_t idx1 = tid + 64u;

    __shared__ float s_red[2];

    if (by < args.num_q_heads) {
        const uint32_t h = by;
        const uint64_t q_off = (static_cast<uint64_t>(t) * args.num_q_heads + h) * 128u;
        G_CPTR(uint16_t) q_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.q_in_va) + q_off;
        G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(args.q_norm_w_va);
        G_PTR(uint16_t) q_out = reinterpret_cast<G_PTR(uint16_t)>(args.q_out_va) + q_off;

        const float x0 = hix2_h_bits2f(q_ptr[idx0]);
        const float x1 = hix2_h_bits2f(q_ptr[idx1]);
        const float inv_rms = rsqrtf(dflash2_block_sum_64_f32(x0 * x0 + x1 * x1, wave, lane, s_red) / 128.0f + args.eps);
        float r0 = hix2_round_f16_f((x0 * inv_rms) * hix2_h_bits2f(nw[idx0]));
        float r1 = hix2_round_f16_f((x1 * inv_rms) * hix2_h_bits2f(nw[idx1]));
        hix2_apply_partial_neox_rope_128(tid, pos, 128u, args.rope_theta, r0, r1);
        q_out[idx0] = hix2_f2h_sat_bits(r0);
        q_out[idx1] = hix2_f2h_sat_bits(r1);
    } else {
        const uint32_t kh = by - args.num_q_heads;
        const uint64_t kv_in_off = (static_cast<uint64_t>(t) * args.num_kv_heads + kh) * 128u;
        G_CPTR(uint16_t) k_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.k_in_va) + kv_in_off;
        G_CPTR(uint16_t) v_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.v_in_va) + kv_in_off;
        G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(args.k_norm_w_va);
        G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(args.block_table_va);

        const float x0 = hix2_h_bits2f(k_ptr[idx0]);
        const float x1 = hix2_h_bits2f(k_ptr[idx1]);
        const float inv_rms = rsqrtf(dflash2_block_sum_64_f32(x0 * x0 + x1 * x1, wave, lane, s_red) / 128.0f + args.eps);
        float r0 = hix2_round_f16_f((x0 * inv_rms) * hix2_h_bits2f(nw[idx0]));
        float r1 = hix2_round_f16_f((x1 * inv_rms) * hix2_h_bits2f(nw[idx1]));
        hix2_apply_partial_neox_rope_128(tid, pos, 128u, args.rope_theta, r0, r1);

        const uint32_t eff_pos = (args.window_size > 0u) ? (pos & (args.window_size - 1u)) : pos;
        const uint32_t blk = blk_tbl[eff_pos / args.block_size];
        const uint32_t slot = eff_pos % args.block_size;
        const uint64_t pool_stride = static_cast<uint64_t>(args.num_kv_heads) * args.block_size * 128u;
        const uint64_t dst_off = static_cast<uint64_t>(blk) * 2u * pool_stride +
                                 (static_cast<uint64_t>(kh) * args.block_size + slot) * 128u;
        G_PTR(uint16_t) k_dst = reinterpret_cast<G_PTR(uint16_t)>(args.kv_pool_va) + dst_off;
        G_PTR(uint16_t) v_dst = k_dst + pool_stride;

        k_dst[idx0] = hix2_f2h_sat_bits(r0);
        k_dst[idx1] = hix2_f2h_sat_bits(r1);
        v_dst[idx0] = v_ptr[idx0];
        v_dst[idx1] = v_ptr[idx1];
    }
}

// ---------------------------------------------------------------------------
// 10. Wave32 GQA Paged Attention (sliding window, causal/non-causal, D=128)
//     Grid: (m_tokens, num_q_heads, 1), Block: (32, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32)
void hix2_dflash2_attn_f16(Hix2Dflash2AttnArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t h = static_cast<uint32_t>(blockIdx.y);
    if (t >= args.m_tokens || h >= args.num_q_heads || args.head_dim != 128u) return;

    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    const uint32_t gqa_ratio = args.num_q_heads / args.num_kv_heads;
    const uint32_t kh = h / gqa_ratio;
    const uint32_t q_pos = args.pos_start + t;
    const uint32_t kp_end = (args.is_causal != 0u) ? (q_pos + 1u) : (args.pos_start + args.m_tokens);
    const uint32_t kp_start = (args.window_size > 0u && kp_end > args.window_size)
        ? (kp_end - args.window_size)
        : 0u;

    const uint64_t q_off = (static_cast<uint64_t>(t) * args.num_q_heads + h) * 128u + lane * 4u;
    const uint2 q2 = *reinterpret_cast<G_CPTR(uint2)>(reinterpret_cast<G_CPTR(uint16_t)>(args.q_va) + q_off);
    G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(args.block_table_va);
    G_CPTR(uint16_t) kv_pool = reinterpret_cast<G_CPTR(uint16_t)>(args.kv_pool_va);
    const uint64_t pool_stride = static_cast<uint64_t>(args.num_kv_heads) * args.block_size * 128u;

    float m_i_log2 = -1.0e30f;
    float l_i = 0.0f;
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (uint32_t kp = kp_start; kp < kp_end; ++kp) {
        const uint32_t eff_kp = (args.window_size > 0u) ? (kp & (args.window_size - 1u)) : kp;
        const uint32_t blk = blk_tbl[eff_kp / args.block_size];
        const uint32_t slot = eff_kp % args.block_size;
        const uint64_t kv_off = static_cast<uint64_t>(blk) * 2u * pool_stride +
                                (static_cast<uint64_t>(kh) * args.block_size + slot) * 128u + lane * 4u;
        const uint2 k2 = *reinterpret_cast<G_CPTR(uint2)>(kv_pool + kv_off);
        const uint2 v2 = *reinterpret_cast<G_CPTR(uint2)>(kv_pool + kv_off + pool_stride);

        float dot = hix2_dot2_u32(q2.x, k2.x, 0.0f);
        dot = hix2_dot2_u32(q2.y, k2.y, dot);
        const float score_l2 = (hix2_wave_sum_f32(dot) * args.attn_scale) * HIX2_LOG2E;

        const float new_m = fmaxf(m_i_log2, score_l2);
        const float alpha = hw_exp2_f32(m_i_log2 - new_m);
        const float w = hw_exp2_f32(score_l2 - new_m);
        float v0, v1, v2f, v3;
        hix2_unpack_h2_word(v2.x, v0, v1);
        hix2_unpack_h2_word(v2.y, v2f, v3);
        acc[0] = acc[0] * alpha + w * v0;
        acc[1] = acc[1] * alpha + w * v1;
        acc[2] = acc[2] * alpha + w * v2f;
        acc[3] = acc[3] * alpha + w * v3;
        l_i = l_i * alpha + w;
        m_i_log2 = new_m;
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    uint2 out2;
    out2.x = hix2_pack_h2_sat_bits(acc[0] * inv_l, acc[1] * inv_l);
    out2.y = hix2_pack_h2_sat_bits(acc[2] * inv_l, acc[3] * inv_l);
    *reinterpret_cast<G_PTR(uint2)>(reinterpret_cast<G_PTR(uint16_t)>(args.out_va) + q_off) = out2;
}

// ---------------------------------------------------------------------------
// 11. SwiGLU: out[i] = silu(gate[i]) * up[i]
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_dflash2_swiglu_f16(Hix2Dflash2SwigluArgs args) {
    const uint32_t i = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (i >= args.n_elems) return;
    const float g = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.gate_va)[i]);
    const float u = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.up_va)[i]);
    reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[i] = hix2_f2h_sat_bits(dflash2_silu_f32(g) * u);
}

// ---------------------------------------------------------------------------
// 12a. Top-K (K <= 16) Part Reduction over f32 logits
//      Grid: (num_parts, num_steps, 1), Block: (256, 1, 1)
//      Requires chunk_size = ceil(vocab_size / num_parts) <= 2048.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_dflash2_topk16_part_f32(Hix2Dflash2TopkArgs args) {
    __shared__ float s_val[2048];
    __shared__ float s_red_v[8];
    __shared__ uint32_t s_red_i[8];

    const uint32_t part = static_cast<uint32_t>(blockIdx.x);
    const uint32_t step = static_cast<uint32_t>(blockIdx.y);
    if (part >= args.num_parts || step >= args.num_steps) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t chunk = (args.vocab_size + args.num_parts - 1u) / args.num_parts;
    const uint32_t lo = part * chunk;
    const uint32_t hi = (lo + chunk < args.vocab_size) ? (lo + chunk) : args.vocab_size;
    const uint32_t len = (hi > lo) ? (hi - lo) : 0u;
    if (len > 2048u) return;

    G_CPTR(float) row = reinterpret_cast<G_CPTR(float)>(args.logits_va) + static_cast<uint64_t>(step) * args.vocab_size;
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        float v = -1.0e38f;
        if (i < len) {
            v = row[lo + i] * args.output_multiplier;
            if (args.softcap > 0.0f) {
                v = args.softcap * dflash2_tanh_f32(v / args.softcap);
            }
        }
        s_val[i] = v;
    }
    __syncthreads();

    const uint64_t out_base = (static_cast<uint64_t>(step) * args.num_parts + part) * args.top_k;
    G_PTR(float) p_val = reinterpret_cast<G_PTR(float)>(args.part_val_va) + out_base;
    G_PTR(uint32_t) p_idx = reinterpret_cast<G_PTR(uint32_t)>(args.part_idx_va) + out_base;

    for (uint32_t k = 0u; k < args.top_k; ++k) {
        float best_v = -1.0e38f;
        uint32_t best_li = 0u;
        for (uint32_t i = tid; i < len; i += 256u) {
            const float v = s_val[i];
            if (v > best_v) {
                best_v = v;
                best_li = i;
            }
        }
        const float wmax = hix2_wave_max_f32(best_v);
        const bool is_cand = (best_v == wmax);
        uint32_t win_li = 0xFFFFFFFFu;
        if (is_cand) win_li = best_li;
        win_li = min(win_li, hix2_shfl_xor_u32<16>(win_li));
        win_li = min(win_li, hix2_shfl_xor_u32<8>(win_li));
        win_li = min(win_li, hix2_shfl_xor_u32<4>(win_li));
        win_li = min(win_li, hix2_shfl_xor_u32<2>(win_li));
        win_li = min(win_li, hix2_shfl_xor_u32<1>(win_li));
        if (lane == 0u) {
            s_red_v[wave] = wmax;
            s_red_i[wave] = win_li;
        }
        __syncthreads();
        if (tid == 0u) {
            float gv = s_red_v[0];
            uint32_t gli = s_red_i[0];
            for (int w = 1; w < 8; ++w) {
                if (s_red_v[w] > gv || (s_red_v[w] == gv && s_red_i[w] < gli)) {
                    gv = s_red_v[w];
                    gli = s_red_i[w];
                }
            }
            if (gli < len) {
                p_val[k] = gv;
                p_idx[k] = lo + gli;
                s_val[gli] = -1.0e38f;
            } else {
                p_val[k] = -1.0e38f;
                p_idx[k] = 0u;
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 12b. Top-K Final Merge (num_parts * top_k <= 4096)
//      Grid: (1, num_steps, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_dflash2_topk16_final_f32(Hix2Dflash2TopkArgs args) {
    __shared__ float s_val[4096];
    __shared__ uint32_t s_idx[4096];
    __shared__ float s_red_v[8];
    __shared__ uint32_t s_red_i[8];

    const uint32_t step = static_cast<uint32_t>(blockIdx.y);
    if (step >= args.num_steps) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t total = args.num_parts * args.top_k;
    if (total > 4096u) return;

    const uint64_t in_base = static_cast<uint64_t>(step) * total;
    G_CPTR(float) p_val = reinterpret_cast<G_CPTR(float)>(args.part_val_va) + in_base;
    G_CPTR(uint32_t) p_idx = reinterpret_cast<G_CPTR(uint32_t)>(args.part_idx_va) + in_base;
    for (uint32_t i = tid; i < total; i += 256u) {
        s_val[i] = p_val[i];
        s_idx[i] = p_idx[i];
    }
    __syncthreads();

    const uint64_t out_base = static_cast<uint64_t>(step) * args.top_k;
    G_PTR(uint32_t) o_ids = reinterpret_cast<G_PTR(uint32_t)>(args.out_ids_va) + out_base;
    G_PTR(float) o_vals = reinterpret_cast<G_PTR(float)>(args.out_vals_va) + out_base;

    for (uint32_t k = 0u; k < args.top_k; ++k) {
        float best_v = -1.0e38f;
        uint32_t best_pos = 0xFFFFFFFFu;
        uint32_t best_tok = 0xFFFFFFFFu;
        for (uint32_t i = tid; i < total; i += 256u) {
            const float v = s_val[i];
            const uint32_t tk = s_idx[i];
            if (v > best_v || (v == best_v && tk < best_tok)) {
                best_v = v;
                best_pos = i;
                best_tok = tk;
            }
        }
        const float wmax = hix2_wave_max_f32(best_v);
        uint32_t cand_tok = (best_v == wmax) ? best_tok : 0xFFFFFFFFu;
        uint32_t win_tok = cand_tok;
        win_tok = min(win_tok, hix2_shfl_xor_u32<16>(win_tok));
        win_tok = min(win_tok, hix2_shfl_xor_u32<8>(win_tok));
        win_tok = min(win_tok, hix2_shfl_xor_u32<4>(win_tok));
        win_tok = min(win_tok, hix2_shfl_xor_u32<2>(win_tok));
        win_tok = min(win_tok, hix2_shfl_xor_u32<1>(win_tok));
        uint32_t win_pos = (cand_tok == win_tok && best_v == wmax) ? best_pos : 0xFFFFFFFFu;
        win_pos = min(win_pos, hix2_shfl_xor_u32<16>(win_pos));
        win_pos = min(win_pos, hix2_shfl_xor_u32<8>(win_pos));
        win_pos = min(win_pos, hix2_shfl_xor_u32<4>(win_pos));
        win_pos = min(win_pos, hix2_shfl_xor_u32<2>(win_pos));
        win_pos = min(win_pos, hix2_shfl_xor_u32<1>(win_pos));
        if (lane == 0u) {
            s_red_v[wave] = wmax;
            s_red_i[wave] = win_pos;
        }
        __syncthreads();
        if (tid == 0u) {
            float gv = s_red_v[0];
            uint32_t gpos = s_red_i[0];
            uint32_t gtok = (gpos < total) ? s_idx[gpos] : 0xFFFFFFFFu;
            for (int w = 1; w < 8; ++w) {
                const uint32_t wp = s_red_i[w];
                const uint32_t wt = (wp < total) ? s_idx[wp] : 0xFFFFFFFFu;
                if (s_red_v[w] > gv || (s_red_v[w] == gv && wt < gtok)) {
                    gv = s_red_v[w];
                    gpos = wp;
                    gtok = wt;
                }
            }
            if (gpos < total) {
                o_vals[k] = gv;
                o_ids[k] = gtok;
                s_val[gpos] = -1.0e38f;
            } else {
                o_vals[k] = -1.0e38f;
                o_ids[k] = 0u;
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 13. Candidate Selector Edge Scoring (FP32 accumulation, FP16 or W8 codebooks)
//     Grid: (num_steps, 1, 1), Block: (256, 1, 1)
//     Supports top_k <= 16, rank <= 256.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_dflash2_score_edges_f32(Hix2Dflash2ScoreEdgesArgs args) {
    __shared__ float s_pred_w[16][260];
    __shared__ float s_succ[16][260];
    __shared__ float s_h[256];
    __shared__ float s_unary[16];
    __shared__ uint32_t s_prev[16];
    __shared__ uint32_t s_cand[16];

    const uint32_t step = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    if (step >= args.num_steps || args.top_k > 16u || args.rank > 256u) return;

    G_CPTR(uint32_t) cand_ids = reinterpret_cast<G_CPTR(uint32_t)>(args.cand_ids_va);
    G_CPTR(float) unary = reinterpret_cast<G_CPTR(float)>(args.unary_va);
    G_CPTR(uint16_t) hidden = reinterpret_cast<G_CPTR(uint16_t)>(args.hidden_va) + static_cast<uint64_t>(step) * args.rank;

    if (tid < args.rank) {
        s_h[tid] = hix2_h_bits2f(hidden[tid]);
    }
    if (tid < args.top_k) {
        const uint64_t pos = static_cast<uint64_t>(step) * args.top_k + tid;
        s_cand[tid] = cand_ids[pos];
        s_unary[tid] = unary[pos];
        if (step == 0u) {
            const uint32_t anc = (args.anchor_tok < args.vocab_size) ? args.anchor_tok : (args.vocab_size - 1u);
            s_prev[tid] = anc;
        } else {
            s_prev[tid] = cand_ids[static_cast<uint64_t>(step - 1u) * args.top_k + tid];
        }
    }
    __syncthreads();

    const uint32_t r = tid;
    if (r < args.rank) {
        const float hr = s_h[r];
        if (args.pred_scale_va != 0ull) {
            G_CPTR(uint8_t) pcb = reinterpret_cast<G_CPTR(uint8_t)>(args.pred_cb_va);
            G_CPTR(float) psc = reinterpret_cast<G_CPTR(float)>(args.pred_scale_va);
            G_CPTR(uint8_t) scb = reinterpret_cast<G_CPTR(uint8_t)>(args.succ_cb_va);
            G_CPTR(float) ssc = reinterpret_cast<G_CPTR(float)>(args.succ_scale_va);
            for (uint32_t i = 0u; i < args.top_k; ++i) {
                const uint32_t pid = (s_prev[i] < args.vocab_size) ? s_prev[i] : (args.vocab_size - 1u);
                const uint32_t cid = (s_cand[i] < args.vocab_size) ? s_cand[i] : (args.vocab_size - 1u);
                const float pv = (static_cast<float>(static_cast<int32_t>(pcb[static_cast<uint64_t>(pid) * args.rank + r]) - 128)) * psc[pid];
                const float sv = (static_cast<float>(static_cast<int32_t>(scb[static_cast<uint64_t>(cid) * args.rank + r]) - 128)) * ssc[cid];
                s_pred_w[i][r] = pv * hr;
                s_succ[i][r] = sv;
            }
        } else {
            G_CPTR(uint16_t) pcb = reinterpret_cast<G_CPTR(uint16_t)>(args.pred_cb_va);
            G_CPTR(uint16_t) scb = reinterpret_cast<G_CPTR(uint16_t)>(args.succ_cb_va);
            for (uint32_t i = 0u; i < args.top_k; ++i) {
                const uint32_t pid = (s_prev[i] < args.vocab_size) ? s_prev[i] : (args.vocab_size - 1u);
                const uint32_t cid = (s_cand[i] < args.vocab_size) ? s_cand[i] : (args.vocab_size - 1u);
                const float pv = hix2_h_bits2f(pcb[static_cast<uint64_t>(pid) * args.rank + r]);
                const float sv = hix2_h_bits2f(scb[static_cast<uint64_t>(cid) * args.rank + r]);
                s_pred_w[i][r] = pv * hr;
                s_succ[i][r] = sv;
            }
        }
    }
    __syncthreads();

    const uint32_t p = tid >> 4;
    const uint32_t c = tid & 15u;
    if (p < args.top_k && c < args.top_k) {
        float acc = s_unary[c];
        for (uint32_t k = 0u; k < args.rank; ++k) {
            acc = fmaf(s_pred_w[p][k], s_succ[c][k], acc);
        }
        reinterpret_cast<G_PTR(float)>(args.out_scores_va)[
            (static_cast<uint64_t>(step) * args.top_k + p) * args.top_k + c] = acc;
    }
}

// ---------------------------------------------------------------------------
// 14. Greedy Selector Path Walk (Wave32)
//     Grid: (1, 1, 1), Block: (32, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32)
void hix2_dflash2_selector_walk(Hix2Dflash2SelectorWalkArgs args) {
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    G_CPTR(float) scores = reinterpret_cast<G_CPTR(float)>(args.scores_va);
    G_CPTR(uint32_t) cand_ids = reinterpret_cast<G_CPTR(uint32_t)>(args.cand_ids_va);
    G_PTR(uint32_t) out_tokens = reinterpret_cast<G_PTR(uint32_t)>(args.out_tokens_va);
    G_PTR(float) out_realized = reinterpret_cast<G_PTR(float)>(args.out_realized_va);

    uint32_t prev = 0u;
    for (uint32_t step = 0u; step < args.num_steps; ++step) {
        const uint64_t sbase = (static_cast<uint64_t>(step) * args.top_k + prev) * args.top_k;
        const float sv = (lane < args.top_k) ? scores[sbase + lane] : -1.0e38f;
        if (lane < args.top_k && args.out_realized_va != 0ull) {
            out_realized[static_cast<uint64_t>(step) * args.top_k + lane] = sv;
        }
        const float wmax = hix2_wave_max_f32(sv);
        uint32_t cand_i = (lane < args.top_k && sv == wmax) ? lane : 0xFFFFFFFFu;
        cand_i = min(cand_i, hix2_shfl_xor_u32<16>(cand_i));
        cand_i = min(cand_i, hix2_shfl_xor_u32<8>(cand_i));
        cand_i = min(cand_i, hix2_shfl_xor_u32<4>(cand_i));
        cand_i = min(cand_i, hix2_shfl_xor_u32<2>(cand_i));
        cand_i = min(cand_i, hix2_shfl_xor_u32<1>(cand_i));
        if (cand_i >= args.top_k) cand_i = 0u;
        if (lane == 0u) {
            out_tokens[step] = cand_ids[static_cast<uint64_t>(step) * args.top_k + cand_i];
        }
        prev = cand_i;
    }
}
