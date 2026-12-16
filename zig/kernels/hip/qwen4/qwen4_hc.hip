#include "hix2_abi.h"
#include "hix2_hi2_v5.h"
#include "hix2_dense_gemm.h"

using v2u32 = uint32_t __attribute__((ext_vector_type(2)));

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_hc_expand_f16(Hix2Qwen4HcExpandArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t c = static_cast<uint32_t>(blockIdx.y);
    if (t >= args.m_tokens || c >= args.hc_count) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    if ((H & 7u) == 0u && ((args.x_va | args.out_va) & 15ull) == 0ull) {
        const uint32_t nv4 = H >> 3;
        G_CPTR(uint4) src4 = reinterpret_cast<G_CPTR(uint4)>(
            reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(t) * H);
        G_PTR(uint4) dst4 = reinterpret_cast<G_PTR(uint4)>(
            reinterpret_cast<G_PTR(uint16_t)>(args.out_va) + (static_cast<uint64_t>(t) * args.hc_count + c) * H);
        for (uint32_t i = tid; i < nv4; i += 256u) {
            dst4[i] = src4[i];
        }
        return;
    }
    G_CPTR(uint16_t) src = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(t) * H;
    G_PTR(uint16_t) dst = reinterpret_cast<G_PTR(uint16_t)>(args.out_va) +
                          (static_cast<uint64_t>(t) * args.hc_count + c) * H;
    for (uint32_t i = tid; i < H; i += 256u) {
        dst[i] = src[i];
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_hc_norm_f16(Hix2Qwen4HcNormArgs args) {
    __shared__ float lds_red[8];
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t c = static_cast<uint32_t>(blockIdx.y);
    if (t >= args.m_tokens || c >= args.hc_count) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    const uint64_t stream_off = (static_cast<uint64_t>(t) * args.hc_count + c) * H;
    const uint64_t w_off = static_cast<uint64_t>(c) * H;

    G_CPTR(uint16_t) x = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + stream_off;
    G_CPTR(uint16_t) w = reinterpret_cast<G_CPTR(uint16_t)>(args.weight_va) + w_off;
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(args.out_va) + stream_off;

    if ((H & 7u) == 0u && ((args.x_va | args.weight_va | args.out_va) & 15ull) == 0ull) {
        const uint32_t nv4 = H >> 3;
        if (nv4 <= 512u) {
            uint32_t xbw[2][4];
            float sq = 0.0f;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint32_t idx = tid + static_cast<uint32_t>(p) * 256u;
                if (idx < nv4) {
                    const uint4 x4 = reinterpret_cast<G_CPTR(uint4)>(x)[idx];
                    xbw[p][0] = x4.x;
                    xbw[p][1] = x4.y;
                    xbw[p][2] = x4.z;
                    xbw[p][3] = x4.w;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float f0, f1;
                        hix2_unpack_h2_word(xbw[p][k], f0, f1);
                        sq += f0 * f0 + f1 * f1;
                    }
                }
            }
            const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + args.eps);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint32_t idx = tid + static_cast<uint32_t>(p) * 256u;
                if (idx < nv4) {
                    const uint4 w4 = reinterpret_cast<G_CPTR(uint4)>(w)[idx];
                    const uint32_t ww[4] = { w4.x, w4.y, w4.z, w4.w };
                    uint32_t ow[4];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float x0, x1, w0, w1;
                        hix2_unpack_h2_word(xbw[p][k], x0, x1);
                        hix2_unpack_h2_word(ww[k], w0, w1);
                        ow[k] = hix2_pack_h2_bits(
                            (x0 * inv_rms) * (1.0f + w0),
                            (x1 * inv_rms) * (1.0f + w1));
                    }
                    reinterpret_cast<G_PTR(uint4)>(out)[idx] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
                }
            }
            return;
        }
        float sq = 0.0f;
        for (uint32_t idx = tid; idx < nv4; idx += 256u) {
            const uint4 x4 = reinterpret_cast<G_CPTR(uint4)>(x)[idx];
            const uint32_t words[4] = { x4.x, x4.y, x4.z, x4.w };
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float f0, f1;
                hix2_unpack_h2_word(words[k], f0, f1);
                sq += f0 * f0 + f1 * f1;
            }
        }
        const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + args.eps);
        for (uint32_t idx = tid; idx < nv4; idx += 256u) {
            const uint4 x4 = reinterpret_cast<G_CPTR(uint4)>(x)[idx];
            const uint4 w4 = reinterpret_cast<G_CPTR(uint4)>(w)[idx];
            const uint32_t xw[4] = { x4.x, x4.y, x4.z, x4.w };
            const uint32_t ww[4] = { w4.x, w4.y, w4.z, w4.w };
            uint32_t ow[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float x0, x1, w0, w1;
                hix2_unpack_h2_word(xw[k], x0, x1);
                hix2_unpack_h2_word(ww[k], w0, w1);
                ow[k] = hix2_pack_h2_bits(
                    (x0 * inv_rms) * (1.0f + w0),
                    (x1 * inv_rms) * (1.0f + w1));
            }
            reinterpret_cast<G_PTR(uint4)>(out)[idx] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
        return;
    }

    float sq = 0.0f;
    for (uint32_t i = tid; i < H; i += 256u) {
        const float v = hix2_h_bits2f(x[i]);
        sq += v * v;
    }
    const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + args.eps);

    for (uint32_t i = tid; i < H; i += 256u) {
        const float v = hix2_h_bits2f(x[i]);
        const float gw = 1.0f + hix2_h_bits2f(w[i]);
        out[i] = hix2_f2h_bits((v * inv_rms) * gw);
    }
}

__device__ __forceinline__ float qwen4_hc_silu_f32(float v) {
    return v / (1.0f + hw_exp2_f32(-v * HIX2_LOG2E));
}

__device__ __forceinline__ uint32_t qwen4_hc_silu_div_h2(uint32_t word, float inv_scale) {
    float v0, v1;
    hix2_unpack_h2_word(word, v0, v1);
    const float s0 = qwen4_hc_silu_f32(v0 * inv_scale);
    __builtin_amdgcn_sched_barrier(0);
    const float s1 = qwen4_hc_silu_f32(v1 * inv_scale);
    return hix2_pack_h2_bits(s0, s1);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_hc_silu_div_f16(Hix2Qwen4HcSiluDivArgs args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t D = args.dim;
    const float inv_sc = args.inv_scale;
    if (args.pad == 1u && (D & 7u) == 0u && (args.x_io_va & 15ull) == 0ull) {
        const uint64_t nv4 = (static_cast<uint64_t>(args.m_tokens) * D) >> 3;
        const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * 256ull + tid;
        if (gid < nv4) {
            G_PTR(uint4) x4_io = reinterpret_cast<G_PTR(uint4)>(args.x_io_va);
            uint4 xv = x4_io[gid];
            xv.x = qwen4_hc_silu_div_h2(xv.x, inv_sc);
            xv.y = qwen4_hc_silu_div_h2(xv.y, inv_sc);
            xv.z = qwen4_hc_silu_div_h2(xv.z, inv_sc);
            xv.w = qwen4_hc_silu_div_h2(xv.w, inv_sc);
            x4_io[gid] = xv;
        }
        return;
    }

    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens) return;

    G_PTR(uint16_t) x_io = reinterpret_cast<G_PTR(uint16_t)>(args.x_io_va) + static_cast<uint64_t>(t) * D;
    if ((D & 7u) == 0u && (args.x_io_va & 15ull) == 0ull) {
        G_PTR(uint4) x4_io = reinterpret_cast<G_PTR(uint4)>(x_io);
        const uint32_t nv4 = D >> 3;
        #pragma unroll 1
        for (uint32_t i = tid; i < nv4; i += 256u) {
            uint4 xv = x4_io[i];
            xv.x = qwen4_hc_silu_div_h2(xv.x, inv_sc);
            __builtin_amdgcn_sched_barrier(0);
            xv.y = qwen4_hc_silu_div_h2(xv.y, inv_sc);
            __builtin_amdgcn_sched_barrier(0);
            xv.z = qwen4_hc_silu_div_h2(xv.z, inv_sc);
            __builtin_amdgcn_sched_barrier(0);
            xv.w = qwen4_hc_silu_div_h2(xv.w, inv_sc);
            x4_io[i] = xv;
        }
        return;
    }
    #pragma unroll 1
    for (uint32_t i = tid; i < D; i += 256u) {
        const float v = hix2_h_bits2f(x_io[i]) * inv_sc;
        x_io[i] = hix2_f2h_bits(qwen4_hc_silu_f32(v));
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_hc_gate_mix_f16(Hix2Qwen4HcGateMixArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t i = static_cast<uint32_t>(blockIdx.y) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (t >= args.m_tokens || i >= args.hidden_size) return;

    const uint32_t H = args.hidden_size;
    const uint32_t HC = args.hc_count;
    G_CPTR(uint16_t) s_hat = reinterpret_cast<G_CPTR(uint16_t)>(args.s_hat_va) + static_cast<uint64_t>(t) * HC * H + i;
    G_CPTR(uint16_t) g_log = reinterpret_cast<G_CPTR(uint16_t)>(args.g_logits_va) + static_cast<uint64_t>(t) * HC * H + i;
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(args.out_va) + static_cast<uint64_t>(t) * H + i;

    float acc = 0.0f;
    for (uint32_t c = 0u; c < HC; ++c) {
        const uint64_t off = static_cast<uint64_t>(c) * H;
        const float gl = hix2_h_bits2f(g_log[off]);
        const float sig = 1.0f / (1.0f + hw_exp2_f32(-gl * HIX2_LOG2E));
        acc += sig * hix2_h_bits2f(s_hat[off]);
    }
    *out = hix2_f2h_bits(acc * args.inv_hc);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_hc_combine_f16(Hix2Qwen4HcCombineArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t c = static_cast<uint32_t>(blockIdx.y);
    if (t >= args.m_tokens || c >= args.hc_count) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    const uint32_t HC = args.hc_count;

    G_CPTR(uint16_t) inj = reinterpret_cast<G_CPTR(uint16_t)>(args.inj_logits_va) + static_cast<uint64_t>(t) * HC + c;
    const float inj_v = hix2_h_bits2f(*inj) * args.inv_hc;
    constexpr float kLog2E = 1.4426950408889634f;
    const float alpha = 2.0f / (1.0f + hw_exp2_f32(-inj_v * kLog2E));

    G_PTR(uint16_t) s_io = reinterpret_cast<G_PTR(uint16_t)>(args.s_io_va) +
                           (static_cast<uint64_t>(t) * HC + c) * H;
    G_CPTR(uint16_t) sub = reinterpret_cast<G_CPTR(uint16_t)>(args.sublayer_out_va) + static_cast<uint64_t>(t) * H;

    if ((H & 7u) == 0u && ((args.s_io_va | args.sublayer_out_va) & 15ull) == 0ull) {
        G_PTR(uint4) s4_io = reinterpret_cast<G_PTR(uint4)>(s_io);
        G_CPTR(uint4) sub4 = reinterpret_cast<G_CPTR(uint4)>(sub);
        const uint32_t nv4 = H >> 3;
        for (uint32_t i = tid; i < nv4; i += 256u) {
            const uint4 sv = s4_io[i];
            const uint4 av = sub4[i];
            const uint32_t sw[4] = { sv.x, sv.y, sv.z, sv.w };
            const uint32_t aw[4] = { av.x, av.y, av.z, av.w };
            uint32_t ow[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float c0, c1, a0, a1;
                hix2_unpack_h2_word(sw[k], c0, c1);
                hix2_unpack_h2_word(aw[k], a0, a1);
                ow[k] = hix2_pack_h2_bits(c0 + alpha * a0, c1 + alpha * a1);
            }
            s4_io[i] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
        return;
    }

    for (uint32_t i = tid; i < H; i += 256u) {
        const float cur = hix2_h_bits2f(s_io[i]);
        const float add = hix2_h_bits2f(sub[i]);
        s_io[i] = hix2_f2h_bits(cur + alpha * add);
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_hc_combine_norm_f16(Hix2Qwen4HcCombineNormArgs args) {
    __shared__ float lds_red[8][8];
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t HC = args.hc_count;
    if (t >= args.m_tokens || HC == 0u) return;

    const bool single_cta_all_hc = (static_cast<uint32_t>(gridDim.y) == 1u && HC > 1u);
    const uint32_t c_begin = single_cta_all_hc ? 0u : static_cast<uint32_t>(blockIdx.y);
    if (c_begin >= HC) return;
    const uint32_t c_end = single_cta_all_hc ? HC : (c_begin + 1u);

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t H = args.hidden_size;

    G_CPTR(uint16_t) inj_row = reinterpret_cast<G_CPTR(uint16_t)>(args.inj_logits_va) + static_cast<uint64_t>(t) * HC;
    float alpha_lane = 0.0f;
    if (single_cta_all_hc && HC <= 32u && lane < HC) {
        const float inj_v = hix2_h_bits2f(inj_row[lane]) * args.inv_hc;
        alpha_lane = 2.0f / (1.0f + hw_exp2_f32(-inj_v * HIX2_LOG2E));
    }
    auto get_alpha = [&](uint32_t c_idx) -> float {
        if (single_cta_all_hc && HC <= 32u) {
            return __shfl(alpha_lane, static_cast<int>(c_idx), HIX2_WAVE_SIZE);
        }
        const float inj_v = hix2_h_bits2f(inj_row[c_idx]) * args.inv_hc;
        return 2.0f / (1.0f + hw_exp2_f32(-inj_v * HIX2_LOG2E));
    };
    auto block_sum_256 = [&](float sq_local, uint32_t c_idx) -> float {
        const float wsum = hix2_wave_sum_f32(sq_local);
        const uint32_t slot = c_idx & 7u;
        if (lane == 0u) lds_red[slot][wave] = wsum;
        __syncthreads();
        return lds_red[slot][0] + lds_red[slot][1] + lds_red[slot][2] + lds_red[slot][3] +
               lds_red[slot][4] + lds_red[slot][5] + lds_red[slot][6] + lds_red[slot][7];
    };

    const uint64_t t_stream_base = static_cast<uint64_t>(t) * HC;
    G_CPTR(uint16_t) sub = reinterpret_cast<G_CPTR(uint16_t)>(args.sublayer_out_va) + static_cast<uint64_t>(t) * H;
    G_PTR(uint16_t) s_io_base = reinterpret_cast<G_PTR(uint16_t)>(args.s_io_va);
    G_CPTR(uint16_t) nw_base = reinterpret_cast<G_CPTR(uint16_t)>(args.norm_w_va);
    G_PTR(uint16_t) s_hat_base = reinterpret_cast<G_PTR(uint16_t)>(args.s_hat_out_va);

    if ((H & 7u) == 0u &&
        ((args.s_io_va | args.sublayer_out_va | args.norm_w_va | args.s_hat_out_va) & 15ull) == 0ull) {
        const uint32_t nv4 = H >> 3;
        G_CPTR(uint4) sub4 = reinterpret_cast<G_CPTR(uint4)>(sub);
        if (single_cta_all_hc && HC == 4u && nv4 <= 384u) {
            const uint32_t c = tid >> 6;
            const uint32_t lid = tid & 63u;
            const uint32_t sub_wave = (tid >> 5) & 1u;
            const float alpha = get_alpha(c);
            const uint64_t stream_off = (t_stream_base + c) * H;
            const uint64_t w_off = static_cast<uint64_t>(c) * H;
            G_PTR(uint4) s_io4 = reinterpret_cast<G_PTR(uint4)>(s_io_base + stream_off);
            G_CPTR(uint4) nw4 = reinterpret_cast<G_CPTR(uint4)>(nw_base + w_off);
            G_PTR(uint4) s_hat4 = reinterpret_cast<G_PTR(uint4)>(s_hat_base + stream_off);

            uint4 out_v[6];
            float sq_local = 0.0f;
            const uint32_t n_p = (nv4 + 63u) >> 6;
            #pragma unroll
            for (uint32_t p = 0u; p < 6u; ++p) {
                if (p < n_p && (lid + p * 64u) < nv4) {
                    out_v[p] = __builtin_bit_cast(uint4, __builtin_nontemporal_load(reinterpret_cast<G_CPTR(v4u32)>(s_io4 + (lid + p * 64u))));
                }
            }
            #pragma unroll
            for (uint32_t p = 0u; p < 6u; ++p) {
                const uint32_t idx = lid + p * 64u;
                if (idx < nv4) {
                    const uint4 sv = out_v[p];
                    const uint4 av = sub4[idx];
                    const uint32_t sw[4] = { sv.x, sv.y, sv.z, sv.w };
                    const uint32_t aw[4] = { av.x, av.y, av.z, av.w };
                    uint32_t ow[4];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float c0, c1, a0, a1;
                        hix2_unpack_h2_word(sw[k], c0, c1);
                        hix2_unpack_h2_word(aw[k], a0, a1);
                        ow[k] = hix2_pack_h2_bits(c0 + alpha * a0, c1 + alpha * a1);
                        sq_local = hix2_dot2_u32(ow[k], ow[k], sq_local);
                    }
                    out_v[p] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
                    __builtin_nontemporal_store(v4u32{ow[0], ow[1], ow[2], ow[3]}, reinterpret_cast<G_PTR(v4u32)>(s_io4 + idx));
                }
            }
            const float wsum = hix2_wave_sum_f32(sq_local);
            if (lane == 0u) lds_red[c][sub_wave] = wsum;
            __syncthreads();
            const float tot_sq = lds_red[c][0] + lds_red[c][1];
            const float inv_rms = rsqrtf(tot_sq / static_cast<float>(H) + args.eps);
            #pragma unroll
            for (uint32_t p = 0u; p < 6u; ++p) {
                const uint32_t idx = lid + p * 64u;
                if (idx < nv4) {
                    const uint4 nw_v = nw4[idx];
                    const uint32_t sw[4] = { out_v[p].x, out_v[p].y, out_v[p].z, out_v[p].w };
                    const uint32_t nww[4] = { nw_v.x, nw_v.y, nw_v.z, nw_v.w };
                    uint32_t ow[4];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float f0, f1, w0, w1;
                        hix2_unpack_h2_word(sw[k], f0, f1);
                        hix2_unpack_h2_word(nww[k], w0, w1);
                        ow[k] = hix2_pack_h2_bits((f0 * inv_rms) * (1.0f + w0), (f1 * inv_rms) * (1.0f + w1));
                    }
                    s_hat4[idx] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
                }
            }
            return;
        }
        if ((c_end - c_begin) == 1u && nv4 <= 512u) {
            const uint32_t c = c_begin;
            const float alpha = get_alpha(c);
            const uint64_t stream_off = (t_stream_base + c) * H;
            const uint64_t w_off = static_cast<uint64_t>(c) * H;
            G_PTR(uint4) s_io4 = reinterpret_cast<G_PTR(uint4)>(s_io_base + stream_off);
            G_CPTR(uint4) nw4 = reinterpret_cast<G_CPTR(uint4)>(nw_base + w_off);
            G_PTR(uint4) s_hat4 = reinterpret_cast<G_PTR(uint4)>(s_hat_base + stream_off);
            uint4 out_p[2];
            float sq = 0.0f;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint32_t idx = tid + static_cast<uint32_t>(p) * 256u;
                if (idx < nv4) {
                    const uint4 sv = reinterpret_cast<G_CPTR(uint4)>(s_io4)[idx];
                    const uint4 av = sub4[idx];
                    const uint32_t sw[4] = { sv.x, sv.y, sv.z, sv.w };
                    const uint32_t aw[4] = { av.x, av.y, av.z, av.w };
                    uint32_t ow[4];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float c0, c1, a0, a1;
                        hix2_unpack_h2_word(sw[k], c0, c1);
                        hix2_unpack_h2_word(aw[k], a0, a1);
                        ow[k] = hix2_pack_h2_bits(c0 + alpha * a0, c1 + alpha * a1);
                        float f0, f1;
                        hix2_unpack_h2_word(ow[k], f0, f1);
                        sq += f0 * f0 + f1 * f1;
                    }
                    out_p[p] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
                    s_io4[idx] = out_p[p];
                }
            }
            const float inv_rms = rsqrtf(block_sum_256(sq, c) / static_cast<float>(H) + args.eps);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint32_t idx = tid + static_cast<uint32_t>(p) * 256u;
                if (idx < nv4) {
                    const uint4 nw_v = nw4[idx];
                    const uint32_t sw[4] = { out_p[p].x, out_p[p].y, out_p[p].z, out_p[p].w };
                    const uint32_t nww[4] = { nw_v.x, nw_v.y, nw_v.z, nw_v.w };
                    uint32_t ow[4];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float f0, f1, w0, w1;
                        hix2_unpack_h2_word(sw[k], f0, f1);
                        hix2_unpack_h2_word(nww[k], w0, w1);
                        ow[k] = hix2_pack_h2_bits((f0 * inv_rms) * (1.0f + w0), (f1 * inv_rms) * (1.0f + w1));
                    }
                    s_hat4[idx] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
                }
            }
            return;
        }

        for (uint32_t c = c_begin; c < c_end; ++c) {
            const float alpha = get_alpha(c);
            const uint64_t stream_off = (t_stream_base + c) * H;
            const uint64_t w_off = static_cast<uint64_t>(c) * H;
            G_PTR(uint4) s_io4 = reinterpret_cast<G_PTR(uint4)>(s_io_base + stream_off);
            G_CPTR(uint4) nw4 = reinterpret_cast<G_CPTR(uint4)>(nw_base + w_off);
            G_PTR(uint4) s_hat4 = reinterpret_cast<G_PTR(uint4)>(s_hat_base + stream_off);

            float sq = 0.0f;
            for (uint32_t idx = tid; idx < nv4; idx += 256u) {
                const uint4 sv = reinterpret_cast<G_CPTR(uint4)>(s_io4)[idx];
                const uint4 av = sub4[idx];
                const uint32_t sw[4] = { sv.x, sv.y, sv.z, sv.w };
                const uint32_t aw[4] = { av.x, av.y, av.z, av.w };
                uint32_t vw[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float c0, c1, a0, a1;
                    hix2_unpack_h2_word(sw[k], c0, c1);
                    hix2_unpack_h2_word(aw[k], a0, a1);
                    vw[k] = hix2_pack_h2_bits(c0 + alpha * a0, c1 + alpha * a1);
                    float f0, f1;
                    hix2_unpack_h2_word(vw[k], f0, f1);
                    sq += f0 * f0 + f1 * f1;
                }
                s_io4[idx] = make_uint4(vw[0], vw[1], vw[2], vw[3]);
            }
            const float inv_rms = rsqrtf(block_sum_256(sq, c) / static_cast<float>(H) + args.eps);
            for (uint32_t idx = tid; idx < nv4; idx += 256u) {
                const uint4 sv = reinterpret_cast<G_CPTR(uint4)>(s_io4)[idx];
                const uint4 nw_v = nw4[idx];
                const uint32_t sw[4] = { sv.x, sv.y, sv.z, sv.w };
                const uint32_t nww[4] = { nw_v.x, nw_v.y, nw_v.z, nw_v.w };
                uint32_t ow[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float f0, f1, w0, w1;
                    hix2_unpack_h2_word(sw[k], f0, f1);
                    hix2_unpack_h2_word(nww[k], w0, w1);
                    ow[k] = hix2_pack_h2_bits((f0 * inv_rms) * (1.0f + w0), (f1 * inv_rms) * (1.0f + w1));
                }
                s_hat4[idx] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
            }
        }
        return;
    }

    if ((H & 1u) == 0u &&
        ((args.s_io_va | args.sublayer_out_va | args.norm_w_va | args.s_hat_out_va) & 3ull) == 0ull) {
        const uint32_t nv2 = H >> 1;
        G_CPTR(uint32_t) sub2 = reinterpret_cast<G_CPTR(uint32_t)>(sub);
        for (uint32_t c = c_begin; c < c_end; ++c) {
            const float alpha = get_alpha(c);
            const uint64_t stream_off = (t_stream_base + c) * H;
            const uint64_t w_off = static_cast<uint64_t>(c) * H;
            G_PTR(uint32_t) s_io2 = reinterpret_cast<G_PTR(uint32_t)>(s_io_base + stream_off);
            G_CPTR(uint32_t) nw2 = reinterpret_cast<G_CPTR(uint32_t)>(nw_base + w_off);
            G_PTR(uint32_t) s_hat2 = reinterpret_cast<G_PTR(uint32_t)>(s_hat_base + stream_off);

            float sq = 0.0f;
            for (uint32_t idx = tid; idx < nv2; idx += 256u) {
                float c0, c1, a0, a1;
                hix2_unpack_h2_word(reinterpret_cast<G_CPTR(uint32_t)>(s_io2)[idx], c0, c1);
                hix2_unpack_h2_word(sub2[idx], a0, a1);
                const uint32_t vw = hix2_pack_h2_bits(c0 + alpha * a0, c1 + alpha * a1);
                s_io2[idx] = vw;
                float f0, f1;
                hix2_unpack_h2_word(vw, f0, f1);
                sq += f0 * f0 + f1 * f1;
            }
            const float inv_rms = rsqrtf(block_sum_256(sq, c) / static_cast<float>(H) + args.eps);
            for (uint32_t idx = tid; idx < nv2; idx += 256u) {
                float f0, f1, w0, w1;
                hix2_unpack_h2_word(reinterpret_cast<G_CPTR(uint32_t)>(s_io2)[idx], f0, f1);
                hix2_unpack_h2_word(nw2[idx], w0, w1);
                s_hat2[idx] = hix2_pack_h2_bits((f0 * inv_rms) * (1.0f + w0), (f1 * inv_rms) * (1.0f + w1));
            }
        }
        return;
    }

    for (uint32_t c = c_begin; c < c_end; ++c) {
        const float alpha = get_alpha(c);
        const uint64_t stream_off = (t_stream_base + c) * H;
        const uint64_t w_off = static_cast<uint64_t>(c) * H;
        G_PTR(uint16_t) s_io = s_io_base + stream_off;
        G_CPTR(uint16_t) nw = nw_base + w_off;
        G_PTR(uint16_t) s_hat = s_hat_base + stream_off;

        float sq = 0.0f;
        for (uint32_t i = tid; i < H; i += 256u) {
            const uint16_t vb = hix2_f2h_bits(hix2_h_bits2f(s_io[i]) + alpha * hix2_h_bits2f(sub[i]));
            s_io[i] = vb;
            const float v = hix2_h_bits2f(vb);
            sq += v * v;
        }
        const float inv_rms = rsqrtf(block_sum_256(sq, c) / static_cast<float>(H) + args.eps);
        for (uint32_t i = tid; i < H; i += 256u) {
            const float v = hix2_h_bits2f(s_io[i]);
            s_hat[i] = hix2_f2h_bits((v * inv_rms) * (1.0f + hix2_h_bits2f(nw[i])));
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_hc_combine_norm_quant_inj_f16(Hix2Qwen4HcCombineNormQuantInjArgs args) {
    __shared__ float lds_red[4][2];
    __shared__ float lds_max[8];
    __shared__ float lds_inj[4][8];
    __shared__ float lds_sq1[8];
    __shared__ float lds_inv_rms[4];

    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t HC = args.hc_count;
    const uint32_t H = args.hidden_size;
    if (t >= args.m_tokens || HC == 0u || HC > 4u || H == 0u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const bool do_inj = (args.next_inj_w_va != 0ull && args.next_hc_inj_out_va != 0ull);

    G_CPTR(uint16_t) inj_row = reinterpret_cast<G_CPTR(uint16_t)>(args.inj_logits_va) + static_cast<uint64_t>(t) * HC;
    float alpha_lane = 0.0f;
    if (lane < HC) {
        const float inj_v = hix2_h_bits2f(inj_row[lane]) * args.inv_hc;
        alpha_lane = 2.0f / (1.0f + hw_exp2_f32(-inj_v * HIX2_LOG2E));
    }
    auto get_alpha = [&](uint32_t c_idx) -> float {
        return __shfl(alpha_lane, static_cast<int>(c_idx), HIX2_WAVE_SIZE);
    };

    const uint64_t t_stream_base = static_cast<uint64_t>(t) * HC;
    G_CPTR(uint16_t) sub = reinterpret_cast<G_CPTR(uint16_t)>(args.sublayer_out_va) + static_cast<uint64_t>(t) * H;
    G_PTR(uint16_t) s_io_base = reinterpret_cast<G_PTR(uint16_t)>(args.s_io_va);
    G_CPTR(uint16_t) nw_base = reinterpret_cast<G_CPTR(uint16_t)>(args.norm_w_va);
    G_PTR(uint16_t) s_hat_base = reinterpret_cast<G_PTR(uint16_t)>(args.s_hat_out_va);
    G_PTR(int8_t) s_hat_i8_base = reinterpret_cast<G_PTR(int8_t)>(args.s_hat_i8_out_va);
    const bool write_shat = (args.s_hat_out_va != 0ull);

    const bool can_fast = (HC == 4u) && (H <= 2560u) && ((H & 7u) == 0u) &&
                          (((args.s_io_va | args.sublayer_out_va | args.norm_w_va | args.s_hat_out_va) & 15ull) == 0ull) &&
                          ((args.s_hat_i8_out_va & 7ull) == 0ull) &&
                          (!do_inj || ((args.next_inj_w_va & 15ull) == 0ull));

    if (can_fast) {
        const uint32_t nv4 = H >> 3;
        const uint32_t c = tid >> 6;
        const uint32_t lid = tid & 63u;
        const uint32_t sub_wave = (tid >> 5) & 1u;
        const float alpha = get_alpha(c);
        const uint64_t stream_off = (t_stream_base + c) * H;
        const uint64_t w_off = static_cast<uint64_t>(c) * H;

        G_CPTR(uint4) sub4 = reinterpret_cast<G_CPTR(uint4)>(sub);
        G_PTR(uint4) s_io4 = reinterpret_cast<G_PTR(uint4)>(s_io_base + stream_off);
        G_CPTR(uint4) nw4 = reinterpret_cast<G_CPTR(uint4)>(nw_base + w_off);
        G_PTR(uint4) s_hat4 = write_shat
            ? reinterpret_cast<G_PTR(uint4)>(s_hat_base + stream_off)
            : nullptr;
        G_PTR(uint2) s_hat_i8_2 = reinterpret_cast<G_PTR(uint2)>(s_hat_i8_base + stream_off);

        uint4 out_v[5];
        float sq_local = 0.0f;
        const uint32_t n_p = (nv4 + 63u) >> 6;
        #pragma unroll
        for (uint32_t p = 0u; p < 5u; ++p) {
            const uint32_t idx = lid + p * 64u;
            if (p < n_p && idx < nv4) {
                out_v[p] = __builtin_bit_cast(uint4, __builtin_nontemporal_load(reinterpret_cast<G_CPTR(v4u32)>(s_io4 + idx)));
            }
        }
        #pragma unroll
        for (uint32_t p = 0u; p < 5u; ++p) {
            const uint32_t idx = lid + p * 64u;
            if (idx < nv4) {
                const uint4 sv = out_v[p];
                const uint4 av = sub4[idx];
                const uint32_t sw[4] = { sv.x, sv.y, sv.z, sv.w };
                const uint32_t aw[4] = { av.x, av.y, av.z, av.w };
                uint32_t ow[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float c0, c1, a0, a1;
                    hix2_unpack_h2_word(sw[k], c0, c1);
                    hix2_unpack_h2_word(aw[k], a0, a1);
                    ow[k] = hix2_pack_h2_bits(c0 + alpha * a0, c1 + alpha * a1);
                    sq_local = hix2_dot2_u32(ow[k], ow[k], sq_local);
                }
                out_v[p] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
                __builtin_nontemporal_store(v4u32{ow[0], ow[1], ow[2], ow[3]}, reinterpret_cast<G_PTR(v4u32)>(s_io4 + idx));
            }
        }
        const float wsum = hix2_wave_sum_f32(sq_local);
        if (lane == 0u) lds_red[c][sub_wave] = wsum;
        __syncthreads();
        const float tot_sq = lds_red[c][0] + lds_red[c][1];
        const float inv_rms = rsqrtf(tot_sq / static_cast<float>(H) + args.eps);

        float row_max = 0.0f;
        float inj_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint32_t hch_v4 = 4u * nv4;
        G_CPTR(uint4) iw_base = do_inj
            ? (reinterpret_cast<G_CPTR(uint4)>(args.next_inj_w_va) + static_cast<uint64_t>(c) * nv4)
            : nullptr;

        #pragma unroll
        for (uint32_t p = 0u; p < 5u; ++p) {
            const uint32_t idx = lid + p * 64u;
            if (idx < nv4) {
                const uint4 nw_v = nw4[idx];
                const uint32_t sw[4] = { out_v[p].x, out_v[p].y, out_v[p].z, out_v[p].w };
                const uint32_t nww[4] = { nw_v.x, nw_v.y, nw_v.z, nw_v.w };
                uint32_t ow[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float f0, f1, w0, w1;
                    hix2_unpack_h2_word(sw[k], f0, f1);
                    hix2_unpack_h2_word(nww[k], w0, w1);
                    ow[k] = hix2_pack_h2_bits((f0 * inv_rms) * (1.0f + w0), (f1 * inv_rms) * (1.0f + w1));
                    float h0, h1;
                    hix2_unpack_h2_word(ow[k], h0, h1);
                    row_max = fmaxf(row_max, fmaxf(fabsf(h0), fabsf(h1)));
                }
                const uint4 sh_v = make_uint4(ow[0], ow[1], ow[2], ow[3]);
                out_v[p] = sh_v;
                if (write_shat) {
                    s_hat4[idx] = sh_v;
                }
                if (do_inj) {
                    #pragma unroll
                    for (uint32_t cn = 0u; cn < 4u; ++cn) {
                        const uint4 iw = iw_base[static_cast<uint64_t>(cn) * hch_v4 + idx];
                        inj_acc[cn] = hix2_dot2_u32(ow[0], iw.x, inj_acc[cn]);
                        inj_acc[cn] = hix2_dot2_u32(ow[1], iw.y, inj_acc[cn]);
                        inj_acc[cn] = hix2_dot2_u32(ow[2], iw.z, inj_acc[cn]);
                        inj_acc[cn] = hix2_dot2_u32(ow[3], iw.w, inj_acc[cn]);
                    }
                }
            }
        }

        row_max = hix2_wave_max_f32(row_max);
        if (do_inj) {
            hix2_wave_sum4_f32(inj_acc[0], inj_acc[1], inj_acc[2], inj_acc[3]);
        }
        if (lane == 0u) {
            lds_max[wave] = row_max;
            if (do_inj) {
                lds_inj[0][wave] = inj_acc[0];
                lds_inj[1][wave] = inj_acc[1];
                lds_inj[2][wave] = inj_acc[2];
                lds_inj[3][wave] = inj_acc[3];
            }
        }
        __syncthreads();

        const float tok_am = fmaxf(
            fmaxf(fmaxf(lds_max[0], lds_max[1]), fmaxf(lds_max[2], lds_max[3])),
            fmaxf(fmaxf(lds_max[4], lds_max[5]), fmaxf(lds_max[6], lds_max[7])));
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
        if (tid == 0u) {
            reinterpret_cast<G_PTR(float)>(args.s_hat_sc_out_va)[t] = tok_am * (1.0f / 127.0f);
        }
        if (do_inj && tid < 4u) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += lds_inj[tid][w];
            reinterpret_cast<G_PTR(uint16_t)>(args.next_hc_inj_out_va)[static_cast<uint64_t>(t) * 4u + tid] =
                hix2_f2h_bits(sum);
        }

        #pragma unroll
        for (uint32_t p = 0u; p < 5u; ++p) {
            const uint32_t idx = lid + p * 64u;
            if (idx < nv4) {
                const uint4 sh_v = out_v[p];
                float f[8];
                hix2_unpack_h2_word(sh_v.x, f[0], f[1]);
                hix2_unpack_h2_word(sh_v.y, f[2], f[3]);
                hix2_unpack_h2_word(sh_v.z, f[4], f[5]);
                hix2_unpack_h2_word(sh_v.w, f[6], f[7]);
                const uint32_t p0 = hix2_pack_i8x4_from_f(f[0], f[1], f[2], f[3], inv);
                const uint32_t p1 = hix2_pack_i8x4_from_f(f[4], f[5], f[6], f[7], inv);
                s_hat_i8_2[idx] = make_uint2(p0, p1);
            }
        }
        return;
    }

    float row_max = 0.0f;
    float inj_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint64_t hch_elems = static_cast<uint64_t>(HC) * H;
    G_CPTR(uint16_t) iw_f16_base = reinterpret_cast<G_CPTR(uint16_t)>(args.next_inj_w_va);

    for (uint32_t c = 0u; c < HC; ++c) {
        const float alpha = get_alpha(c);
        const uint64_t stream_off = (t_stream_base + c) * H;
        const uint64_t w_off = static_cast<uint64_t>(c) * H;
        G_PTR(uint16_t) s_io = s_io_base + stream_off;
        G_CPTR(uint16_t) nw = nw_base + w_off;
        G_PTR(uint16_t) s_hat = write_shat ? (s_hat_base + stream_off) : nullptr;

        float sq = 0.0f;
        for (uint32_t i = tid; i < H; i += 256u) {
            const uint16_t vb = hix2_f2h_bits(hix2_h_bits2f(s_io[i]) + alpha * hix2_h_bits2f(sub[i]));
            s_io[i] = vb;
            const float v = hix2_h_bits2f(vb);
            sq += v * v;
        }
        const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_sq1) / static_cast<float>(H) + args.eps);
        if (tid == 0u) lds_inv_rms[c] = inv_rms;
        for (uint32_t i = tid; i < H; i += 256u) {
            const float v = hix2_h_bits2f(s_io[i]);
            const float sh = hix2_round_f16_f((v * inv_rms) * (1.0f + hix2_h_bits2f(nw[i])));
            if (write_shat) s_hat[i] = hix2_f2h_bits(sh);
            row_max = fmaxf(row_max, fabsf(sh));
            if (do_inj) {
                for (uint32_t cn = 0u; cn < HC; ++cn) {
                    inj_acc[cn] = fmaf(sh, hix2_h_bits2f(iw_f16_base[static_cast<uint64_t>(cn) * hch_elems + w_off + i]), inj_acc[cn]);
                }
            }
        }
    }

    row_max = hix2_wave_max_f32(row_max);
    if (do_inj) {
        hix2_wave_sum4_f32(inj_acc[0], inj_acc[1], inj_acc[2], inj_acc[3]);
    }
    if (lane == 0u) {
        lds_max[wave] = row_max;
        if (do_inj) {
            #pragma unroll
            for (uint32_t cn = 0u; cn < 4u; ++cn) lds_inj[cn][wave] = inj_acc[cn];
        }
    }
    __syncthreads();
    const float tok_am = fmaxf(
        fmaxf(fmaxf(lds_max[0], lds_max[1]), fmaxf(lds_max[2], lds_max[3])),
        fmaxf(fmaxf(lds_max[4], lds_max[5]), fmaxf(lds_max[6], lds_max[7])));
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
    if (tid == 0u) {
        reinterpret_cast<G_PTR(float)>(args.s_hat_sc_out_va)[t] = tok_am * (1.0f / 127.0f);
    }
    if (do_inj && tid < HC) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum += lds_inj[tid][w];
        reinterpret_cast<G_PTR(uint16_t)>(args.next_hc_inj_out_va)[static_cast<uint64_t>(t) * HC + tid] =
            hix2_f2h_bits(sum);
    }
    if (write_shat) {
        G_CPTR(uint16_t) s_hat_row = s_hat_base + t_stream_base * H;
        G_PTR(int8_t) s_hat_i8_row = s_hat_i8_base + t_stream_base * H;
        for (uint64_t i = tid; i < hch_elems; i += 256ull) {
            int q = static_cast<int>(rintf(hix2_h_bits2f(s_hat_row[i]) * inv));
            q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
            s_hat_i8_row[i] = static_cast<int8_t>(q);
        }
    } else {
        for (uint32_t c = 0u; c < HC; ++c) {
            const uint64_t stream_off = (t_stream_base + c) * H;
            const uint64_t w_off = static_cast<uint64_t>(c) * H;
            G_CPTR(uint16_t) s_io = s_io_base + stream_off;
            G_CPTR(uint16_t) nw = nw_base + w_off;
            G_PTR(int8_t) s_hat_i8 = s_hat_i8_base + stream_off;
            const float inv_rms = lds_inv_rms[c];
            for (uint32_t i = tid; i < H; i += 256u) {
                const float v = hix2_h_bits2f(s_io[i]);
                const float sh = hix2_round_f16_f((v * inv_rms) * (1.0f + hix2_h_bits2f(nw[i])));
                int q = static_cast<int>(rintf(sh * inv));
                q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
                s_hat_i8[i] = static_cast<int8_t>(q);
            }
        }
    }
}

template <int NM>
__device__ __forceinline__ void qwen4_hc_down_dot_step(
    uint4 wv,
    G_CPTR(uint4) x_u4,
    uint32_t p,
    uint32_t n_v4,
    float (&acc)[6]) {
    if constexpr (NM == 1) {
        const uint4 xa = x_u4[p];
        acc[0] = hix2_dot2_u32(xa.x, wv.x, acc[0]);
        acc[0] = hix2_dot2_u32(xa.y, wv.y, acc[0]);
        acc[0] = hix2_dot2_u32(xa.z, wv.z, acc[0]);
        acc[0] = hix2_dot2_u32(xa.w, wv.w, acc[0]);
    } else {
        uint4 xa = x_u4[p];
        uint4 xb = x_u4[static_cast<uint64_t>(n_v4) + p];
        #pragma unroll
        for (int ti = 0; ti < NM; ++ti) {
            const uint4 xcur = ((ti & 1) == 0) ? xa : xb;
            if (ti + 2 < NM) {
                const uint4 xnxt = x_u4[static_cast<uint64_t>(ti + 2) * n_v4 + p];
                if ((ti & 1) == 0) xa = xnxt;
                else xb = xnxt;
            }
            acc[ti] = hix2_dot2_u32(xcur.x, wv.x, acc[ti]);
            acc[ti] = hix2_dot2_u32(xcur.y, wv.y, acc[ti]);
            acc[ti] = hix2_dot2_u32(xcur.z, wv.z, acc[ti]);
            acc[ti] = hix2_dot2_u32(xcur.w, wv.w, acc[ti]);
        }
    }
}

template <int NM, bool OneRowCta>
__device__ __forceinline__ void qwen4_hc_down_silu_inj_v4(
    const Hix2Qwen4HcDownSiluInjArgs& args,
    uint32_t m_base,
    uint32_t row,
    uint32_t half,
    uint32_t htid,
    uint32_t hwave,
    uint32_t hlane,
    uint32_t n_waves,
    bool active,
    uint32_t use_slc,
    float (&lds_red)[2][8][6]) {
    const uint32_t K = args.hch_cols;
    const uint32_t n_v4 = K >> 3;
    G_CPTR(uint16_t) x_f16 = reinterpret_cast<G_CPTR(uint16_t)>(args.s_hat_va) + static_cast<uint64_t>(m_base) * K;
    float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (active) {
        const bool is_inj = (row >= args.r_hc);
        const uint32_t w_row_idx = is_inj ? (row - args.r_hc) : row;
        const uint64_t w_va_row = (is_inj ? args.inj_w_va : args.down_w_va) +
                                  static_cast<uint64_t>(w_row_idx) * K * 2ull;
        const uint32_t w_lo = hix2_readfirst_u32(static_cast<uint32_t>(w_va_row));
        const uint32_t w_hi = hix2_readfirst_u32(static_cast<uint32_t>(w_va_row >> 32));
        G_CPTR(uint4) w_u4 = reinterpret_cast<G_CPTR(uint4)>(
            static_cast<uint64_t>(w_lo) | (static_cast<uint64_t>(w_hi) << 32));
        G_CPTR(uint4) x_u4 = reinterpret_cast<G_CPTR(uint4)>(x_f16);

        const uint32_t p_stride = OneRowCta ? static_cast<uint32_t>(blockDim.x) : 128u;
        uint32_t p = htid;
        for (; p + p_stride < n_v4; p += p_stride * 2u) {
            const uint4 wv0 = hix2_load_uint4_slc(&w_u4[p], use_slc);
            const uint4 wv1 = hix2_load_uint4_slc(&w_u4[p + p_stride], use_slc);
            qwen4_hc_down_dot_step<NM>(wv0, x_u4, p, n_v4, acc);
            __builtin_amdgcn_sched_barrier(0);
            qwen4_hc_down_dot_step<NM>(wv1, x_u4, p + p_stride, n_v4, acc);
        }
        if (p < n_v4) {
            const uint4 wv = hix2_load_uint4_slc(&w_u4[p], use_slc);
            qwen4_hc_down_dot_step<NM>(wv, x_u4, p, n_v4, acc);
        }
    }

    if constexpr (NM == 1) {
        acc[0] = hix2_wave_sum_f32(acc[0]);
    } else if constexpr (NM == 2) {
        hix2_wave_sum2_f32(acc[0], acc[1]);
    } else if constexpr (NM == 3 || NM == 4) {
        hix2_wave_sum4_f32(acc[0], acc[1], acc[2], acc[3]);
    } else if constexpr (NM == 5) {
        hix2_wave_sum4_f32(acc[0], acc[1], acc[2], acc[3]);
        acc[4] = hix2_wave_sum_f32(acc[4]);
    } else {
        hix2_wave_sum4_f32(acc[0], acc[1], acc[2], acc[3]);
        hix2_wave_sum2_f32(acc[4], acc[5]);
    }
    const uint32_t red_slot = OneRowCta ? 0u : half;
    if (hlane == 0u) {
        #pragma unroll
        for (int ti = 0; ti < NM; ++ti) lds_red[red_slot][hwave][ti] = acc[ti];
    }
    __syncthreads();
    if (active && htid < static_cast<uint32_t>(NM)) {
        const uint32_t ti = htid;
        float sum = 0.0f;
        if constexpr (OneRowCta) {
            for (uint32_t w = 0u; w < n_waves; ++w) sum += lds_red[0][w][ti];
        } else {
            sum = lds_red[half][0][ti] + lds_red[half][1][ti] + lds_red[half][2][ti] + lds_red[half][3][ti];
        }
        const float gemv_f16 = hix2_round_f16_f(sum);
        const uint32_t t = m_base + ti;
        if (row >= args.r_hc) {
            reinterpret_cast<G_PTR(uint16_t)>(args.hc_inj_out_va)[static_cast<uint64_t>(t) * args.hc_count + (row - args.r_hc)] =
                hix2_f2h_bits(gemv_f16);
        } else {
            const float v = gemv_f16 * args.inv_hc;
            reinterpret_cast<G_PTR(uint16_t)>(args.hc_u_out_va)[static_cast<uint64_t>(t) * args.r_hc + row] =
                hix2_f2h_bits(qwen4_hc_silu_f32(v));
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_hc_down_silu_inj_f16(Hix2Qwen4HcDownSiluInjArgs args) {
    __shared__ float lds_red[2][8][6];

    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * 6u;
    if (m_base >= args.m_tokens) return;
    const uint32_t rem_m = args.m_tokens - m_base;
    const uint32_t n_m = (rem_m < 6u) ? rem_m : 6u;

    const uint32_t total_rows = args.r_hc + ((args.inj_w_va != 0ull) ? args.hc_count : 0u);
    const bool one_row_cta = (static_cast<uint32_t>(gridDim.x) >= total_rows);

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t half = one_row_cta ? 0u : (tid >> 7);
    const uint32_t htid = one_row_cta ? tid : (tid & 127u);
    const uint32_t hwave = htid >> 5;
    const uint32_t hlane = htid & 31u;
    const uint32_t n_waves = one_row_cta ? (static_cast<uint32_t>(blockDim.x) >> 5) : 4u;
    const uint32_t row = one_row_cta
        ? static_cast<uint32_t>(blockIdx.x)
        : (static_cast<uint32_t>(blockIdx.x) * 2u + half);
    if (one_row_cta && row >= total_rows) return;
    const bool active = (row < total_rows);

    const uint32_t K = args.hch_cols;
    G_CPTR(uint16_t) x_f16 = reinterpret_cast<G_CPTR(uint16_t)>(args.s_hat_va) + static_cast<uint64_t>(m_base) * K;
    const bool can_v4 = ((K & 7u) == 0u) &&
                        ((reinterpret_cast<uint64_t>(x_f16) | args.down_w_va) & 15ull) == 0ull &&
                        (args.inj_w_va == 0ull || (args.inj_w_va & 15ull) == 0ull);

    if (can_v4) {
        const uint32_t use_slc = (static_cast<uint32_t>(gridDim.y) == 1u) ? 1u : 0u;
        if (n_m == 1u) {
            if (one_row_cta) qwen4_hc_down_silu_inj_v4<1, true>(args, m_base, row, half, htid, hwave, hlane, n_waves, active, use_slc, lds_red);
            else qwen4_hc_down_silu_inj_v4<1, false>(args, m_base, row, half, htid, hwave, hlane, n_waves, active, use_slc, lds_red);
        } else if (n_m == 2u) {
            if (one_row_cta) qwen4_hc_down_silu_inj_v4<2, true>(args, m_base, row, half, htid, hwave, hlane, n_waves, active, use_slc, lds_red);
            else qwen4_hc_down_silu_inj_v4<2, false>(args, m_base, row, half, htid, hwave, hlane, n_waves, active, use_slc, lds_red);
        } else if (n_m == 3u) {
            if (one_row_cta) qwen4_hc_down_silu_inj_v4<3, true>(args, m_base, row, half, htid, hwave, hlane, n_waves, active, use_slc, lds_red);
            else qwen4_hc_down_silu_inj_v4<3, false>(args, m_base, row, half, htid, hwave, hlane, n_waves, active, use_slc, lds_red);
        } else if (n_m == 4u) {
            if (one_row_cta) qwen4_hc_down_silu_inj_v4<4, true>(args, m_base, row, half, htid, hwave, hlane, n_waves, active, use_slc, lds_red);
            else qwen4_hc_down_silu_inj_v4<4, false>(args, m_base, row, half, htid, hwave, hlane, n_waves, active, use_slc, lds_red);
        } else if (n_m == 5u) {
            if (one_row_cta) qwen4_hc_down_silu_inj_v4<5, true>(args, m_base, row, half, htid, hwave, hlane, n_waves, active, use_slc, lds_red);
            else qwen4_hc_down_silu_inj_v4<5, false>(args, m_base, row, half, htid, hwave, hlane, n_waves, active, use_slc, lds_red);
        } else {
            if (one_row_cta) qwen4_hc_down_silu_inj_v4<6, true>(args, m_base, row, half, htid, hwave, hlane, n_waves, active, use_slc, lds_red);
            else qwen4_hc_down_silu_inj_v4<6, false>(args, m_base, row, half, htid, hwave, hlane, n_waves, active, use_slc, lds_red);
        }
        return;
    }

    if (!active || hwave != 0u) return;
    const uint32_t lane = hlane;
    const bool is_inj = (row >= args.r_hc);
    const uint32_t w_row_idx = is_inj ? (row - args.r_hc) : row;
    G_CPTR(uint16_t) w_f16 = reinterpret_cast<G_CPTR(uint16_t)>(is_inj ? args.inj_w_va : args.down_w_va) +
                             static_cast<uint64_t>(w_row_idx) * K;
    for (uint32_t ti = 0u; ti < n_m; ++ti) {
        const uint32_t t = m_base + ti;
        G_CPTR(uint16_t) x_t = x_f16 + static_cast<uint64_t>(ti) * K;
        float acc = 0.0f;
        if ((K & 1u) == 0u && ((reinterpret_cast<uint64_t>(x_t) | reinterpret_cast<uint64_t>(w_f16)) & 3ull) == 0ull) {
            G_CPTR(uint32_t) x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(x_t);
            G_CPTR(uint32_t) w_u32 = reinterpret_cast<G_CPTR(uint32_t)>(w_f16);
            const uint32_t n_pairs = K >> 1;
            for (uint32_t p = lane; p < n_pairs; p += 32u) {
                acc = hix2_dot2_u32(x_u32[p], w_u32[p], acc);
            }
        } else {
            for (uint32_t p = lane; p < K; p += 32u) {
                acc += hix2_h_bits2f(x_t[p]) * hix2_h_bits2f(w_f16[p]);
            }
        }
        acc = hix2_wave_sum_f32(acc);
        if (lane == 0u) {
            const float gemv_f16 = hix2_round_f16_f(acc);
            if (is_inj) {
                reinterpret_cast<G_PTR(uint16_t)>(args.hc_inj_out_va)[static_cast<uint64_t>(t) * args.hc_count + w_row_idx] =
                    hix2_f2h_bits(gemv_f16);
            } else {
                const float v = gemv_f16 * args.inv_hc;
                reinterpret_cast<G_PTR(uint16_t)>(args.hc_u_out_va)[static_cast<uint64_t>(t) * args.r_hc + w_row_idx] =
                    hix2_f2h_bits(qwen4_hc_silu_f32(v));
            }
        }
    }
}

struct Qwen4M6 {
    float m0;
    float m1;
    float m2;
    float m3;
    float m4;
    float m5;
};

__device__ __forceinline__ float qwen4_m6_pick(Qwen4M6 x, uint32_t idx) {
    switch (idx) {
    case 0u: return x.m0;
    case 1u: return x.m1;
    case 2u: return x.m2;
    case 3u: return x.m3;
    case 4u: return x.m4;
    default: return x.m5;
    }
}

__device__ __forceinline__ float qwen4_dot2_u4(uint4 a, uint4 b, float acc) {
    acc = hix2_dot2_u32(a.x, b.x, acc);
    acc = hix2_dot2_u32(a.y, b.y, acc);
    acc = hix2_dot2_u32(a.z, b.z, acc);
    acc = hix2_dot2_u32(a.w, b.w, acc);
    return acc;
}

template <int NM>
__device__ __forceinline__ void qwen4_accum_m6(
    Qwen4M6& d,
    uint32_t n_m,
    uint4 w,
    uint4 hx0,
    uint4 hx1,
    uint4 hx2,
    uint4 hx3,
    uint4 hx4,
    uint4 hx5) {
    d.m0 = qwen4_dot2_u4(hx0, w, d.m0);
    if constexpr (NM > 1) {
        if (n_m > 1u) d.m1 = qwen4_dot2_u4(hx1, w, d.m1);
        if constexpr (NM > 2) {
            if (n_m > 2u) d.m2 = qwen4_dot2_u4(hx2, w, d.m2);
        }
        if constexpr (NM > 3) {
            if (n_m > 3u) d.m3 = qwen4_dot2_u4(hx3, w, d.m3);
        }
        if constexpr (NM > 4) {
            if (n_m > 4u) d.m4 = qwen4_dot2_u4(hx4, w, d.m4);
        }
        if constexpr (NM > 5) {
            if (n_m > 5u) d.m5 = qwen4_dot2_u4(hx5, w, d.m5);
        }
    }
}

template <bool USE_SLC>
__device__ __forceinline__ uint4 qwen4_hc_load_u4(G_CPTR(uint4) __restrict__ p) {
    if constexpr (USE_SLC) {
        return hix2_load_u4_slc(p);
    } else {
        return *p;
    }
}

template <int NM, bool USE_LDS, bool USE_SLC>
__device__ __forceinline__ void qwen4_hc_up_gate_mix_v4(
    const Hix2Qwen4HcUpGateMixArgs& args,
    uint32_t n_m_arg,
    uint32_t global_wave,
    uint32_t total_waves,
    uint32_t lane,
    uint32_t H_full,
    uint32_t up_H,
    uint16_t (&s_u16)[3072],
    G_CPTR(uint4) u_g4,
    G_CPTR(uint16_t) up_base,
    G_CPTR(uint16_t) s_hat_base,
    G_PTR(uint16_t) out_base) {
    const uint32_t n_m = USE_LDS ? static_cast<uint32_t>(NM) : n_m_arg;
    const uint32_t H = args.hidden_size;
    const uint32_t HC = args.hc_count;
    const uint32_t R = args.r_hc;
    const uint32_t r_v4 = R >> 3;

    auto load_hx = [&](uint32_t ti, uint32_t k_off) -> uint4 {
        if constexpr (USE_LDS) {
            return reinterpret_cast<const uint4*>(s_u16)[ti * r_v4 + k_off];
        } else {
            return u_g4[static_cast<uint64_t>(ti) * r_v4 + k_off];
        }
    };

    const bool lane_act0 = (lane < r_v4);
    uint4 xv0 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (NM == 1) {
        if (lane_act0) {
            xv0 = load_hx(0u, lane);
        }
    }

    const uint32_t sh_ti = lane >> 2;
    const uint32_t sh_c = lane & 3u;
    const uint32_t sh_active_lanes = static_cast<uint32_t>(NM) * 4u;

    const bool prefetch_next = (NM == 1) && (HC <= 4u);
    uint4 pw0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 pw1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 pw2 = make_uint4(0u, 0u, 0u, 0u);
    uint4 pw3 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (NM == 1) {
        if (prefetch_next && global_wave < H && lane_act0) {
            pw0 = qwen4_hc_load_u4<USE_SLC>(reinterpret_cast<G_CPTR(uint4)>(up_base + (0ull * up_H + global_wave) * R) + lane);
            if (HC > 1u) pw1 = qwen4_hc_load_u4<USE_SLC>(reinterpret_cast<G_CPTR(uint4)>(up_base + (1ull * up_H + global_wave) * R) + lane);
            if (HC > 2u) pw2 = qwen4_hc_load_u4<USE_SLC>(reinterpret_cast<G_CPTR(uint4)>(up_base + (2ull * up_H + global_wave) * R) + lane);
            if (HC > 3u) pw3 = qwen4_hc_load_u4<USE_SLC>(reinterpret_cast<G_CPTR(uint4)>(up_base + (3ull * up_H + global_wave) * R) + lane);
        }
    }

    for (uint32_t i_raw = global_wave; i_raw < H; i_raw += total_waves) {
        const uint32_t i = hix2_readfirst_u32(i_raw);
        float lane_mix_acc = 0.0f;
        for (uint32_t c0 = 0u; c0 < HC; c0 += 4u) {
            const uint32_t c_rem = ((HC - c0) < 4u) ? (HC - c0) : 4u;
            auto make_up_row = [&](uint32_t ci) -> G_CPTR(uint4) {
                const uint64_t va = reinterpret_cast<uint64_t>(
                    up_base + (static_cast<uint64_t>(c0 + ci) * up_H + i) * R);
                const uint32_t lo = hix2_readfirst_u32(static_cast<uint32_t>(va));
                const uint32_t hi = hix2_readfirst_u32(static_cast<uint32_t>(va >> 32));
                return reinterpret_cast<G_CPTR(uint4)>(static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32));
            };
            G_CPTR(uint4) up_row0 = make_up_row(0u);
            G_CPTR(uint4) up_row1 = make_up_row((c_rem > 1u) ? 1u : 0u);
            G_CPTR(uint4) up_row2 = make_up_row((c_rem > 2u) ? 2u : 0u);
            G_CPTR(uint4) up_row3 = make_up_row((c_rem > 3u) ? 3u : 0u);
            Qwen4M6 d0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            Qwen4M6 d1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            Qwen4M6 d2 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            Qwen4M6 d3 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

            if constexpr (NM == 1) {
                uint4 wv0 = make_uint4(0u, 0u, 0u, 0u);
                uint4 wv1 = make_uint4(0u, 0u, 0u, 0u);
                uint4 wv2 = make_uint4(0u, 0u, 0u, 0u);
                uint4 wv3 = make_uint4(0u, 0u, 0u, 0u);
                if (prefetch_next) {
                    wv0 = pw0;
                    wv1 = pw1;
                    wv2 = pw2;
                    wv3 = pw3;
                } else if (lane_act0) {
                    wv0 = qwen4_hc_load_u4<USE_SLC>(up_row0 + lane);
                    if (c_rem > 1u) wv1 = qwen4_hc_load_u4<USE_SLC>(up_row1 + lane);
                    if (c_rem > 2u) wv2 = qwen4_hc_load_u4<USE_SLC>(up_row2 + lane);
                    if (c_rem > 3u) wv3 = qwen4_hc_load_u4<USE_SLC>(up_row3 + lane);
                }
                if (lane_act0) {
                    d0.m0 = qwen4_dot2_u4(xv0, wv0, d0.m0);
                    if (c_rem > 1u) d1.m0 = qwen4_dot2_u4(xv0, wv1, d1.m0);
                    if (c_rem > 2u) d2.m0 = qwen4_dot2_u4(xv0, wv2, d2.m0);
                    if (c_rem > 3u) d3.m0 = qwen4_dot2_u4(xv0, wv3, d3.m0);
                }
            }

            const uint32_t k_start = (NM == 1) ? 32u : 0u;
            if (c_rem == 4u) {
                for (uint32_t k_base = k_start; k_base < r_v4; k_base += 32u) {
                    const uint32_t k_off = k_base + lane;
                    if (k_off < r_v4) {
                        const uint4 hx0 = load_hx(0u, k_off);
                        uint4 hx1 = make_uint4(0u, 0u, 0u, 0u);
                        uint4 hx2 = make_uint4(0u, 0u, 0u, 0u);
                        uint4 hx3 = make_uint4(0u, 0u, 0u, 0u);
                        uint4 hx4 = make_uint4(0u, 0u, 0u, 0u);
                        uint4 hx5 = make_uint4(0u, 0u, 0u, 0u);
                        if constexpr (NM > 1) {
                            if (n_m > 1u) hx1 = load_hx(1u, k_off);
                            if constexpr (NM > 2) {
                                if (n_m > 2u) hx2 = load_hx(2u, k_off);
                            }
                            if constexpr (NM > 3) {
                                if (n_m > 3u) hx3 = load_hx(3u, k_off);
                            }
                            if constexpr (NM > 4) {
                                if (n_m > 4u) hx4 = load_hx(4u, k_off);
                            }
                            if constexpr (NM > 5) {
                                if (n_m > 5u) hx5 = load_hx(5u, k_off);
                            }
                        }
                        const uint4 w0 = qwen4_hc_load_u4<USE_SLC>(up_row0 + k_off);
                        const uint4 w1 = qwen4_hc_load_u4<USE_SLC>(up_row1 + k_off);
                        const uint4 w2 = qwen4_hc_load_u4<USE_SLC>(up_row2 + k_off);
                        const uint4 w3 = qwen4_hc_load_u4<USE_SLC>(up_row3 + k_off);
                        qwen4_accum_m6<NM>(d0, n_m, w0, hx0, hx1, hx2, hx3, hx4, hx5);
                        qwen4_accum_m6<NM>(d1, n_m, w1, hx0, hx1, hx2, hx3, hx4, hx5);
                        qwen4_accum_m6<NM>(d2, n_m, w2, hx0, hx1, hx2, hx3, hx4, hx5);
                        qwen4_accum_m6<NM>(d3, n_m, w3, hx0, hx1, hx2, hx3, hx4, hx5);
                    }
                }
            } else {
                for (uint32_t k_base = k_start; k_base < r_v4; k_base += 32u) {
                    const uint32_t k_off = k_base + lane;
                    if (k_off < r_v4) {
                        const uint4 hx0 = load_hx(0u, k_off);
                        uint4 hx1 = make_uint4(0u, 0u, 0u, 0u);
                        uint4 hx2 = make_uint4(0u, 0u, 0u, 0u);
                        uint4 hx3 = make_uint4(0u, 0u, 0u, 0u);
                        uint4 hx4 = make_uint4(0u, 0u, 0u, 0u);
                        uint4 hx5 = make_uint4(0u, 0u, 0u, 0u);
                        if constexpr (NM > 1) {
                            if (n_m > 1u) hx1 = load_hx(1u, k_off);
                            if constexpr (NM > 2) {
                                if (n_m > 2u) hx2 = load_hx(2u, k_off);
                            }
                            if constexpr (NM > 3) {
                                if (n_m > 3u) hx3 = load_hx(3u, k_off);
                            }
                            if constexpr (NM > 4) {
                                if (n_m > 4u) hx4 = load_hx(4u, k_off);
                            }
                            if constexpr (NM > 5) {
                                if (n_m > 5u) hx5 = load_hx(5u, k_off);
                            }
                        }
                        const uint4 w0 = qwen4_hc_load_u4<USE_SLC>(up_row0 + k_off);
                        const uint4 w1 = (c_rem > 1u) ? qwen4_hc_load_u4<USE_SLC>(up_row1 + k_off) : make_uint4(0u, 0u, 0u, 0u);
                        const uint4 w2 = (c_rem > 2u) ? qwen4_hc_load_u4<USE_SLC>(up_row2 + k_off) : make_uint4(0u, 0u, 0u, 0u);
                        qwen4_accum_m6<NM>(d0, n_m, w0, hx0, hx1, hx2, hx3, hx4, hx5);
                        if (c_rem > 1u) qwen4_accum_m6<NM>(d1, n_m, w1, hx0, hx1, hx2, hx3, hx4, hx5);
                        if (c_rem > 2u) qwen4_accum_m6<NM>(d2, n_m, w2, hx0, hx1, hx2, hx3, hx4, hx5);
                    }
                }
            }

            if constexpr (NM == 1) {
                if (prefetch_next) {
                    const uint32_t next_i = i + total_waves;
                    if (next_i < H && lane_act0) {
                        pw0 = qwen4_hc_load_u4<USE_SLC>(reinterpret_cast<G_CPTR(uint4)>(up_base + (0ull * up_H + next_i) * R) + lane);
                        if (HC > 1u) pw1 = qwen4_hc_load_u4<USE_SLC>(reinterpret_cast<G_CPTR(uint4)>(up_base + (1ull * up_H + next_i) * R) + lane);
                        if (HC > 2u) pw2 = qwen4_hc_load_u4<USE_SLC>(reinterpret_cast<G_CPTR(uint4)>(up_base + (2ull * up_H + next_i) * R) + lane);
                        if (HC > 3u) pw3 = qwen4_hc_load_u4<USE_SLC>(reinterpret_cast<G_CPTR(uint4)>(up_base + (3ull * up_H + next_i) * R) + lane);
                    }
                }
            }

            hix2_wave_sum4_f32(d0.m0, d1.m0, d2.m0, d3.m0);
            if constexpr (NM > 1) {
                if (n_m > 1u) hix2_wave_sum4_f32(d0.m1, d1.m1, d2.m1, d3.m1);
                if constexpr (NM > 2) {
                    if (n_m > 2u) hix2_wave_sum4_f32(d0.m2, d1.m2, d2.m2, d3.m2);
                }
                if constexpr (NM > 3) {
                    if (n_m > 3u) hix2_wave_sum4_f32(d0.m3, d1.m3, d2.m3, d3.m3);
                }
                if constexpr (NM > 4) {
                    if (n_m > 4u) hix2_wave_sum4_f32(d0.m4, d1.m4, d2.m4, d3.m4);
                }
                if constexpr (NM > 5) {
                    if (n_m > 5u) hix2_wave_sum4_f32(d0.m5, d1.m5, d2.m5, d3.m5);
                }
            }

            if (lane < sh_active_lanes && sh_ti < n_m) {
                const float d0_t = (NM == 1) ? d0.m0 : qwen4_m6_pick(d0, sh_ti);
                const float d1_t = (NM == 1) ? d1.m0 : qwen4_m6_pick(d1, sh_ti);
                const float d2_t = (NM == 1) ? d2.m0 : qwen4_m6_pick(d2, sh_ti);
                const float d3_t = (NM == 1) ? d3.m0 : qwen4_m6_pick(d3, sh_ti);
                const float ds_c = (sh_c == 0u) ? d0_t : ((sh_c == 1u) ? d1_t : ((sh_c == 2u) ? d2_t : d3_t));
                const uint32_t c_idx = c0 + sh_c;
                float term = 0.0f;
                if (c_idx < HC) {
                    const float gl = hix2_round_f16_f(ds_c);
                    const float sig = 1.0f / (1.0f + hw_exp2_f32(-gl * HIX2_LOG2E));
                    const float sh_val = hix2_h_bits2f(s_hat_base[(static_cast<uint64_t>(sh_ti) * HC + c_idx) * H_full + i]);
                    term = sig * sh_val;
                }
                const float sum_q = (term + hix2_shfl_xor_f32<1>(term)) +
                                    hix2_shfl_xor_f32<2>(term + hix2_shfl_xor_f32<1>(term));
                if (sh_c == 0u) {
                    lane_mix_acc += sum_q;
                }
            }
        }
        if (lane < sh_active_lanes && sh_ti < n_m && sh_c == 0u) {
            out_base[static_cast<uint64_t>(sh_ti) * H + i] = hix2_f2h_bits(lane_mix_acc * args.inv_hc);
        }
    }
}

template <bool USE_LDS>
__device__ __forceinline__ void qwen4_hc_up_gate_mix_scalar(
    const Hix2Qwen4HcUpGateMixArgs& args,
    uint32_t n_m,
    uint32_t global_wave,
    uint32_t total_waves,
    uint32_t lane,
    uint32_t H_full,
    uint32_t up_H,
    bool can_u32,
    uint16_t (&s_u16)[3072],
    G_CPTR(uint16_t) u_base,
    G_CPTR(uint16_t) up_base,
    G_CPTR(uint16_t) s_hat_base,
    G_PTR(uint16_t) out_base) {
    const uint32_t R = args.r_hc;
    const uint32_t H = args.hidden_size;
    const uint32_t HC = args.hc_count;
    const uint32_t r_pairs = R >> 1;
    const uint32_t* su_u32 = reinterpret_cast<const uint32_t*>(s_u16);
    G_CPTR(uint32_t) u_g32 = reinterpret_cast<G_CPTR(uint32_t)>(u_base);

    auto load_u32 = [&](uint32_t ti, uint32_t p) -> uint32_t {
        if constexpr (USE_LDS) {
            return su_u32[ti * r_pairs + p];
        } else {
            return u_g32[static_cast<uint64_t>(ti) * r_pairs + p];
        }
    };
    auto load_u16 = [&](uint32_t ti, uint32_t p) -> uint16_t {
        if constexpr (USE_LDS) {
            return s_u16[ti * R + p];
        } else {
            return u_base[static_cast<uint64_t>(ti) * R + p];
        }
    };

    for (uint32_t i = global_wave; i < H; i += total_waves) {
        Qwen4M6 mix_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t c = 0u; c < HC; ++c) {
            const uint64_t row_idx = static_cast<uint64_t>(c) * up_H + i;
            G_CPTR(uint16_t) up_row = up_base + row_idx * R;
            Qwen4M6 dot_g = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (can_u32 && ((reinterpret_cast<uint64_t>(up_row) & 3ull) == 0ull)) {
                G_CPTR(uint32_t) w_u32 = reinterpret_cast<G_CPTR(uint32_t)>(up_row);
                for (uint32_t p = lane; p < r_pairs; p += 32u) {
                    const uint32_t wv = w_u32[p];
                    dot_g.m0 = hix2_dot2_u32(load_u32(0u, p), wv, dot_g.m0);
                    if (n_m > 1u) dot_g.m1 = hix2_dot2_u32(load_u32(1u, p), wv, dot_g.m1);
                    if (n_m > 2u) dot_g.m2 = hix2_dot2_u32(load_u32(2u, p), wv, dot_g.m2);
                    if (n_m > 3u) dot_g.m3 = hix2_dot2_u32(load_u32(3u, p), wv, dot_g.m3);
                    if (n_m > 4u) dot_g.m4 = hix2_dot2_u32(load_u32(4u, p), wv, dot_g.m4);
                    if (n_m > 5u) dot_g.m5 = hix2_dot2_u32(load_u32(5u, p), wv, dot_g.m5);
                }
            } else {
                for (uint32_t p = lane; p < R; p += 32u) {
                    const float wv = hix2_h_bits2f(up_row[p]);
                    dot_g.m0 += hix2_h_bits2f(load_u16(0u, p)) * wv;
                    if (n_m > 1u) dot_g.m1 += hix2_h_bits2f(load_u16(1u, p)) * wv;
                    if (n_m > 2u) dot_g.m2 += hix2_h_bits2f(load_u16(2u, p)) * wv;
                    if (n_m > 3u) dot_g.m3 += hix2_h_bits2f(load_u16(3u, p)) * wv;
                    if (n_m > 4u) dot_g.m4 += hix2_h_bits2f(load_u16(4u, p)) * wv;
                    if (n_m > 5u) dot_g.m5 += hix2_h_bits2f(load_u16(5u, p)) * wv;
                }
            }
            auto reduce_term = [&](uint32_t ti, float dg_raw, float& acc_out) {
                const float dg = hix2_wave_sum_f32(dg_raw);
                if (lane == 0u) {
                    const float gl = hix2_round_f16_f(dg);
                    const float sig = 1.0f / (1.0f + hw_exp2_f32(-gl * HIX2_LOG2E));
                    const uint64_t sh_off = (static_cast<uint64_t>(ti) * HC + c) * H_full + i;
                    acc_out += sig * hix2_h_bits2f(s_hat_base[sh_off]);
                }
            };
            reduce_term(0u, dot_g.m0, mix_acc.m0);
            if (n_m > 1u) reduce_term(1u, dot_g.m1, mix_acc.m1);
            if (n_m > 2u) reduce_term(2u, dot_g.m2, mix_acc.m2);
            if (n_m > 3u) reduce_term(3u, dot_g.m3, mix_acc.m3);
            if (n_m > 4u) reduce_term(4u, dot_g.m4, mix_acc.m4);
            if (n_m > 5u) reduce_term(5u, dot_g.m5, mix_acc.m5);
        }
        if (lane == 0u) {
            out_base[0ull * H + i] = hix2_f2h_bits(mix_acc.m0 * args.inv_hc);
            if (n_m > 1u) out_base[1ull * H + i] = hix2_f2h_bits(mix_acc.m1 * args.inv_hc);
            if (n_m > 2u) out_base[2ull * H + i] = hix2_f2h_bits(mix_acc.m2 * args.inv_hc);
            if (n_m > 3u) out_base[3ull * H + i] = hix2_f2h_bits(mix_acc.m3 * args.inv_hc);
            if (n_m > 4u) out_base[4ull * H + i] = hix2_f2h_bits(mix_acc.m4 * args.inv_hc);
            if (n_m > 5u) out_base[5ull * H + i] = hix2_f2h_bits(mix_acc.m5 * args.inv_hc);
        }
    }
}

template <bool USE_LDS, bool USE_SLC>
__device__ __forceinline__ void qwen4_hc_up_gate_mix_dispatch_slc(
    const Hix2Qwen4HcUpGateMixArgs& args,
    uint32_t n_m,
    uint32_t global_wave,
    uint32_t total_waves,
    uint32_t lane,
    uint32_t H_full,
    uint32_t up_H,
    uint16_t (&s_u16)[3072],
    G_CPTR(uint4) u_g4,
    G_CPTR(uint16_t) up_base,
    G_CPTR(uint16_t) s_hat_base,
    G_PTR(uint16_t) out_base) {
    if constexpr (USE_LDS) {
        if (n_m == 1u) {
            qwen4_hc_up_gate_mix_v4<1, true, USE_SLC>(args, 1u, global_wave, total_waves, lane, H_full, up_H, s_u16, u_g4, up_base, s_hat_base, out_base);
        } else if (n_m == 2u) {
            qwen4_hc_up_gate_mix_v4<2, true, USE_SLC>(args, 2u, global_wave, total_waves, lane, H_full, up_H, s_u16, u_g4, up_base, s_hat_base, out_base);
        } else if (n_m == 3u) {
            qwen4_hc_up_gate_mix_v4<3, true, USE_SLC>(args, 3u, global_wave, total_waves, lane, H_full, up_H, s_u16, u_g4, up_base, s_hat_base, out_base);
        } else if (n_m == 4u) {
            qwen4_hc_up_gate_mix_v4<4, true, USE_SLC>(args, 4u, global_wave, total_waves, lane, H_full, up_H, s_u16, u_g4, up_base, s_hat_base, out_base);
        } else if (n_m == 5u) {
            qwen4_hc_up_gate_mix_v4<5, true, USE_SLC>(args, 5u, global_wave, total_waves, lane, H_full, up_H, s_u16, u_g4, up_base, s_hat_base, out_base);
        } else {
            qwen4_hc_up_gate_mix_v4<6, true, USE_SLC>(args, 6u, global_wave, total_waves, lane, H_full, up_H, s_u16, u_g4, up_base, s_hat_base, out_base);
        }
    } else {
        if (n_m == 1u) {
            qwen4_hc_up_gate_mix_v4<1, false, USE_SLC>(args, 1u, global_wave, total_waves, lane, H_full, up_H, s_u16, u_g4, up_base, s_hat_base, out_base);
        } else {
            qwen4_hc_up_gate_mix_v4<6, false, USE_SLC>(args, n_m, global_wave, total_waves, lane, H_full, up_H, s_u16, u_g4, up_base, s_hat_base, out_base);
        }
    }
}

template <bool USE_LDS>
__device__ __forceinline__ void qwen4_hc_up_gate_mix_dispatch(
    const Hix2Qwen4HcUpGateMixArgs& args,
    uint32_t n_m,
    uint32_t global_wave,
    uint32_t total_waves,
    uint32_t lane,
    uint32_t H_full,
    uint32_t up_H,
    bool can_v4,
    bool can_u32,
    bool use_slc,
    uint16_t (&s_u16)[3072],
    G_CPTR(uint16_t) u_base,
    G_CPTR(uint4) u_g4,
    G_CPTR(uint16_t) up_base,
    G_CPTR(uint16_t) s_hat_base,
    G_PTR(uint16_t) out_base) {
    if (can_v4) {
        if (use_slc) {
            qwen4_hc_up_gate_mix_dispatch_slc<USE_LDS, true>(args, n_m, global_wave, total_waves, lane, H_full, up_H, s_u16, u_g4, up_base, s_hat_base, out_base);
        } else {
            qwen4_hc_up_gate_mix_dispatch_slc<USE_LDS, false>(args, n_m, global_wave, total_waves, lane, H_full, up_H, s_u16, u_g4, up_base, s_hat_base, out_base);
        }
    } else {
        qwen4_hc_up_gate_mix_scalar<USE_LDS>(args, n_m, global_wave, total_waves, lane, H_full, up_H, can_u32, s_u16, u_base, up_base, s_hat_base, out_base);
    }
}

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1151__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
extern "C" __global__ __launch_bounds__(128, 16) __attribute__((amdgpu_num_vgpr(80)))
#pragma clang diagnostic pop
#else
extern "C" __global__ __launch_bounds__(128, 12)
#endif
void hix2_qwen4_hc_up_gate_mix_f16(Hix2Qwen4HcUpGateMixArgs args) {
    alignas(16) __shared__ uint16_t s_u16[3072];
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * 6u;
    if (m_base >= args.m_tokens) return;
    const uint32_t rem_m = args.m_tokens - m_base;
    const uint32_t n_m = (rem_m < 6u) ? rem_m : 6u;
    const uint32_t global_wave = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const uint32_t total_waves = static_cast<uint32_t>(gridDim.x) * 4u;

    const uint32_t R = args.r_hc;
    const uint32_t H = args.hidden_size;
    const bool up_w_is_full = (args.pad & 0x80000000u) != 0u;
    const uint32_t H_full = ((args.pad & 0xFFFFu) != 0u) ? (args.pad & 0xFFFFu) : H;
    const uint32_t h_off = (args.pad >> 16) & 0x7FFFu;
    const uint32_t up_H = up_w_is_full ? H_full : H;
    const uint32_t HC = args.hc_count;
    G_CPTR(uint16_t) u_base = reinterpret_cast<G_CPTR(uint16_t)>(args.hc_u_va) + static_cast<uint64_t>(m_base) * R;
    const bool use_lds = (n_m * R <= 3072u);
    if (use_lds) {
        const uint32_t tot_u = n_m * R;
        for (uint32_t p = tid; p < tot_u; p += 128u) {
            s_u16[p] = u_base[p];
        }
        __syncthreads();
    }

    const bool can_v4 = ((R & 7u) == 0u) && ((args.up_w_va & 15ull) == 0ull) &&
                        (use_lds || ((reinterpret_cast<uint64_t>(u_base) & 15ull) == 0ull));
    const bool can_u32 = ((R & 1u) == 0u) && ((args.up_w_va & 3ull) == 0ull) &&
                         (use_lds || ((reinterpret_cast<uint64_t>(u_base) & 3ull) == 0ull));
    const bool use_slc = (static_cast<uint32_t>(gridDim.y) == 1u);
    G_CPTR(uint4) u_g4 = reinterpret_cast<G_CPTR(uint4)>(u_base);
    G_CPTR(uint16_t) up_base = reinterpret_cast<G_CPTR(uint16_t)>(args.up_w_va) +
                               (up_w_is_full ? static_cast<uint64_t>(h_off) * R : 0ull);
    G_CPTR(uint16_t) s_hat_base = reinterpret_cast<G_CPTR(uint16_t)>(args.s_hat_va) +
                                   static_cast<uint64_t>(m_base) * HC * H_full + h_off;
    G_PTR(uint16_t) out_base = reinterpret_cast<G_PTR(uint16_t)>(args.out_va) +
                               static_cast<uint64_t>(m_base) * H;

    if (use_lds) {
        qwen4_hc_up_gate_mix_dispatch<true>(args, n_m, global_wave, total_waves, lane, H_full, up_H, can_v4, can_u32, use_slc, s_u16, u_base, u_g4, up_base, s_hat_base, out_base);
    } else {
        qwen4_hc_up_gate_mix_dispatch<false>(args, n_m, global_wave, total_waves, lane, H_full, up_H, can_v4, can_u32, use_slc, s_u16, u_base, u_g4, up_base, s_hat_base, out_base);
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_hc_inj_f16(Hix2Qwen4HcDownSiluInjArgs args) {
    __shared__ float lds_red[4][8];
    __shared__ float lds_one[8];
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens || args.inj_w_va == 0ull || args.hc_inj_out_va == 0ull) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t K = args.hch_cols;
    const uint32_t HC = args.hc_count;
    G_CPTR(uint16_t) x_f16 = reinterpret_cast<G_CPTR(uint16_t)>(args.s_hat_va) + static_cast<uint64_t>(t) * K;
    G_PTR(uint16_t) out_f16 = reinterpret_cast<G_PTR(uint16_t)>(args.hc_inj_out_va) + static_cast<uint64_t>(t) * HC;

    if ((K & 7u) == 0u && ((reinterpret_cast<uint64_t>(x_f16) | args.inj_w_va) & 15ull) == 0ull) {
        const uint32_t nv4 = K >> 3;
        G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(x_f16);
        for (uint32_t c0 = 0u; c0 < HC; c0 += 4u) {
            const uint32_t c_rem = ((HC - c0) < 4u) ? (HC - c0) : 4u;
            G_CPTR(uint4) w0 = reinterpret_cast<G_CPTR(uint4)>(args.inj_w_va) + static_cast<uint64_t>(c0 + 0u) * nv4;
            G_CPTR(uint4) w1 = reinterpret_cast<G_CPTR(uint4)>(args.inj_w_va) + static_cast<uint64_t>(c0 + ((c_rem > 1u) ? 1u : 0u)) * nv4;
            G_CPTR(uint4) w2 = reinterpret_cast<G_CPTR(uint4)>(args.inj_w_va) + static_cast<uint64_t>(c0 + ((c_rem > 2u) ? 2u : 0u)) * nv4;
            G_CPTR(uint4) w3 = reinterpret_cast<G_CPTR(uint4)>(args.inj_w_va) + static_cast<uint64_t>(c0 + ((c_rem > 3u) ? 3u : 0u)) * nv4;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (uint32_t p = tid; p < nv4; p += 256u) {
                const uint4 xv = x4[p];
                const uint4 v0 = w0[p];
                const uint4 v1 = w1[p];
                const uint4 v2 = w2[p];
                const uint4 v3 = w3[p];
                d0 = hix2_dot2_u32(xv.x, v0.x, d0); d0 = hix2_dot2_u32(xv.y, v0.y, d0);
                d0 = hix2_dot2_u32(xv.z, v0.z, d0); d0 = hix2_dot2_u32(xv.w, v0.w, d0);
                d1 = hix2_dot2_u32(xv.x, v1.x, d1); d1 = hix2_dot2_u32(xv.y, v1.y, d1);
                d1 = hix2_dot2_u32(xv.z, v1.z, d1); d1 = hix2_dot2_u32(xv.w, v1.w, d1);
                d2 = hix2_dot2_u32(xv.x, v2.x, d2); d2 = hix2_dot2_u32(xv.y, v2.y, d2);
                d2 = hix2_dot2_u32(xv.z, v2.z, d2); d2 = hix2_dot2_u32(xv.w, v2.w, d2);
                d3 = hix2_dot2_u32(xv.x, v3.x, d3); d3 = hix2_dot2_u32(xv.y, v3.y, d3);
                d3 = hix2_dot2_u32(xv.z, v3.z, d3); d3 = hix2_dot2_u32(xv.w, v3.w, d3);
            }
            hix2_wave_sum4_f32(d0, d1, d2, d3);
            if (lane == 0u) {
                lds_red[0][wave] = d0;
                lds_red[1][wave] = d1;
                lds_red[2][wave] = d2;
                lds_red[3][wave] = d3;
            }
            __syncthreads();
            if (tid < c_rem) {
                float sum = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) sum += lds_red[tid][w];
                out_f16[c0 + tid] = hix2_f2h_bits(sum);
            }
            if (c0 + 4u < HC) __syncthreads();
        }
        return;
    }

    for (uint32_t c = 0u; c < HC; ++c) {
        G_CPTR(uint16_t) w_f16 = reinterpret_cast<G_CPTR(uint16_t)>(args.inj_w_va) + static_cast<uint64_t>(c) * K;
        float acc = 0.0f;
        for (uint32_t i = tid; i < K; i += 256u) {
            acc += hix2_h_bits2f(x_f16[i]) * hix2_h_bits2f(w_f16[i]);
        }
        const float sum = hix2_block_sum_256_f32(acc, lds_one);
        if (tid == 0u) out_f16[c] = hix2_f2h_bits(sum);
    }
}

__device__ __forceinline__ hix2_gemm_detail::u32x4 qwen4_mask_f16x8(hix2_gemm_detail::u32x4 v, int rem) {
    if (rem >= 8) return v;
    if (rem <= 0) return hix2_gemm_detail::u32x4{0u, 0u, 0u, 0u};
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const int lo = w * 2;
        if (rem <= lo) {
            v[w] = 0u;
        } else if (rem == lo + 1) {
            v[w] &= 0x0000FFFFu;
        }
    }
    return v;
}

__device__ __forceinline__ hix2_gemm_detail::u32x4 qwen4_load_f16x8_byte_off(
    uint64_t base_va,
    uint32_t byte_off,
    int rem) {
    hix2_gemm_detail::u32x4 out{0u, 0u, 0u, 0u};
    G_CPTR(uint16_t) p = reinterpret_cast<G_CPTR(uint16_t)>(base_va + byte_off);
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t lo = (w * 2 < rem) ? static_cast<uint32_t>(p[w * 2]) : 0u;
        const uint32_t hi = (w * 2 + 1 < rem) ? static_cast<uint32_t>(p[w * 2 + 1]) : 0u;
        out[w] = lo | (hi << 16);
    }
    return out;
}

template <class P>
__device__ __forceinline__ void qwen4_hc_compute_stage(
    hix2_kir::KirMmaTile<P, true>& acc,
    const char* as,
    const char* bs,
    int wm,
    int wn,
    int l16,
    int ty,
    int tx,
    int swa,
    int swb) {
#if !defined(HIX2_RDNA3)
    if constexpr (P::BM > 32) {
        using Frag = typename hix2_kir::KirMmaTile<P, true>::Frag;
        #pragma unroll 1
        for (int kk = 0; kk < P::BK; kk += P::KSTEP) {
            Frag bf[P::TN];
            #pragma unroll
            for (int j = 0; j < P::TN; ++j) {
                bf[j] = *reinterpret_cast<const Frag*>(bs + (tx + P::TX * j) * P::LD * 2 + P::frag_off(kk, swb));
            }
            #pragma unroll
            for (int i = 0; i < P::TM; ++i) {
                const Frag af = *reinterpret_cast<const Frag*>(as + (ty + P::TY * i) * P::LD * 2 + P::frag_off(kk, swa));
                #pragma unroll
                for (int j = 0; j < P::TN; ++j) {
                    #pragma unroll
                    for (int t = 0; t < P::ND; ++t) {
                        acc.acc[i][j] = hix2_dot2_u32(
                            af[t],
                            bf[j][P::BROT ? ((P::ND == 2) ? (1 - t) : (t ^ 1)) : t],
                            acc.acc[i][j]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        return;
    }
#endif
    acc.compute_stage(as, bs, wm, wn, l16, ty, tx, swa, swb);
}

template <class P>
__device__ __forceinline__ void qwen4_hc_up_gate_mix_tiled_run(
    const Hix2Qwen4HcUpGateMixArgs& args) {
    const int M = static_cast<int>(args.m_tokens);
    const int H = static_cast<int>(args.hidden_size);
    const bool up_w_is_full = (args.pad & 0x80000000u) != 0u;
    const int h_off = static_cast<int>((args.pad >> 16) & 0x7FFFu);
    const int h_full = ((args.pad & 0xFFFFu) != 0u) ? static_cast<int>(args.pad & 0xFFFFu) : H;
    const int HC = static_cast<int>(args.hc_count);
    const int K = static_cast<int>(args.r_hc);
    if (M <= 0 || H <= 0 || HC <= 0 || K <= 0) return;

    const int m0 = static_cast<int>(blockIdx.x) * P::BM;
    const int n0 = static_cast<int>(blockIdx.y) * P::BN;
    if (m0 >= M || n0 >= H) return;

    const int nk = (K + P::BK - 1) / P::BK;
    const bool k_tail = (K & (P::BK - 1)) != 0;
    const bool k_sub8 = (K & 7) != 0;
    const bool can_buf = ((K & 1) == 0) && (((args.hc_u_va | args.up_w_va) & 3ull) == 0ull);
    __shared__ __attribute__((aligned(16))) char lds[P::LDS_BYTES];

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid % P::TX;
    const int ty = tid / P::TX;
    const int swa = P::SWZ ? ((ty / P::SRP) & (P::CPR - 1)) : 0;
    const int swb = P::SWZ ? ((tx / P::SRP) & (P::CPR - 1)) : 0;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int wm = wave / P::NWAVES;
    const int wn = wave % P::NWAVES;
#if defined(HIX2_RDNA3)
    const bool wave_live = (m0 + wm * (P::BM / P::MWAVES) < M) && (n0 + wn * (P::BN / P::NWAVES) < H);
#else
    const int w0 = __builtin_amdgcn_readfirstlane(tid) & ~31;
    const bool wave_live = (m0 + w0 / P::TX < M) && (n0 + ((P::TX >= 32) ? (w0 % P::TX) : 0) < H);
#endif

    uint32_t aoff[P::A_PER_T], boff[P::B_PER_T];
    #pragma unroll
    for (int v = 0; v < P::A_PER_T; ++v) {
        const int c = tid + v * P::T;
        const int row = ((c / P::CPR) < (P::BM - 1)) ? (c / P::CPR) : (P::BM - 1);
        const int grow = ((m0 + row) < (M - 1)) ? (m0 + row) : (M - 1);
        aoff[v] = static_cast<uint32_t>((grow * K + (c % P::CPR) * P::CH) * 2);
    }
    #pragma unroll
    for (int v = 0; v < P::B_PER_T; ++v) {
        const int c = tid + v * P::T;
        const int row = ((c / P::CPR) < (P::BN - 1)) ? (c / P::CPR) : (P::BN - 1);
        const int grow = ((n0 + row) < (H - 1)) ? (n0 + row) : (H - 1);
        boff[v] = static_cast<uint32_t>((grow * K + (c % P::CPR) * P::CH) * 2);
    }

    const auto rsa = hix2_kir::kir_make_buffer_rsrc(
        args.hc_u_va, static_cast<uint32_t>(M) * static_cast<uint32_t>(K) * 2u);
    hix2_gemm_detail::u32x4 ra[P::A_PER_T], rb[P::B_PER_T];

    hix2_kir::KirMmaTile<P, true> acc;
    hix2_kir::KirMmaTile<P, true> mix_acc;
    mix_acc.zero();

    G_CPTR(uint16_t) s_hat_base = reinterpret_cast<G_CPTR(uint16_t)>(args.s_hat_va) + h_off;
    G_PTR(uint16_t) out_base = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);

    for (int hc = 0; hc < HC; ++hc) {
        acc.zero();
        const uint64_t up_c_va = args.up_w_va +
            (static_cast<uint64_t>(hc) * static_cast<uint64_t>(up_w_is_full ? h_full : H) +
             (up_w_is_full ? static_cast<uint64_t>(h_off) : 0ull)) *
            static_cast<uint64_t>(K) * 2ull;
        const auto rsw = hix2_kir::kir_make_buffer_rsrc(
            up_c_va, static_cast<uint32_t>(H) * static_cast<uint32_t>(K) * 2u);

        hix2_kir::kir_run_k_loop<64, P::NBUF>(
            0,
            nk,
            [&](int kt) {
                if (can_buf) {
                    hix2_kir::kir_load_tile_ab<P, 0, 0, true>(rsa, rsw, aoff, boff, ra, rb, tid, kt, K, k_tail);
                    if (k_sub8 && kt + 1 == nk) {
                        #pragma unroll
                        for (int v = 0; v < P::A_PER_T; ++v) {
                            const int kc = ((tid + v * P::T) % P::CPR) * P::CH;
                            ra[v] = qwen4_mask_f16x8(ra[v], K - (kt * P::BK + kc));
                        }
                        #pragma unroll
                        for (int v = 0; v < P::B_PER_T; ++v) {
                            const int kc = ((tid + v * P::T) % P::CPR) * P::CH;
                            rb[v] = qwen4_mask_f16x8(rb[v], K - (kt * P::BK + kc));
                        }
                    }
                } else {
                    const uint32_t kb = static_cast<uint32_t>(kt * P::BK * 2);
                    #pragma unroll
                    for (int v = 0; v < P::A_PER_T; ++v) {
                        if (P::A_PER_T * P::T == P::A_CHUNKS || tid + v * P::T < P::A_CHUNKS) {
                            const int kc = ((tid + v * P::T) % P::CPR) * P::CH;
                            ra[v] = qwen4_load_f16x8_byte_off(args.hc_u_va, aoff[v] + kb, K - (kt * P::BK + kc));
                        }
                    }
                    #pragma unroll
                    for (int v = 0; v < P::B_PER_T; ++v) {
                        if (P::B_PER_T * P::T == P::B_CHUNKS || tid + v * P::T < P::B_CHUNKS) {
                            const int kc = ((tid + v * P::T) % P::CPR) * P::CH;
                            rb[v] = qwen4_load_f16x8_byte_off(up_c_va, boff[v] + kb, K - (kt * P::BK + kc));
                        }
                    }
                }
            },
            [&](int buf) { hix2_kir::kir_store_tile_ab_lds<P>(lds, buf, ra, rb, tid); },
            [&](int buf) {
                if (!wave_live) return;
                const char* as = lds + buf * P::STAGE * 2;
                const char* bs = as + P::A_LDS * 2;
                acc.compute_stage(as, bs, wm, wn, l16, ty, tx, swa, swb);
            });

        acc.for_each_with(mix_acc, M, H, m0, n0, wm, wn, lane, tx, ty,
            [&](int row, int col, float g, float m_acc) -> float {
                const float gl = hix2_round_f16_f(g);
                const float sig = 1.0f / (1.0f + hw_exp2_f32(-gl * HIX2_LOG2E));
                const uint64_t sh_off = (static_cast<uint64_t>(row) * HC + hc) * h_full + col;
                return m_acc + sig * hix2_h_bits2f(s_hat_base[sh_off]);
            });
        if (hc + 1 < HC) __syncthreads();
    }

    mix_acc.for_each_elem(M, H, m0, n0, wm, wn, lane, tx, ty, [&](int row, int col, float v) {
        out_base[static_cast<uint64_t>(row) * H + col] = hix2_f2h_bits(v * args.inv_hc);
    });
}

using HcUp32x64 = hix2_gemm_detail::GemmDesign<32, 64, 32, 4, 4, 2, 0, 0, true, 1, 2>;
using HcUp64x64 = hix2_gemm_detail::GemmDesign<64, 64, 32, 8, 4, 2, 0, 0, true, 1, 2>;

#if defined(HIX2_RDNA3)
extern "C" __global__ __launch_bounds__(HcUp32x64::T, 4)
#else
extern "C" __global__ __launch_bounds__(HcUp32x64::T, 8)
#endif
void hix2_qwen4_hc_up_gate_mix_32x64_f16(Hix2Qwen4HcUpGateMixArgs args) {
    qwen4_hc_up_gate_mix_tiled_run<HcUp32x64>(args);
}

extern "C" __global__ __launch_bounds__(HcUp64x64::T)
void hix2_qwen4_hc_up_gate_mix_64x64_f16(Hix2Qwen4HcUpGateMixArgs args) {
    qwen4_hc_up_gate_mix_tiled_run<HcUp64x64>(args);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_hc_quant_rows_i8(Hix2Qwen4HcQuantRowsI8Args args) {
    __shared__ float lds_max[8];
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t K = args.k_cols;
    if (args.n_rows == 0u || K == 0u) return;

    if (static_cast<uint32_t>(gridDim.x) >= args.n_rows && K > 512u) {
        const uint32_t row = static_cast<uint32_t>(blockIdx.x);
        if (row >= args.n_rows) return;

        G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(row) * K;
        G_PTR(int8_t) out_row = reinterpret_cast<G_PTR(int8_t)>(args.out_i8_va) + static_cast<uint64_t>(row) * K;
        G_PTR(float) out_sc = reinterpret_cast<G_PTR(float)>(args.out_sc_va);

        if ((K & 7u) == 0u && ((reinterpret_cast<uint64_t>(x_row) & 15ull) == 0ull) &&
            ((reinterpret_cast<uint64_t>(out_row) & 7ull) == 0ull)) {
            const uint32_t nv4 = K >> 3;
            G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(x_row);
            G_PTR(uint2) out2 = reinterpret_cast<G_PTR(uint2)>(out_row);

            if (nv4 <= 1280u) {
                uint4 xc[5];
                #pragma unroll
                for (uint32_t p = 0u; p < 5u; ++p) {
                    const uint32_t idx = tid + p * 256u;
                    if (idx < nv4) xc[p] = x4[idx];
                }
                float am = 0.0f;
                #pragma unroll
                for (uint32_t p = 0u; p < 5u; ++p) {
                    const uint32_t idx = tid + p * 256u;
                    if (idx < nv4) {
                        const uint32_t words[4] = { xc[p].x, xc[p].y, xc[p].z, xc[p].w };
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            float f0, f1;
                            hix2_unpack_h2_word(words[k], f0, f1);
                            am = fmaxf(am, fmaxf(fabsf(f0), fabsf(f1)));
                        }
                    }
                }
                am = hix2_wave_max_f32(am);
                if (lane == 0u) lds_max[wave] = am;
                __syncthreads();
                const float tok_am = fmaxf(
                    fmaxf(fmaxf(lds_max[0], lds_max[1]), fmaxf(lds_max[2], lds_max[3])),
                    fmaxf(fmaxf(lds_max[4], lds_max[5]), fmaxf(lds_max[6], lds_max[7])));
                const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
                if (tid == 0u) out_sc[row] = tok_am * (1.0f / 127.0f);
                #pragma unroll
                for (uint32_t p = 0u; p < 5u; ++p) {
                    const uint32_t idx = tid + p * 256u;
                    if (idx < nv4) {
                        float f[8];
                        hix2_unpack_h2_word(xc[p].x, f[0], f[1]);
                        hix2_unpack_h2_word(xc[p].y, f[2], f[3]);
                        hix2_unpack_h2_word(xc[p].z, f[4], f[5]);
                        hix2_unpack_h2_word(xc[p].w, f[6], f[7]);
                        const uint32_t p0 = hix2_pack_i8x4_from_f(f[0], f[1], f[2], f[3], inv);
                        const uint32_t p1 = hix2_pack_i8x4_from_f(f[4], f[5], f[6], f[7], inv);
                        out2[idx] = make_uint2(p0, p1);
                    }
                }
                return;
            }

            float am = 0.0f;
            for (uint32_t idx = tid; idx < nv4; idx += 256u) {
                const uint4 v = x4[idx];
                const uint32_t words[4] = { v.x, v.y, v.z, v.w };
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float f0, f1;
                    hix2_unpack_h2_word(words[k], f0, f1);
                    am = fmaxf(am, fmaxf(fabsf(f0), fabsf(f1)));
                }
            }
            am = hix2_wave_max_f32(am);
            if (lane == 0u) lds_max[wave] = am;
            __syncthreads();
            const float tok_am = fmaxf(
                fmaxf(fmaxf(lds_max[0], lds_max[1]), fmaxf(lds_max[2], lds_max[3])),
                fmaxf(fmaxf(lds_max[4], lds_max[5]), fmaxf(lds_max[6], lds_max[7])));
            const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
            if (tid == 0u) out_sc[row] = tok_am * (1.0f / 127.0f);
            for (uint32_t idx = tid; idx < nv4; idx += 256u) {
                const uint4 v = x4[idx];
                float f[8];
                hix2_unpack_h2_word(v.x, f[0], f[1]);
                hix2_unpack_h2_word(v.y, f[2], f[3]);
                hix2_unpack_h2_word(v.z, f[4], f[5]);
                hix2_unpack_h2_word(v.w, f[6], f[7]);
                const uint32_t p0 = hix2_pack_i8x4_from_f(f[0], f[1], f[2], f[3], inv);
                const uint32_t p1 = hix2_pack_i8x4_from_f(f[4], f[5], f[6], f[7], inv);
                out2[idx] = make_uint2(p0, p1);
            }
            return;
        }

        float am = 0.0f;
        for (uint32_t i = tid; i < K; i += 256u) {
            am = fmaxf(am, fabsf(hix2_h_bits2f(x_row[i])));
        }
        am = hix2_wave_max_f32(am);
        if (lane == 0u) lds_max[wave] = am;
        __syncthreads();
        const float tok_am = fmaxf(
            fmaxf(fmaxf(lds_max[0], lds_max[1]), fmaxf(lds_max[2], lds_max[3])),
            fmaxf(fmaxf(lds_max[4], lds_max[5]), fmaxf(lds_max[6], lds_max[7])));
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
        if (tid == 0u) out_sc[row] = tok_am * (1.0f / 127.0f);
        for (uint32_t i = tid; i < K; i += 256u) {
            int q = static_cast<int>(rintf(hix2_h_bits2f(x_row[i]) * inv));
            q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
            out_row[i] = static_cast<int8_t>(q);
        }
        return;
    }

    const uint32_t row = static_cast<uint32_t>(blockIdx.x) * 8u + wave;
    if (row >= args.n_rows) return;

    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(row) * K;
    G_PTR(int8_t) out_row = reinterpret_cast<G_PTR(int8_t)>(args.out_i8_va) + static_cast<uint64_t>(row) * K;
    G_PTR(float) out_sc = reinterpret_cast<G_PTR(float)>(args.out_sc_va);

    if ((K & 7u) == 0u && ((reinterpret_cast<uint64_t>(x_row) & 15ull) == 0ull) &&
        ((reinterpret_cast<uint64_t>(out_row) & 7ull) == 0ull) && K <= 512u) {
        const uint32_t nv4 = K >> 3;
        G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(x_row);
        G_PTR(uint2) out2 = reinterpret_cast<G_PTR(uint2)>(out_row);

        float f0[8];
        float f1[8];
        float am = 0.0f;
        if (lane < nv4) {
            const uint4 v0 = x4[lane];
            hix2_unpack_h2_word(v0.x, f0[0], f0[1]);
            hix2_unpack_h2_word(v0.y, f0[2], f0[3]);
            hix2_unpack_h2_word(v0.z, f0[4], f0[5]);
            hix2_unpack_h2_word(v0.w, f0[6], f0[7]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(f0[i]));
        }
        if (nv4 > 32u && (lane + 32u) < nv4) {
            const uint4 v1 = x4[lane + 32u];
            hix2_unpack_h2_word(v1.x, f1[0], f1[1]);
            hix2_unpack_h2_word(v1.y, f1[2], f1[3]);
            hix2_unpack_h2_word(v1.z, f1[4], f1[5]);
            hix2_unpack_h2_word(v1.w, f1[6], f1[7]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(f1[i]));
        }

        const float tok_am = hix2_wave_max_f32(am);
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
        if (lane == 0u) {
            out_sc[row] = tok_am * (1.0f / 127.0f);
        }
        if (lane < nv4) {
            const uint32_t p0 = hix2_pack_i8x4_from_f(f0[0], f0[1], f0[2], f0[3], inv);
            const uint32_t p1 = hix2_pack_i8x4_from_f(f0[4], f0[5], f0[6], f0[7], inv);
            out2[lane] = make_uint2(p0, p1);
        }
        if (nv4 > 32u && (lane + 32u) < nv4) {
            const uint32_t p0 = hix2_pack_i8x4_from_f(f1[0], f1[1], f1[2], f1[3], inv);
            const uint32_t p1 = hix2_pack_i8x4_from_f(f1[4], f1[5], f1[6], f1[7], inv);
            out2[lane + 32u] = make_uint2(p0, p1);
        }
        return;
    }

    if ((K & 7u) == 0u && ((reinterpret_cast<uint64_t>(x_row) & 15ull) == 0ull) &&
        ((reinterpret_cast<uint64_t>(out_row) & 7ull) == 0ull)) {
        const uint32_t nv4 = K >> 3;
        G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(x_row);
        G_PTR(uint2) out2 = reinterpret_cast<G_PTR(uint2)>(out_row);
        float am = 0.0f;
        for (uint32_t i = lane; i < nv4; i += 32u) {
            const uint4 v = x4[i];
            const uint32_t words[4] = { v.x, v.y, v.z, v.w };
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float f0, f1;
                hix2_unpack_h2_word(words[k], f0, f1);
                am = fmaxf(am, fmaxf(fabsf(f0), fabsf(f1)));
            }
        }
        const float tok_am = hix2_wave_max_f32(am);
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
        if (lane == 0u) out_sc[row] = tok_am * (1.0f / 127.0f);
        for (uint32_t i = lane; i < nv4; i += 32u) {
            const uint4 v = x4[i];
            float f[8];
            hix2_unpack_h2_word(v.x, f[0], f[1]);
            hix2_unpack_h2_word(v.y, f[2], f[3]);
            hix2_unpack_h2_word(v.z, f[4], f[5]);
            hix2_unpack_h2_word(v.w, f[6], f[7]);
            const uint32_t p0 = hix2_pack_i8x4_from_f(f[0], f[1], f[2], f[3], inv);
            const uint32_t p1 = hix2_pack_i8x4_from_f(f[4], f[5], f[6], f[7], inv);
            out2[i] = make_uint2(p0, p1);
        }
        return;
    }

    float am = 0.0f;
    if ((K & 3u) == 0u && ((reinterpret_cast<uint64_t>(x_row) & 7ull) == 0ull)) {
        const uint32_t nv2 = K >> 2;
        G_CPTR(uint2) x2 = reinterpret_cast<G_CPTR(uint2)>(x_row);
        for (uint32_t i = lane; i < nv2; i += 32u) {
            const uint2 v = x2[i];
            float a0, a1, a2, a3;
            hix2_unpack_h2_word(v.x, a0, a1);
            hix2_unpack_h2_word(v.y, a2, a3);
            am = fmaxf(am, fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3))));
        }
        const float tok_am = hix2_wave_max_f32(am);
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
        if (lane == 0u) out_sc[row] = tok_am * (1.0f / 127.0f);
        if ((reinterpret_cast<uint64_t>(out_row) & 3ull) == 0ull) {
            G_PTR(uint32_t) out4 = reinterpret_cast<G_PTR(uint32_t)>(out_row);
            for (uint32_t i = lane; i < nv2; i += 32u) {
                const uint2 v = x2[i];
                float a0, a1, a2, a3;
                hix2_unpack_h2_word(v.x, a0, a1);
                hix2_unpack_h2_word(v.y, a2, a3);
                out4[i] = hix2_pack_i8x4_from_f(a0, a1, a2, a3, inv);
            }
            return;
        }
    } else {
        for (uint32_t i = lane; i < K; i += 32u) {
            am = fmaxf(am, fabsf(hix2_h_bits2f(x_row[i])));
        }
    }

    const float tok_am = hix2_wave_max_f32(am);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
    if (lane == 0u) out_sc[row] = tok_am * (1.0f / 127.0f);
    for (uint32_t i = lane; i < K; i += 32u) {
        int q = static_cast<int>(rintf(hix2_h_bits2f(x_row[i]) * inv));
        q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
        out_row[i] = static_cast<int8_t>(q);
    }
}

__device__ __forceinline__ uint4 qwen4_load_i8x16(
    G_CPTR(int8_t) row_ptr,
    int k_byte,
    int K,
    bool fast_vec4) {
    if (fast_vec4) {
        return *reinterpret_cast<G_CPTR(uint4)>(row_ptr + k_byte);
    }
    if (k_byte >= K) return make_uint4(0u, 0u, 0u, 0u);
    if (k_byte + 16 <= K && ((reinterpret_cast<uint64_t>(row_ptr + k_byte) & 15ull) == 0ull)) {
        return *reinterpret_cast<G_CPTR(uint4)>(row_ptr + k_byte);
    }
    uint32_t w[4] = {0u, 0u, 0u, 0u};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t packed = 0u;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int idx = k_byte + i * 4 + b;
            if (idx < K) {
                packed |= static_cast<uint32_t>(static_cast<uint8_t>(row_ptr[idx])) << (b * 8);
            }
        }
        w[i] = packed;
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

template <int BM, int BN, int T_THREADS, bool SHAT_I8 = false>
__device__ __forceinline__ void qwen4_hc_up_gate_mix_i8_run(
    const Hix2Qwen4HcUpGateMixI8Args& args) {
    static_assert(BM == 64 && (BN == 64 || BN == 128), "Supported BM/BN tiles");
    static_assert(T_THREADS == 256, "Supported thread count");

    const int M = static_cast<int>(hix2_readfirst_u32(args.m_tokens));
    const int H = static_cast<int>(hix2_readfirst_u32(args.hidden_size));
    const int HC = static_cast<int>(hix2_readfirst_u32(args.hc_count));
    const int K = static_cast<int>(hix2_readfirst_u32(args.r_hc));
    if (M <= 0 || H <= 0 || HC <= 0 || K <= 0) return;

    const int gm = (M + BM - 1) / BM;
    const int gn = (H + BN - 1) / BN;
    int tm = static_cast<int>(hix2_readfirst_u32(static_cast<uint32_t>(blockIdx.x)));
    int tn = static_cast<int>(hix2_readfirst_u32(static_cast<uint32_t>(blockIdx.y)));
    if (tm >= gm || tn >= gn) return;

    if (gm > 1 && gn > 1) {
        constexpr int kRastM = 8;
        const int lin = tm * gn + tn;
        const int per_grp = kRastM * gn;
        const int grp = lin / per_grp;
        const int in_grp = lin - grp * per_grp;
        const int m_grp = grp * kRastM;
        const int m_rem = gm - m_grp;
        const int m_width = (m_rem < kRastM) ? m_rem : kRastM;
        const int n_idx = in_grp / m_width;
        const int m_off = in_grp - n_idx * m_width;
        tm = hix2_readfirst_u32(static_cast<uint32_t>(m_grp + m_off));
        tn = hix2_readfirst_u32(static_cast<uint32_t>((grp & 1) ? (gn - 1 - n_idx) : n_idx));
    }

    const int m0 = tm * BM;
    const int n0 = tn * BN;
    if (m0 >= M || n0 >= H) return;

    const uint32_t pad_u = hix2_readfirst_u32(args.pad);
    const bool up_w_is_full = (pad_u & 0x80000000u) != 0u;
    const int h_off = static_cast<int>((pad_u >> 16) & 0x7FFFu);
    const int h_full = ((pad_u & 0xFFFFu) != 0u) ? static_cast<int>(pad_u & 0xFFFFu) : H;
    const int up_H = up_w_is_full ? h_full : H;
    const bool cached_a = (K <= 320);
    const bool fast_io = ((K & 63) == 0) &&
                         ((args.hc_u_i8_va & 15ull) == 0ull) &&
                         ((args.up_w_i8_va & 15ull) == 0ull) &&
                         ((H & 3) == 0) && ((h_full & 3) == 0) && ((h_off & 3) == 0) && ((up_H & 3) == 0) &&
                         ((args.s_hat_va & 7ull) == 0ull) &&
                         ((args.out_va & 7ull) == 0ull) &&
                         ((args.up_w_sc_va & 15ull) == 0ull);

    constexpr int kLdsAWords = 80 * BM;
    constexpr int kLdsWWords = 16 * BN;
    __shared__ __attribute__((aligned(16))) uint32_t lds[kLdsAWords + kLdsWWords];
    __shared__ float sh_xsc[BM];
    __shared__ float sh_shat_sc[SHAT_I8 ? BM : 1];
    uint32_t (*s_a)[BM] = reinterpret_cast<uint32_t (*)[BM]>(lds);
    uint32_t (*lds_w)[BN] = reinterpret_cast<uint32_t (*)[BN]>(lds + kLdsAWords);

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = static_cast<int>(hix2_readfirst_u32(static_cast<uint32_t>(tid >> 5)));
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const int nk = (K + 63) >> 6;

    G_CPTR(int8_t) a_base = reinterpret_cast<G_CPTR(int8_t)>(args.hc_u_i8_va);
    G_CPTR(float) x_sc_base = reinterpret_cast<G_CPTR(float)>(args.hc_u_sc_va);
    if (tid < BM) {
        sh_xsc[tid] = (m0 + tid < M) ? x_sc_base[m0 + tid] : 0.0f;
        if constexpr (SHAT_I8) {
            sh_shat_sc[tid] = (m0 + tid < M)
                ? reinterpret_cast<G_CPTR(float)>(args.s_hat_sc_va)[m0 + tid]
                : 0.0f;
        }
    }

    auto load_a_chunk = [&](int kt_base_quad, int nk_quads_load, int lds_kw_base) __attribute__((always_inline)) {
        const int k4 = tid & 3;
        const int r = tid >> 2;
        const int k_byte = (kt_base_quad + k4) * 16;
        const bool k_ok = (k4 < nk_quads_load) && (k_byte < K);
        const uint32_t swz = static_cast<uint32_t>(k4 << 3);
        const int kw0 = lds_kw_base + k4 * 4;
        const int grow = m0 + r;
        uint4 av = make_uint4(0u, 0u, 0u, 0u);
        if (k_ok && grow < M) {
            av = qwen4_load_i8x16(a_base + static_cast<uint64_t>(grow) * K, k_byte, K, fast_io);
        }
        const int col = r ^ static_cast<int>(swz);
        s_a[kw0 + 0][col] = av.x;
        s_a[kw0 + 1][col] = av.y;
        s_a[kw0 + 2][col] = av.z;
        s_a[kw0 + 3][col] = av.w;
    };

    if (cached_a) {
        const int total_quads = (K + 15) >> 4;
        for (int q0 = 0; q0 < total_quads; q0 += 4) {
            const int rem_q = total_quads - q0;
            load_a_chunk(q0, (rem_q < 4) ? rem_q : 4, q0 * 4);
        }
    } else if (nk > 0) {
        load_a_chunk(0, 4, 0);
    }

    const int b_k4 = tid & 3;
    const int b_r0 = tid >> 2;
    const uint64_t b_stride_hc = static_cast<uint64_t>(up_H) * K;
    const uint64_t up_base_va = args.up_w_i8_va +
                                (up_w_is_full ? static_cast<uint64_t>(h_off) * K : 0ull);
    const uint64_t b_tile_base = up_base_va + static_cast<uint64_t>(n0) * K;
    const uint32_t b_row_off = static_cast<uint32_t>(b_r0 * K);
    const bool b_v0 = (n0 + b_r0 < H);
    const bool b_v1 = (BN == 128) && (n0 + 64 + b_r0 < H);

    auto load_b_regs = [&](int hc, int kt, uint4& pb0, uint4& pb1) __attribute__((always_inline)) {
        const int k_byte = kt * 64 + b_k4 * 16;
        const uint64_t hc_base_raw = b_tile_base + static_cast<uint64_t>(hc) * b_stride_hc;
        const uint64_t hc_base = static_cast<uint64_t>(hix2_readfirst_u32(static_cast<uint32_t>(hc_base_raw))) |
                                 (static_cast<uint64_t>(hix2_readfirst_u32(static_cast<uint32_t>(hc_base_raw >> 32))) << 32);
        if (fast_io) {
            if (b_v0) {
                pb0 = *reinterpret_cast<G_CPTR(uint4)>(reinterpret_cast<G_CPTR(int8_t)>(hc_base + b_row_off) + k_byte);
            } else {
                pb0 = make_uint4(0u, 0u, 0u, 0u);
            }
            if constexpr (BN == 128) {
                if (b_v1) {
                    pb1 = *reinterpret_cast<G_CPTR(uint4)>(reinterpret_cast<G_CPTR(int8_t)>(hc_base + 64ull * K + b_row_off) + k_byte);
                } else {
                    pb1 = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            pb0 = (b_v0 && k_byte < K)
                ? qwen4_load_i8x16(reinterpret_cast<G_CPTR(int8_t)>(hc_base + b_row_off), k_byte, K, fast_io)
                : make_uint4(0u, 0u, 0u, 0u);
            if constexpr (BN == 128) {
                pb1 = (b_v1 && k_byte < K)
                    ? qwen4_load_i8x16(reinterpret_cast<G_CPTR(int8_t)>(hc_base + 64ull * K + b_row_off), k_byte, K, fast_io)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    auto store_b_regs = [&](uint4 pb0, uint4 pb1) __attribute__((always_inline)) {
        const uint32_t swz = static_cast<uint32_t>(b_k4 << 3);
        const int kw0 = b_k4 * 4;
        const int c0 = b_r0 ^ static_cast<int>(swz);
        lds_w[kw0 + 0][c0] = pb0.x;
        lds_w[kw0 + 1][c0] = pb0.y;
        lds_w[kw0 + 2][c0] = pb0.z;
        lds_w[kw0 + 3][c0] = pb0.w;
        if constexpr (BN == 128) {
            const int c1 = (64 + b_r0) ^ static_cast<int>(swz);
            lds_w[kw0 + 0][c1] = pb1.x;
            lds_w[kw0 + 1][c1] = pb1.y;
            lds_w[kw0 + 2][c1] = pb1.z;
            lds_w[kw0 + 3][c1] = pb1.w;
        }
    };

    uint4 pb0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 pb1 = make_uint4(0u, 0u, 0u, 0u);
    if (nk > 0) {
        load_b_regs(0, 0, pb0, pb1);
    }

    constexpr int kTM = 4;
    constexpr int kTN = (BN == 64) ? 4 : 8;
    uint32_t mix_pk[kTM][kTN / 2];
    #pragma unroll
    for (int mi = 0; mi < kTM; ++mi) {
        #pragma unroll
        for (int p = 0; p < kTN / 2; ++p) mix_pk[mi][p] = 0u;
    }

    if (cached_a) {
        __syncthreads();
    } else if (tid < BM) {
        // Ensure sh_xsc is visible before first epilogue (next __syncthreads() covers it anyway).
    }

    G_CPTR(float) up_sc_base = reinterpret_cast<G_CPTR(float)>(args.up_w_sc_va) +
                               (up_w_is_full ? static_cast<uint64_t>(h_off) : 0ull);
    G_PTR(uint16_t) out_base = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);

    #pragma nounroll
    for (int hc = 0; hc < HC; ++hc) {
        int32_t acc[kTM][kTN];
        #pragma unroll
        for (int mi = 0; mi < kTM; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < kTN; ++ni) acc[mi][ni] = 0;
        }

        #pragma nounroll
        for (int kt = 0; kt < nk; ++kt) {
            store_b_regs(pb0, pb1);
            __syncthreads();

            const int next_kt = kt + 1;
            if (next_kt < nk) {
                load_b_regs(hc, next_kt, pb0, pb1);
            } else if (hc + 1 < HC) {
                load_b_regs(hc + 1, 0, pb0, pb1);
            }

            const int rem_bytes = K - kt * 64;
            const int k_words = fast_io ? 16 : ((rem_bytes < 64) ? ((rem_bytes + 3) >> 2) : 16);
            const int a_k0 = cached_a ? (kt * 16) : 0;

            uint32_t ln = lane;
            asm volatile("" : "+v"(ln));
            const uint32_t m_base_v = static_cast<uint32_t>(wave) * 8u + (ln >> 4) * 4u;
            const uint32_t c0_v = (ln & 15u) * 4u;

            if constexpr (BN == 128) {
                const uint32_t c1_v = c0_v + 64u;
                auto dot_4x4 = [&](int col_off, uint4 bv, uint4 av) __attribute__((always_inline)) {
                    #pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        const uint32_t av_m = (mi == 0) ? av.x : ((mi == 1) ? av.y : ((mi == 2) ? av.z : av.w));
                        acc[mi][col_off + 0] = sdot4_i8(static_cast<int32_t>(bv.x), static_cast<int32_t>(av_m), acc[mi][col_off + 0]);
                        acc[mi][col_off + 1] = sdot4_i8(static_cast<int32_t>(bv.y), static_cast<int32_t>(av_m), acc[mi][col_off + 1]);
                        acc[mi][col_off + 2] = sdot4_i8(static_cast<int32_t>(bv.z), static_cast<int32_t>(av_m), acc[mi][col_off + 2]);
                        acc[mi][col_off + 3] = sdot4_i8(static_cast<int32_t>(bv.w), static_cast<int32_t>(av_m), acc[mi][col_off + 3]);
                    }
                };
                int kp = 0;
                #pragma nounroll
                for (; kp + 2 <= k_words; kp += 2) {
                    const uint32_t k0 = static_cast<uint32_t>(kp);
                    const uint32_t ak0 = static_cast<uint32_t>(a_k0) + k0;
                    const uint32_t sa_col = m_base_v ^ ((ak0 & 12u) << 1);
                    const uint32_t sb_c0 = c0_v ^ ((k0 & 12u) << 1);
                    const uint32_t sb_c1 = c1_v ^ ((k0 & 12u) << 1);
                    const uint4 av0 = *reinterpret_cast<const uint4*>(&s_a[ak0 + 0u][sa_col]);
                    const uint4 b0_0 = *reinterpret_cast<const uint4*>(&lds_w[k0 + 0u][sb_c0]);
                    const uint4 b1_0 = *reinterpret_cast<const uint4*>(&lds_w[k0 + 0u][sb_c1]);
                    __builtin_amdgcn_sched_barrier(0);
                    const uint4 av1 = *reinterpret_cast<const uint4*>(&s_a[ak0 + 1u][sa_col]);
                    const uint4 b0_1 = *reinterpret_cast<const uint4*>(&lds_w[k0 + 1u][sb_c0]);
                    const uint4 b1_1 = *reinterpret_cast<const uint4*>(&lds_w[k0 + 1u][sb_c1]);
                    __builtin_amdgcn_sched_barrier(0);
                    dot_4x4(0, b0_0, av0);
                    dot_4x4(4, b1_0, av0);
                    dot_4x4(0, b0_1, av1);
                    dot_4x4(4, b1_1, av1);
                }
                if (!fast_io && kp < k_words) {
                    const uint32_t k_u = static_cast<uint32_t>(kp);
                    const uint32_t ak_u = static_cast<uint32_t>(a_k0) + k_u;
                    const uint4 av = *reinterpret_cast<const uint4*>(&s_a[ak_u][m_base_v ^ ((ak_u & 12u) << 1)]);
                    const uint4 b0 = *reinterpret_cast<const uint4*>(&lds_w[k_u][c0_v ^ ((k_u & 12u) << 1)]);
                    const uint4 b1 = *reinterpret_cast<const uint4*>(&lds_w[k_u][c1_v ^ ((k_u & 12u) << 1)]);
                    dot_4x4(0, b0, av);
                    dot_4x4(4, b1, av);
                }
            } else {
                int kp = 0;
                #pragma nounroll
                for (; kp + 2 <= k_words; kp += 2) {
                    const uint32_t k0 = static_cast<uint32_t>(kp);
                    const uint32_t ak0 = static_cast<uint32_t>(a_k0) + k0;
                    const uint32_t sa_col = m_base_v ^ ((ak0 & 12u) << 1);
                    const uint32_t sb_c0 = c0_v ^ ((k0 & 12u) << 1);
                    const uint4 av0 = *reinterpret_cast<const uint4*>(&s_a[ak0 + 0u][sa_col]);
                    const uint4 b0_0 = *reinterpret_cast<const uint4*>(&lds_w[k0 + 0u][sb_c0]);
                    __builtin_amdgcn_sched_barrier(0);
                    const uint4 av1 = *reinterpret_cast<const uint4*>(&s_a[ak0 + 1u][sa_col]);
                    const uint4 b0_1 = *reinterpret_cast<const uint4*>(&lds_w[k0 + 1u][sb_c0]);
                    __builtin_amdgcn_sched_barrier(0);
                    #pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        const uint32_t av_m = (mi == 0) ? av0.x : ((mi == 1) ? av0.y : ((mi == 2) ? av0.z : av0.w));
                        acc[mi][0] = sdot4_i8(static_cast<int32_t>(b0_0.x), static_cast<int32_t>(av_m), acc[mi][0]);
                        acc[mi][1] = sdot4_i8(static_cast<int32_t>(b0_0.y), static_cast<int32_t>(av_m), acc[mi][1]);
                        acc[mi][2] = sdot4_i8(static_cast<int32_t>(b0_0.z), static_cast<int32_t>(av_m), acc[mi][2]);
                        acc[mi][3] = sdot4_i8(static_cast<int32_t>(b0_0.w), static_cast<int32_t>(av_m), acc[mi][3]);
                    }
                    #pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        const uint32_t av_m = (mi == 0) ? av1.x : ((mi == 1) ? av1.y : ((mi == 2) ? av1.z : av1.w));
                        acc[mi][0] = sdot4_i8(static_cast<int32_t>(b0_1.x), static_cast<int32_t>(av_m), acc[mi][0]);
                        acc[mi][1] = sdot4_i8(static_cast<int32_t>(b0_1.y), static_cast<int32_t>(av_m), acc[mi][1]);
                        acc[mi][2] = sdot4_i8(static_cast<int32_t>(b0_1.z), static_cast<int32_t>(av_m), acc[mi][2]);
                        acc[mi][3] = sdot4_i8(static_cast<int32_t>(b0_1.w), static_cast<int32_t>(av_m), acc[mi][3]);
                    }
                }
                if (!fast_io && kp < k_words) {
                    const uint32_t k_u = static_cast<uint32_t>(kp);
                    const uint32_t ak_u = static_cast<uint32_t>(a_k0) + k_u;
                    const uint4 av = *reinterpret_cast<const uint4*>(&s_a[ak_u][m_base_v ^ ((ak_u & 12u) << 1)]);
                    const uint4 b0 = *reinterpret_cast<const uint4*>(&lds_w[k_u][c0_v ^ ((k_u & 12u) << 1)]);
                    #pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        const uint32_t av_m = (mi == 0) ? av.x : ((mi == 1) ? av.y : ((mi == 2) ? av.z : av.w));
                        acc[mi][0] = sdot4_i8(static_cast<int32_t>(b0.x), static_cast<int32_t>(av_m), acc[mi][0]);
                        acc[mi][1] = sdot4_i8(static_cast<int32_t>(b0.y), static_cast<int32_t>(av_m), acc[mi][1]);
                        acc[mi][2] = sdot4_i8(static_cast<int32_t>(b0.z), static_cast<int32_t>(av_m), acc[mi][2]);
                        acc[mi][3] = sdot4_i8(static_cast<int32_t>(b0.w), static_cast<int32_t>(av_m), acc[mi][3]);
                    }
                }
            }

            if (next_kt < nk) {
                __syncthreads();
                if (!cached_a) {
                    const int rem_q = ((K - next_kt * 64) + 15) >> 4;
                    load_a_chunk(next_kt * 4, (rem_q < 4) ? rem_q : 4, 0);
                }
            } else if (hc + 1 < HC) {
                __syncthreads();
                if (!cached_a) {
                    load_a_chunk(0, 4, 0);
                }
            }
        }

        const int m_wave_base = wave * 8 + static_cast<int>((lane >> 4) * 4u);
        const int col0 = n0 + static_cast<int>((lane & 15u) * 4u);
        const int col1 = col0 + 64;
        const bool vec_c0 = (col0 + 3 < H);
        const bool vec_c1 = (BN == 128) && (col1 + 3 < H);

        G_CPTR(float) w_sc_hc = up_sc_base + static_cast<uint64_t>(hc) * up_H;
        auto accum_half2_f = [&](int mi_idx, int p_idx, float sh0, float sh1, int acc0, int acc1, float xm, float ws0, float ws1) __attribute__((always_inline)) {
            float cur0, cur1;
            hix2_unpack_h2_word(mix_pk[mi_idx][p_idx], cur0, cur1);
            const float g0 = static_cast<float>(acc0) * (xm * ws0);
            const float g1 = static_cast<float>(acc1) * (xm * ws1);
            const float s0 = 1.0f / (1.0f + hw_exp2_f32(-g0 * HIX2_LOG2E));
            const float s1 = 1.0f / (1.0f + hw_exp2_f32(-g1 * HIX2_LOG2E));
            mix_pk[mi_idx][p_idx] = hix2_pack_h2_bits(cur0 + s0 * sh0, cur1 + s1 * sh1);
        };
        auto accum_half2 = [&](int mi_idx, int p_idx, uint32_t sh_word, int acc0, int acc1, float xm, float ws0, float ws1) __attribute__((always_inline)) {
            float sh0, sh1;
            hix2_unpack_h2_word(sh_word, sh0, sh1);
            accum_half2_f(mi_idx, p_idx, sh0, sh1, acc0, acc1, xm, ws0, ws1);
        };

        auto run_epilogue_half = [&](int col_base, int acc_off, int pk_off, bool vec_c) __attribute__((always_inline)) {
            if (fast_io && vec_c) {
                const float4 ws = *reinterpret_cast<G_CPTR(float4)>(w_sc_hc + col_base);
                if constexpr (SHAT_I8) {
                    G_CPTR(int8_t) sh_i8_p = reinterpret_cast<G_CPTR(int8_t)>(args.s_hat_va) + h_off + col_base;
                    #pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        const int row = m0 + m_wave_base + mi;
                        if (row < M) {
                            const float xm = sh_xsc[m_wave_base + mi];
                            const float ssc = sh_shat_sc[m_wave_base + mi];
                            const uint64_t sh_row_off = (static_cast<uint64_t>(row) * HC + hc) * h_full;
                            const uint32_t sv4 = *reinterpret_cast<G_CPTR(uint32_t)>(sh_i8_p + sh_row_off);
                            const float sh0 = static_cast<float>(static_cast<int8_t>(sv4 & 0xFFu)) * ssc;
                            const float sh1 = static_cast<float>(static_cast<int8_t>((sv4 >> 8) & 0xFFu)) * ssc;
                            accum_half2_f(mi, pk_off + 0, sh0, sh1, acc[mi][acc_off + 0], acc[mi][acc_off + 1], xm, ws.x, ws.y);
                            const float sh2 = static_cast<float>(static_cast<int8_t>((sv4 >> 16) & 0xFFu)) * ssc;
                            const float sh3 = static_cast<float>(static_cast<int8_t>((sv4 >> 24) & 0xFFu)) * ssc;
                            accum_half2_f(mi, pk_off + 1, sh2, sh3, acc[mi][acc_off + 2], acc[mi][acc_off + 3], xm, ws.z, ws.w);
                        }
                    }
                } else {
                    G_CPTR(uint16_t) sh_f16_p = reinterpret_cast<G_CPTR(uint16_t)>(args.s_hat_va) + h_off + col_base;
                    #pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        const int row = m0 + m_wave_base + mi;
                        if (row < M) {
                            const float xm = sh_xsc[m_wave_base + mi];
                            const uint64_t sh_row_off = (static_cast<uint64_t>(row) * HC + hc) * h_full;
                            const uint2 sv = *reinterpret_cast<G_CPTR(uint2)>(sh_f16_p + sh_row_off);
                            accum_half2(mi, pk_off + 0, sv.x, acc[mi][acc_off + 0], acc[mi][acc_off + 1], xm, ws.x, ws.y);
                            accum_half2(mi, pk_off + 1, sv.y, acc[mi][acc_off + 2], acc[mi][acc_off + 3], xm, ws.z, ws.w);
                        }
                    }
                }
            } else {
                float ws[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (col_base + j < H) ws[j] = w_sc_hc[col_base + j];
                }
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const int row = m0 + m_wave_base + mi;
                    if (row < M) {
                        const float xm = sh_xsc[m_wave_base + mi];
                        const uint64_t sh_row_off = (static_cast<uint64_t>(row) * HC + hc) * h_full;
                        float cur0, cur1, cur2, cur3;
                        hix2_unpack_h2_word(mix_pk[mi][pk_off + 0], cur0, cur1);
                        hix2_unpack_h2_word(mix_pk[mi][pk_off + 1], cur2, cur3);
                        float cur[4] = {cur0, cur1, cur2, cur3};
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (col_base + j < H) {
                                const float g = static_cast<float>(acc[mi][acc_off + j]) * (xm * ws[j]);
                                const float sig = 1.0f / (1.0f + hw_exp2_f32(-g * HIX2_LOG2E));
                                float shv;
                                if constexpr (SHAT_I8) {
                                    G_CPTR(int8_t) sh_i8_p = reinterpret_cast<G_CPTR(int8_t)>(args.s_hat_va) + h_off;
                                    shv = static_cast<float>(static_cast<int8_t>(sh_i8_p[sh_row_off + col_base + j])) * sh_shat_sc[m_wave_base + mi];
                                } else {
                                    G_CPTR(uint16_t) sh_f16_p = reinterpret_cast<G_CPTR(uint16_t)>(args.s_hat_va) + h_off;
                                    shv = hix2_h_bits2f(sh_f16_p[sh_row_off + col_base + j]);
                                }
                                cur[j] += sig * shv;
                            }
                        }
                        mix_pk[mi][pk_off + 0] = hix2_pack_h2_bits(cur[0], cur[1]);
                        mix_pk[mi][pk_off + 1] = hix2_pack_h2_bits(cur[2], cur[3]);
                    }
                }
            }
        };

        run_epilogue_half(col0, 0, 0, vec_c0);
        if constexpr (BN == 128) {
            run_epilogue_half(col1, 4, 2, vec_c1);
        }
    }

    const int m_wave_base = wave * 8 + static_cast<int>((lane >> 4) * 4u);
    const int col0 = n0 + static_cast<int>((lane & 15u) * 4u);
    const int col1 = col0 + 64;
    const bool vec_c0 = (col0 + 3 < H);
    const bool vec_c1 = (BN == 128) && (col1 + 3 < H);
    const float inv_hc = args.inv_hc;
    #pragma unroll
    for (int mi = 0; mi < kTM; ++mi) {
        const int row = m0 + m_wave_base + mi;
        if (row < M) {
            G_PTR(uint16_t) out_row = out_base + static_cast<uint64_t>(row) * H;
            float v0, v1, v2, v3;
            hix2_unpack_h2_word(mix_pk[mi][0], v0, v1);
            hix2_unpack_h2_word(mix_pk[mi][1], v2, v3);
            if (fast_io && vec_c0) {
                const uint32_t p0 = hix2_pack_h2_bits(v0 * inv_hc, v1 * inv_hc);
                const uint32_t p1 = hix2_pack_h2_bits(v2 * inv_hc, v3 * inv_hc);
                __builtin_nontemporal_store(v2u32{p0, p1}, reinterpret_cast<G_PTR(v2u32)>(out_row + col0));
            } else {
                const float vs[4] = {v0, v1, v2, v3};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (col0 + j < H) out_row[col0 + j] = hix2_f2h_bits(vs[j] * inv_hc);
                }
            }
            if constexpr (BN == 128) {
                float u0, u1, u2, u3;
                hix2_unpack_h2_word(mix_pk[mi][2], u0, u1);
                hix2_unpack_h2_word(mix_pk[mi][3], u2, u3);
                if (fast_io && vec_c1) {
                    const uint32_t p0 = hix2_pack_h2_bits(u0 * inv_hc, u1 * inv_hc);
                    const uint32_t p1 = hix2_pack_h2_bits(u2 * inv_hc, u3 * inv_hc);
                    __builtin_nontemporal_store(v2u32{p0, p1}, reinterpret_cast<G_PTR(v2u32)>(out_row + col1));
                } else {
                    const float us[4] = {u0, u1, u2, u3};
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (col1 + j < H) out_row[col1 + j] = hix2_f2h_bits(us[j] * inv_hc);
                    }
                }
            }
        }
    }
}

#if defined(HIX2_RDNA2)
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8, 8)))
#else
extern "C" __global__ __launch_bounds__(256)
#endif
void hix2_qwen4_hc_up_gate_mix_64x64_i8(Hix2Qwen4HcUpGateMixI8Args args) {
    qwen4_hc_up_gate_mix_i8_run<64, 64, 256>(args);
}

#if defined(HIX2_RDNA2)
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8, 8)))
#else
extern "C" __global__ __launch_bounds__(256)
#endif
void hix2_qwen4_hc_up_gate_mix_64x128_i8(Hix2Qwen4HcUpGateMixI8Args args) {
    qwen4_hc_up_gate_mix_i8_run<64, 128, 256, false>(args);
}

#if defined(HIX2_RDNA2)
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8, 8)))
#else
extern "C" __global__ __launch_bounds__(256)
#endif
void hix2_qwen4_hc_up_gate_mix_64x128_i8_shat8(Hix2Qwen4HcUpGateMixI8Args args) {
    qwen4_hc_up_gate_mix_i8_run<64, 128, 256, true>(args);
}

__device__ __forceinline__ uint32_t qwen4_i8x2_to_h2(uint32_t pk_lo16) {
    const int16_t b0 = static_cast<int16_t>(static_cast<int8_t>(pk_lo16 & 0xFFu));
    const int16_t b1 = static_cast<int16_t>(static_cast<int8_t>((pk_lo16 >> 8) & 0xFFu));
    const uint16_t h0 = __builtin_bit_cast(uint16_t, static_cast<__fp16>(b0));
    const uint16_t h1 = __builtin_bit_cast(uint16_t, static_cast<__fp16>(b1));
    return static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
}

__device__ __forceinline__ uint2 qwen4_load_f16x4(
    G_CPTR(uint16_t) row_ptr,
    int k_elem,
    int K,
    bool fast_vec) {
    if (fast_vec) {
        return *reinterpret_cast<G_CPTR(uint2)>(row_ptr + k_elem);
    }
    if (k_elem >= K) return make_uint2(0u, 0u);
    if (k_elem + 4 <= K && ((reinterpret_cast<uint64_t>(row_ptr + k_elem) & 7ull) == 0ull)) {
        return *reinterpret_cast<G_CPTR(uint2)>(row_ptr + k_elem);
    }
    const uint32_t a0 = (k_elem + 0 < K) ? static_cast<uint32_t>(row_ptr[k_elem + 0]) : 0u;
    const uint32_t a1 = (k_elem + 1 < K) ? static_cast<uint32_t>(row_ptr[k_elem + 1]) : 0u;
    const uint32_t a2 = (k_elem + 2 < K) ? static_cast<uint32_t>(row_ptr[k_elem + 2]) : 0u;
    const uint32_t a3 = (k_elem + 3 < K) ? static_cast<uint32_t>(row_ptr[k_elem + 3]) : 0u;
    return make_uint2(a0 | (a1 << 16), a2 | (a3 << 16));
}

__device__ __forceinline__ void qwen4_hc_inj_dot_word(
    uint4 a_pk,
    uint2 w_h2,
    float& acc0,
    float& acc1,
    float& acc2,
    float& acc3) {
    acc0 = hix2_dot2_u32(qwen4_i8x2_to_h2(a_pk.x), w_h2.x, acc0);
    acc0 = hix2_dot2_u32(qwen4_i8x2_to_h2(a_pk.x >> 16), w_h2.y, acc0);
    acc1 = hix2_dot2_u32(qwen4_i8x2_to_h2(a_pk.y), w_h2.x, acc1);
    acc1 = hix2_dot2_u32(qwen4_i8x2_to_h2(a_pk.y >> 16), w_h2.y, acc1);
    acc2 = hix2_dot2_u32(qwen4_i8x2_to_h2(a_pk.z), w_h2.x, acc2);
    acc2 = hix2_dot2_u32(qwen4_i8x2_to_h2(a_pk.z >> 16), w_h2.y, acc2);
    acc3 = hix2_dot2_u32(qwen4_i8x2_to_h2(a_pk.w), w_h2.x, acc3);
    acc3 = hix2_dot2_u32(qwen4_i8x2_to_h2(a_pk.w >> 16), w_h2.y, acc3);
}

template <int NVECS>
struct Qwen4HcTileVec {
    uint4 v[NVECS];
};

template <int BYTES_PER_T>
__device__ __forceinline__ Qwen4HcTileVec<(BYTES_PER_T >> 4)> qwen4_hc_load_tile(
    G_CPTR(int8_t) ptr,
    int kt,
    int seg,
    int BK,
    int K,
    bool fast_io) {
    constexpr int NVECS = BYTES_PER_T >> 4;
    Qwen4HcTileVec<NVECS> out;
    const int kb = kt * BK + seg * BYTES_PER_T;
    if (ptr != nullptr && (fast_io || kb < K)) {
        if (fast_io) {
            #pragma unroll
            for (int i = 0; i < NVECS; ++i) {
                out.v[i] = *reinterpret_cast<G_CPTR(uint4)>(ptr + kb + i * 16);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < NVECS; ++i) {
                out.v[i] = qwen4_load_i8x16(ptr, kb + i * 16, K, false);
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < NVECS; ++i) {
            out.v[i] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    return out;
}

template <int BK_WORDS, int ROWS, int BK, int BYTES_PER_T>
__device__ __forceinline__ void qwen4_hc_store_lds(
    uint32_t (&lds)[BK_WORDS][ROWS],
    int row,
    int seg,
    const Qwen4HcTileVec<(BYTES_PER_T >> 4)>& tv) {
    if constexpr (BYTES_PER_T == 16) {
        const int ak = seg * 4;
        constexpr int swz_shift = (ROWS == 64 && BK == 64) ? 4 : 3;
        const int ax = row ^ (seg << swz_shift);
        lds[ak + 0][ax] = tv.v[0].x; lds[ak + 1][ax] = tv.v[0].y;
        lds[ak + 2][ax] = tv.v[0].z; lds[ak + 3][ax] = tv.v[0].w;
    } else if constexpr (BYTES_PER_T == 32) {
        const int ak = seg * 8;
        constexpr int swz_shift = (BK == 64) ? 4 : 3;
        const int ax = row ^ (seg << swz_shift);
        lds[ak + 0][ax] = tv.v[0].x; lds[ak + 1][ax] = tv.v[0].y;
        lds[ak + 2][ax] = tv.v[0].z; lds[ak + 3][ax] = tv.v[0].w;
        lds[ak + 4][ax] = tv.v[1].x; lds[ak + 5][ax] = tv.v[1].y;
        lds[ak + 6][ax] = tv.v[1].z; lds[ak + 7][ax] = tv.v[1].w;
    } else {
        const int ak = seg * 16;
        const int ax0 = row ^ (seg << 4);
        const int ax1 = row ^ ((seg << 4) | 8);
        lds[ak + 0][ax0] = tv.v[0].x; lds[ak + 1][ax0] = tv.v[0].y;
        lds[ak + 2][ax0] = tv.v[0].z; lds[ak + 3][ax0] = tv.v[0].w;
        lds[ak + 4][ax0] = tv.v[1].x; lds[ak + 5][ax0] = tv.v[1].y;
        lds[ak + 6][ax0] = tv.v[1].z; lds[ak + 7][ax0] = tv.v[1].w;
        lds[ak + 8][ax1] = tv.v[2].x; lds[ak + 9][ax1] = tv.v[2].y;
        lds[ak + 10][ax1] = tv.v[2].z; lds[ak + 11][ax1] = tv.v[2].w;
        lds[ak + 12][ax1] = tv.v[3].x; lds[ak + 13][ax1] = tv.v[3].y;
        lds[ak + 14][ax1] = tv.v[3].z; lds[ak + 15][ax1] = tv.v[3].w;
    }
}

template <int BM, int BN, int BK, int T_THREADS, bool USE_4X8 = false, bool IS_SPLITK = false>
__device__ __forceinline__ void qwen4_hc_down_silu_inj_i8_run(
    const Hix2Qwen4HcDownSiluInjI8Args& args) {
    static_assert((BM == 64 || BM == 32) && (BN == 128 || BN == 64 || BN == 32), "Supported BM/BN tiles");
    static_assert(BK == 128 || BK == 64, "Supported BK");
    static_assert((BM == 64 && BN == 128 && T_THREADS == 256 && USE_4X8) ||
                  (BM == 64 && BN == 64 && T_THREADS == 256 && !USE_4X8) ||
                  (BM == 64 && BN == 64 && T_THREADS == 128 && USE_4X8) ||
                  (BM == 64 && BN == 32 && T_THREADS == 128 && !USE_4X8) ||
                  (BM == 32 && BN == 64 && T_THREADS == 128 && !USE_4X8), "Supported tile/thread config");

    const int M = static_cast<int>(hix2_readfirst_u32(args.m_tokens));
    const int N = static_cast<int>(hix2_readfirst_u32(args.r_hc));
    const int K = static_cast<int>(hix2_readfirst_u32(args.hch_cols));
    const int HC = static_cast<int>(hix2_readfirst_u32(args.hc_count));
    if (M <= 0 || N <= 0 || K <= 0) return;

    const int gm = (M + BM - 1) / BM;
    const int gn = (N + BN - 1) / BN;
    int tm = static_cast<int>(hix2_readfirst_u32(static_cast<uint32_t>(blockIdx.x)));
    int tn = static_cast<int>(hix2_readfirst_u32(static_cast<uint32_t>(blockIdx.y)));
    if (tm >= gm || tn >= gn) return;

    const int split_k = IS_SPLITK ? ((args.pad > 1u) ? static_cast<int>(hix2_readfirst_u32(args.pad)) : 1) : 1;
    const int kz = IS_SPLITK ? static_cast<int>(hix2_readfirst_u32(static_cast<uint32_t>(blockIdx.z))) : 0;
    if (IS_SPLITK && kz >= split_k) return;

    if (gm > 1 && gn > 1) {
        constexpr int kRastM = 8;
        const int lin = tm * gn + tn;
        const int per_grp = kRastM * gn;
        const int grp = lin / per_grp;
        const int in_grp = lin - grp * per_grp;
        const int m_grp = grp * kRastM;
        const int m_rem = gm - m_grp;
        const int m_width = (m_rem < kRastM) ? m_rem : kRastM;
        const int n_idx = in_grp / m_width;
        const int m_off = in_grp - n_idx * m_width;
        tm = m_grp + m_off;
        tn = (grp & 1) ? (gn - 1 - n_idx) : n_idx;
    }

    const int m0 = tm * BM;
    const int n0 = tn * BN;
    constexpr int kBkWords = BK >> 2;
    const bool fast_io = ((K & (BK - 1)) == 0) &&
                         ((args.s_hat_i8_va & 15ull) == 0ull) &&
                         ((args.down_w_i8_va & 15ull) == 0ull) &&
                         ((N & 3) == 0) &&
                         ((args.hc_u_out_va & (IS_SPLITK ? 15ull : 7ull)) == 0ull) &&
                         ((args.s_hat_sc_va & 15ull) == 0ull) &&
                         ((args.down_w_sc_va & 15ull) == 0ull);

    __shared__ __attribute__((aligned(16))) uint32_t s_a[kBkWords][BM];
    __shared__ __attribute__((aligned(16))) uint32_t lds_w[kBkWords][BN];

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = static_cast<int>(hix2_readfirst_u32(static_cast<uint32_t>(tid >> 5)));
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const int nk = (BK == 128) ? ((K + 127) >> 7) : ((K + 63) >> 6);
    const int kt_begin = IS_SPLITK ? ((kz * nk) / split_k) : 0;
    const int kt_end = IS_SPLITK ? (((kz + 1) * nk) / split_k) : nk;
    if (IS_SPLITK && kt_begin >= kt_end) return;

    G_CPTR(int8_t) a_base = reinterpret_cast<G_CPTR(int8_t)>(args.s_hat_i8_va);
    G_CPTR(int8_t) w_base = reinterpret_cast<G_CPTR(int8_t)>(args.down_w_i8_va);
    G_CPTR(float) a_sc_base = reinterpret_cast<G_CPTR(float)>(args.s_hat_sc_va);
    G_CPTR(float) w_sc_base = reinterpret_cast<G_CPTR(float)>(args.down_w_sc_va);
    G_PTR(uint16_t) out_base = reinterpret_cast<G_PTR(uint16_t)>(args.hc_u_out_va);

    // Bytes per thread for A/B. Always 16, 32, or 64.
    constexpr int kABytesPerT = (BM * BK) / T_THREADS;
    constexpr int kAThreadsPerRow = BK / kABytesPerT;
    constexpr int kARowsPerWave = 32 / kAThreadsPerRow;
    const int a_row = wave * kARowsPerWave + static_cast<int>(lane / static_cast<uint32_t>(kAThreadsPerRow));
    const int a_seg = static_cast<int>(lane & static_cast<uint32_t>(kAThreadsPerRow - 1));
    const bool a_row_valid = (m0 + a_row < M);
    G_CPTR(int8_t) a_ptr = a_row_valid ? (a_base + static_cast<uint64_t>(m0 + a_row) * K) : nullptr;

    constexpr int kBBytesPerT = (BN * BK) / T_THREADS;
    constexpr int kBThreadsPerRow = BK / kBBytesPerT;
    constexpr int kBRowsPerWave = 32 / kBThreadsPerRow;
    const int b_row = wave * kBRowsPerWave + static_cast<int>(lane / static_cast<uint32_t>(kBThreadsPerRow));
    const int b_seg = static_cast<int>(lane & static_cast<uint32_t>(kBThreadsPerRow - 1));
    const bool b_row_valid = (n0 + b_row < N);
    G_CPTR(int8_t) b_ptr = b_row_valid ? (w_base + static_cast<uint64_t>(n0 + b_row) * K) : nullptr;

    auto swz_for = [&](int bytes_per_t, int rows_dim, uint32_t k_idx) __attribute__((always_inline)) -> uint32_t {
        if (bytes_per_t == 16) {
            return (rows_dim == 64 && BK == 64) ? ((k_idx & 12u) << 2) : ((k_idx & 12u) << 1);
        } else if (bytes_per_t == 32) {
            return (BK == 64) ? ((k_idx & 8u) << 1) : (k_idx & 24u);
        }
        return k_idx & 24u;
    };

    constexpr int kTN = USE_4X8 ? 8 : 4;

    int32_t acc[4][kTN];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < kTN; ++ni) acc[mi][ni] = 0;
    }

    uint32_t ln = lane;
    asm volatile("" : "+v"(ln));
    const uint32_t tr = (BN == 64 && !USE_4X8) ? (ln >> 4) : (ln >> 3);
    const uint32_t tc = (BN == 64 && !USE_4X8) ? (ln & 15u) : (ln & 7u);
    const int wave_m = (BN == 128 && T_THREADS == 256) ? (wave >> 1) : wave;
    const int wave_n = (BN == 128 && T_THREADS == 256) ? (wave & 1) : 0;
    const int m_wave_base = (BM == 64 && (T_THREADS == 128 || BN == 128))
        ? (wave_m * 16 + static_cast<int>(tr) * 4)
        : (wave_m * 8 + static_cast<int>(tr) * 4);
    const uint32_t m_base_v = static_cast<uint32_t>(m_wave_base);
    const uint32_t c0_v = static_cast<uint32_t>(wave_n * 64) + tc * 4u;

    Qwen4HcTileVec<(kABytesPerT >> 4)> p_a = (kt_begin < kt_end)
        ? qwen4_hc_load_tile<kABytesPerT>(a_ptr, kt_begin, a_seg, BK, K, fast_io)
        : Qwen4HcTileVec<(kABytesPerT >> 4)>{};
    Qwen4HcTileVec<(kBBytesPerT >> 4)> p_b = (kt_begin < kt_end)
        ? qwen4_hc_load_tile<kBBytesPerT>(b_ptr, kt_begin, b_seg, BK, K, fast_io)
        : Qwen4HcTileVec<(kBBytesPerT >> 4)>{};

    #pragma nounroll
    for (int kt = kt_begin; kt < kt_end; ++kt) {
        if (kt > kt_begin) __syncthreads();
        qwen4_hc_store_lds<kBkWords, BM, BK, kABytesPerT>(s_a, a_row, a_seg, p_a);
        qwen4_hc_store_lds<kBkWords, BN, BK, kBBytesPerT>(lds_w, b_row, b_seg, p_b);
        __syncthreads();

        if (kt + 1 < kt_end) {
            p_a = qwen4_hc_load_tile<kABytesPerT>(a_ptr, kt + 1, a_seg, BK, K, fast_io);
            p_b = qwen4_hc_load_tile<kBBytesPerT>(b_ptr, kt + 1, b_seg, BK, K, fast_io);
        }

        const int rem_bytes = K - kt * BK;
        const int k_words = fast_io ? kBkWords : ((rem_bytes < BK) ? ((rem_bytes + 3) >> 2) : kBkWords);

        auto sdot4_4x4 = [&](int col_off, uint4 bv, uint4 av) __attribute__((always_inline)) {
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const uint32_t av_m = (mi == 0) ? av.x : ((mi == 1) ? av.y : ((mi == 2) ? av.z : av.w));
                acc[mi][col_off + 0] = sdot4_i8(static_cast<int32_t>(bv.x), static_cast<int32_t>(av_m), acc[mi][col_off + 0]);
                acc[mi][col_off + 1] = sdot4_i8(static_cast<int32_t>(bv.y), static_cast<int32_t>(av_m), acc[mi][col_off + 1]);
                acc[mi][col_off + 2] = sdot4_i8(static_cast<int32_t>(bv.z), static_cast<int32_t>(av_m), acc[mi][col_off + 2]);
                acc[mi][col_off + 3] = sdot4_i8(static_cast<int32_t>(bv.w), static_cast<int32_t>(av_m), acc[mi][col_off + 3]);
            }
        };

        if constexpr (USE_4X8) {
            const uint32_t c1_v = c0_v + 32u;
            uint4 av0 = *reinterpret_cast<const uint4*>(&s_a[0][m_base_v]);
            uint4 b0 = *reinterpret_cast<const uint4*>(&lds_w[0][c0_v]);
            uint4 b1 = *reinterpret_cast<const uint4*>(&lds_w[0][c1_v]);
            int kp = 0;
            #pragma nounroll
            for (; kp + 2 < k_words; kp += 2) {
                sdot4_4x4(0, b0, av0);
                const uint32_t k1 = static_cast<uint32_t>(kp + 1);
                const uint32_t swza1 = swz_for(kABytesPerT, BM, k1);
                const uint32_t swzb1 = swz_for(kBBytesPerT, BN, k1);
                const uint4 av1 = *reinterpret_cast<const uint4*>(&s_a[k1][m_base_v ^ swza1]);
                b0 = *reinterpret_cast<const uint4*>(&lds_w[k1][c0_v ^ swzb1]);
                sdot4_4x4(4, b1, av0);
                b1 = *reinterpret_cast<const uint4*>(&lds_w[k1][c1_v ^ swzb1]);
                sdot4_4x4(0, b0, av1);
                const uint32_t k2 = static_cast<uint32_t>(kp + 2);
                const uint32_t swza2 = swz_for(kABytesPerT, BM, k2);
                const uint32_t swzb2 = swz_for(kBBytesPerT, BN, k2);
                av0 = *reinterpret_cast<const uint4*>(&s_a[k2][m_base_v ^ swza2]);
                b0 = *reinterpret_cast<const uint4*>(&lds_w[k2][c0_v ^ swzb2]);
                sdot4_4x4(4, b1, av1);
                b1 = *reinterpret_cast<const uint4*>(&lds_w[k2][c1_v ^ swzb2]);
            }
            if (kp + 1 < k_words) {
                sdot4_4x4(0, b0, av0);
                const uint32_t k1 = static_cast<uint32_t>(kp + 1);
                const uint32_t swza1 = swz_for(kABytesPerT, BM, k1);
                const uint32_t swzb1 = swz_for(kBBytesPerT, BN, k1);
                const uint4 av1 = *reinterpret_cast<const uint4*>(&s_a[k1][m_base_v ^ swza1]);
                b0 = *reinterpret_cast<const uint4*>(&lds_w[k1][c0_v ^ swzb1]);
                sdot4_4x4(4, b1, av0);
                b1 = *reinterpret_cast<const uint4*>(&lds_w[k1][c1_v ^ swzb1]);
                sdot4_4x4(0, b0, av1);
                sdot4_4x4(4, b1, av1);
            } else if (kp < k_words) {
                sdot4_4x4(0, b0, av0);
                sdot4_4x4(4, b1, av0);
            }
        } else {
            uint4 av0 = *reinterpret_cast<const uint4*>(&s_a[0][m_base_v]);
            uint4 b0 = *reinterpret_cast<const uint4*>(&lds_w[0][c0_v]);
            int kp = 0;
            #pragma nounroll
            for (; kp + 2 < k_words; kp += 2) {
                const uint32_t k1 = static_cast<uint32_t>(kp + 1);
                const uint32_t swza1 = swz_for(kABytesPerT, BM, k1);
                const uint32_t swzb1 = swz_for(kBBytesPerT, BN, k1);
                const uint4 av1 = *reinterpret_cast<const uint4*>(&s_a[k1][m_base_v ^ swza1]);
                const uint4 b1 = *reinterpret_cast<const uint4*>(&lds_w[k1][c0_v ^ swzb1]);
                sdot4_4x4(0, b0, av0);
                const uint32_t k2 = static_cast<uint32_t>(kp + 2);
                const uint32_t swza2 = swz_for(kABytesPerT, BM, k2);
                const uint32_t swzb2 = swz_for(kBBytesPerT, BN, k2);
                av0 = *reinterpret_cast<const uint4*>(&s_a[k2][m_base_v ^ swza2]);
                b0 = *reinterpret_cast<const uint4*>(&lds_w[k2][c0_v ^ swzb2]);
                sdot4_4x4(0, b1, av1);
            }
            if (kp + 1 < k_words) {
                const uint32_t k1 = static_cast<uint32_t>(kp + 1);
                const uint32_t swza1 = swz_for(kABytesPerT, BM, k1);
                const uint32_t swzb1 = swz_for(kBBytesPerT, BN, k1);
                const uint4 av1 = *reinterpret_cast<const uint4*>(&s_a[k1][m_base_v ^ swza1]);
                const uint4 b1 = *reinterpret_cast<const uint4*>(&lds_w[k1][c0_v ^ swzb1]);
                sdot4_4x4(0, b0, av0);
                sdot4_4x4(0, b1, av1);
            } else if (kp < k_words) {
                sdot4_4x4(0, b0, av0);
            }
        }
    }

    if constexpr (IS_SPLITK) {
        G_PTR(float) partial_base = reinterpret_cast<G_PTR(float)>(args.hc_u_out_va) + static_cast<uint64_t>(kz) * M * N;
        auto write_splitk_half = [&](int col0, int acc_off) __attribute__((always_inline)) {
            const bool vec_c = (col0 + 3 < N);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int row = m0 + m_wave_base + mi;
                if (row < M) {
                    G_PTR(float) dst = partial_base + static_cast<uint64_t>(row) * N;
                    if (fast_io && vec_c) {
                        *reinterpret_cast<G_PTR(float4)>(dst + col0) = make_float4(
                            static_cast<float>(acc[mi][acc_off + 0]),
                            static_cast<float>(acc[mi][acc_off + 1]),
                            static_cast<float>(acc[mi][acc_off + 2]),
                            static_cast<float>(acc[mi][acc_off + 3]));
                    } else {
                        #pragma unroll
                        for (int ni = 0; ni < 4; ++ni) {
                            if (col0 + ni < N) dst[col0 + ni] = static_cast<float>(acc[mi][acc_off + ni]);
                        }
                    }
                }
            }
        };
        const int col0 = n0 + static_cast<int>(c0_v);
        write_splitk_half(col0, 0);
        if constexpr (USE_4X8) {
            write_splitk_half(col0 + 32, 4);
        }
        return;
    }

    float x_sc[4];
    if (fast_io && (m0 + m_wave_base + 3 < M)) {
        const float4 xv = *reinterpret_cast<G_CPTR(float4)>(a_sc_base + m0 + m_wave_base);
        x_sc[0] = xv.x; x_sc[1] = xv.y; x_sc[2] = xv.z; x_sc[3] = xv.w;
    } else {
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int row = m0 + m_wave_base + mi;
            x_sc[mi] = (row < M) ? a_sc_base[row] : 0.0f;
        }
    }

    const float inv_hc = args.inv_hc;
    auto write_epilogue_half = [&](int col0, int acc_off) __attribute__((always_inline)) {
        float w_sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (fast_io && (col0 + 3 < N)) {
            const float4 wv = *reinterpret_cast<G_CPTR(float4)>(w_sc_base + col0);
            w_sc[0] = wv.x; w_sc[1] = wv.y; w_sc[2] = wv.z; w_sc[3] = wv.w;
        } else {
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                if (col0 + ni < N) w_sc[ni] = w_sc_base[col0 + ni];
            }
        }
        const bool vec_c = (col0 + 3 < N);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int row = m0 + m_wave_base + mi;
            if (row < M) {
                const float x_inv = x_sc[mi] * inv_hc;
                G_PTR(uint16_t) out_row = out_base + static_cast<uint64_t>(row) * N;
                if (fast_io && vec_c) {
                    const float v0 = static_cast<float>(acc[mi][acc_off + 0]) * (x_inv * w_sc[0]);
                    const float v1 = static_cast<float>(acc[mi][acc_off + 1]) * (x_inv * w_sc[1]);
                    const float v2 = static_cast<float>(acc[mi][acc_off + 2]) * (x_inv * w_sc[2]);
                    const float v3 = static_cast<float>(acc[mi][acc_off + 3]) * (x_inv * w_sc[3]);
                    const uint32_t p0 = hix2_pack_h2_bits(qwen4_hc_silu_f32(v0), qwen4_hc_silu_f32(v1));
                    const uint32_t p1 = hix2_pack_h2_bits(qwen4_hc_silu_f32(v2), qwen4_hc_silu_f32(v3));
                    *reinterpret_cast<G_PTR(uint2)>(out_row + col0) = make_uint2(p0, p1);
                } else {
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        if (col0 + ni < N) {
                            const float v = static_cast<float>(acc[mi][acc_off + ni]) * (x_inv * w_sc[ni]);
                            out_row[col0 + ni] = hix2_f2h_bits(qwen4_hc_silu_f32(v));
                        }
                    }
                }
            }
        }
    };

    const int col0 = n0 + static_cast<int>(c0_v);
    write_epilogue_half(col0, 0);
    if constexpr (USE_4X8) {
        write_epilogue_half(col0 + 32, 4);
    }

    if (tn == 0 && args.inj_w_va != 0ull && args.hc_inj_out_va != 0ull && HC > 0 && HC <= 4) {
        const bool inj_fast = fast_io && ((args.inj_w_va & 7ull) == 0ull);
        G_CPTR(uint16_t) inj_w_base = reinterpret_cast<G_CPTR(uint16_t)>(args.inj_w_va);
        float inj_acc[4][4];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) inj_acc[mi][c] = 0.0f;
        }
        constexpr int n_lanes_k = (BN == 64 && !USE_4X8) ? 16 : 8;
        const int row_base = m0 + m_wave_base;
        G_CPTR(int8_t) a0 = (row_base + 0 < M) ? (a_base + static_cast<uint64_t>(row_base + 0) * K) : nullptr;
        G_CPTR(int8_t) a1 = (row_base + 1 < M) ? (a_base + static_cast<uint64_t>(row_base + 1) * K) : nullptr;
        G_CPTR(int8_t) a2 = (row_base + 2 < M) ? (a_base + static_cast<uint64_t>(row_base + 2) * K) : nullptr;
        G_CPTR(int8_t) a3 = (row_base + 3 < M) ? (a_base + static_cast<uint64_t>(row_base + 3) * K) : nullptr;
        const int k_step = n_lanes_k * 4;
        for (int k_elem = static_cast<int>(tc) * 4; k_elem < K; k_elem += k_step) {
            auto load_i8x4 = [&](G_CPTR(int8_t) p) __attribute__((always_inline)) -> uint32_t {
                if (p == nullptr) return 0u;
                if (inj_fast || (k_elem + 4 <= K && ((reinterpret_cast<uint64_t>(p + k_elem) & 3ull) == 0ull))) {
                    return *reinterpret_cast<G_CPTR(uint32_t)>(p + k_elem);
                }
                uint32_t pk = 0u;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    if (k_elem + b < K) pk |= static_cast<uint32_t>(static_cast<uint8_t>(p[k_elem + b])) << (b * 8);
                }
                return pk;
            };
            const uint4 a_pk = make_uint4(load_i8x4(a0), load_i8x4(a1), load_i8x4(a2), load_i8x4(a3));
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < HC) {
                    const uint2 w_h2 = qwen4_load_f16x4(inj_w_base + static_cast<uint64_t>(c) * K, k_elem, K, inj_fast);
                    qwen4_hc_inj_dot_word(a_pk, w_h2, inj_acc[0][c], inj_acc[1][c], inj_acc[2][c], inj_acc[3][c]);
                }
            }
        }
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            if constexpr (n_lanes_k == 16) {
                inj_acc[mi][0] += hix2_shfl_xor_f32<8>(inj_acc[mi][0]);
                inj_acc[mi][1] += hix2_shfl_xor_f32<8>(inj_acc[mi][1]);
                inj_acc[mi][2] += hix2_shfl_xor_f32<8>(inj_acc[mi][2]);
                inj_acc[mi][3] += hix2_shfl_xor_f32<8>(inj_acc[mi][3]);
            }
            inj_acc[mi][0] += hix2_shfl_xor_f32<4>(inj_acc[mi][0]);
            inj_acc[mi][1] += hix2_shfl_xor_f32<4>(inj_acc[mi][1]);
            inj_acc[mi][2] += hix2_shfl_xor_f32<4>(inj_acc[mi][2]);
            inj_acc[mi][3] += hix2_shfl_xor_f32<4>(inj_acc[mi][3]);
            inj_acc[mi][0] += hix2_shfl_xor_f32<2>(inj_acc[mi][0]);
            inj_acc[mi][1] += hix2_shfl_xor_f32<2>(inj_acc[mi][1]);
            inj_acc[mi][2] += hix2_shfl_xor_f32<2>(inj_acc[mi][2]);
            inj_acc[mi][3] += hix2_shfl_xor_f32<2>(inj_acc[mi][3]);
            inj_acc[mi][0] += hix2_shfl_xor_f32<1>(inj_acc[mi][0]);
            inj_acc[mi][1] += hix2_shfl_xor_f32<1>(inj_acc[mi][1]);
            inj_acc[mi][2] += hix2_shfl_xor_f32<1>(inj_acc[mi][2]);
            inj_acc[mi][3] += hix2_shfl_xor_f32<1>(inj_acc[mi][3]);
        }
        if (tc == 0u) {
            G_PTR(uint16_t) inj_out = reinterpret_cast<G_PTR(uint16_t)>(args.hc_inj_out_va);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int row = row_base + mi;
                if (row < M) {
                    const float xm = x_sc[mi];
                    G_PTR(uint16_t) dst = inj_out + static_cast<uint64_t>(row) * HC;
                    if (HC == 4 && ((args.hc_inj_out_va & 7ull) == 0ull)) {
                        const uint32_t p0 = hix2_pack_h2_bits(inj_acc[mi][0] * xm, inj_acc[mi][1] * xm);
                        const uint32_t p1 = hix2_pack_h2_bits(inj_acc[mi][2] * xm, inj_acc[mi][3] * xm);
                        *reinterpret_cast<G_PTR(uint2)>(dst) = make_uint2(p0, p1);
                    } else {
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            if (c < HC) dst[c] = hix2_f2h_bits(inj_acc[mi][c] * xm);
                        }
                    }
                }
            }
        }
    }
}

#if defined(HIX2_RDNA2)
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8, 8)))
#else
extern "C" __global__ __launch_bounds__(256)
#endif
void hix2_qwen4_hc_down_silu_inj_64x64_i8(Hix2Qwen4HcDownSiluInjI8Args args) {
    qwen4_hc_down_silu_inj_i8_run<64, 64, 128, 256, false, false>(args);
}

#if defined(HIX2_RDNA2)
extern "C" __global__ __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(8, 8)))
#else
extern "C" __global__ __launch_bounds__(128)
#endif
void hix2_qwen4_hc_down_silu_inj_64x64_4w_i8(Hix2Qwen4HcDownSiluInjI8Args args) {
    qwen4_hc_down_silu_inj_i8_run<64, 64, 128, 128, true, false>(args);
}

#if defined(HIX2_RDNA2)
extern "C" __global__ __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(8, 8)))
#else
extern "C" __global__ __launch_bounds__(128)
#endif
void hix2_qwen4_hc_down_silu_inj_64x32_i8(Hix2Qwen4HcDownSiluInjI8Args args) {
    qwen4_hc_down_silu_inj_i8_run<64, 32, 128, 128, false, false>(args);
}

#if defined(HIX2_RDNA2)
extern "C" __global__ __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(8, 8)))
#else
extern "C" __global__ __launch_bounds__(128)
#endif
void hix2_qwen4_hc_down_silu_inj_32x64_i8(Hix2Qwen4HcDownSiluInjI8Args args) {
    qwen4_hc_down_silu_inj_i8_run<32, 64, 128, 128, false, false>(args);
}

#if defined(HIX2_RDNA2)
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8, 8)))
#else
extern "C" __global__ __launch_bounds__(256)
#endif
void hix2_qwen4_hc_down_silu_inj_64x128_i8(Hix2Qwen4HcDownSiluInjI8Args args) {
    qwen4_hc_down_silu_inj_i8_run<64, 128, 128, 256, true, false>(args);
}

#if defined(HIX2_RDNA2)
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8, 8)))
#else
extern "C" __global__ __launch_bounds__(256)
#endif
void hix2_qwen4_hc_down_splitk_64x64_i8(Hix2Qwen4HcDownSiluInjI8Args args) {
    qwen4_hc_down_silu_inj_i8_run<64, 64, 128, 256, false, true>(args);
}

#if defined(HIX2_RDNA2)
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8, 8)))
#else
extern "C" __global__ __launch_bounds__(256)
#endif
void hix2_qwen4_hc_down_splitk_64x128_i8(Hix2Qwen4HcDownSiluInjI8Args args) {
    qwen4_hc_down_silu_inj_i8_run<64, 128, 128, 256, true, true>(args);
}

#if defined(HIX2_RDNA2)
extern "C" __global__ __launch_bounds__(160) __attribute__((amdgpu_waves_per_eu(8, 8)))
#else
extern "C" __global__ __launch_bounds__(160)
#endif
void hix2_qwen4_hc_down_splitk_64x80_i8(Hix2Qwen4HcDownSiluInjI8Args args) {
    constexpr int BM = 64;
    constexpr int BN = 80;
    constexpr int BK = 128;
    constexpr int kLdsCols = 96;

    const int M = static_cast<int>(hix2_readfirst_u32(args.m_tokens));
    const int N = static_cast<int>(hix2_readfirst_u32(args.r_hc));
    const int K = static_cast<int>(hix2_readfirst_u32(args.hch_cols));
    if (M <= 0 || N <= 0 || K <= 0) return;

    const int gm = (M + BM - 1) / BM;
    const int gn = (N + BN - 1) / BN;
    int tm = static_cast<int>(hix2_readfirst_u32(static_cast<uint32_t>(blockIdx.x)));
    int tn = static_cast<int>(hix2_readfirst_u32(static_cast<uint32_t>(blockIdx.y)));
    if (tm >= gm || tn >= gn) return;

    const int split_k = (args.pad > 1u) ? static_cast<int>(hix2_readfirst_u32(args.pad)) : 1;
    const int kz = static_cast<int>(hix2_readfirst_u32(static_cast<uint32_t>(blockIdx.z)));
    if (kz >= split_k) return;

    if (gm > 1 && gn > 1) {
        constexpr int kRastM = 8;
        const int lin = tm * gn + tn;
        const int per_grp = kRastM * gn;
        const int grp = lin / per_grp;
        const int in_grp = lin - grp * per_grp;
        const int m_grp = grp * kRastM;
        const int m_rem = gm - m_grp;
        const int m_width = (m_rem < kRastM) ? m_rem : kRastM;
        const int n_idx = in_grp / m_width;
        const int m_off = in_grp - n_idx * m_width;
        tm = m_grp + m_off;
        tn = (grp & 1) ? (gn - 1 - n_idx) : n_idx;
    }

    const int m0 = tm * BM;
    const int n0 = tn * BN;
    if (m0 >= M || n0 >= N) return;
    constexpr int kBkWords = BK >> 2;

    const int nk = (K + BK - 1) / BK;
    const int kt_begin = (kz * nk) / split_k;
    const int kt_end = ((kz + 1) * nk) / split_k;
    if (kt_begin >= kt_end) return;

    const bool fast_io = ((K & (BK - 1)) == 0) &&
                         ((args.s_hat_i8_va & 15ull) == 0ull) &&
                         ((args.down_w_i8_va & 15ull) == 0ull) &&
                         ((N & 3) == 0) &&
                         ((args.hc_u_out_va & 15ull) == 0ull);

    // 64-row A tile uses 8 KiB; 80-row B tile uses padded 96 columns for XOR swizzle (12 KiB).
    __shared__ __attribute__((aligned(16))) uint32_t s_a[kBkWords][BM];
    __shared__ __attribute__((aligned(16))) uint32_t lds_w[kBkWords][kLdsCols];

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = static_cast<int>(hix2_readfirst_u32(static_cast<uint32_t>(tid >> 5)));
    const uint32_t lane = static_cast<uint32_t>(tid & 31);

    G_CPTR(int8_t) a_base = reinterpret_cast<G_CPTR(int8_t)>(args.s_hat_i8_va);
    G_CPTR(int8_t) w_base = reinterpret_cast<G_CPTR(int8_t)>(args.down_w_i8_va);
    G_PTR(float) partial_base = reinterpret_cast<G_PTR(float)>(args.hc_u_out_va) +
                                static_cast<uint64_t>(kz) * static_cast<uint64_t>(M) * static_cast<uint64_t>(N);

    const int a_row = wave * 16 + static_cast<int>(lane >> 1);
    const int a_seg = static_cast<int>(lane & 1);
    const bool a_active = (wave < 4);
    const bool a_row_valid = a_active && (m0 + a_row < M);
    G_CPTR(int8_t) a_ptr = a_row_valid ? (a_base + static_cast<uint64_t>(m0 + a_row) * K) : nullptr;

    const int b_row = wave * 16 + static_cast<int>(lane >> 1);
    const int b_seg = static_cast<int>(lane & 1);
    const bool b_row_valid = (n0 + b_row < N);
    G_CPTR(int8_t) b_ptr = b_row_valid ? (w_base + static_cast<uint64_t>(n0 + b_row) * K) : nullptr;

    Qwen4HcTileVec<4> p_a{};
    Qwen4HcTileVec<4> p_b{};
    if (kt_begin < kt_end) {
        if (a_active) p_a = qwen4_hc_load_tile<64>(a_ptr, kt_begin, a_seg, BK, K, fast_io);
        p_b = qwen4_hc_load_tile<64>(b_ptr, kt_begin, b_seg, BK, K, fast_io);
    }

    int32_t acc[4][8];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) acc[mi][ni] = 0;
    }

    uint32_t ln = lane;
    asm volatile("" : "+v"(ln));
    const uint32_t tr = ln >> 1;
    const uint32_t tc = ln & 1u;
    const uint32_t m_base_v = tr * 4u;
    const uint32_t col_base = static_cast<uint32_t>(wave * 16) + tc * 8u;

    #pragma nounroll
    for (int kt = kt_begin; kt < kt_end; ++kt) {
        if (kt > kt_begin) __syncthreads();
        if (a_active) {
            qwen4_hc_store_lds<kBkWords, BM, BK, 64>(s_a, a_row, a_seg, p_a);
        }
        qwen4_hc_store_lds<kBkWords, kLdsCols, BK, 64>(lds_w, b_row, b_seg, p_b);
        __syncthreads();

        if (kt + 1 < kt_end) {
            if (a_active) p_a = qwen4_hc_load_tile<64>(a_ptr, kt + 1, a_seg, BK, K, fast_io);
            p_b = qwen4_hc_load_tile<64>(b_ptr, kt + 1, b_seg, BK, K, fast_io);
        }

        const int rem_bytes = K - kt * BK;
        const int k_words = fast_io ? kBkWords : ((rem_bytes < BK) ? ((rem_bytes + 3) >> 2) : kBkWords);

        auto sdot4_4x4 = [&](int col_off, uint4 bv, uint4 av) __attribute__((always_inline)) {
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const uint32_t av_m = (mi == 0) ? av.x : ((mi == 1) ? av.y : ((mi == 2) ? av.z : av.w));
                acc[mi][col_off + 0] = sdot4_i8(static_cast<int32_t>(bv.x), static_cast<int32_t>(av_m), acc[mi][col_off + 0]);
                acc[mi][col_off + 1] = sdot4_i8(static_cast<int32_t>(bv.y), static_cast<int32_t>(av_m), acc[mi][col_off + 1]);
                acc[mi][col_off + 2] = sdot4_i8(static_cast<int32_t>(bv.z), static_cast<int32_t>(av_m), acc[mi][col_off + 2]);
                acc[mi][col_off + 3] = sdot4_i8(static_cast<int32_t>(bv.w), static_cast<int32_t>(av_m), acc[mi][col_off + 3]);
            }
        };

        uint4 av0 = *reinterpret_cast<const uint4*>(&s_a[0][m_base_v]);
        uint4 b0 = *reinterpret_cast<const uint4*>(&lds_w[0][col_base]);
        uint4 b1 = *reinterpret_cast<const uint4*>(&lds_w[0][col_base + 4u]);
        int kp = 0;
        #pragma nounroll
        for (; kp + 2 < k_words; kp += 2) {
            sdot4_4x4(0, b0, av0);
            const uint32_t k1 = static_cast<uint32_t>(kp + 1);
            const uint32_t swz1 = k1 & 24u;
            const uint4 av1 = *reinterpret_cast<const uint4*>(&s_a[k1][m_base_v ^ swz1]);
            b0 = *reinterpret_cast<const uint4*>(&lds_w[k1][col_base ^ swz1]);
            sdot4_4x4(4, b1, av0);
            b1 = *reinterpret_cast<const uint4*>(&lds_w[k1][(col_base + 4u) ^ swz1]);
            sdot4_4x4(0, b0, av1);
            const uint32_t k2 = static_cast<uint32_t>(kp + 2);
            const uint32_t swz2 = k2 & 24u;
            av0 = *reinterpret_cast<const uint4*>(&s_a[k2][m_base_v ^ swz2]);
            b0 = *reinterpret_cast<const uint4*>(&lds_w[k2][col_base ^ swz2]);
            sdot4_4x4(4, b1, av1);
            b1 = *reinterpret_cast<const uint4*>(&lds_w[k2][(col_base + 4u) ^ swz2]);
        }
        if (kp + 1 < k_words) {
            sdot4_4x4(0, b0, av0);
            const uint32_t k1 = static_cast<uint32_t>(kp + 1);
            const uint32_t swz1 = k1 & 24u;
            const uint4 av1 = *reinterpret_cast<const uint4*>(&s_a[k1][m_base_v ^ swz1]);
            b0 = *reinterpret_cast<const uint4*>(&lds_w[k1][col_base ^ swz1]);
            sdot4_4x4(4, b1, av0);
            b1 = *reinterpret_cast<const uint4*>(&lds_w[k1][(col_base + 4u) ^ swz1]);
            sdot4_4x4(0, b0, av1);
            sdot4_4x4(4, b1, av1);
        } else if (kp < k_words) {
            sdot4_4x4(0, b0, av0);
            sdot4_4x4(4, b1, av0);
        }
    }

    const int col0 = n0 + static_cast<int>(col_base);
    const bool vec_c0 = (col0 + 3 < N);
    const bool vec_c1 = (col0 + 7 < N);
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int row = m0 + static_cast<int>(tr) * 4 + mi;
        if (row < M) {
            G_PTR(float) dst = partial_base + static_cast<uint64_t>(row) * N;
            if (fast_io && vec_c0) {
                __builtin_nontemporal_store(
                    v4u32{
                        __builtin_bit_cast(uint32_t, static_cast<float>(acc[mi][0])),
                        __builtin_bit_cast(uint32_t, static_cast<float>(acc[mi][1])),
                        __builtin_bit_cast(uint32_t, static_cast<float>(acc[mi][2])),
                        __builtin_bit_cast(uint32_t, static_cast<float>(acc[mi][3])),
                    },
                    reinterpret_cast<G_PTR(v4u32)>(dst + col0));
            } else {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    if (col0 + ni < N) dst[col0 + ni] = static_cast<float>(acc[mi][ni]);
                }
            }
            if (fast_io && vec_c1) {
                __builtin_nontemporal_store(
                    v4u32{
                        __builtin_bit_cast(uint32_t, static_cast<float>(acc[mi][4])),
                        __builtin_bit_cast(uint32_t, static_cast<float>(acc[mi][5])),
                        __builtin_bit_cast(uint32_t, static_cast<float>(acc[mi][6])),
                        __builtin_bit_cast(uint32_t, static_cast<float>(acc[mi][7])),
                    },
                    reinterpret_cast<G_PTR(v4u32)>(dst + col0 + 4));
            } else {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    if (col0 + 4 + ni < N) dst[col0 + 4 + ni] = static_cast<float>(acc[mi][4 + ni]);
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_hc_down_splitk_reduce_f16(Hix2Qwen4HcDownSiluInjI8Args args) {
    const int M = static_cast<int>(hix2_readfirst_u32(args.m_tokens));
    const int N = static_cast<int>(hix2_readfirst_u32(args.r_hc));
    const int split_k = (args.pad > 1u) ? static_cast<int>(hix2_readfirst_u32(args.pad)) : 1;
    if (M <= 0 || N <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.y) * 8 + wave;
    const int col = static_cast<int>(blockIdx.x) * 128 + lane * 4;
    if (row >= M || col >= N) return;

    G_CPTR(float) partial_base = reinterpret_cast<G_CPTR(float)>(args.s_hat_i8_va);
    G_CPTR(float) a_sc_base = reinterpret_cast<G_CPTR(float)>(args.s_hat_sc_va);
    G_CPTR(float) w_sc_base = reinterpret_cast<G_CPTR(float)>(args.down_w_sc_va);
    G_PTR(uint16_t) out_base = reinterpret_cast<G_PTR(uint16_t)>(args.hc_u_out_va);

    const uint64_t plane_elems = static_cast<uint64_t>(M) * N;
    const uint64_t row_off = static_cast<uint64_t>(row) * N + col;
    const float x_inv = a_sc_base[row] * args.inv_hc;
    const bool vec4 = (col + 3 < N) && ((args.s_hat_i8_va & 15ull) == 0ull) &&
                      ((args.down_w_sc_va & 15ull) == 0ull) && ((args.hc_u_out_va & 7ull) == 0ull) &&
                      ((N & 3) == 0);
    if (vec4) {
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int kz = 0; kz < split_k; ++kz) {
            const float4 p = *reinterpret_cast<G_CPTR(float4)>(partial_base + static_cast<uint64_t>(kz) * plane_elems + row_off);
            s.x += p.x; s.y += p.y; s.z += p.z; s.w += p.w;
        }
        const float4 ws = *reinterpret_cast<G_CPTR(float4)>(w_sc_base + col);
        const uint32_t p0 = hix2_pack_h2_bits(
            qwen4_hc_silu_f32(s.x * (x_inv * ws.x)),
            qwen4_hc_silu_f32(s.y * (x_inv * ws.y)));
        const uint32_t p1 = hix2_pack_h2_bits(
            qwen4_hc_silu_f32(s.z * (x_inv * ws.z)),
            qwen4_hc_silu_f32(s.w * (x_inv * ws.w)));
        *reinterpret_cast<G_PTR(uint2)>(out_base + row_off) = make_uint2(p0, p1);
    } else {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            if (col + ni < N) {
                float s = 0.0f;
                for (int kz = 0; kz < split_k; ++kz) {
                    s += partial_base[static_cast<uint64_t>(kz) * plane_elems + row_off + ni];
                }
                const float v = s * (x_inv * w_sc_base[col + ni]);
                out_base[row_off + ni] = hix2_f2h_bits(qwen4_hc_silu_f32(v));
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_hc_inj_i8(Hix2Qwen4HcDownSiluInjI8Args args) {
    const uint32_t M = hix2_readfirst_u32(args.m_tokens);
    const uint32_t K = hix2_readfirst_u32(args.hch_cols);
    const uint32_t HC = hix2_readfirst_u32(args.hc_count);
    if (M == 0u || K == 0u || HC == 0u || HC > 4u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gdx = hix2_readfirst_u32(static_cast<uint32_t>(gridDim.x));
    const bool multi_wave = (gdx >= M);
    const bool two_rows = (!multi_wave) && (gdx * 8u < M);
    const bool vec16 = ((K & 15u) == 0u) && ((args.s_hat_i8_va & 15ull) == 0ull) && ((args.inj_w_va & 15ull) == 0ull);

    G_CPTR(int8_t) a_base = reinterpret_cast<G_CPTR(int8_t)>(args.s_hat_i8_va);
    G_CPTR(float) a_sc = reinterpret_cast<G_CPTR(float)>(args.s_hat_sc_va);
    G_CPTR(uint16_t) w_base = reinterpret_cast<G_CPTR(uint16_t)>(args.inj_w_va);
    G_PTR(uint16_t) out_base = reinterpret_cast<G_PTR(uint16_t)>(args.hc_inj_out_va);

    auto dot_av_w = [&](const uint4& av, const uint4& w0, const uint4& w1, float& a) __attribute__((always_inline)) {
        a = hix2_dot2_u32(qwen4_i8x2_to_h2(av.x), w0.x, a);
        a = hix2_dot2_u32(qwen4_i8x2_to_h2(av.x >> 16), w0.y, a);
        a = hix2_dot2_u32(qwen4_i8x2_to_h2(av.y), w0.z, a);
        a = hix2_dot2_u32(qwen4_i8x2_to_h2(av.y >> 16), w0.w, a);
        a = hix2_dot2_u32(qwen4_i8x2_to_h2(av.z), w1.x, a);
        a = hix2_dot2_u32(qwen4_i8x2_to_h2(av.z >> 16), w1.y, a);
        a = hix2_dot2_u32(qwen4_i8x2_to_h2(av.w), w1.z, a);
        a = hix2_dot2_u32(qwen4_i8x2_to_h2(av.w >> 16), w1.w, a);
    };

    if (two_rows && vec16) {
        const uint32_t row0 = static_cast<uint32_t>(blockIdx.x) * 16u + wave * 2u;
        const uint32_t row1 = row0 + 1u;
        if (row0 >= M) return;
        const bool has1 = (row1 < M);
        const uint32_t nk16 = K >> 4;
        const uint32_t w_stride16 = K >> 3;
        G_CPTR(uint4) a0 = reinterpret_cast<G_CPTR(uint4)>(a_base + static_cast<uint64_t>(row0) * K);
        G_CPTR(uint4) a1 = has1 ? reinterpret_cast<G_CPTR(uint4)>(a_base + static_cast<uint64_t>(row1) * K) : a0;
        G_CPTR(uint4) w16 = reinterpret_cast<G_CPTR(uint4)>(w_base);
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t i = lane; i < nk16; i += 32u) {
            const uint4 av0 = a0[i];
            const uint4 av1 = has1 ? a1[i] : av0;
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                if (c < HC) {
                    const uint4 w0 = w16[static_cast<uint64_t>(c) * w_stride16 + i * 2u + 0u];
                    const uint4 w1 = w16[static_cast<uint64_t>(c) * w_stride16 + i * 2u + 1u];
                    dot_av_w(av0, w0, w1, acc0[c]);
                    if (has1) dot_av_w(av1, w0, w1, acc1[c]);
                }
            }
        }
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            acc0[c] = hix2_wave_sum_f32(acc0[c]);
            if (has1) acc1[c] = hix2_wave_sum_f32(acc1[c]);
        }
        if (lane == 0u) {
            const float sc0 = a_sc[row0];
            G_PTR(uint16_t) o0 = out_base + static_cast<uint64_t>(row0) * HC;
            if (HC == 4u && ((reinterpret_cast<uint64_t>(o0) & 7ull) == 0ull)) {
                *reinterpret_cast<G_PTR(uint2)>(o0) = make_uint2(
                    hix2_pack_h2_bits(acc0[0] * sc0, acc0[1] * sc0),
                    hix2_pack_h2_bits(acc0[2] * sc0, acc0[3] * sc0));
            } else {
                #pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    if (c < HC) o0[c] = hix2_f2h_bits(acc0[c] * sc0);
                }
            }
            if (has1) {
                const float sc1 = a_sc[row1];
                G_PTR(uint16_t) o1 = out_base + static_cast<uint64_t>(row1) * HC;
                if (HC == 4u && ((reinterpret_cast<uint64_t>(o1) & 7ull) == 0ull)) {
                    *reinterpret_cast<G_PTR(uint2)>(o1) = make_uint2(
                        hix2_pack_h2_bits(acc1[0] * sc1, acc1[1] * sc1),
                        hix2_pack_h2_bits(acc1[2] * sc1, acc1[3] * sc1));
                } else {
                    #pragma unroll
                    for (uint32_t c = 0u; c < 4u; ++c) {
                        if (c < HC) o1[c] = hix2_f2h_bits(acc1[c] * sc1);
                    }
                }
            }
        }
        return;
    }

    const uint32_t row = multi_wave
        ? static_cast<uint32_t>(blockIdx.x)
        : (two_rows ? (static_cast<uint32_t>(blockIdx.x) * 16u + wave) : (static_cast<uint32_t>(blockIdx.x) * 8u + wave));
    if (row >= M) return;

    G_CPTR(int8_t) a_row = a_base + static_cast<uint64_t>(row) * K;
    G_PTR(uint16_t) out_row = out_base + static_cast<uint64_t>(row) * HC;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t k_start = multi_wave ? tid : lane;
    const uint32_t k_stride = multi_wave ? 256u : 32u;

    if (vec16) {
        const uint32_t nk16 = K >> 4;
        G_CPTR(uint4) a16 = reinterpret_cast<G_CPTR(uint4)>(a_row);
        G_CPTR(uint4) w16 = reinterpret_cast<G_CPTR(uint4)>(w_base);
        const uint32_t w_stride16 = K >> 3;
        for (uint32_t i = k_start; i < nk16; i += k_stride) {
            const uint4 av = a16[i];
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                if (c < HC) {
                    const uint4 w0 = w16[static_cast<uint64_t>(c) * w_stride16 + i * 2u + 0u];
                    const uint4 w1 = w16[static_cast<uint64_t>(c) * w_stride16 + i * 2u + 1u];
                    dot_av_w(av, w0, w1, acc[c]);
                }
            }
        }
    } else {
        for (uint32_t k = k_start; k < K; k += k_stride) {
            const float xv = static_cast<float>(a_row[k]);
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                if (c < HC) {
                    acc[c] = fmaf(xv, hix2_h_bits2f(w_base[static_cast<uint64_t>(c) * K + k]), acc[c]);
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
        acc[c] = hix2_wave_sum_f32(acc[c]);
    }
    if (multi_wave) {
        __shared__ float lds_inj[4][8];
        if (lane == 0u) {
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) lds_inj[c][wave] = acc[c];
        }
        __syncthreads();
        if (tid < HC) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += lds_inj[tid][w];
            out_row[tid] = hix2_f2h_bits(sum * a_sc[row]);
        }
    } else if (lane == 0u) {
        const float sc = a_sc[row];
        if (HC == 4u && ((reinterpret_cast<uint64_t>(out_row) & 7ull) == 0ull)) {
            const uint32_t p0 = hix2_pack_h2_bits(acc[0] * sc, acc[1] * sc);
            const uint32_t p1 = hix2_pack_h2_bits(acc[2] * sc, acc[3] * sc);
            *reinterpret_cast<G_PTR(uint2)>(out_row) = make_uint2(p0, p1);
        } else {
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                if (c < HC) out_row[c] = hix2_f2h_bits(acc[c] * sc);
            }
        }
    }
}
