#include "hix2_abi.h"
#include "hix2_common.h"

static constexpr int kWave = 32;

#define f2h_bits hix2_f2h_bits
#define h_bits2f hix2_h_bits2f
#define f2bf16_rtne_bits hix2_f2bf16_rtne_bits
#define shfl_xor_f32 hix2_shfl_xor_f32
#define wave_sum hix2_wave_sum_f32
#define cta256_sum hix2_block_sum_256_f32

// 1. Batched Embed + EmbedNorm -> FP32 hidden[m_tokens, H]
extern "C" __global__ __launch_bounds__(256)
void hix2_embed_norm_prefill(Hix2PrefillEmbedArgs args) {
    const uint32_t m = static_cast<uint32_t>(blockIdx.x);
    if (m >= args.m_tokens) return;
    __shared__ float lds_w[8];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    const uint32_t tok = reinterpret_cast<G_CPTR(uint32_t)>(args.tokens_va)[m];
    G_CPTR(uint16_t) row = reinterpret_cast<G_CPTR(uint16_t)>(args.embed_table_va) + static_cast<uint64_t>(tok) * H;
    G_CPTR(float) ew = reinterpret_cast<G_CPTR(float)>(args.embed_norm_w_va);
    G_PTR(float) out = reinterpret_cast<G_PTR(float)>(args.out_hidden_va) + static_cast<uint64_t>(m) * H;

    float sq = 0.0f;
    for (uint32_t h = tid; h < H; h += 256u) {
        const float x = h_bits2f(row[h]);
        sq += x * x;
    }
    const float inv = rsqrtf(cta256_sum(sq, lds_w) / static_cast<float>(H) + args.rms_eps);
    for (uint32_t h = tid; h < H; h += 256u) {
        out[h] = h_bits2f(row[h]) * inv * ew[h];
    }
}

// 2. Batched AttnRes -> out_f32[q, M, H] + optional RMSNorm out_f16[q, M, H]
extern "C" __global__ __launch_bounds__(256)
void hix2_attn_res_prefill(Hix2PrefillAttnResArgs args) {
    const uint32_t m = static_cast<uint32_t>(blockIdx.x);
    if (m >= args.m_tokens) return;

    __shared__ float lds2[40];
    __shared__ float lds_inv[16];
    __shared__ float lds_w[64];

    const uint32_t H = args.hidden_size;
    const uint32_t M = args.m_tokens;
    const uint64_t tok_off = static_cast<uint64_t>(m) * H;
    hix2_compute_attn_res_256<16u>(
        reinterpret_cast<G_CPTR(float)>(args.block_states_va) + static_cast<uint64_t>(m) * args.tok_stride_elems,
        args.block_stride_elems,
        args.n_blocks,
        reinterpret_cast<G_CPTR(float)>(args.partial_va) + tok_off,
        reinterpret_cast<G_CPTR(float)>(args.query_va),
        reinterpret_cast<G_CPTR(float)>(args.norm_w_va),
        (args.out_f32_va != 0ull) ? (reinterpret_cast<G_PTR(float)>(args.out_f32_va) + tok_off) : nullptr,
        static_cast<uint64_t>(M) * H,
        (args.out_f16_va != 0ull) ? (reinterpret_cast<G_PTR(uint16_t)>(args.out_f16_va) + tok_off) : nullptr,
        args.num_queries,
        H,
        args.eps,
        lds2,
        lds_inv,
        lds_w);
}

// 3. Batched MsgGate Prep: cat[s, M, 2*H] (f16) from ar_qkv[x_slot, M, H] and messages[s, M, H]
extern "C" __global__ __launch_bounds__(256)
void hix2_msg_gate_prep_prefill(Hix2PrefillMsgPrepArgs args) {
    const uint32_t m = static_cast<uint32_t>(blockIdx.x);
    const uint32_t s = static_cast<uint32_t>(blockIdx.y);
    if (m >= args.m_tokens || s >= args.num_streams) return;

    __shared__ float lds_w[8];
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    const uint32_t M = args.m_tokens;
    const uint32_t x_slot = (args.is_sliding != 0u) ? 0u : s;

    G_CPTR(float) x_s = reinterpret_cast<G_CPTR(float)>(args.ar_qkv_va) + (static_cast<uint64_t>(x_slot) * M + m) * H;
    G_CPTR(float) m_s = reinterpret_cast<G_CPTR(float)>(args.messages_va) + (static_cast<uint64_t>(s) * M + m) * H;
    G_PTR(uint16_t) cat = reinterpret_cast<G_PTR(uint16_t)>(args.out_cat_va) + (static_cast<uint64_t>(s) * M + m) * (2u * H);

    float sq_h = 0.0f, sq_m = 0.0f;
    for (uint32_t h = tid; h < H; h += 256u) {
        sq_h += x_s[h] * x_s[h];
        sq_m += m_s[h] * m_s[h];
    }
    const float inv_h = rsqrtf(cta256_sum(sq_h, lds_w) / static_cast<float>(H) + args.rms_eps);
    const float inv_m = rsqrtf(cta256_sum(sq_m, lds_w) / static_cast<float>(H) + args.rms_eps);
    for (uint32_t h = tid; h < H; h += 256u) {
        cat[h] = f2h_bits(x_s[h] * inv_h);
        cat[H + h] = f2h_bits(m_s[h] * inv_m);
    }
}

// 4. Batched MsgGate Mix + RMSNorm: grid=(m_tokens, num_streams), block=(256)
extern "C" __global__ __launch_bounds__(256)
void hix2_msg_gate_mix_norm_prefill(Hix2PrefillMsgMixArgs args) {
    const uint32_t m = static_cast<uint32_t>(blockIdx.x);
    const uint32_t s = static_cast<uint32_t>(blockIdx.y);
    if (m >= args.m_tokens || s >= args.num_streams) return;

    __shared__ alignas(16) float s_glow[64];
    __shared__ float s_gv[2304];
    __shared__ float lds_w[8];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t H = args.hidden_size;
    const uint32_t M = args.m_tokens;
    const uint32_t rank = args.gate_rank;
    const uint32_t x_slot = (args.is_sliding != 0u) ? 0u : s;

    G_CPTR(float) gl_g = reinterpret_cast<G_CPTR(float)>(args.g_low_va) + (static_cast<uint64_t>(s) * M + m) * rank;
    if (tid < rank) s_glow[tid] = gl_g[tid];
    __syncthreads();

    G_CPTR(float) x_s = reinterpret_cast<G_CPTR(float)>(args.ar_qkv_va) + (static_cast<uint64_t>(x_slot) * M + m) * H;
    G_CPTR(float) m_s = reinterpret_cast<G_CPTR(float)>(args.messages_va) + (static_cast<uint64_t>(s) * M + m) * H;
    G_CPTR(float) wf_s = reinterpret_cast<G_CPTR(float)>(args.w_forget_va) + static_cast<uint64_t>(s) * H * rank;
    G_CPTR(float) wg_s = reinterpret_cast<G_CPTR(float)>(args.w_msg_va) + static_cast<uint64_t>(s) * H * rank;
    G_CPTR(float) nw = reinterpret_cast<G_CPTR(float)>(args.norm_w_va) + static_cast<uint64_t>(x_slot) * H;
    G_PTR(uint16_t) dst = reinterpret_cast<G_PTR(uint16_t)>(args.out_f16_va) + (static_cast<uint64_t>(s) * M + m) * H;

    float sq_sum = 0.0f;
    if (rank == 64u && H <= 2304u && ((args.w_forget_va | args.w_msg_va) & 15ull) == 0ull) {
        // 16 lanes per h-row: 1 float4 load per lane covers rank=64, 2 h-rows per wave (16 h-rows/iter).
        const uint32_t sub_row = lane >> 4;
        const uint32_t sub_col = lane & 15u;
        const float4 g4 = *reinterpret_cast<const float4*>(s_glow + sub_col * 4u);
        for (uint32_t h_base = wave * 2u; h_base < H; h_base += 16u) {
            const uint32_t h = h_base + sub_row;
            float df = 0.0f, dm = 0.0f;
            if (h < H) {
                const float4 wf4 = reinterpret_cast<G_CPTR(float4)>(wf_s + static_cast<uint64_t>(h) * 64u)[sub_col];
                const float4 wg4 = reinterpret_cast<G_CPTR(float4)>(wg_s + static_cast<uint64_t>(h) * 64u)[sub_col];
                df = wf4.x * g4.x + wf4.y * g4.y + wf4.z * g4.z + wf4.w * g4.w;
                dm = wg4.x * g4.x + wg4.y * g4.y + wg4.z * g4.z + wg4.w * g4.w;
            }
            df += shfl_xor_f32<1>(df);
            df += shfl_xor_f32<2>(df);
            df += shfl_xor_f32<4>(df);
            df += shfl_xor_f32<8>(df);
            dm += shfl_xor_f32<1>(dm);
            dm += shfl_xor_f32<2>(dm);
            dm += shfl_xor_f32<4>(dm);
            dm += shfl_xor_f32<8>(dm);
            if (sub_col == 0u && h < H) {
                const float gv = (1.0f - tanhf(df)) * x_s[h] + tanhf(dm) * m_s[h];
                s_gv[h] = gv;
                sq_sum += gv * gv;
            }
        }
    } else {
        for (uint32_t h = wave; h < H; h += 8u) {
            G_CPTR(float) wfr = wf_s + static_cast<uint64_t>(h) * rank;
            G_CPTR(float) wgr = wg_s + static_cast<uint64_t>(h) * rank;
            float df = 0.0f, dm = 0.0f;
            for (uint32_t r = lane; r < rank; r += kWave) {
                const float g = s_glow[r];
                df += wfr[r] * g;
                dm += wgr[r] * g;
            }
            df = wave_sum(df);
            dm = wave_sum(dm);
            if (lane == 0u) {
                const float gv = (1.0f - tanhf(df)) * x_s[h] + tanhf(dm) * m_s[h];
                s_gv[h] = gv;
                sq_sum += gv * gv;
            }
        }
    }
    const float inv_g = rsqrtf(cta256_sum(sq_sum, lds_w) / static_cast<float>(H) + args.rms_eps);
    if ((H & 3u) == 0u && ((reinterpret_cast<uint64_t>(nw) & 15ull) == 0ull) && ((reinterpret_cast<uint64_t>(dst) & 7ull) == 0ull)) {
        const uint32_t h4_cnt = H >> 2;
        G_CPTR(float4) nw4 = reinterpret_cast<G_CPTR(float4)>(nw);
        G_PTR(uint2) dst2 = reinterpret_cast<G_PTR(uint2)>(dst);
        for (uint32_t h4 = tid; h4 < h4_cnt; h4 += 256u) {
            const float4 w = nw4[h4];
            const uint32_t h = h4 * 4u;
            const uint32_t p01 = hix2_pack_h2_bits(s_gv[h + 0u] * inv_g * w.x, s_gv[h + 1u] * inv_g * w.y);
            const uint32_t p23 = hix2_pack_h2_bits(s_gv[h + 2u] * inv_g * w.z, s_gv[h + 3u] * inv_g * w.w);
            dst2[h4] = make_uint2(p01, p23);
        }
    } else {
        for (uint32_t h = tid; h < H; h += 256u) {
            dst[h] = f2h_bits(s_gv[h] * inv_g * nw[h]);
        }
    }
}

// 4a. Tiled Multi-CTA MsgGate Mix -> FP32 gv[s, M, H]: grid=(ceil(H/32), ceil(M/32), num_streams), block=(256)
extern "C" __global__ __launch_bounds__(256)
void hix2_msg_gate_mix_gv_prefill(Hix2PrefillMsgMixGvArgs args) {
    const uint32_t h0 = static_cast<uint32_t>(blockIdx.x) * 32u;
    const uint32_t m0 = static_cast<uint32_t>(blockIdx.y) * 32u;
    const uint32_t s = static_cast<uint32_t>(blockIdx.z);
    const uint32_t H = args.hidden_size;
    const uint32_t M = args.m_tokens;
    const uint32_t rank = args.gate_rank;
    if (h0 >= H || m0 >= M || s >= args.num_streams) return;

    __shared__ alignas(16) float s_g[32][64];
    __shared__ float s_wf[32][65];
    __shared__ float s_wm[32][65];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t x_slot = (args.is_sliding != 0u) ? 0u : s;
    const uint32_t m_cnt = ((M - m0) < 32u) ? (M - m0) : 32u;
    const uint32_t h_cnt = ((H - h0) < 32u) ? (H - h0) : 32u;

    G_CPTR(float) gl_g = reinterpret_cast<G_CPTR(float)>(args.g_low_va) + static_cast<uint64_t>(s) * M * rank;
    G_CPTR(float) wf_s = reinterpret_cast<G_CPTR(float)>(args.w_forget_va) + static_cast<uint64_t>(s) * H * rank;
    G_CPTR(float) wg_s = reinterpret_cast<G_CPTR(float)>(args.w_msg_va) + static_cast<uint64_t>(s) * H * rank;

    float df[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float dm[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    const bool can_v4 = ((rank & 3u) == 0u) && (((args.g_low_va | args.w_forget_va | args.w_msg_va) & 15ull) == 0ull);
    for (uint32_t k_base = 0u; k_base < rank; k_base += 64u) {
        const uint32_t k_lim = ((rank - k_base) < 64u) ? (rank - k_base) : 64u;
        if (can_v4 && k_lim == 64u) {
            #pragma unroll 1
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                const uint32_t idx = tid + pass * 256u;
                const uint32_t row = idx >> 4;
                const uint32_t kc = (idx & 15u) * 4u;
                float4 vf = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 vm = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (row < h_cnt) {
                    const uint64_t w_off = static_cast<uint64_t>(h0 + row) * rank + k_base + kc;
                    vf = *reinterpret_cast<G_CPTR(float4)>(wf_s + w_off);
                    vm = *reinterpret_cast<G_CPTR(float4)>(wg_s + w_off);
                }
                s_wf[row][kc + 0u] = vf.x; s_wf[row][kc + 1u] = vf.y; s_wf[row][kc + 2u] = vf.z; s_wf[row][kc + 3u] = vf.w;
                s_wm[row][kc + 0u] = vm.x; s_wm[row][kc + 1u] = vm.y; s_wm[row][kc + 2u] = vm.z; s_wm[row][kc + 3u] = vm.w;

                if (row < m_cnt) {
                    const float4 vg = *reinterpret_cast<G_CPTR(float4)>(gl_g + static_cast<uint64_t>(m0 + row) * rank + k_base + kc);
                    *reinterpret_cast<float4*>(&s_g[row][kc]) = vg;
                }
            }
        } else {
            for (uint32_t idx = tid; idx < 32u * k_lim; idx += 256u) {
                const uint32_t row = idx / k_lim;
                const uint32_t kc = idx - row * k_lim;
                const uint32_t k = k_base + kc;
                s_wf[row][kc] = (row < h_cnt) ? wf_s[static_cast<uint64_t>(h0 + row) * rank + k] : 0.0f;
                s_wm[row][kc] = (row < h_cnt) ? wg_s[static_cast<uint64_t>(h0 + row) * rank + k] : 0.0f;
                if (row < m_cnt) {
                    s_g[row][kc] = gl_g[static_cast<uint64_t>(m0 + row) * rank + k];
                }
            }
        }
        __syncthreads();

        if (lane < h_cnt) {
            if (m_cnt == 32u && k_lim == 64u) {
                #pragma unroll 1
                for (uint32_t k = 0u; k < 64u; ++k) {
                    const float wf = s_wf[lane][k];
                    const float wm = s_wm[lane][k];
                    #pragma unroll
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        const float g = s_g[wave + p * 8u][k];
                        df[p] += wf * g;
                        dm[p] += wm * g;
                    }
                }
            } else {
                const uint32_t n_p = (m_cnt > wave) ? ((m_cnt - wave + 7u) >> 3) : 0u;
                for (uint32_t k = 0u; k < k_lim; ++k) {
                    const float wf = s_wf[lane][k];
                    const float wm = s_wm[lane][k];
                    #pragma unroll
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        if (p < n_p) {
                            const float g = s_g[wave + p * 8u][k];
                            df[p] += wf * g;
                            dm[p] += wm * g;
                        }
                    }
                }
            }
        }
        if (k_base + 64u < rank) __syncthreads();
    }

    if (lane >= h_cnt) return;
    const uint32_t h = h0 + lane;
    G_CPTR(float) x_s = reinterpret_cast<G_CPTR(float)>(args.ar_qkv_va) + static_cast<uint64_t>(x_slot) * M * H;
    G_CPTR(float) m_s = reinterpret_cast<G_CPTR(float)>(args.messages_va) + static_cast<uint64_t>(s) * M * H;
    G_PTR(float) out_gv = reinterpret_cast<G_PTR(float)>(args.out_gv_f32_va) + static_cast<uint64_t>(s) * M * H;

    #pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        const uint32_t m_local = wave + p * 8u;
        if (m_local < m_cnt) {
            const uint64_t off = static_cast<uint64_t>(m0 + m_local) * H + h;
            out_gv[off] = (1.0f - tanhf(df[p])) * x_s[off] + tanhf(dm[p]) * m_s[off];
        }
    }
}

// 4b. Vectorized RMSNorm F32 -> F16: grid=(m_tokens, num_streams), block=(256)
extern "C" __global__ __launch_bounds__(256)
void hix2_msg_gate_norm_f16_prefill(Hix2PrefillMsgNormArgs args) {
    const uint32_t m = static_cast<uint32_t>(blockIdx.x);
    const uint32_t s = static_cast<uint32_t>(blockIdx.y);
    if (m >= args.m_tokens || s >= args.num_streams) return;

    __shared__ float lds_w[8];
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    const uint32_t M = args.m_tokens;
    const uint32_t x_slot = (args.is_sliding != 0u) ? 0u : s;

    G_CPTR(float) src = reinterpret_cast<G_CPTR(float)>(args.gv_f32_va) + (static_cast<uint64_t>(s) * M + m) * H;
    G_CPTR(float) nw = reinterpret_cast<G_CPTR(float)>(args.norm_w_va) + static_cast<uint64_t>(x_slot) * H;
    G_PTR(uint16_t) dst = reinterpret_cast<G_PTR(uint16_t)>(args.out_f16_va) + (static_cast<uint64_t>(s) * M + m) * H;

    float sq_sum = 0.0f;
    if ((H & 3u) == 0u && (((reinterpret_cast<uint64_t>(src) | reinterpret_cast<uint64_t>(nw)) & 15ull) == 0ull) && ((reinterpret_cast<uint64_t>(dst) & 7ull) == 0ull)) {
        const uint32_t h4_cnt = H >> 2;
        G_CPTR(float4) src4 = reinterpret_cast<G_CPTR(float4)>(src);
        G_CPTR(float4) nw4 = reinterpret_cast<G_CPTR(float4)>(nw);
        G_PTR(uint2) dst2 = reinterpret_cast<G_PTR(uint2)>(dst);
        for (uint32_t h4 = tid; h4 < h4_cnt; h4 += 256u) {
            const float4 v = src4[h4];
            sq_sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        const float inv_g = rsqrtf(cta256_sum(sq_sum, lds_w) / static_cast<float>(H) + args.rms_eps);
        for (uint32_t h4 = tid; h4 < h4_cnt; h4 += 256u) {
            const float4 v = src4[h4];
            const float4 w = nw4[h4];
            const uint32_t p01 = hix2_pack_h2_bits(v.x * inv_g * w.x, v.y * inv_g * w.y);
            const uint32_t p23 = hix2_pack_h2_bits(v.z * inv_g * w.z, v.w * inv_g * w.w);
            dst2[h4] = make_uint2(p01, p23);
        }
    } else {
        for (uint32_t h = tid; h < H; h += 256u) {
            const float v = src[h];
            sq_sum += v * v;
        }
        const float inv_g = rsqrtf(cta256_sum(sq_sum, lds_w) / static_cast<float>(H) + args.rms_eps);
        for (uint32_t h = tid; h < H; h += 256u) {
            dst[h] = f2h_bits(src[h] * inv_g * nw[h]);
        }
    }
}

// 5. Batched post_attn SConv + block_states save + residual: grid=((H+255)/256, ceil(M/32))
template <typename SrcT>
__device__ __forceinline__ float load_sconv_src(G_CPTR(SrcT) p, uint64_t idx);

template <>
__device__ __forceinline__ float load_sconv_src<uint16_t>(G_CPTR(uint16_t) p, uint64_t idx) {
    return h_bits2f(p[idx]);
}

template <>
__device__ __forceinline__ float load_sconv_src<float>(G_CPTR(float) p, uint64_t idx) {
    return p[idx];
}

template <typename SrcT>
__device__ __forceinline__ void sconv_residual_prefill_impl(Hix2PrefillSconvResArgs args) {
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * 32u;
    const uint32_t H = args.hidden_size;
    if (c >= H || m_base >= args.m_tokens) return;

    const uint32_t m_end = ((m_base + 32u) < args.m_tokens) ? (m_base + 32u) : args.m_tokens;
    G_CPTR(SrcT) o_out = reinterpret_cast<G_CPTR(SrcT)>(args.o_out_va);
    G_CPTR(float) ast = reinterpret_cast<G_CPTR(float)>(args.attn_state_va);
    G_CPTR(float) cw = reinterpret_cast<G_CPTR(float)>(args.conv_w_va) + static_cast<uint64_t>(c) * 4u;
    const float w0 = cw[3], w1 = cw[2], w2 = cw[1], w3 = cw[0];
    const float inv_r5 = rsqrtf(5.0f);

    G_PTR(float) pa_ptr = (args.post_attn_va != 0ull) ? reinterpret_cast<G_PTR(float)>(args.post_attn_va) : nullptr;
    G_CPTR(float) hid = reinterpret_cast<G_CPTR(float)>(args.hidden_va);
    G_PTR(float) res = reinterpret_cast<G_PTR(float)>(args.residual_va);
    G_PTR(float) bs = reinterpret_cast<G_PTR(float)>(args.block_states_va) + static_cast<uint64_t>(args.n_blocks) * args.block_stride_elems;

    const uint32_t pos0 = args.seq_pos_start + m_base;
    float h1 = (pos0 >= 1u)
        ? ((m_base >= 1u) ? load_sconv_src(o_out, static_cast<uint64_t>(m_base - 1u) * H + c) : ast[0u * H + c])
        : 0.0f;
    float h2 = (pos0 >= 2u)
        ? ((m_base >= 2u) ? load_sconv_src(o_out, static_cast<uint64_t>(m_base - 2u) * H + c) : ast[static_cast<uint64_t>(1u - m_base) * H + c])
        : 0.0f;
    float h3 = (pos0 >= 3u)
        ? ((m_base >= 3u) ? load_sconv_src(o_out, static_cast<uint64_t>(m_base - 3u) * H + c) : ast[static_cast<uint64_t>(2u - m_base) * H + c])
        : 0.0f;

    for (uint32_t m = m_base; m < m_end; ++m) {
        const float x0 = load_sconv_src(o_out, static_cast<uint64_t>(m) * H + c);
        const float pa = (x0 * w0 + h1 * w1 + h2 * w2 + h3 * w3 + x0) * inv_r5;
        h3 = h2;
        h2 = h1;
        h1 = x0;
        const uint64_t idx = static_cast<uint64_t>(m) * H + c;
        if (pa_ptr != nullptr) pa_ptr[idx] = pa;
        const float hv = hid[idx];
        if (args.is_boundary != 0u) {
            bs[idx] = hv;
            res[idx] = pa;
        } else {
            res[idx] = hv + pa;
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_sconv_residual_prefill(Hix2PrefillSconvResArgs args) {
    sconv_residual_prefill_impl<uint16_t>(args);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_sconv_residual_f32_prefill(Hix2PrefillSconvResArgs args) {
    sconv_residual_prefill_impl<float>(args);
}

template <typename SrcT>
__device__ __forceinline__ void sconv_state_commit_impl(uint64_t src_va, uint64_t state_f32_va, uint32_t m_tokens, uint32_t hidden_size) {
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (c >= hidden_size || m_tokens == 0u) return;
    G_CPTR(SrcT) src = reinterpret_cast<G_CPTR(SrcT)>(src_va);
    G_PTR(float) st = reinterpret_cast<G_PTR(float)>(state_f32_va);
    const float n0 = load_sconv_src(src, static_cast<uint64_t>(m_tokens - 1u) * hidden_size + c);
    const float n1 = (m_tokens >= 2u) ? load_sconv_src(src, static_cast<uint64_t>(m_tokens - 2u) * hidden_size + c) : st[0u * hidden_size + c];
    const float n2 = (m_tokens >= 3u)
        ? load_sconv_src(src, static_cast<uint64_t>(m_tokens - 3u) * hidden_size + c)
        : ((m_tokens == 2u) ? st[0u * hidden_size + c] : st[1u * hidden_size + c]);
    st[0u * hidden_size + c] = n0;
    st[1u * hidden_size + c] = n1;
    st[2u * hidden_size + c] = n2;
}

// 5b/6b. Shared state commit for 4-tap F16 history -> 3-slot F32 state: grid=((H+255)/256)
extern "C" __global__ __launch_bounds__(256)
void hix2_sconv_state_commit_f16(uint64_t src_f16_va, uint64_t state_f32_va, uint32_t m_tokens, uint32_t hidden_size) {
    sconv_state_commit_impl<uint16_t>(src_f16_va, state_f32_va, m_tokens, hidden_size);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_sconv_state_commit_f32(uint64_t src_f32_va, uint64_t state_f32_va, uint32_t m_tokens, uint32_t hidden_size) {
    sconv_state_commit_impl<float>(src_f32_va, state_f32_va, m_tokens, hidden_size);
}

// 6. Batched TopK-8 MoE Weighted Sum + post_mlp SConv + residual update
extern "C" __global__ __launch_bounds__(256)
void hix2_moe_accum_prefill(Hix2PrefillMoeAccumArgs args) {
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * 32u;
    const uint32_t H = args.hidden_size;
    if (c >= H || m_base >= args.m_tokens) return;

    const uint32_t m_end = ((m_base + 32u) < args.m_tokens) ? (m_base + 32u) : args.m_tokens;
    G_CPTR(uint16_t) eo = reinterpret_cast<G_CPTR(uint16_t)>(args.expert_outs_va);
    G_CPTR(float) wts = reinterpret_cast<G_CPTR(float)>(args.router_wts_va);
    G_CPTR(float) mst = reinterpret_cast<G_CPTR(float)>(args.mlp_state_va);
    G_CPTR(float) cw = reinterpret_cast<G_CPTR(float)>(args.conv_w_va) + static_cast<uint64_t>(c) * 4u;
    const float w0 = cw[3], w1 = cw[2], w2 = cw[1], w3 = cw[0];
    const float inv_r5 = rsqrtf(5.0f);
    G_CPTR(float) res = reinterpret_cast<G_CPTR(float)>(args.residual_va);
    G_PTR(float) hid = reinterpret_cast<G_PTR(float)>(args.hidden_va);

    auto eval_moe = [&](uint32_t tok) -> float {
        const uint64_t p_base = static_cast<uint64_t>(tok) * args.top_k;
        float s = 0.0f;
        for (uint32_t k = 0u; k < args.top_k; ++k) {
            s += wts[p_base + k] * h_bits2f(eo[(p_base + k) * H + c]);
        }
        return s;
    };

    const uint32_t pos0 = args.seq_pos_start + m_base;
    float h1 = (pos0 >= 1u) ? ((m_base >= 1u) ? eval_moe(m_base - 1u) : mst[0u * H + c]) : 0.0f;
    float h2 = (pos0 >= 2u) ? ((m_base >= 2u) ? eval_moe(m_base - 2u) : mst[static_cast<uint64_t>(1u - m_base) * H + c]) : 0.0f;
    float h3 = (pos0 >= 3u) ? ((m_base >= 3u) ? eval_moe(m_base - 3u) : mst[static_cast<uint64_t>(2u - m_base) * H + c]) : 0.0f;

    for (uint32_t m = m_base; m < m_end; ++m) {
        const float x0 = eval_moe(m);
        const float pm = (x0 * w0 + h1 * w1 + h2 * w2 + h3 * w3 + x0) * inv_r5;
        h3 = h2;
        h2 = h1;
        h1 = x0;
        const uint64_t idx = static_cast<uint64_t>(m) * H + c;
        hid[idx] = res[idx] + pm;
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_moe_state_commit(uint64_t expert_outs_va, uint64_t router_wts_va, uint64_t mlp_state_va, uint32_t m_tokens, uint32_t hidden_size, uint32_t top_k) {
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (c >= hidden_size || m_tokens == 0u) return;
    G_CPTR(uint16_t) eo = reinterpret_cast<G_CPTR(uint16_t)>(expert_outs_va);
    G_CPTR(float) wts = reinterpret_cast<G_CPTR(float)>(router_wts_va);
    G_PTR(float) mst = reinterpret_cast<G_PTR(float)>(mlp_state_va);

    auto eval_moe = [&](uint32_t tok) -> float {
        const uint64_t p_base = static_cast<uint64_t>(tok) * top_k;
        float s = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            s += wts[p_base + k] * h_bits2f(eo[(p_base + k) * hidden_size + c]);
        }
        return s;
    };

    const float n0 = eval_moe(m_tokens - 1u);
    const float n1 = (m_tokens >= 2u) ? eval_moe(m_tokens - 2u) : mst[0u * hidden_size + c];
    const float n2 = (m_tokens >= 3u)
        ? eval_moe(m_tokens - 3u)
        : ((m_tokens == 2u) ? mst[0u * hidden_size + c] : mst[1u * hidden_size + c]);
    mst[0u * hidden_size + c] = n0;
    mst[1u * hidden_size + c] = n1;
    mst[2u * hidden_size + c] = n2;
}

// 7. Capture BF16 auxiliary tap from FP32 hidden buffer: grid=((H+255)/256)
extern "C" __global__ __launch_bounds__(256)
void hix2_capture_tap_bf16(uint64_t src_f32_va, uint64_t dst_bf16_va, uint32_t hidden_size) {
    const uint32_t h = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (h < hidden_size) {
        reinterpret_cast<G_PTR(uint16_t)>(dst_bf16_va)[h] = f2bf16_rtne_bits(reinterpret_cast<G_CPTR(float)>(src_f32_va)[h]);
    }
}

// 8. Batched RMSNorm (F32 -> FP16) + optional BF16 tap3: grid=(m_tokens), block=(256)
extern "C" __global__ __launch_bounds__(256)
void hix2_final_norm_tap_prefill(Hix2PrefillFinalNormArgs args) {
    __shared__ float lds_w[8];
    const uint32_t m = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    G_CPTR(float) src = reinterpret_cast<G_CPTR(float)>(args.in_f32_va) + static_cast<uint64_t>(m) * H;
    G_CPTR(float) nw = reinterpret_cast<G_CPTR(float)>(args.norm_w_va);
    G_PTR(uint16_t) dst16 = reinterpret_cast<G_PTR(uint16_t)>(args.out_f16_va) + static_cast<uint64_t>(m) * H;
    G_PTR(uint16_t) tap = reinterpret_cast<G_PTR(uint16_t)>(args.tap_bf16_va);

    float sq = 0.0f;
    for (uint32_t h = tid; h < H; h += 256u) {
        const float v = src[h];
        sq += v * v;
    }
    const float inv = rsqrtf(cta256_sum(sq, lds_w) / static_cast<float>(H) + args.rms_eps);
    for (uint32_t h = tid; h < H; h += 256u) {
        const float y = src[h] * inv * nw[h];
        if (m == 0u && args.write_tap != 0u && tap != nullptr) {
            tap[h] = f2bf16_rtne_bits(y);
        }
        dst16[h] = f2h_bits(y);
    }
}

