#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_fwht.h"
#include "hix2_hi2_v5.h"
#include "hix2_moe_sort.h"
#include "hix2_qwen4.h"

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_router_topk8_f32(Hix2Qwen4RouterTopk8Args args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens || args.num_experts == 0u || args.num_experts > 512u ||
        args.top_k == 0u || args.top_k > args.num_experts) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t H = args.hidden_size;
    const uint32_t ne = args.num_experts;

    __shared__ uint32_t sx_u32[2048];
    __shared__ float s_logits[512];

    G_CPTR(uint32_t) x_row = reinterpret_cast<G_CPTR(uint32_t)>(args.x_va) + static_cast<uint64_t>(t) * (H >> 1);
    const uint32_t h_words = H >> 1;
    for (uint32_t w = tid; w < h_words; w += 256u) {
        sx_u32[w] = x_row[w];
    }
    __syncthreads();

    G_CPTR(uint32_t) gw_base = reinterpret_cast<G_CPTR(uint32_t)>(args.gate_w_va);
    const bool can_v4 = ((H & 7u) == 0u) && ((args.gate_w_va & 15ull) == 0ull);
    const uint32_t h_v4 = h_words >> 2;
    for (uint32_t e = wave; e < ne; e += 8u) {
        G_CPTR(uint32_t) gw = gw_base + static_cast<uint64_t>(e) * h_words;
        float acc = 0.0f;
        if (can_v4) {
            G_CPTR(uint4) gw4 = reinterpret_cast<G_CPTR(uint4)>(gw);
            const uint4* sx4 = reinterpret_cast<const uint4*>(sx_u32);
            for (uint32_t v = lane; v < h_v4; v += 32u) {
                const uint4 xq = sx4[v];
                const uint4 gq = gw4[v];
                acc = hix2_dot2_u32(xq.x, gq.x, acc);
                acc = hix2_dot2_u32(xq.y, gq.y, acc);
                acc = hix2_dot2_u32(xq.z, gq.z, acc);
                acc = hix2_dot2_u32(xq.w, gq.w, acc);
            }
        } else {
            for (uint32_t w = lane; w < h_words; w += 32u) {
                acc = hix2_dot2_u32(sx_u32[w], gw[w], acc);
            }
        }
        acc = hix2_wave_sum_f32(acc);
        if (lane == 0u) s_logits[e] = acc;
    }
    __syncthreads();

    if (wave == 0u) {
        hix2_qwen4_router_select_wave0(
            args.out_ids_va + static_cast<uint64_t>(t) * args.top_k * 4ull,
            args.out_weights_va + static_cast<uint64_t>(t) * args.top_k * 4ull,
            ne, args.top_k, args.norm_topk_prob, lane, s_logits);
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_moe_combine_f16(Hix2Qwen4MoeCombineArgs args) {
    __shared__ float lds_red[8];
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    const uint32_t K = args.top_k;

    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(t) * H;
    G_CPTR(uint16_t) sg_w = reinterpret_cast<G_CPTR(uint16_t)>(args.shared_gate_w_va);
    float sg_dot = 0.0f;
    if ((H & 7u) == 0u && ((reinterpret_cast<uint64_t>(x_row) | reinterpret_cast<uint64_t>(sg_w)) & 15ull) == 0ull) {
        G_CPTR(uint4) x_u4 = reinterpret_cast<G_CPTR(uint4)>(x_row);
        G_CPTR(uint4) w_u4 = reinterpret_cast<G_CPTR(uint4)>(sg_w);
        const uint32_t n_v4 = H >> 3;
        for (uint32_t p = tid; p < n_v4; p += 256u) {
            const uint4 xv = x_u4[p];
            const uint4 wv = w_u4[p];
            sg_dot = hix2_dot2_u32(xv.x, wv.x, sg_dot);
            sg_dot = hix2_dot2_u32(xv.y, wv.y, sg_dot);
            sg_dot = hix2_dot2_u32(xv.z, wv.z, sg_dot);
            sg_dot = hix2_dot2_u32(xv.w, wv.w, sg_dot);
        }
    } else if ((H & 1u) == 0u && ((reinterpret_cast<uint64_t>(x_row) | reinterpret_cast<uint64_t>(sg_w)) & 3ull) == 0ull) {
        G_CPTR(uint32_t) x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(x_row);
        G_CPTR(uint32_t) w_u32 = reinterpret_cast<G_CPTR(uint32_t)>(sg_w);
        const uint32_t n_pairs = H >> 1;
        for (uint32_t p = tid; p < n_pairs; p += 256u) {
            sg_dot = hix2_dot2_u32(x_u32[p], w_u32[p], sg_dot);
        }
    } else {
        for (uint32_t i = tid; i < H; i += 256u) {
            sg_dot += hix2_h_bits2f(x_row[i]) * hix2_h_bits2f(sg_w[i]);
        }
    }
    constexpr float kLog2E = 1.4426950408889634f;
    const float sg = 1.0f / (1.0f + hw_exp2_f32(-hix2_block_sum_256_f32(sg_dot, lds_red) * kLog2E));

    G_CPTR(uint16_t) routed = reinterpret_cast<G_CPTR(uint16_t)>(args.routed_outs_va) +
                              static_cast<uint64_t>(t) * K * H;
    G_CPTR(uint16_t) shared = reinterpret_cast<G_CPTR(uint16_t)>(args.shared_out_va) + static_cast<uint64_t>(t) * H;
    G_CPTR(float) rw = reinterpret_cast<G_CPTR(float)>(args.router_wts_va) + static_cast<uint64_t>(t) * K;
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(args.out_va) + static_cast<uint64_t>(t) * H;

    if ((H & 7u) == 0u && K <= 16u &&
        ((args.routed_outs_va | args.shared_out_va | args.out_va) & 15ull) == 0ull) {
        __shared__ float s_rw[16];
        if (tid < K) s_rw[tid] = rw[tid];
        __syncthreads();
        const uint32_t nv4 = H >> 3;
        G_CPTR(uint4) sh4 = reinterpret_cast<G_CPTR(uint4)>(shared);
        G_CPTR(uint4) rt4 = reinterpret_cast<G_CPTR(uint4)>(routed);
        G_PTR(uint4) out4 = reinterpret_cast<G_PTR(uint4)>(out);
        for (uint32_t p = tid; p < nv4; p += 256u) {
            const uint4 sv = sh4[p];
            const uint32_t sw[4] = { sv.x, sv.y, sv.z, sv.w };
            float acc[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float a, b;
                hix2_unpack_h2_word(sw[j], a, b);
                acc[2 * j] = sg * a;
                acc[2 * j + 1] = sg * b;
            }
            for (uint32_t k = 0u; k < K; ++k) {
                const float w = s_rw[k];
                const uint4 rv = rt4[static_cast<uint64_t>(k) * nv4 + p];
                const uint32_t rwords[4] = { rv.x, rv.y, rv.z, rv.w };
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float a, b;
                    hix2_unpack_h2_word(rwords[j], a, b);
                    acc[2 * j] += w * a;
                    acc[2 * j + 1] += w * b;
                }
            }
            out4[p] = make_uint4(
                hix2_pack_h2_bits(acc[0], acc[1]),
                hix2_pack_h2_bits(acc[2], acc[3]),
                hix2_pack_h2_bits(acc[4], acc[5]),
                hix2_pack_h2_bits(acc[6], acc[7]));
        }
        return;
    }

    for (uint32_t i = tid; i < H; i += 256u) {
        float acc = sg * hix2_h_bits2f(shared[i]);
        for (uint32_t k = 0u; k < K; ++k) {
            acc += rw[k] * hix2_h_bits2f(routed[static_cast<uint64_t>(k) * H + i]);
        }
        out[i] = hix2_f2h_bits(acc);
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_moe_combine_ep_f16(Hix2Qwen4MoeCombineEpArgs args) {
    __shared__ float lds_red[8];
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    const uint32_t K = args.top_k;
    const uint32_t ep_w = (args.ep_world > 1u) ? args.ep_world : 1u;
    const uint32_t ep_r = args.ep_rank;
    const uint32_t emod = (args.expert_mod > 0u) ? args.expert_mod : 1u;

    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(t) * H;
    G_CPTR(uint16_t) sg_w = reinterpret_cast<G_CPTR(uint16_t)>(args.shared_gate_w_va);
    float sg_dot = 0.0f;
    if ((H & 7u) == 0u && ((reinterpret_cast<uint64_t>(x_row) | reinterpret_cast<uint64_t>(sg_w)) & 15ull) == 0ull) {
        G_CPTR(uint4) x_u4 = reinterpret_cast<G_CPTR(uint4)>(x_row);
        G_CPTR(uint4) w_u4 = reinterpret_cast<G_CPTR(uint4)>(sg_w);
        const uint32_t n_v4 = H >> 3;
        for (uint32_t p = tid; p < n_v4; p += 256u) {
            const uint4 xv = x_u4[p];
            const uint4 wv = w_u4[p];
            sg_dot = hix2_dot2_u32(xv.x, wv.x, sg_dot);
            sg_dot = hix2_dot2_u32(xv.y, wv.y, sg_dot);
            sg_dot = hix2_dot2_u32(xv.z, wv.z, sg_dot);
            sg_dot = hix2_dot2_u32(xv.w, wv.w, sg_dot);
        }
    } else if ((H & 1u) == 0u && ((reinterpret_cast<uint64_t>(x_row) | reinterpret_cast<uint64_t>(sg_w)) & 3ull) == 0ull) {
        G_CPTR(uint32_t) x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(x_row);
        G_CPTR(uint32_t) w_u32 = reinterpret_cast<G_CPTR(uint32_t)>(sg_w);
        const uint32_t n_pairs = H >> 1;
        for (uint32_t p = tid; p < n_pairs; p += 256u) {
            sg_dot = hix2_dot2_u32(x_u32[p], w_u32[p], sg_dot);
        }
    } else {
        for (uint32_t i = tid; i < H; i += 256u) {
            sg_dot += hix2_h_bits2f(x_row[i]) * hix2_h_bits2f(sg_w[i]);
        }
    }
    constexpr float kLog2E = 1.4426950408889634f;
    const float sg = 1.0f / (1.0f + hw_exp2_f32(-hix2_block_sum_256_f32(sg_dot, lds_red) * kLog2E));

    G_CPTR(uint16_t) routed = reinterpret_cast<G_CPTR(uint16_t)>(args.routed_outs_va) +
                              static_cast<uint64_t>(t) * K * H;
    G_CPTR(uint16_t) shared = reinterpret_cast<G_CPTR(uint16_t)>(args.shared_out_va) + static_cast<uint64_t>(t) * H;
    G_CPTR(float) rw = reinterpret_cast<G_CPTR(float)>(args.router_wts_va) + static_cast<uint64_t>(t) * K;
    G_CPTR(uint32_t) rids = reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va) + static_cast<uint64_t>(t) * K;
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(args.out_va) + static_cast<uint64_t>(t) * H;

    if ((H & 7u) == 0u && K <= 16u &&
        ((args.routed_outs_va | args.shared_out_va | args.out_va) & 15ull) == 0ull) {
        __shared__ float s_rw[16];
        __shared__ uint32_t s_owned[16];
        if (tid < K) {
            s_rw[tid] = rw[tid];
            const uint32_t eid = rids[tid] % emod;
            s_owned[tid] = ((ep_w == 1u) || ((eid % ep_w) == ep_r)) ? 1u : 0u;
        }
        __syncthreads();
        const uint32_t nv4 = H >> 3;
        G_CPTR(uint4) sh4 = reinterpret_cast<G_CPTR(uint4)>(shared);
        G_CPTR(uint4) rt4 = reinterpret_cast<G_CPTR(uint4)>(routed);
        G_PTR(uint4) out4 = reinterpret_cast<G_PTR(uint4)>(out);
        for (uint32_t p = tid; p < nv4; p += 256u) {
            const uint4 sv = sh4[p];
            const uint32_t sw[4] = { sv.x, sv.y, sv.z, sv.w };
            float acc[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float a, b;
                hix2_unpack_h2_word(sw[j], a, b);
                acc[2 * j] = sg * a;
                acc[2 * j + 1] = sg * b;
            }
            for (uint32_t k = 0u; k < K; ++k) {
                if (s_owned[k] == 0u) continue;
                const float w = s_rw[k];
                const uint4 rv = rt4[static_cast<uint64_t>(k) * nv4 + p];
                const uint32_t rwords[4] = { rv.x, rv.y, rv.z, rv.w };
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float a, b;
                    hix2_unpack_h2_word(rwords[j], a, b);
                    acc[2 * j] += w * a;
                    acc[2 * j + 1] += w * b;
                }
            }
            out4[p] = make_uint4(
                hix2_pack_h2_bits(acc[0], acc[1]),
                hix2_pack_h2_bits(acc[2], acc[3]),
                hix2_pack_h2_bits(acc[4], acc[5]),
                hix2_pack_h2_bits(acc[6], acc[7]));
        }
        return;
    }

    for (uint32_t i = tid; i < H; i += 256u) {
        float acc = sg * hix2_h_bits2f(shared[i]);
        for (uint32_t k = 0u; k < K; ++k) {
            const uint32_t eid = rids[k] % emod;
            if (ep_w == 1u || (eid % ep_w) == ep_r) {
                acc += rw[k] * hix2_h_bits2f(routed[static_cast<uint64_t>(k) * H + i]);
            }
        }
        out[i] = hix2_f2h_bits(acc);
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_moe_unrot_combine_ep_f16(Hix2Qwen4MoeUnrotCombineEpArgs args) {
    __shared__ float lds_red[8];
    __shared__ float s_rw[16];
    __shared__ int32_t s_local_eid[16];
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t H = args.hidden_size;
    const uint32_t K = args.top_k;
    const uint32_t ep_w = (args.ep_world > 1u) ? args.ep_world : 1u;
    const uint32_t ep_r = args.ep_rank;
    const uint32_t emod = (args.expert_mod > 0u) ? args.expert_mod : 1u;

    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(t) * H;
    G_CPTR(uint16_t) sg_w = reinterpret_cast<G_CPTR(uint16_t)>(args.shared_gate_w_va);
    float sg_dot = 0.0f;
    if ((H & 7u) == 0u && ((reinterpret_cast<uint64_t>(x_row) | reinterpret_cast<uint64_t>(sg_w)) & 15ull) == 0ull) {
        G_CPTR(uint4) x_u4 = reinterpret_cast<G_CPTR(uint4)>(x_row);
        G_CPTR(uint4) w_u4 = reinterpret_cast<G_CPTR(uint4)>(sg_w);
        const uint32_t n_v4 = H >> 3;
        for (uint32_t p = tid; p < n_v4; p += 256u) {
            const uint4 xv = x_u4[p];
            const uint4 wv = w_u4[p];
            sg_dot = hix2_dot2_u32(xv.x, wv.x, sg_dot);
            sg_dot = hix2_dot2_u32(xv.y, wv.y, sg_dot);
            sg_dot = hix2_dot2_u32(xv.z, wv.z, sg_dot);
            sg_dot = hix2_dot2_u32(xv.w, wv.w, sg_dot);
        }
    } else if ((H & 1u) == 0u && ((reinterpret_cast<uint64_t>(x_row) | reinterpret_cast<uint64_t>(sg_w)) & 3ull) == 0ull) {
        G_CPTR(uint32_t) x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(x_row);
        G_CPTR(uint32_t) w_u32 = reinterpret_cast<G_CPTR(uint32_t)>(sg_w);
        const uint32_t n_pairs = H >> 1;
        for (uint32_t p = tid; p < n_pairs; p += 256u) {
            sg_dot = hix2_dot2_u32(x_u32[p], w_u32[p], sg_dot);
        }
    } else {
        for (uint32_t i = tid; i < H; i += 256u) {
            sg_dot += hix2_h_bits2f(x_row[i]) * hix2_h_bits2f(sg_w[i]);
        }
    }

    G_CPTR(float) rw = reinterpret_cast<G_CPTR(float)>(args.router_wts_va) + static_cast<uint64_t>(t) * K;
    G_CPTR(uint32_t) rids = reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va) + static_cast<uint64_t>(t) * K;
    if (tid < K) {
        s_rw[tid] = rw[tid];
        const uint32_t geid = rids[tid] % emod;
        const bool owned = (ep_w == 1u) || ((geid % ep_w) == ep_r);
        s_local_eid[tid] = owned ? static_cast<int32_t>((ep_w > 1u) ? (geid / ep_w) : geid) : -1;
    }

    constexpr float kLog2E = 1.4426950408889634f;
    const float sg = 1.0f / (1.0f + hw_exp2_f32(-hix2_block_sum_256_f32(sg_dot, lds_red) * kLog2E));
    __syncthreads();

    G_CPTR(uint16_t) shared = reinterpret_cast<G_CPTR(uint16_t)>(args.shared_out_va) + static_cast<uint64_t>(t) * H;
    G_CPTR(uint16_t) routed = reinterpret_cast<G_CPTR(uint16_t)>(args.routed_outs_va) + static_cast<uint64_t>(t) * K * H;
    G_CPTR(Hix2Hi2V6Desc) descs = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(args.w2_descs_va);
    G_PTR(uint16_t) out_row = reinterpret_cast<G_PTR(uint16_t)>(args.out_va) + static_cast<uint64_t>(t) * H;
    const uint32_t n_blocks = H >> 7;

    for (uint32_t cb = wave; cb < n_blocks; cb += 8u) {
        const uint32_t base_c = cb * 128u + lane * 4u;
        const uint2 sv = *reinterpret_cast<G_CPTR(uint2)>(shared + base_c);
        float acc[4];
        hix2_unpack_h2_word(sv.x, acc[0], acc[1]);
        hix2_unpack_h2_word(sv.y, acc[2], acc[3]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] *= sg;

        for (uint32_t k = 0u; k < K; ++k) {
            const int32_t lei = s_local_eid[k];
            if (lei < 0) continue;
            const uint32_t le = static_cast<uint32_t>(lei);
            const uint2 rv = *reinterpret_cast<G_CPTR(uint2)>(routed + static_cast<uint64_t>(k) * H + base_c);
            float v[4];
            hix2_unpack_h2_word(rv.x, v[0], v[1]);
            hix2_unpack_h2_word(rv.y, v[2], v[3]);
            hix2_fwht128_wave32_regs(v, lane);
            const Hix2Hi2V6Desc& d = descs[le];
            const uint32_t sign_base = d.row_off + base_c;
            v[0] *= hix2_rademacher_sign(d.row_seed, sign_base + 0u);
            v[1] *= hix2_rademacher_sign(d.row_seed, sign_base + 1u);
            v[2] *= hix2_rademacher_sign(d.row_seed, sign_base + 2u);
            v[3] *= hix2_rademacher_sign(d.row_seed, sign_base + 3u);
            const bool apply_rs = ((d.flags & HIX2_HI2V6_FLAG_APPLY_RS) == 0u) && (d.row_scale_va != 0ull);
            if (apply_rs) {
                const float4 rsv = *reinterpret_cast<G_CPTR(float4)>(reinterpret_cast<G_CPTR(float)>(d.row_scale_va) + base_c);
                v[0] *= rsv.x;
                v[1] *= rsv.y;
                v[2] *= rsv.z;
                v[3] *= rsv.w;
            }
            const float w = s_rw[k];
            acc[0] += w * v[0];
            acc[1] += w * v[1];
            acc[2] += w * v[2];
            acc[3] += w * v[3];
        }

        *reinterpret_cast<G_PTR(uint2)>(out_row + base_c) = make_uint2(
            hix2_pack_h2_bits(acc[0], acc[1]),
            hix2_pack_h2_bits(acc[2], acc[3]));
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_moe_hc_combine_f16(Hix2Qwen4MoeHcCombineArgs args) {
    __shared__ float lds_red[8];
    __shared__ float s_alpha[16];
    __shared__ float s_rw[16];
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens || args.hc_count > 16u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    const uint32_t K = args.top_k;
    const uint32_t HC = args.hc_count;

    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(t) * H;
    G_CPTR(uint16_t) sg_w = reinterpret_cast<G_CPTR(uint16_t)>(args.shared_gate_w_va);
    float sg_dot = 0.0f;
    if ((H & 7u) == 0u && ((reinterpret_cast<uint64_t>(x_row) | reinterpret_cast<uint64_t>(sg_w)) & 15ull) == 0ull) {
        G_CPTR(uint4) x_u4 = reinterpret_cast<G_CPTR(uint4)>(x_row);
        G_CPTR(uint4) w_u4 = reinterpret_cast<G_CPTR(uint4)>(sg_w);
        const uint32_t n_v4 = H >> 3;
        for (uint32_t p = tid; p < n_v4; p += 256u) {
            const uint4 xv = x_u4[p];
            const uint4 wv = w_u4[p];
            sg_dot = hix2_dot2_u32(xv.x, wv.x, sg_dot);
            sg_dot = hix2_dot2_u32(xv.y, wv.y, sg_dot);
            sg_dot = hix2_dot2_u32(xv.z, wv.z, sg_dot);
            sg_dot = hix2_dot2_u32(xv.w, wv.w, sg_dot);
        }
    } else if ((H & 1u) == 0u && ((reinterpret_cast<uint64_t>(x_row) | reinterpret_cast<uint64_t>(sg_w)) & 3ull) == 0ull) {
        G_CPTR(uint32_t) x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(x_row);
        G_CPTR(uint32_t) w_u32 = reinterpret_cast<G_CPTR(uint32_t)>(sg_w);
        const uint32_t n_pairs = H >> 1;
        for (uint32_t p = tid; p < n_pairs; p += 256u) {
            sg_dot = hix2_dot2_u32(x_u32[p], w_u32[p], sg_dot);
        }
    } else {
        for (uint32_t i = tid; i < H; i += 256u) {
            sg_dot += hix2_h_bits2f(x_row[i]) * hix2_h_bits2f(sg_w[i]);
        }
    }
    constexpr float kLog2E = 1.4426950408889634f;
    const float sg = 1.0f / (1.0f + hw_exp2_f32(-hix2_block_sum_256_f32(sg_dot, lds_red) * kLog2E));

    G_CPTR(float) rw = reinterpret_cast<G_CPTR(float)>(args.router_wts_va) + static_cast<uint64_t>(t) * K;
    if (tid < HC) {
        const float inj_v = hix2_h_bits2f(
            reinterpret_cast<G_CPTR(uint16_t)>(args.inj_logits_va)[static_cast<uint64_t>(t) * HC + tid]) * args.inv_hc;
        s_alpha[tid] = 2.0f / (1.0f + hw_exp2_f32(-inj_v * kLog2E));
    }
    if (K <= 16u && tid < K) {
        s_rw[tid] = rw[tid];
    }
    __syncthreads();

    G_CPTR(uint16_t) routed = reinterpret_cast<G_CPTR(uint16_t)>(args.routed_outs_va) +
                              static_cast<uint64_t>(t) * K * H;
    G_CPTR(uint16_t) shared = reinterpret_cast<G_CPTR(uint16_t)>(args.shared_out_va) + static_cast<uint64_t>(t) * H;
    G_PTR(uint16_t) s_io = reinterpret_cast<G_PTR(uint16_t)>(args.s_io_va) + static_cast<uint64_t>(t) * HC * H;

    if ((H & 7u) == 0u && K <= 16u &&
        ((args.routed_outs_va | args.shared_out_va | args.s_io_va) & 15ull) == 0ull) {
        const uint32_t nv4 = H >> 3;
        G_CPTR(uint4) sh4 = reinterpret_cast<G_CPTR(uint4)>(shared);
        G_CPTR(uint4) rt4 = reinterpret_cast<G_CPTR(uint4)>(routed);
        G_PTR(uint4) s4_io = reinterpret_cast<G_PTR(uint4)>(s_io);
        for (uint32_t p = tid; p < nv4; p += 256u) {
            const uint4 sv = sh4[p];
            const uint32_t sw[4] = { sv.x, sv.y, sv.z, sv.w };
            float acc[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float a, b;
                hix2_unpack_h2_word(sw[j], a, b);
                acc[2 * j] = sg * a;
                acc[2 * j + 1] = sg * b;
            }
            for (uint32_t k = 0u; k < K; ++k) {
                const float w = s_rw[k];
                const uint4 rv = rt4[static_cast<uint64_t>(k) * nv4 + p];
                const uint32_t rwords[4] = { rv.x, rv.y, rv.z, rv.w };
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float a, b;
                    hix2_unpack_h2_word(rwords[j], a, b);
                    acc[2 * j] += w * a;
                    acc[2 * j + 1] += w * b;
                }
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = hix2_round_f16_f(acc[j]);
            for (uint32_t c = 0u; c < HC; ++c) {
                const float alpha = s_alpha[c];
                const uint64_t off4 = static_cast<uint64_t>(c) * nv4 + p;
                const uint4 cv = s4_io[off4];
                const uint32_t cw[4] = { cv.x, cv.y, cv.z, cv.w };
                uint32_t ow[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float c0, c1;
                    hix2_unpack_h2_word(cw[j], c0, c1);
                    ow[j] = hix2_pack_h2_bits(c0 + alpha * acc[2 * j], c1 + alpha * acc[2 * j + 1]);
                }
                s4_io[off4] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
            }
        }
        return;
    }

    for (uint32_t i = tid; i < H; i += 256u) {
        float acc = sg * hix2_h_bits2f(shared[i]);
        for (uint32_t k = 0u; k < K; ++k) {
            acc += rw[k] * hix2_h_bits2f(routed[static_cast<uint64_t>(k) * H + i]);
        }
        const float sub_f16 = hix2_round_f16_f(acc);
        for (uint32_t c = 0u; c < HC; ++c) {
            const uint64_t off = static_cast<uint64_t>(c) * H + i;
            const float cur = hix2_h_bits2f(s_io[off]);
            s_io[off] = hix2_f2h_bits(cur + s_alpha[c] * sub_f16);
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_router_logits_f32(Hix2Qwen4RouterLogitsArgs args) {
    const uint32_t wave = static_cast<uint32_t>(threadIdx.x) >> 5;
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
    const uint32_t e = static_cast<uint32_t>(blockIdx.x) * 8u + wave;
    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * 4u;
    if (e >= args.num_experts || m_base >= args.m_tokens) return;
    const uint32_t rem_m = args.m_tokens - m_base;
    const uint32_t n_m = (rem_m < 4u) ? rem_m : 4u;

    const uint32_t H = args.hidden_size;
    const uint32_t h_words = H >> 1;
    const uint32_t h_v4 = H >> 3;
    const bool can_v4 = ((H & 7u) == 0u) && (((args.x_va | args.gate_w_va) & 15ull) == 0ull);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (can_v4) {
        G_CPTR(uint4) gw4 = reinterpret_cast<G_CPTR(uint4)>(args.gate_w_va) + static_cast<uint64_t>(e) * h_v4;
        G_CPTR(uint4) x0 = reinterpret_cast<G_CPTR(uint4)>(args.x_va) + static_cast<uint64_t>(m_base) * h_v4;
        G_CPTR(uint4) x1 = x0 + ((n_m > 1u) ? 1ull * h_v4 : 0ull);
        G_CPTR(uint4) x2 = x0 + ((n_m > 2u) ? 2ull * h_v4 : 0ull);
        G_CPTR(uint4) x3 = x0 + ((n_m > 3u) ? 3ull * h_v4 : 0ull);
        for (uint32_t v = lane; v < h_v4; v += 32u) {
            const uint4 gq = hix2_load_uint4_slc(&gw4[v], 1u);
            {
                const uint4 xq = x0[v];
                acc[0] = hix2_dot2_u32(xq.x, gq.x, acc[0]);
                acc[0] = hix2_dot2_u32(xq.y, gq.y, acc[0]);
                acc[0] = hix2_dot2_u32(xq.z, gq.z, acc[0]);
                acc[0] = hix2_dot2_u32(xq.w, gq.w, acc[0]);
            }
            if (n_m > 1u) {
                const uint4 xq = x1[v];
                acc[1] = hix2_dot2_u32(xq.x, gq.x, acc[1]);
                acc[1] = hix2_dot2_u32(xq.y, gq.y, acc[1]);
                acc[1] = hix2_dot2_u32(xq.z, gq.z, acc[1]);
                acc[1] = hix2_dot2_u32(xq.w, gq.w, acc[1]);
            }
            if (n_m > 2u) {
                const uint4 xq = x2[v];
                acc[2] = hix2_dot2_u32(xq.x, gq.x, acc[2]);
                acc[2] = hix2_dot2_u32(xq.y, gq.y, acc[2]);
                acc[2] = hix2_dot2_u32(xq.z, gq.z, acc[2]);
                acc[2] = hix2_dot2_u32(xq.w, gq.w, acc[2]);
            }
            if (n_m > 3u) {
                const uint4 xq = x3[v];
                acc[3] = hix2_dot2_u32(xq.x, gq.x, acc[3]);
                acc[3] = hix2_dot2_u32(xq.y, gq.y, acc[3]);
                acc[3] = hix2_dot2_u32(xq.z, gq.z, acc[3]);
                acc[3] = hix2_dot2_u32(xq.w, gq.w, acc[3]);
            }
        }
    } else {
        G_CPTR(uint32_t) gw = reinterpret_cast<G_CPTR(uint32_t)>(args.gate_w_va) + static_cast<uint64_t>(e) * h_words;
        G_CPTR(uint32_t) x_base = reinterpret_cast<G_CPTR(uint32_t)>(args.x_va) + static_cast<uint64_t>(m_base) * h_words;
        for (uint32_t w = lane; w < h_words; w += 32u) {
            const uint32_t gq = gw[w];
            for (uint32_t ti = 0u; ti < n_m; ++ti) {
                acc[ti] = hix2_dot2_u32(x_base[static_cast<uint64_t>(ti) * h_words + w], gq, acc[ti]);
            }
        }
    }

    G_PTR(float) out_p = reinterpret_cast<G_PTR(float)>(args.out_logits_va);
    for (uint32_t ti = 0u; ti < n_m; ++ti) {
        const float sum = hix2_wave_sum_f32(acc[ti]);
        if (lane == 0u) {
            out_p[static_cast<uint64_t>(m_base + ti) * args.num_experts + e] = sum;
        }
    }
}

extern "C" __global__ __launch_bounds__(32)
void hix2_qwen4_router_select_f32(Hix2Qwen4RouterSelectArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens || args.num_experts == 0u || args.num_experts > 512u ||
        args.top_k == 0u || args.top_k > args.num_experts) return;
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
    __shared__ float s_logits[512];
    G_CPTR(float) src = reinterpret_cast<G_CPTR(float)>(args.logits_va) + static_cast<uint64_t>(t) * args.num_experts;
    for (uint32_t e = lane; e < args.num_experts; e += 32u) {
        s_logits[e] = src[e];
    }
    __syncwarp();
    hix2_qwen4_router_select_wave0(
        args.out_ids_va + static_cast<uint64_t>(t) * args.top_k * 4ull,
        args.out_weights_va + static_cast<uint64_t>(t) * args.top_k * 4ull,
        args.num_experts, args.top_k, args.norm_topk_prob, lane, s_logits);
}

extern "C" __global__ __launch_bounds__(128)
void hix2_qwen4_router_select_batch_f32(Hix2Qwen4RouterSelectArgs args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t t = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const uint32_t ne = args.num_experts;
    if (t >= args.m_tokens || ne == 0u || ne > 512u ||
        args.top_k == 0u || args.top_k > ne) return;

    G_CPTR(float) src = reinterpret_cast<G_CPTR(float)>(args.logits_va) + static_cast<uint64_t>(t) * ne;
    const uint64_t out_ids_va = args.out_ids_va + static_cast<uint64_t>(t) * args.top_k * 4ull;
    const uint64_t out_wts_va = args.out_weights_va + static_cast<uint64_t>(t) * args.top_k * 4ull;

    if (ne <= 256u) {
        const uint32_t n_chunks = (ne + 31u) >> 5;
        float p_reg[8];
        float max_v = -1.0e30f;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t e = j * 32u + lane;
            const float v = (j < n_chunks && e < ne) ? src[e] : -1.0e30f;
            p_reg[j] = v;
            max_v = fmaxf(max_v, v);
        }
        max_v = hix2_wave_max_f32(max_v);

        float sum_exp = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t e = j * 32u + lane;
            const float ex = (j < n_chunks && e < ne) ? expf(p_reg[j] - max_v) : 0.0f;
            p_reg[j] = ex;
            sum_exp += ex;
        }
        sum_exp = hix2_wave_sum_f32(sum_exp);
        const float inv_exp = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            p_reg[j] *= inv_exp;
        }

        G_PTR(uint32_t) out_ids = reinterpret_cast<G_PTR(uint32_t)>(out_ids_va);
        G_PTR(float) out_wts = reinterpret_cast<G_PTR(float)>(out_wts_va);
        uint32_t used_mask = 0u;
        float sum_w = 0.0f;
        for (uint32_t k = 0u; k < args.top_k; ++k) {
            float bv = -1.0e30f;
            uint32_t be = 0xFFFFFFFFu;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t e = j * 32u + lane;
                if (j < n_chunks && e < ne && ((used_mask >> j) & 1u) == 0u) {
                    const float p = p_reg[j];
                    if (p > bv || (p == bv && e < be)) {
                        bv = p;
                        be = e;
                    }
                }
            }
            hix2_argmax_step<16>(bv, be);
            hix2_argmax_step<8>(bv, be);
            hix2_argmax_step<4>(bv, be);
            hix2_argmax_step<2>(bv, be);
            hix2_argmax_step<1>(bv, be);
            if ((be & 31u) == lane && (be >> 5) < 16u) {
                used_mask |= (1u << (be >> 5));
            }
            if (lane == 0u) {
                out_ids[k] = be;
                out_wts[k] = bv;
                sum_w += bv;
            }
        }
        if (lane == 0u && args.norm_topk_prob != 0u) {
            const float inv = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
            for (uint32_t k = 0u; k < args.top_k; ++k) {
                out_wts[k] *= inv;
            }
        }
        return;
    }

    __shared__ float s_logits[4][512];
    for (uint32_t e = lane; e < ne; e += 32u) {
        s_logits[wave][e] = src[e];
    }
    __syncwarp();
    hix2_qwen4_router_select_wave0<false>(
        out_ids_va, out_wts_va, ne, args.top_k, args.norm_topk_prob, lane, s_logits[wave]);
}

__device__ __forceinline__ float hix2_qwen4_shared_gate_dot(
    G_CPTR(uint16_t) x_row,
    G_CPTR(uint16_t) sg_w,
    uint32_t H,
    uint32_t tid) {
    float sg_dot = 0.0f;
    if ((H & 7u) == 0u && ((reinterpret_cast<uint64_t>(x_row) | reinterpret_cast<uint64_t>(sg_w)) & 15ull) == 0ull) {
        G_CPTR(uint4) x_u4 = reinterpret_cast<G_CPTR(uint4)>(x_row);
        G_CPTR(uint4) w_u4 = reinterpret_cast<G_CPTR(uint4)>(sg_w);
        const uint32_t n_v4 = H >> 3;
        for (uint32_t p = tid; p < n_v4; p += 256u) {
            const uint4 xv = x_u4[p];
            const uint4 wv = w_u4[p];
            sg_dot = hix2_dot2_u32(xv.x, wv.x, sg_dot);
            sg_dot = hix2_dot2_u32(xv.y, wv.y, sg_dot);
            sg_dot = hix2_dot2_u32(xv.z, wv.z, sg_dot);
            sg_dot = hix2_dot2_u32(xv.w, wv.w, sg_dot);
        }
    } else if ((H & 1u) == 0u && ((reinterpret_cast<uint64_t>(x_row) | reinterpret_cast<uint64_t>(sg_w)) & 3ull) == 0ull) {
        G_CPTR(uint32_t) x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(x_row);
        G_CPTR(uint32_t) w_u32 = reinterpret_cast<G_CPTR(uint32_t)>(sg_w);
        const uint32_t n_pairs = H >> 1;
        for (uint32_t p = tid; p < n_pairs; p += 256u) {
            sg_dot = hix2_dot2_u32(x_u32[p], w_u32[p], sg_dot);
        }
    } else {
        for (uint32_t i = tid; i < H; i += 256u) {
            sg_dot += hix2_h_bits2f(x_row[i]) * hix2_h_bits2f(sg_w[i]);
        }
    }
    return sg_dot;
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_moe_hc_combine_norm_f16(Hix2Qwen4MoeHcCombineNormArgs args) {
    __shared__ float lds_red[8];
    __shared__ float s_rw[16];
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t c = static_cast<uint32_t>(blockIdx.y);
    if (t >= args.m_tokens || c >= args.hc_count) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    const uint32_t K = args.top_k;
    const uint32_t HC = args.hc_count;

    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(t) * H;
    G_CPTR(uint16_t) sg_w = reinterpret_cast<G_CPTR(uint16_t)>(args.shared_gate_w_va);
    const float sg_dot = hix2_qwen4_shared_gate_dot(x_row, sg_w, H, tid);
    constexpr float kLog2E = 1.4426950408889634f;
    const float sg = 1.0f / (1.0f + hw_exp2_f32(-hix2_block_sum_256_f32(sg_dot, lds_red) * kLog2E));
    const float inj_v = hix2_h_bits2f(
        reinterpret_cast<G_CPTR(uint16_t)>(args.inj_logits_va)[static_cast<uint64_t>(t) * HC + c]) * args.inv_hc;
    const float alpha = 2.0f / (1.0f + hw_exp2_f32(-inj_v * kLog2E));

    G_CPTR(float) rw = reinterpret_cast<G_CPTR(float)>(args.router_wts_va) + static_cast<uint64_t>(t) * K;
    if (K <= 16u && tid < K) {
        s_rw[tid] = rw[tid];
    }
    if (K <= 16u) __syncthreads();

    G_CPTR(uint16_t) routed = reinterpret_cast<G_CPTR(uint16_t)>(args.routed_outs_va) + static_cast<uint64_t>(t) * K * H;
    G_CPTR(uint16_t) shared = reinterpret_cast<G_CPTR(uint16_t)>(args.shared_out_va) + static_cast<uint64_t>(t) * H;
    const uint64_t stream_off = (static_cast<uint64_t>(t) * HC + c) * H;
    G_PTR(uint16_t) s_io = reinterpret_cast<G_PTR(uint16_t)>(args.s_io_va) + stream_off;
    G_CPTR(uint16_t) nw = (args.next_norm_w_va != 0ull)
        ? (reinterpret_cast<G_CPTR(uint16_t)>(args.next_norm_w_va) + static_cast<uint64_t>(c) * H)
        : nullptr;
    G_PTR(uint16_t) s_hat = (args.next_norm_w_va != 0ull)
        ? (reinterpret_cast<G_PTR(uint16_t)>(args.s_hat_out_va) + stream_off)
        : nullptr;

    if (H <= 4096u && (H & 7u) == 0u && K <= 16u &&
        ((args.routed_outs_va | args.shared_out_va | args.s_io_va) & 15ull) == 0ull &&
        (args.next_norm_w_va == 0ull || ((args.next_norm_w_va | args.s_hat_out_va) & 15ull) == 0ull)) {
        const uint32_t nv4 = H >> 3;
        uint32_t vbw[2][4];
        float sq = 0.0f;
        G_CPTR(uint4) rt4 = reinterpret_cast<G_CPTR(uint4)>(routed);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const uint32_t idx = tid + static_cast<uint32_t>(p) * 256u;
            if (idx < nv4) {
                float acc[8];
                const uint4 sv = reinterpret_cast<G_CPTR(uint4)>(shared)[idx];
                const uint32_t sw[4] = { sv.x, sv.y, sv.z, sv.w };
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float a, b;
                    hix2_unpack_h2_word(sw[j], a, b);
                    acc[2 * j] = sg * a;
                    acc[2 * j + 1] = sg * b;
                }
                for (uint32_t k = 0u; k < K; ++k) {
                    const float w = s_rw[k];
                    const uint4 rv = rt4[static_cast<uint64_t>(k) * nv4 + idx];
                    const uint32_t rwords[4] = { rv.x, rv.y, rv.z, rv.w };
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float a, b;
                        hix2_unpack_h2_word(rwords[j], a, b);
                        acc[2 * j] += w * a;
                        acc[2 * j + 1] += w * b;
                    }
                }
                const uint4 sc4 = reinterpret_cast<G_CPTR(uint4)>(s_io)[idx];
                const uint32_t scw[4] = { sc4.x, sc4.y, sc4.z, sc4.w };
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float c0, c1;
                    hix2_unpack_h2_word(scw[j], c0, c1);
                    const float sub0 = hix2_round_f16_f(acc[2 * j]);
                    const float sub1 = hix2_round_f16_f(acc[2 * j + 1]);
                    vbw[p][j] = hix2_pack_h2_bits(c0 + alpha * sub0, c1 + alpha * sub1);
                    if (nw != nullptr) {
                        float f0, f1;
                        hix2_unpack_h2_word(vbw[p][j], f0, f1);
                        sq += f0 * f0 + f1 * f1;
                    }
                }
                reinterpret_cast<G_PTR(uint4)>(s_io)[idx] = make_uint4(vbw[p][0], vbw[p][1], vbw[p][2], vbw[p][3]);
            }
        }
        if (nw != nullptr) {
            const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + args.eps);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint32_t idx = tid + static_cast<uint32_t>(p) * 256u;
                if (idx < nv4) {
                    const uint4 nw4 = reinterpret_cast<G_CPTR(uint4)>(nw)[idx];
                    const uint32_t nww[4] = { nw4.x, nw4.y, nw4.z, nw4.w };
                    uint32_t ow[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float f0, f1, w0, w1;
                        hix2_unpack_h2_word(vbw[p][j], f0, f1);
                        hix2_unpack_h2_word(nww[j], w0, w1);
                        ow[j] = hix2_pack_h2_bits((f0 * inv_rms) * (1.0f + w0), (f1 * inv_rms) * (1.0f + w1));
                    }
                    reinterpret_cast<G_PTR(uint4)>(s_hat)[idx] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
                }
            }
        }
        return;
    }

    float sq = 0.0f;
    for (uint32_t i = tid; i < H; i += 256u) {
        float acc = sg * hix2_h_bits2f(shared[i]);
        for (uint32_t k = 0u; k < K; ++k) {
            acc += rw[k] * hix2_h_bits2f(routed[static_cast<uint64_t>(k) * H + i]);
        }
        const float sub_f16 = hix2_round_f16_f(acc);
        const uint16_t vb = hix2_f2h_bits(hix2_h_bits2f(s_io[i]) + alpha * sub_f16);
        s_io[i] = vb;
        if (nw != nullptr) {
            const float v = hix2_h_bits2f(vb);
            sq += v * v;
        }
    }
    if (nw != nullptr) {
        const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + args.eps);
        for (uint32_t i = tid; i < H; i += 256u) {
            const float v = hix2_h_bits2f(s_io[i]);
            s_hat[i] = hix2_f2h_bits((v * inv_rms) * (1.0f + hix2_h_bits2f(nw[i])));
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_moe_hc_combine_norm_prefill_f16(Hix2Qwen4MoeHcCombineNormArgs args) {
    __shared__ float lds_red[8];
    __shared__ float lds_sq[4][8];
    __shared__ float s_rw[16];
    __shared__ float s_alpha[4];
    __shared__ uint32_t lds_sub[512][4];
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    const uint32_t K = args.top_k;
    const uint32_t HC = args.hc_count;

    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(t) * H;
    G_CPTR(uint16_t) sg_w = reinterpret_cast<G_CPTR(uint16_t)>(args.shared_gate_w_va);
    const float sg_dot = hix2_qwen4_shared_gate_dot(x_row, sg_w, H, tid);

    constexpr float kLog2E = 1.4426950408889634f;
    G_CPTR(float) rw = reinterpret_cast<G_CPTR(float)>(args.router_wts_va) + static_cast<uint64_t>(t) * K;
    if (K <= 16u && tid < K) {
        s_rw[tid] = rw[tid];
    }
    if (HC <= 4u && tid < HC) {
        const float inj_v = hix2_h_bits2f(
            reinterpret_cast<G_CPTR(uint16_t)>(args.inj_logits_va)[static_cast<uint64_t>(t) * HC + tid]) * args.inv_hc;
        s_alpha[tid] = 2.0f / (1.0f + hw_exp2_f32(-inj_v * kLog2E));
    }
    // hix2_block_sum_256_f32 synchronizes the CTA, making s_rw and s_alpha visible.
    const float sg = 1.0f / (1.0f + hw_exp2_f32(-hix2_block_sum_256_f32(sg_dot, lds_red) * kLog2E));

    G_CPTR(uint16_t) routed = reinterpret_cast<G_CPTR(uint16_t)>(args.routed_outs_va) + static_cast<uint64_t>(t) * K * H;
    G_CPTR(uint16_t) shared = reinterpret_cast<G_CPTR(uint16_t)>(args.shared_out_va) + static_cast<uint64_t>(t) * H;

    if (H <= 2048u && (H & 7u) == 0u && K <= 16u && HC <= 4u &&
        ((args.routed_outs_va | args.shared_out_va | args.s_io_va) & 15ull) == 0ull &&
        (args.next_norm_w_va == 0ull || ((args.next_norm_w_va | args.s_hat_out_va) & 15ull) == 0ull)) {
        const uint32_t nv4 = H >> 3;
        const bool active = tid < nv4;
        uint32_t sub_h2[4] = {0u, 0u, 0u, 0u};
        if (active) {
            float acc[8];
            const uint4 sv = reinterpret_cast<G_CPTR(uint4)>(shared)[tid];
            const uint32_t sw[4] = { sv.x, sv.y, sv.z, sv.w };
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float a, b;
                hix2_unpack_h2_word(sw[j], a, b);
                acc[2 * j] = sg * a;
                acc[2 * j + 1] = sg * b;
            }
            G_CPTR(uint4) rt4 = reinterpret_cast<G_CPTR(uint4)>(routed);
            for (uint32_t k = 0u; k < K; ++k) {
                const float w = s_rw[k];
                const uint4 rv = rt4[static_cast<uint64_t>(k) * nv4 + tid];
                const uint32_t rwords[4] = { rv.x, rv.y, rv.z, rv.w };
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float a, b;
                    hix2_unpack_h2_word(rwords[j], a, b);
                    acc[2 * j] += w * a;
                    acc[2 * j + 1] += w * b;
                }
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                sub_h2[j] = hix2_pack_h2_bits(acc[2 * j], acc[2 * j + 1]);
            }
        }

        G_PTR(uint4) s_io_base4 = reinterpret_cast<G_PTR(uint4)>(
            reinterpret_cast<G_PTR(uint16_t)>(args.s_io_va) + static_cast<uint64_t>(t) * HC * H);
        if (args.next_norm_w_va == 0ull) {
            if (active) {
                float sub_f[8];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    hix2_unpack_h2_word(sub_h2[j], sub_f[2 * j], sub_f[2 * j + 1]);
                }
                #pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    if (c < HC) {
                        const float alpha = s_alpha[c];
                        const uint4 sc4 = s_io_base4[static_cast<uint64_t>(c) * nv4 + tid];
                        const uint32_t scw[4] = { sc4.x, sc4.y, sc4.z, sc4.w };
                        uint32_t vbw[4];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float c0, c1;
                            hix2_unpack_h2_word(scw[j], c0, c1);
                            vbw[j] = hix2_pack_h2_bits(c0 + alpha * sub_f[2 * j], c1 + alpha * sub_f[2 * j + 1]);
                        }
                        s_io_base4[static_cast<uint64_t>(c) * nv4 + tid] = make_uint4(vbw[0], vbw[1], vbw[2], vbw[3]);
                    }
                }
            }
            return;
        }

        uint32_t vbw[4][4];
        float sq[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        if (active) {
            float sub_f[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                hix2_unpack_h2_word(sub_h2[j], sub_f[2 * j], sub_f[2 * j + 1]);
            }
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                if (c < HC) {
                    const float alpha = s_alpha[c];
                    const uint4 sc4 = s_io_base4[static_cast<uint64_t>(c) * nv4 + tid];
                    const uint32_t scw[4] = { sc4.x, sc4.y, sc4.z, sc4.w };
                    float sq_c = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float c0, c1;
                        hix2_unpack_h2_word(scw[j], c0, c1);
                        const uint32_t pk = hix2_pack_h2_bits(c0 + alpha * sub_f[2 * j], c1 + alpha * sub_f[2 * j + 1]);
                        vbw[c][j] = pk;
                        float f0, f1;
                        hix2_unpack_h2_word(pk, f0, f1);
                        sq_c += f0 * f0 + f1 * f1;
                    }
                    s_io_base4[static_cast<uint64_t>(c) * nv4 + tid] = make_uint4(vbw[c][0], vbw[c][1], vbw[c][2], vbw[c][3]);
                    sq[c] = sq_c;
                }
            }
        }
        hix2_wave_sum4_f32(sq[0], sq[1], sq[2], sq[3]);
        const uint32_t wave = tid >> 5;
        const uint32_t lane = tid & 31u;
        if (lane == 0u) {
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                lds_sq[c][wave] = sq[c];
            }
        }
        __syncthreads();
        const float inv_H = 1.0f / static_cast<float>(H);
        float inv_rms[4];
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            float total_sq = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                total_sq += lds_sq[c][w];
            }
            inv_rms[c] = rsqrtf(total_sq * inv_H + args.eps);
        }
        if (active) {
            G_CPTR(uint4) nw4_base = reinterpret_cast<G_CPTR(uint4)>(args.next_norm_w_va);
            G_PTR(uint4) sh4_base = reinterpret_cast<G_PTR(uint4)>(
                reinterpret_cast<G_PTR(uint16_t)>(args.s_hat_out_va) + static_cast<uint64_t>(t) * HC * H);
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                if (c < HC) {
                    const uint4 nw4 = nw4_base[static_cast<uint64_t>(c) * nv4 + tid];
                    const uint32_t nww[4] = { nw4.x, nw4.y, nw4.z, nw4.w };
                    uint32_t ow[4];
                    const float ir = inv_rms[c];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float f0, f1, w0, w1;
                        hix2_unpack_h2_word(vbw[c][j], f0, f1);
                        hix2_unpack_h2_word(nww[j], w0, w1);
                        ow[j] = hix2_pack_h2_bits((f0 * ir) * (1.0f + w0), (f1 * ir) * (1.0f + w1));
                    }
                    sh4_base[static_cast<uint64_t>(c) * nv4 + tid] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
                }
            }
        }
        return;
    }

    if (H <= 4096u && (H & 7u) == 0u && K <= 16u && HC <= 4u &&
        ((args.routed_outs_va | args.shared_out_va | args.s_io_va) & 15ull) == 0ull &&
        (args.next_norm_w_va == 0ull || ((args.next_norm_w_va | args.s_hat_out_va) & 15ull) == 0ull)) {
        const uint32_t nv4 = H >> 3;
        G_CPTR(uint4) sh4 = reinterpret_cast<G_CPTR(uint4)>(shared);
        G_CPTR(uint4) rt4 = reinterpret_cast<G_CPTR(uint4)>(routed);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const uint32_t idx = tid + static_cast<uint32_t>(p) * 256u;
            if (idx < nv4) {
                float acc[8];
                const uint4 sv = sh4[idx];
                const uint32_t sw[4] = { sv.x, sv.y, sv.z, sv.w };
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float a, b;
                    hix2_unpack_h2_word(sw[j], a, b);
                    acc[2 * j] = sg * a;
                    acc[2 * j + 1] = sg * b;
                }
                for (uint32_t k = 0u; k < K; ++k) {
                    const float w = s_rw[k];
                    const uint4 rv = rt4[static_cast<uint64_t>(k) * nv4 + idx];
                    const uint32_t rwords[4] = { rv.x, rv.y, rv.z, rv.w };
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float a, b;
                        hix2_unpack_h2_word(rwords[j], a, b);
                        acc[2 * j] += w * a;
                        acc[2 * j + 1] += w * b;
                    }
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    lds_sub[idx][j] = hix2_pack_h2_bits(acc[2 * j], acc[2 * j + 1]);
                }
            }
        }

        G_PTR(uint4) s_io_base4 = reinterpret_cast<G_PTR(uint4)>(
            reinterpret_cast<G_PTR(uint16_t)>(args.s_io_va) + static_cast<uint64_t>(t) * HC * H);
        const bool has_norm = (args.next_norm_w_va != 0ull);
        float sq[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint32_t c = 0u; c < HC; ++c) {
            const float alpha = s_alpha[c];
            float sq_c = 0.0f;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint32_t idx = tid + static_cast<uint32_t>(p) * 256u;
                if (idx < nv4) {
                    const uint4 sc4 = s_io_base4[static_cast<uint64_t>(c) * nv4 + idx];
                    const uint32_t scw[4] = { sc4.x, sc4.y, sc4.z, sc4.w };
                    uint32_t vbw[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float c0, c1, s0, s1;
                        hix2_unpack_h2_word(scw[j], c0, c1);
                        hix2_unpack_h2_word(lds_sub[idx][j], s0, s1);
                        const uint32_t pk = hix2_pack_h2_bits(c0 + alpha * s0, c1 + alpha * s1);
                        vbw[j] = pk;
                        if (has_norm) {
                            float f0, f1;
                            hix2_unpack_h2_word(pk, f0, f1);
                            sq_c += f0 * f0 + f1 * f1;
                        }
                    }
                    s_io_base4[static_cast<uint64_t>(c) * nv4 + idx] = make_uint4(vbw[0], vbw[1], vbw[2], vbw[3]);
                }
            }
            sq[c] = sq_c;
        }
        if (!has_norm) return;

        hix2_wave_sum4_f32(sq[0], sq[1], sq[2], sq[3]);
        const uint32_t wave = tid >> 5;
        const uint32_t lane = tid & 31u;
        if (lane == 0u) {
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                lds_sq[c][wave] = sq[c];
            }
        }
        __syncthreads();
        const float inv_H = 1.0f / static_cast<float>(H);
        G_CPTR(uint4) nw4_base = reinterpret_cast<G_CPTR(uint4)>(args.next_norm_w_va);
        G_PTR(uint4) sh4_base = reinterpret_cast<G_PTR(uint4)>(
            reinterpret_cast<G_PTR(uint16_t)>(args.s_hat_out_va) + static_cast<uint64_t>(t) * HC * H);
        for (uint32_t c = 0u; c < HC; ++c) {
            float total_sq = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                total_sq += lds_sq[c][w];
            }
            const float ir = rsqrtf(total_sq * inv_H + args.eps);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint32_t idx = tid + static_cast<uint32_t>(p) * 256u;
                if (idx < nv4) {
                    const uint4 vb4 = s_io_base4[static_cast<uint64_t>(c) * nv4 + idx];
                    const uint4 nw4 = nw4_base[static_cast<uint64_t>(c) * nv4 + idx];
                    const uint32_t vbw[4] = { vb4.x, vb4.y, vb4.z, vb4.w };
                    const uint32_t nww[4] = { nw4.x, nw4.y, nw4.z, nw4.w };
                    uint32_t ow[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float f0, f1, w0, w1;
                        hix2_unpack_h2_word(vbw[j], f0, f1);
                        hix2_unpack_h2_word(nww[j], w0, w1);
                        ow[j] = hix2_pack_h2_bits((f0 * ir) * (1.0f + w0), (f1 * ir) * (1.0f + w1));
                    }
                    sh4_base[static_cast<uint64_t>(c) * nv4 + idx] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
                }
            }
        }
        return;
    }

    for (uint32_t c = 0u; c < HC; ++c) {
        const float inj_v = hix2_h_bits2f(
            reinterpret_cast<G_CPTR(uint16_t)>(args.inj_logits_va)[static_cast<uint64_t>(t) * HC + c]) * args.inv_hc;
        const float alpha = 2.0f / (1.0f + hw_exp2_f32(-inj_v * kLog2E));
        const uint64_t stream_off = (static_cast<uint64_t>(t) * HC + c) * H;
        G_PTR(uint16_t) s_io = reinterpret_cast<G_PTR(uint16_t)>(args.s_io_va) + stream_off;
        G_CPTR(uint16_t) nw = (args.next_norm_w_va != 0ull)
            ? (reinterpret_cast<G_CPTR(uint16_t)>(args.next_norm_w_va) + static_cast<uint64_t>(c) * H)
            : nullptr;
        G_PTR(uint16_t) s_hat = (args.next_norm_w_va != 0ull)
            ? (reinterpret_cast<G_PTR(uint16_t)>(args.s_hat_out_va) + stream_off)
            : nullptr;
        float sq = 0.0f;
        for (uint32_t i = tid; i < H; i += 256u) {
            float acc = sg * hix2_h_bits2f(shared[i]);
            for (uint32_t k = 0u; k < K; ++k) {
                const float w = (K <= 16u) ? s_rw[k] : rw[k];
                acc += w * hix2_h_bits2f(routed[static_cast<uint64_t>(k) * H + i]);
            }
            const float sub_f16 = hix2_round_f16_f(acc);
            const uint16_t vb = hix2_f2h_bits(hix2_h_bits2f(s_io[i]) + alpha * sub_f16);
            s_io[i] = vb;
            if (nw != nullptr) {
                const float v = hix2_h_bits2f(vb);
                sq += v * v;
            }
        }
        if (nw != nullptr) {
            const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + args.eps);
            for (uint32_t i = tid; i < H; i += 256u) {
                const float v = hix2_h_bits2f(s_io[i]);
                s_hat[i] = hix2_f2h_bits((v * inv_rms) * (1.0f + hix2_h_bits2f(nw[i])));
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_embed_int8_f16(Hix2Qwen4EmbedInt8Args args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t i = static_cast<uint32_t>(blockIdx.y) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (t >= args.m_tokens || i >= args.hidden_size) return;

    const uint32_t tok = reinterpret_cast<G_CPTR(uint32_t)>(args.tok_ids_va)[t];
    if (tok >= args.vocab_size) return;
    const int8_t q = reinterpret_cast<G_CPTR(int8_t)>(args.row_i8_va)[static_cast<uint64_t>(tok) * args.hidden_size + i];
    const float sc = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.row_scale_va)[tok]);
    reinterpret_cast<G_PTR(uint16_t)>(args.out_f16_va)[static_cast<uint64_t>(t) * args.hidden_size + i] =
        hix2_f2h_bits(static_cast<float>(q) * sc);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_moe_sort_hist(Hix2Qwen4MoeSortParArgs args) {
    const uint32_t pairs = args.m_tokens * args.top_k;
    const uint32_t emod_g = args.expert_mod;
    const uint32_t ep_w = (args.pad >> 8) & 0xFFu;
    const uint32_t ep_r = (args.pad >> 16) & 0xFFu;
    const bool is_ep = (ep_w > 1u);
    const uint32_t emod = is_ep ? (emod_g / ep_w) : emod_g;
    const uint32_t G = args.num_ctas_sort;
    const uint32_t b = static_cast<uint32_t>(blockIdx.x);
    if (emod_g == 0u || emod == 0u || emod > 512u || G == 0u || b >= G) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    __shared__ uint32_t s_hist[512];
    for (uint32_t e = tid; e < emod; e += 256u) {
        s_hist[e] = 0u;
    }
    __syncthreads();

    const uint32_t per_cta = (pairs + G - 1u) / G;
    const uint32_t p_lo = b * per_cta;
    const uint32_t p_hi = (p_lo + per_cta < pairs) ? (p_lo + per_cta) : pairs;

    G_CPTR(uint32_t) rids = reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va);
    for (uint32_t p = p_lo + tid; p < p_hi; p += 256u) {
        const uint32_t geid = rids[p] % emod_g;
        if (is_ep && ((geid % ep_w) != ep_r)) continue;
        const uint32_t eid = is_ep ? (geid / ep_w) : geid;
        atomicAdd(&s_hist[eid], 1u);
    }
    __syncthreads();

    G_PTR(uint32_t) ch = reinterpret_cast<G_PTR(uint32_t)>(args.cta_hist_va);
    const uint64_t row_off = static_cast<uint64_t>(b) * emod;
    for (uint32_t e = tid; e < emod; e += 256u) {
        ch[row_off + e] = s_hist[e];
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_moe_sort_scatter(Hix2Qwen4MoeSortParArgs args) {
    const uint32_t pairs = args.m_tokens * args.top_k;
    const uint32_t emod_g = args.expert_mod;
    const uint32_t ep_w = (args.pad >> 8) & 0xFFu;
    const uint32_t ep_r = (args.pad >> 16) & 0xFFu;
    const bool is_ep = (ep_w > 1u);
    const uint32_t emod = is_ep ? (emod_g / ep_w) : emod_g;
    const uint32_t G = args.num_ctas_sort;
    const uint32_t b = static_cast<uint32_t>(blockIdx.x);
    if (emod_g == 0u || emod == 0u || emod > 512u || G == 0u || b >= G) return;

    const uint32_t bm = (args.tile_bm != 0u) ? args.tile_bm : 32u;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ uint32_t s_off[512];
    __shared__ uint32_t w_buf[8 * 512];
    __shared__ uint32_t s_wave_e[8];
    __shared__ uint32_t s_wave_t[8];
    __shared__ uint32_t s_run_e;
    __shared__ uint32_t s_run_t;
    if (tid == 0u) {
        s_run_e = 0u;
        s_run_t = 0u;
    }

    G_CPTR(uint32_t) ch = reinterpret_cast<G_CPTR(uint32_t)>(args.cta_hist_va);
    G_PTR(Hix2MoeCtaInfo) cta_info = reinterpret_cast<G_PTR(Hix2MoeCtaInfo)>(args.cta_info_va);
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t base_e = pass * 256u;
        if (base_e < emod) {
            const uint32_t e = base_e + tid;
            uint32_t pref = 0u;
            uint32_t ve0 = 0u;
            if (e < emod) {
                for (uint32_t j = 0u; j < G; ++j) {
                    const uint32_t c = ch[static_cast<uint64_t>(j) * emod + e];
                    if (j < b) pref += c;
                    ve0 += c;
                }
            }
            const uint32_t vt0 = (e < emod) ? hix2_moe_num_tiles(ve0, bm) : 0u;
            uint32_t ve = ve0;
            uint32_t vt = vt0;
            hix2_moe_wave_scan2(lane, ve, vt);
            if (lane == 31u) {
                s_wave_e[wave] = ve;
                s_wave_t[wave] = vt;
            }
            __syncthreads();
            uint32_t w_off_e = s_run_e;
            uint32_t w_off_t = s_run_t;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                if (w < wave) {
                    w_off_e += s_wave_e[w];
                    w_off_t += s_wave_t[w];
                }
            }
            const uint32_t excl_e = w_off_e + ve - ve0;
            const uint32_t excl_t = w_off_t + vt - vt0;
            if (e < emod) {
                s_off[e] = excl_e + pref;
                if (b == 0u) {
                    for (uint32_t t = 0u; t < vt0; ++t) {
                        const uint32_t rem = ve0 - t * bm;
                        cta_info[excl_t + t].eid = static_cast<int32_t>(e);
                        cta_info[excl_t + t].start = static_cast<int32_t>(excl_e + t * bm);
                        cta_info[excl_t + t].count = static_cast<int32_t>((rem < bm) ? rem : bm);
                        cta_info[excl_t + t].pad = 0;
                    }
                }
            }
            __syncthreads();
            if (tid == 0u) {
                uint32_t pe = 0u;
                uint32_t pt = 0u;
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) {
                    pe += s_wave_e[w];
                    pt += s_wave_t[w];
                }
                s_run_e += pe;
                s_run_t += pt;
            }
            __syncthreads();
        }
    }
    if (b == 0u && tid == 0u) {
        *reinterpret_cast<G_PTR(uint32_t)>(args.num_ctas_va) = s_run_t;
        reinterpret_cast<G_PTR(uint32_t)>(args.num_ctas_va)[1] = s_run_e;
    }

    const uint32_t per_cta = (pairs + G - 1u) / G;
    const uint32_t p_lo = b * per_cta;
    const uint32_t p_hi = (p_lo + per_cta < pairs) ? (p_lo + per_cta) : pairs;
    G_CPTR(uint32_t) rids = reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va);
    G_PTR(int32_t) sorted_ids = reinterpret_cast<G_PTR(int32_t)>(args.sorted_ids_va);

    const uint32_t total_wb = 8u * emod;
    for (uint32_t batch = p_lo; batch < p_hi; batch += 256u) {
        for (uint32_t i = tid; i < total_wb; i += 256u) {
            w_buf[i] = 0u;
        }
        __syncthreads();

        const uint32_t p_chunk = batch + wave * 32u;
        const uint32_t p = p_chunk + lane;
        uint32_t eid = emod;
        if (p < p_hi) {
            const uint32_t geid = rids[p] % emod_g;
            if (!is_ep || ((geid % ep_w) == ep_r)) {
                eid = is_ep ? (geid / ep_w) : geid;
            }
        }
        const uint32_t key = hix2_moe_bitonic_sort32((eid << 5) | lane, lane);
        uint32_t my_eid, run_start, rank_in_run, run_len;
        bool is_head, is_tail;
        hix2_moe_run_info(key, lane, my_eid, run_start, rank_in_run, run_len, is_head, is_tail);

        if (is_tail && my_eid < emod) {
            w_buf[wave * emod + my_eid] = run_len;
        }
        __syncthreads();

        for (uint32_t e = tid; e < emod; e += 256u) {
            uint32_t cur = s_off[e];
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                const uint32_t idx = w * emod + e;
                const uint32_t c = w_buf[idx];
                w_buf[idx] = cur;
                cur += c;
            }
            s_off[e] = cur;
        }
        __syncthreads();

        if (my_eid < emod) {
            const uint32_t base_w = w_buf[wave * emod + my_eid];
            sorted_ids[base_w + rank_in_run] = static_cast<int32_t>(p_chunk + (key & 31u));
        }
        if (batch + 256u < p_hi) __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_moe_sort_tiles_1cta(Hix2MoeSortTilesArgs args) {
    hix2_moe_sort_tiles_1cta_impl(args);
    if (threadIdx.x == 0u && args.num_ctas_va != 0ull) {
        reinterpret_cast<G_PTR(uint32_t)>(args.num_ctas_va)[1] = args.m_tokens * args.top_k;
    }
}

extern "C" __global__ __launch_bounds__(64)
void hix2_qwen4_moe_group_small_m(Hix2Qwen4MoeGroupSmallMArgs args) {
    __shared__ Hix2MoeUniqueGroup s_groups[128];
    __shared__ uint32_t s_n_uniq;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    if (blockIdx.x != 0u) return;

    if (tid == 0u) {
        const uint32_t pairs = (args.pairs <= 128u) ? args.pairs : 128u;
        const uint32_t top_k = args.top_k;
        const uint32_t emod = args.expert_mod;
        const uint32_t mode = args.pad & 0xFFu;
        const uint32_t ep_w = (args.pad >> 8) & 0xFFu;
        const uint32_t ep_r = (args.pad >> 16) & 0xFFu;
        const bool is_ep = (ep_w > 1u);
        const uint32_t max_cnt = (mode == 1u) ? 4u : ((mode == 2u) ? 6u : 8u);
        G_CPTR(uint32_t) rids = reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va);
        uint32_t n_uniq = 0u;
        for (uint32_t p = 0u; p < pairs; ++p) {
            const uint32_t geid = rids[p] % emod;
            if (is_ep && ((geid % ep_w) != ep_r)) continue;
            const uint32_t eid = is_ep ? (geid / ep_w) : geid;
            const uint8_t xr = static_cast<uint8_t>((top_k > 1u) ? (p / top_k) : p);
            const uint8_t op = static_cast<uint8_t>(p);
            uint32_t found = n_uniq;
            for (uint32_t g = 0u; g < n_uniq; ++g) {
                if (s_groups[g].eid == eid && s_groups[g].count < max_cnt) {
                    found = g;
                    break;
                }
            }
            if (found == n_uniq) {
                s_groups[n_uniq].eid = eid;
                s_groups[n_uniq].count = 1u;
                s_groups[n_uniq].xrow[0] = xr;
                s_groups[n_uniq].out_pid[0] = op;
                for (uint32_t z = 1u; z < 8u; ++z) {
                    s_groups[n_uniq].xrow[z] = 0u;
                    s_groups[n_uniq].out_pid[z] = 0u;
                }
                n_uniq += 1u;
            } else {
                const uint32_t c = s_groups[found].count;
                s_groups[found].xrow[c] = xr;
                s_groups[found].out_pid[c] = op;
                s_groups[found].count = c + 1u;
            }
        }
        s_n_uniq = n_uniq;
        *reinterpret_cast<G_PTR(uint32_t)>(args.num_uniq_va) = n_uniq;
    }
    __syncthreads();
    const uint32_t nu = s_n_uniq;
    for (uint32_t g = tid; g < nu; g += 64u) {
        reinterpret_cast<G_PTR(Hix2MoeUniqueGroup)>(args.groups_va)[g] = s_groups[g];
    }
}

__device__ __forceinline__ void qwen4_moe_swiglu_fwht_tile_regs(
    uint64_t gu_va,
    G_CPTR(float) w13_rs,
    G_CPTR(uint16_t) ics,
    uint32_t pid,
    uint32_t t,
    uint32_t tiles,
    uint32_t wave,
    uint32_t lane,
    uint32_t k_cols,
    uint32_t rot_in,
    uint32_t rot_out,
    uint32_t row_off_gate,
    uint32_t row_off_up,
    uint32_t col_off,
    uint32_t row_seed,
    uint32_t col_seed,
    float* lds_fwht_flat,
    float (&a)[4]) {
    if (t < tiles) {
        const uint32_t base_c = t * 128u + lane * 4u;
        G_CPTR(uint16_t) gp = reinterpret_cast<G_CPTR(uint16_t)>(gu_va) + static_cast<uint64_t>(pid) * (2u * k_cols);
        G_CPTR(uint16_t) up = gp + k_cols;
        const uint2 gv = *reinterpret_cast<G_CPTR(uint2)>(gp + base_c);
        const uint2 uv = *reinterpret_cast<G_CPTR(uint2)>(up + base_c);
        float g[4], u[4];
        hix2_unpack_h2_word(gv.x, g[0], g[1]);
        hix2_unpack_h2_word(gv.y, g[2], g[3]);
        hix2_unpack_h2_word(uv.x, u[0], u[1]);
        hix2_unpack_h2_word(uv.y, u[2], u[3]);

        if (rot_out > 1u) {
            hix2_fwht128_wave32_regs(g, lane);
            hix2_fwht128_wave32_regs(u, lane);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t c = base_c + static_cast<uint32_t>(i);
                float gs = g[i] * hix2_rademacher_sign(row_seed, row_off_gate + c);
                float us = u[i] * hix2_rademacher_sign(row_seed, row_off_up + c);
                if (w13_rs != nullptr) {
                    gs *= w13_rs[c];
                    us *= w13_rs[k_cols + c];
                }
                g[i] = hix2_round_f16_f(gs);
                u[i] = hix2_round_f16_f(us);
            }
        } else if (w13_rs != nullptr) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t c = base_c + static_cast<uint32_t>(i);
                g[i] = hix2_round_f16_f(g[i] * w13_rs[c]);
                u[i] = hix2_round_f16_f(u[i] * w13_rs[k_cols + c]);
            }
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t c = base_c + static_cast<uint32_t>(i);
            const float sig = 1.0f / (1.0f + expf(-g[i]));
            float prod = (g[i] * sig) * u[i];
            asm volatile("" : "+v"(prod));
            float v = hix2_round_f16_f(prod);
            if (ics != nullptr) v *= hix2_h_bits2f(ics[c]);
            a[i] = v * hix2_rademacher_sign(col_seed, col_off + c);
        }
    } else {
        a[0] = 0.0f;
        a[1] = 0.0f;
        a[2] = 0.0f;
        a[3] = 0.0f;
    }

    if (lds_fwht_flat == nullptr) {
        if (t < tiles) hix2_fwht128_wave32_regs(a, lane);
    } else {
        hix2_fwht_rot_in_256_512(a, wave, lane, rot_in, lds_fwht_flat);
    }
}

__device__ __forceinline__ void qwen4_moe_resolve_expert_v5_v6(
    uint64_t w13_descs_va,
    uint64_t w2_descs_va,
    uint64_t router_ids_va,
    uint32_t pid,
    uint32_t expert_mod,
    uint32_t ep_w,
    bool w2_is_v5,
    uint32_t& col_off,
    uint32_t& rot_in,
    uint32_t& row_seed,
    uint32_t& col_seed,
    G_CPTR(float)& w13_rs,
    G_CPTR(uint16_t)& ics) {
    const uint32_t geid = hix2_readfirst_u32(reinterpret_cast<G_CPTR(uint32_t)>(router_ids_va)[pid]) % expert_mod;
    const uint32_t eid = (ep_w > 1u) ? (geid / ep_w) : geid;
    if (w13_descs_va != 0ull) {
        const Hix2Hi2V6Desc& d13 = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(w13_descs_va)[eid];
        row_seed = d13.row_seed;
        if ((d13.flags & HIX2_HI2V6_FLAG_APPLY_RS) == 0u && d13.row_scale_va != 0ull) {
            w13_rs = reinterpret_cast<G_CPTR(float)>(d13.row_scale_va);
        }
    }
    if (w2_descs_va != 0ull) {
        if (w2_is_v5) {
            const Hix2Hi2V5Desc& d2 = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(w2_descs_va)[eid];
            ics = reinterpret_cast<G_CPTR(uint16_t)>(d2.inv_col_scale_va);
            col_off = d2.col_off;
            rot_in = static_cast<uint32_t>(d2.rot_in);
        } else {
            const Hix2Hi2V6Desc& d2 = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(w2_descs_va)[eid];
            col_off = d2.col_off;
            col_seed = d2.col_seed;
            rot_in = static_cast<uint32_t>(d2.rot_in);
        }
    }
}

__device__ __forceinline__ void qwen4_moe_swiglu_fwht_multirow(
    uint64_t gu_va,
    uint64_t w13_descs_va,
    uint64_t w2_descs_va,
    uint64_t router_ids_va,
    uint64_t out_i8_va,
    uint64_t out_sc_va,
    uint32_t pairs,
    uint32_t expert_mod,
    uint32_t k_cols,
    uint32_t row_off_gate,
    uint32_t row_off_up,
    uint32_t col_off_arg,
    uint32_t rot_out,
    uint32_t row_seed_arg,
    uint32_t col_seed_arg,
    bool w2_is_v5,
    uint32_t ep_w,
    uint32_t ep_r,
    float* s_am) {
    const uint32_t tiles = k_cols >> 7;
    if (tiles == 0u || tiles > 4u) return;
    const uint32_t rows_per_cta = (tiles == 4u) ? 2u : ((tiles == 2u) ? 4u : ((tiles == 1u) ? 8u : 2u));
    const uint32_t row_base = static_cast<uint32_t>(blockIdx.x) * rows_per_cta;
    if (row_base >= pairs) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    uint32_t local_row, t;
    if (tiles == 4u) {
        local_row = wave >> 2;
        t = wave & 3u;
    } else if (tiles == 2u) {
        local_row = wave >> 1;
        t = wave & 1u;
    } else if (tiles == 1u) {
        local_row = wave;
        t = 0u;
    } else {
        local_row = wave / 3u;
        t = wave - local_row * 3u;
    }
    const uint32_t pid = row_base + local_row;
    const bool in_bounds = (local_row < rows_per_cta) && (pid < pairs);
    bool active = in_bounds;
    if (in_bounds && ep_w > 1u) {
        const uint32_t geid = hix2_readfirst_u32(reinterpret_cast<G_CPTR(uint32_t)>(router_ids_va)[pid]) % expert_mod;
        active = ((geid % ep_w) == ep_r);
    }

    float a[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (active) {
        G_CPTR(float) w13_rs = nullptr;
        G_CPTR(uint16_t) ics = nullptr;
        uint32_t col_off = col_off_arg;
        uint32_t rot_in = 128u;
        uint32_t row_seed = row_seed_arg;
        uint32_t col_seed = col_seed_arg;
        qwen4_moe_resolve_expert_v5_v6(
            w13_descs_va, w2_descs_va, router_ids_va, pid, expert_mod, ep_w, w2_is_v5,
            col_off, rot_in, row_seed, col_seed, w13_rs, ics);
        qwen4_moe_swiglu_fwht_tile_regs(
            gu_va, w13_rs, ics, pid, t, tiles, wave, lane, k_cols,
            128u, rot_out, row_off_gate, row_off_up, col_off, row_seed, col_seed, nullptr, a);
    }

    float am = 0.0f;
    if (active) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            am = fmaxf(am, fabsf(a[i]));
        }
    }
    am = hix2_wave_max_f32(am);
    float tok_am = am;
    if (tiles > 1u) {
        if (lane == 0u) s_am[wave] = am;
        __syncthreads();
        if (active) {
            const uint32_t base_w = local_row * tiles;
            tok_am = s_am[base_w];
            for (uint32_t j = 1u; j < tiles; ++j) {
                tok_am = fmaxf(tok_am, s_am[base_w + j]);
            }
        }
    }

    if (active) {
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
        const uint32_t base_c = t * 128u + lane * 4u;
        G_PTR(int8_t) row_out = reinterpret_cast<G_PTR(int8_t)>(out_i8_va) + static_cast<uint64_t>(pid) * k_cols;
        *reinterpret_cast<G_PTR(uint32_t)>(row_out + base_c) =
            hix2_pack_i8x4_from_f(a[0], a[1], a[2], a[3], inv);
        if (t == 0u && lane == 0u) {
            reinterpret_cast<G_PTR(float)>(out_sc_va)[pid] = tok_am * (1.0f / 127.0f);
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_moe_unrot_swiglu_fwht_i8(Hix2Qwen4MoeSwigluFwhtArgs args) {
    __shared__ float s_am[8];
    const uint32_t col_seed = (args.pad != 0u) ? args.pad : HIX2_SEED_COL;
    qwen4_moe_swiglu_fwht_multirow(
        args.gu_va, 0ull, args.experts_desc_va, args.router_ids_va,
        args.out_i8_va, args.out_sc_va, args.pairs, args.expert_mod,
        args.k_cols, args.row_off_gate, args.row_off_up, args.col_off,
        args.rot_out, HIX2_SEED_ROW, col_seed, true, 1u, 0u, s_am);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_moe_unrot_swiglu_fwht_v6_i8(Hix2Qwen4MoeSwigluFwhtV6Args args) {
    __shared__ union {
        float fwht[8][128];
        float tile[8][5][4][32];
    } s_buf;
    __shared__ float s_am[8];
    const uint32_t tiles = args.k_cols >> 7;
    const uint32_t eff_rot_in = (args.rot_in != 0u) ? args.rot_in : 128u;
    const bool w2_is_v5 = (args.flags & 1u) != 0u;
    const uint32_t ep_w = (args.flags >> 8) & 0xFFu;
    const uint32_t ep_r = (args.flags >> 16) & 0xFFu;
    if (tiles == 0u) return;

    if (args.sorted_ids_va != 0ull && args.num_ctas_va != 0ull &&
        eff_rot_in == 128u && tiles <= 5u &&
        (args.rot_out <= 1u || args.rot_out == 128u)) {
        const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
        const uint32_t wave = tid >> 5;
        const uint32_t lane = tid & 31u;
        const uint32_t local_pairs = reinterpret_cast<G_CPTR(uint32_t)>(args.num_ctas_va)[1];
        G_CPTR(int32_t) sorted_ids = reinterpret_cast<G_CPTR(int32_t)>(args.sorted_ids_va);
        const uint32_t gstride = static_cast<uint32_t>(gridDim.x) * 8u;
        for (uint32_t idx = static_cast<uint32_t>(blockIdx.x) * 8u + wave; idx < local_pairs; idx += gstride) {
            const uint32_t pid = static_cast<uint32_t>(sorted_ids[idx]);
            if (pid >= args.pairs) continue;
            G_CPTR(float) w13_rs = nullptr;
            G_CPTR(uint16_t) ics = nullptr;
            uint32_t col_off = args.col_off;
            uint32_t rot_in = eff_rot_in;
            uint32_t row_seed = args.row_seed;
            uint32_t col_seed = args.col_seed;
            qwen4_moe_resolve_expert_v5_v6(
                args.w13_descs_va, args.w2_descs_va, args.router_ids_va, pid,
                args.expert_mod, ep_w, w2_is_v5,
                col_off, rot_in, row_seed, col_seed, w13_rs, ics);

            float am = 0.0f;
            #pragma nounroll
            for (uint32_t t = 0u; t < tiles; ++t) {
                float tmp[4];
                qwen4_moe_swiglu_fwht_tile_regs(
                    args.gu_va, w13_rs, ics, pid, t, tiles, wave, lane, args.k_cols,
                    rot_in, args.rot_out, args.row_off_gate, args.row_off_up,
                    col_off, row_seed, col_seed, nullptr, tmp);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s_buf.tile[wave][t][i][lane] = tmp[i];
                    am = fmaxf(am, fabsf(tmp[i]));
                }
            }
            am = hix2_wave_max_f32(am);
            const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
            G_PTR(int8_t) row_out = reinterpret_cast<G_PTR(int8_t)>(args.out_i8_va) + static_cast<uint64_t>(pid) * args.k_cols;
            #pragma nounroll
            for (uint32_t t = 0u; t < tiles; ++t) {
                const uint32_t base_c = t * 128u + lane * 4u;
                *reinterpret_cast<G_PTR(uint32_t)>(row_out + base_c) =
                    hix2_pack_i8x4_from_f(
                        s_buf.tile[wave][t][0][lane],
                        s_buf.tile[wave][t][1][lane],
                        s_buf.tile[wave][t][2][lane],
                        s_buf.tile[wave][t][3][lane],
                        inv);
            }
            if (lane == 0u) {
                reinterpret_cast<G_PTR(float)>(args.out_sc_va)[pid] = am * (1.0f / 127.0f);
            }
        }
        return;
    }

    if (tiles <= 4u && eff_rot_in == 128u) {
        qwen4_moe_swiglu_fwht_multirow(
            args.gu_va, args.w13_descs_va, args.w2_descs_va, args.router_ids_va,
            args.out_i8_va, args.out_sc_va, args.pairs, args.expert_mod,
            args.k_cols, args.row_off_gate, args.row_off_up, args.col_off,
            args.rot_out, args.row_seed, args.col_seed, w2_is_v5, ep_w, ep_r, s_am);
        return;
    }

    const uint32_t pid = static_cast<uint32_t>(blockIdx.x);
    if (pid >= args.pairs) return;
    if (ep_w > 1u) {
        const uint32_t geid = hix2_readfirst_u32(reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va)[pid]) % args.expert_mod;
        if ((geid % ep_w) != ep_r) return;
    }

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    G_CPTR(float) w13_rs = nullptr;
    G_CPTR(uint16_t) ics = nullptr;
    uint32_t col_off = args.col_off;
    uint32_t rot_in = eff_rot_in;
    uint32_t row_seed = args.row_seed;
    uint32_t col_seed = args.col_seed;
    qwen4_moe_resolve_expert_v5_v6(
        args.w13_descs_va, args.w2_descs_va, args.router_ids_va, pid, args.expert_mod, ep_w, w2_is_v5,
        col_off, rot_in, row_seed, col_seed, w13_rs, ics);

    G_PTR(int8_t) row_out = reinterpret_cast<G_PTR(int8_t)>(args.out_i8_va) + static_cast<uint64_t>(pid) * args.k_cols;
    G_PTR(float) sc_out = reinterpret_cast<G_PTR(float)>(args.out_sc_va);

    float am = 0.0f;
    if (tiles <= 32u) {
        float regs[4][4];
        #pragma unroll
        for (uint32_t slot = 0u; slot < 4u; ++slot) {
            if (slot * 8u < tiles) {
                const uint32_t t = slot * 8u + wave;
                qwen4_moe_swiglu_fwht_tile_regs(
                    args.gu_va, w13_rs, ics, pid, t, tiles, wave, lane, args.k_cols,
                    rot_in, args.rot_out, args.row_off_gate, args.row_off_up,
                    col_off, row_seed, col_seed, &s_buf.fwht[0][0], regs[slot]);
                if (t < tiles) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        am = fmaxf(am, fabsf(regs[slot][i]));
                    }
                }
            }
        }
        am = hix2_wave_max_f32(am);
        if (lane == 0u) s_am[wave] = am;
        __syncthreads();

        float tok_am = s_am[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) tok_am = fmaxf(tok_am, s_am[i]);
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;

        #pragma unroll
        for (uint32_t slot = 0u; slot < 4u; ++slot) {
            if (slot * 8u < tiles) {
                const uint32_t t = slot * 8u + wave;
                if (t < tiles) {
                    const uint32_t base_c = t * 128u + lane * 4u;
                    *reinterpret_cast<G_PTR(uint32_t)>(row_out + base_c) =
                        hix2_pack_i8x4_from_f(regs[slot][0], regs[slot][1], regs[slot][2], regs[slot][3], inv);
                }
            }
        }
        if (tid == 0u) sc_out[pid] = tok_am * (1.0f / 127.0f);
    } else {
        for (uint32_t t_base = 0u; t_base < tiles; t_base += 8u) {
            const uint32_t t = t_base + wave;
            float tmp[4];
            qwen4_moe_swiglu_fwht_tile_regs(
                args.gu_va, w13_rs, ics, pid, t, tiles, wave, lane, args.k_cols,
                rot_in, args.rot_out, args.row_off_gate, args.row_off_up,
                col_off, row_seed, col_seed, &s_buf.fwht[0][0], tmp);
            if (t < tiles) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    am = fmaxf(am, fabsf(tmp[i]));
                }
            }
        }
        am = hix2_wave_max_f32(am);
        if (lane == 0u) s_am[wave] = am;
        __syncthreads();

        float tok_am = s_am[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) tok_am = fmaxf(tok_am, s_am[i]);
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;

        for (uint32_t t_base = 0u; t_base < tiles; t_base += 8u) {
            const uint32_t t = t_base + wave;
            float tmp[4];
            qwen4_moe_swiglu_fwht_tile_regs(
                args.gu_va, w13_rs, ics, pid, t, tiles, wave, lane, args.k_cols,
                rot_in, args.rot_out, args.row_off_gate, args.row_off_up,
                col_off, row_seed, col_seed, &s_buf.fwht[0][0], tmp);
            if (t < tiles) {
                const uint32_t base_c = t * 128u + lane * 4u;
                *reinterpret_cast<G_PTR(uint32_t)>(row_out + base_c) =
                    hix2_pack_i8x4_from_f(tmp[0], tmp[1], tmp[2], tmp[3], inv);
            }
        }
        if (tid == 0u) sc_out[pid] = tok_am * (1.0f / 127.0f);
    }
}
