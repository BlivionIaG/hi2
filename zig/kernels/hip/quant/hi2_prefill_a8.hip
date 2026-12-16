#include "hix2_abi.h"
#include "hix2_fwht.h"
#include "hix2_moe_sort.h"
#include "hix2_wmma.h"

static constexpr int kWave = 32;
static constexpr int kPrefillA8BM = 32;
static constexpr int kPrefillA8BN = 512;
static constexpr int kPrefillA8BK = 128;
static constexpr int kPrefillA8NT = 128;

#define as_v2h hix2_as_v2h
#define f2h_bits hix2_f2h_bits
#define h_bits2f hix2_h_bits2f
#define round_f16_f hix2_round_f16_f
#define shfl_xor_f32 hix2_shfl_xor_f32
#define shfl_xor_u32 hix2_shfl_xor_u32
#define wave_sum hix2_wave_sum_f32
#define wave_max hix2_wave_max_f32
#define v_perm_u32 hix2_v_perm_u32
#define fwht128_wave32_regs hix2_fwht128_wave32_regs

__device__ __forceinline__ float rademacher_sign(uint32_t col_idx) {
    return hix2_rademacher_sign(HIX2_SEED_COL, col_idx);
}

#define pack_i8x4_from_f hix2_pack_i8x4_from_f
__device__ __forceinline__ void hix2_router_topk_select_row(
    float* s_sc,
    G_CPTR(float) bias,
    G_PTR(uint32_t) out_ids,
    G_PTR(float) out_wts,
    uint32_t ne,
    uint32_t tk,
    uint32_t lane,
    float route_scale) {
    uint32_t used_mask = 0u;
    float sum_w = 0.0f;
    const uint32_t n_chunks = (ne + 31u) >> 5;
    for (uint32_t k = 0u; k < tk; ++k) {
        float bv = -1.0e30f;
        uint32_t be = 0xFFFFFFFFu;
        for (uint32_t j = 0u; j < n_chunks; ++j) {
            const uint32_t e = j * 32u + lane;
            if (e < ne && ((used_mask >> j) & 1u) == 0u) {
                const float sb = s_sc[e] + bias[e];
                if (sb > bv || (sb == bv && e < be)) {
                    bv = sb;
                    be = e;
                }
            }
        }
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
            const float ob = (mask == 16) ? shfl_xor_f32<16>(bv) : ((mask == 8) ? shfl_xor_f32<8>(bv) : ((mask == 4) ? shfl_xor_f32<4>(bv) : ((mask == 2) ? shfl_xor_f32<2>(bv) : shfl_xor_f32<1>(bv))));
            const uint32_t oe = (mask == 16) ? shfl_xor_u32<16>(be) : ((mask == 8) ? shfl_xor_u32<8>(be) : ((mask == 4) ? shfl_xor_u32<4>(be) : ((mask == 2) ? shfl_xor_u32<2>(be) : shfl_xor_u32<1>(be))));
            if (ob > bv || (ob == bv && oe < be)) {
                bv = ob;
                be = oe;
            }
        }
        if ((be & 31u) == lane && (be >> 5) < 16u) {
            used_mask |= (1u << (be >> 5));
        }
        if (lane == 0u) {
            out_ids[k] = be;
            const float csc = s_sc[be];
            out_wts[k] = csc;
            sum_w += csc;
        }
    }
    if (lane == 0u) {
        const float inv_s = route_scale / (sum_w + 1.0e-20f);
        for (uint32_t k = 0u; k < tk; ++k) out_wts[k] *= inv_s;
    }
}
// ---------------------------------------------------------------------------
// 1. Batched Router TopK-8 Prefill: grid=(m_tokens, 1, 1), block=(128, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128)
void hix2_moe_router_topk8_prefill(Hix2RouterPrefillArgs args) {
    const uint32_t tok = static_cast<uint32_t>(blockIdx.x);
    if (tok >= args.m_tokens) return;

    __shared__ __attribute__((aligned(16))) uint16_t sx[4096];
    __shared__ float s_sc[512];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t H = args.hidden_size;
    const uint32_t ne = args.num_experts;
    if (ne > 512u) return;

    G_CPTR(uint16_t) x_tok = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(tok) * H;
    if ((H & 7u) == 0u && (reinterpret_cast<uint64_t>(x_tok) & 15ull) == 0ull) {
        const uint32_t h8 = H >> 3;
        G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(x_tok);
        uint4* sx4 = reinterpret_cast<uint4*>(sx);
        for (uint32_t i = tid; i < h8; i += 128u) sx4[i] = x4[i];
    } else {
        for (uint32_t h = tid; h < H; h += 128u) sx[h] = x_tok[h];
    }
    __syncthreads();

    const bool can_w4 = ((H & 3u) == 0u) && ((args.w_router_va & 15ull) == 0ull);
    for (uint32_t e = wave; e < ne; e += 4u) {
        G_CPTR(float4) w_row = reinterpret_cast<G_CPTR(float4)>(
            reinterpret_cast<G_CPTR(float)>(args.w_router_va) + static_cast<uint64_t>(e) * H);
        float dot = 0.0f;
        if (can_w4) {
            const uint2* sx2 = reinterpret_cast<const uint2*>(sx);
            for (uint32_t h4 = lane; h4 < (H >> 2); h4 += kWave) {
                const float4 w4 = w_row[h4];
                const uint2 xv = sx2[h4];
                float x0, x1, x2, x3;
                hix2_unpack_h2_word(xv.x, x0, x1);
                hix2_unpack_h2_word(xv.y, x2, x3);
                dot += x0 * w4.x + x1 * w4.y + x2 * w4.z + x3 * w4.w;
            }
        } else {
            G_CPTR(float) wr = reinterpret_cast<G_CPTR(float)>(args.w_router_va) + static_cast<uint64_t>(e) * H;
            for (uint32_t h = lane; h < H; h += kWave) dot += h_bits2f(sx[h]) * wr[h];
        }
        dot = wave_sum(dot);
        if (lane == 0u) s_sc[e] = 1.0f / (1.0f + expf(-dot));
    }
    __syncthreads();

    if (wave == 0u) {
        G_CPTR(float) bias = reinterpret_cast<G_CPTR(float)>(args.bias_va);
        G_PTR(uint32_t) out_ids = reinterpret_cast<G_PTR(uint32_t)>(args.out_ids_va) + static_cast<uint64_t>(tok) * args.top_k;
        G_PTR(float) out_wts = reinterpret_cast<G_PTR(float)>(args.out_weights_va) + static_cast<uint64_t>(tok) * args.top_k;
        hix2_router_topk_select_row(s_sc, bias, out_ids, out_wts, ne, args.top_k, lane, args.route_scale);
    }
}

// 1a. Multi-CTA Tiled Router Logits (BN=8, BM=32/64, K_TILE=64, shuffle-free): grid=(ceil(E/8), ceil(M/BM), 1), block=(256)
template <int BM>
__device__ __forceinline__ void moe_router_logits_impl(Hix2RouterLogitsArgs args) {
    const uint32_t e0 = static_cast<uint32_t>(blockIdx.x) * 8u;
    const uint32_t m0 = static_cast<uint32_t>(blockIdx.y) * static_cast<uint32_t>(BM);
    const uint32_t M = args.m_tokens;
    const uint32_t H = args.hidden_size;
    const uint32_t E = args.num_experts;
    if (e0 >= E || m0 >= M) return;

    __shared__ __attribute__((aligned(16))) uint32_t s_x[BM][33];
    __shared__ __attribute__((aligned(16))) float2 s_w[8][33];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t m_cnt = ((M - m0) < static_cast<uint32_t>(BM)) ? (M - m0) : static_cast<uint32_t>(BM);
    const uint32_t e_cnt = ((E - e0) < 8u) ? (E - e0) : 8u;

    G_CPTR(uint16_t) x_base = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va);
    G_CPTR(float) w_base = reinterpret_cast<G_CPTR(float)>(args.w_router_va);

    const bool aligned_x = ((H & 7u) == 0u) && ((args.x_va & 15ull) == 0ull);
    const bool aligned_w = ((H & 1u) == 0u) && ((args.w_router_va & 7ull) == 0ull);

    constexpr int kMPerLane = BM / 32;
    float dot[kMPerLane];
    #pragma unroll
    for (int mp = 0; mp < kMPerLane; ++mp) dot[mp] = 0.0f;

    for (uint32_t k0 = 0u; k0 < H; k0 += 64u) {
        const uint32_t k_rem = ((H - k0) < 64u) ? (H - k0) : 64u;
        if (aligned_x && k_rem == 64u) {
            #pragma unroll
            for (int pass = 0; pass < kMPerLane; ++pass) {
                const uint32_t idx = tid + static_cast<uint32_t>(pass) * 256u;
                const uint32_t r = idx >> 3;
                const uint32_t kc = (idx & 7u) * 8u;
                uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                if (r < m_cnt) {
                    xv = *reinterpret_cast<G_CPTR(uint4)>(x_base + static_cast<uint64_t>(m0 + r) * H + k0 + kc);
                }
                uint32_t* dst = &s_x[r][kc >> 1];
                dst[0] = xv.x;
                dst[1] = xv.y;
                dst[2] = xv.z;
                dst[3] = xv.w;
            }
        } else {
            #pragma unroll
            for (int pass = 0; pass < kMPerLane; ++pass) {
                const uint32_t idx = tid + static_cast<uint32_t>(pass) * 256u;
                const uint32_t r = idx >> 3;
                const uint32_t kc = (idx & 7u) * 8u;
                uint16_t tmp[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t c = kc + static_cast<uint32_t>(i);
                    tmp[i] = (r < m_cnt && c < k_rem) ? x_base[static_cast<uint64_t>(m0 + r) * H + k0 + c] : 0u;
                }
                uint32_t* dst = &s_x[r][kc >> 1];
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    dst[w] = static_cast<uint32_t>(tmp[w * 2]) | (static_cast<uint32_t>(tmp[w * 2 + 1]) << 16);
                }
            }
        }

        if (aligned_w && k_rem == 64u) {
            float2 wv = make_float2(0.0f, 0.0f);
            if (wave < e_cnt) {
                wv = *reinterpret_cast<G_CPTR(float2)>(w_base + static_cast<uint64_t>(e0 + wave) * H + k0 + lane * 2u);
            }
            s_w[wave][lane] = wv;
        } else {
            const uint32_t kc = lane * 2u;
            float w0 = (wave < e_cnt && kc < k_rem) ? w_base[static_cast<uint64_t>(e0 + wave) * H + k0 + kc] : 0.0f;
            float w1 = (wave < e_cnt && kc + 1u < k_rem) ? w_base[static_cast<uint64_t>(e0 + wave) * H + k0 + kc + 1u] : 0.0f;
            s_w[wave][lane] = make_float2(w0, w1);
        }
        __syncthreads();

        if (wave < e_cnt) {
            const uint32_t k2_lim = (k_rem == 64u) ? 32u : ((k_rem + 1u) >> 1);
            if (k_rem == 64u) {
                #pragma unroll 2
                for (uint32_t k2 = 0u; k2 < 32u; ++k2) {
                    const float2 wv = s_w[wave][k2];
                    #pragma unroll
                    for (int mp = 0; mp < kMPerLane; ++mp) {
                        const uint32_t xv = s_x[static_cast<uint32_t>(mp) * 32u + lane][k2];
                        float x0, x1;
                        hix2_unpack_h2_word(xv, x0, x1);
                        dot[mp] += x0 * wv.x + x1 * wv.y;
                    }
                }
            } else {
                for (uint32_t k2 = 0u; k2 < k2_lim; ++k2) {
                    const float2 wv = s_w[wave][k2];
                    #pragma unroll
                    for (int mp = 0; mp < kMPerLane; ++mp) {
                        const uint32_t xv = s_x[static_cast<uint32_t>(mp) * 32u + lane][k2];
                        float x0, x1;
                        hix2_unpack_h2_word(xv, x0, x1);
                        dot[mp] += x0 * wv.x + x1 * wv.y;
                    }
                }
            }
        }
        if (k0 + 64u < H) __syncthreads();
    }

    if (wave < e_cnt) {
        G_PTR(float) out_sc = reinterpret_cast<G_PTR(float)>(args.out_scores_va);
        #pragma unroll
        for (int mp = 0; mp < kMPerLane; ++mp) {
            const uint32_t ml = static_cast<uint32_t>(mp) * 32u + lane;
            if (ml < m_cnt) {
                out_sc[static_cast<uint64_t>(m0 + ml) * E + (e0 + wave)] = 1.0f / (1.0f + expf(-dot[mp]));
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_moe_router_logits_prefill(Hix2RouterLogitsArgs args) {
    moe_router_logits_impl<32>(args);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_moe_router_logits_bm64_prefill(Hix2RouterLogitsArgs args) {
    moe_router_logits_impl<64>(args);
}

// 1b. Multi-Token Router TopK-8 Select (4 waves = 4 tokens/CTA): grid=(ceil(M/4), 1, 1), block=(128)
extern "C" __global__ __launch_bounds__(128)
void hix2_moe_router_select_prefill(Hix2RouterSelectArgs args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t tok = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const uint32_t ne = args.num_experts;
    const uint32_t tk = args.top_k;
    if (tok >= args.m_tokens || ne == 0u || ne > 512u) return;

    G_CPTR(float) scores = reinterpret_cast<G_CPTR(float)>(args.scores_va) + static_cast<uint64_t>(tok) * ne;
    G_CPTR(float) bias = reinterpret_cast<G_CPTR(float)>(args.bias_va);
    G_PTR(uint32_t) out_ids = reinterpret_cast<G_PTR(uint32_t)>(args.out_ids_va) + static_cast<uint64_t>(tok) * tk;
    G_PTR(float) out_wts = reinterpret_cast<G_PTR(float)>(args.out_weights_va) + static_cast<uint64_t>(tok) * tk;

    __shared__ float s_sc[4][512];
    const uint32_t n_chunks = (ne + 31u) >> 5;
    for (uint32_t j = 0u; j < n_chunks; ++j) {
        const uint32_t e = j * 32u + lane;
        if (e < ne) s_sc[wave][e] = scores[e];
    }

    hix2_router_topk_select_row(s_sc[wave], bias, out_ids, out_wts, ne, tk, lane, args.route_scale);
}

// ---------------------------------------------------------------------------
// 2. Deterministic Bitonic+Scan Sort + CTA Tile Schedule: grid=(1), block=(256)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_moe_sort_tiles_prefill(Hix2MoeSortTilesArgs args) {
    hix2_moe_sort_tiles_1cta_impl(args);
}

// ---------------------------------------------------------------------------
// 3. Fused (Optional Softcapped SwiGLU) + inv_col_scale + FWHT128 + INT8 Quant
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_moe_fwht_i8_prefill(Hix2MoeFwhtI8Args args) {
    const uint32_t pid = static_cast<uint32_t>(blockIdx.x);
    if (pid >= args.pairs) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t xrow = pid / args.x_src_div;
    const uint32_t eid = reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va)[pid] % args.expert_mod;
    G_CPTR(Hix2Hi2ExpertDesc) desc = &reinterpret_cast<G_CPTR(Hix2Hi2ExpertDesc)>(args.experts_desc_va)[eid];
    G_CPTR(uint16_t) ics = reinterpret_cast<G_CPTR(uint16_t)>(desc->inv_col_scale_va);
    const uint32_t k_pad = args.k_pad;
    const uint32_t k_len = args.k_len;
    const uint32_t tiles = k_pad >> 7;
    G_PTR(int8_t) row_out = reinterpret_cast<G_PTR(int8_t)>(args.out_i8_va) + static_cast<uint64_t>(pid) * k_pad;
    G_PTR(float) sc_out = reinterpret_cast<G_PTR(float)>(args.out_sc_va);

    auto load_tile = [&](uint32_t t, float (&a)[4]) {
        const uint32_t base_c = t * 128u + lane * 4u;
        if (args.use_swiglu == 0u) {
            G_CPTR(uint16_t) xp = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(xrow) * k_len;
            const uint2 xv = *reinterpret_cast<G_CPTR(uint2)>(xp + base_c);
            const uint16_t* xh = reinterpret_cast<const uint16_t*>(&xv);
            uint2 iv = make_uint2(0x3C003C00u, 0x3C003C00u);
            const bool vec_ics = (ics != nullptr) && ((base_c + 4u) <= k_len) && ((reinterpret_cast<uint64_t>(ics) & 7ull) == 0ull);
            if (vec_ics) iv = *reinterpret_cast<G_CPTR(uint2)>(ics + base_c);
            const uint16_t* ih = reinterpret_cast<const uint16_t*>(&iv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float v = (base_c + static_cast<uint32_t>(i) < k_len) ? h_bits2f(xh[i]) : 0.0f;
                if (ics != nullptr) {
                    v *= h_bits2f(vec_ics ? ih[i] : ics[base_c + static_cast<uint32_t>(i)]);
                }
                a[i] = v * rademacher_sign(base_c + static_cast<uint32_t>(i));
            }
        } else {
            G_CPTR(uint16_t) gp = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(xrow) * (2u * k_len);
            G_CPTR(uint16_t) up = gp + k_len;
            const uint32_t act_off = args.act_off;
            const uint32_t col_off = args.col_off;
            const bool fast_vec = (base_c >= act_off) && ((base_c + 4u) <= (act_off + k_len)) &&
                ((reinterpret_cast<uint64_t>(gp + (base_c - act_off)) & 7ull) == 0ull) &&
                ((reinterpret_cast<uint64_t>(up + (base_c - act_off)) & 7ull) == 0ull);
            if (fast_vec) {
                const uint32_t c_loc0 = base_c - act_off;
                const uint2 gv2 = *reinterpret_cast<G_CPTR(uint2)>(gp + c_loc0);
                const uint2 uv2 = *reinterpret_cast<G_CPTR(uint2)>(up + c_loc0);
                uint2 iv2 = make_uint2(0x3C003C00u, 0x3C003C00u);
                const bool vec_ics = (ics != nullptr) && ((reinterpret_cast<uint64_t>(ics + base_c) & 7ull) == 0ull);
                if (vec_ics) iv2 = *reinterpret_cast<G_CPTR(uint2)>(ics + base_c);
                const uint16_t* gh = reinterpret_cast<const uint16_t*>(&gv2);
                const uint16_t* uh = reinterpret_cast<const uint16_t*>(&uv2);
                const uint16_t* ih = reinterpret_cast<const uint16_t*>(&iv2);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float g = h_bits2f(gh[i]);
                    const float u = h_bits2f(uh[i]);
                    float v = round_f16_f((tanhf(g / args.gate_cap) * args.gate_cap) *
                                          (1.0f / (1.0f + expf(-g))) *
                                          (tanhf(u / args.up_cap) * args.up_cap));
                    if (ics != nullptr) v *= h_bits2f(vec_ics ? ih[i] : ics[base_c + static_cast<uint32_t>(i)]);
                    a[i] = v * rademacher_sign(col_off + base_c + static_cast<uint32_t>(i));
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t c_pad = base_c + static_cast<uint32_t>(i);
                    float v = 0.0f;
                    if (c_pad >= act_off && c_pad < act_off + k_len) {
                        const uint32_t c_loc = c_pad - act_off;
                        const float g = h_bits2f(gp[c_loc]);
                        const float u = h_bits2f(up[c_loc]);
                        v = round_f16_f((tanhf(g / args.gate_cap) * args.gate_cap) *
                                        (1.0f / (1.0f + expf(-g))) *
                                        (tanhf(u / args.up_cap) * args.up_cap));
                        if (ics != nullptr) v *= h_bits2f(ics[c_pad]);
                        v *= rademacher_sign(col_off + c_pad);
                    }
                    a[i] = v;
                }
            }
        }
        fwht128_wave32_regs(a, lane);
    };

    __shared__ float s_am[8];
    float am = 0.0f;
    if (tiles <= 32u) {
        float regs[4][4];
        #pragma unroll
        for (uint32_t slot = 0u; slot < 4u; ++slot) {
            const uint32_t t = wave + slot * 8u;
            if (t < tiles) {
                load_tile(t, regs[slot]);
                am = fmaxf(am, fmaxf(fmaxf(fabsf(regs[slot][0]), fabsf(regs[slot][1])),
                                     fmaxf(fabsf(regs[slot][2]), fabsf(regs[slot][3]))));
            }
        }
        am = wave_max(am);
        if (lane == 0u) s_am[wave] = am;
        __syncthreads();

        float tok_am = s_am[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) tok_am = fmaxf(tok_am, s_am[i]);
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;

        #pragma unroll
        for (uint32_t slot = 0u; slot < 4u; ++slot) {
            const uint32_t t = wave + slot * 8u;
            if (t < tiles) {
                const uint32_t base_c = t * 128u + lane * 4u;
                *reinterpret_cast<G_PTR(uint32_t)>(row_out + base_c) =
                    pack_i8x4_from_f(regs[slot][0], regs[slot][1], regs[slot][2], regs[slot][3], inv);
            }
        }
        if (tid == 0u) sc_out[pid] = tok_am * (1.0f / 127.0f);
    } else {
        for (uint32_t t = wave; t < tiles; t += 8u) {
            float tmp[4];
            load_tile(t, tmp);
            am = fmaxf(am, fmaxf(fmaxf(fabsf(tmp[0]), fabsf(tmp[1])),
                                 fmaxf(fabsf(tmp[2]), fabsf(tmp[3]))));
        }
        am = wave_max(am);
        if (lane == 0u) s_am[wave] = am;
        __syncthreads();

        float tok_am = s_am[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) tok_am = fmaxf(tok_am, s_am[i]);
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;

        for (uint32_t t = wave; t < tiles; t += 8u) {
            float tmp[4];
            load_tile(t, tmp);
            const uint32_t base_c = t * 128u + lane * 4u;
            *reinterpret_cast<G_PTR(uint32_t)>(row_out + base_c) =
                pack_i8x4_from_f(tmp[0], tmp[1], tmp[2], tmp[3], inv);
        }
        if (tid == 0u) sc_out[pid] = tok_am * (1.0f / 127.0f);
    }
}

// ---------------------------------------------------------------------------
// 4. HI2 A8 Single-Copy Prefill GEMM: BM=16/32, BN=512, BK=128, NT=128 (sdot4)
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t unpack_i3_v4_quad(
    uint32_t m8, uint32_t s4, uint32_t cb_pos, uint32_t cb_neg, const uint32_t* lds_m8) {
    const uint32_t sel = lds_m8[m8 & 0xFFu] | (((s4 & 0xFu) * 0x00810204u) & 0x04040404u);
    return v_perm_u32(cb_neg, cb_pos, sel);
}

template <int BM>
__device__ __forceinline__ void moe_prefill_a8_bn512_impl(Hix2MoePrefillA8Args args) {
    const uint32_t num_ctas = *reinterpret_cast<G_CPTR(uint32_t)>(args.num_ctas_va);
    const uint32_t bx = static_cast<uint32_t>(blockIdx.x);
    if (bx >= num_ctas) return;

    const Hix2MoeCtaInfo ci = reinterpret_cast<G_CPTR(Hix2MoeCtaInfo)>(args.cta_info_va)[bx];
    if (ci.count <= 0 || ci.eid < 0) return;

    const uint32_t eid = static_cast<uint32_t>(ci.eid) % args.expert_mod;
    G_CPTR(Hix2Hi2ExpertDesc) desc = &reinterpret_cast<G_CPTR(Hix2Hi2ExpertDesc)>(args.experts_desc_va)[eid];

    const uint32_t c3 = desc->c3;
    const uint32_t c4 = desc->c4;
    const uint32_t c2 = desc->c2;
    const uint32_t t3 = (c3 + 511u) >> 9;
    const uint32_t t4 = (c4 + 511u) >> 9;
    const uint32_t t2 = (c2 + 511u) >> 9;
    const uint32_t by = static_cast<uint32_t>(blockIdx.y);
    if (by >= t3 + t4 + t2) return;

    constexpr int kCPR = kPrefillA8BK / 16;  // 8 uint4s/row
    constexpr int kNS = (BM * kCPR) / kPrefillA8NT;  // 1 for BM=16, 2 for BM=32
    __shared__ __attribute__((aligned(16))) int8_t lds_a[2][BM * kPrefillA8BK];
    __shared__ int32_t sh_id[BM];
    __shared__ int32_t sh_xrow[BM];
    __shared__ float sh_xsc[BM];
    __shared__ union {
        uint32_t i3_m8[256];
        uint16_t i4_pair[256];
        uint32_t i2_quad[256];
    } lds_lut;

    int mode, local_tile, b_start, b_count;
    G_CPTR(uint32_t) w_base_va;
    if (by < t3) {
        mode = 0;
        local_tile = static_cast<int>(by);
        b_start = 0;
        b_count = static_cast<int>(c3);
        w_base_va = reinterpret_cast<G_CPTR(uint32_t)>(desc->w_i3_va);
    } else if (by < t3 + t4) {
        mode = 1;
        local_tile = static_cast<int>(by - t3);
        b_start = static_cast<int>(c3);
        b_count = static_cast<int>(c4);
        w_base_va = reinterpret_cast<G_CPTR(uint32_t)>(desc->w_i4_va);
    } else {
        mode = 2;
        local_tile = static_cast<int>(by - t3 - t4);
        b_start = static_cast<int>(c3 + c4);
        b_count = static_cast<int>(c2);
        w_base_va = reinterpret_cast<G_CPTR(uint32_t)>(desc->w_i2_va);
    }

    const int tid = static_cast<int>(threadIdx.x);
    G_CPTR(int32_t) sorted_ids = reinterpret_cast<G_CPTR(int32_t)>(args.sorted_ids_va);
    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    if (tid < BM) {
        const int32_t pid = (tid < ci.count) ? sorted_ids[ci.start + tid] : -1;
        const bool ok = (pid >= 0 && static_cast<uint32_t>(pid) < args.pairs);
        // HI2 v4 prefill FWHT always outputs [pairs, k_pad] rows indexed by pid
        // (per-expert inv_col_scale). Keep xrow == pid regardless of args.x_src_div.
        sh_id[tid] = ok ? pid : -1;
        sh_xrow[tid] = ok ? pid : -1;
        sh_xsc[tid] = ok ? x_sc[pid] : 0.0f;
    }

    uint32_t cb0 = 0u, cb1 = 0u;
    if (mode == 0) {
        cb0 = desc->cb3_i8[1];
        cb1 = v_perm_u32(desc->cb3_i8[0], desc->cb3_i8[0], 0x00010203u);
        for (int t = tid; t < 256; t += kPrefillA8NT) {
            const uint32_t u = static_cast<uint32_t>(t);
            lds_lut.i3_m8[t] = (u & 3u) | (((u >> 2) & 3u) << 8) | (((u >> 4) & 3u) << 16) | ((u >> 6) << 24);
        }
    } else if (mode == 1) {
        const uint32_t cb4_w[4] = {desc->cb4_i8[0], desc->cb4_i8[1], desc->cb4_i8[2], desc->cb4_i8[3]};
        for (int t = tid; t < 256; t += kPrefillA8NT) {
            const uint32_t u = static_cast<uint32_t>(t);
            const uint32_t c0 = u & 0xFu;
            const uint32_t c1 = u >> 4;
            const uint32_t b0 = (cb4_w[c0 >> 2] >> ((c0 & 3u) * 8u)) & 0xFFu;
            const uint32_t b1 = (cb4_w[c1 >> 2] >> ((c1 & 3u) * 8u)) & 0xFFu;
            lds_lut.i4_pair[t] = static_cast<uint16_t>(b0 | (b1 << 8));
        }
    } else {
        const uint32_t cb2 = desc->cb2_i8;
        for (int t = tid; t < 256; t += kPrefillA8NT) {
            const uint32_t u = static_cast<uint32_t>(t);
            const uint32_t sel = (u & 3u) | (((u >> 2) & 3u) << 8) | (((u >> 4) & 3u) << 16) | ((u >> 6) << 24);
            lds_lut.i2_quad[t] = v_perm_u32(cb2, cb2, sel);
        }
    }
    __syncthreads();

    const int nrg = __builtin_amdgcn_readfirstlane((ci.count + 7) >> 3);
    const int nrows = (BM < (nrg * 8)) ? BM : (nrg * 8);
    const int b_pad = (b_count + 3) & ~3;
    const int k = static_cast<int>(desc->k_pad);
    const int nchunks = k / kPrefillA8BK;
    G_CPTR(int8_t) x_i8 = reinterpret_cast<G_CPTR(int8_t)>(args.x_i8_va);

    auto load_x_to_lds = [&](int ck_idx, int buf_idx) {
        const int64_t k0 = static_cast<int64_t>(ck_idx) * kPrefillA8BK;
        #pragma unroll
        for (int i = 0; i < kNS; ++i) {
            const int idx = tid + i * kPrefillA8NT;
            const int r = idx / kCPR;
            const int ch = idx - r * kCPR;
            const int xrow = sh_xrow[r];
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (xrow >= 0 && r < nrows) {
                v = *reinterpret_cast<G_CPTR(uint4)>(x_i8 + static_cast<int64_t>(xrow) * k + k0 + ch * 16);
            }
            *reinterpret_cast<uint4*>(lds_a[buf_idx] + r * kPrefillA8BK + ch * 16) = v;
        }
    };
    if (nchunks > 0) {
        load_x_to_lds(0, 0);
        __syncthreads();
    }

#if defined(HIX2_RDNA3)
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int wave_n0 = local_tile * kPrefillA8BN + wave * 128;
    const bool wave_active = (wave_n0 < b_count);
    int row_j[4];
    bool valid_j[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        row_j[j] = wave_n0 + j * 32 + lane;
        valid_j[j] = (row_j[j] < b_count);
    }
    G_CPTR(uint32_t) bp = w_base_va;

    constexpr int kMTiles = BM / 16;
    const int n_m_tiles = (ci.count + 15) >> 4;
    hix2_i32x8 acc[kMTiles][8];
    #pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) acc[mi][ni] = hix2_i32x8{0, 0, 0, 0, 0, 0, 0, 0};
    }

    for (int ck = 0; ck < nchunks; ++ck) {
        const int buf = ck & 1;
        const bool has_next = (ck + 1) < nchunks;
        if (has_next) load_x_to_lds(ck + 1, buf ^ 1);

        if (wave_active) {
            uint32_t w1_save[4] = {0u, 0u, 0u, 0u};
            uint32_t w2_save[4] = {0u, 0u, 0u, 0u};
            #pragma unroll 1
            for (int step = 0; step < 8; ++step) {
                const int8_t* a_step = lds_a[buf] + step * 16;
                hix2_i32x4 a_vec[kMTiles];
                #pragma unroll
                for (int mi = 0; mi < kMTiles; ++mi) {
                    if (mi < n_m_tiles) {
                        const uint4 av = *reinterpret_cast<const uint4*>(a_step + (mi * 16 + l16) * kPrefillA8BK);
                        a_vec[mi] = hix2_i32x4{
                            static_cast<int>(av.x), static_cast<int>(av.y),
                            static_cast<int>(av.z), static_cast<int>(av.w)};
                    } else {
                        a_vec[mi] = hix2_i32x4{0, 0, 0, 0};
                    }
                }

                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t q[4];
                    const int r = row_j[j];
                    const bool ok = valid_j[j];
                    if (mode == 0) {
                        if ((step & 1) == 0) {
                            const uint32_t w0 = ok ? bp[r] : 0u;
                            w1_save[j] = ok ? bp[r + b_pad] : 0u;
                            w2_save[j] = ok ? bp[r + 2 * b_pad] : 0u;
                            q[0] = unpack_i3_v4_quad(w0, w2_save[j], cb0, cb1, lds_lut.i3_m8);
                            q[1] = unpack_i3_v4_quad(w0 >> 8, w2_save[j] >> 4, cb0, cb1, lds_lut.i3_m8);
                            q[2] = unpack_i3_v4_quad(w0 >> 16, w2_save[j] >> 8, cb0, cb1, lds_lut.i3_m8);
                            q[3] = unpack_i3_v4_quad(w0 >> 24, w2_save[j] >> 12, cb0, cb1, lds_lut.i3_m8);
                        } else {
                            q[0] = unpack_i3_v4_quad(w1_save[j], w2_save[j] >> 16, cb0, cb1, lds_lut.i3_m8);
                            q[1] = unpack_i3_v4_quad(w1_save[j] >> 8, w2_save[j] >> 20, cb0, cb1, lds_lut.i3_m8);
                            q[2] = unpack_i3_v4_quad(w1_save[j] >> 16, w2_save[j] >> 24, cb0, cb1, lds_lut.i3_m8);
                            q[3] = unpack_i3_v4_quad(w1_save[j] >> 24, w2_save[j] >> 28, cb0, cb1, lds_lut.i3_m8);
                        }
                    } else if (mode == 1) {
                        const uint32_t w0 = ok ? bp[r] : 0u;
                        const uint32_t w1 = ok ? bp[r + b_pad] : 0u;
                        q[0] = static_cast<uint32_t>(lds_lut.i4_pair[w0 & 0xFFu]) | (static_cast<uint32_t>(lds_lut.i4_pair[(w0 >> 8) & 0xFFu]) << 16);
                        q[1] = static_cast<uint32_t>(lds_lut.i4_pair[(w0 >> 16) & 0xFFu]) | (static_cast<uint32_t>(lds_lut.i4_pair[w0 >> 24]) << 16);
                        q[2] = static_cast<uint32_t>(lds_lut.i4_pair[w1 & 0xFFu]) | (static_cast<uint32_t>(lds_lut.i4_pair[(w1 >> 8) & 0xFFu]) << 16);
                        q[3] = static_cast<uint32_t>(lds_lut.i4_pair[(w1 >> 16) & 0xFFu]) | (static_cast<uint32_t>(lds_lut.i4_pair[w1 >> 24]) << 16);
                    } else {
                        const uint32_t w0 = ok ? bp[r] : 0u;
                        q[0] = lds_lut.i2_quad[w0 & 0xFFu];
                        q[1] = lds_lut.i2_quad[(w0 >> 8) & 0xFFu];
                        q[2] = lds_lut.i2_quad[(w0 >> 16) & 0xFFu];
                        q[3] = lds_lut.i2_quad[w0 >> 24];
                    }

                    hix2_i32x4 b_lo, b_hi;
                    hix2_wmma_split32_i8(q, static_cast<uint32_t>(lane), b_lo, b_hi);
                    #pragma unroll
                    for (int mi = 0; mi < kMTiles; ++mi) {
                        if (mi < n_m_tiles) {
                            acc[mi][2 * j] = hix2_wmma_i32_s8(a_vec[mi], b_lo, acc[mi][2 * j]);
                            acc[mi][2 * j + 1] = hix2_wmma_i32_s8(a_vec[mi], b_hi, acc[mi][2 * j + 1]);
                        }
                    }
                }

                if (mode == 0) {
                    if ((step & 1) == 0) bp += 3 * b_pad;
                } else if (mode == 1) {
                    bp += 2 * b_pad;
                } else {
                    bp += b_pad;
                }
            }
        }
        if (has_next) {
            __syncthreads();
        }
    }

    if (!wave_active) return;
    G_CPTR(float) rsc_i8 = reinterpret_cast<G_CPTR(float)>(desc->row_scale_i8_va);
    G_CPTR(uint16_t) row_id = reinterpret_cast<G_CPTR(uint16_t)>(desc->row_id_va);
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(args.out_f16_va);
    const int64_t out_stride = static_cast<int64_t>(args.out_stride);

    float sc[8];
    int64_t dst_col[8];
    bool valid_n[8];
    const int col16 = hix2_wmma_col(lane);
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        const int r = wave_n0 + ni * 16 + col16;
        valid_n[ni] = (r < b_count);
        if (valid_n[ni]) {
            const int grow = b_start + r;
            sc[ni] = rsc_i8[grow];
            dst_col[ni] = static_cast<int64_t>(row_id[grow]);
        } else {
            sc[ni] = 0.0f;
            dst_col[ni] = 0;
        }
    }

    #pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
        if (mi < n_m_tiles) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m = mi * 16 + hix2_wmma_row(lane, i);
                const int32_t pid = sh_id[m];
                if (pid >= 0) {
                    const float xm = sh_xsc[m];
                    const int64_t row_off = static_cast<int64_t>(pid) * out_stride;
                    #pragma unroll
                    for (int ni = 0; ni < 8; ++ni) {
                        if (valid_n[ni]) {
                            out[row_off + dst_col[ni]] = f2h_bits(static_cast<float>(acc[mi][ni][i]) * (sc[ni] * xm));
                        }
                    }
                }
            }
        }
    }
#else
    const int n = local_tile * kPrefillA8BN + tid * 4;
    const bool active = n < b_count;
    G_CPTR(uint32_t) bp = w_base_va + n;

    int32_t acc[BM][4];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[m][j] = 0;
    }

    for (int ck = 0; ck < nchunks; ++ck) {
        const int buf = ck & 1;
        const bool has_next = (ck + 1) < nchunks;
        if (has_next) load_x_to_lds(ck + 1, buf ^ 1);

        if (active) {
            uint4 w1_save = make_uint4(0u, 0u, 0u, 0u);
            uint4 w2_save = make_uint4(0u, 0u, 0u, 0u);
            #pragma unroll 1
            for (int step = 0; step < 8; ++step) {
                uint32_t q[4][4];
                if (mode == 0) {
                    if ((step & 1) == 0) {
                        const uint4 w0 = *reinterpret_cast<G_CPTR(uint4)>(bp);
                        w1_save = *reinterpret_cast<G_CPTR(uint4)>(bp + b_pad);
                        w2_save = *reinterpret_cast<G_CPTR(uint4)>(bp + 2 * b_pad);
                        bp += 3 * b_pad;
                        const uint32_t w0a[4] = {w0.x, w0.y, w0.z, w0.w};
                        const uint32_t w2a[4] = {w2_save.x, w2_save.y, w2_save.z, w2_save.w};
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            q[j][0] = unpack_i3_v4_quad(w0a[j], w2a[j], cb0, cb1, lds_lut.i3_m8);
                            q[j][1] = unpack_i3_v4_quad(w0a[j] >> 8, w2a[j] >> 4, cb0, cb1, lds_lut.i3_m8);
                            q[j][2] = unpack_i3_v4_quad(w0a[j] >> 16, w2a[j] >> 8, cb0, cb1, lds_lut.i3_m8);
                            q[j][3] = unpack_i3_v4_quad(w0a[j] >> 24, w2a[j] >> 12, cb0, cb1, lds_lut.i3_m8);
                        }
                    } else {
                        const uint32_t w1a[4] = {w1_save.x, w1_save.y, w1_save.z, w1_save.w};
                        const uint32_t w2a[4] = {w2_save.x, w2_save.y, w2_save.z, w2_save.w};
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            q[j][0] = unpack_i3_v4_quad(w1a[j], w2a[j] >> 16, cb0, cb1, lds_lut.i3_m8);
                            q[j][1] = unpack_i3_v4_quad(w1a[j] >> 8, w2a[j] >> 20, cb0, cb1, lds_lut.i3_m8);
                            q[j][2] = unpack_i3_v4_quad(w1a[j] >> 16, w2a[j] >> 24, cb0, cb1, lds_lut.i3_m8);
                            q[j][3] = unpack_i3_v4_quad(w1a[j] >> 24, w2a[j] >> 28, cb0, cb1, lds_lut.i3_m8);
                        }
                    }
                } else if (mode == 1) {
                    const uint4 w0 = *reinterpret_cast<G_CPTR(uint4)>(bp);
                    const uint4 w1 = *reinterpret_cast<G_CPTR(uint4)>(bp + b_pad);
                    bp += 2 * b_pad;
                    const uint32_t w0a[4] = {w0.x, w0.y, w0.z, w0.w};
                    const uint32_t w1a[4] = {w1.x, w1.y, w1.z, w1.w};
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        q[j][0] = static_cast<uint32_t>(lds_lut.i4_pair[w0a[j] & 0xFFu]) | (static_cast<uint32_t>(lds_lut.i4_pair[(w0a[j] >> 8) & 0xFFu]) << 16);
                        q[j][1] = static_cast<uint32_t>(lds_lut.i4_pair[(w0a[j] >> 16) & 0xFFu]) | (static_cast<uint32_t>(lds_lut.i4_pair[w0a[j] >> 24]) << 16);
                        q[j][2] = static_cast<uint32_t>(lds_lut.i4_pair[w1a[j] & 0xFFu]) | (static_cast<uint32_t>(lds_lut.i4_pair[(w1a[j] >> 8) & 0xFFu]) << 16);
                        q[j][3] = static_cast<uint32_t>(lds_lut.i4_pair[(w1a[j] >> 16) & 0xFFu]) | (static_cast<uint32_t>(lds_lut.i4_pair[w1a[j] >> 24]) << 16);
                    }
                } else {
                    const uint4 w0 = *reinterpret_cast<G_CPTR(uint4)>(bp);
                    bp += b_pad;
                    const uint32_t wa[4] = {w0.x, w0.y, w0.z, w0.w};
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        q[j][0] = lds_lut.i2_quad[wa[j] & 0xFFu];
                        q[j][1] = lds_lut.i2_quad[(wa[j] >> 8) & 0xFFu];
                        q[j][2] = lds_lut.i2_quad[(wa[j] >> 16) & 0xFFu];
                        q[j][3] = lds_lut.i2_quad[wa[j] >> 24];
                    }
                }

                const int8_t* a_step = lds_a[buf] + step * 16;
                #pragma unroll
                for (int rg = 0; rg < (BM / 8); ++rg) {
                    if (rg < nrg) {
                        #pragma unroll
                        for (int mi = 0; mi < 8; ++mi) {
                            const int m = rg * 8 + mi;
                            const uint4 av = *reinterpret_cast<const uint4*>(a_step + m * kPrefillA8BK);
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                int32_t c = acc[m][j];
                                c = sdot4_i8(static_cast<int32_t>(q[j][0]), static_cast<int32_t>(av.x), c);
                                c = sdot4_i8(static_cast<int32_t>(q[j][1]), static_cast<int32_t>(av.y), c);
                                c = sdot4_i8(static_cast<int32_t>(q[j][2]), static_cast<int32_t>(av.z), c);
                                c = sdot4_i8(static_cast<int32_t>(q[j][3]), static_cast<int32_t>(av.w), c);
                                acc[m][j] = c;
                            }
                        }
                    }
                }
            }
        }
        if (has_next) {
            __syncthreads();
        }
    }

    if (!active) return;
    G_CPTR(float) rsc_i8 = reinterpret_cast<G_CPTR(float)>(desc->row_scale_i8_va);
    G_CPTR(uint16_t) row_id = reinterpret_cast<G_CPTR(uint16_t)>(desc->row_id_va);
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(args.out_f16_va);
    const int64_t out_stride = static_cast<int64_t>(args.out_stride);

    float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int64_t dst_col[4] = {0, 0, 0, 0};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (n + j < b_count) {
            const int grow = b_start + n + j;
            sc[j] = rsc_i8[grow];
            dst_col[j] = static_cast<int64_t>(row_id[grow]);
        }
    }
    const bool contig4 = (n + 3 < b_count) && ((out_stride & 3) == 0) && ((dst_col[0] & 3) == 0) &&
        (dst_col[1] == dst_col[0] + 1) && (dst_col[2] == dst_col[0] + 2) && (dst_col[3] == dst_col[0] + 3);

    #pragma unroll
    for (int rg = 0; rg < (BM / 8); ++rg) {
        if (rg < nrg) {
            #pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                const int m = rg * 8 + mi;
                const int32_t pid = sh_id[m];
                if (pid >= 0) {
                    const float xm = sh_xsc[m];
                    const int64_t row_off = static_cast<int64_t>(pid) * out_stride;
                    if (contig4) {
                        const uint32_t p01 = static_cast<uint32_t>(f2h_bits(static_cast<float>(acc[m][0]) * (sc[0] * xm))) |
                                             (static_cast<uint32_t>(f2h_bits(static_cast<float>(acc[m][1]) * (sc[1] * xm))) << 16);
                        const uint32_t p23 = static_cast<uint32_t>(f2h_bits(static_cast<float>(acc[m][2]) * (sc[2] * xm))) |
                                             (static_cast<uint32_t>(f2h_bits(static_cast<float>(acc[m][3]) * (sc[3] * xm))) << 16);
                        *reinterpret_cast<G_PTR(uint2)>(out + row_off + dst_col[0]) = make_uint2(p01, p23);
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (n + j < b_count) {
                                out[row_off + dst_col[j]] = f2h_bits(static_cast<float>(acc[m][j]) * (sc[j] * xm));
                            }
                        }
                    }
                }
            }
        }
    }
#endif
}

extern "C" __global__ __launch_bounds__(kPrefillA8NT)
void hix2_moe_prefill_a8_v8(Hix2MoePrefillA8Args args) {
    moe_prefill_a8_bn512_impl<32>(args);
}

extern "C" __global__ __launch_bounds__(kPrefillA8NT)
void hix2_moe_prefill_a8_bm16(Hix2MoePrefillA8Args args) {
    moe_prefill_a8_bn512_impl<16>(args);
}
