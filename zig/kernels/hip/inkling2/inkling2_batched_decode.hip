#include "hix2_abi.h"
#include "hix2_fwht.h"
#include "hix2_hi2_v4.h"
#include "hix2_inkling2_attn.h"

static constexpr int kWave = 32;
static constexpr uint32_t kSeedCol = HIX2_SEED_COL;
static constexpr uint32_t kHashMul = HIX2_HASH_MUL;
static constexpr uint32_t kHeadDim = 128u;
static constexpr uint32_t kDRel = 16u;
static constexpr uint32_t kRecBytesI8 = HIX2_KV_INT8_HEAD_BYTES;
static constexpr float kLn2 = 0.6931471805599453f;

#define readfirst_u32 hix2_readfirst_u32
#define as_v2h hix2_as_v2h
#define f2h_bits hix2_f2h_bits
#define h_bits2f hix2_h_bits2f
#define round_f16_f hix2_round_f16_f
#define pack_h2_bits hix2_pack_h2_bits
#define unpack_h2_word hix2_unpack_h2_word
#define shfl_xor_f32 hix2_shfl_xor_f32
#define wave_sum hix2_wave_sum_f32
#define v_perm_u32 hix2_v_perm_u32
#define dot2_u32 hix2_dot2_u32
#define load_uint4_slc hix2_load_uint4_slc
#define fwht128_wave32 hix2_fwht128_wave32
#define hi2_decode8_i3 hix2_decode8_i3
#define hi2_dot8_decoded hix2_dot8_decoded

__device__ __forceinline__ uint32_t load_u32_slc(G_CPTR(uint32_t) __restrict__ p) {
    return __builtin_nontemporal_load(p);
}

__device__ __forceinline__ uint32_t compute_attn_split(uint32_t pos, uint32_t window, uint32_t* out_base_lo, uint32_t* out_num_splits) {
    const uint32_t lo = (window > 0u && pos >= window) ? (pos - window + 1u) : 0u;
    const uint32_t span = (pos >= lo) ? (pos - lo + 1u) : 1u;
    uint32_t sh = 4u;
    while (sh < 14u && span > (64u << sh)) {
        ++sh;
    }
    const uint32_t split_kv = 1u << sh;
    const uint32_t base_lo = (lo / split_kv) * split_kv;
    const uint32_t num_splits = (pos >= base_lo) ? ((pos - base_lo) / split_kv + 1u) : 1u;
    *out_base_lo = base_lo;
    *out_num_splits = num_splits;
    return split_kv;
}

#define group8_absmax_and_sum hix2_group8_absmax_and_sum
#define quant_pack_q4(v0, v1, v2, v3, inv) static_cast<int32_t>(hix2_pack_i8x4_from_f((v0), (v1), (v2), (v3), (inv)))

// ---------------------------------------------------------------------------
// 2. Batched Paged KV Prep (multi-sequence state + block tables): grid=(nkv, m_batch)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128)
void hix2_batched_kv_prep_paged(Hix2BatchedKvPrepArgs args) {
    __shared__ float lds_sq[4];

    const uint32_t kv_h = static_cast<uint32_t>(blockIdx.x);
    const uint32_t b = static_cast<uint32_t>(blockIdx.y);
    const uint32_t d = static_cast<uint32_t>(threadIdx.x);
    if (kv_h >= args.num_kv_heads || b >= args.m_batch || d >= args.head_dim) return;

    const uint32_t pos = reinterpret_cast<G_CPTR(uint32_t)>(args.seq_pos_va)[b];
    const uint32_t sid = reinterpret_cast<G_CPTR(uint32_t)>(args.seq_ids_va)[b];
    const uint32_t wave = d >> 5;
    const uint32_t lane = d & 31u;
    const uint32_t channels = args.num_kv_heads * args.head_dim;
    const uint32_t ch = kv_h * args.head_dim + d;
    G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(args.block_table_va) + static_cast<uint64_t>(sid) * args.max_l_blocks;
    G_PTR(uint8_t) kv_pool = reinterpret_cast<G_PTR(uint8_t)>(args.kv_pool_va);
    const uint64_t d_off = (static_cast<uint64_t>(b) * args.num_kv_heads + kv_h) * 4u;

    #pragma nounroll
    for (uint32_t side = 0u; side < 2u; ++side) {
        G_CPTR(uint16_t) raw_ptr = reinterpret_cast<G_CPTR(uint16_t)>((side == 0u) ? args.k_raw_va : args.v_raw_va);
        G_PTR(float) st_ptr = reinterpret_cast<G_PTR(float)>((side == 0u) ? args.k_state_va : args.v_state_va) + static_cast<uint64_t>(sid) * 3u * channels;
        G_CPTR(float) w_ptr = reinterpret_cast<G_CPTR(float)>((side == 0u) ? args.k_w_va : args.v_w_va);
        G_CPTR(float) dyn_ptr = reinterpret_cast<G_CPTR(float)>((side == 0u) ? args.dyn_k_va : args.dyn_v_va);

        const float h1 = (pos >= 1u) ? st_ptr[0u * channels + ch] : 0.0f;
        const float h2 = (pos >= 2u) ? st_ptr[1u * channels + ch] : 0.0f;
        const float h3 = (pos >= 3u) ? st_ptr[2u * channels + ch] : 0.0f;
        const float x0 = h_bits2f(raw_ptr[static_cast<uint64_t>(b) * channels + ch]);

        hix2_inkling2_kv_prep_step(
            x0, h1, h2, h3, pos, w_ptr, dyn_ptr, d_off, blk_tbl,
            args.block_size, args.window, args.num_kv_heads, kv_h, args.head_dim, channels, ch, d,
            wave, lane, side, args.is_dynamic, args.kv_mode, args.qk_clip, args.rms_eps, kv_pool, lds_sq);

        st_ptr[0u * channels + ch] = x0;
        st_ptr[1u * channels + ch] = h1;
        st_ptr[2u * channels + ch] = h2;
    }
}

// ---------------------------------------------------------------------------
// 3. Batched Split-KV Paged Relative Attention: grid=(num_heads, max_splits_launch, m_batch)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(kWave)
void hix2_batched_rel_attn_split(Hix2BatchedAttnSplitArgs args) {
    __shared__ uint32_t rel_lds[8];

    const uint32_t q_h = static_cast<uint32_t>(blockIdx.x);
    const uint32_t s_idx = static_cast<uint32_t>(blockIdx.y);
    const uint32_t b = static_cast<uint32_t>(blockIdx.z);
    if (q_h >= args.num_heads || b >= args.m_batch) return;

    const uint32_t pos = reinterpret_cast<G_CPTR(uint32_t)>(args.seq_pos_va)[b];
    const uint32_t sid = reinterpret_cast<G_CPTR(uint32_t)>(args.seq_ids_va)[b];
    uint32_t base_lo = 0u, num_splits_b = 1u;
    const uint32_t split_kv = compute_attn_split(pos, args.window, &base_lo, &num_splits_b);
    if (s_idx >= num_splits_b) return;

    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    const uint32_t lo = (args.window > 0u && pos >= args.window) ? (pos - args.window + 1u) : 0u;
    const uint32_t chunk_lo = base_lo + s_idx * split_kv;
    const uint32_t chunk_hi = chunk_lo + split_kv;
    const uint32_t p_lo = (lo > chunk_lo) ? lo : chunk_lo;
    const uint32_t p_hi = ((pos + 1u) < chunk_hi) ? (pos + 1u) : chunk_hi;
    const uint64_t split_slot = (static_cast<uint64_t>(b) * args.num_heads + q_h) * args.max_splits + s_idx;

    hix2_inkling2_rel_attn_split_wave(
        reinterpret_cast<G_CPTR(uint16_t)>(args.q_raw_va),
        reinterpret_cast<G_CPTR(float)>(args.q_scale_va),
        reinterpret_cast<G_CPTR(uint16_t)>(args.rel_raw_va),
        reinterpret_cast<G_CPTR(float)>(args.rel_scale_va),
        reinterpret_cast<G_CPTR(uint32_t)>(args.rel_proj_t_va),
        reinterpret_cast<G_CPTR(uint8_t)>(args.kv_pool_va),
        reinterpret_cast<G_CPTR(uint32_t)>(args.block_table_va) + static_cast<uint64_t>(sid) * args.max_l_blocks,
        reinterpret_cast<G_PTR(float)>(args.split_m_va),
        reinterpret_cast<G_PTR(float)>(args.split_l_va),
        reinterpret_cast<G_PTR(float)>(args.split_o_va),
        split_slot, b, pos, p_lo, p_hi,
        q_h, args.num_heads, args.num_kv_heads, args.head_dim, args.d_rel, args.rel_extent,
        args.window, args.kv_mode, args.block_size, args.qk_clip, args.rel_clip, args.log_alpha, args.log_n_floor,
        lane, rel_lds);
}

// ---------------------------------------------------------------------------
// 4. Batched Split-KV Reduce: grid=(num_heads, m_batch)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128)
void hix2_batched_rel_attn_reduce(Hix2BatchedAttnReduceArgs args) {
    const uint32_t q_h = static_cast<uint32_t>(blockIdx.x);
    const uint32_t b = static_cast<uint32_t>(blockIdx.y);
    const uint32_t d = static_cast<uint32_t>(threadIdx.x);
    if (q_h >= args.num_heads || b >= args.m_batch || d >= args.head_dim) return;

    const uint32_t pos = reinterpret_cast<G_CPTR(uint32_t)>(args.seq_pos_va)[b];
    uint32_t base_lo = 0u, num_splits_b = 1u;
    if (args.override_num_splits > 0u) {
        num_splits_b = args.override_num_splits;
    } else {
        (void)compute_attn_split(pos, args.window, &base_lo, &num_splits_b);
    }

    const uint64_t head_slot = static_cast<uint64_t>(b) * args.num_heads + q_h;
    hix2_inkling2_rel_attn_reduce(
        reinterpret_cast<G_CPTR(float)>(args.split_m_va),
        reinterpret_cast<G_CPTR(float)>(args.split_l_va),
        reinterpret_cast<G_CPTR(float)>(args.split_o_va),
        reinterpret_cast<G_CPTR(float)>(args.sinks_va),
        reinterpret_cast<G_CPTR(uint16_t)>(args.gate_raw_va),
        reinterpret_cast<G_PTR(uint16_t)>(args.out_va),
        head_slot, args.max_splits, num_splits_b, args.head_dim, d);
}

// ---------------------------------------------------------------------------
// 5. Batched post_attn SConv + state commit + residual: grid=((H+255)/256, m_batch)
// ---------------------------------------------------------------------------
template <int Mode>
__device__ __forceinline__ void batched_sconv_res_impl(const Hix2BatchedSconvResArgs& args) {
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t b = static_cast<uint32_t>(blockIdx.y);
    const uint32_t H = args.hidden_size;
    if (c >= H || b >= args.m_batch) return;

    const uint32_t pos = reinterpret_cast<G_CPTR(uint32_t)>(args.seq_pos_va)[b];
    const uint32_t sid = reinterpret_cast<G_CPTR(uint32_t)>(args.seq_ids_va)[b];
    float x0;
    if constexpr (Mode == 0) {
        x0 = h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.o_out_va)[static_cast<uint64_t>(b) * H + c]);
    } else if constexpr (Mode == 1) {
        x0 = round_f16_f(reinterpret_cast<G_CPTR(float)>(args.o_out_va)[static_cast<uint64_t>(b) * H + c]);
    } else {
        x0 = reinterpret_cast<G_CPTR(float)>(args.o_out_va)[static_cast<uint64_t>(b) * H + c];
    }
    G_PTR(float) st = reinterpret_cast<G_PTR(float)>(args.attn_state_va) + static_cast<uint64_t>(sid) * 3u * H;
    G_CPTR(float) cw = reinterpret_cast<G_CPTR(float)>(args.conv_w_va) + static_cast<uint64_t>(c) * 4u;
    const float h1 = (pos >= 1u) ? st[0u * H + c] : 0.0f;
    const float h2 = (pos >= 2u) ? st[1u * H + c] : 0.0f;
    const float h3 = (pos >= 3u) ? st[2u * H + c] : 0.0f;
    const float p = (x0 * cw[3] + h1 * cw[2] + h2 * cw[1] + h3 * cw[0] + x0) * rsqrtf(5.0f);
    st[0u * H + c] = x0;
    st[1u * H + c] = h1;
    st[2u * H + c] = h2;

    const uint64_t idx = static_cast<uint64_t>(b) * H + c;
    if constexpr (Mode == 2) {
        const float hv = reinterpret_cast<G_CPTR(float)>(args.residual_va)[idx];
        reinterpret_cast<G_PTR(float)>(args.hidden_va)[idx] = hv + p;
    } else {
        const float hv = reinterpret_cast<G_CPTR(float)>(args.hidden_va)[idx];
        G_PTR(float) res = reinterpret_cast<G_PTR(float)>(args.residual_va);
        if (args.is_boundary != 0u) {
            G_PTR(float) bs = reinterpret_cast<G_PTR(float)>(args.block_states_va) + static_cast<uint64_t>(args.n_blocks) * args.block_stride_elems;
            bs[idx] = hv;
            res[idx] = p;
        } else {
            res[idx] = hv + p;
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_batched_sconv_res(Hix2BatchedSconvResArgs args) {
    batched_sconv_res_impl<0>(args);
}

// ---------------------------------------------------------------------------
// 5a-f32. Batched post_attn SConv + state commit + boundary block save + residual
//         FP32 o_out input (reduced across TP ranks, rounded to FP16 before SConv)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_batched_sconv_res_attn_f32(Hix2BatchedSconvResArgs args) {
    batched_sconv_res_impl<1>(args);
}

// ---------------------------------------------------------------------------
// 5b. Batched post_mlp SConv + state commit + residual (FP32 input after TP AR): grid=((H+255)/256, m_batch)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_batched_sconv_res_f32(Hix2BatchedSconvResArgs args) {
    batched_sconv_res_impl<2>(args);
}

// ---------------------------------------------------------------------------
// 6. Batched MoE Bucket Sort (zero host sync): grid=(1), block=(256)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_batched_moe_group(Hix2BatchedMoeGroupArgs args) {
    __shared__ uint32_t counts[128];
    __shared__ uint32_t cursors[128];
    if (threadIdx.x != 0u) return;
    const uint32_t pairs = args.m_batch * args.top_k;
    const uint32_t emod = args.expert_mod;
    G_CPTR(uint32_t) rids = reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va);
    G_PTR(uint32_t) act_exps = reinterpret_cast<G_PTR(uint32_t)>(args.active_experts_va);
    G_PTR(uint32_t) offsets = reinterpret_cast<G_PTR(uint32_t)>(args.expert_offsets_va);
    G_PTR(uint32_t) exp_pairs = reinterpret_cast<G_PTR(uint32_t)>(args.expert_pairs_va);
    G_PTR(uint32_t) num_active = reinterpret_cast<G_PTR(uint32_t)>(args.num_active_va);

    for (uint32_t e = 0u; e < emod; ++e) {
        counts[e] = 0u;
        cursors[e] = 0u;
    }
    for (uint32_t p = 0u; p < pairs; ++p) {
        counts[rids[p] % emod] += 1u;
    }
    uint32_t na = 0u;
    uint32_t cur = 0u;
    for (uint32_t e = 0u; e < emod; ++e) {
        if (counts[e] > 0u) {
            act_exps[na] = e;
            offsets[na] = cur;
            cursors[e] = cur;
            cur += counts[e];
            na += 1u;
        }
    }
    offsets[na] = cur;
    *num_active = na;
    for (uint32_t p = 0u; p < pairs; ++p) {
        const uint32_t e = rids[p] % emod;
        exp_pairs[cursors[e]++] = p;
    }
}

// ---------------------------------------------------------------------------
// 7. Batched MoE FWHT-128 DPP + Optional Softcapped SwiGLU: grid=(pairs), block=(256)
// ---------------------------------------------------------------------------

extern "C" __global__ __launch_bounds__(256)
void hix2_batched_moe_fwht_scale(Hix2BatchedMoeFwhtArgs args) {
    const uint32_t p = static_cast<uint32_t>(blockIdx.x);
    if (p >= args.pairs) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const int lane = static_cast<int>(tid & 31u);

    const uint32_t rids_p = reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va)[p];
    const uint32_t eid = rids_p % args.expert_mod;
    G_CPTR(Hix2Hi2ExpertDesc) descs = reinterpret_cast<G_CPTR(Hix2Hi2ExpertDesc)>(args.experts_desc_va);
    G_CPTR(uint16_t) inv_cs = reinterpret_cast<G_CPTR(uint16_t)>(descs[eid].inv_col_scale_va);
    G_CPTR(uint16_t) x_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va);
    G_PTR(uint16_t) y_ptr = reinterpret_cast<G_PTR(uint16_t)>(args.y_rot_va) + static_cast<uint64_t>(p) * args.k_pad;

    const uint32_t src_tok = p / args.x_src_div;
    const uint32_t n_tiles = args.k_pad / HIX2_TILE;

    for (uint32_t t = wave; t < n_tiles; t += 8u) {
        const uint32_t tile_col = t * HIX2_TILE + static_cast<uint32_t>(lane * 4);
        float v[4];
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t c = tile_col + j;
            if (args.use_swiglu != 0u) {
                if (c >= args.act_off && c < args.act_off + args.k_len) {
                    const uint32_t c_loc = c - args.act_off;
                    const uint64_t base = static_cast<uint64_t>(p) * (2u * args.k_len);
                    const float g = h_bits2f(x_ptr[base + c_loc]);
                    const float u = h_bits2f(x_ptr[base + args.k_len + c_loc]);
                    const float gc = tanhf(g / args.gate_cap) * args.gate_cap;
                    const float uc = tanhf(u / args.up_cap) * args.up_cap;
                    float fv = round_f16_f(gc * (1.0f / (1.0f + hw_exp2_f32(-g * HIX2_LOG2E))) * uc);
                    if (inv_cs != nullptr) fv *= h_bits2f(inv_cs[c]);
                    const uint32_t sbit = ((kSeedCol ^ (args.col_off + c)) * kHashMul) & 0x80000000u;
                    v[j] = __uint_as_float(__float_as_uint(fv) ^ sbit);
                } else {
                    v[j] = 0.0f;
                }
            } else if (c < args.k_len) {
                float fv = h_bits2f(x_ptr[static_cast<uint64_t>(src_tok) * args.k_len + c]);
                if (inv_cs != nullptr) fv *= h_bits2f(inv_cs[c]);
                const uint32_t sbit = ((kSeedCol ^ c) * kHashMul) & 0x80000000u;
                v[j] = __uint_as_float(__float_as_uint(fv) ^ sbit);
            } else {
                v[j] = 0.0f;
            }
        }

        float r0, r1, r2, r3;
        fwht128_wave32(v[0], v[1], v[2], v[3], lane, r0, r1, r2, r3);
        const __half2 o01 = __halves2half2(__float2half_rn(r0), __float2half_rn(r1));
        const __half2 o23 = __halves2half2(__float2half_rn(r2), __float2half_rn(r3));
        uint2 out;
        out.x = __builtin_bit_cast(uint32_t, o01);
        out.y = __builtin_bit_cast(uint32_t, o23);
        *reinterpret_cast<G_PTR(uint2)>(y_ptr + tile_col) = out;
    }
}

// ---------------------------------------------------------------------------
// 8. Grouped HI2 v4.1 Batched GEMV (shared weights, unified decode8 path -> bit-exact)
// ---------------------------------------------------------------------------

extern "C" __global__ __launch_bounds__(64)
void hix2_batched_hi2_moe(Hix2BatchedHi2MoeArgs args) {
    __shared__ union {
        uint32_t i4[256];
        uint2 i2[256];
    } lds;

    const uint32_t act_slot = static_cast<uint32_t>(blockIdx.y);
    const uint32_t num_act = *reinterpret_cast<G_CPTR(uint32_t)>(args.num_active_va);
    if (act_slot >= num_act) return;

    const uint32_t eid = reinterpret_cast<G_CPTR(uint32_t)>(args.active_experts_va)[act_slot];
    const uint32_t p_lo = reinterpret_cast<G_CPTR(uint32_t)>(args.expert_offsets_va)[act_slot];
    const uint32_t p_hi = reinterpret_cast<G_CPTR(uint32_t)>(args.expert_offsets_va)[act_slot + 1u];
    const uint32_t cnt = p_hi - p_lo;
    if (cnt == 0u) return;

    const Hix2Hi2ExpertDesc desc = reinterpret_cast<G_CPTR(Hix2Hi2ExpertDesc)>(args.experts_desc_va)[eid];
    const uint32_t c3 = desc.c3;
    const uint32_t c4 = desc.c4;
    const uint32_t c2 = desc.c2;
    const uint32_t k_pad = desc.k_pad;
    const uint32_t tiles3 = (c3 + 63u) / 64u;
    const uint32_t tiles4 = (c4 + 63u) / 64u;
    const uint32_t tiles2 = (c2 + 63u) / 64u;
    const uint32_t bx = static_cast<uint32_t>(blockIdx.x);
    if (bx >= tiles3 + tiles4 + tiles2) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    G_CPTR(uint32_t) exp_pairs = reinterpret_cast<G_CPTR(uint32_t)>(args.expert_pairs_va);
    G_CPTR(uint16_t) x_rot = reinterpret_cast<G_CPTR(uint16_t)>(args.x_rot_va);
    G_PTR(uint16_t) out_f16 = reinterpret_cast<G_PTR(uint16_t)>(args.out_f16_va);
    G_CPTR(uint16_t) row_scale = reinterpret_cast<G_CPTR(uint16_t)>(desc.row_scale_va);
    G_CPTR(uint16_t) row_id = reinterpret_cast<G_CPTR(uint16_t)>(desc.row_id_va);
    G_CPTR(uint32_t) w_i3 = reinterpret_cast<G_CPTR(uint32_t)>(desc.w_i3_va);
    G_CPTR(uint32_t) w_i4 = reinterpret_cast<G_CPTR(uint32_t)>(desc.w_i4_va);
    G_CPTR(uint32_t) w_i2 = reinterpret_cast<G_CPTR(uint32_t)>(desc.w_i2_va);

    const uint32_t cb3_pos_lo = desc.cb3_pack[0];
    const uint32_t cb3_pos_hi = desc.cb3_pack[1];
    const uint32_t cb3_neg_lo = desc.cb3_pack[2];
    const uint32_t cb3_neg_hi = desc.cb3_pack[3];
    const bool sym = (cb3_neg_lo == cb3_pos_lo) && (cb3_neg_hi == (cb3_pos_hi ^ 0x80808080u));

    uint32_t global_bucket_r = 0u;
    if (!hix2_hi2_v4_load_lut(
            bx, tiles3, tiles4, c3, c4, c2, tid,
            reinterpret_cast<G_CPTR(uint16_t)>(desc.cb4_va),
            reinterpret_cast<G_CPTR(uint16_t)>(desc.cb2_va),
            lds.i4, lds.i2, global_bucket_r)) {
        return;
    }

    for (uint32_t m_base = 0u; m_base < cnt; m_base += 4u) {
        const uint32_t rem_m = cnt - m_base;
        const uint32_t n_m = (rem_m < 4u) ? rem_m : 4u;
        const uint32_t p0 = exp_pairs[p_lo + m_base + 0u];
        const uint32_t p1 = (n_m > 1u) ? exp_pairs[p_lo + m_base + 1u] : p0;
        const uint32_t p2 = (n_m > 2u) ? exp_pairs[p_lo + m_base + 2u] : p0;
        const uint32_t p3 = (n_m > 3u) ? exp_pairs[p_lo + m_base + 3u] : p0;
        const uint32_t in_rows[4] = {p0, p1, p2, p3};
        const uint32_t out_rows[4] = {p0, p1, p2, p3};
        hix2_hi2_v4_dot_rows(
            reinterpret_cast<G_CPTR(uint4)>(x_rot), in_rows, n_m, bx, tiles3, tiles4, c3, c4, c2, k_pad,
            sym, cb3_pos_lo, cb3_pos_hi, cb3_neg_lo, cb3_neg_hi,
            w_i3, w_i4, w_i2, row_scale, row_id,
            lds.i4, lds.i2, global_bucket_r,
            out_f16, args.out_stride, out_rows);
    }
}

// ---------------------------------------------------------------------------
// 9. Batched MoE Weighted Sum + post_mlp SConv + state commit + residual
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_batched_moe_accum_sconv_res(Hix2BatchedMoeAccumSconvResArgs args) {
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t b = static_cast<uint32_t>(blockIdx.y);
    const uint32_t H = args.hidden_size;
    if (c >= H || b >= args.m_batch) return;

    const uint32_t pos = reinterpret_cast<G_CPTR(uint32_t)>(args.seq_pos_va)[b];
    const uint32_t sid = reinterpret_cast<G_CPTR(uint32_t)>(args.seq_ids_va)[b];
    G_CPTR(uint16_t) eo = reinterpret_cast<G_CPTR(uint16_t)>(args.expert_outs_va);
    G_CPTR(float) wts = reinterpret_cast<G_CPTR(float)>(args.router_wts_va);
    G_PTR(float) mst = reinterpret_cast<G_PTR(float)>(args.mlp_state_va) + static_cast<uint64_t>(sid) * 3u * H;
    G_CPTR(float) cw = reinterpret_cast<G_CPTR(float)>(args.conv_w_va) + static_cast<uint64_t>(c) * 4u;

    const uint64_t p_base = static_cast<uint64_t>(b) * args.top_k;
    float x0 = 0.0f;
    for (uint32_t k = 0u; k < args.top_k; ++k) {
        x0 += wts[p_base + k] * h_bits2f(eo[(p_base + k) * H + c]);
    }
    const float h1 = (pos >= 1u) ? mst[0u * H + c] : 0.0f;
    const float h2 = (pos >= 2u) ? mst[1u * H + c] : 0.0f;
    const float h3 = (pos >= 3u) ? mst[2u * H + c] : 0.0f;
    const float pm = (x0 * cw[3] + h1 * cw[2] + h2 * cw[1] + h3 * cw[0] + x0) * rsqrtf(5.0f);
    mst[0u * H + c] = x0;
    mst[1u * H + c] = h1;
    mst[2u * H + c] = h2;

    const uint64_t idx = static_cast<uint64_t>(b) * H + c;
    reinterpret_cast<G_PTR(float)>(args.hidden_va)[idx] = reinterpret_cast<G_CPTR(float)>(args.residual_va)[idx] + pm;
}

// ---------------------------------------------------------------------------
// 11. Infinity Cache L3 Multi-Query Decode Split-KV (Shared-Prefix c=4..8 & DSpark K=2..4)
//     grid=(num_kv_heads=8, num_splits, 1), block=(96=3*32, 1, 1)
// ---------------------------------------------------------------------------
template <int Mask>
__device__ __forceinline__ float decode_l3_dpp_row_xor_f32(float v) {
    return __builtin_bit_cast(
        float,
        __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x160 + Mask, 0xF, 0xF, false));
}

template <int Mask>
__device__ __forceinline__ int decode_l3_dpp_row_xor_i32(int v) {
    return __builtin_amdgcn_update_dpp(0, v, 0x160 + Mask, 0xF, 0xF, false);
}

template <int N>
__device__ __forceinline__ void decode_l3_wave_sum_batch(float* d) {
    #pragma unroll
    for (int i = 0; i < N; ++i) d[i] += decode_l3_dpp_row_xor_f32<1>(d[i]);
    #pragma unroll
    for (int i = 0; i < N; ++i) d[i] += decode_l3_dpp_row_xor_f32<2>(d[i]);
    #pragma unroll
    for (int i = 0; i < N; ++i) d[i] += decode_l3_dpp_row_xor_f32<4>(d[i]);
    #pragma unroll
    for (int i = 0; i < N; ++i) d[i] += decode_l3_dpp_row_xor_f32<8>(d[i]);
    float sw[N];
    #pragma unroll
    for (int i = 0; i < N; ++i) sw[i] = shfl_xor_f32<16>(d[i]);
    #pragma unroll
    for (int i = 0; i < N; ++i) d[i] += sw[i];
}

template <int N>
__device__ __forceinline__ void decode_l3_i8_dot_batch(
    const int32_t* q_i8x4,
    const float* q_sc_g,
    const float* q_fsum_g,
    int32_t k_i8x4,
    float k_sc,
    float k_zp,
    float* out_dot) {
    int gd[N];
    #pragma unroll
    for (int i = 0; i < N; ++i) gd[i] = sdot4_i8(q_i8x4[i], k_i8x4, 0);
    #pragma unroll
    for (int i = 0; i < N; ++i) gd[i] += decode_l3_dpp_row_xor_i32<1>(gd[i]);
    #pragma unroll
    for (int i = 0; i < N; ++i) gd[i] += decode_l3_dpp_row_xor_i32<2>(gd[i]);
    #pragma unroll
    for (int i = 0; i < N; ++i) gd[i] += decode_l3_dpp_row_xor_i32<4>(gd[i]);
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        out_dot[i] = fmaf(k_zp, q_fsum_g[i], (q_sc_g[i] * k_sc) * static_cast<float>(gd[i]));
    }
    #pragma unroll
    for (int i = 0; i < N; ++i) out_dot[i] += decode_l3_dpp_row_xor_f32<8>(out_dot[i]);
    float sw[N];
    #pragma unroll
    for (int i = 0; i < N; ++i) sw[i] = shfl_xor_f32<16>(out_dot[i]);
    #pragma unroll
    for (int i = 0; i < N; ++i) out_dot[i] += sw[i];
}

__device__ __forceinline__ float decode_l3_fp16_dot_qk(
    uint32_t q_p0,
    uint32_t q_p1,
    uint32_t kp0,
    uint32_t kp1) {
    float d_part = 0.0f;
    d_part = dot2_u32(q_p0, kp0, d_part);
    d_part = dot2_u32(q_p1, kp1, d_part);
    d_part += decode_l3_dpp_row_xor_f32<1>(d_part);
    d_part += decode_l3_dpp_row_xor_f32<2>(d_part);
    d_part += decode_l3_dpp_row_xor_f32<4>(d_part);
    d_part += decode_l3_dpp_row_xor_f32<8>(d_part);
    return d_part + shfl_xor_f32<16>(d_part);
}

__device__ __forceinline__ float decode_l3_i8_dot_qk(
    int32_t q_i8x4,
    float q_sc_g,
    float q_fsum_g,
    int32_t k_i8x4,
    float k_sc,
    float k_zp) {
    int g_dot = sdot4_i8(q_i8x4, k_i8x4, 0);
    g_dot += decode_l3_dpp_row_xor_i32<1>(g_dot);
    g_dot += decode_l3_dpp_row_xor_i32<2>(g_dot);
    g_dot += decode_l3_dpp_row_xor_i32<4>(g_dot);
    float g_val = fmaf(k_zp, q_fsum_g, (q_sc_g * k_sc) * static_cast<float>(g_dot));
    g_val += decode_l3_dpp_row_xor_f32<8>(g_val);
    return g_val + shfl_xor_f32<16>(g_val);
}

template <int MaxQ>
__device__ __forceinline__ float decode_l3_rel_score(
    float dot_qk,
    float attn_scale_l2,
    bool check_rel,
    uint32_t pos_b,
    uint32_t p,
    uint32_t g,
    uint32_t lane,
    uint32_t d_rel,
    uint32_t rel_extent,
    const uint32_t (&sRel)[3][MaxQ][8],
    G_CPTR(uint32_t) rel_proj_u32,
    int b) {
    float score_l2 = dot_qk * attn_scale_l2;
    if (check_rel) {
        const uint32_t dist = pos_b - p;
        if (dist < rel_extent) {
            float rb_part = 0.0f;
            if (lane < (d_rel >> 1)) {
                const uint32_t r_w = sRel[g][b][lane];
                const uint32_t p_w = rel_proj_u32[static_cast<uint64_t>(dist) * (d_rel >> 1) + lane];
                rb_part = dot2_u32(r_w, p_w, 0.0f);
            }
            rb_part += decode_l3_dpp_row_xor_f32<1>(rb_part);
            rb_part += decode_l3_dpp_row_xor_f32<2>(rb_part);
            rb_part += decode_l3_dpp_row_xor_f32<4>(rb_part);
            const float rb = __builtin_bit_cast(float, readfirst_u32(__builtin_bit_cast(uint32_t, rb_part)));
            score_l2 = fmaf(rb, HIX2_LOG2E, score_l2);
        }
    }
    return score_l2;
}

template <int MaxQ>
__device__ __forceinline__ void decode_l3_update_query(
    float dot_qk,
    float attn_scale_l2,
    bool check_rel,
    uint32_t pos_b,
    uint32_t p,
    uint32_t g,
    uint32_t lane,
    uint32_t d_rel,
    uint32_t rel_extent,
    const uint32_t (&sRel)[3][MaxQ][8],
    G_CPTR(uint32_t) rel_proj_u32,
    int b,
    float vf0,
    float vf1,
    float vf2,
    float vf3,
    float& m_max,
    float& l_sum,
    float& o0,
    float& o1,
    float& o2,
    float& o3) {
    const float score_l2 = decode_l3_rel_score<MaxQ>(
        dot_qk, attn_scale_l2, check_rel, pos_b, p, g, lane, d_rel, rel_extent, sRel, rel_proj_u32, b);
    const float new_m = fmaxf(m_max, score_l2);
    const float alpha = hw_exp2_f32(m_max - new_m);
    const float pv = hw_exp2_f32(score_l2 - new_m);
    l_sum = l_sum * alpha + pv;
    o0 = fmaf(o0, alpha, pv * vf0);
    o1 = fmaf(o1, alpha, pv * vf1);
    o2 = fmaf(o2, alpha, pv * vf2);
    o3 = fmaf(o3, alpha, pv * vf3);
    m_max = new_m;
}

template <bool IsFp16, int MaxQ>
__device__ __forceinline__ void decode_l3_phase_a_token(
    const uint32_t* sK,
    const uint32_t* sV,
    uint32_t t,
    uint32_t mq,
    uint32_t lane,
    uint32_t g_idx,
    uint32_t g,
    uint32_t p,
    uint32_t win,
    bool all_vis_blk,
    bool check_rel,
    uint32_t d_rel,
    uint32_t rel_extent,
    float attn_scale_l2,
    const uint32_t (&sRel)[3][MaxQ][8],
    G_CPTR(uint32_t) rel_proj_u32,
    const uint32_t* pos_reg,
    const uint32_t* q_p0,
    const uint32_t* q_p1,
    const int32_t* q_i8x4,
    const float* q_sc_g,
    const float* q_fsum_g,
    float* m_max,
    float* l_sum,
    float* o0,
    float* o1,
    float* o2,
    float* o3) {
    float dot_qk[MaxQ];
    if constexpr (IsFp16) {
        const uint2 ku = *reinterpret_cast<const uint2*>(&sK[t * 64u + lane * 2u]);
        #pragma unroll
        for (int b = 0; b < MaxQ; ++b) {
            if (static_cast<uint32_t>(b) < mq) {
                float dp = dot2_u32(q_p0[b], ku.x, 0.0f);
                dot_qk[b] = dot2_u32(q_p1[b], ku.y, dp);
            } else {
                dot_qk[b] = 0.0f;
            }
        }
        if constexpr (MaxQ == 4) {
            if (mq <= 2u) {
                decode_l3_wave_sum_batch<2>(dot_qk);
            } else if (mq == 3u) {
                decode_l3_wave_sum_batch<3>(dot_qk);
            } else {
                decode_l3_wave_sum_batch<4>(dot_qk);
            }
        } else {
            decode_l3_wave_sum_batch<MaxQ>(dot_qk);
        }
    } else {
        const int32_t k_i8x4 = static_cast<int32_t>(sK[t * 36u + lane]);
        float k_sc, k_zp;
        unpack_h2_word(sK[t * 36u + 32u + g_idx], k_sc, k_zp);
        if constexpr (MaxQ == 4) {
            if (mq <= 2u) {
                decode_l3_i8_dot_batch<2>(q_i8x4, q_sc_g, q_fsum_g, k_i8x4, k_sc, k_zp, dot_qk);
            } else if (mq == 3u) {
                decode_l3_i8_dot_batch<3>(q_i8x4, q_sc_g, q_fsum_g, k_i8x4, k_sc, k_zp, dot_qk);
            } else {
                decode_l3_i8_dot_batch<4>(q_i8x4, q_sc_g, q_fsum_g, k_i8x4, k_sc, k_zp, dot_qk);
            }
        } else {
            decode_l3_i8_dot_batch<MaxQ>(q_i8x4, q_sc_g, q_fsum_g, k_i8x4, k_sc, k_zp, dot_qk);
        }
    }

    float vf0, vf1, vf2, vf3;
    if constexpr (IsFp16) {
        const uint2 vu = *reinterpret_cast<const uint2*>(&sV[t * 64u + lane * 2u]);
        vf0 = h_bits2f(static_cast<uint16_t>(vu.x & 0xFFFFu));
        vf1 = h_bits2f(static_cast<uint16_t>(vu.x >> 16));
        vf2 = h_bits2f(static_cast<uint16_t>(vu.y & 0xFFFFu));
        vf3 = h_bits2f(static_cast<uint16_t>(vu.y >> 16));
    } else {
        const uint32_t v_i8x4 = sV[t * 36u + lane];
        float v_sc, v_zp;
        unpack_h2_word(sV[t * 36u + 32u + g_idx], v_sc, v_zp);
        vf0 = static_cast<float>(static_cast<int8_t>(v_i8x4 & 0xFFu)) * v_sc + v_zp;
        vf1 = static_cast<float>(static_cast<int8_t>((v_i8x4 >> 8) & 0xFFu)) * v_sc + v_zp;
        vf2 = static_cast<float>(static_cast<int8_t>((v_i8x4 >> 16) & 0xFFu)) * v_sc + v_zp;
        vf3 = static_cast<float>(static_cast<int8_t>((v_i8x4 >> 24) & 0xFFu)) * v_sc + v_zp;
    }

    #pragma unroll
    for (int b = 0; b < MaxQ; ++b) {
        if (static_cast<uint32_t>(b) >= mq) break;
        const uint32_t pos_b = (!all_vis_blk || check_rel) ? pos_reg[b] : 0u;
        if (!all_vis_blk) {
            const uint32_t lo_b = (win > 0u && pos_b >= win) ? (pos_b - win + 1u) : 0u;
            if (p < lo_b || p > pos_b) continue;
        }
        decode_l3_update_query<MaxQ>(
            dot_qk[b], attn_scale_l2, check_rel, pos_b, p, g, lane, d_rel, rel_extent,
            sRel, rel_proj_u32, b, vf0, vf1, vf2, vf3,
            m_max[b], l_sum[b], o0[b], o1[b], o2[b], o3[b]);
    }
}

template <bool IsFp16, int MaxQ>
__device__ __forceinline__ void decode_l3_mq_split_impl(const Hix2DecodeL3MqSplitArgs& args) {
    constexpr uint32_t kKvWords = IsFp16 ? 64u : 36u;
    __shared__ __attribute__((aligned(16))) uint32_t sK[16u * kKvWords];
    __shared__ __attribute__((aligned(16))) uint32_t sV[16u * kKvWords];
    __shared__ uint32_t sRel[3][MaxQ][8];

    const uint32_t kv_h = static_cast<uint32_t>(blockIdx.x);
    const uint32_t s_idx = static_cast<uint32_t>(blockIdx.y);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    if (kv_h >= args.num_kv_heads || s_idx >= args.num_splits) return;

    const uint32_t mq = (args.m_queries < static_cast<uint32_t>(MaxQ)) ? args.m_queries : static_cast<uint32_t>(MaxQ);
    G_CPTR(uint32_t) seq_pos_ptr = reinterpret_cast<G_CPTR(uint32_t)>(args.seq_pos_va);
    G_CPTR(uint32_t) seq_ids_ptr = reinterpret_cast<G_CPTR(uint32_t)>(args.seq_ids_va);

    const uint32_t g = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t groups = args.num_heads / args.num_kv_heads;
    const uint32_t q_h = kv_h * groups + g;
    const uint32_t nkv = args.num_kv_heads;
    const uint32_t win = args.window;
    const uint32_t blk_sz = args.block_size; // 16

    G_CPTR(uint16_t) q_raw = reinterpret_cast<G_CPTR(uint16_t)>(args.q_raw_va);
    G_CPTR(float) q_scale = reinterpret_cast<G_CPTR(float)>(args.q_scale_va);
    G_CPTR(uint16_t) rel_raw = reinterpret_cast<G_CPTR(uint16_t)>(args.rel_raw_va);
    G_CPTR(float) rel_scale = reinterpret_cast<G_CPTR(float)>(args.rel_scale_va);
    G_CPTR(uint32_t) rel_proj_u32 = reinterpret_cast<G_CPTR(uint32_t)>(args.rel_proj_t_va);
    G_CPTR(uint32_t) blk_tbl_base = reinterpret_cast<G_CPTR(uint32_t)>(args.block_table_va);
    const uint64_t kv_pool_va = args.kv_pool_va;

    uint32_t pos_reg[MaxQ];
    uint32_t q_p0[MaxQ], q_p1[MaxQ];
    int32_t q_i8x4[MaxQ];
    float q_sc_g[MaxQ], q_fsum_g[MaxQ];
    float m_max[MaxQ], l_sum[MaxQ], o0[MaxQ], o1[MaxQ], o2[MaxQ], o3[MaxQ];

    uint32_t max_pos = 0u;
    uint32_t min_pos = 0xFFFFFFFFu;
    uint32_t max_lo = 0u;
    #pragma unroll
    for (int b = 0; b < MaxQ; ++b) {
        pos_reg[b] = 0u;
        q_p0[b] = 0u;
        q_p1[b] = 0u;
        q_i8x4[b] = 0;
        q_sc_g[b] = 0.0f;
        q_fsum_g[b] = 0.0f;
        m_max[b] = -1.0e30f;
        l_sum[b] = 0.0f;
        o0[b] = 0.0f;
        o1[b] = 0.0f;
        o2[b] = 0.0f;
        o3[b] = 0.0f;
        if (static_cast<uint32_t>(b) < mq) {
            const uint32_t pos_b = readfirst_u32(seq_pos_ptr[b]);
            pos_reg[b] = pos_b;
            if (pos_b > max_pos) max_pos = pos_b;
            if (pos_b < min_pos) min_pos = pos_b;
            const uint32_t lo_b = (win > 0u && pos_b >= win) ? (pos_b - win + 1u) : 0u;
            if (lo_b > max_lo) max_lo = lo_b;
            if (q_h < args.num_heads) {
                const float tau = (win == 0u)
                    ? (1.0f + args.log_alpha * logf(fmaxf(static_cast<float>(pos_b + 1u) / args.log_n_floor, 1.0f)))
                    : 1.0f;
                const uint64_t q_off = (static_cast<uint64_t>(b) * args.num_heads + q_h) * args.head_dim + lane * 4u;
                const uint64_t qs_off = static_cast<uint64_t>(q_h) * args.head_dim + lane * 4u;
                float qf[4];
                float q_sq = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    qf[i] = h_bits2f(q_raw[q_off + i]) * q_scale[qs_off + i];
                    q_sq += qf[i] * qf[i];
                }
                const float q_clip_mul = fminf(1.0f, args.qk_clip / (sqrtf(wave_sum(q_sq)) + 1.0e-6f));
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float y = round_f16_f(qf[i] * q_clip_mul);
                    if (win == 0u) y = round_f16_f(y * tau);
                    qf[i] = y;
                }
                if constexpr (IsFp16) {
                    q_p0[b] = pack_h2_bits(qf[0], qf[1]);
                    q_p1[b] = pack_h2_bits(qf[2], qf[3]);
                } else {
                    const float amax = __builtin_bit_cast(float, group8_absmax_and_sum(qf[0], qf[1], qf[2], qf[3], q_fsum_g[b]));
                    q_sc_g[b] = amax * (1.0f / 127.0f);
                    const float q_inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    q_i8x4[b] = quant_pack_q4(qf[0], qf[1], qf[2], qf[3], q_inv);
                }

                const uint64_t r_off = (static_cast<uint64_t>(b) * args.num_heads + q_h) * args.d_rel;
                const uint64_t rs_off = static_cast<uint64_t>(q_h) * args.d_rel;
                const float rv = (lane < args.d_rel) ? (h_bits2f(rel_raw[r_off + lane]) * rel_scale[rs_off + lane]) : 0.0f;
                const float r_clip_mul = fminf(1.0f, args.rel_clip / (sqrtf(wave_sum(rv * rv)) + 1.0e-6f));
                float rv_norm = (lane < args.d_rel) ? round_f16_f(rv * r_clip_mul) : 0.0f;
                if (win == 0u && lane < args.d_rel) rv_norm = round_f16_f(rv_norm * tau);
                const float rv_hi = shfl_xor_f32<1>(rv_norm);
                if ((lane & 1u) == 0u && (lane >> 1) < 8u) {
                    sRel[g][b][lane >> 1] = pack_h2_bits(rv_norm, rv_hi);
                }
            }
        }
    }
    __syncthreads();

    const uint32_t chunk_lo = args.base_lo + s_idx * args.split_kv;
    const uint32_t chunk_hi = chunk_lo + args.split_kv;
    const uint32_t rec_bytes = IsFp16 ? (kHeadDim * 2u) : kRecBytesI8;
    const uint32_t slot_stride = nkv * 2u * rec_bytes;
    const uint64_t head_off_b = static_cast<uint64_t>(kv_h) * 2u * rec_bytes;
    const uint64_t blk_stride = static_cast<uint64_t>(blk_sz) * slot_stride;
    const uint32_t g_idx = lane >> 3;
    const float attn_scale_l2 = rsqrtf(static_cast<float>(args.head_dim)) * HIX2_LOG2E;

    const uint32_t shared_end_raw = (args.shared_prefix_tokens < (max_pos + 1u)) ? args.shared_prefix_tokens : (max_pos + 1u);
    const uint32_t shared_end = (shared_end_raw < chunk_hi) ? shared_end_raw : chunk_hi;
    const uint32_t sid0 = readfirst_u32(seq_ids_ptr[0]);
    G_CPTR(uint32_t) blk_tbl_0 = blk_tbl_base + static_cast<uint64_t>(sid0) * args.max_l_blocks;

    // Phase A: Cooperative 16-token block loads into LDS reused across all m_queries in L3/LDS
    for (uint32_t blk_start = chunk_lo; blk_start < shared_end; blk_start += 16u) {
        const uint32_t eff_p = (win > 0u) ? (blk_start & (win - 1u)) : blk_start;
        const uint32_t phys_blk = readfirst_u32(blk_tbl_0[eff_p >> 4]);
        const uint64_t blk_va = kv_pool_va + head_off_b + static_cast<uint64_t>(phys_blk) * blk_stride;
        G_CPTR(uint8_t) bk_ptr = reinterpret_cast<G_CPTR(uint8_t)>(blk_va);
        G_CPTR(uint8_t) bv_ptr = reinterpret_cast<G_CPTR(uint8_t)>(blk_va + rec_bytes);

        if constexpr (IsFp16) {
            for (uint32_t i = tid; i < 256u; i += 96u) {
                const uint32_t sl = i >> 4;
                const uint32_t c4 = i & 15u;
                const uint32_t boff = sl * slot_stride + c4 * 16u;
                *reinterpret_cast<uint4*>(&sK[sl * 64u + c4 * 4u]) = *reinterpret_cast<G_CPTR(uint4)>(bk_ptr + boff);
                *reinterpret_cast<uint4*>(&sV[sl * 64u + c4 * 4u]) = *reinterpret_cast<G_CPTR(uint4)>(bv_ptr + boff);
            }
        } else {
            {
                const uint32_t sl = tid >> 3;
                const uint32_t c4 = tid & 7u;
                const uint32_t boff = sl * slot_stride + c4 * 16u;
                *reinterpret_cast<uint4*>(&sK[sl * 36u + c4 * 4u]) = *reinterpret_cast<G_CPTR(uint4)>(bk_ptr + boff);
                *reinterpret_cast<uint4*>(&sV[sl * 36u + c4 * 4u]) = *reinterpret_cast<G_CPTR(uint4)>(bv_ptr + boff);
            }
            if (tid < 32u) {
                const uint32_t i = tid + 96u;
                const uint32_t sl = i >> 3;
                const uint32_t c4 = i & 7u;
                const uint32_t boff = sl * slot_stride + c4 * 16u;
                *reinterpret_cast<uint4*>(&sK[sl * 36u + c4 * 4u]) = *reinterpret_cast<G_CPTR(uint4)>(bk_ptr + boff);
                *reinterpret_cast<uint4*>(&sV[sl * 36u + c4 * 4u]) = *reinterpret_cast<G_CPTR(uint4)>(bv_ptr + boff);
            } else if (tid < 48u) {
                const uint32_t sl = tid - 32u;
                const uint32_t boff = sl * slot_stride + 128u;
                *reinterpret_cast<uint4*>(&sK[sl * 36u + 32u]) = *reinterpret_cast<G_CPTR(uint4)>(bk_ptr + boff);
                *reinterpret_cast<uint4*>(&sV[sl * 36u + 32u]) = *reinterpret_cast<G_CPTR(uint4)>(bv_ptr + boff);
            }
        }
        __syncthreads();

        const uint32_t t_lim = ((shared_end - blk_start) < 16u) ? (shared_end - blk_start) : 16u;
        const bool all_vis_blk = (win == 0u || blk_start >= max_lo) && (blk_start + t_lim <= min_pos + 1u);
        const bool check_rel = (blk_start + t_lim + args.rel_extent > min_pos + 1u);
        #pragma unroll 1
        for (uint32_t t = 0u; t < t_lim; ++t) {
            const uint32_t p = blk_start + t;
            decode_l3_phase_a_token<IsFp16, MaxQ>(
                sK, sV, t, mq, lane, g_idx, g, p, win, all_vis_blk, check_rel,
                args.d_rel, args.rel_extent, attn_scale_l2, sRel, rel_proj_u32, pos_reg,
                q_p0, q_p1, q_i8x4, q_sc_g, q_fsum_g, m_max, l_sum, o0, o1, o2, o3);
        }
        __syncthreads();
    }

    // Phase B: Private unshared tail tokens [max(chunk_lo, shared_prefix_tokens) .. min(chunk_hi, pos_b + 1))
    const uint32_t priv_lo_split = (chunk_lo > args.shared_prefix_tokens) ? chunk_lo : args.shared_prefix_tokens;
    if (priv_lo_split < chunk_hi && max_pos >= args.shared_prefix_tokens) {
        #pragma unroll
        for (int b = 0; b < MaxQ; ++b) {
            if (static_cast<uint32_t>(b) >= mq) break;
            const uint32_t pos_b = pos_reg[b];
            const uint32_t lo_b = (win > 0u && pos_b >= win) ? (pos_b - win + 1u) : 0u;
            const uint32_t p_lo = (priv_lo_split > lo_b) ? priv_lo_split : lo_b;
            const uint32_t p_hi = ((pos_b + 1u) < chunk_hi) ? (pos_b + 1u) : chunk_hi;
            if (p_lo >= p_hi) continue;

            const uint32_t sid_b = readfirst_u32(seq_ids_ptr[b]);
            G_CPTR(uint32_t) blk_tbl_b = blk_tbl_base + static_cast<uint64_t>(sid_b) * args.max_l_blocks;
            for (uint32_t p = p_lo; p < p_hi; ++p) {
                const uint32_t eff_p = (win > 0u) ? (p & (win - 1u)) : p;
                const uint32_t phys_blk = readfirst_u32(blk_tbl_b[eff_p >> 4]);
                const uint32_t slot = eff_p & 15u;
                const uint64_t k_off = head_off_b + (static_cast<uint64_t>(phys_blk) * blk_sz + slot) * slot_stride;
                G_CPTR(uint8_t) kp_ptr = reinterpret_cast<G_CPTR(uint8_t)>(kv_pool_va + k_off);
                G_CPTR(uint8_t) vp_ptr = reinterpret_cast<G_CPTR(uint8_t)>(kv_pool_va + k_off + rec_bytes);

                float dot_qk;
                float vf0, vf1, vf2, vf3;
                if constexpr (IsFp16) {
                    const uint2 ku = *reinterpret_cast<G_CPTR(uint2)>(kp_ptr + lane * 8u);
                    const uint2 vu = *reinterpret_cast<G_CPTR(uint2)>(vp_ptr + lane * 8u);
                    dot_qk = decode_l3_fp16_dot_qk(q_p0[b], q_p1[b], ku.x, ku.y);
                    vf0 = h_bits2f(static_cast<uint16_t>(vu.x & 0xFFFFu));
                    vf1 = h_bits2f(static_cast<uint16_t>(vu.x >> 16));
                    vf2 = h_bits2f(static_cast<uint16_t>(vu.y & 0xFFFFu));
                    vf3 = h_bits2f(static_cast<uint16_t>(vu.y >> 16));
                } else {
                    const int32_t k_i8x4 = static_cast<int32_t>(*reinterpret_cast<G_CPTR(uint32_t)>(kp_ptr + lane * 4u));
                    float k_sc, k_zp;
                    unpack_h2_word(*reinterpret_cast<G_CPTR(uint32_t)>(kp_ptr + kHeadDim + g_idx * 4u), k_sc, k_zp);
                    dot_qk = decode_l3_i8_dot_qk(q_i8x4[b], q_sc_g[b], q_fsum_g[b], k_i8x4, k_sc, k_zp);
                    const uint32_t v_i8x4 = *reinterpret_cast<G_CPTR(uint32_t)>(vp_ptr + lane * 4u);
                    float v_sc, v_zp;
                    unpack_h2_word(*reinterpret_cast<G_CPTR(uint32_t)>(vp_ptr + kHeadDim + g_idx * 4u), v_sc, v_zp);
                    vf0 = static_cast<float>(static_cast<int8_t>(v_i8x4 & 0xFFu)) * v_sc + v_zp;
                    vf1 = static_cast<float>(static_cast<int8_t>((v_i8x4 >> 8) & 0xFFu)) * v_sc + v_zp;
                    vf2 = static_cast<float>(static_cast<int8_t>((v_i8x4 >> 16) & 0xFFu)) * v_sc + v_zp;
                    vf3 = static_cast<float>(static_cast<int8_t>((v_i8x4 >> 24) & 0xFFu)) * v_sc + v_zp;
                }

                decode_l3_update_query<MaxQ>(
                    dot_qk, attn_scale_l2, true, pos_b, p, g, lane, args.d_rel, args.rel_extent,
                    sRel, rel_proj_u32, b, vf0, vf1, vf2, vf3,
                    m_max[b], l_sum[b], o0[b], o1[b], o2[b], o3[b]);
            }
        }
    }

    // Write per-query split accumulators using normal cached global stores so reduce hits L2/Infinity Cache
    if (q_h < args.num_heads) {
        G_PTR(float) split_m = reinterpret_cast<G_PTR(float)>(args.split_m_va);
        G_PTR(float) split_l = reinterpret_cast<G_PTR(float)>(args.split_l_va);
        G_PTR(float) split_o = reinterpret_cast<G_PTR(float)>(args.split_o_va);
        #pragma unroll
        for (int b = 0; b < MaxQ; ++b) {
            if (static_cast<uint32_t>(b) >= mq) break;
            const uint64_t split_slot = (static_cast<uint64_t>(b) * args.num_heads + q_h) * args.max_splits + s_idx;
            if (lane == 0u) {
                split_m[split_slot] = (l_sum[b] > 0.0f) ? (m_max[b] * kLn2) : -1.0e30f;
                split_l[split_slot] = l_sum[b];
            }
            *reinterpret_cast<G_PTR(f32x4)>(split_o + split_slot * kHeadDim + lane * 4u) = f32x4{o0[b], o1[b], o2[b], o3[b]};
        }
    }
}

extern "C" __global__ __launch_bounds__(96, 6)
void hix2_decode_l3_mq4_fp16(Hix2DecodeL3MqSplitArgs args) {
    decode_l3_mq_split_impl<true, 4>(args);
}

extern "C" __global__ __launch_bounds__(96, 6)
void hix2_decode_l3_mq4_i8(Hix2DecodeL3MqSplitArgs args) {
    decode_l3_mq_split_impl<false, 4>(args);
}

extern "C" __global__ __launch_bounds__(96, 3)
void hix2_decode_l3_mq8_fp16(Hix2DecodeL3MqSplitArgs args) {
    decode_l3_mq_split_impl<true, 8>(args);
}

extern "C" __global__ __launch_bounds__(96, 3)
void hix2_decode_l3_mq8_i8(Hix2DecodeL3MqSplitArgs args) {
    decode_l3_mq_split_impl<false, 8>(args);
}
