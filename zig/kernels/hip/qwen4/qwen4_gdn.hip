#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_conv2d.h"
#include "hix2_hi2_v5.h"
#include "hix2_qwen4.h"

#define block_sum_128 hix2_block_sum_128_f32

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_gdn_conv_silu_f16(Hix2Qwen4GdnConvSiluArgs args) {
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (c >= args.channels || args.kernel_size != 4u) return;

    const uint32_t C = args.channels;
    const uint32_t M = args.m_tokens;
    G_PTR(uint16_t) qkv = reinterpret_cast<G_PTR(uint16_t)>(args.qkv_io_va);
    G_CPTR(uint16_t) cw = reinterpret_cast<G_CPTR(uint16_t)>(args.conv_w_va) + static_cast<uint64_t>(c) * 4u;
    G_PTR(uint16_t) st = reinterpret_cast<G_PTR(uint16_t)>(args.conv_state_io_va) + static_cast<uint64_t>(c) * 3u;

    const float w0 = hix2_h_bits2f(cw[0]);
    const float w1 = hix2_h_bits2f(cw[1]);
    const float w2 = hix2_h_bits2f(cw[2]);
    const float w3 = hix2_h_bits2f(cw[3]);

    uint16_t h0 = st[0];
    uint16_t h1 = st[1];
    uint16_t h2 = st[2];

    for (uint32_t t = 0u; t < M; ++t) {
        const uint64_t idx = static_cast<uint64_t>(t) * C + c;
        const uint16_t x_b = qkv[idx];
        const float y = w0 * hix2_h_bits2f(h0) + w1 * hix2_h_bits2f(h1) +
                        w2 * hix2_h_bits2f(h2) + w3 * hix2_h_bits2f(x_b);
        h0 = h1;
        h1 = h2;
        h2 = x_b;
        const float act = y / (1.0f + expf(-y));
        qkv[idx] = hix2_f2h_bits(act);
    }

    if (args.update_state != 0u) {
        st[0] = h0;
        st[1] = h1;
        st[2] = h2;
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_gdn_conv_silu_banked_f16(Hix2Qwen4GdnConvSiluBankedArgs args) {
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (c >= args.channels || args.kernel_size != 4u || args.num_banks == 0u) return;

    const uint32_t C = args.channels;
    const uint32_t M = args.m_tokens;
    G_PTR(uint16_t) qkv = reinterpret_cast<G_PTR(uint16_t)>(args.qkv_io_va);
    G_CPTR(uint16_t) cw = reinterpret_cast<G_CPTR(uint16_t)>(args.conv_w_va) + static_cast<uint64_t>(c) * 4u;
    G_CPTR(uint16_t) st_init = reinterpret_cast<G_CPTR(uint16_t)>(args.conv_state_bank_vas[args.base_bank]) +
                               static_cast<uint64_t>(c) * 3u;

    const float w0 = hix2_h_bits2f(cw[0]);
    const float w1 = hix2_h_bits2f(cw[1]);
    const float w2 = hix2_h_bits2f(cw[2]);
    const float w3 = hix2_h_bits2f(cw[3]);

    uint16_t h0 = st_init[0];
    uint16_t h1 = st_init[1];
    uint16_t h2 = st_init[2];

    for (uint32_t t = 0u; t < M; ++t) {
        const uint64_t idx = static_cast<uint64_t>(t) * C + c;
        const uint16_t x_b = qkv[idx];
        const float y = w0 * hix2_h_bits2f(h0) + w1 * hix2_h_bits2f(h1) +
                        w2 * hix2_h_bits2f(h2) + w3 * hix2_h_bits2f(x_b);
        h0 = h1;
        h1 = h2;
        h2 = x_b;
        const float act = y / (1.0f + expf(-y));
        qkv[idx] = hix2_f2h_bits(act);
        const uint32_t dst_bank = (args.base_bank + t) % args.num_banks;
        G_PTR(uint16_t) st_dst = reinterpret_cast<G_PTR(uint16_t)>(args.conv_state_bank_vas[dst_bank]) +
                                 static_cast<uint64_t>(c) * 3u;
        st_dst[0] = h0;
        st_dst[1] = h1;
        st_dst[2] = h2;
    }
}

extern "C" __global__ __launch_bounds__(128)
void hix2_qwen4_gdn_step_f32(Hix2Qwen4GdnStepArgs args) {
    const uint32_t hv = static_cast<uint32_t>(blockIdx.x);
    if (hv >= args.num_v_heads || args.head_dim != 128u) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_y[128];
    __shared__ float s_red[8];
    __shared__ float s_yred[4];

    const uint32_t hk = hv / (args.num_v_heads / args.num_k_heads);
    const uint32_t k_off = args.num_k_heads * 128u;
    const uint32_t v_off = 2u * k_off;
    const uint32_t qkv_stride = v_off + args.num_v_heads * 128u;
    const uint32_t z_stride = args.num_v_heads * 128u;

    G_CPTR(uint16_t) qkv_base = reinterpret_cast<G_CPTR(uint16_t)>(args.qkv_va);
    G_CPTR(uint16_t) z_base = reinterpret_cast<G_CPTR(uint16_t)>(args.z_va);
    G_CPTR(uint16_t) a_base = reinterpret_cast<G_CPTR(uint16_t)>(args.a_va);
    G_CPTR(uint16_t) b_base = reinterpret_cast<G_CPTR(uint16_t)>(args.b_va);
    G_CPTR(float) a_log_p = reinterpret_cast<G_CPTR(float)>(args.a_log_va);
    G_CPTR(uint16_t) dt_bias_p = reinterpret_cast<G_CPTR(uint16_t)>(args.dt_bias_va);
    G_CPTR(uint16_t) norm_w_p = reinterpret_cast<G_CPTR(uint16_t)>(args.norm_w_va);
    G_PTR(float) state_base = reinterpret_cast<G_PTR(float)>(args.state_io_va) +
                              static_cast<uint64_t>(hv) * 128u * 128u;
    G_PTR(uint16_t) out_base = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);

    const float neg_exp_a_log = -expf(a_log_p[hv]);
    const float dt_b = hix2_h_bits2f(dt_bias_p[hv]);
    const float nw = hix2_h_bits2f(norm_w_p[tid]);

    for (uint32_t t = 0u; t < args.m_tokens; ++t) {
        G_CPTR(uint16_t) qkv_row = qkv_base + static_cast<uint64_t>(t) * qkv_stride;
        const float qf = hix2_h_bits2f(qkv_row[hk * 128u + tid]);
        const float kf = hix2_h_bits2f(qkv_row[k_off + hk * 128u + tid]);

        const float q_w = hix2_wave_sum_f32(qf * qf);
        const float k_w = hix2_wave_sum_f32(kf * kf);
        if (lane == 0) {
            s_red[wave] = q_w;
            s_red[4 + wave] = k_w;
        }
        __syncthreads();
        const float inv_q = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) + args.eps) * args.q_scale;
        const float inv_k = rsqrtf((s_red[4] + s_red[5] + s_red[6] + s_red[7]) + args.eps);
        s_q[tid] = qf * inv_q;
        s_k[tid] = kf * inv_k;
        __syncthreads();

        const float av = hix2_h_bits2f(a_base[static_cast<uint64_t>(t) * args.num_v_heads + hv]);
        const float bv = hix2_h_bits2f(b_base[static_cast<uint64_t>(t) * args.num_v_heads + hv]);
        const float x_dt = av + dt_b;
        const float sp = (x_dt > 20.0f) ? x_dt : log1pf(expf(x_dt));
        const float decay = expf(neg_exp_a_log * sp);
        const float beta = 1.0f / (1.0f + expf(-bv));

        const f32x4 k4 = *reinterpret_cast<const f32x4*>(&s_k[lane * 4]);
        const f32x4 q4 = *reinterpret_cast<const f32x4*>(&s_q[lane * 4]);
        G_CPTR(uint16_t) v_row = qkv_row + v_off + hv * 128u;

        for (int j = wave; j < 128; j += 4) {
            G_PTR(f32x4) s_ptr = reinterpret_cast<G_PTR(f32x4)>(state_base + static_cast<uint64_t>(j) * 128u) + lane;
            f32x4 s4 = *s_ptr;
            s4 *= decay;
            const float v_pred = hix2_wave_sum_f32(
                s4[0] * k4[0] + s4[1] * k4[1] + s4[2] * k4[2] + s4[3] * k4[3]);
            const float vj = hix2_h_bits2f(v_row[j]);
            const float delta = beta * (vj - v_pred);
            s4 += delta * k4;
            if (args.update_state != 0u) {
                *s_ptr = s4;
            }
            const float yj = hix2_wave_sum_f32(
                s4[0] * q4[0] + s4[1] * q4[1] + s4[2] * q4[2] + s4[3] * q4[3]);
            if (lane == 0) {
                s_y[j] = yj;
            }
        }
        __syncthreads();

        const float yv = s_y[tid];
        const float inv_rms_y = rsqrtf(block_sum_128(yv * yv, wave, lane, s_yred) / 128.0f + args.eps);
        // CRITICAL: GDN RMSNormGated uses plain weight (NO +1), gated by output_gate_type.
        const float normed = (yv * inv_rms_y) * nw;
        const float zv = hix2_h_bits2f(z_base[static_cast<uint64_t>(t) * z_stride + hv * 128u + tid]);
        const float sig_z = 1.0f / (1.0f + expf(-zv));
        const float gate = (args.output_gate_type == HIX2_QWEN4_OUTPUT_GATE_SILU) ? (zv * sig_z) : sig_z;
        out_base[static_cast<uint64_t>(t) * z_stride + hv * 128u + tid] = hix2_f2h_bits(normed * gate);
    }
}

__device__ __forceinline__ void hix2_qwen4_gdn_step_row_f32(
    f32x4& sr,
    uint32_t j,
    int lane,
    G_CPTR(uint16_t) v_row,
    G_PTR(float) y_row,
    f32x4 k4,
    f32x4 q4,
    float decay,
    float beta) {
    sr *= decay;
    const float v_pred = hix2_wave_sum_f32(
        sr[0] * k4[0] + sr[1] * k4[1] + sr[2] * k4[2] + sr[3] * k4[3]);
    const float vj = hix2_h_bits2f(v_row[j]);
    const float delta = beta * (vj - v_pred);
    sr += delta * k4;
    const float yj = hix2_wave_sum_f32(
        sr[0] * q4[0] + sr[1] * q4[1] + sr[2] * q4[2] + sr[3] * q4[3]);
    if (lane == 0) {
        y_row[j] = yj;
    }
}

struct GdnRecSmem {
    union {
        alignas(16) float s_tile[16][128];
        struct {
            alignas(16) float s_q[8][128];
            alignas(16) float s_k[8][128];
            alignas(16) float s_v[8][16];
            alignas(8) float2 s_db[8];
        };
    };
};

__device__ __forceinline__ float hix2_gdn_sum128_exact(float v0, float v1, float v2, float v3) {
    // Matches 4x wave32 hix2_wave_sum_f32 reduction across 4 quarters (0..31, 32..63, 64..95, 96..127).
    v0 += hix2_shfl_xor_f32<4>(v0); v1 += hix2_shfl_xor_f32<4>(v1);
    v2 += hix2_shfl_xor_f32<4>(v2); v3 += hix2_shfl_xor_f32<4>(v3);
    v0 += hix2_shfl_xor_f32<2>(v0); v1 += hix2_shfl_xor_f32<2>(v1);
    v2 += hix2_shfl_xor_f32<2>(v2); v3 += hix2_shfl_xor_f32<2>(v3);
    v0 += hix2_shfl_xor_f32<1>(v0); v1 += hix2_shfl_xor_f32<1>(v1);
    v2 += hix2_shfl_xor_f32<1>(v2); v3 += hix2_shfl_xor_f32<1>(v3);
    const float q = (v0 + v2) + (v1 + v3);
    const float q0 = __shfl(q, 0, 32);
    const float q1 = __shfl(q, 8, 32);
    const float q2 = __shfl(q, 16, 32);
    const float q3 = __shfl(q, 24, 32);
    return ((q0 + q1) + q2) + q3;
}

template <bool Banked>
__device__ __forceinline__ void hix2_qwen4_gdn_recurrence_tile_128_impl(
    uint32_t hv,
    uint32_t tile,
    uint32_t num_tiles,
    int tid,
    uint32_t m_tokens,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    uint32_t update_state,
    float eps,
    float q_scale,
    G_CPTR(uint16_t) qkv_base,
    G_CPTR(uint16_t) a_base,
    G_CPTR(uint16_t) b_base,
    G_CPTR(float) a_log_p,
    G_CPTR(uint16_t) dt_bias_p,
    G_PTR(float) state_base,
    const uint64_t* state_bank_vas,
    uint32_t base_bank,
    uint32_t num_banks,
    G_PTR(float) y_raw_base,
    GdnRecSmem& smem) {
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const uint32_t row_in_wave = static_cast<uint32_t>(lane) >> 3;
    const uint32_t k_grp = static_cast<uint32_t>(lane) & 7u;
    const uint32_t j_loc = static_cast<uint32_t>(wave) * 4u + row_in_wave;
    const uint32_t tile_rows = (num_tiles == 8u) ? 16u : ((tile < 8u) ? 11u : 10u);
    const uint32_t j_base = (num_tiles == 8u) ? (tile * 16u) : ((tile < 8u) ? (tile * 11u) : (88u + (tile - 8u) * 10u));
    const uint32_t j = j_base + j_loc;
    const uint32_t k_col_off = k_grp * 4u;

    const uint32_t hk = hv / (num_v_heads / num_k_heads);
    const uint32_t k_off = num_k_heads * 128u;
    const uint32_t v_off = 2u * k_off;
    const uint32_t qkv_stride = v_off + num_v_heads * 128u;

    const float neg_exp_a_log = -expf(a_log_p[hv]);
    const float dt_b = hix2_h_bits2f(dt_bias_p[hv]);

    // Coalesced state tile load through union smem.s_tile[16][128].
    G_PTR(float) state_tile = state_base + static_cast<uint64_t>(j_base) * 128u;
    for (uint32_t p = static_cast<uint32_t>(tid); p < tile_rows * 32u; p += 128u) {
        const uint32_t r = p >> 5;
        const uint32_t c4 = (p & 31u) * 4u;
        *reinterpret_cast<f32x4*>(&smem.s_tile[r][c4]) =
            *reinterpret_cast<G_CPTR(f32x4)>(state_tile + static_cast<uint64_t>(r) * 128u + c4);
    }
    __syncthreads();

    f32x4 s0 = { 0.0f, 0.0f, 0.0f, 0.0f };
    f32x4 s1 = { 0.0f, 0.0f, 0.0f, 0.0f };
    f32x4 s2 = { 0.0f, 0.0f, 0.0f, 0.0f };
    f32x4 s3 = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (j_loc < tile_rows) {
        const float* s_row_ptr = &smem.s_tile[j_loc][k_col_off];
        s0 = *reinterpret_cast<const f32x4*>(s_row_ptr + 0u);
        s1 = *reinterpret_cast<const f32x4*>(s_row_ptr + 32u);
        s2 = *reinterpret_cast<const f32x4*>(s_row_ptr + 64u);
        s3 = *reinterpret_cast<const f32x4*>(s_row_ptr + 96u);
    }
    __syncthreads();

    const uint32_t d0 = static_cast<uint32_t>(lane) * 4u;

    auto store_qk_v_token = [&](uint32_t tok_slot, uint2 q_u2, uint2 k_u2, uint16_t vh) {
        {
            float q0, q1, q2, q3;
            hix2_unpack_h2_word(q_u2.x, q0, q1);
            hix2_unpack_h2_word(q_u2.y, q2, q3);
            const float sq_q = hix2_gdn_sum128_exact(q0 * q0, q1 * q1, q2 * q2, q3 * q3);
            const float inv_q = rsqrtf(sq_q + eps) * q_scale;
            *reinterpret_cast<f32x4*>(&smem.s_q[tok_slot][d0]) =
                f32x4{ q0 * inv_q, q1 * inv_q, q2 * inv_q, q3 * inv_q };
        }
        {
            float k0, k1, k2, k3;
            hix2_unpack_h2_word(k_u2.x, k0, k1);
            hix2_unpack_h2_word(k_u2.y, k2, k3);
            const float sq_k = hix2_gdn_sum128_exact(k0 * k0, k1 * k1, k2 * k2, k3 * k3);
            const float inv_k = rsqrtf(sq_k + eps);
            *reinterpret_cast<f32x4*>(&smem.s_k[tok_slot][d0]) =
                f32x4{ k0 * inv_k, k1 * inv_k, k2 * inv_k, k3 * inv_k };
        }
        if (static_cast<uint32_t>(lane) < tile_rows) {
            smem.s_v[tok_slot][lane] = hix2_h_bits2f(vh);
        }
    };

    auto store_ab_packed = [&](uint32_t tok_slot, uint16_t ah, uint16_t bh) {
        const float av = hix2_h_bits2f(ah);
        const float bv = hix2_h_bits2f(bh);
        const float x_dt = av + dt_b;
        const float sp = (x_dt > 20.0f) ? x_dt : log1pf(expf(x_dt));
        smem.s_db[tok_slot] = make_float2(
            expf(neg_exp_a_log * sp), 1.0f / (1.0f + expf(-bv)));
    };

    for (uint32_t t0 = 0u; t0 < m_tokens; t0 += 8u) {
        const uint32_t rem = m_tokens - t0;
        const uint32_t u_cnt = (rem < 8u) ? rem : 8u;
        const uint32_t tw0 = t0 + static_cast<uint32_t>(wave);
        const uint32_t tw1 = t0 + 4u + static_cast<uint32_t>(wave);
        const bool has0 = (tw0 < m_tokens);
        const bool has1 = (rem > 4u) && (tw1 < m_tokens);

        uint2 q0_u2 = make_uint2(0u, 0u), k0_u2 = make_uint2(0u, 0u);
        uint2 q1_u2 = make_uint2(0u, 0u), k1_u2 = make_uint2(0u, 0u);
        uint16_t v0_h = 0u, v1_h = 0u;
        uint16_t a0_h = 0u, b0_h = 0u, a1_h = 0u, b1_h = 0u;

        // Issue global loads for both token halves back-to-back before normalizing into LDS.
        if (has0) {
            G_CPTR(uint16_t) qkv_row0 = qkv_base + static_cast<uint64_t>(tw0) * qkv_stride;
            q0_u2 = *reinterpret_cast<G_CPTR(uint2)>(qkv_row0 + hk * 128u + d0);
            k0_u2 = *reinterpret_cast<G_CPTR(uint2)>(qkv_row0 + k_off + hk * 128u + d0);
            if (static_cast<uint32_t>(lane) < tile_rows) {
                v0_h = qkv_row0[v_off + hv * 128u + j_base + static_cast<uint32_t>(lane)];
            }
            if (lane == 0) {
                a0_h = a_base[static_cast<uint64_t>(tw0) * num_v_heads + hv];
                b0_h = b_base[static_cast<uint64_t>(tw0) * num_v_heads + hv];
            }
        }
        if (has1) {
            G_CPTR(uint16_t) qkv_row1 = qkv_base + static_cast<uint64_t>(tw1) * qkv_stride;
            q1_u2 = *reinterpret_cast<G_CPTR(uint2)>(qkv_row1 + hk * 128u + d0);
            k1_u2 = *reinterpret_cast<G_CPTR(uint2)>(qkv_row1 + k_off + hk * 128u + d0);
            if (static_cast<uint32_t>(lane) < tile_rows) {
                v1_h = qkv_row1[v_off + hv * 128u + j_base + static_cast<uint32_t>(lane)];
            }
            if (lane == 0) {
                a1_h = a_base[static_cast<uint64_t>(tw1) * num_v_heads + hv];
                b1_h = b_base[static_cast<uint64_t>(tw1) * num_v_heads + hv];
            }
        }

        if (has0) {
            store_qk_v_token(static_cast<uint32_t>(wave), q0_u2, k0_u2, v0_h);
            if (lane == 0) store_ab_packed(static_cast<uint32_t>(wave), a0_h, b0_h);
        }
        if (has1) {
            store_qk_v_token(4u + static_cast<uint32_t>(wave), q1_u2, k1_u2, v1_h);
            if (lane == 0) store_ab_packed(4u + static_cast<uint32_t>(wave), a1_h, b1_h);
        }
        __syncthreads();

        if (j_loc < tile_rows) {
            G_PTR(float) y_ptr = y_raw_base + (static_cast<uint64_t>(t0) * num_v_heads + hv) * 128u + j;
            const uint64_t y_stride = static_cast<uint64_t>(num_v_heads) * 128u;
            #pragma nounroll
            for (uint32_t u = 0u; u < u_cnt; ++u) {
                const float2 db = smem.s_db[u];
                const float decay = db.x;
                const float beta = db.y;
                const float vj = smem.s_v[u][j_loc];
                const f32x4 k0 = *reinterpret_cast<const f32x4*>(&smem.s_k[u][k_col_off + 0u]);
                const f32x4 k1 = *reinterpret_cast<const f32x4*>(&smem.s_k[u][k_col_off + 32u]);
                const f32x4 k2 = *reinterpret_cast<const f32x4*>(&smem.s_k[u][k_col_off + 64u]);
                const f32x4 k3 = *reinterpret_cast<const f32x4*>(&smem.s_k[u][k_col_off + 96u]);
                s0 *= decay;
                s1 *= decay;
                s2 *= decay;
                s3 *= decay;
                float vp = ((s0[0] * k0[0] + s0[1] * k0[1] + s0[2] * k0[2] + s0[3] * k0[3]) +
                            (s2[0] * k2[0] + s2[1] * k2[1] + s2[2] * k2[2] + s2[3] * k2[3])) +
                           ((s1[0] * k1[0] + s1[1] * k1[1] + s1[2] * k1[2] + s1[3] * k1[3]) +
                            (s3[0] * k3[0] + s3[1] * k3[1] + s3[2] * k3[2] + s3[3] * k3[3]));
                vp += hix2_shfl_xor_f32<4>(vp);
                vp += hix2_shfl_xor_f32<2>(vp);
                vp += hix2_shfl_xor_f32<1>(vp);
                const float delta = beta * (vj - vp);
                s0 += delta * k0;
                s1 += delta * k1;
                s2 += delta * k2;
                s3 += delta * k3;
                __builtin_amdgcn_sched_barrier(0);

                if constexpr (Banked) {
                    const uint32_t dst_bank = (base_bank + t0 + u) % num_banks;
                    G_PTR(float) dst_b = reinterpret_cast<G_PTR(float)>(state_bank_vas[dst_bank]) +
                                         (static_cast<uint64_t>(hv) * 128u + j) * 128u + k_col_off;
                    *reinterpret_cast<G_PTR(f32x4)>(dst_b + 0u) = s0;
                    *reinterpret_cast<G_PTR(f32x4)>(dst_b + 32u) = s1;
                    *reinterpret_cast<G_PTR(f32x4)>(dst_b + 64u) = s2;
                    *reinterpret_cast<G_PTR(f32x4)>(dst_b + 96u) = s3;
                }

                float y = 0.0f;
                {
                    const f32x4 q0 = *reinterpret_cast<const f32x4*>(&smem.s_q[u][k_col_off + 0u]);
                    const f32x4 q2 = *reinterpret_cast<const f32x4*>(&smem.s_q[u][k_col_off + 64u]);
                    y = (s0[0] * q0[0] + s0[1] * q0[1] + s0[2] * q0[2] + s0[3] * q0[3]) +
                        (s2[0] * q2[0] + s2[1] * q2[1] + s2[2] * q2[2] + s2[3] * q2[3]);
                }
                {
                    const f32x4 q1 = *reinterpret_cast<const f32x4*>(&smem.s_q[u][k_col_off + 32u]);
                    const f32x4 q3 = *reinterpret_cast<const f32x4*>(&smem.s_q[u][k_col_off + 96u]);
                    y += (s1[0] * q1[0] + s1[1] * q1[1] + s1[2] * q1[2] + s1[3] * q1[3]) +
                         (s3[0] * q3[0] + s3[1] * q3[1] + s3[2] * q3[2] + s3[3] * q3[3]);
                }
                y += hix2_shfl_xor_f32<4>(y);
                y += hix2_shfl_xor_f32<2>(y);
                y += hix2_shfl_xor_f32<1>(y);
                if (k_grp == 0u) {
                    *y_ptr = y;
                }
                y_ptr += y_stride;
            }
        }
        if (t0 + 8u < m_tokens) __syncthreads();
    }

    if constexpr (!Banked) {
        if (update_state != 0u) {
            __syncthreads();
            if (j_loc < tile_rows) {
                float* dst_row_ptr = &smem.s_tile[j_loc][k_col_off];
                *reinterpret_cast<f32x4*>(dst_row_ptr + 0u) = s0;
                *reinterpret_cast<f32x4*>(dst_row_ptr + 32u) = s1;
                *reinterpret_cast<f32x4*>(dst_row_ptr + 64u) = s2;
                *reinterpret_cast<f32x4*>(dst_row_ptr + 96u) = s3;
            }
            __syncthreads();
            for (uint32_t p = static_cast<uint32_t>(tid); p < tile_rows * 32u; p += 128u) {
                const uint32_t r = p >> 5;
                const uint32_t c4 = (p & 31u) * 4u;
                *reinterpret_cast<G_PTR(f32x4)>(state_tile + static_cast<uint64_t>(r) * 128u + c4) =
                    *reinterpret_cast<const f32x4*>(&smem.s_tile[r][c4]);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 16)
void hix2_qwen4_gdn_recurrence_f32(Hix2Qwen4GdnRecurrenceArgs args) {
    const uint32_t hv = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tile = static_cast<uint32_t>(blockIdx.y);
    const uint32_t num_tiles = static_cast<uint32_t>(gridDim.y);
    if (hv >= args.num_v_heads || (num_tiles != 8u && num_tiles != 12u) ||
        tile >= num_tiles || args.head_dim != 128u || args.m_tokens == 0u) return;

    __shared__ GdnRecSmem smem;

    hix2_qwen4_gdn_recurrence_tile_128_impl<false>(
        hv, tile, num_tiles, static_cast<int>(threadIdx.x),
        args.m_tokens, args.num_k_heads, args.num_v_heads, args.update_state,
        args.eps, args.q_scale,
        reinterpret_cast<G_CPTR(uint16_t)>(args.qkv_va),
        reinterpret_cast<G_CPTR(uint16_t)>(args.a_va),
        reinterpret_cast<G_CPTR(uint16_t)>(args.b_va),
        reinterpret_cast<G_CPTR(float)>(args.a_log_va),
        reinterpret_cast<G_CPTR(uint16_t)>(args.dt_bias_va),
        reinterpret_cast<G_PTR(float)>(args.state_io_va) + static_cast<uint64_t>(hv) * 128u * 128u,
        nullptr, 0u, 1u,
        reinterpret_cast<G_PTR(float)>(args.y_raw_va),
        smem);
}

extern "C" __global__ __launch_bounds__(128, 16)
void hix2_qwen4_gdn_recurrence_batched_f32(Hix2Qwen4GdnRecurrenceBatchedArgs args) {
    const uint32_t hv = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tile = static_cast<uint32_t>(blockIdx.y);
    const uint32_t num_tiles = static_cast<uint32_t>(gridDim.y);
    const uint32_t bi = static_cast<uint32_t>(blockIdx.z);
    if (hv >= args.num_v_heads || (num_tiles != 8u && num_tiles != 12u) ||
        tile >= num_tiles || bi >= args.batch_count ||
        bi >= HIX2_QWEN4_GDN_MAX_BATCH || args.head_dim != 128u) return;
    const uint32_t m_b = args.m_tokens[bi];
    if (m_b == 0u) return;

    __shared__ GdnRecSmem smem;

    const uint64_t toff_b = static_cast<uint64_t>(args.tok_offs[bi]);
    const uint64_t qkv_stride = (static_cast<uint64_t>(args.num_k_heads) * 2u + args.num_v_heads) * 128u;
    hix2_qwen4_gdn_recurrence_tile_128_impl<false>(
        hv, tile, num_tiles, static_cast<int>(threadIdx.x),
        m_b, args.num_k_heads, args.num_v_heads, args.update_state,
        args.eps, args.q_scale,
        reinterpret_cast<G_CPTR(uint16_t)>(args.qkv_va) + toff_b * qkv_stride,
        reinterpret_cast<G_CPTR(uint16_t)>(args.a_va) + toff_b * args.num_v_heads,
        reinterpret_cast<G_CPTR(uint16_t)>(args.b_va) + toff_b * args.num_v_heads,
        reinterpret_cast<G_CPTR(float)>(args.a_log_va),
        reinterpret_cast<G_CPTR(uint16_t)>(args.dt_bias_va),
        reinterpret_cast<G_PTR(float)>(args.state_io_vas[bi]) + static_cast<uint64_t>(hv) * 128u * 128u,
        nullptr, 0u, 1u,
        reinterpret_cast<G_PTR(float)>(args.y_raw_va) + toff_b * args.num_v_heads * 128u,
        smem);
}

extern "C" __global__ __launch_bounds__(128, 16)
void hix2_qwen4_gdn_recurrence_banked_f32(Hix2Qwen4GdnRecurrenceBankedArgs args) {
    const uint32_t hv = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tile = static_cast<uint32_t>(blockIdx.y);
    const uint32_t num_tiles = static_cast<uint32_t>(gridDim.y);
    if (hv >= args.num_v_heads || (num_tiles != 8u && num_tiles != 12u) ||
        tile >= num_tiles || args.head_dim != 128u ||
        args.m_tokens == 0u || args.num_banks == 0u) return;

    __shared__ GdnRecSmem smem;

    hix2_qwen4_gdn_recurrence_tile_128_impl<true>(
        hv, tile, num_tiles, static_cast<int>(threadIdx.x),
        args.m_tokens, args.num_k_heads, args.num_v_heads, 1u,
        args.eps, args.q_scale,
        reinterpret_cast<G_CPTR(uint16_t)>(args.qkv_va),
        reinterpret_cast<G_CPTR(uint16_t)>(args.a_va),
        reinterpret_cast<G_CPTR(uint16_t)>(args.b_va),
        reinterpret_cast<G_CPTR(float)>(args.a_log_va),
        reinterpret_cast<G_CPTR(uint16_t)>(args.dt_bias_va),
        reinterpret_cast<G_PTR(float)>(args.state_bank_vas[args.base_bank]) + static_cast<uint64_t>(hv) * 128u * 128u,
        args.state_bank_vas, args.base_bank, args.num_banks,
        reinterpret_cast<G_PTR(float)>(args.y_raw_va),
        smem);
}

extern "C" __global__ __launch_bounds__(128)
void hix2_qwen4_gdn_norm_gate_f16(Hix2Qwen4GdnNormGateArgs args) {
    const uint32_t hv = static_cast<uint32_t>(blockIdx.x);
    const uint32_t t = static_cast<uint32_t>(blockIdx.y);
    if (hv >= args.num_v_heads || t >= args.m_tokens || args.head_dim != 128u) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_red[4];

    const uint64_t elem_off = (static_cast<uint64_t>(t) * args.num_v_heads + hv) * 128u + tid;
    const float yv = reinterpret_cast<G_CPTR(float)>(args.y_raw_va)[elem_off];
    const float inv_rms_y = rsqrtf(block_sum_128(yv * yv, wave, lane, s_red) / 128.0f + args.eps);
    const float nw = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.norm_w_va)[tid]);
    const float zv = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.z_va)[elem_off]);
    reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[elem_off] =
        hix2_qwen4_gdn_norm_gate_elem(yv, inv_rms_y, nw, zv, args.output_gate_type);
}

__device__ __forceinline__ void hix2_qwen4_gdn_norm_gate_fwht_tok_256(
    uint32_t t,
    uint32_t tid,
    uint32_t h_v,
    uint32_t output_gate_type,
    uint32_t col_off,
    uint32_t seed,
    float eps,
    uint64_t y_raw_va,
    uint64_t z_va,
    uint64_t norm_w_va,
    uint64_t inv_col_scale_va,
    uint64_t out_i8_va,
    uint64_t out_sc_va,
    float* lds_tiles,
    float* s_am) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint64_t tok_off = static_cast<uint64_t>(t) * h_v * 128u;
    G_CPTR(float) y_raw_t = reinterpret_cast<G_CPTR(float)>(y_raw_va) + tok_off;
    G_CPTR(uint16_t) z_t = reinterpret_cast<G_CPTR(uint16_t)>(z_va) + tok_off;
    G_CPTR(uint16_t) nw_p = reinterpret_cast<G_CPTR(uint16_t)>(norm_w_va);
    G_CPTR(uint16_t) ics = reinterpret_cast<G_CPTR(uint16_t)>(inv_col_scale_va);
    G_PTR(int8_t) out_i8_t = reinterpret_cast<G_PTR(int8_t)>(out_i8_va) + tok_off;
    G_PTR(float) out_sc = reinterpret_cast<G_PTR(float)>(out_sc_va);

    const uint2 nw_u2 = *reinterpret_cast<G_CPTR(uint2)>(nw_p + lane * 4u);
    const uint16_t* nw_h = reinterpret_cast<const uint16_t*>(&nw_u2);
    float nw4[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) nw4[i] = hix2_h_bits2f(nw_h[i]);

    float am = 0.0f;
    for (uint32_t hv = wave; hv < h_v; hv += 8u) {
        const uint32_t hv_base = hv * 128u;
        const uint32_t base_c = hv_base + lane * 4u;
        const float4 y4 = *reinterpret_cast<G_CPTR(float4)>(y_raw_t + base_c);
        const float sq = hix2_wave_sum_f32(
            y4.x * y4.x + y4.y * y4.y + y4.z * y4.z + y4.w * y4.w);
        const float inv_rms_y = rsqrtf(sq / 128.0f + eps);

        const uint2 z_u2 = *reinterpret_cast<G_CPTR(uint2)>(z_t + base_c);
        const uint16_t* z_h = reinterpret_cast<const uint16_t*>(&z_u2);
        const float y_arr[4] = { y4.x, y4.y, y4.z, y4.w };
        float tmp[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint16_t out_h = hix2_qwen4_gdn_norm_gate_elem(
                y_arr[i], inv_rms_y, nw4[i], hix2_h_bits2f(z_h[i]), output_gate_type);
            float v = hix2_h_bits2f(out_h);
            const uint32_t c = base_c + static_cast<uint32_t>(i);
            if (ics != nullptr) v *= hix2_h_bits2f(ics[c]);
            tmp[i] = v * hix2_rademacher_sign(seed, col_off + c);
        }
        hix2_fwht128_wave32_regs(tmp, lane);
        *reinterpret_cast<float4*>(lds_tiles + base_c) = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(tmp[i]));
    }
    am = hix2_wave_max_f32(am);
    if (lane == 0u) s_am[wave] = am;
    __syncthreads();

    float tok_am = s_am[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) tok_am = fmaxf(tok_am, s_am[i]);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;

    for (uint32_t hv = wave; hv < h_v; hv += 8u) {
        const uint32_t base_c = hv * 128u + lane * 4u;
        const float4 v = *reinterpret_cast<const float4*>(lds_tiles + base_c);
        *reinterpret_cast<G_PTR(uint32_t)>(out_i8_t + base_c) =
            hix2_v5_pack_i8x4(v.x, v.y, v.z, v.w, inv);
    }
    if (tid == 0u) out_sc[t] = tok_am * (1.0f / 127.0f);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_gdn_norm_gate_fwht_i8(Hix2Qwen4GdnNormGateFwhtArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens || args.head_dim != 128u || args.num_v_heads == 0u || args.num_v_heads > 32u) return;

    alignas(16) __shared__ float lds_tiles[4096];
    __shared__ float s_am[8];

    hix2_qwen4_gdn_norm_gate_fwht_tok_256(
        t, static_cast<uint32_t>(threadIdx.x),
        args.num_v_heads, args.output_gate_type, args.col_off, args.seed, args.eps,
        args.y_raw_va, args.z_va, args.norm_w_va, args.inv_col_scale_va,
        args.out_i8_va, args.out_sc_va, lds_tiles, s_am);
}

template <bool Banked>
__device__ __forceinline__ void hix2_qwen4_gdn_rec_norm_gate_fwht_impl(
    uint32_t hv,
    uint32_t by,
    uint32_t bi,
    uint32_t m_b,
    uint64_t toff_b,
    uint32_t base_bank,
    uint32_t num_banks,
    const uint64_t* state_bank_vas,
    uint64_t qkv_va,
    uint64_t a_va,
    uint64_t b_va,
    uint64_t a_log_va,
    uint64_t dt_bias_va,
    uint64_t y_raw_va,
    uint64_t z_va,
    uint64_t norm_w_va,
    uint64_t inv_col_scale_va,
    uint64_t out_i8_va,
    uint64_t out_sc_va,
    uint64_t arrive_ctr_va,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    uint32_t update_state,
    uint32_t output_gate_type,
    uint32_t col_off,
    uint32_t seed,
    float eps,
    float q_scale) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t half = tid >> 7;
    const uint32_t htid = tid & 127u;
    const uint32_t hwave = htid >> 5;
    const int hlane = static_cast<int>(htid & 31u);
    const uint32_t tile = by * 2u + half;

    union GdnFusedSmem {
        struct {
            float s_q[128];
            float s_k[128];
            float s_red[8];
        } rec;
        struct {
            float lds_tiles[4096];
            float s_am[8];
        } fwht;
    };
    alignas(16) __shared__ GdnFusedSmem smem;
    __shared__ uint32_t s_is_last;

    const uint32_t hk = hv / (num_v_heads / num_k_heads);
    const uint32_t k_off = num_k_heads * 128u;
    const uint32_t v_off = 2u * k_off;
    const uint32_t qkv_stride = v_off + num_v_heads * 128u;

    G_CPTR(uint16_t) qkv_base = reinterpret_cast<G_CPTR(uint16_t)>(qkv_va) + toff_b * qkv_stride;
    G_CPTR(uint16_t) a_base = reinterpret_cast<G_CPTR(uint16_t)>(a_va) + toff_b * num_v_heads;
    G_CPTR(uint16_t) b_base = reinterpret_cast<G_CPTR(uint16_t)>(b_va) + toff_b * num_v_heads;
    G_CPTR(float) a_log_p = reinterpret_cast<G_CPTR(float)>(a_log_va);
    G_CPTR(uint16_t) dt_bias_p = reinterpret_cast<G_CPTR(uint16_t)>(dt_bias_va);
    const uint64_t hv_off = static_cast<uint64_t>(hv) * 128u * 128u;
    G_PTR(float) state_base = reinterpret_cast<G_PTR(float)>(Banked ? state_bank_vas[base_bank] : state_bank_vas[bi]) + hv_off;
    G_PTR(float) y_raw_base = reinterpret_cast<G_PTR(float)>(y_raw_va) + toff_b * num_v_heads * 128u;

    const float neg_exp_a_log = -expf(a_log_p[hv]);
    const float dt_b = hix2_h_bits2f(dt_bias_p[hv]);

    const uint32_t j0 = tile * 16u + hwave;
    const uint32_t j1 = j0 + 4u;
    const uint32_t j2 = j0 + 8u;
    const uint32_t j3 = j0 + 12u;

    G_PTR(f32x4) p0 = reinterpret_cast<G_PTR(f32x4)>(state_base + static_cast<uint64_t>(j0) * 128u) + hlane;
    G_PTR(f32x4) p1 = reinterpret_cast<G_PTR(f32x4)>(state_base + static_cast<uint64_t>(j1) * 128u) + hlane;
    G_PTR(f32x4) p2 = reinterpret_cast<G_PTR(f32x4)>(state_base + static_cast<uint64_t>(j2) * 128u) + hlane;
    G_PTR(f32x4) p3 = reinterpret_cast<G_PTR(f32x4)>(state_base + static_cast<uint64_t>(j3) * 128u) + hlane;

    f32x4 s0 = *p0;
    f32x4 s1 = *p1;
    f32x4 s2 = *p2;
    f32x4 s3 = *p3;

    for (uint32_t t = 0u; t < m_b; ++t) {
        G_CPTR(uint16_t) qkv_row = qkv_base + static_cast<uint64_t>(t) * qkv_stride;
        const uint32_t qk_off = (half == 0u) ? (hk * 128u) : (k_off + hk * 128u);
        const float qkf = hix2_h_bits2f(qkv_row[qk_off + htid]);
        const float qk_w = hix2_wave_sum_f32(qkf * qkf);
        if (hlane == 0) {
            smem.rec.s_red[half * 4u + hwave] = qk_w;
        }
        __syncthreads();
        if (half == 0u) {
            const float inv_q = rsqrtf((smem.rec.s_red[0] + smem.rec.s_red[1] + smem.rec.s_red[2] + smem.rec.s_red[3]) + eps) * q_scale;
            smem.rec.s_q[htid] = qkf * inv_q;
        } else {
            const float inv_k = rsqrtf((smem.rec.s_red[4] + smem.rec.s_red[5] + smem.rec.s_red[6] + smem.rec.s_red[7]) + eps);
            smem.rec.s_k[htid] = qkf * inv_k;
        }
        __syncthreads();

        const float av = hix2_h_bits2f(a_base[static_cast<uint64_t>(t) * num_v_heads + hv]);
        const float bv = hix2_h_bits2f(b_base[static_cast<uint64_t>(t) * num_v_heads + hv]);
        const float x_dt = av + dt_b;
        const float sp = (x_dt > 20.0f) ? x_dt : log1pf(expf(x_dt));
        const float decay = expf(neg_exp_a_log * sp);
        const float beta = 1.0f / (1.0f + expf(-bv));

        const f32x4 k4 = *reinterpret_cast<const f32x4*>(&smem.rec.s_k[hlane * 4]);
        const f32x4 q4 = *reinterpret_cast<const f32x4*>(&smem.rec.s_q[hlane * 4]);
        G_CPTR(uint16_t) v_row = qkv_row + v_off + hv * 128u;
        G_PTR(float) y_row = y_raw_base + (static_cast<uint64_t>(t) * num_v_heads + hv) * 128u;

        hix2_qwen4_gdn_step_row_f32(s0, j0, hlane, v_row, y_row, k4, q4, decay, beta);
        hix2_qwen4_gdn_step_row_f32(s1, j1, hlane, v_row, y_row, k4, q4, decay, beta);
        hix2_qwen4_gdn_step_row_f32(s2, j2, hlane, v_row, y_row, k4, q4, decay, beta);
        hix2_qwen4_gdn_step_row_f32(s3, j3, hlane, v_row, y_row, k4, q4, decay, beta);
        if constexpr (Banked) {
            const uint32_t dst_bank = (base_bank + t) % num_banks;
            G_PTR(float) dst_b = reinterpret_cast<G_PTR(float)>(state_bank_vas[dst_bank]) + hv_off;
            *(reinterpret_cast<G_PTR(f32x4)>(dst_b + static_cast<uint64_t>(j0) * 128u) + hlane) = s0;
            *(reinterpret_cast<G_PTR(f32x4)>(dst_b + static_cast<uint64_t>(j1) * 128u) + hlane) = s1;
            *(reinterpret_cast<G_PTR(f32x4)>(dst_b + static_cast<uint64_t>(j2) * 128u) + hlane) = s2;
            *(reinterpret_cast<G_PTR(f32x4)>(dst_b + static_cast<uint64_t>(j3) * 128u) + hlane) = s3;
        }
        if (t + 1u < m_b) __syncthreads();
    }

    if constexpr (!Banked) {
        if (update_state != 0u) {
            *p0 = s0;
            *p1 = s1;
            *p2 = s2;
            *p3 = s3;
        }
    }

    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();
    if (tid == 0u) {
        G_PTR(uint32_t) ctr = reinterpret_cast<G_PTR(uint32_t)>(arrive_ctr_va) + (Banked ? 0u : bi);
        const uint32_t total_ctas = num_v_heads * 4u;
        const uint32_t ticket = __atomic_fetch_add(ctr, 1u, __ATOMIC_RELAXED);
        const bool last = (ticket + 1u == total_ctas);
        if (last) {
            __atomic_store_n(ctr, 0u, __ATOMIC_RELAXED);
        #if defined(HIX2_RDNA2) || defined(HIX2_RDNA3)
            asm volatile("buffer_gl1_inv\n\ts_waitcnt vmcnt(0)" ::: "memory");
        #endif
        }
        s_is_last = last ? 1u : 0u;
    }
    __syncthreads();
    if (s_is_last == 0u) return;

#if defined(HIX2_RDNA2) || defined(HIX2_RDNA3)
    asm volatile("buffer_gl0_inv\n\ts_waitcnt vmcnt(0)" ::: "memory");
#else
    __threadfence();
#endif

    for (uint32_t ti = 0u; ti < m_b; ++ti) {
        hix2_qwen4_gdn_norm_gate_fwht_tok_256(
            static_cast<uint32_t>(toff_b) + ti, tid,
            num_v_heads, output_gate_type, col_off, seed, eps,
            y_raw_va, z_va, norm_w_va, inv_col_scale_va,
            out_i8_va, out_sc_va, smem.fwht.lds_tiles, smem.fwht.s_am);
        if (ti + 1u < m_b) __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_gdn_rec_norm_gate_fwht_i8(Hix2Qwen4GdnRecNormGateFwhtArgs args) {
    const uint32_t hv = static_cast<uint32_t>(blockIdx.x);
    const uint32_t by = static_cast<uint32_t>(blockIdx.y);
    const uint32_t bi = static_cast<uint32_t>(blockIdx.z);
    if (hv >= args.num_v_heads || by >= 4u || bi >= args.batch_count ||
        bi >= HIX2_QWEN4_GDN_MAX_BATCH || args.head_dim != 128u ||
        args.num_v_heads == 0u || args.num_v_heads > 32u) return;

    const uint32_t m_b = args.m_tokens[bi];
    if (m_b == 0u) return;

    hix2_qwen4_gdn_rec_norm_gate_fwht_impl<false>(
        hv, by, bi, m_b, static_cast<uint64_t>(args.tok_offs[bi]),
        0u, 1u, args.state_io_vas,
        args.qkv_va, args.a_va, args.b_va, args.a_log_va, args.dt_bias_va,
        args.y_raw_va, args.z_va, args.norm_w_va, args.inv_col_scale_va,
        args.out_i8_va, args.out_sc_va, args.arrive_ctr_va,
        args.num_k_heads, args.num_v_heads, args.update_state, args.output_gate_type,
        args.col_off, args.seed, args.eps, args.q_scale);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_gdn_rec_norm_gate_fwht_banked_i8(Hix2Qwen4GdnRecNormGateFwhtBankedArgs args) {
    const uint32_t hv = static_cast<uint32_t>(blockIdx.x);
    const uint32_t by = static_cast<uint32_t>(blockIdx.y);
    if (hv >= args.num_v_heads || by >= 4u || args.m_tokens == 0u ||
        args.num_banks == 0u || args.head_dim != 128u ||
        args.num_v_heads == 0u || args.num_v_heads > 32u) return;

    hix2_qwen4_gdn_rec_norm_gate_fwht_impl<true>(
        hv, by, 0u, args.m_tokens, 0ull,
        args.base_bank, args.num_banks, args.state_bank_vas,
        args.qkv_va, args.a_va, args.b_va, args.a_log_va, args.dt_bias_va,
        args.y_raw_va, args.z_va, args.norm_w_va, args.inv_col_scale_va,
        args.out_i8_va, args.out_sc_va, args.arrive_ctr_va,
        args.num_k_heads, args.num_v_heads, 1u, args.output_gate_type,
        args.col_off, args.seed, args.eps, args.q_scale);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_gdn_conv_silu_2d_f16(Hix2Qwen4GdnConvSilu2dArgs args) {
    if (args.kernel_size != 4u || args.chunk_t == 0u) return;
    hix2_conv2d_causal_silu_f16_k4(
        args.src_va,
        args.dst_va,
        args.conv_w_va,
        args.conv_state_va,
        args.m_tokens,
        args.channels,
        args.chunk_t);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_gdn_conv_state_commit_f16(Hix2Qwen4GdnConvStateCommitArgs args) {
    hix2_conv2d_state_commit_f16(
        args.src_va,
        args.conv_state_io_va,
        args.m_tokens,
        args.channels,
        args.kernel_size,
        args.dilation);
}

template <uint32_t BT>
__device__ __forceinline__ void hix2_qwen4_gdn_chunk_prep_impl(Hix2Qwen4GdnChunkPrepArgs args) {
    const uint32_t hv = static_cast<uint32_t>(blockIdx.x);
    const uint32_t chunk_idx = static_cast<uint32_t>(blockIdx.y);
    const uint32_t M = args.m_tokens;
    const uint32_t c_start = chunk_idx * BT;
    if (hv >= args.num_v_heads || c_start >= M || args.head_dim != 128u || args.num_k_heads == 0u) return;

    const uint32_t c_len = ((M - c_start) < BT) ? (M - c_start) : BT;
    const uint32_t num_chunks = (M + BT - 1u) / BT;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t hk = hv / (args.num_v_heads / args.num_k_heads);
    const uint32_t k_off = args.num_k_heads * 128u;
    const uint32_t v_off = 2u * k_off;
    const uint32_t qkv_stride = v_off + args.num_v_heads * 128u;

    union PrepWorkSmem {
        struct {
            uint32_t s_qh2[BT][64];
            uint32_t s_kh2[BT][64];
        } qk;
        float s_f32[BT][132];
    };
    alignas(16) __shared__ PrepWorkSmem smem;
    alignas(16) __shared__ float s_m[BT][36];
    alignas(16) __shared__ float s_p[BT][36];
    __shared__ float s_g[BT];
    __shared__ float s_beta[BT];
    __shared__ float s_bexp[BT];
    __shared__ float s_qsc[BT];
    __shared__ float s_gend[BT];
    __shared__ float s_inv_q[BT];
    __shared__ float s_inv_k[BT];

    G_CPTR(uint16_t) qkv_base = reinterpret_cast<G_CPTR(uint16_t)>(args.qkv_va) + static_cast<uint64_t>(c_start) * qkv_stride;
    G_CPTR(uint16_t) a_base = reinterpret_cast<G_CPTR(uint16_t)>(args.a_va) + static_cast<uint64_t>(c_start) * args.num_v_heads;
    G_CPTR(uint16_t) b_base = reinterpret_cast<G_CPTR(uint16_t)>(args.b_va) + static_cast<uint64_t>(c_start) * args.num_v_heads;
    const float neg_exp_a_log = -expf(reinterpret_cast<G_CPTR(float)>(args.a_log_va)[hv]);
    const float dt_b = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.dt_bias_va)[hv]);

    const uint64_t head_elems = static_cast<uint64_t>(hv) * M * 128u;
    const uint64_t head_tok_off = static_cast<uint64_t>(hv) * M + c_start;
    G_PTR(uint16_t) w_base = reinterpret_cast<G_PTR(uint16_t)>(args.w_out_va) + head_tok_off * 128u;
    G_PTR(uint16_t) qeff_base = reinterpret_cast<G_PTR(uint16_t)>(args.qeff_out_va) + head_tok_off * 128u;
    G_PTR(float) uv_base = reinterpret_cast<G_PTR(float)>(args.uv_out_va) + head_tok_off * 128u;
    G_PTR(float) kend_head_f32 = reinterpret_cast<G_PTR(float)>(args.kend_out_va) + head_elems;
    G_PTR(uint16_t) kend_q_base = reinterpret_cast<G_PTR(uint16_t)>(kend_head_f32) + static_cast<uint64_t>(c_start) * 128u;
    G_PTR(float) kend_sc_base = kend_head_f32 + static_cast<uint64_t>(M) * 64u + c_start;
    G_PTR(float) ointra_base = reinterpret_cast<G_PTR(float)>(args.ointra_out_va) + head_tok_off * 128u;

    for (uint32_t t = wave; t < BT; t += 8u) {
        const uint32_t d0 = lane * 4u;
        uint2 q_u2 = make_uint2(0u, 0u);
        uint2 k_u2 = make_uint2(0u, 0u);
        if (t < c_len) {
            G_CPTR(uint16_t) qkv_row = qkv_base + static_cast<uint64_t>(t) * qkv_stride;
            q_u2 = *reinterpret_cast<G_CPTR(uint2)>(qkv_row + hk * 128u + d0);
            k_u2 = *reinterpret_cast<G_CPTR(uint2)>(qkv_row + k_off + hk * 128u + d0);
            float sq_q = hix2_dot2_u32(q_u2.x, q_u2.x, 0.0f);
            sq_q = hix2_dot2_u32(q_u2.y, q_u2.y, sq_q);
            float sq_k = hix2_dot2_u32(k_u2.x, k_u2.x, 0.0f);
            sq_k = hix2_dot2_u32(k_u2.y, k_u2.y, sq_k);
            hix2_wave_sum2_f32(sq_q, sq_k);
            if (lane == 0u) {
                s_inv_q[t] = rsqrtf(sq_q + args.eps) * args.q_scale;
                s_inv_k[t] = rsqrtf(sq_k + args.eps);
            }
        } else if (lane == 0u) {
            s_inv_q[t] = 0.0f;
            s_inv_k[t] = 0.0f;
        }
        const uint32_t sw_t = (t & 7u) * 4u;
        *reinterpret_cast<uint2*>(&smem.qk.s_qh2[t][(d0 >> 1) ^ sw_t]) = q_u2;
        *reinterpret_cast<uint2*>(&smem.qk.s_kh2[t][(d0 >> 1) ^ sw_t]) = k_u2;
    }

    if (tid < BT) {
        if (tid < c_len) {
            const float av = hix2_h_bits2f(a_base[static_cast<uint64_t>(tid) * args.num_v_heads + hv]);
            const float bv = hix2_h_bits2f(b_base[static_cast<uint64_t>(tid) * args.num_v_heads + hv]);
            const float x_dt = av + dt_b;
            const float sp = (x_dt > 20.0f) ? x_dt : log1pf(expf(x_dt));
            s_g[tid] = neg_exp_a_log * sp;
            s_beta[tid] = 1.0f / (1.0f + expf(-bv));
        } else {
            s_g[tid] = 0.0f;
            s_beta[tid] = 0.0f;
        }
    }
    __syncthreads();

    if (tid < 32u) {
        float g_val = (tid < BT) ? s_g[tid] : 0.0f;
        #pragma unroll
        for (int off = 1; off < static_cast<int>(BT); off <<= 1) {
            const float up = __shfl_up(g_val, off, 32);
            if (tid >= static_cast<uint32_t>(off)) g_val += up;
        }
        if (tid < BT) s_g[tid] = g_val;
        if (tid == c_len - 1u) {
            reinterpret_cast<G_PTR(float)>(args.decay_out_va)[static_cast<uint64_t>(hv) * num_chunks + chunk_idx] =
                expf(fminf(g_val, 0.0f));
        }
    }
    __syncthreads();

    const float g_last = s_g[c_len - 1u];
    if (tid < BT) {
        if (tid < c_len) {
            const float gexp = expf(fminf(s_g[tid], 0.0f));
            s_bexp[tid] = s_beta[tid] * gexp * s_inv_k[tid];
            s_qsc[tid] = gexp * s_inv_q[tid];
            s_gend[tid] = s_inv_k[tid] * expf(fminf(g_last - s_g[tid], 0.0f));
        } else {
            s_bexp[tid] = 0.0f;
            s_qsc[tid] = 0.0f;
            s_gend[tid] = 0.0f;
        }
    }

    if constexpr (BT == 16u) {
        const uint32_t i = tid >> 4;
        const uint32_t j = tid & 15u;
        if (j <= i && i < c_len) {
            const uint32_t sw_i = (i & 7u) * 4u;
            const uint32_t sw_j = (j & 7u) * 4u;
            float dot_qk = 0.0f;
            float dot_kk = 0.0f;
            #pragma nounroll
            for (uint32_t p = 0u; p < 16u; ++p) {
                const uint32_t kw = p * 4u;
                const uint4 kj = *reinterpret_cast<const uint4*>(&smem.qk.s_kh2[j][kw ^ sw_j]);
                const uint4 qi = *reinterpret_cast<const uint4*>(&smem.qk.s_qh2[i][kw ^ sw_i]);
                dot_qk = hix2_dot2_u32(qi.x, kj.x, dot_qk);
                dot_qk = hix2_dot2_u32(qi.y, kj.y, dot_qk);
                dot_qk = hix2_dot2_u32(qi.z, kj.z, dot_qk);
                dot_qk = hix2_dot2_u32(qi.w, kj.w, dot_qk);
                if (j < i) {
                    const uint4 ki = *reinterpret_cast<const uint4*>(&smem.qk.s_kh2[i][kw ^ sw_i]);
                    dot_kk = hix2_dot2_u32(ki.x, kj.x, dot_kk);
                    dot_kk = hix2_dot2_u32(ki.y, kj.y, dot_kk);
                    dot_kk = hix2_dot2_u32(ki.z, kj.z, dot_kk);
                    dot_kk = hix2_dot2_u32(ki.w, kj.w, dot_kk);
                }
            }
            const float dec = expf(fminf(s_g[i] - s_g[j], 0.0f));
            const float inv_kj = s_inv_k[j];
            s_p[i][j] = dec * s_inv_q[i] * inv_kj * dot_qk;
            s_m[i][j] = (j < i) ? (s_beta[i] * dec * s_inv_k[i] * inv_kj * dot_kk) : 0.0f;
        } else {
            s_p[i][j] = 0.0f;
            s_m[i][j] = 0.0f;
        }
    } else {
        const uint32_t i0 = wave;
        const uint32_t j = lane;
        const uint32_t sw_j = (j & 7u) * 4u;
        float dot_qk[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float dot_kk[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        #pragma nounroll
        for (uint32_t p = 0u; p < 16u; p += 2u) {
            const uint32_t kw0 = p * 4u;
            const uint32_t kw1 = (p + 1u) * 4u;
            const uint4 kj0 = *reinterpret_cast<const uint4*>(&smem.qk.s_kh2[j][kw0 ^ sw_j]);
            const uint4 kj1 = *reinterpret_cast<const uint4*>(&smem.qk.s_kh2[j][kw1 ^ sw_j]);
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                const uint32_t i = i0 + r * 8u;
                if (j <= i && i < c_len) {
                    const uint32_t sw_i = (i & 7u) * 4u;
                    const uint4 qi0 = *reinterpret_cast<const uint4*>(&smem.qk.s_qh2[i][kw0 ^ sw_i]);
                    const uint4 qi1 = *reinterpret_cast<const uint4*>(&smem.qk.s_qh2[i][kw1 ^ sw_i]);
                    dot_qk[r] = hix2_dot2_u32(qi0.x, kj0.x, dot_qk[r]);
                    dot_qk[r] = hix2_dot2_u32(qi0.y, kj0.y, dot_qk[r]);
                    dot_qk[r] = hix2_dot2_u32(qi0.z, kj0.z, dot_qk[r]);
                    dot_qk[r] = hix2_dot2_u32(qi0.w, kj0.w, dot_qk[r]);
                    dot_qk[r] = hix2_dot2_u32(qi1.x, kj1.x, dot_qk[r]);
                    dot_qk[r] = hix2_dot2_u32(qi1.y, kj1.y, dot_qk[r]);
                    dot_qk[r] = hix2_dot2_u32(qi1.z, kj1.z, dot_qk[r]);
                    dot_qk[r] = hix2_dot2_u32(qi1.w, kj1.w, dot_qk[r]);
                    if (j < i) {
                        const uint4 ki0 = *reinterpret_cast<const uint4*>(&smem.qk.s_kh2[i][kw0 ^ sw_i]);
                        const uint4 ki1 = *reinterpret_cast<const uint4*>(&smem.qk.s_kh2[i][kw1 ^ sw_i]);
                        dot_kk[r] = hix2_dot2_u32(ki0.x, kj0.x, dot_kk[r]);
                        dot_kk[r] = hix2_dot2_u32(ki0.y, kj0.y, dot_kk[r]);
                        dot_kk[r] = hix2_dot2_u32(ki0.z, kj0.z, dot_kk[r]);
                        dot_kk[r] = hix2_dot2_u32(ki0.w, kj0.w, dot_kk[r]);
                        dot_kk[r] = hix2_dot2_u32(ki1.x, kj1.x, dot_kk[r]);
                        dot_kk[r] = hix2_dot2_u32(ki1.y, kj1.y, dot_kk[r]);
                        dot_kk[r] = hix2_dot2_u32(ki1.z, kj1.z, dot_kk[r]);
                        dot_kk[r] = hix2_dot2_u32(ki1.w, kj1.w, dot_kk[r]);
                    }
                }
            }
        }
        const float inv_kj = s_inv_k[j];
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint32_t i = i0 + r * 8u;
            if (j <= i && i < c_len) {
                const float dec = expf(fminf(s_g[i] - s_g[j], 0.0f));
                s_p[i][j] = dec * s_inv_q[i] * inv_kj * dot_qk[r];
                s_m[i][j] = (j < i) ? (s_beta[i] * dec * s_inv_k[i] * inv_kj * dot_kk[r]) : 0.0f;
            } else {
                s_p[i][j] = 0.0f;
                s_m[i][j] = 0.0f;
            }
        }
    }
    __syncthreads();

    if constexpr (BT == 32u) {
        if (wave < 4u) {
            const uint32_t row_off = wave * 8u;
            if (lane < 8u) s_m[row_off + lane][row_off + lane] = 1.0f;
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            for (uint32_t i = 1u; i < 8u; ++i) {
                if (lane < i) {
                    const uint32_t r = row_off + i;
                    const uint32_t c = row_off + lane;
                    float acc = -s_m[r][c];
                    for (uint32_t m = lane + 1u; m < i; ++m) {
                        acc -= s_m[r][row_off + m] * s_m[row_off + m][c];
                    }
                    s_m[r][c] = acc;
                }
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            }
        } else {
            const uint32_t d0 = lane * 4u;
            for (uint32_t t = wave - 4u; t < c_len; t += 4u) {
                const float sc_end = s_gend[t];
                const uint2 k_u2 = *reinterpret_cast<const uint2*>(&smem.qk.s_kh2[t][(d0 >> 1) ^ ((t & 7u) * 4u)]);
                *reinterpret_cast<G_PTR(uint2)>(kend_q_base + static_cast<uint64_t>(t) * 128u + d0) = k_u2;
                if (lane == 0u) kend_sc_base[t] = sc_end;
            }
        }
        __syncthreads();
        if (tid < 128u) {
            const uint32_t blk = tid >> 6;
            const uint32_t r = (tid >> 3) & 7u;
            const uint32_t c = tid & 7u;
            const uint32_t row_src = (blk == 0u) ? 8u : 24u;
            const uint32_t col_src = (blk == 0u) ? 0u : 16u;
            float x = 0.0f;
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                x += s_m[row_src + r][col_src + k] * s_m[col_src + k][col_src + c];
            }
            s_m[blk * 8u + r][16u + c] = x;
        }
        __syncthreads();
        if (tid < 128u) {
            const uint32_t blk = tid >> 6;
            const uint32_t r = (tid >> 3) & 7u;
            const uint32_t c = tid & 7u;
            const uint32_t row_src = (blk == 0u) ? 8u : 24u;
            const uint32_t col_src = (blk == 0u) ? 0u : 16u;
            float t_val = 0.0f;
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                t_val -= s_m[row_src + r][row_src + k] * s_m[blk * 8u + k][16u + c];
            }
            s_m[row_src + r][col_src + c] = t_val;
        }
        __syncthreads();
        {
            const uint32_t r = tid >> 4;
            const uint32_t c = tid & 15u;
            float x = 0.0f;
            #pragma unroll
            for (uint32_t k = 0u; k < 16u; ++k) {
                x += s_m[16u + r][k] * s_m[k][c];
            }
            s_m[r][16u + c] = x;
        }
        __syncthreads();
        {
            const uint32_t r = tid >> 4;
            const uint32_t c = tid & 15u;
            float t_val = 0.0f;
            #pragma unroll
            for (uint32_t k = 0u; k < 16u; ++k) {
                t_val -= s_m[16u + r][16u + k] * s_m[k][16u + c];
            }
            s_m[16u + r][c] = t_val;
        }
        __syncthreads();
    } else {
        if (wave == 0u) {
            if (tid == 0u) s_m[0][0] = 1.0f;
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            for (uint32_t i = 1u; i < c_len; ++i) {
                if (tid < i) {
                    float acc = -s_m[i][tid];
                    for (uint32_t m = tid + 1u; m < i; ++m) {
                        acc -= s_m[i][m] * s_m[m][tid];
                    }
                    s_m[i][tid] = acc;
                } else if (tid == i) {
                    s_m[i][i] = 1.0f;
                }
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            }
        } else {
            const uint32_t d0 = lane * 4u;
            for (uint32_t t = wave - 1u; t < c_len; t += 7u) {
                const float sc_end = s_gend[t];
                const uint2 k_u2 = *reinterpret_cast<const uint2*>(&smem.qk.s_kh2[t][(d0 >> 1) ^ ((t & 7u) * 4u)]);
                *reinterpret_cast<G_PTR(uint2)>(kend_q_base + static_cast<uint64_t>(t) * 128u + d0) = k_u2;
                if (lane == 0u) kend_sc_base[t] = sc_end;
            }
        }
        __syncthreads();
    }

    // Load-balanced wave-parallel 4-column steps (32 lanes * 4 cols = 128 cols; 8 waves * BT/8 rows)
    const uint32_t d4 = lane * 4u;
    const uint32_t d2 = lane * 2u;
    constexpr uint32_t kPairs = BT / 16u; // BT=32 -> 2 pairs (4 rows/wave), BT=16 -> 1 pair (2 rows/wave)

    uint32_t row_a[kPairs];
    uint32_t row_b[kPairs];
    bool act_a[kPairs];
    bool act_b[kPairs];
    uint32_t j_end = 0u;
    bool any_act = false;
    #pragma unroll
    for (uint32_t p = 0u; p < kPairs; ++p) {
        row_a[p] = p * 8u + wave;
        row_b[p] = (BT - 1u - p * 8u) - wave;
        act_a[p] = (row_a[p] < c_len);
        act_b[p] = (row_b[p] < c_len);
        if (act_a[p]) { any_act = true; j_end = (row_a[p] > j_end) ? row_a[p] : j_end; }
        if (act_b[p]) { any_act = true; j_end = (row_b[p] > j_end) ? row_b[p] : j_end; }
    }

    // W = T @ diag(beta * exp(G) * inv_k) @ K_raw -> w_out_va (half2) and s_kh2 (half2)
    uint2 w_pk_reg[kPairs * 2u];
    {
        f32x4 suma[kPairs];
        f32x4 sumb[kPairs];
        #pragma unroll
        for (uint32_t p = 0u; p < kPairs; ++p) {
            suma[p] = f32x4{0.0f, 0.0f, 0.0f, 0.0f};
            sumb[p] = f32x4{0.0f, 0.0f, 0.0f, 0.0f};
        }
        if (any_act) {
            if constexpr (BT == 32u) {
                const uint32_t j_lim1 = (j_end < 15u) ? j_end : 15u;
                for (uint32_t j = 0u; j + 1u <= j_lim1; j += 2u) {
                    const uint2 ku0 = *reinterpret_cast<const uint2*>(&smem.qk.s_kh2[j][d2 ^ ((j & 7u) * 4u)]);
                    const uint2 ku1 = *reinterpret_cast<const uint2*>(&smem.qk.s_kh2[j + 1u][d2 ^ (((j + 1u) & 7u) * 4u)]);
                    const float be0 = s_bexp[j];
                    const float be1 = s_bexp[j + 1u];
                    float ma0[kPairs], mb0[kPairs], ma1[kPairs], mb1[kPairs];
                    #pragma unroll
                    for (uint32_t p = 0u; p < kPairs; ++p) {
                        const float2 ra = *reinterpret_cast<const float2*>(&s_m[row_a[p]][j]);
                        const float2 rb = *reinterpret_cast<const float2*>(&s_m[row_b[p]][j]);
                        ma0[p] = ra.x;
                        ma1[p] = ra.y;
                        mb0[p] = rb.x;
                        mb1[p] = rb.y;
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    float k0, k1, k2, k3;
                    hix2_unpack_h2_word(ku0.x, k0, k1);
                    hix2_unpack_h2_word(ku0.y, k2, k3);
                    const f32x4 kf0 = { k0 * be0, k1 * be0, k2 * be0, k3 * be0 };
                    hix2_unpack_h2_word(ku1.x, k0, k1);
                    hix2_unpack_h2_word(ku1.y, k2, k3);
                    const f32x4 kf1 = { k0 * be1, k1 * be1, k2 * be1, k3 * be1 };
                    #pragma unroll
                    for (uint32_t p = 0u; p < kPairs; ++p) {
                        suma[p] += ma0[p] * kf0 + ma1[p] * kf1;
                        sumb[p] += mb0[p] * kf0 + mb1[p] * kf1;
                    }
                }
                if ((j_lim1 & 1u) == 0u) {
                    const uint2 ku = *reinterpret_cast<const uint2*>(&smem.qk.s_kh2[j_lim1][d2 ^ ((j_lim1 & 7u) * 4u)]);
                    float k0, k1, k2, k3;
                    hix2_unpack_h2_word(ku.x, k0, k1);
                    hix2_unpack_h2_word(ku.y, k2, k3);
                    const float be = s_bexp[j_lim1];
                    const f32x4 kf = { k0 * be, k1 * be, k2 * be, k3 * be };
                    #pragma unroll
                    for (uint32_t p = 0u; p < kPairs; ++p) {
                        suma[p] += s_m[row_a[p]][j_lim1] * kf;
                        sumb[p] += s_m[row_b[p]][j_lim1] * kf;
                    }
                }
                if (j_end >= 16u) {
                    for (uint32_t j = 16u; j + 1u <= j_end; j += 2u) {
                        const uint2 ku0 = *reinterpret_cast<const uint2*>(&smem.qk.s_kh2[j][d2 ^ ((j & 7u) * 4u)]);
                        const uint2 ku1 = *reinterpret_cast<const uint2*>(&smem.qk.s_kh2[j + 1u][d2 ^ (((j + 1u) & 7u) * 4u)]);
                        const float be0 = s_bexp[j];
                        const float be1 = s_bexp[j + 1u];
                        float mb0[kPairs], mb1[kPairs];
                        #pragma unroll
                        for (uint32_t p = 0u; p < kPairs; ++p) {
                            const float2 rb = *reinterpret_cast<const float2*>(&s_m[row_b[p]][j]);
                            mb0[p] = rb.x;
                            mb1[p] = rb.y;
                        }
                        __builtin_amdgcn_sched_barrier(0);
                        float k0, k1, k2, k3;
                        hix2_unpack_h2_word(ku0.x, k0, k1);
                        hix2_unpack_h2_word(ku0.y, k2, k3);
                        const f32x4 kf0 = { k0 * be0, k1 * be0, k2 * be0, k3 * be0 };
                        hix2_unpack_h2_word(ku1.x, k0, k1);
                        hix2_unpack_h2_word(ku1.y, k2, k3);
                        const f32x4 kf1 = { k0 * be1, k1 * be1, k2 * be1, k3 * be1 };
                        #pragma unroll
                        for (uint32_t p = 0u; p < kPairs; ++p) {
                            sumb[p] += mb0[p] * kf0 + mb1[p] * kf1;
                        }
                    }
                    if ((j_end & 1u) == 0u) {
                        const uint2 ku = *reinterpret_cast<const uint2*>(&smem.qk.s_kh2[j_end][d2 ^ ((j_end & 7u) * 4u)]);
                        float k0, k1, k2, k3;
                        hix2_unpack_h2_word(ku.x, k0, k1);
                        hix2_unpack_h2_word(ku.y, k2, k3);
                        const float be = s_bexp[j_end];
                        const f32x4 kf = { k0 * be, k1 * be, k2 * be, k3 * be };
                        #pragma unroll
                        for (uint32_t p = 0u; p < kPairs; ++p) {
                            sumb[p] += s_m[row_b[p]][j_end] * kf;
                        }
                    }
                }
            } else {
                uint32_t j = 0u;
                for (; j + 1u <= j_end; j += 2u) {
                    const uint2 ku0 = *reinterpret_cast<const uint2*>(&smem.qk.s_kh2[j][d2 ^ ((j & 7u) * 4u)]);
                    const uint2 ku1 = *reinterpret_cast<const uint2*>(&smem.qk.s_kh2[j + 1u][d2 ^ (((j + 1u) & 7u) * 4u)]);
                    const float be0 = s_bexp[j];
                    const float be1 = s_bexp[j + 1u];
                    float ma0[kPairs], mb0[kPairs], ma1[kPairs], mb1[kPairs];
                    #pragma unroll
                    for (uint32_t p = 0u; p < kPairs; ++p) {
                        ma0[p] = s_m[row_a[p]][j];
                        mb0[p] = s_m[row_b[p]][j];
                        ma1[p] = s_m[row_a[p]][j + 1u];
                        mb1[p] = s_m[row_b[p]][j + 1u];
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    float k0, k1, k2, k3;
                    hix2_unpack_h2_word(ku0.x, k0, k1);
                    hix2_unpack_h2_word(ku0.y, k2, k3);
                    const f32x4 kf0 = { k0 * be0, k1 * be0, k2 * be0, k3 * be0 };
                    hix2_unpack_h2_word(ku1.x, k0, k1);
                    hix2_unpack_h2_word(ku1.y, k2, k3);
                    const f32x4 kf1 = { k0 * be1, k1 * be1, k2 * be1, k3 * be1 };
                    #pragma unroll
                    for (uint32_t p = 0u; p < kPairs; ++p) {
                        suma[p] += ma0[p] * kf0 + ma1[p] * kf1;
                        sumb[p] += mb0[p] * kf0 + mb1[p] * kf1;
                    }
                }
                if ((j_end & 1u) == 0u) {
                    const uint2 ku = *reinterpret_cast<const uint2*>(&smem.qk.s_kh2[j_end][d2 ^ ((j_end & 7u) * 4u)]);
                    float k0, k1, k2, k3;
                    hix2_unpack_h2_word(ku.x, k0, k1);
                    hix2_unpack_h2_word(ku.y, k2, k3);
                    const float be = s_bexp[j_end];
                    const f32x4 kf = { k0 * be, k1 * be, k2 * be, k3 * be };
                    #pragma unroll
                    for (uint32_t p = 0u; p < kPairs; ++p) {
                        suma[p] += s_m[row_a[p]][j_end] * kf;
                        sumb[p] += s_m[row_b[p]][j_end] * kf;
                    }
                }
            }
        }
        #pragma unroll
        for (uint32_t p = 0u; p < kPairs; ++p) {
            const uint2 pka = make_uint2(hix2_pack_h2_bits(suma[p][0], suma[p][1]), hix2_pack_h2_bits(suma[p][2], suma[p][3]));
            const uint2 pkb = make_uint2(hix2_pack_h2_bits(sumb[p][0], sumb[p][1]), hix2_pack_h2_bits(sumb[p][2], sumb[p][3]));
            w_pk_reg[p * 2u + 0u] = pka;
            w_pk_reg[p * 2u + 1u] = pkb;
        }
    }
    __syncthreads();
    #pragma unroll
    for (uint32_t p = 0u; p < kPairs; ++p) {
        *reinterpret_cast<uint2*>(&smem.qk.s_kh2[row_a[p]][d2 ^ ((row_a[p] & 7u) * 4u)]) =
            act_a[p] ? w_pk_reg[p * 2u + 0u] : make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(&smem.qk.s_kh2[row_b[p]][d2 ^ ((row_b[p] & 7u) * 4u)]) =
            act_b[p] ? w_pk_reg[p * 2u + 1u] : make_uint2(0u, 0u);
    }
    __syncthreads();
    #pragma unroll
    for (uint32_t p = 0u; p < kPairs; ++p) {
        if (act_a[p]) *reinterpret_cast<G_PTR(uint2)>(w_base + static_cast<uint64_t>(row_a[p]) * 128u + d4) = w_pk_reg[p * 2u + 0u];
        if (act_b[p]) *reinterpret_cast<G_PTR(uint2)>(w_base + static_cast<uint64_t>(row_b[p]) * 128u + d4) = w_pk_reg[p * 2u + 1u];
    }

    // Q_eff = diag(exp(G) * inv_q) @ Q_raw - P @ W -> qeff_out_va (half2)
    {
        f32x4 pwa[kPairs];
        f32x4 pwb[kPairs];
        #pragma unroll
        for (uint32_t p = 0u; p < kPairs; ++p) {
            pwa[p] = f32x4{0.0f, 0.0f, 0.0f, 0.0f};
            pwb[p] = f32x4{0.0f, 0.0f, 0.0f, 0.0f};
        }
        if (any_act) {
            if constexpr (BT == 32u) {
                const uint32_t j_lim1 = (j_end < 15u) ? j_end : 15u;
                for (uint32_t j = 0u; j + 1u <= j_lim1; j += 2u) {
                    const uint2 wu0 = *reinterpret_cast<const uint2*>(&smem.qk.s_kh2[j][d2 ^ ((j & 7u) * 4u)]);
                    const uint2 wu1 = *reinterpret_cast<const uint2*>(&smem.qk.s_kh2[j + 1u][d2 ^ (((j + 1u) & 7u) * 4u)]);
                    float pa0[kPairs], pb0[kPairs], pa1[kPairs], pb1[kPairs];
                    #pragma unroll
                    for (uint32_t p = 0u; p < kPairs; ++p) {
                        const float2 ra = *reinterpret_cast<const float2*>(&s_p[row_a[p]][j]);
                        const float2 rb = *reinterpret_cast<const float2*>(&s_p[row_b[p]][j]);
                        pa0[p] = ra.x;
                        pa1[p] = ra.y;
                        pb0[p] = rb.x;
                        pb1[p] = rb.y;
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    float w0, w1, w2, w3;
                    hix2_unpack_h2_word(wu0.x, w0, w1);
                    hix2_unpack_h2_word(wu0.y, w2, w3);
                    const f32x4 wf0 = { w0, w1, w2, w3 };
                    hix2_unpack_h2_word(wu1.x, w0, w1);
                    hix2_unpack_h2_word(wu1.y, w2, w3);
                    const f32x4 wf1 = { w0, w1, w2, w3 };
                    #pragma unroll
                    for (uint32_t p = 0u; p < kPairs; ++p) {
                        pwa[p] += pa0[p] * wf0 + pa1[p] * wf1;
                        pwb[p] += pb0[p] * wf0 + pb1[p] * wf1;
                    }
                }
                if ((j_lim1 & 1u) == 0u) {
                    const uint2 wu = *reinterpret_cast<const uint2*>(&smem.qk.s_kh2[j_lim1][d2 ^ ((j_lim1 & 7u) * 4u)]);
                    float w0, w1, w2, w3;
                    hix2_unpack_h2_word(wu.x, w0, w1);
                    hix2_unpack_h2_word(wu.y, w2, w3);
                    const f32x4 wf = { w0, w1, w2, w3 };
                    #pragma unroll
                    for (uint32_t p = 0u; p < kPairs; ++p) {
                        pwa[p] += s_p[row_a[p]][j_lim1] * wf;
                        pwb[p] += s_p[row_b[p]][j_lim1] * wf;
                    }
                }
                if (j_end >= 16u) {
                    for (uint32_t j = 16u; j + 1u <= j_end; j += 2u) {
                        const uint2 wu0 = *reinterpret_cast<const uint2*>(&smem.qk.s_kh2[j][d2 ^ ((j & 7u) * 4u)]);
                        const uint2 wu1 = *reinterpret_cast<const uint2*>(&smem.qk.s_kh2[j + 1u][d2 ^ (((j + 1u) & 7u) * 4u)]);
                        float pb0[kPairs], pb1[kPairs];
                        #pragma unroll
                        for (uint32_t p = 0u; p < kPairs; ++p) {
                            const float2 rb = *reinterpret_cast<const float2*>(&s_p[row_b[p]][j]);
                            pb0[p] = rb.x;
                            pb1[p] = rb.y;
                        }
                        __builtin_amdgcn_sched_barrier(0);
                        float w0, w1, w2, w3;
                        hix2_unpack_h2_word(wu0.x, w0, w1);
                        hix2_unpack_h2_word(wu0.y, w2, w3);
                        const f32x4 wf0 = { w0, w1, w2, w3 };
                        hix2_unpack_h2_word(wu1.x, w0, w1);
                        hix2_unpack_h2_word(wu1.y, w2, w3);
                        const f32x4 wf1 = { w0, w1, w2, w3 };
                        #pragma unroll
                        for (uint32_t p = 0u; p < kPairs; ++p) {
                            pwb[p] += pb0[p] * wf0 + pb1[p] * wf1;
                        }
                    }
                    if ((j_end & 1u) == 0u) {
                        const uint2 wu = *reinterpret_cast<const uint2*>(&smem.qk.s_kh2[j_end][d2 ^ ((j_end & 7u) * 4u)]);
                        float w0, w1, w2, w3;
                        hix2_unpack_h2_word(wu.x, w0, w1);
                        hix2_unpack_h2_word(wu.y, w2, w3);
                        const f32x4 wf = { w0, w1, w2, w3 };
                        #pragma unroll
                        for (uint32_t p = 0u; p < kPairs; ++p) {
                            pwb[p] += s_p[row_b[p]][j_end] * wf;
                        }
                    }
                }
            } else {
                for (uint32_t j = 0u; j + 1u <= j_end; j += 2u) {
                    const uint2 wu0 = *reinterpret_cast<const uint2*>(&smem.qk.s_kh2[j][d2 ^ ((j & 7u) * 4u)]);
                    const uint2 wu1 = *reinterpret_cast<const uint2*>(&smem.qk.s_kh2[j + 1u][d2 ^ (((j + 1u) & 7u) * 4u)]);
                    float pa0[kPairs], pb0[kPairs], pa1[kPairs], pb1[kPairs];
                    #pragma unroll
                    for (uint32_t p = 0u; p < kPairs; ++p) {
                        pa0[p] = s_p[row_a[p]][j];
                        pb0[p] = s_p[row_b[p]][j];
                        pa1[p] = s_p[row_a[p]][j + 1u];
                        pb1[p] = s_p[row_b[p]][j + 1u];
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    float w0, w1, w2, w3;
                    hix2_unpack_h2_word(wu0.x, w0, w1);
                    hix2_unpack_h2_word(wu0.y, w2, w3);
                    const f32x4 wf0 = { w0, w1, w2, w3 };
                    hix2_unpack_h2_word(wu1.x, w0, w1);
                    hix2_unpack_h2_word(wu1.y, w2, w3);
                    const f32x4 wf1 = { w0, w1, w2, w3 };
                    #pragma unroll
                    for (uint32_t p = 0u; p < kPairs; ++p) {
                        pwa[p] += pa0[p] * wf0 + pa1[p] * wf1;
                        pwb[p] += pb0[p] * wf0 + pb1[p] * wf1;
                    }
                }
                if ((j_end & 1u) == 0u) {
                    const uint2 wu = *reinterpret_cast<const uint2*>(&smem.qk.s_kh2[j_end][d2 ^ ((j_end & 7u) * 4u)]);
                    float w0, w1, w2, w3;
                    hix2_unpack_h2_word(wu.x, w0, w1);
                    hix2_unpack_h2_word(wu.y, w2, w3);
                    const f32x4 wf = { w0, w1, w2, w3 };
                    #pragma unroll
                    for (uint32_t p = 0u; p < kPairs; ++p) {
                        pwa[p] += s_p[row_a[p]][j_end] * wf;
                        pwb[p] += s_p[row_b[p]][j_end] * wf;
                    }
                }
            }
        }
        // Prefetch V_scaled from global during Q_eff stores (smem.s_f32 only overwritten after __syncthreads())
        uint2 v_reg[BT / 8u];
        #pragma unroll
        for (uint32_t b = 0u; b < BT / 8u; ++b) {
            const uint32_t t = wave + b * 8u;
            if (t < c_len) {
                v_reg[b] = *reinterpret_cast<G_CPTR(uint2)>(
                    qkv_base + static_cast<uint64_t>(t) * qkv_stride + v_off + hv * 128u + d4);
            } else {
                v_reg[b] = make_uint2(0u, 0u);
            }
        }
        if (any_act) {
            #pragma unroll
            for (uint32_t p = 0u; p < kPairs; ++p) {
                if (act_a[p]) {
                    const uint32_t ia = row_a[p];
                    const uint2 qu = *reinterpret_cast<const uint2*>(&smem.qk.s_qh2[ia][d2 ^ ((ia & 7u) * 4u)]);
                    float q0, q1, q2, q3;
                    hix2_unpack_h2_word(qu.x, q0, q1);
                    hix2_unpack_h2_word(qu.y, q2, q3);
                    const float sc_a = s_qsc[ia];
                    const uint2 pka = make_uint2(
                        hix2_pack_h2_bits(sc_a * q0 - pwa[p][0], sc_a * q1 - pwa[p][1]),
                        hix2_pack_h2_bits(sc_a * q2 - pwa[p][2], sc_a * q3 - pwa[p][3]));
                    *reinterpret_cast<G_PTR(uint2)>(qeff_base + static_cast<uint64_t>(ia) * 128u + d4) = pka;
                }
                if (act_b[p]) {
                    const uint32_t ib = row_b[p];
                    const uint2 qu = *reinterpret_cast<const uint2*>(&smem.qk.s_qh2[ib][d2 ^ ((ib & 7u) * 4u)]);
                    float q0, q1, q2, q3;
                    hix2_unpack_h2_word(qu.x, q0, q1);
                    hix2_unpack_h2_word(qu.y, q2, q3);
                    const float sc_b = s_qsc[ib];
                    const uint2 pkb = make_uint2(
                        hix2_pack_h2_bits(sc_b * q0 - pwb[p][0], sc_b * q1 - pwb[p][1]),
                        hix2_pack_h2_bits(sc_b * q2 - pwb[p][2], sc_b * q3 - pwb[p][3]));
                    *reinterpret_cast<G_PTR(uint2)>(qeff_base + static_cast<uint64_t>(ib) * 128u + d4) = pkb;
                }
            }
        }
        __syncthreads();

        // V_scaled = diag(beta) @ V -> smem.s_f32
        #pragma unroll
        for (uint32_t b = 0u; b < BT / 8u; ++b) {
            const uint32_t t = wave + b * 8u;
            f32x4 vf = {0.0f, 0.0f, 0.0f, 0.0f};
            if (t < c_len) {
                float v0, v1, v2, v3;
                hix2_unpack_h2_word(v_reg[b].x, v0, v1);
                hix2_unpack_h2_word(v_reg[b].y, v2, v3);
                const float bt_v = s_beta[t];
                vf = f32x4{ bt_v * v0, bt_v * v1, bt_v * v2, bt_v * v3 };
            }
            *reinterpret_cast<f32x4*>(&smem.s_f32[t][d4]) = vf;
        }
    }
    __syncthreads();

    // U_v = T @ V_scaled -> uv_out_va (f32x4) and smem.s_f32
    f32x4 uv_reg[kPairs * 2u];
    {
        f32x4 suma[kPairs];
        f32x4 sumb[kPairs];
        #pragma unroll
        for (uint32_t p = 0u; p < kPairs; ++p) {
            suma[p] = f32x4{0.0f, 0.0f, 0.0f, 0.0f};
            sumb[p] = f32x4{0.0f, 0.0f, 0.0f, 0.0f};
        }
        if (any_act) {
            if constexpr (BT == 32u) {
                const uint32_t j_lim1 = (j_end < 15u) ? j_end : 15u;
                for (uint32_t j = 0u; j + 1u <= j_lim1; j += 2u) {
                    const f32x4 vj0 = *reinterpret_cast<const f32x4*>(&smem.s_f32[j][d4]);
                    const f32x4 vj1 = *reinterpret_cast<const f32x4*>(&smem.s_f32[j + 1u][d4]);
                    float ma0[kPairs], mb0[kPairs], ma1[kPairs], mb1[kPairs];
                    #pragma unroll
                    for (uint32_t p = 0u; p < kPairs; ++p) {
                        const float2 ra = *reinterpret_cast<const float2*>(&s_m[row_a[p]][j]);
                        const float2 rb = *reinterpret_cast<const float2*>(&s_m[row_b[p]][j]);
                        ma0[p] = ra.x;
                        ma1[p] = ra.y;
                        mb0[p] = rb.x;
                        mb1[p] = rb.y;
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    #pragma unroll
                    for (uint32_t p = 0u; p < kPairs; ++p) {
                        suma[p] += ma0[p] * vj0 + ma1[p] * vj1;
                        sumb[p] += mb0[p] * vj0 + mb1[p] * vj1;
                    }
                }
                if ((j_lim1 & 1u) == 0u) {
                    const f32x4 vj = *reinterpret_cast<const f32x4*>(&smem.s_f32[j_lim1][d4]);
                    #pragma unroll
                    for (uint32_t p = 0u; p < kPairs; ++p) {
                        suma[p] += s_m[row_a[p]][j_lim1] * vj;
                        sumb[p] += s_m[row_b[p]][j_lim1] * vj;
                    }
                }
                if (j_end >= 16u) {
                    for (uint32_t j = 16u; j + 1u <= j_end; j += 2u) {
                        const f32x4 vj0 = *reinterpret_cast<const f32x4*>(&smem.s_f32[j][d4]);
                        const f32x4 vj1 = *reinterpret_cast<const f32x4*>(&smem.s_f32[j + 1u][d4]);
                        float mb0[kPairs], mb1[kPairs];
                        #pragma unroll
                        for (uint32_t p = 0u; p < kPairs; ++p) {
                            const float2 rb = *reinterpret_cast<const float2*>(&s_m[row_b[p]][j]);
                            mb0[p] = rb.x;
                            mb1[p] = rb.y;
                        }
                        __builtin_amdgcn_sched_barrier(0);
                        #pragma unroll
                        for (uint32_t p = 0u; p < kPairs; ++p) {
                            sumb[p] += mb0[p] * vj0 + mb1[p] * vj1;
                        }
                    }
                    if ((j_end & 1u) == 0u) {
                        const f32x4 vj = *reinterpret_cast<const f32x4*>(&smem.s_f32[j_end][d4]);
                        #pragma unroll
                        for (uint32_t p = 0u; p < kPairs; ++p) {
                            sumb[p] += s_m[row_b[p]][j_end] * vj;
                        }
                    }
                }
            } else {
                for (uint32_t j = 0u; j + 1u <= j_end; j += 2u) {
                    const f32x4 vj0 = *reinterpret_cast<const f32x4*>(&smem.s_f32[j][d4]);
                    const f32x4 vj1 = *reinterpret_cast<const f32x4*>(&smem.s_f32[j + 1u][d4]);
                    float ma0[kPairs], mb0[kPairs], ma1[kPairs], mb1[kPairs];
                    #pragma unroll
                    for (uint32_t p = 0u; p < kPairs; ++p) {
                        ma0[p] = s_m[row_a[p]][j];
                        mb0[p] = s_m[row_b[p]][j];
                        ma1[p] = s_m[row_a[p]][j + 1u];
                        mb1[p] = s_m[row_b[p]][j + 1u];
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    #pragma unroll
                    for (uint32_t p = 0u; p < kPairs; ++p) {
                        suma[p] += ma0[p] * vj0 + ma1[p] * vj1;
                        sumb[p] += mb0[p] * vj0 + mb1[p] * vj1;
                    }
                }
                if ((j_end & 1u) == 0u) {
                    const f32x4 vj = *reinterpret_cast<const f32x4*>(&smem.s_f32[j_end][d4]);
                    #pragma unroll
                    for (uint32_t p = 0u; p < kPairs; ++p) {
                        suma[p] += s_m[row_a[p]][j_end] * vj;
                        sumb[p] += s_m[row_b[p]][j_end] * vj;
                    }
                }
            }
        }
        #pragma unroll
        for (uint32_t p = 0u; p < kPairs; ++p) {
            uv_reg[p * 2u + 0u] = suma[p];
            uv_reg[p * 2u + 1u] = sumb[p];
        }
    }
    __syncthreads();
    #pragma unroll
    for (uint32_t p = 0u; p < kPairs; ++p) {
        *reinterpret_cast<f32x4*>(&smem.s_f32[row_a[p]][d4]) = act_a[p] ? uv_reg[p * 2u + 0u] : f32x4{0.0f, 0.0f, 0.0f, 0.0f};
        *reinterpret_cast<f32x4*>(&smem.s_f32[row_b[p]][d4]) = act_b[p] ? uv_reg[p * 2u + 1u] : f32x4{0.0f, 0.0f, 0.0f, 0.0f};
    }
    __syncthreads();
    #pragma unroll
    for (uint32_t p = 0u; p < kPairs; ++p) {
        if (act_a[p]) *reinterpret_cast<G_PTR(f32x4)>(uv_base + static_cast<uint64_t>(row_a[p]) * 128u + d4) = uv_reg[p * 2u + 0u];
        if (act_b[p]) *reinterpret_cast<G_PTR(f32x4)>(uv_base + static_cast<uint64_t>(row_b[p]) * 128u + d4) = uv_reg[p * 2u + 1u];
    }

    // O_intra = P @ U_v -> ointra_out_va (f32x4)
    {
        f32x4 suma[kPairs];
        f32x4 sumb[kPairs];
        #pragma unroll
        for (uint32_t p = 0u; p < kPairs; ++p) {
            suma[p] = f32x4{0.0f, 0.0f, 0.0f, 0.0f};
            sumb[p] = f32x4{0.0f, 0.0f, 0.0f, 0.0f};
        }
        if (any_act) {
            if constexpr (BT == 32u) {
                const uint32_t j_lim1 = (j_end < 15u) ? j_end : 15u;
                for (uint32_t j = 0u; j + 1u <= j_lim1; j += 2u) {
                    const f32x4 uj0 = *reinterpret_cast<const f32x4*>(&smem.s_f32[j][d4]);
                    const f32x4 uj1 = *reinterpret_cast<const f32x4*>(&smem.s_f32[j + 1u][d4]);
                    float pa0[kPairs], pb0[kPairs], pa1[kPairs], pb1[kPairs];
                    #pragma unroll
                    for (uint32_t p = 0u; p < kPairs; ++p) {
                        const float2 ra = *reinterpret_cast<const float2*>(&s_p[row_a[p]][j]);
                        const float2 rb = *reinterpret_cast<const float2*>(&s_p[row_b[p]][j]);
                        pa0[p] = ra.x;
                        pa1[p] = ra.y;
                        pb0[p] = rb.x;
                        pb1[p] = rb.y;
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    #pragma unroll
                    for (uint32_t p = 0u; p < kPairs; ++p) {
                        suma[p] += pa0[p] * uj0 + pa1[p] * uj1;
                        sumb[p] += pb0[p] * uj0 + pb1[p] * uj1;
                    }
                }
                if ((j_lim1 & 1u) == 0u) {
                    const f32x4 uj = *reinterpret_cast<const f32x4*>(&smem.s_f32[j_lim1][d4]);
                    #pragma unroll
                    for (uint32_t p = 0u; p < kPairs; ++p) {
                        suma[p] += s_p[row_a[p]][j_lim1] * uj;
                        sumb[p] += s_p[row_b[p]][j_lim1] * uj;
                    }
                }
                if (j_end >= 16u) {
                    for (uint32_t j = 16u; j + 1u <= j_end; j += 2u) {
                        const f32x4 uj0 = *reinterpret_cast<const f32x4*>(&smem.s_f32[j][d4]);
                        const f32x4 uj1 = *reinterpret_cast<const f32x4*>(&smem.s_f32[j + 1u][d4]);
                        float pb0[kPairs], pb1[kPairs];
                        #pragma unroll
                        for (uint32_t p = 0u; p < kPairs; ++p) {
                            const float2 rb = *reinterpret_cast<const float2*>(&s_p[row_b[p]][j]);
                            pb0[p] = rb.x;
                            pb1[p] = rb.y;
                        }
                        __builtin_amdgcn_sched_barrier(0);
                        #pragma unroll
                        for (uint32_t p = 0u; p < kPairs; ++p) {
                            sumb[p] += pb0[p] * uj0 + pb1[p] * uj1;
                        }
                    }
                    if ((j_end & 1u) == 0u) {
                        const f32x4 uj = *reinterpret_cast<const f32x4*>(&smem.s_f32[j_end][d4]);
                        #pragma unroll
                        for (uint32_t p = 0u; p < kPairs; ++p) {
                            sumb[p] += s_p[row_b[p]][j_end] * uj;
                        }
                    }
                }
            } else {
                for (uint32_t j = 0u; j + 1u <= j_end; j += 2u) {
                    const f32x4 uj0 = *reinterpret_cast<const f32x4*>(&smem.s_f32[j][d4]);
                    const f32x4 uj1 = *reinterpret_cast<const f32x4*>(&smem.s_f32[j + 1u][d4]);
                    float pa0[kPairs], pb0[kPairs], pa1[kPairs], pb1[kPairs];
                    #pragma unroll
                    for (uint32_t p = 0u; p < kPairs; ++p) {
                        pa0[p] = s_p[row_a[p]][j];
                        pb0[p] = s_p[row_b[p]][j];
                        pa1[p] = s_p[row_a[p]][j + 1u];
                        pb1[p] = s_p[row_b[p]][j + 1u];
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    #pragma unroll
                    for (uint32_t p = 0u; p < kPairs; ++p) {
                        suma[p] += pa0[p] * uj0 + pa1[p] * uj1;
                        sumb[p] += pb0[p] * uj0 + pb1[p] * uj1;
                    }
                }
                if ((j_end & 1u) == 0u) {
                    const f32x4 uj = *reinterpret_cast<const f32x4*>(&smem.s_f32[j_end][d4]);
                    #pragma unroll
                    for (uint32_t p = 0u; p < kPairs; ++p) {
                        suma[p] += s_p[row_a[p]][j_end] * uj;
                        sumb[p] += s_p[row_b[p]][j_end] * uj;
                    }
                }
            }
            #pragma unroll
            for (uint32_t p = 0u; p < kPairs; ++p) {
                if (act_a[p]) *reinterpret_cast<G_PTR(f32x4)>(ointra_base + static_cast<uint64_t>(row_a[p]) * 128u + d4) = suma[p];
                if (act_b[p]) *reinterpret_cast<G_PTR(f32x4)>(ointra_base + static_cast<uint64_t>(row_b[p]) * 128u + d4) = sumb[p];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_gdn_chunk_prep_16_f32(Hix2Qwen4GdnChunkPrepArgs args) {
    hix2_qwen4_gdn_chunk_prep_impl<16u>(args);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_gdn_chunk_prep_32_f32(Hix2Qwen4GdnChunkPrepArgs args) {
    hix2_qwen4_gdn_chunk_prep_impl<32u>(args);
}

template <uint32_t BT>
__device__ __forceinline__ void hix2_qwen4_gdn_chunk_scan_impl(Hix2Qwen4GdnChunkScanArgs args) {
    const uint32_t hv = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tile = static_cast<uint32_t>(blockIdx.y);
    const uint32_t num_tiles = static_cast<uint32_t>(gridDim.y);
    const uint32_t M = args.m_tokens;
    if (hv >= args.num_v_heads || (num_tiles != 8u && num_tiles != 12u) ||
        tile >= num_tiles || M == 0u || args.head_dim != 128u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const bool has_tile16 = (num_tiles == 8u);
    const uint32_t tile_rows = has_tile16 ? 16u : ((tile < 8u) ? 11u : 10u);
    const uint32_t j_base = has_tile16 ? (tile * 16u) : ((tile < 8u) ? (tile * 11u) : (88u + (tile - 8u) * 10u));

    union ScanSmem {
        float s_init[16][128];
        struct {
            union {
                uint32_t s_w_h2[BT][76];
                uint16_t s_kend_h[BT][152];
            };
            uint32_t s_qeff_h2[BT][76];
        };
    };
    alignas(16) __shared__ ScanSmem smem;
    alignas(16) __shared__ uint32_t s_state_h2[16][72];
    alignas(16) __shared__ float s_uv_t[16][BT + 4u];
    alignas(16) __shared__ float s_oi[BT][20];
    alignas(16) __shared__ float s_ksc[BT];
    __shared__ float s_red[4];

    G_PTR(float) state_tile = reinterpret_cast<G_PTR(float)>(args.state_io_va) +
                              (static_cast<uint64_t>(hv) * 128u + j_base) * 128u;
    for (uint32_t p = tid; p < tile_rows * 32u; p += 128u) {
        const uint32_t r = p >> 5;
        const uint32_t d4 = (p & 31u) * 4u;
        *reinterpret_cast<f32x4*>(&smem.s_init[r][d4]) =
            *reinterpret_cast<G_CPTR(f32x4)>(state_tile + static_cast<uint64_t>(r) * 128u + d4);
    }
    if (!has_tile16 && (tid & 1u) == 0u) {
        s_state_h2[11][tid >> 1] = 0u;
    }
    __syncthreads();

    float s_reg[16];
    for (uint32_t r = 0u; r < 16u; ++r) {
        s_reg[r] = (r < tile_rows) ? smem.s_init[r][tid] : 0.0f;
    }
    __syncthreads();

    auto pack_state_h2 = [&]() -> float {
        if constexpr (BT == 32u) {
            if (!has_tile16) {
                float amax = 0.0f;
                #pragma unroll
                for (uint32_t r = 0u; r < 11u; ++r) {
                    amax = fmaxf(amax, fabsf(s_reg[r]));
                }
                amax = hix2_wave_max_f32(amax);
                if (lane == 0u) s_red[wave] = amax;
                __syncthreads();
                const float tile_amax = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
                const float sc = (tile_amax > 1.0e-30f) ? (1.0f / tile_amax) : 1.0f;
                const float inv_sc = (tile_amax > 1.0e-30f) ? tile_amax : 1.0f;
                #pragma unroll
                for (uint32_t r_base = 0u; r_base < 11u; r_base += 4u) {
                    const uint32_t rc = (r_base == 8u) ? 3u : 4u;
                    uint32_t pk[4];
                    #pragma unroll
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        if (k < rc) {
                            const float vs = s_reg[r_base + k] * sc;
                            const float partner = hix2_shfl_xor_f32<1>(vs);
                            pk[k] = hix2_pack_h2_bits(vs, partner);
                        }
                    }
                    if ((tid & 1u) == 0u) {
                        const uint32_t half_tid = tid >> 1;
                        #pragma unroll
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            if (k < rc) s_state_h2[r_base + k][half_tid] = pk[k];
                        }
                    }
                }
                return inv_sc;
            }
        }
        float amax = 0.0f;
        #pragma unroll
        for (uint32_t r = 0u; r < 16u; ++r) {
            amax = fmaxf(amax, fabsf(s_reg[r]));
        }
        amax = hix2_wave_max_f32(amax);
        if (lane == 0u) s_red[wave] = amax;
        __syncthreads();
        const float tile_amax = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
        const float sc = (tile_amax > 1.0e-30f) ? (1.0f / tile_amax) : 1.0f;
        const float inv_sc = (tile_amax > 1.0e-30f) ? tile_amax : 1.0f;
        #pragma unroll
        for (uint32_t r_base = 0u; r_base < 16u; r_base += 4u) {
            uint32_t pk[4];
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const float vs = s_reg[r_base + k] * sc;
                const float partner = hix2_shfl_xor_f32<1>(vs);
                pk[k] = hix2_pack_h2_bits(vs, partner);
            }
            if ((tid & 1u) == 0u) {
                const uint32_t half_tid = tid >> 1;
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    s_state_h2[r_base + k][half_tid] = pk[k];
                }
            }
        }
        return inv_sc;
    };

    float inv_s_scale = pack_state_h2();

    const uint64_t head_elems = static_cast<uint64_t>(hv) * M * 128u;
    const uint32_t num_chunks = (M + BT - 1u) / BT;
    G_CPTR(uint32_t) w_head_h2 = reinterpret_cast<G_CPTR(uint32_t)>(args.w_va) + (head_elems >> 1);
    G_CPTR(uint32_t) qeff_head_h2 = reinterpret_cast<G_CPTR(uint32_t)>(args.qeff_va) + (head_elems >> 1);
    G_CPTR(float) kend_head_f32 = reinterpret_cast<G_CPTR(float)>(args.kend_va) + head_elems;
    G_CPTR(uint32_t) kend_q_head_h2 = reinterpret_cast<G_CPTR(uint32_t)>(kend_head_f32);
    G_CPTR(float) kend_sc_head = kend_head_f32 + static_cast<uint64_t>(M) * 64u;
    G_CPTR(float) uv_head = reinterpret_cast<G_CPTR(float)>(args.uv_va) + head_elems;
    G_CPTR(float) ointra_head = reinterpret_cast<G_CPTR(float)>(args.ointra_va) + head_elems;
    G_CPTR(float) decay_head = reinterpret_cast<G_CPTR(float)>(args.decay_va) + static_cast<uint64_t>(hv) * num_chunks;
    const uint32_t y_tok_stride = args.num_v_heads * 128u;
    G_PTR(float) y_head = reinterpret_cast<G_PTR(float)>(args.y_raw_va) + static_cast<uint64_t>(hv) * 128u + j_base;

    const uint32_t k_half = lane & 1u;
    const uint32_t j_grp = (lane >> 1) & 3u;
    const uint32_t t_grp = lane >> 3;

    const uint32_t lt0 = tid >> 4;
    const uint32_t lkw4 = (tid & 15u) * 4u;
    constexpr uint32_t kLoadRows = BT / 8u; // BT=32 -> 4, BT=16 -> 2

    for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t c_start = c * BT;
        const uint32_t c_len = ((M - c_start) < BT) ? (M - c_start) : BT;

        uint4 w_tmp[kLoadRows];
        uint4 q_tmp[kLoadRows];
        #pragma unroll
        for (uint32_t b = 0u; b < kLoadRows; ++b) {
            const uint32_t t = lt0 + b * 8u;
            if (t < c_len) {
                const uint32_t row_off = (c_start + t) * 64u + lkw4;
                w_tmp[b] = *reinterpret_cast<G_CPTR(uint4)>(w_head_h2 + row_off);
                q_tmp[b] = *reinterpret_cast<G_CPTR(uint4)>(qeff_head_h2 + row_off);
            } else {
                w_tmp[b] = make_uint4(0u, 0u, 0u, 0u);
                q_tmp[b] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (uint32_t b = 0u; b < kLoadRows; ++b) {
            const uint32_t t = lt0 + b * 8u;
            *reinterpret_cast<uint4*>(&smem.s_w_h2[t][lkw4]) = w_tmp[b];
            *reinterpret_cast<uint4*>(&smem.s_qeff_h2[t][lkw4]) = q_tmp[b];
        }
        __builtin_amdgcn_sched_barrier(0);
        const float ksc_t = (tid < BT && tid < c_len) ? kend_sc_head[c_start + tid] : 0.0f;
        const uint32_t uv_col = tid & 15u;
        const uint32_t uv_t0 = tid >> 4;
        const bool uv_col_act = (uv_col < tile_rows);
        float uv_tmp[BT / 8u];
        float oi_tmp[BT / 8u];
        #pragma unroll
        for (uint32_t b = 0u; b < BT / 8u; ++b) {
            const uint32_t t = uv_t0 + b * 8u;
            if (t < c_len && uv_col_act) {
                const uint32_t tok_col = (c_start + t) * 128u + j_base + uv_col;
                uv_tmp[b] = uv_head[tok_col];
                oi_tmp[b] = ointra_head[tok_col];
            } else {
                uv_tmp[b] = 0.0f;
                oi_tmp[b] = 0.0f;
            }
        }
        if (tid < BT) {
            s_ksc[tid] = ksc_t;
        }
        #pragma unroll
        for (uint32_t b = 0u; b < BT / 8u; ++b) {
            const uint32_t t = uv_t0 + b * 8u;
            s_uv_t[uv_col][t] = uv_tmp[b];
            s_oi[t][uv_col] = oi_tmp[b];
        }
        __syncthreads();

        if constexpr (BT == 32u) {
            const uint32_t t0 = wave * 8u + t_grp * 2u;
            const uint32_t t1 = t0 + 1u;
            if (!has_tile16) {
                // Fused U_v -= W @ S^T and Y = O_intra + Q_eff @ S^T sharing s_state_h2 loads
                float accW0[3] = {0.0f, 0.0f, 0.0f};
                float accW1[3] = {0.0f, 0.0f, 0.0f};
                float accQ0[3] = {0.0f, 0.0f, 0.0f};
                float accQ1[3] = {0.0f, 0.0f, 0.0f};
                #pragma nounroll
                for (uint32_t p = 0u; p < 8u; ++p) {
                    const uint32_t kw = p * 8u + k_half * 4u;
                    const uint4 sr0 = *reinterpret_cast<const uint4*>(&s_state_h2[j_grp][kw]);
                    const uint4 sr1 = *reinterpret_cast<const uint4*>(&s_state_h2[j_grp + 4u][kw]);
                    const uint4 sr2 = *reinterpret_cast<const uint4*>(&s_state_h2[j_grp + 8u][kw]);
                    uint4 m0 = *reinterpret_cast<const uint4*>(&smem.s_w_h2[t0][kw]);
                    uint4 m1 = *reinterpret_cast<const uint4*>(&smem.s_w_h2[t1][kw]);
                    __builtin_amdgcn_sched_barrier(0);
                    // Compute m0 (t0 W) -> prefetch q0 while computing m1 (t1 W) -> prefetch q1 -> compute q0, q1
                    accW0[0] = hix2_dot2_u32(m0.x, sr0.x, accW0[0]);
                    accW0[1] = hix2_dot2_u32(m0.x, sr1.x, accW0[1]);
                    accW0[2] = hix2_dot2_u32(m0.x, sr2.x, accW0[2]);
                    accW0[0] = hix2_dot2_u32(m0.y, sr0.y, accW0[0]);
                    accW0[1] = hix2_dot2_u32(m0.y, sr1.y, accW0[1]);
                    accW0[2] = hix2_dot2_u32(m0.y, sr2.y, accW0[2]);
                    accW0[0] = hix2_dot2_u32(m0.z, sr0.z, accW0[0]);
                    accW0[1] = hix2_dot2_u32(m0.z, sr1.z, accW0[1]);
                    accW0[2] = hix2_dot2_u32(m0.z, sr2.z, accW0[2]);
                    accW0[0] = hix2_dot2_u32(m0.w, sr0.w, accW0[0]);
                    accW0[1] = hix2_dot2_u32(m0.w, sr1.w, accW0[1]);
                    accW0[2] = hix2_dot2_u32(m0.w, sr2.w, accW0[2]);
                    __builtin_amdgcn_sched_barrier(0);
                    m0 = *reinterpret_cast<const uint4*>(&smem.s_qeff_h2[t0][kw]);
                    accW1[0] = hix2_dot2_u32(m1.x, sr0.x, accW1[0]);
                    accW1[1] = hix2_dot2_u32(m1.x, sr1.x, accW1[1]);
                    accW1[2] = hix2_dot2_u32(m1.x, sr2.x, accW1[2]);
                    accW1[0] = hix2_dot2_u32(m1.y, sr0.y, accW1[0]);
                    accW1[1] = hix2_dot2_u32(m1.y, sr1.y, accW1[1]);
                    accW1[2] = hix2_dot2_u32(m1.y, sr2.y, accW1[2]);
                    accW1[0] = hix2_dot2_u32(m1.z, sr0.z, accW1[0]);
                    accW1[1] = hix2_dot2_u32(m1.z, sr1.z, accW1[1]);
                    accW1[2] = hix2_dot2_u32(m1.z, sr2.z, accW1[2]);
                    accW1[0] = hix2_dot2_u32(m1.w, sr0.w, accW1[0]);
                    accW1[1] = hix2_dot2_u32(m1.w, sr1.w, accW1[1]);
                    accW1[2] = hix2_dot2_u32(m1.w, sr2.w, accW1[2]);
                    __builtin_amdgcn_sched_barrier(0);
                    m1 = *reinterpret_cast<const uint4*>(&smem.s_qeff_h2[t1][kw]);
                    accQ0[0] = hix2_dot2_u32(m0.x, sr0.x, accQ0[0]);
                    accQ0[1] = hix2_dot2_u32(m0.x, sr1.x, accQ0[1]);
                    accQ0[2] = hix2_dot2_u32(m0.x, sr2.x, accQ0[2]);
                    accQ0[0] = hix2_dot2_u32(m0.y, sr0.y, accQ0[0]);
                    accQ0[1] = hix2_dot2_u32(m0.y, sr1.y, accQ0[1]);
                    accQ0[2] = hix2_dot2_u32(m0.y, sr2.y, accQ0[2]);
                    accQ0[0] = hix2_dot2_u32(m0.z, sr0.z, accQ0[0]);
                    accQ0[1] = hix2_dot2_u32(m0.z, sr1.z, accQ0[1]);
                    accQ0[2] = hix2_dot2_u32(m0.z, sr2.z, accQ0[2]);
                    accQ0[0] = hix2_dot2_u32(m0.w, sr0.w, accQ0[0]);
                    accQ0[1] = hix2_dot2_u32(m0.w, sr1.w, accQ0[1]);
                    accQ0[2] = hix2_dot2_u32(m0.w, sr2.w, accQ0[2]);
                    __builtin_amdgcn_sched_barrier(0);
                    accQ1[0] = hix2_dot2_u32(m1.x, sr0.x, accQ1[0]);
                    accQ1[1] = hix2_dot2_u32(m1.x, sr1.x, accQ1[1]);
                    accQ1[2] = hix2_dot2_u32(m1.x, sr2.x, accQ1[2]);
                    accQ1[0] = hix2_dot2_u32(m1.y, sr0.y, accQ1[0]);
                    accQ1[1] = hix2_dot2_u32(m1.y, sr1.y, accQ1[1]);
                    accQ1[2] = hix2_dot2_u32(m1.y, sr2.y, accQ1[2]);
                    accQ1[0] = hix2_dot2_u32(m1.z, sr0.z, accQ1[0]);
                    accQ1[1] = hix2_dot2_u32(m1.z, sr1.z, accQ1[1]);
                    accQ1[2] = hix2_dot2_u32(m1.z, sr2.z, accQ1[2]);
                    accQ1[0] = hix2_dot2_u32(m1.w, sr0.w, accQ1[0]);
                    accQ1[1] = hix2_dot2_u32(m1.w, sr1.w, accQ1[1]);
                    accQ1[2] = hix2_dot2_u32(m1.w, sr2.w, accQ1[2]);
                    __builtin_amdgcn_sched_barrier(0);
                }
                #pragma unroll
                for (uint32_t r = 0u; r < 3u; ++r) {
                    accW0[r] += hix2_shfl_xor_f32<1>(accW0[r]);
                    accW1[r] += hix2_shfl_xor_f32<1>(accW1[r]);
                    accQ0[r] += hix2_shfl_xor_f32<1>(accQ0[r]);
                    accQ1[r] += hix2_shfl_xor_f32<1>(accQ1[r]);
                    const uint32_t jr = j_grp + r * 4u;
                    if (k_half == 0u && jr < tile_rows) {
                        if (t0 < c_len) {
                            s_uv_t[jr][t0] -= accW0[r] * inv_s_scale;
                            s_oi[t0][jr] += accQ0[r] * inv_s_scale;
                        }
                        if (t1 < c_len) {
                            s_uv_t[jr][t1] -= accW1[r] * inv_s_scale;
                            s_oi[t1][jr] += accQ1[r] * inv_s_scale;
                        }
                    }
                }
            } else {
                float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma nounroll
                for (uint32_t p = 0u; p < 8u; ++p) {
                    const uint32_t kw = p * 8u + k_half * 4u;
                    const uint4 w0 = *reinterpret_cast<const uint4*>(&smem.s_w_h2[t0][kw]);
                    const uint4 w1 = *reinterpret_cast<const uint4*>(&smem.s_w_h2[t1][kw]);
                    #pragma unroll
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        const uint32_t jr = j_grp + r * 4u;
                        const uint4 sr = *reinterpret_cast<const uint4*>(&s_state_h2[jr][kw]);
                        acc0[r] = hix2_dot2_u32(w0.x, sr.x, acc0[r]);
                        acc0[r] = hix2_dot2_u32(w0.y, sr.y, acc0[r]);
                        acc0[r] = hix2_dot2_u32(w0.z, sr.z, acc0[r]);
                        acc0[r] = hix2_dot2_u32(w0.w, sr.w, acc0[r]);
                        acc1[r] = hix2_dot2_u32(w1.x, sr.x, acc1[r]);
                        acc1[r] = hix2_dot2_u32(w1.y, sr.y, acc1[r]);
                        acc1[r] = hix2_dot2_u32(w1.z, sr.z, acc1[r]);
                        acc1[r] = hix2_dot2_u32(w1.w, sr.w, acc1[r]);
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    acc0[r] += hix2_shfl_xor_f32<1>(acc0[r]);
                    acc1[r] += hix2_shfl_xor_f32<1>(acc1[r]);
                    const uint32_t jr = j_grp + r * 4u;
                    if (k_half == 0u && jr < tile_rows) {
                        if (t0 < c_len) s_uv_t[jr][t0] -= acc0[r] * inv_s_scale;
                        if (t1 < c_len) s_uv_t[jr][t1] -= acc1[r] * inv_s_scale;
                    }
                }
                float qacc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float qacc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma nounroll
                for (uint32_t p = 0u; p < 8u; ++p) {
                    const uint32_t kw = p * 8u + k_half * 4u;
                    const uint4 q0 = *reinterpret_cast<const uint4*>(&smem.s_qeff_h2[t0][kw]);
                    const uint4 q1 = *reinterpret_cast<const uint4*>(&smem.s_qeff_h2[t1][kw]);
                    #pragma unroll
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        const uint32_t jr = j_grp + r * 4u;
                        const uint4 sr = *reinterpret_cast<const uint4*>(&s_state_h2[jr][kw]);
                        qacc0[r] = hix2_dot2_u32(q0.x, sr.x, qacc0[r]);
                        qacc0[r] = hix2_dot2_u32(q0.y, sr.y, qacc0[r]);
                        qacc0[r] = hix2_dot2_u32(q0.z, sr.z, qacc0[r]);
                        qacc0[r] = hix2_dot2_u32(q0.w, sr.w, qacc0[r]);
                        qacc1[r] = hix2_dot2_u32(q1.x, sr.x, qacc1[r]);
                        qacc1[r] = hix2_dot2_u32(q1.y, sr.y, qacc1[r]);
                        qacc1[r] = hix2_dot2_u32(q1.z, sr.z, qacc1[r]);
                        qacc1[r] = hix2_dot2_u32(q1.w, sr.w, qacc1[r]);
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    qacc0[r] += hix2_shfl_xor_f32<1>(qacc0[r]);
                    qacc1[r] += hix2_shfl_xor_f32<1>(qacc1[r]);
                    const uint32_t jr = j_grp + r * 4u;
                    if (k_half == 0u && jr < tile_rows) {
                        if (t0 < c_len) s_oi[t0][jr] += qacc0[r] * inv_s_scale;
                        if (t1 < c_len) s_oi[t1][jr] += qacc1[r] * inv_s_scale;
                    }
                }
            }
        } else {
            const uint32_t t0 = wave * 4u + t_grp;
            float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma nounroll
            for (uint32_t p = 0u; p < 16u; ++p) {
                const uint32_t kw = p * 4u + k_half * 2u;
                const uint2 w0 = *reinterpret_cast<const uint2*>(&smem.s_w_h2[t0][kw]);
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    const uint32_t jr = j_grp + r * 4u;
                    const uint2 sr = *reinterpret_cast<const uint2*>(&s_state_h2[jr][kw]);
                    acc0[r] = hix2_dot2_u32(w0.x, sr.x, acc0[r]);
                    acc0[r] = hix2_dot2_u32(w0.y, sr.y, acc0[r]);
                    if ((r & 1u) == 1u) __builtin_amdgcn_sched_barrier(0);
                }
            }
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                acc0[r] += hix2_shfl_xor_f32<1>(acc0[r]);
                const uint32_t jr = j_grp + r * 4u;
                if (k_half == 0u && jr < tile_rows && t0 < c_len) {
                    s_uv_t[jr][t0] -= acc0[r] * inv_s_scale;
                }
            }
            float qacc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma nounroll
            for (uint32_t p = 0u; p < 16u; ++p) {
                const uint32_t kw = p * 4u + k_half * 2u;
                const uint2 q0 = *reinterpret_cast<const uint2*>(&smem.s_qeff_h2[t0][kw]);
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    const uint32_t jr = j_grp + r * 4u;
                    const uint2 sr = *reinterpret_cast<const uint2*>(&s_state_h2[jr][kw]);
                    qacc0[r] = hix2_dot2_u32(q0.x, sr.x, qacc0[r]);
                    qacc0[r] = hix2_dot2_u32(q0.y, sr.y, qacc0[r]);
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                qacc0[r] += hix2_shfl_xor_f32<1>(qacc0[r]);
                const uint32_t jr = j_grp + r * 4u;
                if (k_half == 0u && jr < tile_rows && t0 < c_len) {
                    s_oi[t0][jr] += qacc0[r] * inv_s_scale;
                }
            }
        }
        __syncthreads();

        // Overlap K_end global load + coalesced Y store, then scale S after ke_tmp dies
        const float dec_c = decay_head[c];
        uint4 ke_tmp[kLoadRows];
        #pragma unroll
        for (uint32_t b = 0u; b < kLoadRows; ++b) {
            const uint32_t t = lt0 + b * 8u;
            if (t < c_len) {
                ke_tmp[b] = *reinterpret_cast<G_CPTR(uint4)>(kend_q_head_h2 + ((c_start + t) * 64u + lkw4));
            } else {
                ke_tmp[b] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        {
            const uint32_t y_col = tid & 15u;
            const uint32_t y_t0 = tid >> 4;
            if (y_col < tile_rows) {
                #pragma unroll
                for (uint32_t b = 0u; b < BT / 8u; ++b) {
                    const uint32_t t = y_t0 + b * 8u;
                    if (t < c_len) {
                        y_head[(c_start + t) * y_tok_stride + y_col] = s_oi[t][y_col];
                    }
                }
            }
        }
        #pragma unroll
        for (uint32_t b = 0u; b < kLoadRows; ++b) {
            *reinterpret_cast<uint4*>(&smem.s_w_h2[lt0 + b * 8u][lkw4]) = ke_tmp[b];
        }
        __builtin_amdgcn_sched_barrier(0);
        if constexpr (BT == 32u) {
            if (!has_tile16) {
                #pragma unroll
                for (uint32_t r = 0u; r < 11u; ++r) {
                    s_reg[r] *= dec_c;
                }
            } else {
                #pragma unroll
                for (uint32_t r = 0u; r < 16u; ++r) {
                    s_reg[r] *= dec_c;
                }
            }
        } else {
            #pragma unroll
            for (uint32_t r = 0u; r < 16u; ++r) {
                s_reg[r] *= dec_c;
            }
        }
        __syncthreads();

        if constexpr (BT == 16u) {
            #pragma nounroll
            for (uint32_t t_base = 0u; t_base < c_len; t_base += 4u) {
                const f32x4 ksc4 = *reinterpret_cast<const f32x4*>(&s_ksc[t_base]);
                float ke[4];
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    ke[k] = hix2_h_bits2f(smem.s_kend_h[t_base + k][tid]) * ksc4[k];
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (uint32_t r = 0u; r < 16u; ++r) {
                    const f32x4 u = *reinterpret_cast<const f32x4*>(&s_uv_t[r][t_base]);
                    __builtin_amdgcn_sched_barrier(0);
                    float acc = s_reg[r];
                    acc = fmaf(u[0], ke[0], acc);
                    acc = fmaf(u[1], ke[1], acc);
                    acc = fmaf(u[2], ke[2], acc);
                    acc = fmaf(u[3], ke[3], acc);
                    s_reg[r] = acc;
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        } else if (!has_tile16) {
            #pragma nounroll
            for (uint32_t t_base = 0u; t_base < c_len; t_base += 8u) {
                const f32x4 ksc0 = *reinterpret_cast<const f32x4*>(&s_ksc[t_base + 0u]);
                const f32x4 ksc1 = *reinterpret_cast<const f32x4*>(&s_ksc[t_base + 4u]);
                float ke[8];
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    ke[k] = hix2_h_bits2f(smem.s_kend_h[t_base + k][tid]) * ksc0[k];
                    ke[4u + k] = hix2_h_bits2f(smem.s_kend_h[t_base + 4u + k][tid]) * ksc1[k];
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (uint32_t r_base = 0u; r_base < 11u; r_base += 3u) {
                    const uint32_t rc = (r_base == 9u) ? 2u : 3u;
                    f32x4 ua[3];
                    f32x4 ub[3];
                    #pragma unroll
                    for (uint32_t k = 0u; k < 3u; ++k) {
                        if (k < rc) {
                            ua[k] = *reinterpret_cast<const f32x4*>(&s_uv_t[r_base + k][t_base + 0u]);
                            ub[k] = *reinterpret_cast<const f32x4*>(&s_uv_t[r_base + k][t_base + 4u]);
                        }
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    #pragma unroll
                    for (uint32_t tt = 0u; tt < 4u; ++tt) {
                        s_reg[r_base + 0u] = fmaf(ua[0][tt], ke[tt], s_reg[r_base + 0u]);
                        s_reg[r_base + 1u] = fmaf(ua[1][tt], ke[tt], s_reg[r_base + 1u]);
                        if (rc > 2u) s_reg[r_base + 2u] = fmaf(ua[2][tt], ke[tt], s_reg[r_base + 2u]);
                    }
                    #pragma unroll
                    for (uint32_t tt = 0u; tt < 4u; ++tt) {
                        s_reg[r_base + 0u] = fmaf(ub[0][tt], ke[4u + tt], s_reg[r_base + 0u]);
                        s_reg[r_base + 1u] = fmaf(ub[1][tt], ke[4u + tt], s_reg[r_base + 1u]);
                        if (rc > 2u) s_reg[r_base + 2u] = fmaf(ub[2][tt], ke[4u + tt], s_reg[r_base + 2u]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        } else {
            #pragma nounroll
            for (uint32_t t_base = 0u; t_base < c_len; t_base += 4u) {
                const f32x4 ksc4 = *reinterpret_cast<const f32x4*>(&s_ksc[t_base]);
                float ke[4];
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    ke[k] = hix2_h_bits2f(smem.s_kend_h[t_base + k][tid]) * ksc4[k];
                }
                __builtin_amdgcn_sched_barrier(0);
                f32x4 u_cur = *reinterpret_cast<const f32x4*>(&s_uv_t[0u][t_base]);
                #pragma unroll
                for (uint32_t r = 0u; r < 16u; ++r) {
                    f32x4 u_nxt;
                    if (r + 1u < 16u) {
                        u_nxt = *reinterpret_cast<const f32x4*>(&s_uv_t[r + 1u][t_base]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    float acc = s_reg[r];
                    acc = fmaf(u_cur[0], ke[0], acc);
                    acc = fmaf(u_cur[1], ke[1], acc);
                    acc = fmaf(u_cur[2], ke[2], acc);
                    acc = fmaf(u_cur[3], ke[3], acc);
                    s_reg[r] = acc;
                    u_cur = u_nxt;
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        }
        if (c + 1u < num_chunks) {
            inv_s_scale = pack_state_h2();
        }
    }

    if (args.update_state != 0u) {
        __syncthreads();
        #pragma unroll
        for (uint32_t r = 0u; r < 16u; ++r) {
            if (r < tile_rows) smem.s_init[r][tid] = s_reg[r];
        }
        __syncthreads();
        for (uint32_t p = tid; p < tile_rows * 32u; p += 128u) {
            const uint32_t r = p >> 5;
            const uint32_t d4 = (p & 31u) * 4u;
            *reinterpret_cast<G_PTR(f32x4)>(state_tile + static_cast<uint64_t>(r) * 128u + d4) =
                *reinterpret_cast<const f32x4*>(&smem.s_init[r][d4]);
        }
    }
}

extern "C" __global__ __launch_bounds__(128)
void hix2_qwen4_gdn_chunk_scan_16_f32(Hix2Qwen4GdnChunkScanArgs args) {
    hix2_qwen4_gdn_chunk_scan_impl<16u>(args);
}

extern "C" __global__ __launch_bounds__(128)
void hix2_qwen4_gdn_chunk_scan_32_f32(Hix2Qwen4GdnChunkScanArgs args) {
    hix2_qwen4_gdn_chunk_scan_impl<32u>(args);
}
