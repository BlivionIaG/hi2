#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_wmma.h"
#include "hix2_dense_gemm.h"

namespace {

using VitGemmDesign = hix2_gemm_detail::GemmDesign<64, 128, 32, 8, 8, 2, 0, 8, true, 1>;
using q4v_u32x4 = uint32_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float q4v_gelu_tanh(float x) {
    // 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))), clamped exp avoids overflow.
    const float t = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    const float at = fabsf(t);
    if (at >= 10.0f) return (t >= 0.0f) ? x : 0.0f;
    const float e = expf(-2.0f * at);
    const float th = (1.0f - e) / (1.0f + e);
    return 0.5f * x * (1.0f + ((t >= 0.0f) ? th : -th));
}

struct Qwen4VitEpilogue {
    G_PTR(uint16_t) out16;
    G_PTR(uint16_t) resid16;
    G_CPTR(uint16_t) bias16;
    int ldo;
    uint32_t epi;
    bool has_bias;

    struct ColData {
        float b;
    };

    __device__ __forceinline__ ColData load_col(int col, int N) const {
        return ColData{
            (has_bias && col < N) ? hix2_h_bits2f(bias16[col]) : 0.0f,
        };
    }

    __device__ __forceinline__ void store(int row, int col, float v, const ColData& cd) const {
        const size_t at = static_cast<size_t>(row) * ldo + col;
        const float vb = v + cd.b;
        if (epi == HIX2_QWEN4_VIT_EPI_F16) {
            out16[at] = hix2_f2h_bits(v);
        } else if (epi == HIX2_QWEN4_VIT_EPI_F16_BIAS) {
            out16[at] = hix2_f2h_bits(vb);
        } else if (epi == HIX2_QWEN4_VIT_EPI_F16_GELU_TANH) {
            out16[at] = hix2_f2h_bits(q4v_gelu_tanh(vb));
        } else if (epi == HIX2_QWEN4_VIT_EPI_F16_GELU_EXACT) {
            out16[at] = hix2_f2h_bits(hix2_gemm_detail::gelu_erf(vb));
        } else {
            out16[at] = hix2_f2h_bits(hix2_h_bits2f(resid16[at]) + vb);
        }
    }
};

__device__ __forceinline__ void q4v_yx(uint32_t t, uint32_t grid_w, uint32_t merge, uint32_t& y, uint32_t& x) {
    if (merge == 2u) {
        const uint32_t blk = t >> 2;
        const uint32_t r = t & 3u;
        const uint32_t bw = grid_w >> 1;
        y = ((blk / bw) << 1) + (r >> 1);
        x = ((blk % bw) << 1) + (r & 1u);
        return;
    }
    const uint32_t unit = merge * merge;
    const uint32_t blk = t / unit;
    const uint32_t r = t - blk * unit;
    const uint32_t bw = grid_w / merge;
    y = (blk / bw) * merge + (r / merge);
    x = (blk % bw) * merge + (r % merge);
}

} // namespace

// Dense FP16 GEMM + fused bias / GELU(tanh|erf) / residual epilogue.
// grid = (ceil(M/64) * ceil(N/128), 1, 1), block = (128, 1, 1).
extern "C" __global__ __launch_bounds__(VitGemmDesign::T)
void hix2_qwen4_vit_gemm_f16(Hix2Qwen4VitGemmArgs a) {
    const int M = static_cast<int>(a.m_rows);
    const int N = static_cast<int>(a.n_cols);
    const int K = static_cast<int>(a.k_cols);
    if (M <= 0 || N <= 0 || K <= 0) return;

    const int ntn = (N + VitGemmDesign::BN - 1) / VitGemmDesign::BN;
    const int ntm = (M + VitGemmDesign::BM - 1) / VitGemmDesign::BM;
    const int lb = static_cast<int>(blockIdx.x);
    if (lb >= ntm * ntn) return;

    constexpr int GM = VitGemmDesign::RAST;
    const int per_group = GM * ntn;
    const int group = lb / per_group;
    const int first_m = group * GM;
    const int gsz = (ntm - first_m < GM) ? (ntm - first_m) : GM;
    const int tm = first_m + (lb % per_group) % gsz;
    const int tn = (lb % per_group) / gsz;

    const Qwen4VitEpilogue ep{
        reinterpret_cast<G_PTR(uint16_t)>(a.out_va),
        reinterpret_cast<G_PTR(uint16_t)>((a.resid_va != 0ull) ? a.resid_va : a.out_va),
        reinterpret_cast<G_CPTR(uint16_t)>(a.bias_va),
        static_cast<int>(a.ldo),
        a.epi,
        a.bias_va != 0ull,
    };
    hix2_gemm_detail::hix2_dense_gemm_run<VitGemmDesign, true>(
        M, N, K, static_cast<int>(a.ldx), K, tm, tn, a.x_va, a.w_va, ep);
}

// Adds bilinearly interpolated pos_embed (align_corners=true, 2x2 merge-block order) + optional patch_embed.bias.
// grid = (grid_h * grid_w * frames, 1, 1), block = (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_vit_pos_add_f16(Hix2Qwen4VitPosAddArgs a) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t T = a.grid_h * a.grid_w;
    if (T == 0u || a.grid_side == 0u || t >= T * a.frames) return;

    const uint32_t tf = t % T;
    uint32_t y = 0u, x = 0u;
    q4v_yx(tf, a.grid_w, a.merge_size, y, x);

    const uint32_t S = a.grid_side;
    const float fy = (a.grid_h > 1u) ? (static_cast<float>(y) * static_cast<float>(S - 1u) / static_cast<float>(a.grid_h - 1u)) : 0.0f;
    const float fx = (a.grid_w > 1u) ? (static_cast<float>(x) * static_cast<float>(S - 1u) / static_cast<float>(a.grid_w - 1u)) : 0.0f;
    const uint32_t y0 = static_cast<uint32_t>(fy);
    const uint32_t x0 = static_cast<uint32_t>(fx);
    const uint32_t y1 = (y0 + 1u < S) ? (y0 + 1u) : (S - 1u);
    const uint32_t x1 = (x0 + 1u < S) ? (x0 + 1u) : (S - 1u);
    const float dy = fy - static_cast<float>(y0);
    const float dx = fx - static_cast<float>(x0);
    const float w00 = (1.0f - dy) * (1.0f - dx);
    const float w01 = (1.0f - dy) * dx;
    const float w10 = dy * (1.0f - dx);
    const float w11 = dy * dx;

    const uint32_t H = a.hidden_size;
    G_PTR(uint16_t) h_row = reinterpret_cast<G_PTR(uint16_t)>(a.h_io_va) + static_cast<uint64_t>(t) * H;
    G_CPTR(uint16_t) pe = reinterpret_cast<G_CPTR(uint16_t)>(a.pos_embed_va);
    G_CPTR(uint16_t) p00 = pe + (static_cast<uint64_t>(y0) * S + x0) * H;
    G_CPTR(uint16_t) p01 = pe + (static_cast<uint64_t>(y0) * S + x1) * H;
    G_CPTR(uint16_t) p10 = pe + (static_cast<uint64_t>(y1) * S + x0) * H;
    G_CPTR(uint16_t) p11 = pe + (static_cast<uint64_t>(y1) * S + x1) * H;
    G_CPTR(uint16_t) bias = reinterpret_cast<G_CPTR(uint16_t)>(a.bias_va);

    for (uint32_t c = static_cast<uint32_t>(threadIdx.x); c < H; c += 256u) {
        const float pos_v = hix2_round_f16_f(
            w00 * hix2_h_bits2f(p00[c]) + w01 * hix2_h_bits2f(p01[c]) +
            w10 * hix2_h_bits2f(p10[c]) + w11 * hix2_h_bits2f(p11[c]));
        const float b_v = (bias != nullptr) ? hix2_h_bits2f(bias[c]) : 0.0f;
        const float patch_v = hix2_round_f16_f(hix2_h_bits2f(h_row[c]) + b_v);
        h_row[c] = hix2_f2h_bits(patch_v + pos_v);
    }
}

// Applies 2D axial rotary embedding in-place to Q and K inside interleaved [N, 3, num_heads, head_dim].
// grid = (tokens_per_frame * frames, num_heads * 2, 1), block = (64, 1, 1).
extern "C" __global__ __launch_bounds__(64)
void hix2_qwen4_vit_qkv_rope_f16(Hix2Qwen4VitQkvRopeArgs a) {
    const uint32_t tok = static_cast<uint32_t>(blockIdx.x);
    const uint32_t hh = static_cast<uint32_t>(blockIdx.y);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t half = a.head_dim >> 1;
    if (tok >= a.tokens_per_frame * a.frames || hh >= a.num_heads * 2u || tid >= half) return;

    const uint32_t qk = (hh >= a.num_heads) ? 1u : 0u;
    const uint32_t h = qk ? (hh - a.num_heads) : hh;
    G_PTR(uint16_t) p = reinterpret_cast<G_PTR(uint16_t)>(a.qkv_io_va) +
        ((static_cast<uint64_t>(tok) * 3ull + qk) * a.num_heads + h) * a.head_dim;

    uint32_t y = 0u, x = 0u;
    q4v_yx(tok % a.tokens_per_frame, a.grid_w, 2u, y, x);

    const uint32_t qtr = half >> 1;
    const float pos = static_cast<float>((tid < qtr) ? y : x);
    const uint32_t k = (tid < qtr) ? tid : (tid - qtr);
    const float inv_freq = exp2f((-2.0f * static_cast<float>(k) / static_cast<float>(half)) * log2f(a.rope_theta));
    float sn = 0.0f, cs = 0.0f;
    sincosf(pos * inv_freq, &sn, &cs);

    const float v0 = hix2_h_bits2f(p[tid]);
    const float v1 = hix2_h_bits2f(p[tid + half]);
    p[tid] = hix2_f2h_bits(v0 * cs - v1 * sn);
    p[tid + half] = hix2_f2h_bits(v1 * cs + v0 * sn);
}

// Bidirectional segmented ViT attention for head_dim == 72 on interleaved QKV [N, 3, num_heads, 72].
// grid = (ceil(max_seg_len / BQ_GRID), num_heads, num_segs), block = (128, 1, 1).
extern "C" __global__ __launch_bounds__(128)
void hix2_qwen4_vit_attn_f16(Hix2Qwen4VitAttnArgs a) {
    if (a.head_dim != 72u || a.num_heads == 0u) return;
    const uint32_t seg = static_cast<uint32_t>(blockIdx.z);
    if (seg >= a.num_segs) return;

    const uint32_t seg_start = (a.cu_seqlens_va != 0ull) ? reinterpret_cast<G_CPTR(uint32_t)>(a.cu_seqlens_va)[seg] : 0u;
    const uint32_t seg_end = (a.cu_seqlens_va != 0ull) ? reinterpret_cast<G_CPTR(uint32_t)>(a.cu_seqlens_va)[seg + 1u] : a.total_tokens;
    const uint32_t T = (seg_end > seg_start) ? (seg_end - seg_start) : 0u;
    if (T == 0u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t h = static_cast<uint32_t>(blockIdx.y);
    const uint32_t n_h = a.num_heads;
    const float scale = a.scale;
    constexpr float kLog2E = 1.4426950408889634f;
    G_CPTR(uint16_t) qkv = reinterpret_cast<G_CPTR(uint16_t)>(a.qkv_va);
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);

#if defined(HIX2_RDNA3)
    const uint32_t q_blk0 = static_cast<uint32_t>(blockIdx.x) * 128u;
    if (q_blk0 >= T) return;

    constexpr uint32_t kQStride = 88u;  // 80 + 8 halves = 176 B (16B aligned)
    constexpr uint32_t kKStride = 88u;
    constexpr uint32_t kVtStride = 24u; // 16 + 8 halves = 48 B (16B aligned)
    constexpr uint32_t kPStride = 24u;
    __shared__ __attribute__((aligned(16))) uint16_t Qs[128u * kQStride];
    __shared__ __attribute__((aligned(16))) uint16_t Ks[16u * kKStride];
    __shared__ __attribute__((aligned(16))) uint16_t Vt[80u * kVtStride];
    __shared__ __attribute__((aligned(16))) uint16_t Ps[128u * kPStride];

    for (uint32_t i = tid; i < 128u * 10u; i += 128u) {
        const uint32_t row = i / 10u;
        const uint32_t ch = i - row * 10u;
        q4v_u32x4 qv = {0u, 0u, 0u, 0u};
        if (ch < 9u && (q_blk0 + row) < T) {
            const uint64_t base = ((static_cast<uint64_t>(seg_start + q_blk0 + row) * 3ull + 0ull) * n_h + h) * 72ull + ch * 8u;
            qv = *reinterpret_cast<G_CPTR(q4v_u32x4)>(qkv + base);
        }
        *reinterpret_cast<q4v_u32x4*>(&Qs[row * kQStride + ch * 8u]) = qv;
    }

    const uint32_t wave = tid >> 5;
    const int lane = static_cast<int>(tid & 31u);
    const int l16 = lane & 15;
    const uint32_t q_w0 = wave * 32u;

    hix2_f32x8 o_acc[2][5];
    float m_run[2][8];
    float l_run[2][8];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int di = 0; di < 5; ++di) o_acc[mi][di] = hix2_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            m_run[mi][i] = -INFINITY;
            l_run[mi][i] = 0.0f;
        }
    }

    auto qkt_softmax_tile = [&](uint32_t m_off, uint32_t tile0,
                                hix2_f32x8 (&o_row)[5], float (&mr)[8], float (&lr)[8]) {
        const bool key_ok = (tile0 + static_cast<uint32_t>(l16)) < T;
        hix2_f32x8 s_acc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
        for (int di = 0; di < 5; ++di) {
            const uint32_t d0 = static_cast<uint32_t>(di) * 16u;
            const hix2_f16x16 qf = hix2_wmma_pack_f16x16(
                *reinterpret_cast<const v4u32*>(&Qs[(m_off + static_cast<uint32_t>(l16)) * kQStride + d0]),
                *reinterpret_cast<const v4u32*>(&Qs[(m_off + static_cast<uint32_t>(l16)) * kQStride + d0 + 8u]));
            const hix2_f16x16 kf = hix2_wmma_pack_f16x16(
                *reinterpret_cast<const v4u32*>(&Ks[static_cast<uint32_t>(l16) * kKStride + d0]),
                *reinterpret_cast<const v4u32*>(&Ks[static_cast<uint32_t>(l16) * kKStride + d0 + 8u]));
            s_acc = hix2_wmma_f32_f16(qf, kf, s_acc);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float sc = key_ok ? (s_acc[i] * scale) : -INFINITY;
            float mx = sc;
            mx = fmaxf(mx, hix2_shfl_xor_f32<1>(mx));
            mx = fmaxf(mx, hix2_shfl_xor_f32<2>(mx));
            mx = fmaxf(mx, hix2_shfl_xor_f32<4>(mx));
            mx = fmaxf(mx, hix2_shfl_xor_f32<8>(mx));
            const float m_new = fmaxf(mr[i], mx);
            const float corr = (mr[i] == -INFINITY) ? 0.0f : hw_exp2_f32((mr[i] - m_new) * kLog2E);
            const float pf = (key_ok && sc != -INFINITY) ? hw_exp2_f32((sc - m_new) * kLog2E) : 0.0f;
            float lsum = pf;
            lsum += hix2_shfl_xor_f32<1>(lsum);
            lsum += hix2_shfl_xor_f32<2>(lsum);
            lsum += hix2_shfl_xor_f32<4>(lsum);
            lsum += hix2_shfl_xor_f32<8>(lsum);
            lr[i] = lr[i] * corr + lsum;
            mr[i] = m_new;
#pragma unroll
            for (int di = 0; di < 5; ++di) o_row[di][i] *= corr;
            const uint32_t r_loc = m_off + static_cast<uint32_t>(hix2_wmma_row(lane, i));
            Ps[r_loc * kPStride + static_cast<uint32_t>(l16)] = hix2_f2h_bits(pf);
            __builtin_amdgcn_sched_barrier(0);
        }
    };

    auto pv_tile = [&](uint32_t m_off, hix2_f32x8 (&o_row)[5]) {
        const hix2_f16x16 pf = hix2_wmma_pack_f16x16(
            *reinterpret_cast<const v4u32*>(&Ps[(m_off + static_cast<uint32_t>(l16)) * kPStride]),
            *reinterpret_cast<const v4u32*>(&Ps[(m_off + static_cast<uint32_t>(l16)) * kPStride + 8u]));
#pragma unroll
        for (int di = 0; di < 5; ++di) {
            const uint32_t d_off = static_cast<uint32_t>(di) * 16u + static_cast<uint32_t>(l16);
            const hix2_f16x16 vf = hix2_wmma_pack_f16x16(
                *reinterpret_cast<const v4u32*>(&Vt[d_off * kVtStride]),
                *reinterpret_cast<const v4u32*>(&Vt[d_off * kVtStride + 8u]));
            o_row[di] = hix2_wmma_f32_f16(pf, vf, o_row[di]);
            __builtin_amdgcn_sched_barrier(0);
        }
    };

    for (uint32_t tile0 = 0u; tile0 < T; tile0 += 16u) {
        for (uint32_t i = tid; i < 16u * 10u; i += 128u) {
            const uint32_t key = i / 10u;
            const uint32_t ch = i - key * 10u;
            q4v_u32x4 kv = {0u, 0u, 0u, 0u}, vv = {0u, 0u, 0u, 0u};
            if (ch < 9u && (tile0 + key) < T) {
                const uint64_t tok_off = static_cast<uint64_t>(seg_start + tile0 + key) * 3ull;
                const uint64_t kh_off = ((tok_off + 1ull) * n_h + h) * 72ull + ch * 8u;
                const uint64_t vh_off = ((tok_off + 2ull) * n_h + h) * 72ull + ch * 8u;
                kv = *reinterpret_cast<G_CPTR(q4v_u32x4)>(qkv + kh_off);
                vv = *reinterpret_cast<G_CPTR(q4v_u32x4)>(qkv + vh_off);
            }
            *reinterpret_cast<q4v_u32x4*>(&Ks[key * kKStride + ch * 8u]) = kv;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                Vt[(ch * 8u + 2u * static_cast<uint32_t>(j)) * kVtStride + key] = static_cast<uint16_t>(vv[j] & 0xFFFFu);
                Vt[(ch * 8u + 2u * static_cast<uint32_t>(j) + 1u) * kVtStride + key] = static_cast<uint16_t>(vv[j] >> 16);
            }
        }
        __syncthreads();

        qkt_softmax_tile(q_w0, tile0, o_acc[0], m_run[0], l_run[0]);
        __builtin_amdgcn_sched_barrier(0);
        qkt_softmax_tile(q_w0 + 16u, tile0, o_acc[1], m_run[1], l_run[1]);
        __syncthreads();

        pv_tile(q_w0, o_acc[0]);
        __builtin_amdgcn_sched_barrier(0);
        pv_tile(q_w0 + 16u, o_acc[1]);
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t m_off = q_w0 + static_cast<uint32_t>(mi) * 16u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t r_loc = m_off + static_cast<uint32_t>(hix2_wmma_row(lane, i));
            const float inv_l = (l_run[mi][i] > 0.0f) ? (1.0f / l_run[mi][i]) : 0.0f;
#pragma unroll
            for (int di = 0; di < 5; ++di) {
                Qs[r_loc * kQStride + static_cast<uint32_t>(di) * 16u + static_cast<uint32_t>(l16)] =
                    hix2_f2h_bits(o_acc[mi][di][i] * inv_l);
            }
        }
    }
    __syncthreads();

    for (uint32_t i = tid; i < 128u * 9u; i += 128u) {
        const uint32_t row = i / 9u;
        const uint32_t ch = i - row * 9u;
        if (q_blk0 + row < T) {
            *reinterpret_cast<G_PTR(q4v_u32x4)>(out + (static_cast<uint64_t>(seg_start + q_blk0 + row) * n_h + h) * 72ull + ch * 8u) =
                *reinterpret_cast<const q4v_u32x4*>(&Qs[row * kQStride + ch * 8u]);
        }
    }
#else
    const uint32_t q_blk0 = static_cast<uint32_t>(blockIdx.x) * 64u;
    if (q_blk0 >= T) return;

    constexpr uint32_t kBQ = 32u;
    constexpr uint32_t kBKV = 32u;
    constexpr uint32_t kQStride = 40u;  // dwords (80 halves = 160B)
    constexpr uint32_t kKStride = 40u;
    constexpr uint32_t kVStride = 72u;  // dwords (72 packed V pairs per key-pair)
    constexpr uint32_t kPStride = 18u;  // dwords
    __shared__ __attribute__((aligned(16))) uint32_t sQ[kBQ * kQStride];
    __shared__ __attribute__((aligned(16))) uint32_t sK[kBKV * kKStride];
    __shared__ __attribute__((aligned(16))) uint32_t sV[16u * kVStride];
    __shared__ __attribute__((aligned(16))) uint32_t sP[kBQ * kPStride];

    const uint32_t tx = tid & 7u;
    const uint32_t ty = tid >> 3;

    #pragma unroll 1
    for (uint32_t q_off = 0u; q_off < 64u; q_off += kBQ) {
        if (q_blk0 + q_off >= T) break;
        for (uint32_t c = tid; c < kBQ * 9u; c += 128u) {
            const uint32_t row = c / 9u;
            const uint32_t cc = c - row * 9u;
            q4v_u32x4 qv = {0u, 0u, 0u, 0u};
            if (q_blk0 + q_off + row < T) {
                const uint64_t base = ((static_cast<uint64_t>(seg_start + q_blk0 + q_off + row) * 3ull + 0ull) * n_h + h) * 72ull + cc * 8u;
                qv = *reinterpret_cast<G_CPTR(q4v_u32x4)>(qkv + base);
            }
            *reinterpret_cast<q4v_u32x4*>(&sQ[row * kQStride + cc * 4u]) = qv;
        }

        float o[2][9], m[2], l[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            m[i] = -INFINITY;
            l[i] = 0.0f;
#pragma unroll
            for (int u = 0; u < 9; ++u) o[i][u] = 0.0f;
        }

        for (uint32_t tile0 = 0u; tile0 < T; tile0 += kBKV) {
            __syncthreads();
            for (uint32_t c = tid; c < kBKV * 9u; c += 128u) {
                const uint32_t row = c / 9u;
                const uint32_t cc = c - row * 9u;
                q4v_u32x4 kv = {0u, 0u, 0u, 0u};
                if (tile0 + row < T) {
                    const uint64_t base = ((static_cast<uint64_t>(seg_start + tile0 + row) * 3ull + 1ull) * n_h + h) * 72ull + cc * 8u;
                    kv = *reinterpret_cast<G_CPTR(q4v_u32x4)>(qkv + base);
                }
                *reinterpret_cast<q4v_u32x4*>(&sK[row * kKStride + cc * 4u]) = kv;
            }
            for (uint32_t c = tid; c < 16u * 9u; c += 128u) {
                const uint32_t tp = c / 9u;
                const uint32_t cc = c - tp * 9u;
                q4v_u32x4 va = {0u, 0u, 0u, 0u}, vb = {0u, 0u, 0u, 0u};
                if (tile0 + 2u * tp < T) {
                    const uint64_t base = ((static_cast<uint64_t>(seg_start + tile0 + 2u * tp) * 3ull + 2ull) * n_h + h) * 72ull + cc * 8u;
                    va = *reinterpret_cast<G_CPTR(q4v_u32x4)>(qkv + base);
                }
                if (tile0 + 2u * tp + 1u < T) {
                    const uint64_t base = ((static_cast<uint64_t>(seg_start + tile0 + 2u * tp + 1u) * 3ull + 2ull) * n_h + h) * 72ull + cc * 8u;
                    vb = *reinterpret_cast<G_CPTR(q4v_u32x4)>(qkv + base);
                }
                const q4v_u32x4 lo4 = {
                    __builtin_amdgcn_perm(vb[0], va[0], 0x05040100u),
                    __builtin_amdgcn_perm(vb[0], va[0], 0x07060302u),
                    __builtin_amdgcn_perm(vb[1], va[1], 0x05040100u),
                    __builtin_amdgcn_perm(vb[1], va[1], 0x07060302u),
                };
                const q4v_u32x4 hi4 = {
                    __builtin_amdgcn_perm(vb[2], va[2], 0x05040100u),
                    __builtin_amdgcn_perm(vb[2], va[2], 0x07060302u),
                    __builtin_amdgcn_perm(vb[3], va[3], 0x05040100u),
                    __builtin_amdgcn_perm(vb[3], va[3], 0x07060302u),
                };
                *reinterpret_cast<q4v_u32x4*>(&sV[tp * kVStride + cc * 8u]) = lo4;
                *reinterpret_cast<q4v_u32x4*>(&sV[tp * kVStride + cc * 8u + 4u]) = hi4;
            }
            __syncthreads();

            float s[2][4];
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) s[i][j] = 0.0f;

#pragma unroll 1
            for (uint32_t kk = 0u; kk < 18u; ++kk) {
                uint2 qa[2];
                qa[0] = *reinterpret_cast<const uint2*>(&sQ[ty * kQStride + 2u * kk]);
                qa[1] = *reinterpret_cast<const uint2*>(&sQ[(ty + 16u) * kQStride + 2u * kk]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint2 kb = *reinterpret_cast<const uint2*>(
                        &sK[(2u * tx + 16u * static_cast<uint32_t>(j >> 1) + static_cast<uint32_t>(j & 1)) * kKStride + 2u * kk]);
                    s[0][j] = hix2_dot2_u32(qa[0].y, kb.y, hix2_dot2_u32(qa[0].x, kb.x, s[0][j]));
                    s[1][j] = hix2_dot2_u32(qa[1].y, kb.y, hix2_dot2_u32(qa[1].x, kb.x, s[1][j]));
                }
            }

            const uint32_t kcol0 = tile0 + 2u * tx;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float mx = -INFINITY;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const bool valid = (kcol0 + 16u * static_cast<uint32_t>(j >> 1) + static_cast<uint32_t>(j & 1)) < T;
                    s[i][j] = valid ? (s[i][j] * scale) : -INFINITY;
                    mx = fmaxf(mx, s[i][j]);
                }
                mx = fmaxf(mx, hix2_shfl_xor_f32<1>(mx));
                mx = fmaxf(mx, hix2_shfl_xor_f32<2>(mx));
                mx = fmaxf(mx, hix2_shfl_xor_f32<4>(mx));
                const float m_new = fmaxf(m[i], mx);
                const float corr = (m[i] == -INFINITY) ? 0.0f : hw_exp2_f32((m[i] - m_new) * kLog2E);
                float rs = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float p = (s[i][j] == -INFINITY) ? 0.0f : hw_exp2_f32((s[i][j] - m_new) * kLog2E);
                    s[i][j] = p;
                    rs += p;
                }
                rs += hix2_shfl_xor_f32<1>(rs);
                rs += hix2_shfl_xor_f32<2>(rs);
                rs += hix2_shfl_xor_f32<4>(rs);
                l[i] = l[i] * corr + rs;
                m[i] = m_new;
#pragma unroll
                for (int u = 0; u < 9; ++u) o[i][u] *= corr;
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    sP[(ty + 16u * static_cast<uint32_t>(i)) * kPStride + tx + 8u * static_cast<uint32_t>(u)] =
                        hix2_pack_h2_bits(s[i][2 * u], s[i][2 * u + 1]);
                }
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

#pragma unroll 1
            for (uint32_t t2 = 0u; t2 < 8u; ++t2) {
                const uint2 pa0 = *reinterpret_cast<const uint2*>(&sP[ty * kPStride + 2u * t2]);
                const uint2 pa1 = *reinterpret_cast<const uint2*>(&sP[(ty + 16u) * kPStride + 2u * t2]);
#pragma unroll
                for (int tt = 0; tt < 2; ++tt) {
                    const uint32_t pk0 = (tt != 0) ? pa0.y : pa0.x;
                    const uint32_t pk1 = (tt != 0) ? pa1.y : pa1.x;
                    const uint32_t tp = 2u * t2 + static_cast<uint32_t>(tt);
#pragma unroll
                    for (int u = 0; u < 9; ++u) {
                        const uint32_t vw = sV[tp * kVStride + 8u * static_cast<uint32_t>(u) + tx];
                        o[0][u] = hix2_dot2_u32(pk0, vw, o[0][u]);
                        o[1][u] = hix2_dot2_u32(pk1, vw, o[1][u]);
                    }
                }
            }
        }

#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float inv = (l[i] > 0.0f) ? (1.0f / l[i]) : 0.0f;
            const uint32_t qi = q_blk0 + q_off + ty + 16u * static_cast<uint32_t>(i);
            if (qi < T) {
                G_PTR(uint16_t) dst = out + (static_cast<uint64_t>(seg_start + qi) * n_h + h) * 72ull + tx;
#pragma unroll
                for (int u = 0; u < 9; ++u) {
                    dst[8u * static_cast<uint32_t>(u)] = hix2_f2h_bits(o[i][u] * inv);
                }
            }
        }
        __syncthreads();
    }
#endif
}

// Scatters encoded visual embeddings [n_vis, hidden_size] into text hidden buffer [m_tokens, hidden_size].
// grid = (n_vis, 1, 1), block = (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_embed_inject_f16(Hix2Qwen4EmbedInjectArgs a) {
    const uint32_t i = static_cast<uint32_t>(blockIdx.x);
    if (i >= a.n_vis || a.hidden_size == 0u) return;
    const uint32_t dst_row = reinterpret_cast<G_CPTR(uint32_t)>(a.dst_pos_va)[i];
    const uint32_t H = a.hidden_size;
    if ((H & 7u) == 0u && ((a.x_io_va | a.vis_emb_va) & 15ull) == 0ull) {
        const uint32_t v4s = H >> 3;
        G_CPTR(uint4) src4 = reinterpret_cast<G_CPTR(uint4)>(a.vis_emb_va) + static_cast<uint64_t>(i) * v4s;
        G_PTR(uint4) dst4 = reinterpret_cast<G_PTR(uint4)>(a.x_io_va) + static_cast<uint64_t>(dst_row) * v4s;
        for (uint32_t c = static_cast<uint32_t>(threadIdx.x); c < v4s; c += 256u) {
            dst4[c] = src4[c];
        }
        return;
    }
    G_CPTR(uint16_t) src = reinterpret_cast<G_CPTR(uint16_t)>(a.vis_emb_va) + static_cast<uint64_t>(i) * H;
    G_PTR(uint16_t) dst = reinterpret_cast<G_PTR(uint16_t)>(a.x_io_va) + static_cast<uint64_t>(dst_row) * H;
    for (uint32_t c = static_cast<uint32_t>(threadIdx.x); c < H; c += 256u) {
        dst[c] = src[c];
    }
}
