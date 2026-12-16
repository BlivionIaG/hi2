// LFM3-VL vision tower kernels (token layout = 2x2 merge blocks, raster over blocks, raster inside a block).
#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_wmma.h"

namespace {

typedef uint32_t lfm3v_u32x4 __attribute__((ext_vector_type(4)));

// (y, x) of token `t` of a grid_h x grid_w frame in merge-block order.
__device__ __forceinline__ void lfm3v_yx(uint32_t t, uint32_t grid_w, uint32_t& y, uint32_t& x) {
    const uint32_t blk = t >> 2, r = t & 3u, bw = grid_w >> 1;
    y = ((blk / bw) << 1) + (r >> 1);
    x = ((blk % bw) << 1) + (r & 1u);
}

__device__ __forceinline__ uint32_t lfm3v_token(uint32_t y, uint32_t x, uint32_t grid_w) {
    return ((((y >> 1) * (grid_w >> 1)) + (x >> 1)) << 2) + ((y & 1u) << 1) + (x & 1u);
}

} // namespace

// out = C * round(dwconv3x3(round(B*x)))  with zero padding on the raster grid of each frame.
// grid=(tokens), block=(channels/8)  (8 channels per thread, 16-byte loads).
extern "C" __global__ __launch_bounds__(128)
void hix2_lfm3_vconv_f16(Hix2Lfm3VConvArgs a) {
    G_CPTR(uint16_t) __restrict__ bcx = reinterpret_cast<G_CPTR(uint16_t)>(a.bcx_va);
    G_CPTR(uint16_t) __restrict__ w = reinterpret_cast<G_CPTR(uint16_t)>(a.w_va);
    G_PTR(uint16_t) __restrict__ out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    const uint32_t ch = a.channels, tok = blockIdx.x;
    const uint32_t c0 = threadIdx.x * 8u;
    if (c0 >= ch) return;
    const uint32_t frame = tok / a.tokens_per_frame, tf = tok % a.tokens_per_frame;
    const uint64_t fbase = static_cast<uint64_t>(frame) * a.tokens_per_frame;
    uint32_t y, x;
    lfm3v_yx(tf, a.grid_w, y, x);
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
#pragma unroll
    for (int dy = -1; dy <= 1; ++dy) {
#pragma unroll
        for (int dx = -1; dx <= 1; ++dx) {
            const int yy = static_cast<int>(y) + dy, xx = static_cast<int>(x) + dx;
            if (yy < 0 || xx < 0 || yy >= static_cast<int>(a.grid_h) || xx >= static_cast<int>(a.grid_w)) continue;
            const uint64_t row = (fbase + lfm3v_token(static_cast<uint32_t>(yy), static_cast<uint32_t>(xx), a.grid_w)) * 3ull * ch;
            const lfm3v_u32x4 bv = *reinterpret_cast<G_CPTR(lfm3v_u32x4)>(bcx + row + c0);
            const lfm3v_u32x4 xv = *reinterpret_cast<G_CPTR(lfm3v_u32x4)>(bcx + row + 2ull * ch + c0);
            const int tap = (dy + 1) * 3 + (dx + 1);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float b0, b1, x0, x1;
                hix2_unpack_h2_word(bv[i], b0, b1);
                hix2_unpack_h2_word(xv[i], x0, x1);
                acc[2 * i] += hix2_h_bits2f(w[static_cast<uint64_t>(c0 + 2 * i) * 9u + tap]) * hix2_round_f16_f(b0 * x0);
                acc[2 * i + 1] += hix2_h_bits2f(w[static_cast<uint64_t>(c0 + 2 * i + 1) * 9u + tap]) * hix2_round_f16_f(b1 * x1);
            }
        }
    }
    const uint64_t crow = static_cast<uint64_t>(tok) * 3ull * ch + ch;
    const lfm3v_u32x4 cv = *reinterpret_cast<G_CPTR(lfm3v_u32x4)>(bcx + crow + c0);
    lfm3v_u32x4 ov;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float c0f, c1f;
        hix2_unpack_h2_word(cv[i], c0f, c1f);
        ov[i] = hix2_pack_h2_bits(c0f * hix2_round_f16_f(acc[2 * i]), c1f * hix2_round_f16_f(acc[2 * i + 1]));
    }
    *reinterpret_cast<G_PTR(lfm3v_u32x4)>(out + static_cast<uint64_t>(tok) * ch + c0) = ov;
}

// Per-head RMSNorm (weight * round(x*inv)) then axial 2-D RoPE (rotate_half pairs j, j+hd/2; first hd/4 pairs rotate
// by the row, the rest by the column), in place. grid=(tokens, n_q + n_kv), block=(32), head_dim == 64.
extern "C" __global__ __launch_bounds__(32)
void hix2_lfm3_vqk_prep_f16(Hix2Lfm3VQkPrepArgs a) {
    const uint32_t tok = blockIdx.x, hh = blockIdx.y, lane = threadIdx.x;
    const bool is_q = hh < a.n_q;
    const uint32_t nh = is_q ? a.n_q : a.n_kv, h = is_q ? hh : hh - a.n_q;
    G_PTR(uint16_t) p = reinterpret_cast<G_PTR(uint16_t)>(is_q ? a.q_va : a.k_va) + (static_cast<uint64_t>(tok) * nh + h) * 64u;
    G_CPTR(uint16_t) w = reinterpret_cast<G_CPTR(uint16_t)>(is_q ? a.q_norm_w_va : a.k_norm_w_va);
    const float x0 = hix2_h_bits2f(p[lane]), x1 = hix2_h_bits2f(p[lane + 32u]);
    const float inv = rsqrtf(hix2_wave_sum_f32(x0 * x0 + x1 * x1) / 64.0f + a.eps);
    const float n0 = hix2_round_f16_f(hix2_round_f16_f(x0 * inv) * hix2_h_bits2f(w[lane]));
    const float n1 = hix2_round_f16_f(hix2_round_f16_f(x1 * inv) * hix2_h_bits2f(w[lane + 32u]));
    uint32_t y, x;
    lfm3v_yx(tok % a.tokens_per_frame, a.grid_w, y, x);
    const float pos = static_cast<float>(lane < 16u ? y : x);
    const float inv_freq = 1.0f / powf(a.rope_theta, static_cast<float>(2u * (lane & 15u)) / 32.0f);
    float sn, cs;
    sincosf(pos * inv_freq, &sn, &cs);
    p[lane] = hix2_f2h_bits(n0 * cs - n1 * sn);
    p[lane + 32u] = hix2_f2h_bits(n1 * cs + n0 * sn);
}

// Bidirectional GQA attention inside each frame, head_dim == 64. grid=(ceil(T/128), n_q, frames), block=(128):
// RDNA3 uses Wave32 WMMA 16x16x16 (32 query rows/wave across 16-key tiles); RDNA2 uses cooperative Qs LDS + V_DOT2
// with coalesced Q/O 128-bit memory accesses and reduced VGPR footprint.
extern "C" __global__ __launch_bounds__(128)
void hix2_lfm3_vattn_f16(Hix2Lfm3VAttnArgs a) {
    G_CPTR(uint16_t) __restrict__ q = reinterpret_cast<G_CPTR(uint16_t)>(a.q_va);
    G_CPTR(uint16_t) __restrict__ k = reinterpret_cast<G_CPTR(uint16_t)>(a.k_va);
    G_CPTR(uint16_t) __restrict__ v = reinterpret_cast<G_CPTR(uint16_t)>(a.v_va);
    G_PTR(uint16_t) __restrict__ out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    const uint32_t T = a.tokens_per_frame, n_q = a.n_q, n_kv = a.n_kv;
    const uint32_t tid = threadIdx.x, h = blockIdx.y, kvh = h / (n_q / n_kv);
    const uint64_t fbase = static_cast<uint64_t>(blockIdx.z) * T;
    const uint32_t q_blk0 = blockIdx.x * 128u;
    constexpr float kScale = 0.125f;
    constexpr float kLog2E = 1.4426950408889634f;

#if defined(HIX2_RDNA3)
    constexpr uint32_t kQStride = 72u; // 64 + 8 halves = 144 B (16B aligned)
    constexpr uint32_t kKStride = 72u;
    constexpr uint32_t kVtStride = 24u; // 16 + 8 halves = 48 B (16B aligned)
    constexpr uint32_t kPStride = 24u;
    __shared__ __attribute__((aligned(16))) uint16_t Qs[128u * kQStride];
    __shared__ __attribute__((aligned(16))) uint16_t Ks[16u * kKStride];
    __shared__ __attribute__((aligned(16))) uint16_t Vt[64u * kVtStride];
    __shared__ __attribute__((aligned(16))) uint16_t Ps[128u * kPStride];

    for (uint32_t i = tid; i < 128u * 8u; i += 128u) {
        const uint32_t row = i >> 3, ch = i & 7u;
        lfm3v_u32x4 qv = {0u, 0u, 0u, 0u};
        if (q_blk0 + row < T) {
            qv = *reinterpret_cast<G_CPTR(lfm3v_u32x4)>(q + ((fbase + q_blk0 + row) * n_q + h) * 64u + ch * 8u);
        }
        *reinterpret_cast<lfm3v_u32x4*>(&Qs[row * kQStride + ch * 8u]) = qv;
    }

    const uint32_t wave = tid >> 5;
    const int lane = static_cast<int>(tid & 31u);
    const int l16 = lane & 15;
    const uint32_t q_w0 = wave * 32u;

    hix2_f32x8 o_acc[2][4];
    float m_run[2][8];
    float l_run[2][8];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int di = 0; di < 4; ++di) o_acc[mi][di] = hix2_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            m_run[mi][i] = -INFINITY;
            l_run[mi][i] = 0.0f;
        }
    }

    auto qkt_softmax_tile = [&](uint32_t m_off, uint32_t tile0,
                                hix2_f32x8 (&o_row)[4], float (&mr)[8], float (&lr)[8]) {
        const bool key_ok = (tile0 + static_cast<uint32_t>(l16)) < T;
        hix2_f32x8 s_acc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
        for (int di = 0; di < 4; ++di) {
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
            const float sc = key_ok ? (s_acc[i] * kScale) : -INFINITY;
            float mx = sc;
            mx = fmaxf(mx, hix2_shfl_xor_f32<1>(mx));
            mx = fmaxf(mx, hix2_shfl_xor_f32<2>(mx));
            mx = fmaxf(mx, hix2_shfl_xor_f32<4>(mx));
            mx = fmaxf(mx, hix2_shfl_xor_f32<8>(mx));
            const float m_new = fmaxf(mr[i], mx);
            const float corr = (mr[i] == -INFINITY) ? 0.0f : hw_exp2_f32((mr[i] - m_new) * kLog2E);
            const float pf = (key_ok && sc != -INFINITY) ? hix2_round_f16_f(hw_exp2_f32((sc - m_new) * kLog2E)) : 0.0f;
            float lsum = pf;
            lsum += hix2_shfl_xor_f32<1>(lsum);
            lsum += hix2_shfl_xor_f32<2>(lsum);
            lsum += hix2_shfl_xor_f32<4>(lsum);
            lsum += hix2_shfl_xor_f32<8>(lsum);
            lr[i] = lr[i] * corr + lsum;
            mr[i] = m_new;
#pragma unroll
            for (int di = 0; di < 4; ++di) o_row[di][i] *= corr;
            const uint32_t r_loc = m_off + static_cast<uint32_t>(hix2_wmma_row(lane, i));
            Ps[r_loc * kPStride + static_cast<uint32_t>(l16)] = hix2_f2h_bits(pf);
            __builtin_amdgcn_sched_barrier(0);
        }
    };

    auto pv_tile = [&](uint32_t m_off, hix2_f32x8 (&o_row)[4]) {
        const hix2_f16x16 pf = hix2_wmma_pack_f16x16(
            *reinterpret_cast<const v4u32*>(&Ps[(m_off + static_cast<uint32_t>(l16)) * kPStride]),
            *reinterpret_cast<const v4u32*>(&Ps[(m_off + static_cast<uint32_t>(l16)) * kPStride + 8u]));
#pragma unroll
        for (int di = 0; di < 4; ++di) {
            const uint32_t d_off = static_cast<uint32_t>(di) * 16u + static_cast<uint32_t>(l16);
            const hix2_f16x16 vf = hix2_wmma_pack_f16x16(
                *reinterpret_cast<const v4u32*>(&Vt[d_off * kVtStride]),
                *reinterpret_cast<const v4u32*>(&Vt[d_off * kVtStride + 8u]));
            o_row[di] = hix2_wmma_f32_f16(pf, vf, o_row[di]);
            __builtin_amdgcn_sched_barrier(0);
        }
    };

    for (uint32_t tile0 = 0u; tile0 < T; tile0 += 16u) {
        const uint32_t key = tid >> 3, ch = tid & 7u;
        lfm3v_u32x4 kv = {0u, 0u, 0u, 0u}, vv = {0u, 0u, 0u, 0u};
        if (tile0 + key < T) {
            const uint64_t base = ((fbase + tile0 + key) * n_kv + kvh) * 64u + ch * 8u;
            kv = *reinterpret_cast<G_CPTR(lfm3v_u32x4)>(k + base);
            vv = *reinterpret_cast<G_CPTR(lfm3v_u32x4)>(v + base);
        }
        *reinterpret_cast<lfm3v_u32x4*>(&Ks[key * kKStride + ch * 8u]) = kv;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            Vt[(ch * 8u + 2u * static_cast<uint32_t>(j)) * kVtStride + key] = static_cast<uint16_t>(vv[j] & 0xFFFFu);
            Vt[(ch * 8u + 2u * static_cast<uint32_t>(j) + 1u) * kVtStride + key] = static_cast<uint16_t>(vv[j] >> 16);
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
            const float inv_l = 1.0f / l_run[mi][i];
#pragma unroll
            for (int di = 0; di < 4; ++di) {
                Qs[r_loc * kQStride + static_cast<uint32_t>(di) * 16u + static_cast<uint32_t>(l16)] =
                    hix2_f2h_bits(o_acc[mi][di][i] * inv_l);
            }
        }
    }
    __syncthreads();

    for (uint32_t i = tid; i < 128u * 8u; i += 128u) {
        const uint32_t row = i >> 3, ch = i & 7u;
        if (q_blk0 + row < T) {
            *reinterpret_cast<G_PTR(lfm3v_u32x4)>(out + ((fbase + q_blk0 + row) * n_q + h) * 64u + ch * 8u) =
                *reinterpret_cast<const lfm3v_u32x4*>(&Qs[row * kQStride + ch * 8u]);
        }
    }
#else
    constexpr uint32_t kBQ = 64u;
    constexpr uint32_t kBKV = 32u;
    constexpr uint32_t kQStride = 36u;
    constexpr uint32_t kKStride = 36u;
    constexpr uint32_t kPStride = 18u;
    constexpr uint32_t kVStride = 64u;
    __shared__ __attribute__((aligned(16))) uint32_t sQ[kBQ * kQStride];
    __shared__ __attribute__((aligned(16))) uint32_t sK[kBKV * kKStride];
    __shared__ __attribute__((aligned(16))) uint32_t sV[16u * kVStride];
    __shared__ __attribute__((aligned(16))) uint32_t sP[kBQ * kPStride];

    const uint32_t tx = tid & 7u, ty = tid >> 3;

    #pragma unroll 1
    for (uint32_t q_off = 0u; q_off < 128u; q_off += kBQ) {
        if (q_blk0 + q_off >= T) break;
        #pragma unroll
        for (uint32_t v = 0u; v < 4u; ++v) {
            const uint32_t c = tid + v * 128u, row = c >> 3, cc = c & 7u;
            lfm3v_u32x4 qv = {0u, 0u, 0u, 0u};
            if (q_blk0 + q_off + row < T) {
                qv = *reinterpret_cast<G_CPTR(lfm3v_u32x4)>(
                    q + ((fbase + q_blk0 + q_off + row) * n_q + h) * 64u + cc * 8u);
            }
            *reinterpret_cast<lfm3v_u32x4*>(&sQ[row * kQStride + cc * 4u]) = qv;
        }

        float o[4][8], m[4], l[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            m[i] = -INFINITY;
            l[i] = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) o[i][j] = 0.0f;
        }

        for (uint32_t tile0 = 0u; tile0 < T; tile0 += kBKV) {
            __syncthreads();
#pragma unroll
            for (uint32_t v = 0u; v < 2u; ++v) {
                const uint32_t c = tid + v * 128u, row = c >> 3, cc = c & 7u;
                lfm3v_u32x4 kv = {0u, 0u, 0u, 0u};
                if (tile0 + row < T) {
                    kv = *reinterpret_cast<G_CPTR(lfm3v_u32x4)>(
                        k + ((fbase + tile0 + row) * n_kv + kvh) * 64u + cc * 8u);
                }
                *reinterpret_cast<lfm3v_u32x4*>(&sK[row * kKStride + cc * 4u]) = kv;
            }
            {
                const uint32_t tp = tid >> 3, cc = tid & 7u;
                lfm3v_u32x4 va = {0u, 0u, 0u, 0u}, vb = {0u, 0u, 0u, 0u};
                if (tile0 + 2u * tp < T) {
                    va = *reinterpret_cast<G_CPTR(lfm3v_u32x4)>(
                        v + ((fbase + tile0 + 2u * tp) * n_kv + kvh) * 64u + cc * 8u);
                }
                if (tile0 + 2u * tp + 1u < T) {
                    vb = *reinterpret_cast<G_CPTR(lfm3v_u32x4)>(
                        v + ((fbase + tile0 + 2u * tp + 1u) * n_kv + kvh) * 64u + cc * 8u);
                }
                const lfm3v_u32x4 lo4 = {
                    __builtin_amdgcn_perm(vb[0], va[0], 0x05040100u),
                    __builtin_amdgcn_perm(vb[0], va[0], 0x07060302u),
                    __builtin_amdgcn_perm(vb[1], va[1], 0x05040100u),
                    __builtin_amdgcn_perm(vb[1], va[1], 0x07060302u),
                };
                const lfm3v_u32x4 hi4 = {
                    __builtin_amdgcn_perm(vb[2], va[2], 0x05040100u),
                    __builtin_amdgcn_perm(vb[2], va[2], 0x07060302u),
                    __builtin_amdgcn_perm(vb[3], va[3], 0x05040100u),
                    __builtin_amdgcn_perm(vb[3], va[3], 0x07060302u),
                };
                *reinterpret_cast<lfm3v_u32x4*>(&sV[tp * kVStride + cc * 8u]) = lo4;
                *reinterpret_cast<lfm3v_u32x4*>(&sV[tp * kVStride + cc * 8u + 4u]) = hi4;
            }
            __syncthreads();

            float s[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) s[i][j] = 0.0f;

#pragma unroll 1
            for (uint32_t kk = 0u; kk < 16u; ++kk) {
                uint2 qa[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    qa[i] = *reinterpret_cast<const uint2*>(&sQ[(ty + 16u * static_cast<uint32_t>(i)) * kQStride + 2u * kk]);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint2 kb = *reinterpret_cast<const uint2*>(
                        &sK[(2u * tx + 16u * static_cast<uint32_t>(j >> 1) + static_cast<uint32_t>(j & 1)) * kKStride + 2u * kk]);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        s[i][j] = hix2_dot2_u32(qa[i].y, kb.y, hix2_dot2_u32(qa[i].x, kb.x, s[i][j]));
                    }
                }
            }

            const uint32_t kcol0 = tile0 + 2u * tx;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float mx = -INFINITY;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const bool valid = (kcol0 + 16u * static_cast<uint32_t>(j >> 1) + static_cast<uint32_t>(j & 1)) < T;
                    s[i][j] = valid ? (s[i][j] * kScale) : -INFINITY;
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
                    const float p = (s[i][j] == -INFINITY) ? 0.0f : hix2_round_f16_f(hw_exp2_f32((s[i][j] - m_new) * kLog2E));
                    s[i][j] = p;
                    rs += p;
                }
                l[i] = l[i] * corr + rs;
                m[i] = m_new;
#pragma unroll
                for (int j = 0; j < 8; ++j) o[i][j] *= corr;
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    sP[(ty + 16u * static_cast<uint32_t>(i)) * kPStride + tx + 8u * static_cast<uint32_t>(u)] =
                        hix2_pack_h2_bits(s[i][2 * u], s[i][2 * u + 1]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

#pragma unroll 1
            for (uint32_t t2 = 0u; t2 < 8u; ++t2) {
                uint2 pa[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    pa[i] = *reinterpret_cast<const uint2*>(&sP[(ty + 16u * static_cast<uint32_t>(i)) * kPStride + 2u * t2]);
                }
#pragma unroll
                for (int tt = 0; tt < 2; ++tt) {
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const uint2 vv = *reinterpret_cast<const uint2*>(&sV[(2u * t2 + static_cast<uint32_t>(tt)) * kVStride + 2u * tx + 16u * static_cast<uint32_t>(u)]);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const uint32_t pk = (tt != 0) ? pa[i].y : pa[i].x;
                            o[i][2 * u] = hix2_dot2_u32(pk, vv.x, o[i][2 * u]);
                            o[i][2 * u + 1] = hix2_dot2_u32(pk, vv.y, o[i][2 * u + 1]);
                        }
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }
            }
        }

#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float lt = l[i];
            lt += hix2_shfl_xor_f32<1>(lt);
            lt += hix2_shfl_xor_f32<2>(lt);
            lt += hix2_shfl_xor_f32<4>(lt);
            const float inv = 1.0f / lt;
            const uint32_t qi = q_blk0 + q_off + ty + 16u * static_cast<uint32_t>(i);
            if (qi < T) {
                G_PTR(uint32_t) dst = reinterpret_cast<G_PTR(uint32_t)>(
                    out + ((fbase + qi) * n_q + h) * 64u + 2u * tx);
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    dst[8u * static_cast<uint32_t>(u)] = hix2_pack_h2_bits(o[i][2 * u] * inv, o[i][2 * u + 1] * inv);
                }
            }
        }
        __syncthreads();
    }
#endif
}

// ---- image preprocessing ---------------------------------------------------------------------------------------

namespace {

// Resize taps are evaluated in fp64 (a few ops per output pixel) so u8 tie-rounding matches the fp64 reference.
__device__ __forceinline__ double lfm3p_cubic(double x) {
    const double t = fabs(x);
    if (t < 1.0) return ((1.5 * t - 2.5) * t) * t + 1.0;                // a = -0.5
    if (t < 2.0) return (((-0.5 * t + 2.5) * t) - 4.0) * t + 2.0;
    return 0.0;
}

// Tap range and weight normaliser of output index `i` (PIL BICUBIC, antialiased on downscale).
__device__ __forceinline__ void lfm3p_taps(uint32_t i, uint32_t in_n, uint32_t out_n, int& x0, int& n, double& center,
                                           double& fscale, double& inv_sum) {
    const double scale = static_cast<double>(in_n) / static_cast<double>(out_n);
    fscale = fmax(scale, 1.0);
    center = (static_cast<double>(i) + 0.5) * scale;
    const double support = 2.0 * fscale;
    x0 = max(static_cast<int>(center - support + 0.5), 0);
    const int x1 = min(static_cast<int>(center + support + 0.5), static_cast<int>(in_n));
    n = x1 - x0;
    double sum = 0.0;
    for (int j = 0; j < n; ++j) sum += lfm3p_cubic((static_cast<double>(x0 + j) + 0.5 - center) / fscale);
    inv_sum = 1.0 / sum;
}

__device__ __forceinline__ uint32_t lfm3p_clamp_u8(float v) {
    return static_cast<uint32_t>(fminf(fmaxf(rintf(v), 0.0f), 255.0f));
}
__device__ __forceinline__ uint32_t lfm3p_clamp_u8(double v) {
    return static_cast<uint32_t>(fmin(fmax(rint(v), 0.0), 255.0));
}

} // namespace

extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_nv12_to_rgb(Hix2Lfm3Nv12ToRgbArgs a) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= a.width * a.height) return;
    const uint32_t y = i / a.width, x = i - y * a.width;
    G_CPTR(uint8_t) yp = reinterpret_cast<G_CPTR(uint8_t)>(a.y_va);
    G_PTR(uint8_t) out = reinterpret_cast<G_PTR(uint8_t)>(a.rgb_va) + static_cast<size_t>(i) * 3u;
    const float yy = static_cast<float>(yp[static_cast<size_t>(y) * a.y_pitch + x]);
    if (a.is_gray != 0u) {
        const uint32_t g = lfm3p_clamp_u8(yy);
        out[0] = out[1] = out[2] = static_cast<uint8_t>(g);
        return;
    }
    G_CPTR(uint8_t) uvp = reinterpret_cast<G_CPTR(uint8_t)>(a.uv_va) + static_cast<size_t>(y >> 1) * a.uv_pitch + (x & ~1u);
    const float cb = static_cast<float>(uvp[0]) - 128.0f, cr = static_cast<float>(uvp[1]) - 128.0f;
    out[0] = static_cast<uint8_t>(lfm3p_clamp_u8(yy + 1.402f * cr));
    out[1] = static_cast<uint8_t>(lfm3p_clamp_u8(yy - 0.344136f * cb - 0.714136f * cr));
    out[2] = static_cast<uint8_t>(lfm3p_clamp_u8(yy + 1.772f * cb));
}

// grid = ceil(out_w * in_h / 128); one thread per (row, output column).
extern "C" __global__ __launch_bounds__(128)
void hix2_lfm3_resize_h(Hix2Lfm3ResizeArgs a) {
    constexpr int kCachedTaps = 12;
    __shared__ double s_w[128][kCachedTaps];
    const uint32_t id = blockIdx.x * 128u + threadIdx.x;
    if (id >= a.out_w * a.in_h) return;
    const uint32_t y = id / a.out_w, ox = id - y * a.out_w;
    const double scale = static_cast<double>(a.in_w) / static_cast<double>(a.out_w);
    const double fscale = fmax(scale, 1.0);
    const double center = (static_cast<double>(ox) + 0.5) * scale;
    const double support = 2.0 * fscale;
    const int x0 = max(static_cast<int>(center - support + 0.5), 0);
    const int x1 = min(static_cast<int>(center + support + 0.5), static_cast<int>(a.in_w));
    const int n = x1 - x0;
    const double inv_fscale = 1.0 / fscale;
    double sum = 0.0;
    for (int j = 0; j < n; ++j) {
        const double w_raw = lfm3p_cubic((static_cast<double>(x0 + j) + 0.5 - center) * inv_fscale);
        if (j < kCachedTaps) s_w[threadIdx.x][j] = w_raw;
        sum += w_raw;
    }
    const double inv_sum = 1.0 / sum;
    G_CPTR(uint8_t) row = reinterpret_cast<G_CPTR(uint8_t)>(a.src_va) + static_cast<size_t>(y) * a.in_w * 3u;
    double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0;
    for (int j = 0; j < n; ++j) {
        const double w_raw = (j < kCachedTaps)
            ? s_w[threadIdx.x][j]
            : lfm3p_cubic((static_cast<double>(x0 + j) + 0.5 - center) * inv_fscale);
        const double w = w_raw * inv_sum;
        G_CPTR(uint8_t) p = row + static_cast<size_t>(x0 + j) * 3u;
        acc0 += w * static_cast<double>(p[0]);
        acc1 += w * static_cast<double>(p[1]);
        acc2 += w * static_cast<double>(p[2]);
    }
    G_PTR(uint8_t) o = reinterpret_cast<G_PTR(uint8_t)>(a.dst_va) + (static_cast<size_t>(y) * a.out_w + ox) * 3u;
    o[0] = static_cast<uint8_t>(lfm3p_clamp_u8(acc0));
    o[1] = static_cast<uint8_t>(lfm3p_clamp_u8(acc1));
    o[2] = static_cast<uint8_t>(lfm3p_clamp_u8(acc2));
}

// src = mid [in_h, out_w, 3] u8 (in_w field = out_w), dst = patches f16. grid = ceil(out_w * out_h / 128).
// Patch row layout [channel][temporal=2][16][16]; an image is repeated over the two temporal slots (t_mode 0), a video
// pair writes one frame per slot (t_mode 1 then 2).
extern "C" __global__ __launch_bounds__(128)
void hix2_lfm3_resize_v_patchify(Hix2Lfm3ResizeArgs a) {
    constexpr int kMaxCachedVTaps = 64;
    __shared__ double s_w[2][kMaxCachedVTaps];
    __shared__ int s_y0[2];
    __shared__ int s_n[2];

    const uint32_t total = a.out_w * a.out_h;
    const uint32_t id0 = blockIdx.x * 128u;
    const uint32_t id_end = (id0 + 127u < total) ? (id0 + 127u) : (total - 1u);
    const uint32_t oy0 = (id0 < total) ? (id0 / a.out_w) : 0u;
    const uint32_t oy_end = (id0 < total) ? (id_end / a.out_w) : 0u;
    const bool use_cache = (id0 < total) && (oy_end - oy0 <= 1u);

    if (use_cache) {
        const uint32_t half = threadIdx.x >> 6;
        const uint32_t j = threadIdx.x & 63u;
        const uint32_t r = oy0 + half;
        if (r <= oy_end) {
            int r_y0, r_n;
            double center, fscale, inv_sum;
            lfm3p_taps(r, a.in_h, a.out_h, r_y0, r_n, center, fscale, inv_sum);
            if (j == 0u) {
                s_y0[half] = r_y0;
                s_n[half] = r_n;
            }
            if (static_cast<int>(j) < r_n) {
                s_w[half][j] = lfm3p_cubic((static_cast<double>(r_y0 + static_cast<int>(j)) + 0.5 - center) / fscale) * inv_sum;
            }
        }
    }
    __syncthreads();

    const uint32_t id = id0 + threadIdx.x;
    if (id >= total) return;
    const uint32_t oy = id / a.out_w, ox = id - oy * a.out_w;
    G_CPTR(uint8_t) col = reinterpret_cast<G_CPTR(uint8_t)>(a.src_va) + static_cast<size_t>(ox) * 3u;
    double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0;
    if (use_cache && s_n[oy - oy0] <= kMaxCachedVTaps) {
        const uint32_t slot = oy - oy0;
        const int y0 = s_y0[slot];
        const int n = s_n[slot];
        for (int j = 0; j < n; ++j) {
            const double w = s_w[slot][j];
            G_CPTR(uint8_t) p = col + static_cast<size_t>(y0 + j) * a.out_w * 3u;
            acc0 += w * static_cast<double>(p[0]);
            acc1 += w * static_cast<double>(p[1]);
            acc2 += w * static_cast<double>(p[2]);
        }
    } else {
        int y0, n;
        double center, fscale, inv_sum;
        lfm3p_taps(oy, a.in_h, a.out_h, y0, n, center, fscale, inv_sum);
        for (int j = 0; j < n; ++j) {
            const double w = lfm3p_cubic((static_cast<double>(y0 + j) + 0.5 - center) / fscale) * inv_sum;
            G_CPTR(uint8_t) p = col + static_cast<size_t>(y0 + j) * a.out_w * 3u;
            acc0 += w * static_cast<double>(p[0]);
            acc1 += w * static_cast<double>(p[1]);
            acc2 += w * static_cast<double>(p[2]);
        }
    }
    const uint32_t tok = lfm3v_token(oy >> 4, ox >> 4, a.out_w >> 4);
    G_PTR(_Float16) row = reinterpret_cast<G_PTR(_Float16)>(a.dst_va) + static_cast<size_t>(tok) * 1536u + ((oy & 15u) << 4) + (ox & 15u);
    const float v0 = static_cast<float>(lfm3p_clamp_u8(acc0)) * (1.0f / 127.5f) - 1.0f;
    const float v1 = static_cast<float>(lfm3p_clamp_u8(acc1)) * (1.0f / 127.5f) - 1.0f;
    const float v2 = static_cast<float>(lfm3p_clamp_u8(acc2)) * (1.0f / 127.5f) - 1.0f;
    const _Float16 h0 = static_cast<_Float16>(v0), h1 = static_cast<_Float16>(v1), h2 = static_cast<_Float16>(v2);
    if (a.t_mode != 2u) { row[0] = h0; row[512] = h1; row[1024] = h2; }
    if (a.t_mode != 1u) { row[256] = h0; row[768] = h1; row[1280] = h2; }
}
