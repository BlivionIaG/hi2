#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_rdna.h"
#include "hix2_wmma.h"
#include "hix2_dense_gemm.h"

static constexpr int kHeadDim = 64;
static constexpr int kPatchPixels = 20;
static constexpr int kPatchK = 1200;
static constexpr int kCellPixels = 40;
static constexpr int kCellElems = 40 * 40 * 3;
static constexpr int kMaxHidden = 1024;
static constexpr int kNV = kMaxHidden / 128;

using f16x2 = _Float16 __attribute__((ext_vector_type(2)));
using u32x2 = unsigned int __attribute__((ext_vector_type(2)));
using u32x4 = unsigned int __attribute__((ext_vector_type(4)));

__device__ __forceinline__ unsigned pack_h2(float a, float b) {
    const f16x2 v = {static_cast<_Float16>(a), static_cast<_Float16>(b)};
    return __builtin_bit_cast(unsigned, v);
}

__device__ __forceinline__ float gelu_erf(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

__device__ __forceinline__ int find_image(G_CPTR(int) meta, int n_img, int t) {
    int lo = 0, hi = n_img - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (meta[mid * 4 + 2] <= t) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

__device__ __forceinline__ void patch_yx(int jp, int cols, int& y, int& x) {
    const int cell = jp >> 2, sub = jp & 3;
    y = 2 * (cell / cols) + (sub >> 1);
    x = 2 * (cell % cols) + (sub & 1);
}

__device__ __forceinline__ float round_bf16(float x) {
    unsigned u = __builtin_bit_cast(unsigned, x);
    u += 0x7fffu + ((u >> 16) & 1u);
    return __builtin_bit_cast(float, u & 0xffff0000u);
}

__device__ __forceinline__ float clip_mean(int ch) {
    return ch == 0 ? 0.48145466f : (ch == 1 ? 0.4578275f : 0.40821073f);
}

__device__ __forceinline__ float clip_std(int ch) {
    return ch == 0 ? 0.26862954f : (ch == 1 ? 0.26130258f : 0.27577711f);
}

__device__ __forceinline__ _Float16 pixel_value(float raw, int ch, uint32_t mode) {
    if (mode == HIX2_VIT_PIXEL_EXACT) {
        return static_cast<_Float16>(__fdiv_rn(__fsub_rn(__fmul_rn(2.0f, raw), 255.0f), 255.0f));
    }
    const float mean = clip_mean(ch), sd = clip_std(ch);
    const float clip = round_bf16(__fdiv_rn(__fsub_rn(__fdiv_rn(raw, 255.0f), mean), sd));
    const float pe = __fsub_rn(__fmul_rn(2.0f, __fadd_rn(__fmul_rn(clip, sd), mean)), 1.0f);
    return static_cast<_Float16>(round_bf16(pe));
}

extern "C" __global__ __launch_bounds__(256)
void hix2_vit_gather_patches(Hix2VitGatherArgs args) {
    const int64_t v = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (v >= static_cast<int64_t>(args.n_vec)) return;
    const auto raw = reinterpret_cast<G_CPTR(_Float16)>(args.raw_va);
    const auto out = reinterpret_cast<G_PTR(_Float16)>(args.out_va);

    const int kpad = static_cast<int>(args.kpad);
    const int vpr = kpad >> 2;
    const int64_t row = v / vpr;
    const int k = static_cast<int>(v - row * vpr) * 4;
    f16x2 o01 = {0, 0}, o23 = {0, 0};
    if (k < kPatchK) {
        const int64_t cell = row >> 2;
        const int sub = static_cast<int>(row & 3);
        const int r = k / 60, kk = k - r * 60;
        const auto src = raw + cell * kCellElems +
                         ((sub >> 1) * kPatchPixels + r) * (kCellPixels * 3) +
                         (sub & 1) * (kPatchPixels * 3) + kk;
        const int ch = k % 3;
        o01 = {pixel_value(static_cast<float>(src[0]), ch, args.mode),
               pixel_value(static_cast<float>(src[1]), (ch + 1) % 3, args.mode)};
        o23 = {pixel_value(static_cast<float>(src[2]), (ch + 2) % 3, args.mode),
               pixel_value(static_cast<float>(src[3]), ch, args.mode)};
    }
    const u32x2 packed = {__builtin_bit_cast(unsigned, o01), __builtin_bit_cast(unsigned, o23)};
    *reinterpret_cast<G_PTR(u32x2)>(reinterpret_cast<uint64_t>(out) + (row * kpad + k) * 2) = packed;
}

namespace vit_gemm {
#if defined(HIX2_RDNA3)
static constexpr int SRP = 2;
#else
static constexpr int SRP = 4;
#endif
using Design = hix2_gemm_detail::GemmDesign<64, 128, 32, 4, 8, 2, 0, 4, true, 1, SRP>;
} // namespace vit_gemm

extern "C" __global__ __launch_bounds__(256)
void hix2_vit_gemm(Hix2VitGemmArgs args) {
    using Design = vit_gemm::Design;
    const int M = static_cast<int>(args.m);
    const int N = static_cast<int>(args.n);
    const int K = static_cast<int>(args.k);
    const int ntm = (M + Design::BM - 1) / Design::BM;
    const int ntn = (N + Design::BN - 1) / Design::BN;
    const int bid = blockIdx.x;
    const int per_group = Design::RAST * ntn;
    const int group = bid / per_group;
    const int first_m = group * Design::RAST;
    const int gsz = min(ntm - first_m, Design::RAST);
    const int tm = first_m + (bid % per_group) % gsz;
    const int tn = (bid % per_group) / gsz;

    const uint32_t epi = args.epilogue;
    const bool has_bias = (epi == HIX2_VIT_EPI_F16_BIAS || epi == HIX2_VIT_EPI_F16_BIAS_GELU || epi == HIX2_VIT_EPI_RESIDUAL) && args.bias_va != 0;
    const bool has_gamma = (epi == HIX2_VIT_EPI_RESIDUAL) && args.gamma_va != 0;
    const hix2_gemm_detail::VitGemmEpilogue ep{
        reinterpret_cast<G_PTR(_Float16)>(args.c_va),
        reinterpret_cast<G_PTR(float)>(args.c_va),
        reinterpret_cast<G_CPTR(float)>(args.bias_va),
        reinterpret_cast<G_CPTR(float)>(args.gamma_va),
        reinterpret_cast<G_PTR(float)>(args.res_va),
        static_cast<int>(args.ldc),
        epi,
        has_bias,
        has_gamma,
    };
    hix2_gemm_detail::hix2_dense_gemm_run<Design, false>(
        M, N, K,
        static_cast<int>(args.lda),
        static_cast<int>(args.ldw),
        tm, tn,
        args.a_va, args.w_va, ep);
}

template <int NV>
__device__ __forceinline__ void layer_norm_row_inplace(
    f32x4 (&x)[NV], int D, G_CPTR(float) w, G_CPTR(float) b, float eps, int lane) {
    const int nv = D >> 7;
    float s = 0.0f;
#pragma unroll
    for (int v = 0; v < NV; ++v)
        if (v < nv) s += (x[v][0] + x[v][1]) + (x[v][2] + x[v][3]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor(s, o);
    const float mean = s / static_cast<float>(D);
    float q = 0.0f;
#pragma unroll
    for (int v = 0; v < NV; ++v)
        if (v < nv) {
            const float a = x[v][0] - mean, c = x[v][1] - mean, d = x[v][2] - mean, e = x[v][3] - mean;
            q += (a * a + c * c) + (d * d + e * e);
        }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) q += __shfl_xor(q, o);
    const float rstd = rsqrtf(q / static_cast<float>(D) + eps);
#pragma unroll
    for (int v = 0; v < NV; ++v)
        if (v < nv) {
            const int c = lane * 4 + v * 128;
            const f32x4 wv = *reinterpret_cast<G_CPTR(f32x4)>(reinterpret_cast<uint64_t>(w + c));
            const f32x4 bv = *reinterpret_cast<G_CPTR(f32x4)>(reinterpret_cast<uint64_t>(b + c));
            x[v][0] = (x[v][0] - mean) * rstd * wv[0] + bv[0];
            x[v][1] = (x[v][1] - mean) * rstd * wv[1] + bv[1];
            x[v][2] = (x[v][2] - mean) * rstd * wv[2] + bv[2];
            x[v][3] = (x[v][3] - mean) * rstd * wv[3] + bv[3];
        }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_vit_layernorm(Hix2VitLayerNormArgs args) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= static_cast<int>(args.rows)) return;
    const int D = static_cast<int>(args.dim);
    const int nv = D >> 7;
    const auto h = reinterpret_cast<G_CPTR(float)>(args.h_va);
    const auto w = reinterpret_cast<G_CPTR(float)>(args.w_va);
    const auto b = reinterpret_cast<G_CPTR(float)>(args.b_va);
    const auto out = reinterpret_cast<G_PTR(_Float16)>(args.out_va);

    f32x4 x[kNV];
#pragma unroll
    for (int v = 0; v < kNV; ++v)
        if (v < nv)
            x[v] = *reinterpret_cast<G_CPTR(f32x4)>(
                reinterpret_cast<uint64_t>(h) + (static_cast<size_t>(row) * D + lane * 4 + v * 128) * 4);
    layer_norm_row_inplace<kNV>(x, D, w, b, args.eps, lane);
#pragma unroll
    for (int v = 0; v < kNV; ++v)
        if (v < nv) {
            const u32x2 p = {pack_h2(x[v][0], x[v][1]), pack_h2(x[v][2], x[v][3])};
            *reinterpret_cast<G_PTR(u32x2)>(
                reinterpret_cast<uint64_t>(out) + (static_cast<size_t>(row) * D + lane * 4 + v * 128) * 2) = p;
        }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_vit_embed(Hix2VitEmbedArgs args) {
    const int t = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (t >= static_cast<int>(args.t_tokens)) return;
    const int D = static_cast<int>(args.dim);
    const int G = static_cast<int>(args.grid);
    const int nv = D >> 7;
    const auto emb = reinterpret_cast<G_CPTR(float)>(args.emb_va);
    const auto pos = reinterpret_cast<G_CPTR(float)>(args.pos_va);
    const auto cls = reinterpret_cast<G_CPTR(float)>(args.cls_va);
    const auto ln_w = reinterpret_cast<G_CPTR(float)>(args.ln_w_va);
    const auto ln_b = reinterpret_cast<G_CPTR(float)>(args.ln_b_va);
    const auto meta = reinterpret_cast<G_CPTR(int)>(args.meta_va);
    const auto h = reinterpret_cast<G_PTR(float)>(args.h_va);

    const int img = find_image(meta, static_cast<int>(args.n_img), t);
    const int rows = meta[img * 4], cols = meta[img * 4 + 1];
    const int tok0 = meta[img * 4 + 2], patch0 = meta[img * 4 + 3];
    const int j = t - tok0;
    f32x4 x[kNV];
    if (j == 0) {
#pragma unroll
        for (int v = 0; v < kNV; ++v)
            if (v < nv) x[v] = *reinterpret_cast<G_CPTR(f32x4)>(reinterpret_cast<uint64_t>(cls + lane * 4 + v * 128));
    } else {
        const int jp = j - 1;
        int py, px;
        patch_yx(jp, cols, py, px);
        const float sy = fmaxf((py + 0.5f) * (static_cast<float>(G) / (2 * rows)) - 0.5f, 0.0f);
        const float sx = fmaxf((px + 0.5f) * (static_cast<float>(G) / (2 * cols)) - 0.5f, 0.0f);
        const int y0 = min(static_cast<int>(sy), G - 1);
        const int x0 = min(static_cast<int>(sx), G - 1);
        const int y1 = min(y0 + 1, G - 1), x1 = min(x0 + 1, G - 1);
        const float ly = sy - static_cast<float>(y0), lx = sx - static_cast<float>(x0);
        const float hy = 1.0f - ly, hx = 1.0f - lx;
        const auto p00 = pos + static_cast<size_t>(y0 * G + x0) * D;
        const auto p01 = pos + static_cast<size_t>(y0 * G + x1) * D;
        const auto p10 = pos + static_cast<size_t>(y1 * G + x0) * D;
        const auto p11 = pos + static_cast<size_t>(y1 * G + x1) * D;
        const auto e = emb + static_cast<size_t>(patch0 + jp) * D;
#pragma unroll
        for (int v = 0; v < kNV; ++v)
            if (v < nv) {
                const int c = lane * 4 + v * 128;
                const f32x4 a = *reinterpret_cast<G_CPTR(f32x4)>(reinterpret_cast<uint64_t>(p00 + c));
                const f32x4 b = *reinterpret_cast<G_CPTR(f32x4)>(reinterpret_cast<uint64_t>(p01 + c));
                const f32x4 cc = *reinterpret_cast<G_CPTR(f32x4)>(reinterpret_cast<uint64_t>(p10 + c));
                const f32x4 d = *reinterpret_cast<G_CPTR(f32x4)>(reinterpret_cast<uint64_t>(p11 + c));
                const f32x4 ev = *reinterpret_cast<G_CPTR(f32x4)>(reinterpret_cast<uint64_t>(e + c));
                x[v][0] = ev[0] + (hy * (hx * a[0] + lx * b[0]) + ly * (hx * cc[0] + lx * d[0]));
                x[v][1] = ev[1] + (hy * (hx * a[1] + lx * b[1]) + ly * (hx * cc[1] + lx * d[1]));
                x[v][2] = ev[2] + (hy * (hx * a[2] + lx * b[2]) + ly * (hx * cc[2] + lx * d[2]));
                x[v][3] = ev[3] + (hy * (hx * a[3] + lx * b[3]) + ly * (hx * cc[3] + lx * d[3]));
            }
    }
    layer_norm_row_inplace<kNV>(x, D, ln_w, ln_b, args.eps, lane);
#pragma unroll
    for (int v = 0; v < kNV; ++v)
        if (v < nv)
            *reinterpret_cast<G_PTR(f32x4)>(
                reinterpret_cast<uint64_t>(h) + (static_cast<size_t>(t) * D + lane * 4 + v * 128) * 4) = x[v];
}

extern "C" __global__ __launch_bounds__(256)
void hix2_vit_rope_tables(Hix2VitRopeTablesArgs args) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int>(args.t_tokens) * 32) return;
    const auto meta = reinterpret_cast<G_CPTR(int)>(args.meta_va);
    const auto inv_freq = reinterpret_cast<G_CPTR(float)>(args.inv_freq_va);
    const auto cs = reinterpret_cast<G_PTR(float2)>(args.cs_va);

    const int t = idx >> 5, p = idx & 31;
    const int img = find_image(meta, static_cast<int>(args.n_img), t);
    const int cols = meta[img * 4 + 1];
    const int j = t - meta[img * 4 + 2];
    float yv = 0.0f, xv = 0.0f;
    if (j > 0) {
        int py, px;
        patch_yx(j - 1, cols, py, px);
        yv = static_cast<float>(py + 1);
        xv = static_cast<float>(px + 1);
    }
    const float ang = (p < 16 ? xv : yv) * inv_freq[p & 15];
    float s, c;
    sincosf(ang, &s, &c);
    cs[idx] = make_float2(c, s);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_vit_rope_qk(Hix2VitRopeQkArgs args) {
    const int D = static_cast<int>(args.dim);
    const int half_d = D >> 1;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(args.t_tokens) * half_d) return;

    const auto qkv = reinterpret_cast<G_PTR(_Float16)>(args.qkv_va);
    const auto cs = reinterpret_cast<G_CPTR(float2)>(args.cs_va);

    const int t = static_cast<int>(idx / half_d);
    const int c = static_cast<int>(idx - static_cast<int64_t>(t) * half_d);
    const float2 r = cs[t * 32 + (c & 31)];
    const auto q = reinterpret_cast<G_PTR(unsigned)>(reinterpret_cast<uint64_t>(qkv + static_cast<size_t>(t) * 3 * D)) + c;
    const auto k = q + half_d;
    const f16x2 qv = __builtin_bit_cast(f16x2, *q), kv = __builtin_bit_cast(f16x2, *k);
    const float qe = qv[0], qo = qv[1], ke = kv[0], ko = kv[1];
    *q = pack_h2(qe * r.x - qo * r.y, qo * r.x + qe * r.y);
    *k = pack_h2(ke * r.x - ko * r.y, ko * r.x + ke * r.y);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_vit_pool(Hix2VitPoolArgs args) {
    const int t = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (t >= static_cast<int>(args.t_tokens)) return;
    const int D = static_cast<int>(args.dim);
    const auto h = reinterpret_cast<G_CPTR(float)>(args.h_va);
    const auto meta = reinterpret_cast<G_CPTR(int)>(args.meta_va);
    const auto out = reinterpret_cast<G_PTR(_Float16)>(args.out_va);

    const int img = find_image(meta, static_cast<int>(args.n_img), t);
    if (t == meta[img * 4 + 2]) return;
    const size_t o = static_cast<size_t>(t - img - 1) * D;
    for (int c = lane * 4; c < D; c += 128) {
        const f32x4 v = *reinterpret_cast<G_CPTR(f32x4)>(
            reinterpret_cast<uint64_t>(h) + (static_cast<size_t>(t) * D + c) * 4);
        *reinterpret_cast<G_PTR(u32x2)>(reinterpret_cast<uint64_t>(out) + (o + c) * 2) =
            u32x2{pack_h2(v[0], v[1]), pack_h2(v[2], v[3])};
    }
}

namespace vit_attn {
static constexpr int BQ = 64, BKV = 32, THREADS = 128;
#if defined(HIX2_RDNA3)
static constexpr int QP = 36, KP = 36, PP = 20, VP = 20;
#else
static constexpr int QP = 34, KP = 34, PP = 18, VP = 64;
#endif
} // namespace vit_attn

extern "C" __global__ __launch_bounds__(128)
#if !defined(HIX2_RDNA3)
__attribute__((amdgpu_waves_per_eu(2, 4)))
#endif
void hix2_vit_attention(Hix2VitAttnArgs args) {
    using namespace vit_attn;
    __shared__ __attribute__((aligned(16))) unsigned sQ[BQ * QP];
    __shared__ __attribute__((aligned(16))) unsigned sK[BKV * KP];
#if defined(HIX2_RDNA3)
    __shared__ __attribute__((aligned(16))) unsigned sV[kHeadDim * VP];
#else
    __shared__ __attribute__((aligned(16))) unsigned sV[16 * VP];
#endif
    __shared__ __attribute__((aligned(16))) unsigned sP[BQ * PP];

    const auto qkv = reinterpret_cast<G_CPTR(_Float16)>(args.qkv_va);
    const auto out = reinterpret_cast<G_PTR(_Float16)>(args.out_va);
    const auto meta = reinterpret_cast<G_CPTR(int)>(args.meta_va);
    const auto blk_prefix = reinterpret_cast<G_CPTR(int)>(args.blk_prefix_va);
    const int n_img = static_cast<int>(args.n_img);
    const int nq_total = static_cast<int>(args.nq_total);
    const int D = static_cast<int>(args.dim);
    const float cs = args.scale;

    const int tid = threadIdx.x;
#if !defined(HIX2_RDNA3)
    const int tx = tid & 7, ty = tid >> 3;
#endif
    const int head = blockIdx.x / nq_total;
    const int qbg = blockIdx.x - head * nq_total;
    int lo = 0, hi = n_img - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (blk_prefix[mid] <= qbg) lo = mid;
        else hi = mid - 1;
    }
    const int img = lo;
    const int q0 = (qbg - blk_prefix[img]) * BQ;
    const int tok0 = meta[img * 4 + 2];
    const int L = 4 * meta[img * 4] * meta[img * 4 + 1] + 1;
    const int ld = 3 * D;
    const auto qbase = qkv + static_cast<size_t>(tok0) * ld + head * kHeadDim;
    const auto kbase = qbase + D;
    const auto vbase = qbase + 2 * D;

#pragma unroll
    for (int v = 0; v < 4; ++v) {
        const int c = tid + v * THREADS, row = c >> 3, cc = c & 7;
        const int src = min(q0 + row, L - 1);
        *reinterpret_cast<u32x4*>(&sQ[row * QP + cc * 4]) =
            *reinterpret_cast<G_CPTR(u32x4)>(qbase + static_cast<size_t>(src) * ld + cc * 8);
    }

    u32x4 kr[2], va, vb;
    auto gload = [&](int jt) {
#pragma unroll
        for (int v = 0; v < 2; ++v) {
            const int c = tid + v * THREADS, row = c >> 3, cc = c & 7;
            const int src = min(jt * BKV + row, L - 1);
            kr[v] = *reinterpret_cast<G_CPTR(u32x4)>(kbase + static_cast<size_t>(src) * ld + cc * 8);
        }
        {
            const int tp = tid >> 3, cc = tid & 7;
            const int k0 = min(jt * BKV + 2 * tp, L - 1), k1 = min(jt * BKV + 2 * tp + 1, L - 1);
            va = *reinterpret_cast<G_CPTR(u32x4)>(vbase + static_cast<size_t>(k0) * ld + cc * 8);
            vb = *reinterpret_cast<G_CPTR(u32x4)>(vbase + static_cast<size_t>(k1) * ld + cc * 8);
        }
    };
    auto lstore = [&]() {
#pragma unroll
        for (int v = 0; v < 2; ++v) {
            const int c = tid + v * THREADS, row = c >> 3, cc = c & 7;
            const u32x4 x = kr[v];
            *reinterpret_cast<u32x2*>(&sK[row * KP + cc * 4]) = u32x2{x[0], x[1]};
            *reinterpret_cast<u32x2*>(&sK[row * KP + cc * 4 + 2]) = u32x2{x[2], x[3]};
        }
        {
            const int tp = tid >> 3, cc = tid & 7;
            const u32x4 a = va, b = vb;
            const u32x4 lo4 = {__builtin_amdgcn_perm(b[0], a[0], 0x05040100u),
                               __builtin_amdgcn_perm(b[0], a[0], 0x07060302u),
                               __builtin_amdgcn_perm(b[1], a[1], 0x05040100u),
                               __builtin_amdgcn_perm(b[1], a[1], 0x07060302u)};
            const u32x4 hi4 = {__builtin_amdgcn_perm(b[2], a[2], 0x05040100u),
                               __builtin_amdgcn_perm(b[2], a[2], 0x07060302u),
                               __builtin_amdgcn_perm(b[3], a[3], 0x05040100u),
                               __builtin_amdgcn_perm(b[3], a[3], 0x07060302u)};
#if defined(HIX2_RDNA3)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sV[(cc * 8 + i) * VP + tp] = lo4[i];
                sV[(cc * 8 + 4 + i) * VP + tp] = hi4[i];
            }
#else
            *reinterpret_cast<u32x4*>(&sV[tp * VP + cc * 8]) = lo4;
            *reinterpret_cast<u32x4*>(&sV[tp * VP + cc * 8 + 4]) = hi4;
#endif
        }
    };

#if defined(HIX2_RDNA3)
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane_rc = lane & 15;
    const int row_base = wave * 16;
    const int col = hix2_wmma_col(lane);
    uint16_t* const sP16 = reinterpret_cast<uint16_t*>(sP);

    hix2_f32x8 o_acc[4];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) o_acc[ni] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m_run[8], l_run[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_run[i] = -INFINITY;
        l_run[i] = 0.0f;
    }

    const int ntiles = (L + BKV - 1) / BKV;
    gload(0);
    for (int jt = 0; jt < ntiles; ++jt) {
        __syncthreads();
        lstore();
        if (jt + 1 < ntiles) gload(jt + 1);
        __syncthreads();

        hix2_f32x8 s_acc[2];
        s_acc[0] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        s_acc[1] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            const v4u32 q_lo = *reinterpret_cast<const v4u32*>(&sQ[(row_base + lane_rc) * QP + kt * 8]);
            const v4u32 q_hi = *reinterpret_cast<const v4u32*>(&sQ[(row_base + lane_rc) * QP + kt * 8 + 4]);
            const hix2_f16x16 q_frag = hix2_wmma_pack_f16x16(q_lo, q_hi);
#pragma unroll
            for (int ki = 0; ki < 2; ++ki) {
                const v4u32 k_lo = *reinterpret_cast<const v4u32*>(&sK[(ki * 16 + lane_rc) * KP + kt * 8]);
                const v4u32 k_hi = *reinterpret_cast<const v4u32*>(&sK[(ki * 16 + lane_rc) * KP + kt * 8 + 4]);
                s_acc[ki] = hix2_wmma_f32_f16(q_frag, hix2_wmma_pack_f16x16(k_lo, k_hi), s_acc[ki]);
                __builtin_amdgcn_sched_barrier(0);
            }
        }

        const int kcol0 = jt * BKV + col;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float s0 = (kcol0 < L) ? (s_acc[0][i] * cs) : -INFINITY;
            const float s1 = (kcol0 + 16 < L) ? (s_acc[1][i] * cs) : -INFINITY;
            float mx = fmaxf(s0, s1);
            mx = fmaxf(mx, __shfl_xor(mx, 1));
            mx = fmaxf(mx, __shfl_xor(mx, 2));
            mx = fmaxf(mx, __shfl_xor(mx, 4));
            mx = fmaxf(mx, __shfl_xor(mx, 8));
            const float m_new = fmaxf(m_run[i], mx);
            const float alpha = hw_exp2_f32(m_run[i] - m_new);
            const float p0 = hw_exp2_f32(s0 - m_new);
            const float p1 = hw_exp2_f32(s1 - m_new);
            l_run[i] = l_run[i] * alpha + (p0 + p1);
            m_run[i] = m_new;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) o_acc[ni][i] *= alpha;
            const int rr = row_base + hix2_wmma_row(lane, i);
            sP16[rr * (2 * PP) + col] = __builtin_bit_cast(uint16_t, static_cast<_Float16>(p0));
            sP16[rr * (2 * PP) + 16 + col] = __builtin_bit_cast(uint16_t, static_cast<_Float16>(p1));
            __builtin_amdgcn_sched_barrier(0);
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

        {
            const v4u32 p0_lo = *reinterpret_cast<const v4u32*>(&sP[(row_base + lane_rc) * PP + 0]);
            const v4u32 p0_hi = *reinterpret_cast<const v4u32*>(&sP[(row_base + lane_rc) * PP + 4]);
            const hix2_f16x16 a0 = hix2_wmma_pack_f16x16(p0_lo, p0_hi);
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int d_row = ni * 16 + lane_rc;
                const v4u32 v0_lo = *reinterpret_cast<const v4u32*>(&sV[d_row * VP + 0]);
                const v4u32 v0_hi = *reinterpret_cast<const v4u32*>(&sV[d_row * VP + 4]);
                o_acc[ni] = hix2_wmma_f32_f16(a0, hix2_wmma_pack_f16x16(v0_lo, v0_hi), o_acc[ni]);
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        __builtin_amdgcn_sched_barrier(0);
        {
            const v4u32 p1_lo = *reinterpret_cast<const v4u32*>(&sP[(row_base + lane_rc) * PP + 8]);
            const v4u32 p1_hi = *reinterpret_cast<const v4u32*>(&sP[(row_base + lane_rc) * PP + 12]);
            const hix2_f16x16 a1 = hix2_wmma_pack_f16x16(p1_lo, p1_hi);
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int d_row = ni * 16 + lane_rc;
                const v4u32 v1_lo = *reinterpret_cast<const v4u32*>(&sV[d_row * VP + 8]);
                const v4u32 v1_hi = *reinterpret_cast<const v4u32*>(&sV[d_row * VP + 12]);
                o_acc[ni] = hix2_wmma_f32_f16(a1, hix2_wmma_pack_f16x16(v1_lo, v1_hi), o_acc[ni]);
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float lt = l_run[i];
        lt += __shfl_xor(lt, 1);
        lt += __shfl_xor(lt, 2);
        lt += __shfl_xor(lt, 4);
        lt += __shfl_xor(lt, 8);
        const float inv = 1.0f / lt;
        const int q = q0 + row_base + hix2_wmma_row(lane, i);
        if (q < L) {
            const auto dst = out + static_cast<size_t>(tok0 + q) * D + head * kHeadDim + col;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni)
                dst[ni * 16] = static_cast<_Float16>(o_acc[ni][i] * inv);
        }
    }
#else
    float o[4][8], m[4], l[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        m[i] = -INFINITY;
        l[i] = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) o[i][j] = 0.0f;
    }

    const int ntiles = (L + BKV - 1) / BKV;
    gload(0);
    for (int jt = 0; jt < ntiles; ++jt) {
        __syncthreads();
        lstore();
        if (jt + 1 < ntiles) gload(jt + 1);
        __syncthreads();

        float s[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) s[i][j] = 0.0f;
#pragma unroll 1
        for (int kk = 0; kk < 16; ++kk) {
            u32x2 qa[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                qa[i] = *reinterpret_cast<const u32x2*>(&sQ[(ty + 16 * i) * QP + 2 * kk]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const u32x2 kb = *reinterpret_cast<const u32x2*>(
                    &sK[(2 * tx + 16 * (j >> 1) + (j & 1)) * KP + 2 * kk]);
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    s[i][j] = hix2_dot2_u32(qa[i][1], kb[1], hix2_dot2_u32(qa[i][0], kb[0], s[i][j]));
            }
        }

        const int kcol0 = jt * BKV + 2 * tx;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const bool valid = kcol0 + 16 * (j >> 1) + (j & 1) < L;
                s[i][j] = valid ? s[i][j] * cs : -INFINITY;
                mx = fmaxf(mx, s[i][j]);
            }
            mx = fmaxf(mx, __shfl_xor(mx, 1));
            mx = fmaxf(mx, __shfl_xor(mx, 2));
            mx = fmaxf(mx, __shfl_xor(mx, 4));
            const float m_new = fmaxf(m[i], mx);
            const float alpha = hw_exp2_f32(m[i] - m_new);
            float rs = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                s[i][j] = hw_exp2_f32(s[i][j] - m_new);
                rs += s[i][j];
            }
            l[i] = l[i] * alpha + rs;
            m[i] = m_new;
#pragma unroll
            for (int j = 0; j < 8; ++j) o[i][j] *= alpha;
#pragma unroll
            for (int u = 0; u < 2; ++u)
                sP[(ty + 16 * i) * PP + tx + 8 * u] = pack_h2(s[i][2 * u], s[i][2 * u + 1]);
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

#pragma unroll 1
        for (int t2 = 0; t2 < 8; ++t2) {
            u32x2 pa[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                pa[i] = *reinterpret_cast<const u32x2*>(&sP[(ty + 16 * i) * PP + 2 * t2]);
#pragma unroll
            for (int tt = 0; tt < 2; ++tt) {
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const u32x2 vv = *reinterpret_cast<const u32x2*>(&sV[(2 * t2 + tt) * VP + 2 * tx + 16 * u]);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const unsigned pk = tt ? pa[i][1] : pa[i][0];
                        o[i][2 * u] = hix2_dot2_u32(pk, vv[0], o[i][2 * u]);
                        o[i][2 * u + 1] = hix2_dot2_u32(pk, vv[1], o[i][2 * u + 1]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float lt = l[i];
        lt += __shfl_xor(lt, 1);
        lt += __shfl_xor(lt, 2);
        lt += __shfl_xor(lt, 4);
        const float inv = 1.0f / lt;
        const int q = q0 + ty + 16 * i;
        if (q < L) {
            const auto dst = reinterpret_cast<G_PTR(unsigned)>(
                out + static_cast<size_t>(tok0 + q) * D + head * kHeadDim + 2 * tx);
#pragma unroll
            for (int u = 0; u < 4; ++u)
                dst[8 * u] = pack_h2(o[i][2 * u] * inv, o[i][2 * u + 1] * inv);
        }
    }
#endif
}

extern "C" __global__ __launch_bounds__(256)
void hix2_vit_inject_embeds(Hix2VitInjectArgs args) {
    const uint32_t v_idx = blockIdx.x;
    if (v_idx >= args.num_vis_tokens) return;
    const auto vis_pos = reinterpret_cast<G_CPTR(uint32_t)>(args.vis_pos_va);
    const uint32_t tok_idx = vis_pos[v_idx];
    if (tok_idx >= args.seq_len) return;

    const uint32_t H = args.hidden_dim;
    if (args.dst_is_f32 != 0u) {
        const auto text_f32 = reinterpret_cast<G_PTR(float)>(args.text_emb_va);
        const auto vis_f16 = reinterpret_cast<G_CPTR(_Float16)>(args.vis_emb_va);
        const size_t dst_base = static_cast<size_t>(tok_idx) * H;
        const size_t src_base = static_cast<size_t>(v_idx) * H;
        for (uint32_t c = threadIdx.x; c < H; c += blockDim.x) {
            text_f32[dst_base + c] = static_cast<float>(vis_f16[src_base + c]);
        }
        return;
    }

    const auto text_emb = reinterpret_cast<G_PTR(_Float16)>(args.text_emb_va);
    const auto vis_emb = reinterpret_cast<G_CPTR(_Float16)>(args.vis_emb_va);
    const uint32_t h_vec = H >> 3;
    const auto src_vec = reinterpret_cast<G_CPTR(u32x4)>(
        reinterpret_cast<uint64_t>(vis_emb) + static_cast<size_t>(v_idx) * H * 2);
    const auto dst_vec = reinterpret_cast<G_PTR(u32x4)>(
        reinterpret_cast<uint64_t>(text_emb) + static_cast<size_t>(tok_idx) * H * 2);
    for (uint32_t vc = threadIdx.x; vc < h_vec; vc += blockDim.x) {
        dst_vec[vc] = src_vec[vc];
    }
    const uint32_t tail_start = h_vec << 3;
    for (uint32_t c = tail_start + threadIdx.x; c < H; c += blockDim.x) {
        text_emb[static_cast<size_t>(tok_idx) * H + c] = vis_emb[static_cast<size_t>(v_idx) * H + c];
    }
}

__device__ __forceinline__ uint16_t vit_f16_bits(_Float16 v) {
    return __builtin_bit_cast(uint16_t, v);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_vit_rgb_to_cells(Hix2VitRgbToCellsArgs args) {
    const uint32_t cell_idx = blockIdx.x;
    const uint32_t total_cells = args.rows * args.cols;
    if (cell_idx >= total_cells || args.cols == 0u) return;

    const uint32_t cr = cell_idx / args.cols;
    const uint32_t cc = cell_idx - cr * args.cols;
    const auto rgb = reinterpret_cast<G_CPTR(uint8_t)>(args.rgb_va);
    const auto dst_u32 = reinterpret_cast<G_PTR(uint32_t)>(
        reinterpret_cast<G_PTR(_Float16)>(args.cells_va) +
        static_cast<size_t>(args.cell_base + cell_idx) * kCellElems);
    const uint16_t neg1_u = vit_f16_bits(static_cast<_Float16>(-1.0f));
    const uint32_t neg1_pair = static_cast<uint32_t>(neg1_u) | (static_cast<uint32_t>(neg1_u) << 16);

    constexpr uint32_t kPairsPerRow = kCellPixels / 2u;
    constexpr uint32_t kPairsPerCell = kCellPixels * kPairsPerRow;

    for (uint32_t pair = threadIdx.x; pair < kPairsPerCell; pair += blockDim.x) {
        const uint32_t ly = pair / kPairsPerRow;
        const uint32_t lx0 = (pair - ly * kPairsPerRow) << 1u;
        const uint32_t py = cr * static_cast<uint32_t>(kCellPixels) + ly;
        const uint32_t px0 = cc * static_cast<uint32_t>(kCellPixels) + lx0;

        uint16_t r0 = neg1_u, g0 = neg1_u, b0 = neg1_u;
        uint16_t r1 = neg1_u, g1 = neg1_u, b1 = neg1_u;
        if (py < args.height && px0 < args.width) {
            const size_t s0 = (static_cast<size_t>(py) * args.stride_px + px0) * 3u;
            r0 = vit_f16_bits(static_cast<_Float16>(static_cast<float>(rgb[s0 + 0u])));
            g0 = vit_f16_bits(static_cast<_Float16>(static_cast<float>(rgb[s0 + 1u])));
            b0 = vit_f16_bits(static_cast<_Float16>(static_cast<float>(rgb[s0 + 2u])));
            if (px0 + 1u < args.width) {
                r1 = vit_f16_bits(static_cast<_Float16>(static_cast<float>(rgb[s0 + 3u])));
                g1 = vit_f16_bits(static_cast<_Float16>(static_cast<float>(rgb[s0 + 4u])));
                b1 = vit_f16_bits(static_cast<_Float16>(static_cast<float>(rgb[s0 + 5u])));
            }
            const size_t d3 = static_cast<size_t>(pair) * 3u;
            dst_u32[d3 + 0u] = static_cast<uint32_t>(r0) | (static_cast<uint32_t>(g0) << 16);
            dst_u32[d3 + 1u] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(r1) << 16);
            dst_u32[d3 + 2u] = static_cast<uint32_t>(g1) | (static_cast<uint32_t>(b1) << 16);
        } else {
            const size_t d3 = static_cast<size_t>(pair) * 3u;
            dst_u32[d3 + 0u] = neg1_pair;
            dst_u32[d3 + 1u] = neg1_pair;
            dst_u32[d3 + 2u] = neg1_pair;
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_vit_nv12_to_cells(Hix2VitNv12ToCellsArgs args) {
    const uint32_t cell_idx = blockIdx.x;
    const uint32_t total_cells = args.rows * args.cols;
    if (cell_idx >= total_cells || args.cols == 0u) return;

    const uint32_t cr = cell_idx / args.cols;
    const uint32_t cc = cell_idx - cr * args.cols;
    const auto y_ptr = reinterpret_cast<G_CPTR(uint8_t)>(args.y_va);
    const auto uv_ptr = reinterpret_cast<G_CPTR(uint8_t)>(args.uv_va);
    const auto dst_u32 = reinterpret_cast<G_PTR(uint32_t)>(
        reinterpret_cast<G_PTR(_Float16)>(args.cells_va) +
        static_cast<size_t>(args.cell_base + cell_idx) * kCellElems);
    const uint16_t neg1_u = vit_f16_bits(static_cast<_Float16>(-1.0f));
    const uint32_t neg1_pair = static_cast<uint32_t>(neg1_u) | (static_cast<uint32_t>(neg1_u) << 16);

    constexpr uint32_t kPairsPerRow = kCellPixels / 2u;
    constexpr uint32_t kPairsPerCell = kCellPixels * kPairsPerRow;

    for (uint32_t pair = threadIdx.x; pair < kPairsPerCell; pair += blockDim.x) {
        const uint32_t ly = pair / kPairsPerRow;
        const uint32_t lx0 = (pair - ly * kPairsPerRow) << 1u;
        const uint32_t py = cr * static_cast<uint32_t>(kCellPixels) + ly;
        const uint32_t px0 = cc * static_cast<uint32_t>(kCellPixels) + lx0;
        const size_t d3 = static_cast<size_t>(pair) * 3u;

        if (py >= args.height || px0 >= args.width) {
            dst_u32[d3 + 0u] = neg1_pair;
            dst_u32[d3 + 1u] = neg1_pair;
            dst_u32[d3 + 2u] = neg1_pair;
            continue;
        }

        const bool has_p1 = (px0 + 1u) < args.width;
        const size_t y_off = static_cast<size_t>(py) * args.y_pitch + px0;
        float y0 = 0.0f;
        float y1 = 0.0f;
        if (has_p1) {
            const uint16_t y_pair = *reinterpret_cast<G_CPTR(uint16_t)>(y_ptr + y_off);
            y0 = static_cast<float>(y_pair & 0xFFu);
            y1 = static_cast<float>(y_pair >> 8);
        } else {
            y0 = static_cast<float>(y_ptr[y_off]);
        }

        uint16_t r0 = 0, g0 = 0, b0 = 0;
        uint16_t r1 = neg1_u, g1 = neg1_u, b1 = neg1_u;
        if (args.is_gray != 0u) {
            const uint16_t g0_u = vit_f16_bits(static_cast<_Float16>(y0));
            r0 = g0_u;
            g0 = g0_u;
            b0 = g0_u;
            if (has_p1) {
                const uint16_t g1_u = vit_f16_bits(static_cast<_Float16>(y1));
                r1 = g1_u;
                g1 = g1_u;
                b1 = g1_u;
            }
        } else {
            const size_t uv_idx = static_cast<size_t>(py >> 1) * args.uv_pitch + px0;
            const uint16_t uv_pair = *reinterpret_cast<G_CPTR(uint16_t)>(uv_ptr + uv_idx);
            const float cb = static_cast<float>(uv_pair & 0xFFu) - 128.0f;
            const float cr_f = static_cast<float>(uv_pair >> 8) - 128.0f;
            const float r_c = 1.40200f * cr_f;
            const float g_c = -0.344136f * cb - 0.714136f * cr_f;
            const float b_c = 1.77200f * cb;

            r0 = vit_f16_bits(static_cast<_Float16>(rintf(fminf(fmaxf(y0 + r_c, 0.0f), 255.0f))));
            g0 = vit_f16_bits(static_cast<_Float16>(rintf(fminf(fmaxf(y0 + g_c, 0.0f), 255.0f))));
            b0 = vit_f16_bits(static_cast<_Float16>(rintf(fminf(fmaxf(y0 + b_c, 0.0f), 255.0f))));
            if (has_p1) {
                r1 = vit_f16_bits(static_cast<_Float16>(rintf(fminf(fmaxf(y1 + r_c, 0.0f), 255.0f))));
                g1 = vit_f16_bits(static_cast<_Float16>(rintf(fminf(fmaxf(y1 + g_c, 0.0f), 255.0f))));
                b1 = vit_f16_bits(static_cast<_Float16>(rintf(fminf(fmaxf(y1 + b_c, 0.0f), 255.0f))));
            }
        }

        dst_u32[d3 + 0u] = static_cast<uint32_t>(r0) | (static_cast<uint32_t>(g0) << 16);
        dst_u32[d3 + 1u] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(r1) << 16);
        dst_u32[d3 + 2u] = static_cast<uint32_t>(g1) | (static_cast<uint32_t>(b1) << 16);
    }
}
