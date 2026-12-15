#include "hix2_abi.h"
#include "hix2_common.h"

static constexpr int kWave = 32;
static constexpr uint32_t kHeadDim = 128u;
static constexpr uint32_t kRank = HIX2_DSPARK_MARKOV_RANK;
static constexpr float kAttnScale128 = 0.08838834764831845f;
static constexpr float kLog2E = 1.4426950408889634f;
static constexpr float kLn2 = 0.6931471805599453f;

#define bf16_to_f32 hix2_bf16_bits2f
#define f2h_sat_bits hix2_f2h_sat_bits
#define pack_h2_sat hix2_pack_h2_sat_bits
#define block288_sum hix2_block_sum_288_f32

__device__ __forceinline__ uint4 load_u4_slc(G_CPTR(uint4) __restrict__ p) {
    return hix2_load_uint4_slc(p, 1u);
}

__device__ __forceinline__ void load8_f16(G_CPTR(uint16_t) p, float (&f)[8]) {
    const uint4 v = *reinterpret_cast<G_CPTR(uint4)>(p);
    hix2_unpack_h2_word(v.x, f[0], f[1]);
    hix2_unpack_h2_word(v.y, f[2], f[3]);
    hix2_unpack_h2_word(v.z, f[4], f[5]);
    hix2_unpack_h2_word(v.w, f[6], f[7]);
}

__device__ __forceinline__ uint4 pack8_f16_sat(const float (&f)[8]) {
    return make_uint4(
        pack_h2_sat(f[0], f[1]),
        pack_h2_sat(f[2], f[3]),
        pack_h2_sat(f[4], f[5]),
        pack_h2_sat(f[6], f[7])
    );
}

__device__ __forceinline__ float dot8_u4(const uint4& a, const uint4& b, float acc) {
    acc = hix2_dot2_u32(a.x, b.x, acc);
    acc = hix2_dot2_u32(a.y, b.y, acc);
    acc = hix2_dot2_u32(a.z, b.z, acc);
    acc = hix2_dot2_u32(a.w, b.w, acc);
    return acc;
}

// ---------------------------------------------------------------------------
// 1. DFlare mix_rms: 4 bf16 taps -> NL layers of softmax(fuse_weight)*taps + RMSNorm
//    grid=(num_rows, 1, 1), block=(288, 1, 1) (288 * 8 = 2304)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(288)
void hix2_dspark_mix_rms(Hix2DsparkMixRmsArgs args) {
    __shared__ float red[3][9];
    const uint32_t row = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    if (row >= args.num_rows || tid * 8u >= args.hidden_size) return;

    const uint32_t H = args.hidden_size;
    const uint32_t nl = (args.num_layers < 3u) ? args.num_layers : 3u;
    G_CPTR(float) fw = reinterpret_cast<G_CPTR(float)>(args.fuse_weight_va);
    G_CPTR(uint16_t) taps = reinterpret_cast<G_CPTR(uint16_t)>(args.taps_bf16_va);
    G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(args.norm_w_va);
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);

    float x[4][8];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const uint4 v = *reinterpret_cast<G_CPTR(uint4)>(
            taps + (static_cast<uint64_t>(row) * 4u + static_cast<uint64_t>(t)) * H + tid * 8u);
        x[t][0] = bf16_to_f32(static_cast<uint16_t>(v.x & 0xFFFFu));
        x[t][1] = bf16_to_f32(static_cast<uint16_t>(v.x >> 16));
        x[t][2] = bf16_to_f32(static_cast<uint16_t>(v.y & 0xFFFFu));
        x[t][3] = bf16_to_f32(static_cast<uint16_t>(v.y >> 16));
        x[t][4] = bf16_to_f32(static_cast<uint16_t>(v.z & 0xFFFFu));
        x[t][5] = bf16_to_f32(static_cast<uint16_t>(v.z >> 16));
        x[t][6] = bf16_to_f32(static_cast<uint16_t>(v.w & 0xFFFFu));
        x[t][7] = bf16_to_f32(static_cast<uint16_t>(v.w >> 16));
    }

    float mixed[3][8];
    float ss[3];
    #pragma unroll
    for (int l = 0; l < 3; ++l) {
        ss[l] = 0.0f;
        if (static_cast<uint32_t>(l) < nl) {
            float a[4];
            float mx = -1.0e30f;
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                a[t] = fw[(args.alpha_row0 + static_cast<uint32_t>(l)) * 4u + static_cast<uint32_t>(t)];
                mx = fmaxf(mx, a[t]);
            }
            float wsum = 0.0f;
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                a[t] = expf(a[t] - mx);
                wsum += a[t];
            }
            const float inv_w = 1.0f / wsum;
            #pragma unroll
            for (int t = 0; t < 4; ++t) a[t] *= inv_w;

            float ls = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float m = a[0] * x[0][j] + a[1] * x[1][j] + a[2] * x[2][j] + a[3] * x[3][j];
                mixed[l][j] = m;
                ls += m * m;
            }
            ss[l] = hix2_wave_sum_f32(ls);
        }
    }

    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    if (lane == 0u) {
        #pragma unroll
        for (int l = 0; l < 3; ++l) red[l][wave] = ss[l];
    }
    __syncthreads();

    #pragma unroll
    for (int l = 0; l < 3; ++l) {
        if (static_cast<uint32_t>(l) < nl) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 9; ++w) tot += red[l][w];
            const float inv = rsqrtf(tot / static_cast<float>(H) + args.eps);
            float w8[8], o8[8];
            load8_f16(nw + static_cast<uint64_t>(l) * H + tid * 8u, w8);
            #pragma unroll
            for (int j = 0; j < 8; ++j) o8[j] = mixed[l][j] * inv * w8[j];
            *reinterpret_cast<G_PTR(uint4)>(
                out + (static_cast<uint64_t>(l) * args.num_rows + row) * H + tid * 8u) = pack8_f16_sat(o8);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. DSpark block embed: anchor -> rmsnorm(embed[id])*embed_norm_w(f32);
//    else -> mask_embed(f16); resid(f32) = x, xn(f16) = rmsnorm(x)*in_norm_w
//    grid=(rows, 1, 1), block=(288, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(288)
void hix2_dspark_embed_block(Hix2DsparkEmbedBlockArgs args) {
    __shared__ float red[9];
    const uint32_t row = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    if (row >= args.rows || tid * 8u >= H) return;

    float x[8];
    if ((row % args.block_size) == 0u) {
        const uint32_t raw_id = reinterpret_cast<G_CPTR(uint32_t)>(args.ids_va)[row];
        const uint64_t id = (raw_id < args.vocab_rows) ? static_cast<uint64_t>(raw_id) : 0ull;
        G_CPTR(uint16_t) emb = reinterpret_cast<G_CPTR(uint16_t)>(args.embed_va);
        G_CPTR(float) enw = reinterpret_cast<G_CPTR(float)>(args.embed_norm_w_va);
        float e[8];
        load8_f16(emb + id * H + tid * 8u, e);
        float ls = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) ls += e[j] * e[j];
        const float tot = block288_sum(ls, red);
        const float inv = rsqrtf(tot / static_cast<float>(H) + args.eps);
        const float4 ew0 = *reinterpret_cast<G_CPTR(float4)>(enw + tid * 8u);
        const float4 ew1 = *reinterpret_cast<G_CPTR(float4)>(enw + tid * 8u + 4u);
        x[0] = e[0] * inv * ew0.x; x[1] = e[1] * inv * ew0.y;
        x[2] = e[2] * inv * ew0.z; x[3] = e[3] * inv * ew0.w;
        x[4] = e[4] * inv * ew1.x; x[5] = e[5] * inv * ew1.y;
        x[6] = e[6] * inv * ew1.z; x[7] = e[7] * inv * ew1.w;
    } else {
        load8_f16(reinterpret_cast<G_CPTR(uint16_t)>(args.mask_embed_va) + tid * 8u, x);
    }

    G_PTR(float4) r4 = reinterpret_cast<G_PTR(float4)>(reinterpret_cast<G_PTR(float)>(args.resid_va) + static_cast<uint64_t>(row) * H + tid * 8u);
    r4[0] = make_float4(x[0], x[1], x[2], x[3]);
    r4[1] = make_float4(x[4], x[5], x[6], x[7]);

    float ls = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) ls += x[j] * x[j];
    const float tot = block288_sum(ls, red);
    const float inv = rsqrtf(tot / static_cast<float>(H) + args.eps);

    float w[8], o[8];
    load8_f16(reinterpret_cast<G_CPTR(uint16_t)>(args.in_norm_w_va) + tid * 8u, w);
    #pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = x[j] * inv * w[j];
    *reinterpret_cast<G_PTR(uint4)>(reinterpret_cast<G_PTR(uint16_t)>(args.xn_va) + static_cast<uint64_t>(row) * H + tid * 8u) = pack8_f16_sat(o);
}

// ---------------------------------------------------------------------------
// 3. Fused residual add (FP32) + RMSNorm (FP16 out): grid=(rows), block=(288)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(288)
void hix2_dspark_add_rmsnorm(Hix2DsparkAddRmsNormArgs args) {
    __shared__ float red[9];
    const uint32_t row = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    if (row >= args.rows || tid * 8u >= H) return;

    G_PTR(float4) r4 = reinterpret_cast<G_PTR(float4)>(reinterpret_cast<G_PTR(float)>(args.resid_va) + static_cast<uint64_t>(row) * H + tid * 8u);
    const float4 rlo = r4[0];
    const float4 rhi = r4[1];
    float d[8];
    load8_f16(reinterpret_cast<G_CPTR(uint16_t)>(args.delta_va) + static_cast<uint64_t>(row) * H + tid * 8u, d);
    float r[8] = {
        rlo.x + d[0], rlo.y + d[1], rlo.z + d[2], rlo.w + d[3],
        rhi.x + d[4], rhi.y + d[5], rhi.z + d[6], rhi.w + d[7],
    };
    r4[0] = make_float4(r[0], r[1], r[2], r[3]);
    r4[1] = make_float4(r[4], r[5], r[6], r[7]);

    float ls = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) ls += r[j] * r[j];
    const float tot = block288_sum(ls, red);
    const float inv = rsqrtf(tot / static_cast<float>(H) + args.eps);

    float w[8], o[8];
    load8_f16(reinterpret_cast<G_CPTR(uint16_t)>(args.norm_w_va) + tid * 8u, w);
    #pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = r[j] * inv * w[j];
    *reinterpret_cast<G_PTR(uint4)>(reinterpret_cast<G_PTR(uint16_t)>(args.out_va) + static_cast<uint64_t>(row) * H + tid * 8u) = pack8_f16_sat(o);
}

// ---------------------------------------------------------------------------
// 4. Interleaved SiLU * Up: out[i] = silu(gu[2i]) * gu[2i+1]
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_dspark_silu_mul(Hix2DsparkSiluMulArgs args) {
    const uint32_t i = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (i >= args.total_quads) return;

    float f[8];
    load8_f16(reinterpret_cast<G_CPTR(uint16_t)>(args.gu_va) + static_cast<uint64_t>(i) * 8u, f);
    float o0 = (f[0] / (1.0f + expf(-f[0]))) * f[1];
    float o1 = (f[2] / (1.0f + expf(-f[2]))) * f[3];
    float o2 = (f[4] / (1.0f + expf(-f[4]))) * f[5];
    float o3 = (f[6] / (1.0f + expf(-f[6]))) * f[7];
    uint2 v;
    v.x = pack_h2_sat(o0, o1);
    v.y = pack_h2_sat(o2, o3);
    *reinterpret_cast<G_PTR(uint2)>(reinterpret_cast<G_PTR(uint16_t)>(args.out_va) + static_cast<uint64_t>(i) * 4u) = v;
}

// ---------------------------------------------------------------------------
// 5. Wave32 FP16 Linear (SLC streaming W, M up to 8 rows per tile, optional w_row_ids):
//    grid=((out_n + 3)/4, (rows_m + 7)/8, 1), block=(128, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128)
void hix2_dspark_linear(Hix2DsparkLinearArgs args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * 8u;
    if (r >= args.out_n || m_base >= args.rows_m) return;

    const uint32_t rem_m = args.rows_m - m_base;
    const uint32_t m_cnt = (rem_m < 8u) ? rem_m : 8u;
    const uint32_t src_row = (args.w_row_ids_va != 0ull)
        ? reinterpret_cast<G_CPTR(uint32_t)>(args.w_row_ids_va)[r]
        : r;

    G_CPTR(uint16_t) x_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(m_base) * args.ldx;
    G_CPTR(uint16_t) w_row = reinterpret_cast<G_CPTR(uint16_t)>(args.w_va) + static_cast<uint64_t>(src_row) * args.k_cols;

    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    for (uint32_t c = 0u; c < args.k_cols; c += 256u) {
        const uint32_t col = c + lane * 8u;
        if (col + 8u <= args.k_cols) {
            const uint4 wv = load_u4_slc(reinterpret_cast<G_CPTR(uint4)>(w_row + col));
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < m_cnt) {
                    const uint4 xv = *reinterpret_cast<G_CPTR(uint4)>(x_ptr + static_cast<uint64_t>(m) * args.ldx + col);
                    acc[m] = dot8_u4(wv, xv, acc[m]);
                }
            }
        } else {
            for (uint32_t col_i = col; col_i < args.k_cols && col_i < c + 256u; col_i += 32u) {
                const float wv = hix2_h_bits2f(w_row[col_i]);
                #pragma unroll
                for (uint32_t m = 0u; m < 8u; ++m) {
                    if (m < m_cnt) {
                        acc[m] += wv * hix2_h_bits2f(x_ptr[static_cast<uint64_t>(m) * args.ldx + col_i]);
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
                const uint64_t out_idx = static_cast<uint64_t>(m_base + m) * args.ldo + r;
                if (args.out_f32 != 0u) {
                    reinterpret_cast<G_PTR(float)>(args.out_va)[out_idx] = sum;
                } else {
                    reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[out_idx] = f2h_sat_bits(sum);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 6. DSpark QKV prep: per-head Q/K RMSNorm + exact FP64-reduced NeoX RoPE + KV scatter
//    KV layout: [phys_blk, kv_h, {0=K, 1=V}, off_in_blk (0..blk_sz-1), 128]
//    grid=(rows, 1, 1), block=(256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_dspark_qkv_prep(Hix2DsparkQkvPrepArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.rows) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;

    const uint32_t pos = reinterpret_cast<G_CPTR(uint32_t)>(args.positions_va)[t];
    const int32_t slot = reinterpret_cast<G_CPTR(int32_t)>(args.slots_va)[t];
    G_CPTR(double) inv_freq = reinterpret_cast<G_CPTR(double)>(args.inv_freq_va);

    float cs[2], sn[2];
    constexpr double two_pi = 6.283185307179586476925286766559;
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const double ang = static_cast<double>(pos) * inv_freq[lane + 32u * static_cast<uint32_t>(u)];
        const double red = ang - rint(ang * (1.0 / two_pi)) * two_pi;
        sincosf(static_cast<float>(red), &sn[u], &cs[u]);
    }

    const uint32_t blk_sz = args.block_size;
    uint32_t blk = 0u, off = 0u;
    if (slot >= 0) {
        const uint32_t uslot = static_cast<uint32_t>(slot);
        blk = uslot / blk_sz;
        off = uslot - blk * blk_sz;
    }

    const uint32_t qh = args.q_heads;
    const uint32_t kvh = args.kv_heads;
    const uint32_t items = qh + 2u * kvh;
    const uint32_t ld_qkv = items * kHeadDim;
    G_CPTR(uint16_t) row = reinterpret_cast<G_CPTR(uint16_t)>(args.qkv_va) + static_cast<uint64_t>(t) * ld_qkv;
    G_CPTR(uint16_t) q_nw = reinterpret_cast<G_CPTR(uint16_t)>(args.q_norm_w_va);
    G_CPTR(uint16_t) k_nw = reinterpret_cast<G_CPTR(uint16_t)>(args.k_norm_w_va);
    G_PTR(uint16_t) q_out = reinterpret_cast<G_PTR(uint16_t)>(args.q_out_va);
    G_PTR(uint16_t) kv_cache = reinterpret_cast<G_PTR(uint16_t)>(args.kv_cache_va);

    for (uint32_t item = wave; item < items; item += 8u) {
        G_CPTR(uint16_t) src = row + static_cast<uint64_t>(item) * kHeadDim;
        if (item >= qh + kvh) {
            if (slot >= 0) {
                const uint32_t h = item - qh - kvh;
                const uint64_t kv_off = (((static_cast<uint64_t>(blk) * kvh + h) * 2u + 1u) * blk_sz + off) * kHeadDim;
                G_PTR(uint16_t) dst = kv_cache + kv_off;
                #pragma unroll
                for (uint32_t u = 0u; u < 4u; ++u) dst[lane + 32u * u] = src[lane + 32u * u];
            }
            continue;
        }
        const bool is_q = (item < qh);
        G_CPTR(uint16_t) wt = is_q ? q_nw : k_nw;
        float xv[4], y[4];
        float ss = 0.0f;
        #pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            xv[u] = hix2_h_bits2f(src[lane + 32u * u]);
            ss += xv[u] * xv[u];
        }
        const float inv = rsqrtf(hix2_wave_sum_f32(ss) / static_cast<float>(kHeadDim) + args.eps);
        #pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) y[u] = xv[u] * inv * hix2_h_bits2f(wt[lane + 32u * u]);

        const float o0 = y[0] * cs[0] - y[2] * sn[0];
        const float o2 = y[2] * cs[0] + y[0] * sn[0];
        const float o1 = y[1] * cs[1] - y[3] * sn[1];
        const float o3 = y[3] * cs[1] + y[1] * sn[1];

        G_PTR(uint16_t) dst;
        if (is_q) {
            dst = q_out + (static_cast<uint64_t>(t) * qh + item) * kHeadDim;
        } else {
            if (slot < 0) continue;
            const uint32_t h = item - qh;
            const uint64_t kv_off = (((static_cast<uint64_t>(blk) * kvh + h) * 2u + 0u) * blk_sz + off) * kHeadDim;
            dst = kv_cache + kv_off;
        }
        dst[lane] = f2h_sat_bits(o0);
        dst[lane + 32u] = f2h_sat_bits(o1);
        dst[lane + 64u] = f2h_sat_bits(o2);
        dst[lane + 96u] = f2h_sat_bits(o3);
    }
}

// ---------------------------------------------------------------------------
// 7. DSpark Bidirectional Block Attention Split-KV (Cooperative L3/LDS):
//    96 threads = 3 waves = 3 Q heads per KV head; loads 16-token KV block once into LDS
//    and evaluates all 8 queries (anchor + 7 masks) in VGPRs!
//    grid=(splits, num_kv_heads, num_reqs), block=(96, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(96, 2)
void hix2_dspark_attn_split(Hix2DsparkAttnSplitArgs args) {
    __shared__ __attribute__((aligned(16))) uint32_t sK[16u * 64u];
    __shared__ __attribute__((aligned(16))) uint32_t sV[16u * 64u];

    const uint32_t s_idx = static_cast<uint32_t>(blockIdx.x);
    const uint32_t kv_h = static_cast<uint32_t>(blockIdx.y);
    const uint32_t req = static_cast<uint32_t>(blockIdx.z);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    if (s_idx >= args.splits || kv_h >= args.num_kv_heads || req >= args.num_reqs) return;

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t groups = args.num_heads / args.num_kv_heads;
    const uint32_t q_h = kv_h * groups + wave;

    G_CPTR(uint16_t) q_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.q_va);
    G_CPTR(uint32_t) seq_lens_ptr = reinterpret_cast<G_CPTR(uint32_t)>(args.seq_lens_va);
    G_CPTR(uint32_t) blk_tbl_base = reinterpret_cast<G_CPTR(uint32_t)>(args.block_table_va);
    const uint64_t kv_cache_va = args.kv_cache_va;

    uint32_t q_p0[8], q_p1[8];
    float m_max[8], l_sum[8], o0[8], o1[8], o2[8], o3[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        q_p0[r] = 0u;
        q_p1[r] = 0u;
        m_max[r] = -1.0e30f;
        l_sum[r] = 0.0f;
        o0[r] = 0.0f;
        o1[r] = 0.0f;
        o2[r] = 0.0f;
        o3[r] = 0.0f;
        if (q_h < args.num_heads) {
            const uint64_t q_off = (static_cast<uint64_t>(req * 8u + static_cast<uint32_t>(r)) * args.num_heads + q_h) * kHeadDim + lane * 4u;
            const uint2 qv = *reinterpret_cast<G_CPTR(uint2)>(q_ptr + q_off);
            q_p0[r] = qv.x;
            q_p1[r] = qv.y;
        }
    }

    const uint32_t seq_len = hix2_readfirst_u32(seq_lens_ptr[req]);
    const uint32_t p = (seq_len > 8u) ? (seq_len - 8u) : 0u;
    const uint32_t start = (args.window > 0u && p > args.window) ? (p - args.window) : 0u;
    if (seq_len > start) {
        const uint32_t blk_sz = args.block_size; // 16
        const uint32_t start_blk = start / blk_sz;
        const uint32_t end_blk = (seq_len + blk_sz - 1u) / blk_sz;
        const uint32_t total_blks = end_blk - start_blk;
        const uint32_t blks_per_split = (total_blks + args.splits - 1u) / args.splits;
        const uint32_t sb_lo = start_blk + s_idx * blks_per_split;
        const uint32_t sb_hi_raw = sb_lo + blks_per_split;
        const uint32_t sb_hi = (sb_hi_raw < end_blk) ? sb_hi_raw : end_blk;

        G_CPTR(uint32_t) blk_tbl_r = blk_tbl_base + static_cast<uint64_t>(req) * args.max_l_blocks;
        const uint64_t blk_kv_elems = static_cast<uint64_t>(blk_sz) * kHeadDim; // 2048 u16s per K or V plane

        uint32_t lb_idx = (args.window > 0u) ? (hix2_readfirst_u32(sb_lo) % hix2_readfirst_u32(args.max_l_blocks)) : hix2_readfirst_u32(sb_lo);
        for (uint32_t lb = sb_lo; lb < sb_hi; ++lb) {
            const uint32_t phys_blk = hix2_readfirst_u32(blk_tbl_r[lb_idx]);
            ++lb_idx;
            if (args.window > 0u && lb_idx == args.max_l_blocks) lb_idx = 0u;
            const uint64_t base_k_va = kv_cache_va +
                (((static_cast<uint64_t>(phys_blk) * args.num_kv_heads + kv_h) * 2u + 0u) * blk_kv_elems) * sizeof(uint16_t);
            const uint64_t base_v_va = kv_cache_va +
                (((static_cast<uint64_t>(phys_blk) * args.num_kv_heads + kv_h) * 2u + 1u) * blk_kv_elems) * sizeof(uint16_t);
            G_CPTR(uint4) k_blk_u4 = reinterpret_cast<G_CPTR(uint4)>(base_k_va);
            G_CPTR(uint4) v_blk_u4 = reinterpret_cast<G_CPTR(uint4)>(base_v_va);

            // 16 * 128 fp16 = 256 uint4s -> 96 threads load 3 or 2 uint4s cleanly
            for (uint32_t i = tid; i < 256u; i += 96u) {
                reinterpret_cast<uint4*>(sK)[i] = k_blk_u4[i];
                reinterpret_cast<uint4*>(sV)[i] = v_blk_u4[i];
            }
            __syncthreads();

            const uint32_t blk_tok0 = lb * blk_sz;
            const uint32_t t_lo = (blk_tok0 < start) ? (start - blk_tok0) : 0u;
            const uint32_t t_hi = ((blk_tok0 + blk_sz) > seq_len) ? (seq_len - blk_tok0) : blk_sz;

            #pragma unroll 1
            for (uint32_t t = t_lo; t < t_hi; ++t) {
                const uint2 ku = *reinterpret_cast<const uint2*>(&sK[t * 64u + lane * 2u]);
                const uint2 vu = *reinterpret_cast<const uint2*>(&sV[t * 64u + lane * 2u]);
                const float vf0 = hix2_h_bits2f(static_cast<uint16_t>(vu.x & 0xFFFFu));
                const float vf1 = hix2_h_bits2f(static_cast<uint16_t>(vu.x >> 16));
                const float vf2 = hix2_h_bits2f(static_cast<uint16_t>(vu.y & 0xFFFFu));
                const float vf3 = hix2_h_bits2f(static_cast<uint16_t>(vu.y >> 16));

                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    float d_part = 0.0f;
                    d_part = hix2_dot2_u32(q_p0[r], ku.x, d_part);
                    d_part = hix2_dot2_u32(q_p1[r], ku.y, d_part);
                    const float score_l2 = hix2_wave_sum_f32(d_part) * kAttnScale128 * kLog2E;
                    const float new_m = fmaxf(m_max[r], score_l2);
                    const float alpha = (l_sum[r] > 0.0f) ? hw_exp2_f32(m_max[r] - new_m) : 0.0f;
                    const float pv = hw_exp2_f32(score_l2 - new_m);
                    l_sum[r] = l_sum[r] * alpha + pv;
                    o0[r] = o0[r] * alpha + pv * vf0;
                    o1[r] = o1[r] * alpha + pv * vf1;
                    o2[r] = o2[r] * alpha + pv * vf2;
                    o3[r] = o3[r] * alpha + pv * vf3;
                    m_max[r] = new_m;
                }
            }
            __syncthreads();
        }
    }

    if (q_h < args.num_heads) {
        G_PTR(float) part_m = reinterpret_cast<G_PTR(float)>(args.part_m_va);
        G_PTR(float) part_l = reinterpret_cast<G_PTR(float)>(args.part_l_va);
        G_PTR(float) part_o = reinterpret_cast<G_PTR(float)>(args.part_o_va);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const uint64_t row_id = static_cast<uint64_t>(req * 8u + static_cast<uint32_t>(r));
            const uint64_t slot = (row_id * args.num_heads + q_h) * args.max_splits + s_idx;
            if (lane == 0u) {
                hix2_store_nt_f32(part_m + slot, (l_sum[r] > 0.0f) ? (m_max[r] * kLn2) : -1.0e30f);
                hix2_store_nt_f32(part_l + slot, l_sum[r]);
            }
            hix2_store_nt_f4(part_o + slot * kHeadDim + lane * 4u, o0[r], o1[r], o2[r], o3[r]);
        }
    }
}

// ---------------------------------------------------------------------------
// 8. DSpark Attention Split Combine: grid=(num_heads, num_reqs * 8, 1), block=(128)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128)
void hix2_dspark_attn_combine(Hix2DsparkAttnCombineArgs args) {
    const uint32_t q_h = static_cast<uint32_t>(blockIdx.x);
    const uint32_t row = static_cast<uint32_t>(blockIdx.y);
    const uint32_t d = static_cast<uint32_t>(threadIdx.x);
    if (q_h >= args.num_heads || row >= args.num_reqs * 8u || d >= args.head_dim) return;

    G_CPTR(float) part_m = reinterpret_cast<G_CPTR(float)>(args.part_m_va);
    G_CPTR(float) part_l = reinterpret_cast<G_CPTR(float)>(args.part_l_va);
    G_CPTR(float) part_o = reinterpret_cast<G_CPTR(float)>(args.part_o_va);
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);

    const uint64_t head_slot = static_cast<uint64_t>(row) * args.num_heads + q_h;
    float m_tot = -1.0e30f;
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (uint32_t s = 0u; s < args.splits; ++s) {
        const uint64_t ss = head_slot * args.max_splits + s;
        const float ls = part_l[ss];
        if (ls <= 0.0f) continue;
        const float ms = part_m[ss];
        const float new_m = fmaxf(m_tot, ms);
        const float a_tot = (l_tot > 0.0f) ? expf(m_tot - new_m) : 0.0f;
        const float a_s = expf(ms - new_m);
        l_tot = l_tot * a_tot + ls * a_s;
        o_tot = o_tot * a_tot + part_o[ss * kHeadDim + d] * a_s;
        m_tot = new_m;
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    out[head_slot * kHeadDim + d] = f2h_sat_bits(o_tot * inv_l);
}

// ---------------------------------------------------------------------------
// 9. Recurrent Markov Step (rank = 256): grid=(num_reqs, 1, 1), block=(256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_dspark_markov_step(Hix2DsparkMarkovStepArgs args) {
    __shared__ float xs[2u * kRank];
    const uint32_t r = static_cast<uint32_t>(blockIdx.x);
    const uint32_t k = static_cast<uint32_t>(threadIdx.x);
    if (k >= kRank) return;

    const uint32_t raw_tok = reinterpret_cast<G_CPTR(uint32_t)>(args.prev_tok_va)[static_cast<uint64_t>(r) * args.prev_stride];
    const uint64_t tok = (raw_tok < args.w1_rows) ? static_cast<uint64_t>(raw_tok) : 0ull;
    G_PTR(float) state = reinterpret_cast<G_PTR(float)>(args.state_va);
    G_CPTR(uint16_t) w1 = reinterpret_cast<G_CPTR(uint16_t)>(args.w1_va);
    G_CPTR(uint16_t) wt = reinterpret_cast<G_CPTR(uint16_t)>(args.rnn_wt_va);
    G_CPTR(float) bias = reinterpret_cast<G_CPTR(float)>(args.rnn_bias_va);
    G_CPTR(float) ctx_h = reinterpret_cast<G_CPTR(float)>(args.ctx_h_va);
    G_CPTR(float) ctx_f = reinterpret_cast<G_CPTR(float)>(args.ctx_f_va);
    G_PTR(uint16_t) latent = reinterpret_cast<G_PTR(uint16_t)>(args.latent_va);

    const float st_old = (args.first != 0u) ? 0.0f : state[static_cast<uint64_t>(r) * kRank + k];
    xs[k] = st_old;
    xs[kRank + k] = hix2_h_bits2f(w1[tok * kRank + k]);
    __syncthreads();

    constexpr uint32_t kGateW = 3u * kRank;
    float ag = 0.0f, ac = 0.0f, ao = 0.0f;
    #pragma unroll 8
    for (uint32_t c = 0u; c < 2u * kRank; ++c) {
        const float xv = xs[c];
        G_CPTR(uint16_t) wr = wt + static_cast<uint64_t>(c) * kGateW;
        ag += hix2_h_bits2f(wr[k]) * xv;
        ac += hix2_h_bits2f(wr[kRank + k]) * xv;
        ao += hix2_h_bits2f(wr[2u * kRank + k]) * xv;
    }

    G_CPTR(float) ch = ctx_h + (static_cast<uint64_t>(r) * args.nsteps + args.step) * kGateW;
    G_CPTR(float) cf = ctx_f + static_cast<uint64_t>(r) * kGateW;
    ag += bias[k] + ch[k] + cf[k];
    ac += bias[kRank + k] + ch[kRank + k] + cf[kRank + k];
    ao += bias[2u * kRank + k] + ch[2u * kRank + k] + cf[2u * kRank + k];

    const float gate = 1.0f / (1.0f + expf(-ag));
    state[static_cast<uint64_t>(r) * kRank + k] = gate * st_old + (1.0f - gate) * tanhf(ac);
    latent[static_cast<uint64_t>(r) * kRank + k] = f2h_sat_bits(tanhf(ao));
}

// ---------------------------------------------------------------------------
// 10. Folded Head Logits (rank = 256):
//     logits[r, v] = cap * tanh((base + fold_b[v] + fold_w[v].dot(latent[r])) / cap)
//     grid=((vocab_size + 7)/8, num_reqs, 1), block=(256, 1, 1) (8 waves x 1 row)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_dspark_head_logits(Hix2DsparkHeadLogitsArgs args) {
    __shared__ uint32_t s_lat[128]; // 256 fp16s = 128 u32s
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t v = static_cast<uint32_t>(blockIdx.x) * 8u + wave;
    const uint32_t r = static_cast<uint32_t>(blockIdx.y);
    if (r >= args.num_reqs) return;

    if (tid < 128u) {
        s_lat[tid] = reinterpret_cast<G_CPTR(uint32_t)>(args.latent_va)[static_cast<uint64_t>(r) * (kRank / 2u) + tid];
    }
    __syncthreads();
    if (v >= args.vocab_size) return;

    G_CPTR(uint16_t) fold_w = reinterpret_cast<G_CPTR(uint16_t)>(args.fold_w_va) + static_cast<uint64_t>(v) * kRank;
    const uint4 fw = load_u4_slc(reinterpret_cast<G_CPTR(uint4)>(fold_w + lane * 8u));
    const uint4 lv = reinterpret_cast<const uint4*>(s_lat)[lane];
    const float dot_val = hix2_wave_sum_f32(dot8_u4(fw, lv, 0.0f));

    if (lane == 0u) {
        const float b = hix2_h_bits2f(
            reinterpret_cast<G_CPTR(uint16_t)>(args.base_va)[
                (static_cast<uint64_t>(r) * args.nsteps + args.step) * args.ld_base + v]);
        const float fb = reinterpret_cast<G_CPTR(float)>(args.fold_b_va)[v];
        float x = b + fb + dot_val;
        if (args.softcap > 0.0f) {
            x = tanhf(x / args.softcap) * args.softcap;
        }
        reinterpret_cast<G_PTR(uint16_t)>(args.logits_va)[static_cast<uint64_t>(r) * args.ld_logits + v] = f2h_sat_bits(x);
    }
}

// ---------------------------------------------------------------------------
// 11. Deterministic Lowest-Index FP16 Argmax (+ optional hot-vocab ID remap)
//     grid=(num_reqs, 1, 1), block=(256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_dspark_argmax(Hix2DsparkArgmaxArgs args) {
    __shared__ float s_val[8];
    __shared__ uint32_t s_idx[8];
    const uint32_t r = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    if (r >= args.num_reqs) return;

    G_CPTR(uint16_t) row = reinterpret_cast<G_CPTR(uint16_t)>(args.logits_va) + static_cast<uint64_t>(r) * args.ld_logits;
    float bv = -1.0e30f;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = tid; i < args.vocab_size; i += 256u) {
        const float v = hix2_h_bits2f(row[i]);
        const float vv = isnan(v) ? -1.0e30f : v;
        if (vv > bv || (vv == bv && i < bi)) {
            bv = vv;
            bi = i;
        }
    }
    hix2_block_argmax_256(bv, bi, tid, s_val, s_idx);
    if (tid == 0u) {
        const uint32_t local_id = (s_idx[0] == 0xFFFFFFFFu) ? 0u : s_idx[0];
        const uint32_t global_id = (args.vocab_ids_va != 0ull)
            ? reinterpret_cast<G_CPTR(uint32_t)>(args.vocab_ids_va)[local_id]
            : local_id;
        reinterpret_cast<G_PTR(uint32_t)>(args.out_tok_va)[r] = global_id;
    }
}
