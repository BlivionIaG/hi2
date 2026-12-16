#include "hix2_fwht.h"
#define HIX2_V6_GENERIC_LANE_NOUNROLL 1
#include "hix2_hi2_v6.h"
#include "hix2_wmma.h"
#include "hix2_kir_quant.h"

struct Hix2V6UnrotOut128Args {
    uint64_t in_va;
    uint64_t out_va;
    uint64_t row_scale_va; /* float[n_cols], or 0 if already applied / !outer_svh */
    uint32_t m_tokens;
    uint32_t n_cols;
    uint32_t row_off;
    uint32_t seed;
    uint32_t is_f32;
    uint32_t out_stride;
};
static_assert(sizeof(Hix2V6UnrotOut128Args) == 48, "Hix2V6UnrotOut128Args size");

namespace {

template <bool HAS_BLK_SCALE>
struct V6RowAccum;

template <>
struct V6RowAccum<false> {
    int32_t acc[16];

    __device__ __forceinline__ void zero() {
        #pragma unroll
        for (int r = 0; r < 16; ++r) acc[r] = 0;
    }

    __device__ __forceinline__ void add_row(int r, int32_t r_acc, G_CPTR(uint16_t), int, int, int) {
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            if (r == k) acc[k] += r_acc;
        }
    }

    __device__ __forceinline__ float reduce(uint32_t lane) const {
        int32_t my_row = 0;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            int32_t v = acc[r];
            v += hix2_shfl_xor_i32<16>(v);
            v += hix2_shfl_xor_i32<8>(v);
            v += hix2_shfl_xor_i32<4>(v);
            v += hix2_shfl_xor_i32<2>(v);
            v += hix2_shfl_xor_i32<1>(v);
            if (lane == static_cast<uint32_t>(r)) my_row = v;
        }
        return static_cast<float>(my_row);
    }
};

template <>
struct V6RowAccum<true> {
    float acc[16];

    __device__ __forceinline__ void zero() {
        #pragma unroll
        for (int r = 0; r < 16; ++r) acc[r] = 0.0f;
    }

    __device__ __forceinline__ void add_row(int r, int32_t r_acc, G_CPTR(uint16_t) blk_scale, int rt, int n_blk_k, int b) {
        const float bs = hix2_h_bits2f(blk_scale[(static_cast<size_t>(rt) * 16 + r) * n_blk_k + b]);
        const float fr = static_cast<float>(r_acc) * bs;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            if (r == k) acc[k] += fr;
        }
    }

    __device__ __forceinline__ float reduce(uint32_t lane) const {
        float my_row = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const float v = hix2_wave_sum_f32(acc[r]);
            if (lane == static_cast<uint32_t>(r)) my_row = v;
        }
        return my_row;
    }
};

struct V6HalfAccum {
    float4 a0;
    float4 a1;

    __device__ __forceinline__ void zero() {
        a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    __device__ __forceinline__ void add_row(
        int r,
        int32_t r_acc,
        G_CPTR(uint16_t) blk_scale,
        int rt,
        int half,
        int n_blk_k,
        int b,
        bool blk_per_kt) {
        const float bs = blk_per_kt
            ? hix2_h_bits2f(blk_scale[(static_cast<size_t>(rt) * 16 + half * 8 + r) * n_blk_k + b])
            : 1.0f;
        const float fr = static_cast<float>(r_acc) * bs;
        a0.x += (r == 0) ? fr : 0.0f;
        a0.y += (r == 1) ? fr : 0.0f;
        a0.z += (r == 2) ? fr : 0.0f;
        a0.w += (r == 3) ? fr : 0.0f;
        a1.x += (r == 4) ? fr : 0.0f;
        a1.y += (r == 5) ? fr : 0.0f;
        a1.z += (r == 6) ? fr : 0.0f;
        a1.w += (r == 7) ? fr : 0.0f;
    }

    __device__ __forceinline__ float reduce(uint32_t lane) const {
        float my_row = 0.0f;
        const float v0 = hix2_wave_sum_f32(a0.x); if (lane == 0u) my_row = v0;
        const float v1 = hix2_wave_sum_f32(a0.y); if (lane == 1u) my_row = v1;
        const float v2 = hix2_wave_sum_f32(a0.z); if (lane == 2u) my_row = v2;
        const float v3 = hix2_wave_sum_f32(a0.w); if (lane == 3u) my_row = v3;
        const float v4 = hix2_wave_sum_f32(a1.x); if (lane == 4u) my_row = v4;
        const float v5 = hix2_wave_sum_f32(a1.y); if (lane == 5u) my_row = v5;
        const float v6 = hix2_wave_sum_f32(a1.z); if (lane == 6u) my_row = v6;
        const float v7 = hix2_wave_sum_f32(a1.w); if (lane == 7u) my_row = v7;
        return my_row;
    }
};

template <int ROWS>
__device__ __forceinline__ void decode_slice_to_lds_soa(
    G_CPTR(Hix2Hi2V6Desc) desc,
    int rt,
    int kt,
    int n_kt,
    int slice_idx,
    uint32_t* lds_t_ptr,
    int lds_stride) {
    hix2_v6_visit_slice_soa<ROWS, false>(desc, rt, kt, n_kt, slice_idx,
        [&](int r_sub, uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3) {
            uint32_t* dst = lds_t_ptr + r_sub * lds_stride;
            dst[0] = q0;
            dst[1] = q1;
            dst[2] = q2;
            dst[3] = q3;
        });
}

#if defined(HIX2_RDNA3)
template <int BM, bool HAS_BLK_SCALE, bool SPLIT_K>
__device__ __forceinline__ void v6_gemm_a8_loop_rdna3(
    Hix2V5GemmA8Args args,
    G_CPTR(Hix2Hi2V6Desc) desc,
    bool is_routed,
    int32_t ci_count,
    int rt_base,
    int n_rt,
    int n_kt,
    int k,
    uint32_t (&lds_a)[2][BM][36],
    uint32_t (&lds_w)[2][64][36],
    const int32_t (&sh_id)[BM],
    const int32_t (&sh_xrow)[BM],
    const float (&sh_xsc)[BM]) {
    constexpr int kBK_KT = 8;
    constexpr int kLdsWStride = 36;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const uint32_t l16 = lane & 15u;
    constexpr int kMTiles = BM / 16;
    const int n_m_tiles = (ci_count + 15) >> 4;
    const int total_rows = static_cast<int>(desc->r_total);
    const int col16 = hix2_wmma_col(static_cast<int>(lane));
    const int row0 = rt_base * 16 + wave * 16 + col16;
    const bool valid0 = (row0 < total_rows);

    G_CPTR(uint16_t) blk_scale = HAS_BLK_SCALE ? reinterpret_cast<G_CPTR(uint16_t)>(desc->blk_scale_va) : nullptr;
    const int tiles_per_blk = HAS_BLK_SCALE ? static_cast<int>(desc->blk_k / HIX2_HI2V6_TILE_W) : 0;
    const int n_blk_k = HAS_BLK_SCALE ? (n_kt / tiles_per_blk) : 0;

    const int n_chunks = (n_kt + kBK_KT - 1) / kBK_KT;
    int ck_start = 0;
    int ck_end = n_chunks;
    if constexpr (SPLIT_K) {
        const uint32_t bz = static_cast<uint32_t>(blockIdx.z);
        const uint32_t sk = (args.split_k > 1u) ? args.split_k : 1u;
        const int ck_per = (n_chunks + static_cast<int>(sk) - 1) / static_cast<int>(sk);
        ck_start = static_cast<int>(bz) * ck_per;
        const int cand = ck_start + ck_per;
        ck_end = (cand < n_chunks) ? cand : n_chunks;
    }
    const int kt_start = ck_start * kBK_KT;
    const int kt_end = (ck_end * kBK_KT < n_kt) ? (ck_end * kBK_KT) : n_kt;

    hix2_i32x8 acc[kMTiles];
    float facc[kMTiles][8];
    if constexpr (HAS_BLK_SCALE) {
        #pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) {
            acc[mi] = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int i = 0; i < 8; ++i) facc[mi][i] = 0.0f;
        }
    } else {
        #pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) acc[mi] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    const int a_iters = (ci_count * kBK_KT + 127) >> 7;
    G_CPTR(int8_t) x_i8 = reinterpret_cast<G_CPTR(int8_t)>(args.x_i8_va);

    auto load_buf = [&](int kt_base, int buf_idx) __attribute__((always_inline)) {
        for (int i = 0; i < a_iters; ++i) {
            const int idx = tid + i * 128;
            const int mr = idx >> 3;
            const int ch = idx & 7;
            if (mr < BM) {
                const int xrow = sh_xrow[mr];
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (xrow >= 0 && (kt_base + ch) < kt_end) {
                    v = *reinterpret_cast<G_CPTR(uint4)>(
                        x_i8 + static_cast<int64_t>(xrow) * k + (kt_base + ch) * 16);
                }
                *reinterpret_cast<uint4*>(&lds_a[buf_idx][mr][ch * 4]) = v;
            }
        }
        if (tid < 32) {
            const int r_loc = tid >> 3;
            const int kt_loc = tid & 7;
            const int rt_t = rt_base + r_loc;
            const int kt_t = kt_base + kt_loc;
            uint32_t* lds_t_ptr = &lds_w[buf_idx][r_loc * 16][kt_loc * 4];
            if (rt_t < n_rt && kt_t < kt_end) {
                decode_slice_to_lds_soa<16>(desc, rt_t, kt_t, n_kt, 0, lds_t_ptr, kLdsWStride);
            } else {
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    uint32_t* d = lds_t_ptr + r * kLdsWStride;
                    d[0] = 0u;
                    d[1] = 0u;
                    d[2] = 0u;
                    d[3] = 0u;
                }
            }
        }
    };

    if (kt_start < kt_end) {
        load_buf(kt_start, 0);
        __syncthreads();
    }

    for (int kt_base = kt_start; kt_base < kt_end; kt_base += kBK_KT) {
        const int buf = ((kt_base - kt_start) >> 3) & 1;
        const int rem_kt = kt_end - kt_base;
        const int n_steps = (rem_kt < kBK_KT) ? rem_kt : kBK_KT;
        #pragma nounroll
        for (int step = 0; step < n_steps; ++step) {
            const uint4 wv0 = *reinterpret_cast<const uint4*>(&lds_w[buf][wave * 16 + l16][step * 4]);
            const hix2_i32x4 b0 = {static_cast<int>(wv0.x), static_cast<int>(wv0.y), static_cast<int>(wv0.z), static_cast<int>(wv0.w)};
            #pragma unroll
            for (int mi = 0; mi < kMTiles; ++mi) {
                if (kMTiles == 1 || mi < n_m_tiles) {
                    const uint4 av = *reinterpret_cast<const uint4*>(&lds_a[buf][mi * 16u + l16][step * 4]);
                    const hix2_i32x4 a_tile = {static_cast<int>(av.x), static_cast<int>(av.y), static_cast<int>(av.z), static_cast<int>(av.w)};
                    acc[mi] = hix2_wmma_i32_s8(a_tile, b0, acc[mi]);
                }
            }
        }
        if constexpr (HAS_BLK_SCALE) {
            const int blk_idx = hix2_v6_div_blk(kt_base, tiles_per_blk);
            const float bs0 = valid0 ? hix2_h_bits2f(blk_scale[static_cast<size_t>(row0) * n_blk_k + blk_idx]) : 0.0f;
            #pragma unroll
            for (int mi = 0; mi < kMTiles; ++mi) {
                if (kMTiles == 1 || mi < n_m_tiles) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) facc[mi][i] += static_cast<float>(acc[mi][i]) * bs0;
                }
                acc[mi] = {0, 0, 0, 0, 0, 0, 0, 0};
            }
        }
        if (kt_base + kBK_KT < kt_end) {
            load_buf(kt_base + kBK_KT, buf ^ 1);
            __syncthreads();
        }
    }

    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    G_CPTR(float) row_scale = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
    const float sc0 = (apply_rs && (!SPLIT_K || is_routed) && valid0) ? row_scale[row0] : 1.0f;
    const int64_t out_stride = static_cast<int64_t>(args.out_stride);
    if constexpr (SPLIT_K) {
        G_PTR(float) part = reinterpret_cast<G_PTR(float)>(args.out_va)
            + static_cast<int64_t>(blockIdx.z) * static_cast<int64_t>(args.pairs) * out_stride;
        #pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) {
            if (kMTiles == 1 || mi < n_m_tiles) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = mi * 16 + hix2_wmma_row(static_cast<int>(lane), i);
                    const int32_t pid = sh_id[m];
                    if (pid >= 0 && valid0) {
                        const float v0 = HAS_BLK_SCALE ? facc[mi][i] : static_cast<float>(acc[mi][i]);
                        part[static_cast<int64_t>(pid) * out_stride + row0] = (is_routed && apply_rs) ? (v0 * sc0) : v0;
                    }
                }
            }
        }
    } else if (args.out_f32 != 0u) {
        G_PTR(float) out_f32 = reinterpret_cast<G_PTR(float)>(args.out_va);
        #pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) {
            if (kMTiles == 1 || mi < n_m_tiles) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = mi * 16 + hix2_wmma_row(static_cast<int>(lane), i);
                    const int32_t pid = sh_id[m];
                    if (pid >= 0 && valid0) {
                        const float v0 = HAS_BLK_SCALE ? facc[mi][i] : static_cast<float>(acc[mi][i]);
                        out_f32[static_cast<int64_t>(pid) * out_stride + row0] = v0 * (sc0 * sh_xsc[m]);
                    }
                }
            }
        }
    } else {
        G_PTR(uint16_t) out_f16 = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
        #pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) {
            if (kMTiles == 1 || mi < n_m_tiles) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = mi * 16 + hix2_wmma_row(static_cast<int>(lane), i);
                    const int32_t pid = sh_id[m];
                    if (pid >= 0 && valid0) {
                        const float v0 = HAS_BLK_SCALE ? facc[mi][i] : static_cast<float>(acc[mi][i]);
                        out_f16[static_cast<int64_t>(pid) * out_stride + row0] = hix2_f2h_bits(v0 * (sc0 * sh_xsc[m]));
                    }
                }
            }
        }
    }
}
#endif
__device__ __forceinline__ void v6_gemm_decode_coop(
    G_CPTR(Hix2Hi2V6Desc) desc,
    G_CPTR(uint32_t) tile_ptr,
    int cid_t,
    bool has_cb3,
    uint32_t lane,
    uint32_t& q0_out,
    uint32_t& q1_out) {
    hix2_v6_decode_tile_coop_w32_fn<false>(
        [&]() __attribute__((always_inline)) { return desc; },
        has_cb3, tile_ptr, cid_t, lane, q0_out, q1_out);
}

__device__ __forceinline__ void v6_gemm_decode_coop_pre(
    G_CPTR(Hix2Hi2V6Desc) desc,
    G_CPTR(uint32_t) tile_ptr,
    int cid_t,
    bool has_cb3,
    uint32_t lane,
    uint32_t w_lo,
    uint32_t& q0_out,
    uint32_t& q1_out) {
    hix2_v6_decode_tile_coop_w32_pre_fn<false>(
        [&]() __attribute__((always_inline)) { return desc; },
        has_cb3, tile_ptr, cid_t, lane, w_lo, q0_out, q1_out);
}

template <bool PRELOAD_WHI = false, int MAX_BATCH = 4, typename ConsumeFn>
__device__ __forceinline__ void v6_coop_decode_batch4(
    G_CPTR(Hix2Hi2V6Desc) desc,
    G_CPTR(uint32_t) codes,
    bool has_cb3,
    uint32_t lane,
    uint32_t toff_lane,
    uint32_t tcid_lane,
    int kb,
    int b_cnt,
    ConsumeFn&& consume) {
    auto issue_w = [&](int t, uint32_t& toff_o, int& cid_o, uint32_t& wlo_o, uint32_t& whi_o) __attribute__((always_inline)) {
        toff_o = hix2_readfirst_u32(hix2_v6_shfl_u32(toff_lane, static_cast<uint32_t>(kb + t)));
        cid_o = static_cast<int>(hix2_readfirst_u32(hix2_v6_shfl_u32(tcid_lane, static_cast<uint32_t>(kb + t))));
        const uint32_t nw_p = (cid_o == 20) ? 26u
            : ((cid_o == 18 && !has_cb3) ? 30u
            : ((cid_o == 9 || cid_o == 10 || cid_o == 25 || cid_o == 27) ? 32u : 0u));
        wlo_o = (lane < nw_p) ? codes[toff_o + lane] : 0u;
        if constexpr (PRELOAD_WHI) {
            const uint32_t nw_hi = (cid_o == 10) ? 2u : ((cid_o == 25) ? 8u : ((cid_o == 27) ? 10u : 0u));
            whi_o = (lane < nw_hi) ? codes[toff_o + 32u + lane] : 0u;
        }
    };
    uint32_t to0 = 0u, to1 = 0u, to2 = 0u, to3 = 0u;
    int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
    uint32_t wh0 = 0u, wh1 = 0u, wh2 = 0u, wh3 = 0u;
    issue_w(0, to0, c0, w0, wh0);
    if (b_cnt > 1) issue_w(1, to1, c1, w1, wh1);
    if constexpr (MAX_BATCH > 2) {
        if (b_cnt > 2) issue_w(2, to2, c2, w2, wh2);
        if (b_cnt > 3) issue_w(3, to3, c3, w3, wh3);
    }
    #pragma nounroll
    for (int t = 0; t < b_cnt; ++t) {
        const uint32_t toff = (MAX_BATCH > 2)
            ? ((t == 0) ? to0 : ((t == 1) ? to1 : ((t == 2) ? to2 : to3)))
            : ((t == 0) ? to0 : to1);
        const int cid_t = (MAX_BATCH > 2)
            ? ((t == 0) ? c0 : ((t == 1) ? c1 : ((t == 2) ? c2 : c3)))
            : ((t == 0) ? c0 : c1);
        const uint32_t w_lo = (MAX_BATCH > 2)
            ? ((t == 0) ? w0 : ((t == 1) ? w1 : ((t == 2) ? w2 : w3)))
            : ((t == 0) ? w0 : w1);
        uint32_t q0 = 0u, q1 = 0u;
        if constexpr (PRELOAD_WHI) {
            const uint32_t w_hi = (MAX_BATCH > 2)
                ? ((t == 0) ? wh0 : ((t == 1) ? wh1 : ((t == 2) ? wh2 : wh3)))
                : ((t == 0) ? wh0 : wh1);
            hix2_v6_decode_tile_coop_w32_pre_whi_fn<false>(
                [&]() __attribute__((always_inline)) { return desc; },
                has_cb3, codes + toff, cid_t, lane, w_lo, w_hi, q0, q1);
        } else {
            v6_gemm_decode_coop_pre(desc, codes + toff, cid_t, has_cb3, lane, w_lo, q0, q1);
        }
        consume(t, q0, q1);
    }
}

struct V6Pre20_18 {
    uint32_t p9_addr;  // wi0<<2 | (wi1<<2)<<8 | (wif<<2)<<16 | shf<<24
    uint32_t p18_addr; // wi0<<2 | (wi1<<2)<<8 | (wif<<2)<<16 | shf<<24
    uint32_t p_sh;     // sh0_9 | (sh1_9<<8) | (lt9_9<<15) | (sh_7<<16) | (ge2_7<<21) | (eq1_7<<22)

    __device__ __forceinline__ void init(uint32_t lane) {
        const uint32_t ln = lane & 31u;
        const uint32_t h = ln & 1u;

        int s0_9 = static_cast<int>(2u * ln + 1u) * 9 - 24;
        if (s0_9 < 0) s0_9 += 576;
        const uint32_t wi0_9 = static_cast<uint32_t>(s0_9 >> 5);
        const uint32_t sb0_9 = static_cast<uint32_t>(s0_9 & 31);
        const uint32_t wi1_9 = (wi0_9 + 1u < 18u) ? (wi0_9 + 1u) : 0u;
        const uint32_t lt9_9 = (sb0_9 < 9u) ? 1u : 0u;
        const uint32_t sh0_9 = lt9_9 ? (8u - sb0_9) : (40u - sb0_9);
        const uint32_t sh1_9 = 31u - sb0_9;
        p9_addr = ((wi0_9 << 2) & 0xFFu)
            | (((wi1_9 << 2) & 0xFFu) << 8)
            | (((18u + (ln >> 2)) << 2) << 16)
            | (((ln & 3u) * 2u) << 24);

        int s0_7 = static_cast<int>(2u * ln + 1u) * 7 - 24;
        if (s0_7 < 0) s0_7 += 448;
        const uint32_t wi0_7 = static_cast<uint32_t>(s0_7 >> 5);
        const uint32_t sb0_7 = static_cast<uint32_t>(s0_7 & 31);
        const uint32_t wi1_7 = (wi0_7 + 1u < 14u) ? (wi0_7 + 1u) : 0u;
        const uint32_t ge2_7 = (sb0_7 >= 2u) ? 1u : 0u;
        const uint32_t eq1_7 = (sb0_7 == 1u) ? 1u : 0u;
        const uint32_t sh_7 = ge2_7 ? (33u - sb0_7) : 0u;
        p18_addr = ((wi0_7 << 2) & 0xFFu)
            | (((wi1_7 << 2) & 0xFFu) << 8)
            | (((14u + (ln >> 1)) << 2) << 16)
            | ((h * 4u) << 24);

        p_sh = sh0_9 | (sh1_9 << 8) | (lt9_9 << 15) | (sh_7 << 16) | (ge2_7 << 21) | (eq1_7 << 22);
    }

    __device__ __forceinline__ void shfl_pair(
        bool is20_a, uint32_t wa_lo,
        bool is20_b, uint32_t wb_lo,
        uint32_t& wa_0, uint32_t& wb_0, uint32_t& fr_0,
        uint32_t& wa_1, uint32_t& wb_1, uint32_t& fr_1) const {
        const uint32_t addr_a = is20_a ? p9_addr : p18_addr;
        const uint32_t addr_b = is20_b ? p9_addr : p18_addr;
        wa_0 = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>(addr_a & 0xFFu), static_cast<int>(wa_lo)));
        wb_0 = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>((addr_a >> 8) & 0xFFu), static_cast<int>(wa_lo)));
        fr_0 = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>((addr_a >> 16) & 0xFFu), static_cast<int>(wa_lo)));
        wa_1 = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>(addr_b & 0xFFu), static_cast<int>(wb_lo)));
        wb_1 = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>((addr_b >> 8) & 0xFFu), static_cast<int>(wb_lo)));
        fr_1 = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>((addr_b >> 16) & 0xFFu), static_cast<int>(wb_lo)));
    }

    __device__ __forceinline__ void shfl_single(
        bool is20, uint32_t w_lo,
        uint32_t& wa_o, uint32_t& wb_o, uint32_t& fr_o) const {
        const uint32_t addr = is20 ? p9_addr : p18_addr;
        wa_o = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>(addr & 0xFFu), static_cast<int>(w_lo)));
        wb_o = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>((addr >> 8) & 0xFFu), static_cast<int>(w_lo)));
        fr_o = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>((addr >> 16) & 0xFFu), static_cast<int>(w_lo)));
    }

    __device__ __forceinline__ void decode_from_shfl_luts(
        bool is20, uint32_t wa, uint32_t wb, uint32_t f_raw,
        uint32_t k0, uint32_t k1,
        uint32_t l1, uint32_t l3, uint32_t l5, uint32_t l7,
        uint32_t a1, uint32_t b1,
        uint32_t& q0_out, uint32_t& q1_out) const {
        if (is20) {
            const uint32_t sh0 = p_sh & 31u;
            const uint32_t sh1 = (p_sh >> 8) & 31u;
            const uint32_t x1 = __builtin_amdgcn_alignbit(wa, wb, sh1) & 0xFFFFFFu;
            const uint32_t x0_ab = __builtin_amdgcn_alignbit(wa, wb, sh0);
            const uint32_t x0_sr = wa >> sh0;
            const uint32_t x0 = (((p_sh & (1u << 15)) != 0u) ? x0_sr : x0_ab) & 0xFFFFFFu;
            const uint32_t f_sh = f_raw >> (p9_addr >> 24);
            q0_out = hix2_v6_decode_cid20_k_luts_fw5(x0, (f_sh << 5) & 0x20202020u, k0, l1, l3, l5, l7);
            q1_out = hix2_v6_decode_cid20_k_luts_fw5(x1, (f_sh << 4) & 0x20202020u, k1, l1, l3, l5, l7);
        } else {
            const uint32_t sh7 = (p_sh >> 16) & 31u;
            const uint32_t ab = __builtin_amdgcn_alignbit(wa, wb, sh7);
            // (2*ln + 1)*7 - 24 is always odd across ln=0..31, so sb0_7 != 0 (either >=2 or ==1 -> wa).
            const uint32_t w31 = ((p_sh & (1u << 21)) != 0u) ? ab : wa;
            const uint32_t x0 = (w31 >> 7) & 0xFFFFFFu;
            const uint32_t x1 = w31 & 0xFFFFFFu;
            const uint32_t f_sh = f_raw >> (p18_addr >> 24);
            q0_out = hix2_v6_decode_cid18_k_luts_fw4(x0, (f_sh << 2) & 0x0C0C0C0Cu, k0, a1, b1);
            q1_out = hix2_v6_decode_cid18_k_luts_fw4(x1, f_sh & 0x0C0C0C0Cu, k1, a1, b1);
        }
    }

    __device__ __forceinline__ void decode_from_shfl(
        bool is20, uint32_t w_lo, uint32_t wa, uint32_t wb, uint32_t f_raw,
        uint32_t& q0_out, uint32_t& q1_out) const {
        const uint32_t vz = hix2_v6_vz_from_v(w_lo);
        const bool h = (p18_addr & (1u << 26)) != 0u;
        const uint32_t k0 = h ? 0xBE79B1u : 0x9C08B7u;
        const uint32_t k1 = h ? 0x93FDEDu : 0x21C301u;
        const uint32_t l1 = kHix2V6Cid20Lut[1] ^ vz;
        const uint32_t l3 = kHix2V6Cid20Lut[3] ^ vz;
        const uint32_t l5 = kHix2V6Cid20Lut[5] ^ vz;
        const uint32_t l7 = kHix2V6Cid20Lut[7] ^ vz;
        const uint32_t a1 = kHix2V6Cid18Lut[1] ^ vz;
        const uint32_t b1 = kHix2V6Cid18Lut[3] ^ vz;
        decode_from_shfl_luts(is20, wa, wb, f_raw, k0, k1, l1, l3, l5, l7, a1, b1, q0_out, q1_out);
    }
};

#if !defined(HIX2_RDNA3)
template <int BM, bool HAS_BLK_SCALE, bool SPLIT_K>
__device__ __forceinline__ void v6_gemm_a8_loop(
    Hix2V5GemmA8Args args,
    G_CPTR(Hix2Hi2V6Desc) desc,
    bool is_routed,
    int32_t ci_count,
    int rt_base,
    int n_rt,
    int n_kt,
    int k,
    uint32_t (&lds_a)[BM][36],
    uint32_t (&lds_w)[32][72],
    const int32_t (&sh_id)[BM],
    const int32_t (&sh_xrow)[BM],
    const float (&sh_xsc)[BM]) {
    constexpr int kBK_KT = 8;
    constexpr int kNT = (BM == 64) ? 128 : 64;
    constexpr int kTwCount = kNT >> 4;
    constexpr int kRowsPerTw = BM / kTwCount;
    constexpr int kWSliceRows = (kNT == 128) ? 4 : 8;
    constexpr int kWaves = kNT >> 5;
    constexpr int kRtPerWave = 4 / kWaves;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const int tw = tid >> 4;
    const int tc = tid & 15;
    const int row0 = rt_base * 16 + tc * 4;
    const int total_rows = static_cast<int>(__builtin_amdgcn_readfirstlane(desc->r_total));
    const bool is_soa = ((desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u);
    const bool has_cb3 = ((desc->flags & HIX2_HI2V6_FLAG_HAS_CB3) != 0u);
    const int ucid = static_cast<int>(__builtin_amdgcn_readfirstlane(desc->uniform_cid));

    G_CPTR(uint16_t) blk_scale = HAS_BLK_SCALE ? reinterpret_cast<G_CPTR(uint16_t)>(desc->blk_scale_va) : nullptr;
    const int tiles_per_blk = HAS_BLK_SCALE ? static_cast<int>(desc->blk_k / HIX2_HI2V6_TILE_W) : 0;
    const int n_blk_k = (HAS_BLK_SCALE && tiles_per_blk > 0) ? ((n_kt + tiles_per_blk - 1) / tiles_per_blk) : 0;

    const int n_chunks = (n_kt + kBK_KT - 1) / kBK_KT;
    int ck_start = 0;
    int ck_end = n_chunks;
    if constexpr (SPLIT_K) {
        const uint32_t bz = static_cast<uint32_t>(blockIdx.z);
        const uint32_t sk = (args.split_k > 1u) ? args.split_k : 1u;
        const int ck_per = (n_chunks + static_cast<int>(sk) - 1) / static_cast<int>(sk);
        ck_start = static_cast<int>(bz) * ck_per;
        const int cand = ck_start + ck_per;
        ck_end = (cand < n_chunks) ? cand : n_chunks;
    }
    const int kt_start = ck_start * kBK_KT;
    const int kt_end = (ck_end * kBK_KT < n_kt) ? (ck_end * kBK_KT) : n_kt;

    union {
        int32_t i[kRowsPerTw][4];
        float f[kRowsPerTw][4];
    } main_acc;
    int32_t blk_acc[kRowsPerTw][4];
    if constexpr (HAS_BLK_SCALE) {
        #pragma unroll
        for (int mi = 0; mi < kRowsPerTw; ++mi) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                main_acc.f[mi][j] = 0.0f;
                blk_acc[mi][j] = 0;
            }
        }
    } else {
        #pragma unroll
        for (int mi = 0; mi < kRowsPerTw; ++mi) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) main_acc.i[mi][j] = 0;
        }
    }

    struct SoaVec4Tag { char x[3]; };
    struct SoaTagT { char x[2]; };
    struct SoaTagF { char x[1]; };
    const int nrg = (ci_count + kRowsPerTw - 1) / kRowsPerTw;
    const int a_iters = (nrg * kRowsPerTw * 8 + kNT - 1) / kNT;
    G_CPTR(int8_t) x_i8 = reinterpret_cast<G_CPTR(int8_t)>(args.x_i8_va);
    G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
    G_CPTR(uint32_t) tile_off = is_soa ? nullptr : reinterpret_cast<G_CPTR(uint32_t)>(desc->tile_off_va);
    G_CPTR(uint8_t) tile_cid = is_soa ? nullptr : reinterpret_cast<G_CPTR(uint8_t)>(desc->tile_cid_va);

    auto run_kt_loop = [&](auto is_soa_tag) __attribute__((always_inline)) {
        constexpr int kTagKind = static_cast<int>(sizeof(decltype(is_soa_tag)));
        constexpr bool kSoaVec4 = (kTagKind == 3);
        constexpr bool kSoa = (kTagKind == 2);

        bool fast_ok = false;
        if constexpr (BM == 16 && kTagKind == 1) {
            bool w_fast_ok = true;
            #pragma unroll
            for (int rw = 0; rw < kRtPerWave; ++rw) {
                const int r_t = rt_base + wave * kRtPerWave + rw;
                if (r_t < n_rt) {
                    for (int t = static_cast<int>(lane); t < n_kt; t += 32) {
                        const uint8_t cid = tile_cid[r_t * n_kt + t];
                        const bool is20 = (cid == 20u);
                        const bool is18_fast = (cid == 18u && !has_cb3);
                        if (!(is20 || is18_fast)) w_fast_ok = false;
                    }
                }
            }
            const bool cta_all_w = (rt_base + 3 < n_rt);
            const bool blk_fast_ok = !HAS_BLK_SCALE || (tiles_per_blk >= 8);
            fast_ok = cta_all_w && blk_fast_ok && (__all(w_fast_ok ? 1 : 0) != 0);
        }

        #pragma nounroll
        for (int kt_base = kt_start; kt_base < kt_end; kt_base += kBK_KT) {
            for (int i = 0; i < a_iters; ++i) {
                const int idx = tid + i * kNT;
                const int mr = idx >> 3;
                const int ch = idx & 7;
                if (mr < BM) {
                    const int xrow = sh_xrow[mr];
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (xrow >= 0 && (kt_base + ch) < kt_end) {
                        v = *reinterpret_cast<G_CPTR(uint4)>(
                            x_i8 + static_cast<int64_t>(xrow) * k + (kt_base + ch) * 16);
                    }
                    *reinterpret_cast<uint4*>(&lds_a[mr][ch * 4]) = v;
                }
            }

            const int rem_kt = kt_end - kt_base;
            const int n_tiles_load = (rem_kt < kBK_KT) ? rem_kt : kBK_KT;
            if constexpr (kSoaVec4) {
                if (n_tiles_load == 8) {
                    uint32_t ln = lane;
                    asm volatile("" : "+v"(ln));
                    const uint32_t lane_k = ln & 1u;
                    const uint32_t lane_w = ln >> 1;
                    const uint32_t n_kt_u = static_cast<uint32_t>(n_kt);
                    const uint32_t iter_stride = 16u * n_kt_u;
                    const uint32_t lane_off = lane_w * n_kt_u + static_cast<uint32_t>(kt_base) + lane_k * 4u;
                    const int kw_base = static_cast<int>(lane_k * 16u + (lane_w & 3u));
                    #pragma unroll
                    for (int rw = 0; rw < kRtPerWave; ++rw) {
                        const int r_loc = wave * kRtPerWave + rw;
                        const int rt_t = rt_base + r_loc;
                        if (rt_t < n_rt) {
                            G_CPTR(uint32_t) base_ptr = codes + static_cast<size_t>(rt_t) * 64ull * n_kt_u + lane_off;
                            const int row_base = r_loc * 16 + static_cast<int>(lane_w >> 2);
                            auto store_u4 = [&](int iter, uint4 v) __attribute__((always_inline)) {
                                const int col = row_base + iter * 4;
                                lds_w[kw_base + 0][col] = v.x;
                                lds_w[kw_base + 4][col] = v.y;
                                lds_w[kw_base + 8][col] = v.z;
                                lds_w[kw_base + 12][col] = v.w;
                            };
                            const uint4 v0 = *reinterpret_cast<G_CPTR(uint4)>(base_ptr + 0u * iter_stride);
                            const uint4 v1 = *reinterpret_cast<G_CPTR(uint4)>(base_ptr + 1u * iter_stride);
                            store_u4(0, v0);
                            store_u4(1, v1);
                            const uint4 v2 = *reinterpret_cast<G_CPTR(uint4)>(base_ptr + 2u * iter_stride);
                            const uint4 v3 = *reinterpret_cast<G_CPTR(uint4)>(base_ptr + 3u * iter_stride);
                            store_u4(2, v2);
                            store_u4(3, v3);
                        }
                    }
                } else {
                    const int r_loc = tid >> 4;
                    const int kt_loc = (tid >> 1) & 7;
                    const int w_slice = tid & 1;
                    const int rt_t = rt_base + r_loc;
                    const int kt_t = kt_base + kt_loc;
                    if (rt_t < n_rt && kt_t < kt_end) {
                        constexpr int kSub4 = kWSliceRows >> 2;
                        #pragma nounroll
                        for (int sh = 0; sh < kSub4; ++sh) {
                            const int s4 = w_slice * kSub4 + sh;
                            auto store_w4 = [&](int r_sub, uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3) {
                                const int row = r_loc * 16 + s4 * 4 + r_sub;
                                const int kw0 = kt_loc * 4;
                                lds_w[kw0 + 0][row] = q0;
                                lds_w[kw0 + 1][row] = q1;
                                lds_w[kw0 + 2][row] = q2;
                                lds_w[kw0 + 3][row] = q3;
                            };
                            hix2_v6_visit_plain8_slice<4, false>(codes, rt_t, kt_t, n_kt, s4, store_w4);
                        }
                    }
                }
            } else if constexpr (kSoa) {
                const int r_loc = (kNT == 128) ? (tid >> 5) : (tid >> 4);
                const int kt_loc = (kNT == 128) ? ((tid >> 2) & 7) : ((tid >> 1) & 7);
                const int w_slice = (kNT == 128) ? (tid & 3) : (tid & 1);
                const int rt_t = rt_base + r_loc;
                const int kt_t = kt_base + kt_loc;
                if (rt_t < n_rt && kt_t < kt_end) {
                    constexpr int kSub4 = kWSliceRows >> 2;
                    #pragma nounroll
                    for (int sh = 0; sh < kSub4; ++sh) {
                        const int s4 = w_slice * kSub4 + sh;
                        auto store_w4 = [&](int r_sub, uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3) {
                            const int row = r_loc * 16 + s4 * 4 + r_sub;
                            const int kw0 = kt_loc * 4;
                            lds_w[kw0 + 0][row] = q0;
                            lds_w[kw0 + 1][row] = q1;
                            lds_w[kw0 + 2][row] = q2;
                            lds_w[kw0 + 3][row] = q3;
                        };
                        if (ucid == 23) {
                            hix2_v6_visit_plain8_slice<4, false>(codes, rt_t, kt_t, n_kt, s4, store_w4);
                        } else if (ucid == 9) {
                            hix2_v6_visit_cid9_slice<4, false>(codes, rt_t, kt_t, n_kt, s4, store_w4);
                        } else {
                            hix2_v6_visit_slice_soa<4, false, true>(desc, rt_t, kt_t, n_kt, s4, store_w4);
                        }
                    }
                }
            } else {
                auto decode_w_generic_non_soa = [&]() __attribute__((always_inline)) {
                    #pragma nounroll
                    for (int rw = 0; rw < kRtPerWave; ++rw) {
                        const int r_loc = wave * kRtPerWave + rw;
                        const int rt_t = rt_base + r_loc;
                        if (rt_t < n_rt) {
                            uint32_t toff_lane = 0u;
                            uint32_t tcid_lane = 0u;
                            if (static_cast<int>(lane) < n_tiles_load) {
                                const int tid_tile = rt_t * n_kt + kt_base + static_cast<int>(lane);
                                toff_lane = tile_off[tid_tile];
                                tcid_lane = static_cast<uint32_t>(tile_cid[tid_tile]);
                            }
                            #pragma nounroll
                            for (int kb = 0; kb < n_tiles_load; kb += 4) {
                                const int b_cnt = (n_tiles_load - kb < 4) ? (n_tiles_load - kb) : 4;
                                v6_coop_decode_batch4<false, 4>(
                                    desc, codes, has_cb3, lane, toff_lane, tcid_lane, kb, b_cnt,
                                    [&](int t, uint32_t q0, uint32_t q1) __attribute__((always_inline)) {
                                        const int kt_loc = kb + t;
                                        const int row = r_loc * 16 + static_cast<int>(lane >> 1);
                                        const int kw0 = kt_loc * 4 + static_cast<int>((lane & 1u) * 2u);
                                        lds_w[kw0 + 0][row] = q0;
                                        lds_w[kw0 + 1][row] = q1;
                                    });
                            }
                        }
                    }
                };
                if constexpr (BM == 16) {
                    if (!fast_ok) {
                        decode_w_generic_non_soa();
                    } else {
                        const uint64_t codes_va_raw = reinterpret_cast<uint64_t>(codes);
                        const uint64_t codes_va_s =
                            static_cast<uint64_t>(hix2_readfirst_u32(static_cast<uint32_t>(codes_va_raw))) |
                            (static_cast<uint64_t>(hix2_readfirst_u32(static_cast<uint32_t>(codes_va_raw >> 32))) << 32);
                        const uint64_t tile_off_va_s =
                            static_cast<uint64_t>(hix2_readfirst_u32(static_cast<uint32_t>(desc->tile_off_va))) |
                            (static_cast<uint64_t>(hix2_readfirst_u32(static_cast<uint32_t>(desc->tile_off_va >> 32))) << 32);
                        #pragma nounroll
                        for (int rw = 0; rw < kRtPerWave; ++rw) {
                            const int r_loc = wave * kRtPerWave + rw;
                            const int rt_t = rt_base + r_loc;
                            const uint32_t kt_u = hix2_readfirst_u32(static_cast<uint32_t>(kt_base));
                            const __attribute__((address_space(4))) uint32_t* __restrict__ tp =
                                reinterpret_cast<const __attribute__((address_space(4))) uint32_t*>(tile_off_va_s)
                                + static_cast<size_t>(rt_t) * static_cast<size_t>(n_kt)
                                + static_cast<size_t>(kt_u);
                            uint32_t tcid_lane = 0u;
                            if (static_cast<int>(lane) < n_tiles_load) {
                                tcid_lane = static_cast<uint32_t>(tile_cid[rt_t * n_kt + kt_base + static_cast<int>(lane)]);
                            }
                            const uint32_t valid_mask = (1u << n_tiles_load) - 1u;
                            const uint32_t is20_sub = hix2_readfirst_u32(__ballot(tcid_lane == 20u)) & valid_mask;
                            uint32_t ln_w = lane;
                            asm volatile("" : "+v"(ln_w));
                            uint32_t ln_d = lane;
                            asm volatile("" : "+v"(ln_d));
                            uint32_t opaque0 = 0u;
                            asm volatile("" : "+v"(opaque0));
                            const uint32_t boff26 = (ln_w < 26u) ? (ln_w * 4u) : 0u;
                            const uint32_t boff30 = (ln_w < 30u) ? (ln_w * 4u) : 0u;
                            auto gload_w = [&](uint32_t off, uint32_t boff, uint32_t& out_w) __attribute__((always_inline)) {
                                const uint64_t base = codes_va_s + static_cast<uint64_t>(off) * 4ull;
                                asm("global_load_dword %0, %1, %2" : "=v"(out_w) : "v"(boff), "s"(base));
                            };
                            uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
                            uint32_t w4 = 0u, w5 = 0u, w6 = 0u, w7 = 0u;
                            if (n_tiles_load == 8) {
                                if (is20_sub == 0xFFu) {
                                    gload_w(hix2_readfirst_u32(tp[0]), boff26, w0);
                                    gload_w(hix2_readfirst_u32(tp[1]), boff26, w1);
                                    gload_w(hix2_readfirst_u32(tp[2]), boff26, w2);
                                    gload_w(hix2_readfirst_u32(tp[3]), boff26, w3);
                                    gload_w(hix2_readfirst_u32(tp[4]), boff26, w4);
                                    gload_w(hix2_readfirst_u32(tp[5]), boff26, w5);
                                    gload_w(hix2_readfirst_u32(tp[6]), boff26, w6);
                                    gload_w(hix2_readfirst_u32(tp[7]), boff26, w7);
                                } else if (is20_sub == 0x00u) {
                                    gload_w(hix2_readfirst_u32(tp[0]), boff30, w0);
                                    gload_w(hix2_readfirst_u32(tp[1]), boff30, w1);
                                    gload_w(hix2_readfirst_u32(tp[2]), boff30, w2);
                                    gload_w(hix2_readfirst_u32(tp[3]), boff30, w3);
                                    gload_w(hix2_readfirst_u32(tp[4]), boff30, w4);
                                    gload_w(hix2_readfirst_u32(tp[5]), boff30, w5);
                                    gload_w(hix2_readfirst_u32(tp[6]), boff30, w6);
                                    gload_w(hix2_readfirst_u32(tp[7]), boff30, w7);
                                } else {
                                    gload_w(hix2_readfirst_u32(tp[0]), ((is20_sub & 1u) != 0u) ? boff26 : boff30, w0);
                                    gload_w(hix2_readfirst_u32(tp[1]), ((is20_sub & 2u) != 0u) ? boff26 : boff30, w1);
                                    gload_w(hix2_readfirst_u32(tp[2]), ((is20_sub & 4u) != 0u) ? boff26 : boff30, w2);
                                    gload_w(hix2_readfirst_u32(tp[3]), ((is20_sub & 8u) != 0u) ? boff26 : boff30, w3);
                                    gload_w(hix2_readfirst_u32(tp[4]), ((is20_sub & 16u) != 0u) ? boff26 : boff30, w4);
                                    gload_w(hix2_readfirst_u32(tp[5]), ((is20_sub & 32u) != 0u) ? boff26 : boff30, w5);
                                    gload_w(hix2_readfirst_u32(tp[6]), ((is20_sub & 64u) != 0u) ? boff26 : boff30, w6);
                                    gload_w(hix2_readfirst_u32(tp[7]), ((is20_sub & 128u) != 0u) ? boff26 : boff30, w7);
                                }
                            } else {
                                if (0 < n_tiles_load) gload_w(hix2_readfirst_u32(tp[0]), ((is20_sub & 1u) != 0u) ? boff26 : boff30, w0);
                                if (1 < n_tiles_load) gload_w(hix2_readfirst_u32(tp[1]), ((is20_sub & 2u) != 0u) ? boff26 : boff30, w1);
                                if (2 < n_tiles_load) gload_w(hix2_readfirst_u32(tp[2]), ((is20_sub & 4u) != 0u) ? boff26 : boff30, w2);
                                if (3 < n_tiles_load) gload_w(hix2_readfirst_u32(tp[3]), ((is20_sub & 8u) != 0u) ? boff26 : boff30, w3);
                                if (4 < n_tiles_load) gload_w(hix2_readfirst_u32(tp[4]), ((is20_sub & 16u) != 0u) ? boff26 : boff30, w4);
                                if (5 < n_tiles_load) gload_w(hix2_readfirst_u32(tp[5]), ((is20_sub & 32u) != 0u) ? boff26 : boff30, w5);
                                if (6 < n_tiles_load) gload_w(hix2_readfirst_u32(tp[6]), ((is20_sub & 64u) != 0u) ? boff26 : boff30, w6);
                                if (7 < n_tiles_load) gload_w(hix2_readfirst_u32(tp[7]), ((is20_sub & 128u) != 0u) ? boff26 : boff30, w7);
                            }
                            V6Pre20_18 pre_ns;
                            pre_ns.init(ln_d);
                            const int dec_row = r_loc * 16 + static_cast<int>(ln_d >> 1);
                            const int dec_kw_lane = static_cast<int>((ln_d & 1u) * 2u);
                            const bool dec_h = (ln_d & 1u) != 0u;
                            const uint32_t dec_k0 = dec_h ? 0xBE79B1u : 0x9C08B7u;
                            const uint32_t dec_k1 = dec_h ? 0x93FDEDu : 0x21C301u;
                            const uint32_t l1 = kHix2V6Cid20Lut[1] ^ opaque0;
                            const uint32_t l3 = kHix2V6Cid20Lut[3] ^ opaque0;
                            const uint32_t l5 = kHix2V6Cid20Lut[5] ^ opaque0;
                            const uint32_t l7 = kHix2V6Cid20Lut[7] ^ opaque0;
                            const uint32_t a1 = kHix2V6Cid18Lut[1] ^ opaque0;
                            const uint32_t b1 = kHix2V6Cid18Lut[3] ^ opaque0;
                            auto decode_run = [&](int n, auto f_fn) __attribute__((always_inline)) {
                                #pragma nounroll
                                for (int k = 0; k < n; ++k) {
                                    const uint32_t wl = (k == 0) ? w0 : ((k == 1) ? w1 : ((k == 2) ? w2 : ((k == 3) ? w3 :
                                                        ((k == 4) ? w4 : ((k == 5) ? w5 : ((k == 6) ? w6 : w7))))));
                                    const bool f = f_fn(k);
                                    uint32_t wa, wb, fr, q0, q1;
                                    pre_ns.shfl_single(f, wl, wa, wb, fr);
                                    pre_ns.decode_from_shfl_luts(f, wa, wb, fr, dec_k0, dec_k1, l1, l3, l5, l7, a1, b1, q0, q1);
                                    const int kw0 = k * 4 + dec_kw_lane;
                                    lds_w[kw0 + 0][dec_row] = q0;
                                    lds_w[kw0 + 1][dec_row] = q1;
                                }
                            };
                            if (n_tiles_load == 8) {
                                if (is20_sub == 0xFFu) {
                                    decode_run(8, [](int) { return true; });
                                } else if (is20_sub == 0x00u) {
                                    decode_run(8, [](int) { return false; });
                                } else {
                                    decode_run(8, [&](int k) { return ((is20_sub >> k) & 1u) != 0u; });
                                }
                            } else {
                                decode_run(n_tiles_load, [&](int k) { return ((is20_sub >> k) & 1u) != 0u; });
                            }
                        }
                    }
                } else {
                    decode_w_generic_non_soa();
                }
            }
            __syncthreads();

            if (tw < nrg) {
                const int k_words = n_tiles_load * 4;
                const int r_off = tc * 4;
                const int m_off = tw * kRowsPerTw;

                auto run_sdot_range = [&](int kw_lo, int kw_hi, int32_t (&dst_acc)[kRowsPerTw][4]) __attribute__((always_inline)) {
                    if constexpr (BM == 64) {
                        #pragma nounroll
                        for (int kw = kw_lo; kw < kw_hi; kw += 2) {
                            const uint4 w0 = *reinterpret_cast<const uint4*>(&lds_w[kw + 0][r_off]);
                            const uint4 w1 = *reinterpret_cast<const uint4*>(&lds_w[kw + 1][r_off]);
                            #pragma unroll
                            for (int mi = 0; mi < kRowsPerTw; ++mi) {
                                const uint2 av = *reinterpret_cast<const uint2*>(&lds_a[m_off + mi][kw]);
                                dst_acc[mi][0] = hix2_v6_sdot4(w0.x, av.x, dst_acc[mi][0]);
                                dst_acc[mi][1] = hix2_v6_sdot4(w0.y, av.x, dst_acc[mi][1]);
                                dst_acc[mi][2] = hix2_v6_sdot4(w0.z, av.x, dst_acc[mi][2]);
                                dst_acc[mi][3] = hix2_v6_sdot4(w0.w, av.x, dst_acc[mi][3]);
                                dst_acc[mi][0] = hix2_v6_sdot4(w1.x, av.y, dst_acc[mi][0]);
                                dst_acc[mi][1] = hix2_v6_sdot4(w1.y, av.y, dst_acc[mi][1]);
                                dst_acc[mi][2] = hix2_v6_sdot4(w1.z, av.y, dst_acc[mi][2]);
                                dst_acc[mi][3] = hix2_v6_sdot4(w1.w, av.y, dst_acc[mi][3]);
                            }
                        }
                    } else {
                        #pragma nounroll
                        for (int kw = kw_lo; kw < kw_hi; ++kw) {
                            const uint4 w0 = *reinterpret_cast<const uint4*>(&lds_w[kw][r_off]);
                            #pragma unroll
                            for (int mi = 0; mi < kRowsPerTw; ++mi) {
                                const uint32_t av = lds_a[m_off + mi][kw];
                                dst_acc[mi][0] = hix2_v6_sdot4(w0.x, av, dst_acc[mi][0]);
                                dst_acc[mi][1] = hix2_v6_sdot4(w0.y, av, dst_acc[mi][1]);
                                dst_acc[mi][2] = hix2_v6_sdot4(w0.z, av, dst_acc[mi][2]);
                                dst_acc[mi][3] = hix2_v6_sdot4(w0.w, av, dst_acc[mi][3]);
                            }
                        }
                    }
                };
                if constexpr (HAS_BLK_SCALE) {
                    run_sdot_range(0, k_words, blk_acc);
                    const int blk_idx = hix2_v6_div_blk(kt_base, tiles_per_blk);
                    const bool blk_boundary = (kt_base + kBK_KT >= kt_end) ||
                        (tiles_per_blk <= kBK_KT) ||
                        (hix2_v6_div_blk(kt_base + kBK_KT, tiles_per_blk) != blk_idx);
                    if (blk_boundary && (row0 < total_rows)) {
                        G_CPTR(uint16_t) bsp = blk_scale + static_cast<size_t>(row0) * n_blk_k + blk_idx;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float bs = (row0 + j < total_rows) ? hix2_h_bits2f(bsp[static_cast<size_t>(j) * n_blk_k]) : 0.0f;
                            #pragma unroll
                            for (int mi = 0; mi < kRowsPerTw; ++mi) {
                                main_acc.f[mi][j] += static_cast<float>(blk_acc[mi][j]) * bs;
                                blk_acc[mi][j] = 0;
                            }
                        }
                    }
                } else {
                    run_sdot_range(0, k_words, main_acc.i);
                }
            }
            __syncthreads();
        }
    };
    if (is_soa) {
        if constexpr (BM == 16) {
            const bool vec4_ok = ((reinterpret_cast<uintptr_t>(codes) & 15ull) == 0ull) && ((n_kt & 3) == 0);
            if (ucid == 23 && vec4_ok) {
                run_kt_loop(SoaVec4Tag{});
            } else {
                run_kt_loop(SoaTagT{});
            }
        } else {
            run_kt_loop(SoaTagT{});
        }
    } else {
        run_kt_loop(SoaTagF{});
    }

    if (tw >= nrg || row0 >= total_rows) return;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    G_CPTR(float) row_scale = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
    float sc[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    if (apply_rs && (!SPLIT_K || is_routed)) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (row0 + j < total_rows) sc[j] = row_scale[row0 + j];
        }
    }
    const int m_off = tw * kRowsPerTw;
    const int64_t out_stride = static_cast<int64_t>(args.out_stride);
    if constexpr (SPLIT_K) {
        G_PTR(float) part = reinterpret_cast<G_PTR(float)>(args.out_va)
            + static_cast<int64_t>(blockIdx.z) * static_cast<int64_t>(args.pairs) * out_stride;
        for (int mi = 0; mi < kRowsPerTw; ++mi) {
            const int pid = sh_id[m_off + mi];
            if (pid >= 0) {
                const int64_t dst_row = static_cast<int64_t>(pid) * out_stride + row0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (row0 + j < total_rows) {
                        const float vj = HAS_BLK_SCALE ? main_acc.f[mi][j] : static_cast<float>(main_acc.i[mi][j]);
                        part[dst_row + j] = (is_routed && apply_rs) ? (vj * sc[j]) : vj;
                    }
                }
            }
        }
    } else if (args.out_f32 != 0u) {
        G_PTR(float) out_f32 = reinterpret_cast<G_PTR(float)>(args.out_va);
        for (int mi = 0; mi < kRowsPerTw; ++mi) {
            const int pid = sh_id[m_off + mi];
            if (pid >= 0) {
                const float xm = sh_xsc[m_off + mi];
                const int64_t dst_row = static_cast<int64_t>(pid) * out_stride + row0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (row0 + j < total_rows) {
                        const float vj = HAS_BLK_SCALE ? main_acc.f[mi][j] : static_cast<float>(main_acc.i[mi][j]);
                        out_f32[dst_row + j] = vj * (sc[j] * xm);
                    }
                }
            }
        }
    } else {
        G_PTR(uint16_t) out_f16 = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
        for (int mi = 0; mi < kRowsPerTw; ++mi) {
            const int pid = sh_id[m_off + mi];
            if (pid >= 0) {
                const float xm = sh_xsc[m_off + mi];
                const int64_t dst_row = static_cast<int64_t>(pid) * out_stride + row0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (row0 + j < total_rows) {
                        const float vj = HAS_BLK_SCALE ? main_acc.f[mi][j] : static_cast<float>(main_acc.i[mi][j]);
                        out_f16[dst_row + j] = hix2_f2h_bits(vj * (sc[j] * xm));
                    }
                }
            }
        }
    }
}
#endif

template <int BM, bool SPLIT_K>
__device__ __forceinline__ void v6_gemm_a8_impl(Hix2V5GemmA8Args args) {
    constexpr int kBN_RT = 4;
    constexpr int kLdsAStride = 36;
    constexpr int kLdsWStride = 36;

    const bool is_routed = (args.cta_info_va != 0ull);
    uint32_t bx = static_cast<uint32_t>(blockIdx.x);
    uint32_t by = static_cast<uint32_t>(blockIdx.y);
    if (!is_routed) {
        constexpr uint32_t kRastM = 4u;
        const uint32_t gx = static_cast<uint32_t>(gridDim.x);
        const uint32_t gy = static_cast<uint32_t>(gridDim.y);
        if (gx > kRastM && gy > 1u) {
            const uint32_t lin = by * gx + bx;
            const uint32_t per_grp = kRastM * gy;
            const uint32_t grp = lin / per_grp;
            const uint32_t in_grp = lin - grp * per_grp;
            const uint32_t m_grp = grp * kRastM;
            const uint32_t m_rem = gx - m_grp;
            const uint32_t m_width = (m_rem < kRastM) ? m_rem : kRastM;
            const uint32_t n_idx = in_grp / m_width;
            const uint32_t m_off = in_grp - n_idx * m_width;
            bx = m_grp + m_off;
            by = (grp & 1u) ? (gy - 1u - n_idx) : n_idx;
        }
    }

    int32_t ci_start = 0;
    int32_t ci_count = 0;
    G_CPTR(Hix2Hi2V6Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(args.descs_va);

    if (is_routed) {
        const uint32_t num_ctas = *reinterpret_cast<G_CPTR(uint32_t)>(args.num_ctas_va);
        if (bx >= num_ctas) return;
        const Hix2MoeCtaInfo ci = reinterpret_cast<G_CPTR(Hix2MoeCtaInfo)>(args.cta_info_va)[bx];
        if (ci.count <= 0 || ci.eid < 0) return;
        ci_start = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(ci.start));
        ci_count = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(ci.count));
        const uint32_t eid_u = hix2_readfirst_u32(static_cast<uint32_t>(ci.eid));
        desc = &desc[eid_u % args.expert_mod];
    } else {
        const uint32_t m_start = bx * static_cast<uint32_t>(BM);
        if (m_start >= args.pairs) return;
        const uint32_t rem = args.pairs - m_start;
        ci_start = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(m_start));
        ci_count = static_cast<int32_t>(__builtin_amdgcn_readfirstlane((rem < static_cast<uint32_t>(BM)) ? rem : static_cast<uint32_t>(BM)));
    }

    const int n_rt = static_cast<int>(__builtin_amdgcn_readfirstlane(desc->r_total / HIX2_HI2V6_TILE_H));
    const int n_kt = static_cast<int>(__builtin_amdgcn_readfirstlane(desc->k_cols / HIX2_HI2V6_TILE_W));
    const int k = static_cast<int>(__builtin_amdgcn_readfirstlane(desc->k_cols));
    const int rt_base = static_cast<int>(__builtin_amdgcn_readfirstlane(static_cast<int>(by) * kBN_RT));
    if (rt_base >= n_rt) return;

#if defined(HIX2_RDNA3)
    __shared__ alignas(16) uint32_t lds_a[2][BM][kLdsAStride];
    __shared__ alignas(16) uint32_t lds_w[2][kBN_RT * 16][kLdsWStride];
#else
    __shared__ alignas(16) uint32_t lds_a[BM][kLdsAStride];
    __shared__ alignas(16) uint32_t lds_w[32][72];
    (void)kLdsWStride;
#endif
    __shared__ int32_t sh_id[BM];
    __shared__ int32_t sh_xrow[BM];
    __shared__ float sh_xsc[BM];

    const int tid = static_cast<int>(threadIdx.x);
    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    if (tid < BM) {
        int32_t pid = -1;
        if (tid < ci_count) {
            pid = is_routed ? reinterpret_cast<G_CPTR(int32_t)>(args.sorted_ids_va)[ci_start + tid] : (ci_start + tid);
        }
        const bool ok = (pid >= 0 && static_cast<uint32_t>(pid) < args.pairs);
        const int32_t xrow = ok
            ? static_cast<int32_t>((args.x_src_div > 1u) ? (static_cast<uint32_t>(pid) / args.x_src_div) : static_cast<uint32_t>(pid))
            : -1;
        sh_id[tid] = ok ? pid : -1;
        sh_xrow[tid] = xrow;
        if constexpr (!SPLIT_K) {
            sh_xsc[tid] = ok ? x_sc[xrow] : 0.0f;
        }
    }
    __syncthreads();

#if defined(HIX2_RDNA3)
    if (desc->blk_scale_va != 0ull) {
        v6_gemm_a8_loop_rdna3<BM, true, SPLIT_K>(args, desc, is_routed, ci_count, rt_base, n_rt, n_kt, k, lds_a, lds_w, sh_id, sh_xrow, sh_xsc);
    } else {
        v6_gemm_a8_loop_rdna3<BM, false, SPLIT_K>(args, desc, is_routed, ci_count, rt_base, n_rt, n_kt, k, lds_a, lds_w, sh_id, sh_xrow, sh_xsc);
    }
#else
    if (desc->blk_scale_va != 0ull) {
        v6_gemm_a8_loop<BM, true, SPLIT_K>(args, desc, is_routed, ci_count, rt_base, n_rt, n_kt, k, lds_a, lds_w, sh_id, sh_xrow, sh_xsc);
        return;
    }
    v6_gemm_a8_loop<BM, false, SPLIT_K>(args, desc, is_routed, ci_count, rt_base, n_rt, n_kt, k, lds_a, lds_w, sh_id, sh_xrow, sh_xsc);
#endif
}

__device__ __forceinline__ void v6_lds_barrier() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

// 64x128x128 (BM=64, BN=128, BK=128) prefill & routed-MoE GEMM for Wave32 (256 threads / 8 waves).
// Transposed grid: blockIdx.x = nb (ceil(N/128)), blockIdx.y = mb (M-tile or cta_info index).
// Keeps only out[4][8] (32 VGPRs) live across chunks and scopes acc[4][8] (32 VGPRs) inside the
// compute phase so gfx1030 stays <=128 VGPRs (8 waves/SIMD, 0 spills, 0 scratch).
template <bool IS_PLAIN8_SOA>
__device__ __forceinline__ void v6_gemm_a8_bm64_bn128_impl(Hix2V5GemmA8Args args) {
    const bool is_routed = (args.cta_info_va != 0ull);
    uint32_t nb = static_cast<uint32_t>(blockIdx.x);
    uint32_t mb = static_cast<uint32_t>(blockIdx.y);
    int32_t ci_start = 0;
    int32_t ci_count = 0;
    G_CPTR(Hix2Hi2V6Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(args.descs_va);
    const uint32_t gy = is_routed
        ? hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(args.num_ctas_va))
        : static_cast<uint32_t>(gridDim.y);
    if (mb >= gy) return;
    {
        constexpr uint32_t kRastM = 8u;
        const uint32_t gx = static_cast<uint32_t>(gridDim.x);
        if (gx > 1u && gy > 1u) {
            const uint32_t lin = mb * gx + nb;
            const uint32_t per_grp = kRastM * gx;
            const uint32_t grp = lin / per_grp;
            const uint32_t in_grp = lin - grp * per_grp;
            const uint32_t m_grp = grp * kRastM;
            const uint32_t m_rem = gy - m_grp;
            const uint32_t m_width = (m_rem < kRastM) ? m_rem : kRastM;
            const uint32_t n_idx = in_grp / m_width;
            const uint32_t m_off = in_grp - n_idx * m_width;
            mb = m_grp + m_off;
            nb = (grp & 1u) ? (gx - 1u - n_idx) : n_idx;
        }
    }
    if (is_routed) {
        const Hix2MoeCtaInfo ci = reinterpret_cast<G_CPTR(Hix2MoeCtaInfo)>(args.cta_info_va)[mb];
        if (ci.count <= 0 || ci.eid < 0) return;
        ci_start = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(ci.start));
        ci_count = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(ci.count));
        const uint32_t eid_u = hix2_readfirst_u32(static_cast<uint32_t>(ci.eid));
        desc = &desc[eid_u % args.expert_mod];
    } else {
        const uint32_t m_start = mb * 64u;
        if (m_start >= args.pairs) return;
        const uint32_t rem = args.pairs - m_start;
        ci_start = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(m_start));
        ci_count = static_cast<int32_t>(__builtin_amdgcn_readfirstlane((rem < 64u) ? rem : 64u));
    }

    const int n_rt = static_cast<int>(__builtin_amdgcn_readfirstlane(desc->r_total / HIX2_HI2V6_TILE_H));
    const int n_kt = static_cast<int>(__builtin_amdgcn_readfirstlane(desc->k_cols / HIX2_HI2V6_TILE_W));
    const int k = static_cast<int>(__builtin_amdgcn_readfirstlane(desc->k_cols));
    const int rt_base = static_cast<int>(__builtin_amdgcn_readfirstlane(nb * 8u));
    if (rt_base >= n_rt) return;

    __shared__ alignas(16) uint32_t s_a[32][64];
    __shared__ alignas(16) uint32_t lds_w[32][136];
    __shared__ alignas(16) float sh_bs[128];
    __shared__ int32_t sh_id[64];
    __shared__ int32_t sh_xrow[64];
    __shared__ float sh_xsc[64];
    __shared__ uint32_t sh_ntoff[96];
    __shared__ uint32_t sh_all_fast;
    __shared__ uint32_t sh_all_alt55;
    __shared__ uint32_t sh_all_a;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = static_cast<int>(__builtin_amdgcn_readfirstlane(tid >> 5));
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const int total_rows = static_cast<int>(__builtin_amdgcn_readfirstlane(desc->r_total));
    if constexpr (IS_PLAIN8_SOA) {
        if ((desc->flags & HIX2_HI2V6_FLAG_SOA) == 0u || desc->uniform_cid != 23) return;
    } else {
        if ((desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u) return;
    }
    const bool has_cb3 = ((desc->flags & HIX2_HI2V6_FLAG_HAS_CB3) != 0u);
    const bool has_blk_scale = (__builtin_amdgcn_readfirstlane((desc->blk_scale_va != 0ull && desc->blk_k >= HIX2_HI2V6_TILE_W) ? 1u : 0u) != 0u);
    const int tiles_per_blk = has_blk_scale ? static_cast<int>(__builtin_amdgcn_readfirstlane(desc->blk_k / HIX2_HI2V6_TILE_W)) : 0;
    const int n_blk_k = (has_blk_scale && tiles_per_blk > 0) ? ((n_kt + tiles_per_blk - 1) / tiles_per_blk) : 0;

    G_CPTR(uint32_t) __restrict__ codes = reinterpret_cast<G_CPTR(uint32_t) __restrict__>(desc->codes_va);
    G_CPTR(uint32_t) __restrict__ tile_off = IS_PLAIN8_SOA ? nullptr : reinterpret_cast<G_CPTR(uint32_t) __restrict__>(desc->tile_off_va);
    G_CPTR(uint8_t) __restrict__ tile_cid = IS_PLAIN8_SOA ? nullptr : reinterpret_cast<G_CPTR(uint8_t) __restrict__>(desc->tile_cid_va);

    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    if (tid == 0) {
        sh_all_fast = 1u;
        sh_all_alt55 = 1u;
    }
    if (tid < 64) {
        int32_t pid = -1;
        if (tid < ci_count) {
            pid = is_routed
                ? reinterpret_cast<G_CPTR(int32_t)>(args.sorted_ids_va)[ci_start + tid]
                : (ci_start + tid);
        }
        const bool ok = (pid >= 0 && static_cast<uint32_t>(pid) < args.pairs);
        const int32_t xrow = ok
            ? static_cast<int32_t>((args.x_src_div > 1u) ? (static_cast<uint32_t>(pid) / args.x_src_div) : static_cast<uint32_t>(pid))
            : -1;
        sh_id[tid] = ok ? pid : -1;
        sh_xrow[tid] = xrow;
        sh_xsc[tid] = ok ? x_sc[xrow] : 0.0f;
    }
    v6_lds_barrier();

    // 8x1 wave tiling for both plain8 and non_soa: wave*8+0..7 M-rows x all 128 N-cols.
    const int m_wave = wave;
    const int n_half = 0;
    const bool w_act_a = (hix2_readfirst_u32(static_cast<uint32_t>((wave * 8) < ci_count ? 1u : 0u)) != 0u);
    const bool w_act = w_act_a;
    const int rt_w = static_cast<int>(hix2_readfirst_u32(static_cast<uint32_t>(rt_base + wave)));
    const bool w_live = (hix2_readfirst_u32(static_cast<uint32_t>(rt_w < n_rt ? 1u : 0u)) != 0u);
    const bool cta_all_w = (rt_base + 7 < n_rt);

    const int32_t safe_xrow = static_cast<int32_t>(hix2_readfirst_u32(static_cast<uint32_t>(sh_xrow[0])));
    const int32_t atk_raw = sh_xrow[static_cast<uint32_t>(wave * 8) + (lane >> 2)];
    const int32_t atk = (atk_raw >= 0) ? atk_raw : safe_xrow;
    G_CPTR(int8_t) __restrict__ a_row_ptr = (atk >= 0)
        ? (reinterpret_cast<G_CPTR(int8_t) __restrict__>(args.x_i8_va) + static_cast<int64_t>(atk) * k)
        : nullptr;
    if (tid == 0) sh_all_a = (safe_xrow >= 0) ? 1u : 0u;
    if constexpr (IS_PLAIN8_SOA) v6_lds_barrier();

    union {
        int32_t i[8][4];
        float f[8][4];
    } out;
    #pragma unroll
    for (int mi = 0; mi < 8; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) out.i[mi][ni] = 0;
    }

    auto load_a_regs_8_fast = [&](int kt_base, uint4& av0, uint4& av1) __attribute__((always_inline)) {
        uint32_t ln = lane;
        asm volatile("" : "+v"(ln));
        const int kt_a0 = kt_base + static_cast<int>(ln & 3u);
        av0 = *reinterpret_cast<G_CPTR(uint4) __restrict__>(a_row_ptr + static_cast<int64_t>(kt_a0) * 16);
        av1 = *reinterpret_cast<G_CPTR(uint4) __restrict__>(a_row_ptr + static_cast<int64_t>(kt_a0 + 4) * 16);
    };
    auto store_a_regs_8_fast = [&](uint4 av0, uint4 av1) __attribute__((always_inline)) {
        uint32_t ln = lane;
        asm volatile("" : "+v"(ln));
        const uint32_t aseg = ln & 3u;
        const uint32_t ax = (static_cast<uint32_t>(wave * 8) + (ln >> 2)) ^ ((aseg & 2u) << 2);
        const uint32_t ak0 = aseg * 4u;
        const uint32_t ak1 = (aseg + 4u) * 4u;
        s_a[ak0 + 0u][ax] = av0.x;
        s_a[ak0 + 1u][ax] = av0.y;
        s_a[ak0 + 2u][ax] = av0.z;
        s_a[ak0 + 3u][ax] = av0.w;
        s_a[ak1 + 0u][ax] = av1.x;
        s_a[ak1 + 1u][ax] = av1.y;
        s_a[ak1 + 2u][ax] = av1.z;
        s_a[ak1 + 3u][ax] = av1.w;
    };

    auto load_a_regs_8 = [&](int kt_base, int n_tiles_load, uint4& av0, uint4& av1) __attribute__((always_inline)) {
        if (a_row_ptr != nullptr) {
            uint32_t ln = lane;
            asm volatile("" : "+v"(ln));
            const int kt_a0 = kt_base + static_cast<int>(ln & 3u);
            if (n_tiles_load == 8) {
                av0 = *reinterpret_cast<G_CPTR(uint4)>(a_row_ptr + static_cast<int64_t>(kt_a0) * 16);
                av1 = *reinterpret_cast<G_CPTR(uint4)>(a_row_ptr + static_cast<int64_t>(kt_a0 + 4) * 16);
            } else {
                if (kt_a0 < n_kt) {
                    av0 = *reinterpret_cast<G_CPTR(uint4)>(a_row_ptr + static_cast<int64_t>(kt_a0) * 16);
                } else {
                    av0 = make_uint4(0u, 0u, 0u, 0u);
                }
                if (kt_a0 + 4 < n_kt) {
                    av1 = *reinterpret_cast<G_CPTR(uint4)>(a_row_ptr + static_cast<int64_t>(kt_a0 + 4) * 16);
                } else {
                    av1 = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            av0 = make_uint4(0u, 0u, 0u, 0u);
            av1 = make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto store_a_regs_8 = [&](uint4 av0, uint4 av1) __attribute__((always_inline)) {
        if (w_act_a) {
            uint32_t ln = lane;
            asm volatile("" : "+v"(ln));
            const uint32_t aseg = ln & 3u;
            const uint32_t ax = (static_cast<uint32_t>(wave * 8) + (ln >> 2)) ^ ((aseg & 2u) << 2);
            const uint32_t ak0 = aseg * 4u;
            const uint32_t ak1 = (aseg + 4u) * 4u;
            s_a[ak0 + 0u][ax] = av0.x;
            s_a[ak0 + 1u][ax] = av0.y;
            s_a[ak0 + 2u][ax] = av0.z;
            s_a[ak0 + 3u][ax] = av0.w;
            s_a[ak1 + 0u][ax] = av1.x;
            s_a[ak1 + 1u][ax] = av1.y;
            s_a[ak1 + 2u][ax] = av1.z;
            s_a[ak1 + 3u][ax] = av1.w;
        }
    };

    auto zero_lds_w_tail_8 = [&](int n_tiles_load) __attribute__((always_inline)) {
        const int row = wave * 16 + static_cast<int>(lane >> 1);
        const int kw_off = static_cast<int>((lane & 1u) * 2u);
        const int k_words_zero = n_tiles_load * 4;
        for (int kw = kw_off; kw < k_words_zero; kw += 4) {
            lds_w[kw + 0][row] = 0u;
            lds_w[kw + 1][row] = 0u;
        }
    };

    auto sdot4_4x4 = [&](int32_t (&acc)[8][4], int row_off, uint4 bv, uint4 a_vec) __attribute__((always_inline)) {
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const uint32_t av_m = (mi == 0) ? a_vec.x : ((mi == 1) ? a_vec.y : ((mi == 2) ? a_vec.z : a_vec.w));
            acc[row_off + mi][0] = hix2_v6_sdot4(bv.x, av_m, acc[row_off + mi][0]);
            acc[row_off + mi][1] = hix2_v6_sdot4(bv.y, av_m, acc[row_off + mi][1]);
            acc[row_off + mi][2] = hix2_v6_sdot4(bv.z, av_m, acc[row_off + mi][2]);
            acc[row_off + mi][3] = hix2_v6_sdot4(bv.w, av_m, acc[row_off + mi][3]);
        }
    };
    auto sdot4_4x4_zero = [&](int32_t (&acc)[8][4], int row_off, uint4 bv, uint4 a_vec) __attribute__((always_inline)) {
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const uint32_t av_m = (mi == 0) ? a_vec.x : ((mi == 1) ? a_vec.y : ((mi == 2) ? a_vec.z : a_vec.w));
            acc[row_off + mi][0] = hix2_v6_sdot4(bv.x, av_m, 0);
            acc[row_off + mi][1] = hix2_v6_sdot4(bv.y, av_m, 0);
            acc[row_off + mi][2] = hix2_v6_sdot4(bv.z, av_m, 0);
            acc[row_off + mi][3] = hix2_v6_sdot4(bv.w, av_m, 0);
        }
    };

    struct V6TrueTag { enum : bool { value = true }; };
    struct V6FalseTag { enum : bool { value = false }; };

    auto run_sdot_chunk_32_tagged = [&](int32_t (&acc)[8][4], auto zero_tag) __attribute__((always_inline)) {
        constexpr bool kZeroInit = decltype(zero_tag)::value;
        uint32_t ln = lane;
        asm volatile("" : "+v"(ln));
        const uint32_t m_base0 = static_cast<uint32_t>(wave) * 8u;
        const uint32_t c0 = ln * 4u;
        auto col1 = [&](uint32_t sa0) __attribute__((always_inline)) -> uint32_t {
            return sa0 + 4u;
        };
        uint4 av0_0 = *reinterpret_cast<const uint4*>(&s_a[0][m_base0]);
        uint4 av1_0 = *reinterpret_cast<const uint4*>(&s_a[0][col1(m_base0)]);
        uint4 b0_0 = *reinterpret_cast<const uint4*>(&lds_w[0][c0]);
        __builtin_amdgcn_sched_barrier(0);
        uint4 av0_1 = *reinterpret_cast<const uint4*>(&s_a[1][m_base0]);
        uint4 av1_1 = *reinterpret_cast<const uint4*>(&s_a[1][col1(m_base0)]);
        uint4 b0_1 = *reinterpret_cast<const uint4*>(&lds_w[1][c0]);
        __builtin_amdgcn_sched_barrier(0);
        if constexpr (kZeroInit) {
            sdot4_4x4_zero(acc, 0, b0_0, av0_0);
            sdot4_4x4_zero(acc, 4, b0_0, av1_0);
        } else {
            sdot4_4x4(acc, 0, b0_0, av0_0);
            sdot4_4x4(acc, 4, b0_0, av1_0);
        }
        __builtin_amdgcn_sched_barrier(0);
        #pragma nounroll
        for (int kp = 2; kp < 32; kp += 2) {
            const uint32_t k0 = static_cast<uint32_t>(kp);
            const uint32_t k1 = k0 + 1u;
            const uint32_t sa0 = m_base0 ^ (k0 & 8u);
            av0_0 = *reinterpret_cast<const uint4*>(&s_a[k0][sa0]);
            av1_0 = *reinterpret_cast<const uint4*>(&s_a[k0][col1(sa0)]);
            b0_0 = *reinterpret_cast<const uint4*>(&lds_w[k0][c0]);
            __builtin_amdgcn_sched_barrier(0);
            sdot4_4x4(acc, 0, b0_1, av0_1);
            sdot4_4x4(acc, 4, b0_1, av1_1);
            __builtin_amdgcn_sched_barrier(0);
            av0_1 = *reinterpret_cast<const uint4*>(&s_a[k1][sa0]);
            av1_1 = *reinterpret_cast<const uint4*>(&s_a[k1][col1(sa0)]);
            b0_1 = *reinterpret_cast<const uint4*>(&lds_w[k1][c0]);
            __builtin_amdgcn_sched_barrier(0);
            sdot4_4x4(acc, 0, b0_0, av0_0);
            sdot4_4x4(acc, 4, b0_0, av1_0);
            __builtin_amdgcn_sched_barrier(0);
        }
        sdot4_4x4(acc, 0, b0_1, av0_1);
        sdot4_4x4(acc, 4, b0_1, av1_1);
    };

    auto store_a_hybrid_fast = [&](uint4 av0, uint4 av1) __attribute__((always_inline)) {
        uint32_t ln = lane;
        asm volatile("" : "+v"(ln));
        if (ln < 16u) {
            const uint32_t row_k = (static_cast<uint32_t>(wave) << 2) | (ln >> 2);
            const uint32_t col0 = (ln & 3u) << 3;
            *reinterpret_cast<uint4*>(&s_a[row_k][col0]) = av0;
            *reinterpret_cast<uint4*>(&s_a[row_k][col0 + 32u]) = av1;
        } else {
            const uint32_t aseg = ln & 3u;
            const uint32_t ax = (static_cast<uint32_t>(wave * 8) + (ln >> 2)) ^ ((aseg & 2u) << 2);
            const uint32_t ak0 = aseg * 4u;
            const uint32_t ak1 = (aseg + 4u) * 4u;
            s_a[ak0 + 0u][ax] = av0.x;
            s_a[ak0 + 1u][ax] = av0.y;
            s_a[ak0 + 2u][ax] = av0.z;
            s_a[ak0 + 3u][ax] = av0.w;
            s_a[ak1 + 0u][ax] = av1.x;
            s_a[ak1 + 1u][ax] = av1.y;
            s_a[ak1 + 2u][ax] = av1.z;
            s_a[ak1 + 3u][ax] = av1.w;
        }
    };

    auto run_sdot_chunk_32_hybrid = [&](int32_t (&acc)[8][4], uint4 av0, uint4 av1, uint32_t c0, auto zero_tag, bool zero_rt = true) __attribute__((always_inline)) {
        constexpr bool kZeroInit = decltype(zero_tag)::value;
        const uint32_t m_hi = static_cast<uint32_t>(wave) * 8u + 4u;
        auto step_kp = [&](uint32_t vword, uint32_t aseg_u, uint32_t kw, auto ztag) __attribute__((always_inline)) {
            const uint32_t sa_hi = m_hi ^ (kw & 8u);
            const uint4 bv = *reinterpret_cast<const uint4*>(&lds_w[kw][c0]);
            const uint4 av_hi = *reinterpret_cast<const uint4*>(&s_a[kw][sa_hi]);
            uint32_t a_lo[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                a_lo[r] = hix2_readfirst_u32(static_cast<uint32_t>(__builtin_amdgcn_readlane(
                    static_cast<int>(vword), static_cast<int>((static_cast<uint32_t>(r) << 2) | aseg_u))));
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if constexpr (decltype(ztag)::value) {
                    acc[r][0] = hix2_v6_sdot4(a_lo[r], bv.x, 0);
                    acc[r][1] = hix2_v6_sdot4(a_lo[r], bv.y, 0);
                    acc[r][2] = hix2_v6_sdot4(a_lo[r], bv.z, 0);
                    acc[r][3] = hix2_v6_sdot4(a_lo[r], bv.w, 0);
                } else {
                    acc[r][0] = hix2_v6_sdot4(a_lo[r], bv.x, acc[r][0]);
                    acc[r][1] = hix2_v6_sdot4(a_lo[r], bv.y, acc[r][1]);
                    acc[r][2] = hix2_v6_sdot4(a_lo[r], bv.z, acc[r][2]);
                    acc[r][3] = hix2_v6_sdot4(a_lo[r], bv.w, acc[r][3]);
                }
            }
            if constexpr (decltype(ztag)::value) {
                sdot4_4x4_zero(acc, 4, bv, av_hi);
            } else {
                sdot4_4x4(acc, 4, bv, av_hi);
            }
        };
        auto run_half = [&](uint4 av, uint32_t kw_base, auto first_half_tag) __attribute__((always_inline)) {
            constexpr bool kFirstHalf = decltype(first_half_tag)::value;
            #pragma unroll
            for (int aseg = 0; aseg < 4; ++aseg) {
                const uint32_t aseg_u = static_cast<uint32_t>(aseg);
                const uint32_t kw = kw_base + aseg_u * 4u;
                if constexpr (kZeroInit && kFirstHalf) {
                    if (aseg == 0) {
                        if (zero_rt) step_kp(av.x, aseg_u, kw + 0u, V6TrueTag{});
                        else step_kp(av.x, aseg_u, kw + 0u, V6FalseTag{});
                    } else {
                        step_kp(av.x, aseg_u, kw + 0u, V6FalseTag{});
                    }
                } else {
                    step_kp(av.x, aseg_u, kw + 0u, V6FalseTag{});
                }
                step_kp(av.y, aseg_u, kw + 1u, V6FalseTag{});
                step_kp(av.z, aseg_u, kw + 2u, V6FalseTag{});
                step_kp(av.w, aseg_u, kw + 3u, V6FalseTag{});
            }
        };
        run_half(av0, 0u, V6TrueTag{});
        run_half(av1, 16u, V6FalseTag{});
    };

    auto run_sdot_chunk_32_hybrid_stash = [&](int32_t (&acc)[8][4], uint32_t c0, auto zero_tag, bool zero_rt = true) __attribute__((always_inline)) {
        constexpr bool kZeroInit = decltype(zero_tag)::value;
        uint32_t ln = lane;
        asm volatile("" : "+v"(ln));
        const uint32_t row_k = (static_cast<uint32_t>(wave) << 2) | ((ln & 15u) >> 2);
        const uint32_t col0 = (ln & 3u) << 3;
        const uint32_t m_hi = static_cast<uint32_t>(wave) * 8u + 4u;
        auto step_kp = [&](uint32_t vword, uint32_t aseg_u, uint32_t kw, auto ztag) __attribute__((always_inline)) {
            const uint32_t sa_hi = m_hi ^ (kw & 8u);
            const uint4 bv = *reinterpret_cast<const uint4*>(&lds_w[kw][c0]);
            const uint4 av_hi = *reinterpret_cast<const uint4*>(&s_a[kw][sa_hi]);
            uint32_t a_lo[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                a_lo[r] = hix2_readfirst_u32(static_cast<uint32_t>(__builtin_amdgcn_readlane(
                    static_cast<int>(vword), static_cast<int>((static_cast<uint32_t>(r) << 2) | aseg_u))));
            }
            if constexpr (decltype(ztag)::value) {
                sdot4_4x4_zero(acc, 4, bv, av_hi);
            } else {
                sdot4_4x4(acc, 4, bv, av_hi);
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if constexpr (decltype(ztag)::value) {
                    acc[r][0] = hix2_v6_sdot4(a_lo[r], bv.x, 0);
                    acc[r][1] = hix2_v6_sdot4(a_lo[r], bv.y, 0);
                    acc[r][2] = hix2_v6_sdot4(a_lo[r], bv.z, 0);
                    acc[r][3] = hix2_v6_sdot4(a_lo[r], bv.w, 0);
                } else {
                    acc[r][0] = hix2_v6_sdot4(a_lo[r], bv.x, acc[r][0]);
                    acc[r][1] = hix2_v6_sdot4(a_lo[r], bv.y, acc[r][1]);
                    acc[r][2] = hix2_v6_sdot4(a_lo[r], bv.z, acc[r][2]);
                    acc[r][3] = hix2_v6_sdot4(a_lo[r], bv.w, acc[r][3]);
                }
            }
        };
        auto run_half_col = [&](uint32_t col_off, uint32_t kw_base, auto first_half_tag) __attribute__((always_inline)) {
            constexpr bool kFirstHalf = decltype(first_half_tag)::value;
            const uint4 av = *reinterpret_cast<const uint4*>(&s_a[row_k][col0 + col_off]);
            #pragma unroll
            for (int aseg = 0; aseg < 4; ++aseg) {
                const uint32_t aseg_u = static_cast<uint32_t>(aseg);
                const uint32_t kw = kw_base + aseg_u * 4u;
                if constexpr (kZeroInit && kFirstHalf) {
                    if (aseg == 0) {
                        if (zero_rt) step_kp(av.x, aseg_u, kw + 0u, V6TrueTag{});
                        else step_kp(av.x, aseg_u, kw + 0u, V6FalseTag{});
                    } else {
                        step_kp(av.x, aseg_u, kw + 0u, V6FalseTag{});
                    }
                } else {
                    step_kp(av.x, aseg_u, kw + 0u, V6FalseTag{});
                }
                step_kp(av.y, aseg_u, kw + 1u, V6FalseTag{});
                step_kp(av.z, aseg_u, kw + 2u, V6FalseTag{});
                step_kp(av.w, aseg_u, kw + 3u, V6FalseTag{});
            }
        };
        run_half_col(0u, 0u, V6TrueTag{});
        run_half_col(32u, 16u, V6FalseTag{});
    };

    auto run_sdot_chunk_8_tail = [&](int k_words, int32_t (&acc)[8][4]) __attribute__((always_inline)) {
        if (k_words <= 0) return;
        uint32_t ln = lane;
        asm volatile("" : "+v"(ln));
        const uint32_t m_base0 = static_cast<uint32_t>(wave) * 8u;
        const uint32_t c0 = ln * 4u;
        #pragma nounroll
        for (int kp = 0; kp < k_words; ++kp) {
            const uint32_t kp_u = static_cast<uint32_t>(kp);
            const uint32_t sa0 = m_base0 ^ (kp_u & 8u);
            const uint32_t sa1 = sa0 + 4u;
            const uint4 av0 = *reinterpret_cast<const uint4*>(&s_a[kp_u][sa0]);
            const uint4 av1 = *reinterpret_cast<const uint4*>(&s_a[kp_u][sa1]);
            const uint4 b0 = *reinterpret_cast<const uint4*>(&lds_w[kp_u][c0]);
            sdot4_4x4(acc, 0, b0, av0);
            sdot4_4x4(acc, 4, b0, av1);
        }
    };

    G_CPTR(uint16_t) __restrict__ blk_scale = has_blk_scale ? reinterpret_cast<G_CPTR(uint16_t) __restrict__>(desc->blk_scale_va) : nullptr;
    const size_t n_bk = static_cast<size_t>(n_blk_k);
    const bool bs_full_tile = (hix2_readfirst_u32(static_cast<uint32_t>(
        (rt_base * 16 + 128 <= total_rows) ? 1u : 0u)) != 0u);
    auto apply_blk_scale_tagged = [&](int kt_base, int32_t (&acc)[8][4], auto full_bs_tag) __attribute__((always_inline)) {
        constexpr bool kFullBs = decltype(full_bs_tag)::value;
        uint32_t ln_bs_pre = lane;
        asm volatile("" : "+v"(ln_bs_pre));
        const uint32_t bs_col_off = ln_bs_pre * 4u;
        const int bs_row_my = rt_base * 16 + static_cast<int>(bs_col_off);
        const int blk_idx = (tiles_per_blk == 8) ? (kt_base >> 3) : hix2_v6_div_blk(kt_base, tiles_per_blk);
        G_CPTR(uint16_t) __restrict__ bs_p = blk_scale + static_cast<size_t>(bs_row_my) * n_bk + blk_idx;
        uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
        if constexpr (kFullBs) {
            k0 = static_cast<uint32_t>(bs_p[0]);
            k1 = static_cast<uint32_t>(bs_p[n_bk]);
            k2 = static_cast<uint32_t>(bs_p[2ull * n_bk]);
            k3 = static_cast<uint32_t>(bs_p[3ull * n_bk]);
        } else {
            k0 = (bs_row_my + 0 < total_rows) ? static_cast<uint32_t>(bs_p[0]) : 0u;
            k1 = (bs_row_my + 1 < total_rows) ? static_cast<uint32_t>(bs_p[n_bk]) : 0u;
            k2 = (bs_row_my + 2 < total_rows) ? static_cast<uint32_t>(bs_p[2ull * n_bk]) : 0u;
            k3 = (bs_row_my + 3 < total_rows) ? static_cast<uint32_t>(bs_p[3ull * n_bk]) : 0u;
        }
        const float f0 = hix2_h_bits2f(static_cast<uint16_t>(k0));
        const float f1 = hix2_h_bits2f(static_cast<uint16_t>(k1));
        const float f2 = hix2_h_bits2f(static_cast<uint16_t>(k2));
        const float f3 = hix2_h_bits2f(static_cast<uint16_t>(k3));
        #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            out.f[mi][0] += static_cast<float>(acc[mi][0]) * f0;
            out.f[mi][1] += static_cast<float>(acc[mi][1]) * f1;
            out.f[mi][2] += static_cast<float>(acc[mi][2]) * f2;
            out.f[mi][3] += static_cast<float>(acc[mi][3]) * f3;
        }
    };

    auto apply_blk_scale_lds = [&](int32_t (&acc)[8][4]) __attribute__((always_inline)) {
        uint32_t ln_bs = lane;
        asm volatile("" : "+v"(ln_bs));
        const uint32_t c0_bs = ln_bs * 4u;
        const float4 fa = *reinterpret_cast<const float4*>(&sh_bs[c0_bs]);
        #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            out.f[mi][0] += static_cast<float>(acc[mi][0]) * fa.x;
            out.f[mi][1] += static_cast<float>(acc[mi][1]) * fa.y;
            out.f[mi][2] += static_cast<float>(acc[mi][2]) * fa.z;
            out.f[mi][3] += static_cast<float>(acc[mi][3]) * fa.w;
        }
    };

    auto exec_step = [&](int kt_base, int n_tiles_cur, auto blk_tag) __attribute__((always_inline)) {
        if (!w_act) return;
        if constexpr (decltype(blk_tag)::value) {
            int32_t acc_blk[8][4];
            if (n_tiles_cur == 8) {
                run_sdot_chunk_32_tagged(acc_blk, V6TrueTag{});
            } else {
                #pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) acc_blk[mi][ni] = 0;
                }
                run_sdot_chunk_8_tail(n_tiles_cur * 4, acc_blk);
            }
            if (bs_full_tile) {
                apply_blk_scale_tagged(kt_base, acc_blk, V6TrueTag{});
            } else {
                apply_blk_scale_tagged(kt_base, acc_blk, V6FalseTag{});
            }
        } else {
            if (n_tiles_cur == 8) {
                run_sdot_chunk_32_tagged(out.i, V6FalseTag{});
            } else {
                run_sdot_chunk_8_tail(n_tiles_cur * 4, out.i);
            }
        }
    };
    auto exec_step_full8 = [&](auto blk_tag) __attribute__((always_inline)) {
        if (!w_act) return;
        if constexpr (decltype(blk_tag)::value) {
            int32_t acc_blk[8][4];
            run_sdot_chunk_32_tagged(acc_blk, V6TrueTag{});
            apply_blk_scale_lds(acc_blk);
        } else {
            run_sdot_chunk_32_tagged(out.i, V6FalseTag{});
        }
    };

    const size_t bs_tid_stride = has_blk_scale ? (static_cast<size_t>(rt_base * 16 + tid) * n_bk) : 0ull;

    if constexpr (IS_PLAIN8_SOA) {
        const bool vec4_ok = (hix2_readfirst_u32(
            (((reinterpret_cast<uintptr_t>(codes) & 15ull) == 0ull) && ((n_kt & 3) == 0)) ? 1u : 0u) != 0u);
        G_CPTR(uint32_t) rt_code_base = codes + static_cast<size_t>(rt_w) * 64ull * static_cast<size_t>(n_kt);
        const uint32_t n_kt_u = static_cast<uint32_t>(n_kt);

        auto load_plain8_regs_8 = [&](int kt_base, int n_tiles_load, v4u32& v00, v4u32& v01, v4u32& v10, v4u32& v11) __attribute__((always_inline)) {
            if (w_live) {
                uint32_t ln = lane;
                asm volatile("" : "+v"(ln));
                const uint32_t iter_stride = 32u * n_kt_u;
                G_CPTR(uint32_t) base_p = rt_code_base + ln * n_kt_u + static_cast<uint32_t>(kt_base);
                auto load_part = [&](G_CPTR(uint32_t) ptr, int off) __attribute__((always_inline)) -> v4u32 {
                    return v4u32{
                        (off + 0 < n_tiles_load) ? ptr[off + 0] : 0u,
                        (off + 1 < n_tiles_load) ? ptr[off + 1] : 0u,
                        (off + 2 < n_tiles_load) ? ptr[off + 2] : 0u,
                        (off + 3 < n_tiles_load) ? ptr[off + 3] : 0u};
                };
                v00 = load_part(base_p, 0);
                v01 = load_part(base_p, 4);
                v10 = load_part(base_p + iter_stride, 0);
                v11 = load_part(base_p + iter_stride, 4);
            }
        };
        auto load_plain8_regs_8_vec4 = [&](int kt_base, v4u32& v00, v4u32& v01, v4u32& v10, v4u32& v11) __attribute__((always_inline)) {
            if (w_live) {
                uint32_t ln = lane;
                asm volatile("" : "+v"(ln));
                const uint32_t iter_stride = 32u * n_kt_u;
                G_CPTR(uint32_t) base_p = rt_code_base + ln * n_kt_u + static_cast<uint32_t>(kt_base);
                v00 = *reinterpret_cast<G_CPTR(v4u32)>(base_p);
                v01 = *reinterpret_cast<G_CPTR(v4u32)>(base_p + 4);
                v10 = *reinterpret_cast<G_CPTR(v4u32)>(base_p + iter_stride);
                v11 = *reinterpret_cast<G_CPTR(v4u32)>(base_p + iter_stride + 4);
            }
        };
        auto load_plain8_regs_8_vec4_fast = [&](int kt_base, v4u32& v00, v4u32& v01, v4u32& v10, v4u32& v11) __attribute__((always_inline)) {
            uint32_t ln = lane;
            asm volatile("" : "+v"(ln));
            const uint32_t iter_stride = 32u * n_kt_u;
            G_CPTR(uint32_t) __restrict__ base_p = rt_code_base + ln * n_kt_u + static_cast<uint32_t>(kt_base);
            v00 = *reinterpret_cast<G_CPTR(v4u32) __restrict__>(base_p);
            v01 = *reinterpret_cast<G_CPTR(v4u32) __restrict__>(base_p + 4);
            v10 = *reinterpret_cast<G_CPTR(v4u32) __restrict__>(base_p + iter_stride);
            v11 = *reinterpret_cast<G_CPTR(v4u32) __restrict__>(base_p + iter_stride + 4);
        };
        auto store_plain8_regs_8 = [&](int n_tiles_load, v4u32 v00, v4u32 v01, v4u32 v10, v4u32 v11) __attribute__((always_inline)) {
            if (w_live) {
                uint32_t ln = lane;
                asm volatile("" : "+v"(ln));
                const int row0 = wave * 16 + static_cast<int>(ln >> 2);
                const int row1 = row0 + 8;
                const int kw_in = static_cast<int>(ln & 3u);
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    lds_w[t * 4 + kw_in][row0] = v00[t];
                    lds_w[t * 4 + kw_in][row1] = v10[t];
                    lds_w[(t + 4) * 4 + kw_in][row0] = v01[t];
                    lds_w[(t + 4) * 4 + kw_in][row1] = v11[t];
                }
            } else {
                zero_lds_w_tail_8(n_tiles_load);
            }
        };

        auto store_plain8_regs_8_fast = [&](v4u32 v00, v4u32 v01, v4u32 v10, v4u32 v11) __attribute__((always_inline)) {
            uint32_t ln = lane;
            asm volatile("" : "+v"(ln));
            const int row0 = wave * 16 + static_cast<int>(ln >> 2);
            const int row1 = row0 + 8;
            const int kw_in = static_cast<int>(ln & 3u);
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                lds_w[t * 4 + kw_in][row0] = v00[t];
                lds_w[t * 4 + kw_in][row1] = v10[t];
                lds_w[(t + 4) * 4 + kw_in][row0] = v01[t];
                lds_w[(t + 4) * 4 + kw_in][row1] = v11[t];
            }
        };

        const bool cta_all_a = (hix2_readfirst_u32(sh_all_a) != 0u);
        if (n_kt > 0) {
            if (cta_all_a && cta_all_w && bs_full_tile && vec4_ok && (!has_blk_scale || tiles_per_blk >= 8)) {
                const int full_kt = (n_kt / 8) * 8;
                auto run_plain8_fast = [&](auto blk_tag) __attribute__((always_inline)) {
                    constexpr bool kHasBlk = decltype(blk_tag)::value;
                    if (full_kt > 0) {
                        uint32_t ln_c0 = lane;
                        asm volatile("" : "+v"(ln_c0));
                        const uint32_t c0_fast = ln_c0 * 4u;
                        uint4 p_av0, p_av1;
                        v4u32 p_v00, p_v01, p_v10, p_v11;
                        uint16_t p_bs = 0u;
                        if constexpr (kHasBlk) {
                            if (tid < 128) p_bs = blk_scale[bs_tid_stride];
                        }
                        load_a_regs_8(0, 8, p_av0, p_av1);
                        load_plain8_regs_8_vec4_fast(0, p_v00, p_v01, p_v10, p_v11);

                        #pragma nounroll
                        for (int kt_base = 0; kt_base < full_kt; kt_base += 8) {
                            if (kt_base > 0) v6_lds_barrier();
                            const uint4 cur_av0 = p_av0;
                            const uint4 cur_av1 = p_av1;
                            if (lane >= 16u) {
                                uint32_t ln = lane;
                                asm volatile("" : "+v"(ln));
                                const uint32_t aseg = ln & 3u;
                                const uint32_t ax = (static_cast<uint32_t>(wave * 8) + (ln >> 2)) ^ ((aseg & 2u) << 2);
                                const uint32_t ak0 = aseg * 4u;
                                const uint32_t ak1 = (aseg + 4u) * 4u;
                                s_a[ak0 + 0u][ax] = cur_av0.x;
                                s_a[ak0 + 1u][ax] = cur_av0.y;
                                s_a[ak0 + 2u][ax] = cur_av0.z;
                                s_a[ak0 + 3u][ax] = cur_av0.w;
                                s_a[ak1 + 0u][ax] = cur_av1.x;
                                s_a[ak1 + 1u][ax] = cur_av1.y;
                                s_a[ak1 + 2u][ax] = cur_av1.z;
                                s_a[ak1 + 3u][ax] = cur_av1.w;
                            }
                            store_plain8_regs_8_fast(p_v00, p_v01, p_v10, p_v11);
                            if constexpr (kHasBlk) {
                                if (tid < 128) sh_bs[tid] = hix2_h_bits2f(p_bs);
                            }
                            v6_lds_barrier();
                            const int next_kt = kt_base + 8;
                            if (next_kt < full_kt) {
                                load_a_regs_8(next_kt, 8, p_av0, p_av1);
                                load_plain8_regs_8_vec4_fast(next_kt, p_v00, p_v01, p_v10, p_v11);
                                if constexpr (kHasBlk) {
                                    if (tid < 128) {
                                        const int next_blk_idx = (tiles_per_blk == 8) ? (next_kt >> 3) : hix2_v6_div_blk(next_kt, tiles_per_blk);
                                        p_bs = blk_scale[bs_tid_stride + static_cast<size_t>(next_blk_idx)];
                                    }
                                }
                            }
                            if (w_act) {
                                if constexpr (kHasBlk) {
                                    int32_t acc_blk[8][4];
                                    run_sdot_chunk_32_hybrid(acc_blk, cur_av0, cur_av1, c0_fast, V6TrueTag{});
                                    apply_blk_scale_lds(acc_blk);
                                } else {
                                    run_sdot_chunk_32_hybrid(out.i, cur_av0, cur_av1, c0_fast, V6FalseTag{});
                                }
                            }
                        }
                    }
                    if (full_kt < n_kt) {
                        if (full_kt > 0) v6_lds_barrier();
                        const int rem_n = n_kt - full_kt;
                        uint4 t_av0 = make_uint4(0u, 0u, 0u, 0u), t_av1 = make_uint4(0u, 0u, 0u, 0u);
                        v4u32 t_v00 = {0u, 0u, 0u, 0u}, t_v01 = {0u, 0u, 0u, 0u};
                        v4u32 t_v10 = {0u, 0u, 0u, 0u}, t_v11 = {0u, 0u, 0u, 0u};
                        load_a_regs_8(full_kt, rem_n, t_av0, t_av1);
                        load_plain8_regs_8(full_kt, rem_n, t_v00, t_v01, t_v10, t_v11);
                        store_a_regs_8(t_av0, t_av1);
                        store_plain8_regs_8(rem_n, t_v00, t_v01, t_v10, t_v11);
                        v6_lds_barrier();
                        exec_step(full_kt, rem_n, blk_tag);
                    }
                };
                if (has_blk_scale) {
                    run_plain8_fast(V6TrueTag{});
                } else {
                    run_plain8_fast(V6FalseTag{});
                }
            } else {
                const int step_kt = (has_blk_scale && tiles_per_blk < 8) ? tiles_per_blk : 8;
                #pragma nounroll
                for (int kt_base = 0; kt_base < n_kt; kt_base += step_kt) {
                    if (kt_base > 0) v6_lds_barrier();
                    const int cur_n = (n_kt - kt_base < step_kt) ? (n_kt - kt_base) : step_kt;
                    uint4 av0 = make_uint4(0u, 0u, 0u, 0u), av1 = make_uint4(0u, 0u, 0u, 0u);
                    v4u32 v00 = {0u, 0u, 0u, 0u}, v01 = {0u, 0u, 0u, 0u};
                    v4u32 v10 = {0u, 0u, 0u, 0u}, v11 = {0u, 0u, 0u, 0u};
                    load_a_regs_8(kt_base, cur_n, av0, av1);
                    load_plain8_regs_8(kt_base, cur_n, v00, v01, v10, v11);
                    store_a_regs_8(av0, av1);
                    store_plain8_regs_8(cur_n, v00, v01, v10, v11);
                    v6_lds_barrier();
                    if (has_blk_scale) {
                        exec_step(kt_base, cur_n, V6TrueTag{});
                    } else {
                        exec_step(kt_base, cur_n, V6FalseTag{});
                    }
                }
            }
        }
    } else {
        auto load_w_8 = [&](int chunk_off, int n_tiles_load, uint32_t toff32, uint32_t is20_mask,
                            uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3,
                            uint32_t& w4, uint32_t& w5, uint32_t& w6, uint32_t& w7) __attribute__((always_inline)) {
            if (!w_live) return;
            uint32_t ln_w = lane;
            asm volatile("" : "+v"(ln_w));
            const uint32_t idx26 = (ln_w < 26u) ? ln_w : 0u;
            const uint32_t idx30 = (ln_w < 30u) ? ln_w : 0u;
            uint32_t b_t0 = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>((chunk_off + 0) << 2), static_cast<int>(toff32)));
            uint32_t b_t1 = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>((chunk_off + 1) << 2), static_cast<int>(toff32)));
            uint32_t b_t2 = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>((chunk_off + 2) << 2), static_cast<int>(toff32)));
            uint32_t b_t3 = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>((chunk_off + 3) << 2), static_cast<int>(toff32)));
            uint32_t b_t4 = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>((chunk_off + 4) << 2), static_cast<int>(toff32)));
            uint32_t b_t5 = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>((chunk_off + 5) << 2), static_cast<int>(toff32)));
            uint32_t b_t6 = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>((chunk_off + 6) << 2), static_cast<int>(toff32)));
            uint32_t b_t7 = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>((chunk_off + 7) << 2), static_cast<int>(toff32)));
            asm volatile("" : "+v"(b_t0), "+v"(b_t1), "+v"(b_t2), "+v"(b_t3), "+v"(b_t4), "+v"(b_t5), "+v"(b_t6), "+v"(b_t7));
            const size_t to0 = static_cast<size_t>(hix2_readfirst_u32(b_t0));
            const size_t to1 = static_cast<size_t>(hix2_readfirst_u32(b_t1));
            const size_t to2 = static_cast<size_t>(hix2_readfirst_u32(b_t2));
            const size_t to3 = static_cast<size_t>(hix2_readfirst_u32(b_t3));
            const size_t to4 = static_cast<size_t>(hix2_readfirst_u32(b_t4));
            const size_t to5 = static_cast<size_t>(hix2_readfirst_u32(b_t5));
            const size_t to6 = static_cast<size_t>(hix2_readfirst_u32(b_t6));
            const size_t to7 = static_cast<size_t>(hix2_readfirst_u32(b_t7));
            const uint32_t is20_sub = hix2_readfirst_u32((is20_mask >> chunk_off) & 0xFFu);
            if (n_tiles_load == 8 && is20_sub == 0x55u) {
                w0 = (codes + to0)[idx26];
                w1 = (codes + to1)[idx30];
                w2 = (codes + to2)[idx26];
                w3 = (codes + to3)[idx30];
                w4 = (codes + to4)[idx26];
                w5 = (codes + to5)[idx30];
                w6 = (codes + to6)[idx26];
                w7 = (codes + to7)[idx30];
            } else {
                if (0 < n_tiles_load) w0 = (codes + to0)[((is20_sub & 1u) != 0u) ? idx26 : idx30];
                if (1 < n_tiles_load) w1 = (codes + to1)[((is20_sub & 2u) != 0u) ? idx26 : idx30];
                if (2 < n_tiles_load) w2 = (codes + to2)[((is20_sub & 4u) != 0u) ? idx26 : idx30];
                if (3 < n_tiles_load) w3 = (codes + to3)[((is20_sub & 8u) != 0u) ? idx26 : idx30];
                if (4 < n_tiles_load) w4 = (codes + to4)[((is20_sub & 16u) != 0u) ? idx26 : idx30];
                if (5 < n_tiles_load) w5 = (codes + to5)[((is20_sub & 32u) != 0u) ? idx26 : idx30];
                if (6 < n_tiles_load) w6 = (codes + to6)[((is20_sub & 64u) != 0u) ? idx26 : idx30];
                if (7 < n_tiles_load) w7 = (codes + to7)[((is20_sub & 128u) != 0u) ? idx26 : idx30];
            }
        };

        if (wave == 0) {
            V6Pre20_18 pre_init;
            pre_init.init(lane);
            sh_ntoff[lane] = pre_init.p9_addr;
            sh_ntoff[32u + lane] = pre_init.p18_addr;
            sh_ntoff[64u + lane] = pre_init.p_sh;
        }
        bool w_fast_ok = true;
        bool w_alt55_ok = true;
        if (w_live) {
            for (int t = static_cast<int>(lane); t < n_kt; t += 32) {
                const uint8_t cid = tile_cid[rt_w * n_kt + t];
                const bool is20 = (cid == 20u);
                const bool is18_fast = (cid == 18u && !has_cb3);
                if (!(is20 || is18_fast)) w_fast_ok = false;
                if (((t & 1) == 0) ? !is20 : !is18_fast) w_alt55_ok = false;
            }
        }
        if (!__all(w_fast_ok ? 1 : 0) && lane == 0u) sh_all_fast = 0u;
        if (!__all(w_alt55_ok ? 1 : 0) && lane == 0u) sh_all_alt55 = 0u;
        v6_lds_barrier();
        const bool cta_all_fast = (hix2_readfirst_u32(sh_all_fast) != 0u);
        const bool cta_all_alt55 = (hix2_readfirst_u32(sh_all_alt55) != 0u);
        const bool cta_all_a = (hix2_readfirst_u32(sh_all_a) != 0u);

        const uint64_t codes_va_raw = reinterpret_cast<uint64_t>(codes);
        const uint64_t codes_va_s =
            static_cast<uint64_t>(hix2_readfirst_u32(static_cast<uint32_t>(codes_va_raw))) |
            (static_cast<uint64_t>(hix2_readfirst_u32(static_cast<uint32_t>(codes_va_raw >> 32))) << 32);
        const uint64_t tile_off_va_s =
            static_cast<uint64_t>(hix2_readfirst_u32(static_cast<uint32_t>(desc->tile_off_va))) |
            (static_cast<uint64_t>(hix2_readfirst_u32(static_cast<uint32_t>(desc->tile_off_va >> 32))) << 32);
        const __attribute__((address_space(4))) uint32_t* __restrict__ rt_tile_off_s =
            reinterpret_cast<const __attribute__((address_space(4))) uint32_t*>(tile_off_va_s) +
            static_cast<size_t>(rt_w) * static_cast<size_t>(n_kt);

        auto load_tp_sload = [&](int kt_base, uint32_t (&to_out)[8]) __attribute__((always_inline)) {
            const uint32_t kt_u = hix2_readfirst_u32(static_cast<uint32_t>(kt_base));
            const __attribute__((address_space(4))) uint32_t* __restrict__ tp = rt_tile_off_s + kt_u;
            #pragma unroll
            for (int t = 0; t < 8; ++t) to_out[t] = hix2_readfirst_u32(tp[t]);
        };

        auto load_w_8_from_to = [&](const uint32_t (&to_in)[8], int kt_base, uint32_t is20_mask, auto alt55_tag,
                                    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3,
                                    uint32_t& w4, uint32_t& w5, uint32_t& w6, uint32_t& w7) __attribute__((always_inline)) {
            uint32_t ln_w = lane;
            asm volatile("" : "+v"(ln_w));
            const uint32_t boff26 = (ln_w < 26u) ? (ln_w * 4u) : 0u;
            const uint32_t boff30 = (ln_w < 30u) ? (ln_w * 4u) : 0u;
            auto gload_s = [&](uint32_t off, uint32_t boff, uint32_t& out_w) __attribute__((always_inline)) {
                const uint64_t base = codes_va_s + static_cast<uint64_t>(off) * 4ull;
                asm("global_load_dword %0, %1, %2" : "=v"(out_w) : "v"(boff), "s"(base));
            };
            if constexpr (decltype(alt55_tag)::value) {
                gload_s(to_in[0], boff26, w0);
                gload_s(to_in[1], boff30, w1);
                gload_s(to_in[2], boff26, w2);
                gload_s(to_in[3], boff30, w3);
                gload_s(to_in[4], boff26, w4);
                gload_s(to_in[5], boff30, w5);
                gload_s(to_in[6], boff26, w6);
                gload_s(to_in[7], boff30, w7);
            } else {
                const uint32_t is20_sub = hix2_readfirst_u32((is20_mask >> (kt_base & 24)) & 0xFFu);
                if (is20_sub == 0xFFu) {
                    gload_s(to_in[0], boff26, w0);
                    gload_s(to_in[1], boff26, w1);
                    gload_s(to_in[2], boff26, w2);
                    gload_s(to_in[3], boff26, w3);
                    gload_s(to_in[4], boff26, w4);
                    gload_s(to_in[5], boff26, w5);
                    gload_s(to_in[6], boff26, w6);
                    gload_s(to_in[7], boff26, w7);
                } else if (is20_sub == 0x00u) {
                    gload_s(to_in[0], boff30, w0);
                    gload_s(to_in[1], boff30, w1);
                    gload_s(to_in[2], boff30, w2);
                    gload_s(to_in[3], boff30, w3);
                    gload_s(to_in[4], boff30, w4);
                    gload_s(to_in[5], boff30, w5);
                    gload_s(to_in[6], boff30, w6);
                    gload_s(to_in[7], boff30, w7);
                } else {
                    gload_s(to_in[0], ((is20_sub & 1u) != 0u) ? boff26 : boff30, w0);
                    gload_s(to_in[1], ((is20_sub & 2u) != 0u) ? boff26 : boff30, w1);
                    gload_s(to_in[2], ((is20_sub & 4u) != 0u) ? boff26 : boff30, w2);
                    gload_s(to_in[3], ((is20_sub & 8u) != 0u) ? boff26 : boff30, w3);
                    gload_s(to_in[4], ((is20_sub & 16u) != 0u) ? boff26 : boff30, w4);
                    gload_s(to_in[5], ((is20_sub & 32u) != 0u) ? boff26 : boff30, w5);
                    gload_s(to_in[6], ((is20_sub & 64u) != 0u) ? boff26 : boff30, w6);
                    gload_s(to_in[7], ((is20_sub & 128u) != 0u) ? boff26 : boff30, w7);
                }
            }
        };

        auto decode_w_fast_8_loop = [&](const V6Pre20_18& pre_ns, int n_tiles_load, int chunk_off, uint32_t is20_mask,
                                        uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
                                        uint32_t w4, uint32_t w5, uint32_t w6, uint32_t w7) __attribute__((always_inline)) {
            if (!w_live) {
                zero_lds_w_tail_8(n_tiles_load);
                return;
            }
            uint32_t ln_d = lane;
            asm volatile("" : "+v"(ln_d));
            const int dec_row_base = wave * 16 + static_cast<int>(ln_d >> 1);
            const int dec_kw_lane = static_cast<int>((ln_d & 1u) * 2u);
            const bool dec_h = (ln_d & 1u) != 0u;
            const uint32_t dec_k0 = dec_h ? 0xBE79B1u : 0x9C08B7u;
            const uint32_t dec_k1 = dec_h ? 0x93FDEDu : 0x21C301u;
            const uint32_t is20_sub = hix2_readfirst_u32((is20_mask >> chunk_off) & 0xFFu);
            const uint32_t l1 = kHix2V6Cid20Lut[1];
            const uint32_t l3 = kHix2V6Cid20Lut[3];
            const uint32_t l5 = kHix2V6Cid20Lut[5];
            const uint32_t l7 = kHix2V6Cid20Lut[7];
            const uint32_t a1 = kHix2V6Cid18Lut[1];
            const uint32_t b1 = kHix2V6Cid18Lut[3];
            #pragma nounroll
            for (int k = 0; k < n_tiles_load; ++k) {
                const uint32_t wl = (k == 0) ? w0 : ((k == 1) ? w1 : ((k == 2) ? w2 : ((k == 3) ? w3 :
                                    ((k == 4) ? w4 : ((k == 5) ? w5 : ((k == 6) ? w6 : w7))))));
                const bool f = ((is20_sub >> k) & 1u) != 0u;
                uint32_t wa, wb, fr, q0, q1;
                pre_ns.shfl_single(f, wl, wa, wb, fr);
                pre_ns.decode_from_shfl_luts(f, wa, wb, fr, dec_k0, dec_k1, l1, l3, l5, l7, a1, b1, q0, q1);
                const int kw0 = k * 4 + dec_kw_lane;
                lds_w[kw0 + 0][dec_row_base] = q0;
                lds_w[kw0 + 1][dec_row_base] = q1;
            }
        };

        auto decode_w_fast_8_full = [&](const V6Pre20_18& pre_ns, int chunk_off, uint32_t is20_mask,
                                        uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
                                        uint32_t w4, uint32_t w5, uint32_t w6, uint32_t w7) __attribute__((always_inline)) {
            if (!w_live) {
                zero_lds_w_tail_8(8);
                return;
            }
            uint32_t ln_d = lane;
            asm volatile("" : "+v"(ln_d));
            const int dec_row_base = wave * 16 + static_cast<int>(ln_d >> 1);
            const int dec_kw_lane = static_cast<int>((ln_d & 1u) * 2u);
            const bool dec_h = (ln_d & 1u) != 0u;
            const uint32_t dec_k0 = dec_h ? 0xBE79B1u : 0x9C08B7u;
            const uint32_t dec_k1 = dec_h ? 0x93FDEDu : 0x21C301u;
            const uint32_t is20_sub = hix2_readfirst_u32((is20_mask >> chunk_off) & 0xFFu);
            const uint32_t l1 = kHix2V6Cid20Lut[1];
            const uint32_t l3 = kHix2V6Cid20Lut[3];
            const uint32_t l5 = kHix2V6Cid20Lut[5];
            const uint32_t l7 = kHix2V6Cid20Lut[7];
            const uint32_t a1 = kHix2V6Cid18Lut[1];
            const uint32_t b1 = kHix2V6Cid18Lut[3];
            auto dec_only = [&](bool is20, uint32_t wa, uint32_t wb, uint32_t fr, uint32_t& q0, uint32_t& q1) __attribute__((always_inline)) {
                pre_ns.decode_from_shfl_luts(is20, wa, wb, fr, dec_k0, dec_k1, l1, l3, l5, l7, a1, b1, q0, q1);
            };
            auto store_q = [&](int kt_loc, uint32_t q0, uint32_t q1) __attribute__((always_inline)) {
                const int kw0 = kt_loc * 4 + dec_kw_lane;
                lds_w[kw0 + 0][dec_row_base] = q0;
                lds_w[kw0 + 1][dec_row_base] = q1;
            };
            auto dec_pipe8 = [&](auto f_fn) __attribute__((always_inline)) {
                uint32_t wa0, wb0, fr0, wa1, wb1, fr1, wa2, wb2, fr2;
                uint32_t q0a, q1a, q0b, q1b;
                pre_ns.shfl_single(f_fn(0), w0, wa0, wb0, fr0);
                pre_ns.shfl_single(f_fn(1), w1, wa1, wb1, fr1);
                pre_ns.shfl_single(f_fn(2), w2, wa2, wb2, fr2);
                dec_only(f_fn(0), wa0, wb0, fr0, q0a, q1a);
                pre_ns.shfl_single(f_fn(3), w3, wa0, wb0, fr0);
                dec_only(f_fn(1), wa1, wb1, fr1, q0b, q1b);
                pre_ns.shfl_single(f_fn(4), w4, wa1, wb1, fr1);
                store_q(0, q0a, q1a);
                store_q(1, q0b, q1b);
                dec_only(f_fn(2), wa2, wb2, fr2, q0a, q1a);
                pre_ns.shfl_single(f_fn(5), w5, wa2, wb2, fr2);
                dec_only(f_fn(3), wa0, wb0, fr0, q0b, q1b);
                pre_ns.shfl_single(f_fn(6), w6, wa0, wb0, fr0);
                store_q(2, q0a, q1a);
                store_q(3, q0b, q1b);
                dec_only(f_fn(4), wa1, wb1, fr1, q0a, q1a);
                pre_ns.shfl_single(f_fn(7), w7, wa1, wb1, fr1);
                dec_only(f_fn(5), wa2, wb2, fr2, q0b, q1b);
                store_q(4, q0a, q1a);
                store_q(5, q0b, q1b);
                dec_only(f_fn(6), wa0, wb0, fr0, q0a, q1a);
                dec_only(f_fn(7), wa1, wb1, fr1, q0b, q1b);
                store_q(6, q0a, q1a);
                store_q(7, q0b, q1b);
            };
            if (is20_sub == 0xFFu) {
                dec_pipe8([](int) { return true; });
            } else if (is20_sub == 0x00u) {
                dec_pipe8([](int) { return false; });
            } else {
                dec_pipe8([&](int k) { return ((is20_sub >> k) & 1u) != 0u; });
            }
        };

        auto decode_w_fast_8_alt55 = [&](const V6Pre20_18& pre_ns, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
                                         uint32_t w4, uint32_t w5, uint32_t w6, uint32_t w7) __attribute__((always_inline)) {
            uint32_t ln_d = lane;
            asm volatile("" : "+v"(ln_d));
            const int dec_row_base = wave * 16 + static_cast<int>(ln_d >> 1);
            const int dec_kw_lane = static_cast<int>((ln_d & 1u) * 2u);
            const bool dec_h = (ln_d & 1u) != 0u;
            const uint32_t dec_k0 = dec_h ? 0xBE79B1u : 0x9C08B7u;
            const uint32_t dec_k1 = dec_h ? 0x93FDEDu : 0x21C301u;
            const uint32_t l1 = kHix2V6Cid20Lut[1];
            const uint32_t l3 = kHix2V6Cid20Lut[3];
            const uint32_t l5 = kHix2V6Cid20Lut[5];
            const uint32_t l7 = kHix2V6Cid20Lut[7];
            const uint32_t a1 = kHix2V6Cid18Lut[1];
            const uint32_t b1 = kHix2V6Cid18Lut[3];
            auto dec_only = [&](bool is20, uint32_t wa, uint32_t wb, uint32_t fr, uint32_t& q0, uint32_t& q1) __attribute__((always_inline)) {
                pre_ns.decode_from_shfl_luts(is20, wa, wb, fr, dec_k0, dec_k1, l1, l3, l5, l7, a1, b1, q0, q1);
            };
            auto store_q = [&](int kt_loc, uint32_t q0, uint32_t q1) __attribute__((always_inline)) {
                const int kw0 = kt_loc * 4 + dec_kw_lane;
                lds_w[kw0 + 0][dec_row_base] = q0;
                lds_w[kw0 + 1][dec_row_base] = q1;
            };
            uint32_t wa0, wb0, fr0, wa1, wb1, fr1, wa2, wb2, fr2;
            uint32_t q0a, q1a, q0b, q1b;
            pre_ns.shfl_single(true, w0, wa0, wb0, fr0);
            pre_ns.shfl_single(false, w1, wa1, wb1, fr1);
            pre_ns.shfl_single(true, w2, wa2, wb2, fr2);
            dec_only(true, wa0, wb0, fr0, q0a, q1a);
            pre_ns.shfl_single(false, w3, wa0, wb0, fr0);
            dec_only(false, wa1, wb1, fr1, q0b, q1b);
            pre_ns.shfl_single(true, w4, wa1, wb1, fr1);
            store_q(0, q0a, q1a);
            store_q(1, q0b, q1b);
            dec_only(true, wa2, wb2, fr2, q0a, q1a);
            pre_ns.shfl_single(false, w5, wa2, wb2, fr2);
            dec_only(false, wa0, wb0, fr0, q0b, q1b);
            pre_ns.shfl_single(true, w6, wa0, wb0, fr0);
            store_q(2, q0a, q1a);
            store_q(3, q0b, q1b);
            dec_only(true, wa1, wb1, fr1, q0a, q1a);
            pre_ns.shfl_single(false, w7, wa1, wb1, fr1);
            dec_only(false, wa2, wb2, fr2, q0b, q1b);
            store_q(4, q0a, q1a);
            store_q(5, q0b, q1b);
            dec_only(true, wa0, wb0, fr0, q0a, q1a);
            dec_only(false, wa1, wb1, fr1, q0b, q1b);
            store_q(6, q0a, q1a);
            store_q(7, q0b, q1b);
        };

        auto decode_w_generic_8 = [&](int n_tiles_load, int chunk_off, uint32_t toff32, uint32_t tcid32) __attribute__((always_inline)) {
            if (w_live) {
                #pragma nounroll
                for (int kb = 0; kb < n_tiles_load; ++kb) {
                    v6_coop_decode_batch4<false, 1>(
                        desc, codes, has_cb3, lane, toff32, tcid32, chunk_off + kb, 1,
                        [&](int t, uint32_t q0, uint32_t q1) __attribute__((always_inline)) {
                            const int kt_loc = kb + t;
                            const int kw0 = kt_loc * 4 + static_cast<int>((lane & 1u) * 2u);
                            const int row = wave * 16 + static_cast<int>(lane >> 1);
                            lds_w[kw0 + 0][row] = q0;
                            lds_w[kw0 + 1][row] = q1;
                        });
                }
            } else {
                zero_lds_w_tail_8(n_tiles_load);
            }
        };

        if (n_kt > 0) {
            if (cta_all_a && cta_all_w && bs_full_tile && cta_all_fast && (!has_blk_scale || tiles_per_blk >= 8)) {
                const int full_kt = (n_kt / 8) * 8;
                auto run_non_soa_fast = [&](auto blk_tag) __attribute__((always_inline)) {
                    constexpr bool kHasBlk = decltype(blk_tag)::value;
                    uint32_t toff32 = 0u, tcid32 = 0u;
                    uint32_t is20_32 = cta_all_alt55 ? 0x55555555u : 0u;
                    V6Pre20_18 pre_hoisted;
                    {
                        uint32_t ln_ph = lane;
                        asm volatile("" : "+v"(ln_ph));
                        pre_hoisted.p9_addr = sh_ntoff[ln_ph];
                        pre_hoisted.p18_addr = sh_ntoff[32u + ln_ph];
                        pre_hoisted.p_sh = sh_ntoff[64u + ln_ph];
                    }

                    if (full_kt > 0) {
                        uint32_t ln_c0 = lane;
                        asm volatile("" : "+v"(ln_c0));
                        const uint32_t c0_fast = ln_c0 * 4u;
                        uint4 p_av0, p_av1;
                        uint32_t p_w0, p_w1, p_w2, p_w3, p_w4, p_w5, p_w6, p_w7;
                        uint16_t p_bs = 0u;
                        uint32_t cur_to[8];
                        load_tp_sload(0, cur_to);
                        if constexpr (kHasBlk) {
                            if (tid < 128) p_bs = blk_scale[bs_tid_stride];
                        }
                        load_a_regs_8_fast(0, p_av0, p_av1);
                        if (!cta_all_alt55) {
                            if (static_cast<int>(lane) < n_kt) {
                                tcid32 = static_cast<uint32_t>(tile_cid[rt_w * n_kt + static_cast<int>(lane)]);
                            }
                            is20_32 = hix2_readfirst_u32(__ballot(tcid32 == 20u));
                        }
                        if (cta_all_alt55) {
                            load_w_8_from_to(cur_to, 0, is20_32, V6TrueTag{}, p_w0, p_w1, p_w2, p_w3, p_w4, p_w5, p_w6, p_w7);
                        } else {
                            load_w_8_from_to(cur_to, 0, is20_32, V6FalseTag{}, p_w0, p_w1, p_w2, p_w3, p_w4, p_w5, p_w6, p_w7);
                        }

                        int cur_chunk = 0;
                        #pragma nounroll
                        for (int kt_base = 0; kt_base < full_kt; kt_base += 8) {
                            if (kt_base > 0) v6_lds_barrier();
                            const int next_kt = kt_base + 8;
                            store_a_hybrid_fast(p_av0, p_av1);
                            if constexpr (kHasBlk) {
                                if (tid < 128) sh_bs[tid] = hix2_h_bits2f(p_bs);
                            }
                            uint32_t next_to[8];
                            if (next_kt < full_kt) {
                                load_tp_sload(next_kt, next_to);
                                load_a_regs_8_fast(next_kt, p_av0, p_av1);
                                if constexpr (kHasBlk) {
                                    if (tid < 128) {
                                        const int next_blk_idx = (tiles_per_blk == 8) ? (next_kt >> 3) : hix2_v6_div_blk(next_kt, tiles_per_blk);
                                        p_bs = blk_scale[bs_tid_stride + static_cast<size_t>(next_blk_idx)];
                                    }
                                }
                            }
                            if (cta_all_alt55) {
                                decode_w_fast_8_alt55(pre_hoisted, p_w0, p_w1, p_w2, p_w3, p_w4, p_w5, p_w6, p_w7);
                            } else {
                                decode_w_fast_8_full(pre_hoisted, cur_chunk, is20_32, p_w0, p_w1, p_w2, p_w3, p_w4, p_w5, p_w6, p_w7);
                            }
                            v6_lds_barrier();
                            if (next_kt < full_kt) {
                                if (cta_all_alt55) {
                                    load_w_8_from_to(next_to, next_kt, is20_32, V6TrueTag{}, p_w0, p_w1, p_w2, p_w3, p_w4, p_w5, p_w6, p_w7);
                                } else {
                                    if ((next_kt & 31) == 0) {
                                        if (next_kt + static_cast<int>(lane) < n_kt) {
                                            tcid32 = static_cast<uint32_t>(tile_cid[rt_w * n_kt + next_kt + static_cast<int>(lane)]);
                                        }
                                        is20_32 = hix2_readfirst_u32(__ballot(tcid32 == 20u));
                                    }
                                    cur_chunk = next_kt & 24;
                                    load_w_8_from_to(next_to, next_kt, is20_32, V6FalseTag{}, p_w0, p_w1, p_w2, p_w3, p_w4, p_w5, p_w6, p_w7);
                                }
                            }
                            if (w_act) {
                                if constexpr (kHasBlk) {
                                    int32_t acc_blk[8][4];
                                    run_sdot_chunk_32_hybrid_stash(acc_blk, c0_fast, V6TrueTag{});
                                    apply_blk_scale_lds(acc_blk);
                                } else {
                                    run_sdot_chunk_32_hybrid_stash(out.i, c0_fast, V6FalseTag{});
                                }
                            }
                        }
                    }
                    if (full_kt < n_kt) {
                        if (full_kt > 0) v6_lds_barrier();
                        const int rem_n = n_kt - full_kt;
                        uint4 t_av0 = make_uint4(0u, 0u, 0u, 0u), t_av1 = make_uint4(0u, 0u, 0u, 0u);
                        load_a_regs_8(full_kt, rem_n, t_av0, t_av1);
                        if ((full_kt & 31) == 0) {
                            if (w_live && full_kt + static_cast<int>(lane) < n_kt) {
                                const int tid_tile = rt_w * n_kt + full_kt + static_cast<int>(lane);
                                toff32 = tile_off[tid_tile];
                                tcid32 = static_cast<uint32_t>(tile_cid[tid_tile]);
                            }
                            is20_32 = hix2_readfirst_u32(__ballot(tcid32 == 20u));
                        } else {
                            if (w_live && (full_kt & ~31) + static_cast<int>(lane) < n_kt) {
                                toff32 = tile_off[rt_w * n_kt + (full_kt & ~31) + static_cast<int>(lane)];
                            }
                        }
                        const int tail_chunk = full_kt & 24;
                        uint32_t tw0 = 0u, tw1 = 0u, tw2 = 0u, tw3 = 0u;
                        uint32_t tw4 = 0u, tw5 = 0u, tw6 = 0u, tw7 = 0u;
                        load_w_8(tail_chunk, rem_n, toff32, is20_32, tw0, tw1, tw2, tw3, tw4, tw5, tw6, tw7);
                        decode_w_fast_8_loop(pre_hoisted, rem_n, tail_chunk, is20_32, tw0, tw1, tw2, tw3, tw4, tw5, tw6, tw7);
                        store_a_regs_8(t_av0, t_av1);
                        v6_lds_barrier();
                        exec_step(full_kt, rem_n, blk_tag);
                    }
                };
                if (has_blk_scale) {
                    run_non_soa_fast(V6TrueTag{});
                } else {
                    run_non_soa_fast(V6FalseTag{});
                }
            } else {
                const int step_kt = (has_blk_scale && tiles_per_blk < 8) ? tiles_per_blk : 8;
                uint32_t toff32 = 0u, tcid32 = 0u;
                uint32_t fast32 = 0u, is20_32 = 0u;
                V6Pre20_18 pre_slow;
                {
                    uint32_t ln_ps = lane;
                    asm volatile("" : "+v"(ln_ps));
                    pre_slow.p9_addr = sh_ntoff[ln_ps];
                    pre_slow.p18_addr = sh_ntoff[32u + ln_ps];
                    pre_slow.p_sh = sh_ntoff[64u + ln_ps];
                }
                #pragma nounroll
                for (int kt_base = 0; kt_base < n_kt; kt_base += step_kt) {
                    if (kt_base > 0) v6_lds_barrier();
                    const int cur_n = (n_kt - kt_base < step_kt) ? (n_kt - kt_base) : step_kt;
                    uint4 av0 = make_uint4(0u, 0u, 0u, 0u), av1 = make_uint4(0u, 0u, 0u, 0u);
                    load_a_regs_8(kt_base, cur_n, av0, av1);
                    if (kt_base == 0 || (kt_base & 31) < step_kt) {
                        const int meta_base = kt_base & ~31;
                        if (w_live && meta_base + static_cast<int>(lane) < n_kt) {
                            const int tid_tile = rt_w * n_kt + meta_base + static_cast<int>(lane);
                            toff32 = tile_off[tid_tile];
                            tcid32 = static_cast<uint32_t>(tile_cid[tid_tile]);
                        }
                        fast32 = hix2_readfirst_u32(__ballot(tcid32 == 20u || (tcid32 == 18u && !has_cb3)));
                        is20_32 = hix2_readfirst_u32(__ballot(tcid32 == 20u));
                    }
                    const int chunk = kt_base & 31;
                    const uint32_t need_m = (1u << cur_n) - 1u;
                    if (w_live && (((fast32 >> chunk) & need_m) == need_m)) {
                        uint32_t tw0 = 0u, tw1 = 0u, tw2 = 0u, tw3 = 0u;
                        uint32_t tw4 = 0u, tw5 = 0u, tw6 = 0u, tw7 = 0u;
                        load_w_8(chunk, cur_n, toff32, is20_32, tw0, tw1, tw2, tw3, tw4, tw5, tw6, tw7);
                        decode_w_fast_8_loop(pre_slow, cur_n, chunk, is20_32, tw0, tw1, tw2, tw3, tw4, tw5, tw6, tw7);
                    } else {
                        decode_w_generic_8(cur_n, chunk, toff32, tcid32);
                    }
                    store_a_regs_8(av0, av1);
                    v6_lds_barrier();
                    if (has_blk_scale) {
                        exec_step(kt_base, cur_n, V6TrueTag{});
                    } else {
                        exec_step(kt_base, cur_n, V6FalseTag{});
                    }
                }
            }
        }
    }

    if (!w_act) return;
    const uint32_t tr = lane >> 4;
    const uint32_t tc = lane & 15u;
    const int row_a = rt_base * 16 + static_cast<int>(lane * 4u);
    if (row_a >= total_rows) return;

    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    G_CPTR(float) row_scale = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
    float sc[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    const bool vec4_a = (row_a + 3 < total_rows);
    if (apply_rs) {
        const bool rs_aligned = ((reinterpret_cast<uintptr_t>(row_scale) & 15ull) == 0ull);
        if (rs_aligned && vec4_a) {
            const float4 v = *reinterpret_cast<G_CPTR(float4)>(row_scale + row_a);
            sc[0] = v.x; sc[1] = v.y; sc[2] = v.z; sc[3] = v.w;
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (row_a + j < total_rows) sc[j] = row_scale[row_a + j];
            }
        }
    }

    const int m_off0 = wave * 8;
    const int m_half_step = 4;
    const int64_t out_stride = static_cast<int64_t>(args.out_stride);

    if (args.out_f32 != 0u) {
        G_PTR(float) out_f32 = reinterpret_cast<G_PTR(float)>(args.out_va);
        const bool vec_aligned = ((args.out_stride & 3u) == 0u) && ((args.out_va & 15ull) == 0ull);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int m_off = m_off0 + half * m_half_step;
            const int mi_base = half * 4;
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int pid = sh_id[m_off + mi];
                if (pid >= 0) {
                    const float xm = sh_xsc[m_off + mi];
                    const int64_t dst_row = static_cast<int64_t>(pid) * out_stride;
                    float vals[4];
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const float vj = has_blk_scale ? out.f[mi_base + mi][ni] : static_cast<float>(out.i[mi_base + mi][ni]);
                        vals[ni] = vj * (sc[ni] * xm);
                    }
                    if (vec_aligned && vec4_a) {
                        *reinterpret_cast<G_PTR(float4)>(out_f32 + dst_row + row_a) =
                            make_float4(vals[0], vals[1], vals[2], vals[3]);
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (row_a + j < total_rows) out_f32[dst_row + row_a + j] = vals[j];
                        }
                    }
                }
            }
        }
    } else {
        G_PTR(uint16_t) out_f16 = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
        const bool vec_aligned = ((args.out_stride & 3u) == 0u) && ((args.out_va & 7ull) == 0ull);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int m_off = m_off0 + half * m_half_step;
            const int mi_base = half * 4;
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int pid = sh_id[m_off + mi];
                if (pid >= 0) {
                    const float xm = sh_xsc[m_off + mi];
                    const int64_t dst_row = static_cast<int64_t>(pid) * out_stride;
                    uint16_t hs[4];
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const float vj = has_blk_scale ? out.f[mi_base + mi][ni] : static_cast<float>(out.i[mi_base + mi][ni]);
                        hs[ni] = hix2_f2h_bits(vj * (sc[ni] * xm));
                    }
                    if (vec_aligned && vec4_a) {
                        const uint2 pk = make_uint2(
                            static_cast<uint32_t>(hs[0]) | (static_cast<uint32_t>(hs[1]) << 16),
                            static_cast<uint32_t>(hs[2]) | (static_cast<uint32_t>(hs[3]) << 16));
                        *reinterpret_cast<G_PTR(uint2)>(out_f16 + dst_row + row_a) = pk;
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (row_a + j < total_rows) out_f16[dst_row + row_a + j] = hs[j];
                        }
                    }
                }
            }
        }
    }
}

// 32x128x64 (BM=32, BN=128, K_step=4 tiles=64) MoE-routed & dense prefill GEMM for Wave32 (128 threads / 4 waves).
// Transposed grid: blockIdx.x = nb (ceil(N/128)), blockIdx.y = mb (M-tile or cta_info index).
// 8x1 wave tiling + hybrid A-feed (lanes 0..15 readlane, 16..31 s_a): 32 v_dot4c/kp/wave at ~12 KB LDS (4 CTAs/CU = 8w/simd).
template <bool IS_PLAIN8_SOA>
__device__ __forceinline__ void v6_gemm_a8_bm32_bn128_impl(Hix2V5GemmA8Args args) {
    struct V6TrueTag { enum : bool { value = true }; };
    struct V6FalseTag { enum : bool { value = false }; };
    const bool is_routed = (args.cta_info_va != 0ull);
    uint32_t nb = static_cast<uint32_t>(blockIdx.x);
    uint32_t mb = static_cast<uint32_t>(blockIdx.y);
    int32_t ci_start = 0;
    int32_t ci_count = 0;
    G_CPTR(Hix2Hi2V6Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(args.descs_va);
    const uint32_t gy = is_routed
        ? hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(args.num_ctas_va))
        : static_cast<uint32_t>(gridDim.y);
    if (mb >= gy) return;
    {
        constexpr uint32_t kRastM = 8u;
        const uint32_t gx = static_cast<uint32_t>(gridDim.x);
        if (gx > 1u && gy > 1u) {
            const uint32_t lin = mb * gx + nb;
            const uint32_t per_grp = kRastM * gx;
            const uint32_t grp = lin / per_grp;
            const uint32_t in_grp = lin - grp * per_grp;
            const uint32_t m_grp = grp * kRastM;
            const uint32_t m_rem = gy - m_grp;
            const uint32_t m_width = (m_rem < kRastM) ? m_rem : kRastM;
            const uint32_t n_idx = in_grp / m_width;
            const uint32_t m_off = in_grp - n_idx * m_width;
            mb = m_grp + m_off;
            nb = (grp & 1u) ? (gx - 1u - n_idx) : n_idx;
        }
    }
    if (is_routed) {
        const Hix2MoeCtaInfo ci = reinterpret_cast<G_CPTR(Hix2MoeCtaInfo)>(args.cta_info_va)[mb];
        if (ci.count <= 0 || ci.eid < 0) return;
        ci_start = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(ci.start));
        ci_count = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(ci.count));
        const uint32_t eid_u = hix2_readfirst_u32(static_cast<uint32_t>(ci.eid));
        desc = &desc[eid_u % args.expert_mod];
    } else {
        const uint32_t m_start = mb * 32u;
        if (m_start >= args.pairs) return;
        const uint32_t rem = args.pairs - m_start;
        ci_start = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(m_start));
        ci_count = static_cast<int32_t>(__builtin_amdgcn_readfirstlane((rem < 32u) ? rem : 32u));
    }

    const int n_rt = static_cast<int>(__builtin_amdgcn_readfirstlane(desc->r_total / HIX2_HI2V6_TILE_H));
    const int n_kt = static_cast<int>(__builtin_amdgcn_readfirstlane(desc->k_cols / HIX2_HI2V6_TILE_W));
    const int k = static_cast<int>(__builtin_amdgcn_readfirstlane(desc->k_cols));
    const int rt_base = static_cast<int>(__builtin_amdgcn_readfirstlane(nb * 8u));
    if (rt_base >= n_rt) return;

    __shared__ alignas(16) uint32_t s_a[16][32];
    __shared__ alignas(16) uint32_t lds_w[16][136];
    __shared__ alignas(16) float sh_bs[128];
    __shared__ int32_t sh_id[32];
    __shared__ int32_t sh_xrow[32];
    __shared__ float sh_xsc[32];
    __shared__ uint32_t sh_ntoff[IS_PLAIN8_SOA ? 1 : 96];
    __shared__ uint32_t sh_all_fast;
    __shared__ uint32_t sh_all_alt55;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = static_cast<int>(__builtin_amdgcn_readfirstlane(tid >> 5));
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const int total_rows = static_cast<int>(__builtin_amdgcn_readfirstlane(desc->r_total));
    if constexpr (IS_PLAIN8_SOA) {
        if ((desc->flags & HIX2_HI2V6_FLAG_SOA) == 0u || desc->uniform_cid != 23) return;
    } else {
        if ((desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u) return;
    }
    const bool has_cb3 = ((desc->flags & HIX2_HI2V6_FLAG_HAS_CB3) != 0u);
    const bool has_blk_scale = (__builtin_amdgcn_readfirstlane((desc->blk_scale_va != 0ull && desc->blk_k >= HIX2_HI2V6_TILE_W) ? 1u : 0u) != 0u);
    const int tiles_per_blk = has_blk_scale ? static_cast<int>(__builtin_amdgcn_readfirstlane(desc->blk_k / HIX2_HI2V6_TILE_W)) : 0;
    const int n_blk_k = (has_blk_scale && tiles_per_blk > 0) ? ((n_kt + tiles_per_blk - 1) / tiles_per_blk) : 0;

    G_CPTR(uint32_t) __restrict__ codes = reinterpret_cast<G_CPTR(uint32_t) __restrict__>(desc->codes_va);
    G_CPTR(uint32_t) __restrict__ tile_off = IS_PLAIN8_SOA ? nullptr : reinterpret_cast<G_CPTR(uint32_t) __restrict__>(desc->tile_off_va);
    G_CPTR(uint8_t) __restrict__ tile_cid = IS_PLAIN8_SOA ? nullptr : reinterpret_cast<G_CPTR(uint8_t) __restrict__>(desc->tile_cid_va);

    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    if (tid == 0) {
        sh_all_fast = 1u;
        sh_all_alt55 = 1u;
    }
    if (tid < 32) {
        int32_t pid = -1;
        if (tid < ci_count) {
            pid = is_routed
                ? reinterpret_cast<G_CPTR(int32_t)>(args.sorted_ids_va)[ci_start + tid]
                : (ci_start + tid);
        }
        const bool ok = (pid >= 0 && static_cast<uint32_t>(pid) < args.pairs);
        const int32_t xrow = ok
            ? static_cast<int32_t>((args.x_src_div > 1u) ? (static_cast<uint32_t>(pid) / args.x_src_div) : static_cast<uint32_t>(pid))
            : -1;
        sh_id[tid] = ok ? pid : -1;
        sh_xrow[tid] = xrow;
        sh_xsc[tid] = ok ? x_sc[xrow] : 0.0f;
    }
    v6_lds_barrier();

    const bool w_act = (hix2_readfirst_u32(static_cast<uint32_t>((wave * 8) < ci_count ? 1u : 0u)) != 0u);
    const int rt_w0 = static_cast<int>(hix2_readfirst_u32(static_cast<uint32_t>(rt_base + wave * 2)));
    const int rt_w1 = rt_w0 + 1;
    const bool w_live0 = (hix2_readfirst_u32(static_cast<uint32_t>(rt_w0 < n_rt ? 1u : 0u)) != 0u);
    const bool w_live1 = (hix2_readfirst_u32(static_cast<uint32_t>(rt_w1 < n_rt ? 1u : 0u)) != 0u);
    const bool cta_all_w = (rt_base + 7 < n_rt);

    const int32_t atk = sh_xrow[static_cast<uint32_t>(wave * 8) + (lane >> 2)];
    const bool cta_all_a = ((k & 3) == 0);
    G_CPTR(int8_t) __restrict__ x_i8 = reinterpret_cast<G_CPTR(int8_t) __restrict__>(args.x_i8_va);
    const size_t atk_byte_off = (atk >= 0) ? (static_cast<size_t>(atk) * static_cast<size_t>(k)) : 0ull;

    union {
        int32_t i[8][4];
        float f[8][4];
    } out;
    #pragma unroll
    for (int mi = 0; mi < 8; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            out.i[mi][ni] = 0;
        }
    }

    auto load_a_regs_4 = [&](int kt_base, int n_tiles_load, uint4& av) __attribute__((always_inline)) {
        av = make_uint4(0u, 0u, 0u, 0u);
        if (w_act && atk >= 0) {
            uint32_t ln = lane;
            asm volatile("" : "+v"(ln));
            const int kt_off = static_cast<int>(ln & 3u);
            if (kt_off < n_tiles_load) {
                av = *reinterpret_cast<G_CPTR(uint4) __restrict__>(
                    x_i8 + atk_byte_off + static_cast<size_t>(kt_base + kt_off) * 16ull);
            }
        }
    };
    auto load_a_regs_4_fast = [&](int kt_base, uint4& av) __attribute__((always_inline)) {
        if (w_act && atk >= 0) {
            uint32_t ln = lane;
            asm volatile("" : "+v"(ln));
            const int kt_off = static_cast<int>(ln & 3u);
            av = *reinterpret_cast<G_CPTR(uint4) __restrict__>(
                x_i8 + atk_byte_off + static_cast<size_t>(kt_base + kt_off) * 16ull);
        } else {
            av = make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto store_a_regs_4_all = [&](uint4 av) __attribute__((always_inline)) {
        if (w_act) {
            uint32_t ln = lane;
            asm volatile("" : "+v"(ln));
            const uint32_t aseg = ln & 3u;
            const uint32_t ax = (static_cast<uint32_t>(wave * 8) + (ln >> 2)) ^ ((aseg & 3u) << 3);
            const uint32_t ak0 = aseg * 4u;
            s_a[ak0 + 0u][ax] = av.x;
            s_a[ak0 + 1u][ax] = av.y;
            s_a[ak0 + 2u][ax] = av.z;
            s_a[ak0 + 3u][ax] = av.w;
        }
    };
    auto store_a_hybrid_4 = [&](uint4 av) __attribute__((always_inline)) {
        if (w_act && (lane >= 16u)) {
            uint32_t ln = lane;
            asm volatile("" : "+v"(ln));
            const uint32_t aseg = ln & 3u;
            const uint32_t ax = (static_cast<uint32_t>(wave * 8) + (ln >> 2)) ^ ((aseg & 3u) << 3);
            const uint32_t ak0 = aseg * 4u;
            s_a[ak0 + 0u][ax] = av.x;
            s_a[ak0 + 1u][ax] = av.y;
            s_a[ak0 + 2u][ax] = av.z;
            s_a[ak0 + 3u][ax] = av.w;
        }
    };

    auto sdot4_4x4 = [&](int32_t (&acc)[8][4], int r_base, uint4 bv, uint4 av) __attribute__((always_inline)) {
        acc[r_base + 0][0] = hix2_v6_sdot4(av.x, bv.x, acc[r_base + 0][0]);
        acc[r_base + 0][1] = hix2_v6_sdot4(av.x, bv.y, acc[r_base + 0][1]);
        acc[r_base + 0][2] = hix2_v6_sdot4(av.x, bv.z, acc[r_base + 0][2]);
        acc[r_base + 0][3] = hix2_v6_sdot4(av.x, bv.w, acc[r_base + 0][3]);
        acc[r_base + 1][0] = hix2_v6_sdot4(av.y, bv.x, acc[r_base + 1][0]);
        acc[r_base + 1][1] = hix2_v6_sdot4(av.y, bv.y, acc[r_base + 1][1]);
        acc[r_base + 1][2] = hix2_v6_sdot4(av.y, bv.z, acc[r_base + 1][2]);
        acc[r_base + 1][3] = hix2_v6_sdot4(av.y, bv.w, acc[r_base + 1][3]);
        acc[r_base + 2][0] = hix2_v6_sdot4(av.z, bv.x, acc[r_base + 2][0]);
        acc[r_base + 2][1] = hix2_v6_sdot4(av.z, bv.y, acc[r_base + 2][1]);
        acc[r_base + 2][2] = hix2_v6_sdot4(av.z, bv.z, acc[r_base + 2][2]);
        acc[r_base + 2][3] = hix2_v6_sdot4(av.z, bv.w, acc[r_base + 2][3]);
        acc[r_base + 3][0] = hix2_v6_sdot4(av.w, bv.x, acc[r_base + 3][0]);
        acc[r_base + 3][1] = hix2_v6_sdot4(av.w, bv.y, acc[r_base + 3][1]);
        acc[r_base + 3][2] = hix2_v6_sdot4(av.w, bv.z, acc[r_base + 3][2]);
        acc[r_base + 3][3] = hix2_v6_sdot4(av.w, bv.w, acc[r_base + 3][3]);
    };
    auto sdot4_4x4_zero = [&](int32_t (&acc)[8][4], int r_base, uint4 bv, uint4 av) __attribute__((always_inline)) {
        acc[r_base + 0][0] = hix2_v6_sdot4(av.x, bv.x, 0);
        acc[r_base + 0][1] = hix2_v6_sdot4(av.x, bv.y, 0);
        acc[r_base + 0][2] = hix2_v6_sdot4(av.x, bv.z, 0);
        acc[r_base + 0][3] = hix2_v6_sdot4(av.x, bv.w, 0);
        acc[r_base + 1][0] = hix2_v6_sdot4(av.y, bv.x, 0);
        acc[r_base + 1][1] = hix2_v6_sdot4(av.y, bv.y, 0);
        acc[r_base + 1][2] = hix2_v6_sdot4(av.y, bv.z, 0);
        acc[r_base + 1][3] = hix2_v6_sdot4(av.y, bv.w, 0);
        acc[r_base + 2][0] = hix2_v6_sdot4(av.z, bv.x, 0);
        acc[r_base + 2][1] = hix2_v6_sdot4(av.z, bv.y, 0);
        acc[r_base + 2][2] = hix2_v6_sdot4(av.z, bv.z, 0);
        acc[r_base + 2][3] = hix2_v6_sdot4(av.z, bv.w, 0);
        acc[r_base + 3][0] = hix2_v6_sdot4(av.w, bv.x, 0);
        acc[r_base + 3][1] = hix2_v6_sdot4(av.w, bv.y, 0);
        acc[r_base + 3][2] = hix2_v6_sdot4(av.w, bv.z, 0);
        acc[r_base + 3][3] = hix2_v6_sdot4(av.w, bv.w, 0);
    };

    auto run_sdot_chunk_16_hybrid = [&](int32_t (&acc)[8][4], uint4 av, uint32_t c0, auto zero_tag, bool zero_rt = true) __attribute__((always_inline)) {
        constexpr bool kZeroInit = decltype(zero_tag)::value;
        const uint32_t m_hi = static_cast<uint32_t>(wave) * 8u + 4u;
        auto step_kp = [&](uint32_t vword, uint32_t aseg_u, uint32_t kw, auto ztag) __attribute__((always_inline)) {
            const uint32_t sa_hi = m_hi ^ ((kw & 12u) << 1);
            const uint4 bv = *reinterpret_cast<const uint4*>(&lds_w[kw][c0]);
            const uint4 av_hi = *reinterpret_cast<const uint4*>(&s_a[kw][sa_hi]);
            uint32_t a_lo[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                a_lo[r] = hix2_readfirst_u32(static_cast<uint32_t>(__builtin_amdgcn_readlane(
                    static_cast<int>(vword), static_cast<int>((static_cast<uint32_t>(r) << 2) | aseg_u))));
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if constexpr (decltype(ztag)::value) {
                    acc[r][0] = hix2_v6_sdot4(a_lo[r], bv.x, 0);
                    acc[r][1] = hix2_v6_sdot4(a_lo[r], bv.y, 0);
                    acc[r][2] = hix2_v6_sdot4(a_lo[r], bv.z, 0);
                    acc[r][3] = hix2_v6_sdot4(a_lo[r], bv.w, 0);
                } else {
                    acc[r][0] = hix2_v6_sdot4(a_lo[r], bv.x, acc[r][0]);
                    acc[r][1] = hix2_v6_sdot4(a_lo[r], bv.y, acc[r][1]);
                    acc[r][2] = hix2_v6_sdot4(a_lo[r], bv.z, acc[r][2]);
                    acc[r][3] = hix2_v6_sdot4(a_lo[r], bv.w, acc[r][3]);
                }
            }
            if constexpr (decltype(ztag)::value) {
                sdot4_4x4_zero(acc, 4, bv, av_hi);
            } else {
                sdot4_4x4(acc, 4, bv, av_hi);
            }
        };
        #pragma unroll
        for (int aseg = 0; aseg < 4; ++aseg) {
            const uint32_t aseg_u = static_cast<uint32_t>(aseg);
            const uint32_t kw = aseg_u * 4u;
            if constexpr (kZeroInit) {
                if (aseg == 0) {
                    if (zero_rt) step_kp(av.x, aseg_u, kw + 0u, V6TrueTag{});
                    else step_kp(av.x, aseg_u, kw + 0u, V6FalseTag{});
                } else {
                    step_kp(av.x, aseg_u, kw + 0u, V6FalseTag{});
                }
            } else {
                step_kp(av.x, aseg_u, kw + 0u, V6FalseTag{});
            }
            step_kp(av.y, aseg_u, kw + 1u, V6FalseTag{});
            step_kp(av.z, aseg_u, kw + 2u, V6FalseTag{});
            step_kp(av.w, aseg_u, kw + 3u, V6FalseTag{});
        }
    };

    auto run_sdot_chunk_4_tail = [&](int k_words, int32_t (&acc)[8][4]) __attribute__((always_inline)) {
        if (k_words <= 0) return;
        uint32_t ln = lane;
        asm volatile("" : "+v"(ln));
        const uint32_t m_base0 = static_cast<uint32_t>(wave) * 8u;
        const uint32_t c0 = ln * 4u;
        #pragma nounroll
        for (int kp = 0; kp < k_words; ++kp) {
            const uint32_t kp_u = static_cast<uint32_t>(kp);
            const uint32_t sa0 = m_base0 ^ ((kp_u & 12u) << 1);
            const uint32_t sa1 = sa0 + 4u;
            const uint4 av0 = *reinterpret_cast<const uint4*>(&s_a[kp_u][sa0]);
            const uint4 av1 = *reinterpret_cast<const uint4*>(&s_a[kp_u][sa1]);
            const uint4 b0 = *reinterpret_cast<const uint4*>(&lds_w[kp_u][c0]);
            sdot4_4x4(acc, 0, b0, av0);
            sdot4_4x4(acc, 4, b0, av1);
        }
    };

    G_CPTR(uint16_t) __restrict__ blk_scale = has_blk_scale ? reinterpret_cast<G_CPTR(uint16_t) __restrict__>(desc->blk_scale_va) : nullptr;
    const size_t n_bk = static_cast<size_t>(n_blk_k);
    const bool bs_full_tile = (hix2_readfirst_u32(static_cast<uint32_t>(
        (rt_base * 16 + 128 <= total_rows) ? 1u : 0u)) != 0u);
    auto apply_blk_scale_tagged = [&](int kt_base, int32_t (&acc)[8][4], auto full_bs_tag) __attribute__((always_inline)) {
        constexpr bool kFullBs = decltype(full_bs_tag)::value;
        uint32_t ln_bs_pre = lane;
        asm volatile("" : "+v"(ln_bs_pre));
        const uint32_t bs_col_off = ln_bs_pre * 4u;
        const int bs_row_my = rt_base * 16 + static_cast<int>(bs_col_off);
        const int blk_idx = (tiles_per_blk == 8) ? (kt_base >> 3)
            : ((tiles_per_blk == 4) ? (kt_base >> 2) : hix2_v6_div_blk(kt_base, tiles_per_blk));
        G_CPTR(uint16_t) __restrict__ bs_p = blk_scale + static_cast<size_t>(bs_row_my) * n_bk + blk_idx;
        uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
        if constexpr (kFullBs) {
            k0 = static_cast<uint32_t>(bs_p[0]);
            k1 = static_cast<uint32_t>(bs_p[n_bk]);
            k2 = static_cast<uint32_t>(bs_p[2ull * n_bk]);
            k3 = static_cast<uint32_t>(bs_p[3ull * n_bk]);
        } else {
            k0 = (bs_row_my + 0 < total_rows) ? static_cast<uint32_t>(bs_p[0]) : 0u;
            k1 = (bs_row_my + 1 < total_rows) ? static_cast<uint32_t>(bs_p[n_bk]) : 0u;
            k2 = (bs_row_my + 2 < total_rows) ? static_cast<uint32_t>(bs_p[2ull * n_bk]) : 0u;
            k3 = (bs_row_my + 3 < total_rows) ? static_cast<uint32_t>(bs_p[3ull * n_bk]) : 0u;
        }
        const float f0 = hix2_h_bits2f(static_cast<uint16_t>(k0));
        const float f1 = hix2_h_bits2f(static_cast<uint16_t>(k1));
        const float f2 = hix2_h_bits2f(static_cast<uint16_t>(k2));
        const float f3 = hix2_h_bits2f(static_cast<uint16_t>(k3));
        #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            out.f[mi][0] += static_cast<float>(acc[mi][0]) * f0;
            out.f[mi][1] += static_cast<float>(acc[mi][1]) * f1;
            out.f[mi][2] += static_cast<float>(acc[mi][2]) * f2;
            out.f[mi][3] += static_cast<float>(acc[mi][3]) * f3;
        }
    };

    auto apply_blk_scale_lds = [&](int32_t (&acc)[8][4]) __attribute__((always_inline)) {
        uint32_t ln_bs = lane;
        asm volatile("" : "+v"(ln_bs));
        const uint32_t c0_bs = ln_bs * 4u;
        const float4 fa = *reinterpret_cast<const float4*>(&sh_bs[c0_bs]);
        #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            out.f[mi][0] += static_cast<float>(acc[mi][0]) * fa.x;
            out.f[mi][1] += static_cast<float>(acc[mi][1]) * fa.y;
            out.f[mi][2] += static_cast<float>(acc[mi][2]) * fa.z;
            out.f[mi][3] += static_cast<float>(acc[mi][3]) * fa.w;
        }
    };

    auto exec_step_tail = [&](int kt_base, int n_tiles_cur, auto blk_tag) __attribute__((always_inline)) {
        if (!w_act) return;
        if constexpr (decltype(blk_tag)::value) {
            int32_t acc_blk[8][4];
            #pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) acc_blk[mi][ni] = 0;
            }
            run_sdot_chunk_4_tail(n_tiles_cur * 4, acc_blk);
            if (bs_full_tile) {
                apply_blk_scale_tagged(kt_base, acc_blk, V6TrueTag{});
            } else {
                apply_blk_scale_tagged(kt_base, acc_blk, V6FalseTag{});
            }
        } else {
            run_sdot_chunk_4_tail(n_tiles_cur * 4, out.i);
        }
    };

    const size_t bs_tid_stride = has_blk_scale ? (static_cast<size_t>(rt_base * 16 + tid) * n_bk) : 0ull;

    if constexpr (IS_PLAIN8_SOA) {
        const bool vec4_ok = (hix2_readfirst_u32(
            (((reinterpret_cast<uintptr_t>(codes) & 15ull) == 0ull) && ((n_kt & 3) == 0)) ? 1u : 0u) != 0u);
        G_CPTR(uint32_t) rt_code_base = codes + static_cast<size_t>(rt_w0) * 64ull * static_cast<size_t>(n_kt);
        const uint32_t n_kt_u = static_cast<uint32_t>(n_kt);

        auto load_plain8_regs_4 = [&](int kt_base, int n_tiles_load, v4u32& v00, v4u32& v01, v4u32& v10, v4u32& v11) __attribute__((always_inline)) {
            uint32_t ln = lane;
            asm volatile("" : "+v"(ln));
            const uint32_t iter_stride = 32u * n_kt_u;
            const uint32_t rt_stride = 64u * n_kt_u;
            G_CPTR(uint32_t) base0 = rt_code_base + ln * n_kt_u + static_cast<uint32_t>(kt_base);
            G_CPTR(uint32_t) base1 = base0 + rt_stride;
            auto load_part = [&](G_CPTR(uint32_t) ptr) __attribute__((always_inline)) -> v4u32 {
                return v4u32{
                    (0 < n_tiles_load) ? ptr[0] : 0u,
                    (1 < n_tiles_load) ? ptr[1] : 0u,
                    (2 < n_tiles_load) ? ptr[2] : 0u,
                    (3 < n_tiles_load) ? ptr[3] : 0u};
            };
            if (w_live0) {
                v00 = load_part(base0);
                v01 = load_part(base0 + iter_stride);
            } else {
                v00 = v4u32{0u, 0u, 0u, 0u};
                v01 = v4u32{0u, 0u, 0u, 0u};
            }
            if (w_live1) {
                v10 = load_part(base1);
                v11 = load_part(base1 + iter_stride);
            } else {
                v10 = v4u32{0u, 0u, 0u, 0u};
                v11 = v4u32{0u, 0u, 0u, 0u};
            }
        };
        auto load_plain8_rt_vec4 = [&](int kt_base, uint32_t rt_idx,
                                       v4u32& va0, v4u32& vb0, v4u32& va1, v4u32& vb1) __attribute__((always_inline)) {
            uint32_t ln = lane;
            asm volatile("" : "+v"(ln));
            const uint32_t iter_stride = 32u * n_kt_u;
            const uint32_t rt_stride = 64u * n_kt_u;
            G_CPTR(uint32_t) __restrict__ base = rt_code_base + rt_idx * rt_stride + ln * n_kt_u + static_cast<uint32_t>(kt_base);
            va0 = *reinterpret_cast<G_CPTR(v4u32) __restrict__>(base);
            vb0 = *reinterpret_cast<G_CPTR(v4u32) __restrict__>(base + 4);
            va1 = *reinterpret_cast<G_CPTR(v4u32) __restrict__>(base + iter_stride);
            vb1 = *reinterpret_cast<G_CPTR(v4u32) __restrict__>(base + iter_stride + 4);
        };
        auto store_plain8_regs_4_fast = [&](v4u32 v00, v4u32 v01, v4u32 v10, v4u32 v11) __attribute__((always_inline)) {
            uint32_t ln = lane;
            asm volatile("" : "+v"(ln));
            const int row0 = wave * 32 + static_cast<int>(ln >> 2);
            const int row1 = row0 + 8;
            const int row2 = row0 + 16;
            const int row3 = row0 + 24;
            const int kw_in = static_cast<int>(ln & 3u);
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                lds_w[t * 4 + kw_in][row0] = v00[t];
                lds_w[t * 4 + kw_in][row1] = v01[t];
                lds_w[t * 4 + kw_in][row2] = v10[t];
                lds_w[t * 4 + kw_in][row3] = v11[t];
            }
        };
        if (n_kt > 0) {
            if (cta_all_a && cta_all_w && bs_full_tile && vec4_ok && (!has_blk_scale || tiles_per_blk >= 8)) {
                const int full_kt = (n_kt / 8) * 8;
                auto run_plain8_fast = [&](auto blk_tag) __attribute__((always_inline)) {
                    constexpr bool kHasBlk = decltype(blk_tag)::value;
                    if (full_kt > 0) {
                        uint32_t ln_c0 = lane;
                        asm volatile("" : "+v"(ln_c0));
                        const uint32_t c0_fast = ln_c0 * 4u;
                        uint4 p_av0, p_av1;
                        v4u32 p_v00a, p_v00b, p_v01a, p_v01b, p_v10a, p_v10b, p_v11a, p_v11b;
                        uint16_t p_bs = 0u;
                        if constexpr (kHasBlk) {
                            p_bs = blk_scale[bs_tid_stride];
                        }
                        load_a_regs_4_fast(0, p_av0);
                        load_a_regs_4_fast(4, p_av1);
                        load_plain8_rt_vec4(0, 0u, p_v00a, p_v00b, p_v01a, p_v01b);
                        load_plain8_rt_vec4(0, 1u, p_v10a, p_v10b, p_v11a, p_v11b);

                        #pragma nounroll
                        for (int kt_base = 0; kt_base < full_kt; kt_base += 8) {
                            if (kt_base > 0) v6_lds_barrier();
                            const uint4 cur_av0 = p_av0;
                            const uint4 cur_av1 = p_av1;
                            const v4u32 sub1_00 = p_v00b, sub1_01 = p_v01b, sub1_10 = p_v10b, sub1_11 = p_v11b;
                            store_a_hybrid_4(cur_av0);
                            store_plain8_regs_4_fast(p_v00a, p_v01a, p_v10a, p_v11a);
                            if constexpr (kHasBlk) {
                                sh_bs[tid] = hix2_h_bits2f(p_bs);
                            }
                            v6_lds_barrier();
                            int32_t acc_blk[8][4];
                            if (w_act) {
                                if constexpr (kHasBlk) {
                                    run_sdot_chunk_16_hybrid(acc_blk, cur_av0, c0_fast, V6TrueTag{}, true);
                                } else {
                                    run_sdot_chunk_16_hybrid(out.i, cur_av0, c0_fast, V6FalseTag{}, false);
                                }
                            }
                            v6_lds_barrier();
                            store_a_hybrid_4(cur_av1);
                            store_plain8_regs_4_fast(sub1_00, sub1_01, sub1_10, sub1_11);
                            v6_lds_barrier();
                            const int next_kt = kt_base + 8;
                            if (next_kt < full_kt) {
                                load_plain8_rt_vec4(next_kt, 0u, p_v00a, p_v00b, p_v01a, p_v01b);
                                load_plain8_rt_vec4(next_kt, 1u, p_v10a, p_v10b, p_v11a, p_v11b);
                                if constexpr (kHasBlk) {
                                    const int next_blk_idx = (tiles_per_blk == 8) ? (next_kt >> 3) : hix2_v6_div_blk(next_kt, tiles_per_blk);
                                    p_bs = blk_scale[bs_tid_stride + static_cast<size_t>(next_blk_idx)];
                                }
                            }
                            if (w_act) {
                                if constexpr (kHasBlk) {
                                    run_sdot_chunk_16_hybrid(acc_blk, cur_av1, c0_fast, V6FalseTag{}, false);
                                    apply_blk_scale_lds(acc_blk);
                                } else {
                                    run_sdot_chunk_16_hybrid(out.i, cur_av1, c0_fast, V6FalseTag{}, false);
                                }
                            }
                            if (next_kt < full_kt) {
                                load_a_regs_4_fast(next_kt, p_av0);
                                load_a_regs_4_fast(next_kt + 4, p_av1);
                            }
                        }
                    }
                    const int rem_total = n_kt - full_kt;
                    if (rem_total > 0) {
                        for (int rem_off = full_kt; rem_off < n_kt; rem_off += 4) {
                            if (rem_off > 0) v6_lds_barrier();
                            const int rem_n = (n_kt - rem_off < 4) ? (n_kt - rem_off) : 4;
                            uint4 t_av;
                            v4u32 t_v00, t_v01, t_v10, t_v11;
                            load_a_regs_4(rem_off, rem_n, t_av);
                            load_plain8_regs_4(rem_off, rem_n, t_v00, t_v01, t_v10, t_v11);
                            store_a_regs_4_all(t_av);
                            store_plain8_regs_4_fast(t_v00, t_v01, t_v10, t_v11);
                            v6_lds_barrier();
                            exec_step_tail(rem_off, rem_n, blk_tag);
                        }
                    }
                };
                if (has_blk_scale) {
                    run_plain8_fast(V6TrueTag{});
                } else {
                    run_plain8_fast(V6FalseTag{});
                }
            } else {
                const int step_kt = (has_blk_scale && tiles_per_blk < 4) ? tiles_per_blk : 4;
                #pragma nounroll
                for (int kt_base = 0; kt_base < n_kt; kt_base += step_kt) {
                    if (kt_base > 0) v6_lds_barrier();
                    const int cur_n = (n_kt - kt_base < step_kt) ? (n_kt - kt_base) : step_kt;
                    uint4 av;
                    v4u32 v00, v01, v10, v11;
                    load_a_regs_4(kt_base, cur_n, av);
                    load_plain8_regs_4(kt_base, cur_n, v00, v01, v10, v11);
                    store_a_regs_4_all(av);
                    store_plain8_regs_4_fast(v00, v01, v10, v11);
                    v6_lds_barrier();
                    if (has_blk_scale) exec_step_tail(kt_base, cur_n, V6TrueTag{});
                    else exec_step_tail(kt_base, cur_n, V6FalseTag{});
                }
            }
        }
    } else {
        if (!has_cb3) {
            if (tid < 96) {
                const uint32_t ln = static_cast<uint32_t>(tid & 31);
                V6Pre20_18 pre; pre.init(ln);
                if (tid < 32) sh_ntoff[tid] = pre.p9_addr;
                else if (tid < 64) sh_ntoff[tid] = pre.p18_addr;
                else sh_ntoff[tid] = pre.p_sh;
            }
            for (int r_i = 0; r_i < 2; ++r_i) {
                const bool r_live = (r_i == 0) ? w_live0 : w_live1;
                const int r_rt = (r_i == 0) ? rt_w0 : rt_w1;
                if (r_live) {
                    for (int kt = static_cast<int>(lane); kt < n_kt; kt += 32) {
                        const uint8_t cid_c = tile_cid[r_rt * n_kt + kt];
                        if (cid_c != 20u && cid_c != 18u) {
                            atomicAnd(&sh_all_fast, 0u);
                            atomicAnd(&sh_all_alt55, 0u);
                        } else if (cid_c != (((kt & 1) == 0) ? 20u : 18u)) {
                            atomicAnd(&sh_all_alt55, 0u);
                        }
                    }
                }
            }
            v6_lds_barrier();
        } else {
            if (tid == 0) {
                sh_all_fast = 0u;
                sh_all_alt55 = 0u;
            }
            v6_lds_barrier();
        }
        const bool cta_all_fast = (!has_cb3) && (hix2_readfirst_u32(sh_all_fast) != 0u);
        const bool cta_all_alt55 = cta_all_fast && (hix2_readfirst_u32(sh_all_alt55) != 0u);

        const uint64_t codes_va_raw = reinterpret_cast<uint64_t>(codes);
        const uint64_t codes_va_s =
            static_cast<uint64_t>(hix2_readfirst_u32(static_cast<uint32_t>(codes_va_raw))) |
            (static_cast<uint64_t>(hix2_readfirst_u32(static_cast<uint32_t>(codes_va_raw >> 32))) << 32);
        const uint64_t tile_off_va_s =
            static_cast<uint64_t>(hix2_readfirst_u32(static_cast<uint32_t>(desc->tile_off_va))) |
            (static_cast<uint64_t>(hix2_readfirst_u32(static_cast<uint32_t>(desc->tile_off_va >> 32))) << 32);
        const __attribute__((address_space(4))) uint32_t* __restrict__ rt_tile_off_s0 =
            reinterpret_cast<const __attribute__((address_space(4))) uint32_t*>(tile_off_va_s) +
            static_cast<size_t>(rt_w0) * static_cast<size_t>(n_kt);
        const __attribute__((address_space(4))) uint32_t* __restrict__ rt_tile_off_s1 =
            rt_tile_off_s0 + static_cast<size_t>(n_kt);

        auto load_tp_sload = [&](int kt_base, uint32_t (&to_out)[8]) __attribute__((always_inline)) {
            const uint32_t kt_u = hix2_readfirst_u32(static_cast<uint32_t>(kt_base));
            const __attribute__((address_space(4))) uint32_t* __restrict__ tp0 = rt_tile_off_s0 + kt_u;
            const __attribute__((address_space(4))) uint32_t* __restrict__ tp1 = rt_tile_off_s1 + kt_u;
            #pragma unroll
            for (int t = 0; t < 4; ++t) to_out[t] = hix2_readfirst_u32(tp0[t]);
            #pragma unroll
            for (int t = 0; t < 4; ++t) to_out[4 + t] = hix2_readfirst_u32(tp1[t]);
        };

        uint32_t ln_w_hoist = lane;
        asm volatile("" : "+v"(ln_w_hoist));
        const uint32_t boff26_hoist = (ln_w_hoist < 26u) ? (ln_w_hoist * 4u) : 0u;
        const uint32_t boff30_hoist = (ln_w_hoist < 30u) ? (ln_w_hoist * 4u) : 0u;
        auto load_w_8_from_to = [&](const uint32_t (&to_in)[8], uint32_t is20_byte, auto alt55_tag,
                                    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3,
                                    uint32_t& w4, uint32_t& w5, uint32_t& w6, uint32_t& w7) __attribute__((always_inline)) {
            const uint32_t boff26 = boff26_hoist;
            const uint32_t boff30 = boff30_hoist;
            auto gload_s = [&](uint32_t off, uint32_t boff, uint32_t& out_w) __attribute__((always_inline)) {
                const uint64_t base = codes_va_s + static_cast<uint64_t>(off) * 4ull;
                asm("global_load_dword %0, %1, %2" : "=v"(out_w) : "v"(boff), "s"(base));
            };
            if constexpr (decltype(alt55_tag)::value) {
                gload_s(to_in[0], boff26, w0);
                gload_s(to_in[1], boff30, w1);
                gload_s(to_in[2], boff26, w2);
                gload_s(to_in[3], boff30, w3);
                gload_s(to_in[4], boff26, w4);
                gload_s(to_in[5], boff30, w5);
                gload_s(to_in[6], boff26, w6);
                gload_s(to_in[7], boff30, w7);
            } else {
                const uint32_t is20_s = hix2_readfirst_u32(is20_byte);
                if (is20_s == 0xFFu) {
                    gload_s(to_in[0], boff26, w0);
                    gload_s(to_in[1], boff26, w1);
                    gload_s(to_in[2], boff26, w2);
                    gload_s(to_in[3], boff26, w3);
                    gload_s(to_in[4], boff26, w4);
                    gload_s(to_in[5], boff26, w5);
                    gload_s(to_in[6], boff26, w6);
                    gload_s(to_in[7], boff26, w7);
                } else if (is20_s == 0x00u) {
                    gload_s(to_in[0], boff30, w0);
                    gload_s(to_in[1], boff30, w1);
                    gload_s(to_in[2], boff30, w2);
                    gload_s(to_in[3], boff30, w3);
                    gload_s(to_in[4], boff30, w4);
                    gload_s(to_in[5], boff30, w5);
                    gload_s(to_in[6], boff30, w6);
                    gload_s(to_in[7], boff30, w7);
                } else {
                    gload_s(to_in[0], ((is20_s & 1u) != 0u) ? boff26 : boff30, w0);
                    gload_s(to_in[1], ((is20_s & 2u) != 0u) ? boff26 : boff30, w1);
                    gload_s(to_in[2], ((is20_s & 4u) != 0u) ? boff26 : boff30, w2);
                    gload_s(to_in[3], ((is20_s & 8u) != 0u) ? boff26 : boff30, w3);
                    gload_s(to_in[4], ((is20_s & 16u) != 0u) ? boff26 : boff30, w4);
                    gload_s(to_in[5], ((is20_s & 32u) != 0u) ? boff26 : boff30, w5);
                    gload_s(to_in[6], ((is20_s & 64u) != 0u) ? boff26 : boff30, w6);
                    gload_s(to_in[7], ((is20_s & 128u) != 0u) ? boff26 : boff30, w7);
                }
            }
        };

        auto decode_w_fast_8_alt55 = [&](const V6Pre20_18& pre_ns, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
                                         uint32_t w4, uint32_t w5, uint32_t w6, uint32_t w7) __attribute__((always_inline)) {
            uint32_t ln_d = lane;
            asm volatile("" : "+v"(ln_d));
            const int dec_row_0 = wave * 32 + static_cast<int>(ln_d >> 1);
            const int dec_row_1 = dec_row_0 + 16;
            const int dec_kw_lane = static_cast<int>((ln_d & 1u) * 2u);
            const bool dec_h = (ln_d & 1u) != 0u;
            const uint32_t dec_k0 = dec_h ? 0xBE79B1u : 0x9C08B7u;
            const uint32_t dec_k1 = dec_h ? 0x93FDEDu : 0x21C301u;
            const uint32_t l1 = kHix2V6Cid20Lut[1];
            const uint32_t l3 = kHix2V6Cid20Lut[3];
            const uint32_t l5 = kHix2V6Cid20Lut[5];
            const uint32_t l7 = kHix2V6Cid20Lut[7];
            const uint32_t a1 = kHix2V6Cid18Lut[1];
            const uint32_t b1 = kHix2V6Cid18Lut[3];
            auto dec_only = [&](bool is20, uint32_t wa, uint32_t wb, uint32_t fr, uint32_t& q0, uint32_t& q1) __attribute__((always_inline)) {
                pre_ns.decode_from_shfl_luts(is20, wa, wb, fr, dec_k0, dec_k1, l1, l3, l5, l7, a1, b1, q0, q1);
            };
            auto store_q = [&](int kt_loc, uint32_t q0, uint32_t q1) __attribute__((always_inline)) {
                const int kw0 = (kt_loc & 3) * 4 + dec_kw_lane;
                const int r = (kt_loc < 4) ? dec_row_0 : dec_row_1;
                lds_w[kw0 + 0][r] = q0;
                lds_w[kw0 + 1][r] = q1;
            };
            uint32_t wa0, wb0, fr0, wa1, wb1, fr1, wa2, wb2, fr2;
            uint32_t q0a, q1a, q0b, q1b;
            pre_ns.shfl_single(true, w0, wa0, wb0, fr0);
            pre_ns.shfl_single(false, w1, wa1, wb1, fr1);
            pre_ns.shfl_single(true, w2, wa2, wb2, fr2);
            dec_only(true, wa0, wb0, fr0, q0a, q1a);
            pre_ns.shfl_single(false, w3, wa0, wb0, fr0);
            dec_only(false, wa1, wb1, fr1, q0b, q1b);
            pre_ns.shfl_single(true, w4, wa1, wb1, fr1);
            store_q(0, q0a, q1a);
            store_q(1, q0b, q1b);
            dec_only(true, wa2, wb2, fr2, q0a, q1a);
            pre_ns.shfl_single(false, w5, wa2, wb2, fr2);
            dec_only(false, wa0, wb0, fr0, q0b, q1b);
            pre_ns.shfl_single(true, w6, wa0, wb0, fr0);
            store_q(2, q0a, q1a);
            store_q(3, q0b, q1b);
            dec_only(true, wa1, wb1, fr1, q0a, q1a);
            pre_ns.shfl_single(false, w7, wa1, wb1, fr1);
            dec_only(false, wa2, wb2, fr2, q0b, q1b);
            store_q(4, q0a, q1a);
            store_q(5, q0b, q1b);
            dec_only(true, wa0, wb0, fr0, q0a, q1a);
            dec_only(false, wa1, wb1, fr1, q0b, q1b);
            store_q(6, q0a, q1a);
            store_q(7, q0b, q1b);
        };

        auto decode_w_fast_8_dyn = [&](const V6Pre20_18& pre_ns, uint32_t is20_byte, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
                                       uint32_t w4, uint32_t w5, uint32_t w6, uint32_t w7) __attribute__((always_inline)) {
            uint32_t ln_d = lane;
            asm volatile("" : "+v"(ln_d));
            const int dec_row_0 = wave * 32 + static_cast<int>(ln_d >> 1);
            const int dec_row_1 = dec_row_0 + 16;
            const int dec_kw_lane = static_cast<int>((ln_d & 1u) * 2u);
            const bool dec_h = (ln_d & 1u) != 0u;
            const uint32_t dec_k0 = dec_h ? 0xBE79B1u : 0x9C08B7u;
            const uint32_t dec_k1 = dec_h ? 0x93FDEDu : 0x21C301u;
            const uint32_t l1 = kHix2V6Cid20Lut[1];
            const uint32_t l3 = kHix2V6Cid20Lut[3];
            const uint32_t l5 = kHix2V6Cid20Lut[5];
            const uint32_t l7 = kHix2V6Cid20Lut[7];
            const uint32_t a1 = kHix2V6Cid18Lut[1];
            const uint32_t b1 = kHix2V6Cid18Lut[3];
            const uint32_t m_s = hix2_readfirst_u32(is20_byte);
            auto dec_only = [&](bool is20, uint32_t wa, uint32_t wb, uint32_t fr, uint32_t& q0, uint32_t& q1) __attribute__((always_inline)) {
                pre_ns.decode_from_shfl_luts(is20, wa, wb, fr, dec_k0, dec_k1, l1, l3, l5, l7, a1, b1, q0, q1);
            };
            auto store_q = [&](int kt_loc, uint32_t q0, uint32_t q1) __attribute__((always_inline)) {
                const int kw0 = (kt_loc & 3) * 4 + dec_kw_lane;
                const int r = (kt_loc < 4) ? dec_row_0 : dec_row_1;
                lds_w[kw0 + 0][r] = q0;
                lds_w[kw0 + 1][r] = q1;
            };
            auto dec_pipe8 = [&](auto f_fn) __attribute__((always_inline)) {
                uint32_t wa0, wb0, fr0, wa1, wb1, fr1, wa2, wb2, fr2;
                uint32_t q0a, q1a, q0b, q1b;
                pre_ns.shfl_single(f_fn(0), w0, wa0, wb0, fr0);
                pre_ns.shfl_single(f_fn(1), w1, wa1, wb1, fr1);
                pre_ns.shfl_single(f_fn(2), w2, wa2, wb2, fr2);
                dec_only(f_fn(0), wa0, wb0, fr0, q0a, q1a);
                pre_ns.shfl_single(f_fn(3), w3, wa0, wb0, fr0);
                dec_only(f_fn(1), wa1, wb1, fr1, q0b, q1b);
                pre_ns.shfl_single(f_fn(4), w4, wa1, wb1, fr1);
                store_q(0, q0a, q1a);
                store_q(1, q0b, q1b);
                dec_only(f_fn(2), wa2, wb2, fr2, q0a, q1a);
                pre_ns.shfl_single(f_fn(5), w5, wa2, wb2, fr2);
                dec_only(f_fn(3), wa0, wb0, fr0, q0b, q1b);
                pre_ns.shfl_single(f_fn(6), w6, wa0, wb0, fr0);
                store_q(2, q0a, q1a);
                store_q(3, q0b, q1b);
                dec_only(f_fn(4), wa1, wb1, fr1, q0a, q1a);
                pre_ns.shfl_single(f_fn(7), w7, wa1, wb1, fr1);
                dec_only(f_fn(5), wa2, wb2, fr2, q0b, q1b);
                store_q(4, q0a, q1a);
                store_q(5, q0b, q1b);
                dec_only(f_fn(6), wa0, wb0, fr0, q0a, q1a);
                dec_only(f_fn(7), wa1, wb1, fr1, q0b, q1b);
                store_q(6, q0a, q1a);
                store_q(7, q0b, q1b);
            };
            if (m_s == 0xFFu) {
                dec_pipe8([](int) { return true; });
            } else if (m_s == 0x00u) {
                dec_pipe8([](int) { return false; });
            } else {
                #pragma nounroll
                for (int k = 0; k < 8; ++k) {
                    const uint32_t wl = (k == 0) ? w0 : ((k == 1) ? w1 : ((k == 2) ? w2 : ((k == 3) ? w3 :
                                        ((k == 4) ? w4 : ((k == 5) ? w5 : ((k == 6) ? w6 : w7))))));
                    const bool f = ((m_s >> k) & 1u) != 0u;
                    uint32_t wa, wb, fr, q0, q1;
                    pre_ns.shfl_single(f, wl, wa, wb, fr);
                    dec_only(f, wa, wb, fr, q0, q1);
                    store_q(k, q0, q1);
                }
            }
        };

        auto decode_w_generic_4 = [&](int n_tiles_load, int kt_base) __attribute__((always_inline)) {
            const int dec_row_0 = wave * 32 + static_cast<int>(lane >> 1);
            const int dec_kw_lane = static_cast<int>((lane & 1u) * 2u);
            for (int r_i = 0; r_i < 2; ++r_i) {
                const bool r_live = (r_i == 0) ? w_live0 : w_live1;
                const int r_rt = (r_i == 0) ? rt_w0 : rt_w1;
                const int row = dec_row_0 + r_i * 16;
                if (r_live) {
                    const int chunk_base = kt_base & ~31;
                    uint32_t toff32 = 0u, tcid32 = 0u;
                    if (chunk_base + static_cast<int>(lane) < n_kt) {
                        const int tid_tile = r_rt * n_kt + chunk_base + static_cast<int>(lane);
                        toff32 = tile_off[tid_tile];
                        tcid32 = static_cast<uint32_t>(tile_cid[tid_tile]);
                    }
                    const int kb_in = kt_base & 31;
                    v6_coop_decode_batch4<false, 4>(
                        desc, codes, has_cb3, lane, toff32, tcid32, kb_in, n_tiles_load,
                        [&](int t, uint32_t q0, uint32_t q1) __attribute__((always_inline)) {
                            const int kw0 = t * 4 + dec_kw_lane;
                            lds_w[kw0 + 0][row] = q0;
                            lds_w[kw0 + 1][row] = q1;
                        });
                } else {
                    #pragma unroll
                    for (int t = 0; t < n_tiles_load; ++t) {
                        const int kw0 = t * 4 + dec_kw_lane;
                        lds_w[kw0 + 0][row] = 0u;
                        lds_w[kw0 + 1][row] = 0u;
                    }
                }
            }
        };

        if (n_kt > 0) {
            if (cta_all_a && cta_all_w && bs_full_tile && cta_all_fast && (!has_blk_scale || tiles_per_blk >= 4)) {
                const int full_kt = (n_kt / 4) * 4;
                auto run_non_soa_fast = [&](auto blk_tag) __attribute__((always_inline)) {
                    constexpr bool kHasBlk = decltype(blk_tag)::value;
                    V6Pre20_18 pre_hoisted;
                    {
                        uint32_t ln_ph = lane;
                        asm volatile("" : "+v"(ln_ph));
                        pre_hoisted.p9_addr = sh_ntoff[ln_ph];
                        pre_hoisted.p18_addr = sh_ntoff[32u + ln_ph];
                        pre_hoisted.p_sh = sh_ntoff[64u + ln_ph];
                    }
                    if (full_kt > 0) {
                        uint32_t ln_c0 = lane;
                        asm volatile("" : "+v"(ln_c0));
                        const uint32_t c0_fast = ln_c0 * 4u;
                        uint4 p_av;
                        uint32_t p_w0, p_w1, p_w2, p_w3, p_w4, p_w5, p_w6, p_w7;
                        uint16_t p_bs = 0u;
                        uint32_t cur_to[8];
                        uint32_t is20_0 = 0u, is20_1 = 0u;
                        uint32_t is20_byte = 0x55u;
                        load_tp_sload(0, cur_to);
                        if constexpr (kHasBlk) {
                            p_bs = blk_scale[bs_tid_stride];
                        }
                        load_a_regs_4_fast(0, p_av);
                        if (!cta_all_alt55) {
                            const uint32_t tc0 = (static_cast<int>(lane) < n_kt)
                                ? static_cast<uint32_t>(tile_cid[rt_w0 * n_kt + static_cast<int>(lane)]) : 0u;
                            const uint32_t tc1 = (static_cast<int>(lane) < n_kt)
                                ? static_cast<uint32_t>(tile_cid[rt_w1 * n_kt + static_cast<int>(lane)]) : 0u;
                            is20_0 = hix2_readfirst_u32(__ballot(tc0 == 20u));
                            is20_1 = hix2_readfirst_u32(__ballot(tc1 == 20u));
                            is20_byte = (is20_0 & 0xFu) | ((is20_1 & 0xFu) << 4);
                        }
                        if (cta_all_alt55) {
                            load_w_8_from_to(cur_to, 0x55u, V6TrueTag{}, p_w0, p_w1, p_w2, p_w3, p_w4, p_w5, p_w6, p_w7);
                        } else {
                            load_w_8_from_to(cur_to, is20_byte, V6FalseTag{}, p_w0, p_w1, p_w2, p_w3, p_w4, p_w5, p_w6, p_w7);
                        }

                        #pragma nounroll
                        for (int kt_base = 0; kt_base < full_kt; kt_base += 4) {
                            if (kt_base > 0) v6_lds_barrier();
                            const int next_kt = kt_base + 4;
                            const uint4 cur_av = p_av;
                            store_a_hybrid_4(cur_av);
                            if constexpr (kHasBlk) {
                                sh_bs[tid] = hix2_h_bits2f(p_bs);
                            }
                            uint32_t next_to[8];
                            if (next_kt < full_kt) {
                                load_tp_sload(next_kt, next_to);
                                load_a_regs_4_fast(next_kt, p_av);
                                if constexpr (kHasBlk) {
                                    const int next_blk_idx = (tiles_per_blk == 8) ? (next_kt >> 3)
                                        : ((tiles_per_blk == 4) ? (next_kt >> 2) : hix2_v6_div_blk(next_kt, tiles_per_blk));
                                    p_bs = blk_scale[bs_tid_stride + static_cast<size_t>(next_blk_idx)];
                                }
                            }
                            const uint32_t cur_is20_byte = is20_byte;
                            if (cta_all_alt55) {
                                decode_w_fast_8_alt55(pre_hoisted, p_w0, p_w1, p_w2, p_w3, p_w4, p_w5, p_w6, p_w7);
                            } else {
                                decode_w_fast_8_dyn(pre_hoisted, cur_is20_byte, p_w0, p_w1, p_w2, p_w3, p_w4, p_w5, p_w6, p_w7);
                            }
                            v6_lds_barrier();
                            if (next_kt < full_kt) {
                                if (cta_all_alt55) {
                                    load_w_8_from_to(next_to, 0x55u, V6TrueTag{}, p_w0, p_w1, p_w2, p_w3, p_w4, p_w5, p_w6, p_w7);
                                } else {
                                    if ((next_kt & 31) == 0) {
                                        const uint32_t tc0 = (next_kt + static_cast<int>(lane) < n_kt)
                                            ? static_cast<uint32_t>(tile_cid[rt_w0 * n_kt + next_kt + static_cast<int>(lane)]) : 0u;
                                        const uint32_t tc1 = (next_kt + static_cast<int>(lane) < n_kt)
                                            ? static_cast<uint32_t>(tile_cid[rt_w1 * n_kt + next_kt + static_cast<int>(lane)]) : 0u;
                                        is20_0 = hix2_readfirst_u32(__ballot(tc0 == 20u));
                                        is20_1 = hix2_readfirst_u32(__ballot(tc1 == 20u));
                                    }
                                    const uint32_t sh = static_cast<uint32_t>(next_kt & 28);
                                    is20_byte = ((is20_0 >> sh) & 0xFu) | (((is20_1 >> sh) & 0xFu) << 4);
                                    load_w_8_from_to(next_to, is20_byte, V6FalseTag{}, p_w0, p_w1, p_w2, p_w3, p_w4, p_w5, p_w6, p_w7);
                                }
                            }
                            if (w_act) {
                                if constexpr (kHasBlk) {
                                    int32_t acc_blk[8][4];
                                    run_sdot_chunk_16_hybrid(acc_blk, cur_av, c0_fast, V6TrueTag{}, true);
                                    apply_blk_scale_lds(acc_blk);
                                } else {
                                    run_sdot_chunk_16_hybrid(out.i, cur_av, c0_fast, V6FalseTag{}, false);
                                }
                            }
                        }
                    }
                    if (full_kt < n_kt) {
                        if (full_kt > 0) v6_lds_barrier();
                        const int rem_n = n_kt - full_kt;
                        uint4 t_av;
                        load_a_regs_4(full_kt, rem_n, t_av);
                        decode_w_generic_4(rem_n, full_kt);
                        store_a_regs_4_all(t_av);
                        v6_lds_barrier();
                        exec_step_tail(full_kt, rem_n, blk_tag);
                    }
                };
                if (has_blk_scale) {
                    run_non_soa_fast(V6TrueTag{});
                } else {
                    run_non_soa_fast(V6FalseTag{});
                }
            } else {
                const int step_kt = (has_blk_scale && tiles_per_blk < 4) ? tiles_per_blk : 4;
                #pragma nounroll
                for (int kt_base = 0; kt_base < n_kt; kt_base += step_kt) {
                    if (kt_base > 0) v6_lds_barrier();
                    const int cur_n = (n_kt - kt_base < step_kt) ? (n_kt - kt_base) : step_kt;
                    uint4 av;
                    load_a_regs_4(kt_base, cur_n, av);
                    decode_w_generic_4(cur_n, kt_base);
                    store_a_regs_4_all(av);
                    v6_lds_barrier();
                    if (has_blk_scale) exec_step_tail(kt_base, cur_n, V6TrueTag{});
                    else exec_step_tail(kt_base, cur_n, V6FalseTag{});
                }
            }
        }
    }

    const int row_a = rt_base * 16 + static_cast<int>(lane * 4u);
    const bool vec4_a = (row_a + 3 < total_rows);
    float sc[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    if ((desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u) {
        G_CPTR(float) row_scale = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
        if (vec4_a) {
            const float4 s4 = *reinterpret_cast<G_CPTR(float4)>(row_scale + row_a);
            sc[0] = s4.x; sc[1] = s4.y; sc[2] = s4.z; sc[3] = s4.w;
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (row_a + j < total_rows) sc[j] = row_scale[row_a + j];
            }
        }
    }

    const int m_off0 = wave * 8;
    const int64_t out_stride = static_cast<int64_t>(args.out_stride);
    if (args.out_f32 != 0u) {
        G_PTR(float) out_f32 = reinterpret_cast<G_PTR(float)>(args.out_va);
        const bool vec_aligned = ((args.out_stride & 3u) == 0u) && ((args.out_va & 15ull) == 0ull);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int m_off = m_off0 + half * 4;
            const int mi_base = half * 4;
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int pid = sh_id[m_off + mi];
                if (pid >= 0) {
                    const float xm = sh_xsc[m_off + mi];
                    const int64_t dst_row = static_cast<int64_t>(pid) * out_stride;
                    float vals[4];
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const float vj = has_blk_scale ? out.f[mi_base + mi][ni] : static_cast<float>(out.i[mi_base + mi][ni]);
                        vals[ni] = vj * (sc[ni] * xm);
                    }
                    if (vec_aligned && vec4_a) {
                        *reinterpret_cast<G_PTR(float4)>(out_f32 + dst_row + row_a) =
                            make_float4(vals[0], vals[1], vals[2], vals[3]);
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (row_a + j < total_rows) out_f32[dst_row + row_a + j] = vals[j];
                        }
                    }
                }
            }
        }
    } else {
        G_PTR(uint16_t) out_f16 = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
        const bool vec_aligned = ((args.out_stride & 3u) == 0u) && ((args.out_va & 7ull) == 0ull);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int m_off = m_off0 + half * 4;
            const int mi_base = half * 4;
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int pid = sh_id[m_off + mi];
                if (pid >= 0) {
                    const float xm = sh_xsc[m_off + mi];
                    const int64_t dst_row = static_cast<int64_t>(pid) * out_stride;
                    uint16_t hs[4];
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const float vj = has_blk_scale ? out.f[mi_base + mi][ni] : static_cast<float>(out.i[mi_base + mi][ni]);
                        hs[ni] = hix2_f2h_bits(vj * (sc[ni] * xm));
                    }
                    if (vec_aligned && vec4_a) {
                        const uint2 pk = make_uint2(
                            static_cast<uint32_t>(hs[0]) | (static_cast<uint32_t>(hs[1]) << 16),
                            static_cast<uint32_t>(hs[2]) | (static_cast<uint32_t>(hs[3]) << 16));
                        *reinterpret_cast<G_PTR(uint2)>(out_f16 + dst_row + row_a) = pk;
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (row_a + j < total_rows) out_f16[dst_row + row_a + j] = hs[j];
                        }
                    }
                }
            }
        }
    }
}

__device__ __forceinline__ void v6_gemv_a8_store_half(
    Hix2V5GemvA8Args args,
    G_CPTR(Hix2Hi2V6Desc) desc,
    uint32_t rt,
    uint32_t pid,
    uint32_t xrow,
    uint32_t half,
    uint32_t lane,
    float my_row_acc,
    bool epilogue_blk_scale) {
    if (lane < 8u) {
        const uint32_t row = rt * 16u + half * 8u + lane;
        const float xs = reinterpret_cast<G_CPTR(float)>(args.x_sc_va)[xrow];
        const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
        const float rs = apply_rs ? reinterpret_cast<G_CPTR(float)>(desc->row_scale_va)[row] : 1.0f;
        const float bs = epilogue_blk_scale
            ? hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(desc->blk_scale_va)[row])
            : 1.0f;
        const float val = my_row_acc * (xs * rs * bs);
        const uint64_t dst_idx = static_cast<uint64_t>(pid) * args.out_stride + row;
        if (args.out_f32 != 0u) {
            reinterpret_cast<G_PTR(float)>(args.out_va)[dst_idx] = val;
        } else {
            reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[dst_idx] = hix2_f2h_bits(val);
        }
    }
}

template <bool USE_SLC = false>
__device__ __forceinline__ void v6_gemv_a8_half_accum(
    G_CPTR(Hix2Hi2V6Desc) desc,
    uint32_t rt,
    uint32_t xrow,
    int half,
    int kt_start,
    int kt_stride,
    int n_kt,
    uint64_t x_i8_va,
    bool blk_per_kt,
    V6HalfAccum& acc) {
    G_CPTR(uint32_t) x_i8x4 = reinterpret_cast<G_CPTR(uint32_t)>(
        reinterpret_cast<G_CPTR(int8_t)>(x_i8_va) + static_cast<uint64_t>(xrow) * desc->k_cols);
    G_CPTR(uint16_t) blk_scale = blk_per_kt ? reinterpret_cast<G_CPTR(uint16_t)>(desc->blk_scale_va) : nullptr;
    const int tiles_per_blk = blk_per_kt ? static_cast<int>(desc->blk_k / HIX2_HI2V6_TILE_W) : 0;
    const int n_blk_k = blk_per_kt ? (n_kt / tiles_per_blk) : 0;
    acc.zero();

    hix2_v6_run_kt_loop<8, USE_SLC>(
        desc, static_cast<int>(rt), half, kt_start, kt_stride, n_kt,
        [&](int kt, int r_sub, uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3) {
            G_CPTR(uint32_t) xp = x_i8x4 + kt * 4;
            int32_t r_acc = 0;
            r_acc = hix2_v6_sdot4(q0, xp[0], r_acc);
            r_acc = hix2_v6_sdot4(q1, xp[1], r_acc);
            r_acc = hix2_v6_sdot4(q2, xp[2], r_acc);
            r_acc = hix2_v6_sdot4(q3, xp[3], r_acc);
            const int b = blk_per_kt ? hix2_v6_div_blk(kt, tiles_per_blk) : 0;
            acc.add_row(r_sub, r_acc, blk_scale, static_cast<int>(rt), half, n_blk_k, b, blk_per_kt);
        });
}

template <bool USE_SLC = false>
__device__ __forceinline__ void v6_gemv_a8_smallk_body(
    Hix2V5GemvA8Args args,
    G_CPTR(Hix2Hi2V6Desc) desc,
    uint32_t pid,
    uint32_t xrow,
    uint32_t lane,
    int n_rt,
    int n_kt) {
    const bool is_8 = (n_kt <= 8);
    const uint32_t sub_rt = is_8 ? (lane >> 3) : (lane >> 4);
    const uint32_t sub_lane = is_8 ? (lane & 7u) : (lane & 15u);
    const int kt = static_cast<int>(sub_lane);
    const uint32_t rt = static_cast<uint32_t>(blockIdx.x) * (is_8 ? 4u : 2u) + sub_rt;
    const bool tile_valid = (static_cast<int>(rt) < n_rt) && (kt < n_kt);

    G_CPTR(uint16_t) blk_scale = (desc->blk_scale_va != 0ull) ? reinterpret_cast<G_CPTR(uint16_t)>(desc->blk_scale_va) : nullptr;
    const bool has_bs = (blk_scale != nullptr);
    const bool single_blk = has_bs && (desc->blk_k == desc->k_cols);
    const int tiles_per_blk = has_bs ? static_cast<int>(desc->blk_k / HIX2_HI2V6_TILE_W) : 0;
    const int n_blk_k = has_bs ? (n_kt / tiles_per_blk) : 0;
    const int b = (has_bs && !single_blk && tile_valid) ? hix2_v6_div_blk(kt, tiles_per_blk) : 0;

    V6RowAccum<false> acc;
    acc.zero();

    if (tile_valid) {
        G_CPTR(uint32_t) xp = reinterpret_cast<G_CPTR(uint32_t)>(
            reinterpret_cast<G_CPTR(int8_t)>(args.x_i8_va) + static_cast<uint64_t>(xrow) * desc->k_cols) + kt * 4;
        const uint32_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        hix2_v6_visit_slice_soa<16, USE_SLC>(desc, static_cast<int>(rt), kt, n_kt, 0,
            [&](int r, uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3) {
                int32_t r_acc = 0;
                r_acc = hix2_v6_sdot4(q0, x0, r_acc);
                r_acc = hix2_v6_sdot4(q1, x1, r_acc);
                r_acc = hix2_v6_sdot4(q2, x2, r_acc);
                r_acc = hix2_v6_sdot4(q3, x3, r_acc);
                acc.add_row(r, r_acc, nullptr, 0, 0, 0);
            });
    }

    float row0_acc = 0.0f;
    float row1_acc = 0.0f;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const float bs = (has_bs && !single_blk && tile_valid)
            ? hix2_h_bits2f(blk_scale[(static_cast<size_t>(rt) * 16 + r) * n_blk_k + b])
            : 1.0f;
        float v = tile_valid ? (static_cast<float>(acc.acc[r]) * bs) : 0.0f;
        if (!is_8) v += hix2_shfl_xor_f32<8>(v);
        v += hix2_shfl_xor_f32<4>(v);
        v += hix2_shfl_xor_f32<2>(v);
        v += hix2_shfl_xor_f32<1>(v);
        if (is_8) {
            if (r < 8 && sub_lane == static_cast<uint32_t>(r)) row0_acc = v;
            if (r >= 8 && sub_lane == static_cast<uint32_t>(r - 8)) row1_acc = v;
        } else {
            if (sub_lane == static_cast<uint32_t>(r)) row0_acc = v;
        }
    }

    if (static_cast<int>(rt) < n_rt) {
        const float xs = reinterpret_cast<G_CPTR(float)>(args.x_sc_va)[xrow];
        const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
        G_CPTR(float) row_scale = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
        const uint32_t r0 = rt * 16u + sub_lane;
        const float rs0 = apply_rs ? row_scale[r0] : 1.0f;
        const float bs0 = single_blk ? hix2_h_bits2f(blk_scale[r0]) : 1.0f;
        const float val0 = row0_acc * (xs * rs0 * bs0);
        const uint64_t dst0 = static_cast<uint64_t>(pid) * args.out_stride + r0;
        if (args.out_f32 != 0u) {
            reinterpret_cast<G_PTR(float)>(args.out_va)[dst0] = val0;
        } else {
            reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[dst0] = hix2_f2h_bits(val0);
        }
        if (is_8) {
            const uint32_t r1 = r0 + 8u;
            const float rs1 = apply_rs ? row_scale[r1] : 1.0f;
            const float bs1 = single_blk ? hix2_h_bits2f(blk_scale[r1]) : 1.0f;
            const float val1 = row1_acc * (xs * rs1 * bs1);
            const uint64_t dst1 = dst0 + 8u;
            if (args.out_f32 != 0u) {
                reinterpret_cast<G_PTR(float)>(args.out_va)[dst1] = val1;
            } else {
                reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[dst1] = hix2_f2h_bits(val1);
            }
        }
    }
}

struct V6MultiDotAcc {
    float4 a0, a1, a2, a3, a4, a5, a6, a7;
};

struct V6MultiRowVal {
    float v0, v1, v2, v3, v4, v5, v6, v7;
};

template <int MAX_M>
__device__ __forceinline__ void v6_gemv_a8_multi_reduce(
    uint32_t lane,
    uint32_t m_cnt,
    const V6MultiDotAcc& acc,
    V6MultiRowVal& mv) {
    auto red_row = [&](int r, float s0, float s1, float s2, float s3,
                       float s4, float s5, float s6, float s7) __attribute__((always_inline)) {
        hix2_wave_sum4_f32(s0, s1, s2, s3);
        if constexpr (MAX_M > 4) {
            if (m_cnt > 4u) hix2_wave_sum4_f32(s4, s5, s6, s7);
        }
        if (lane == static_cast<uint32_t>(r)) {
            mv.v0 = s0;
            mv.v1 = s1;
            mv.v2 = s2;
            mv.v3 = s3;
            if constexpr (MAX_M > 4) {
                mv.v4 = s4;
                mv.v5 = s5;
                if constexpr (MAX_M > 6) {
                    mv.v6 = s6;
                    mv.v7 = s7;
                }
            }
        }
    };
    red_row(0, acc.a0.x, acc.a1.x, acc.a2.x, acc.a3.x, acc.a4.x, acc.a5.x, acc.a6.x, acc.a7.x);
    red_row(1, acc.a0.y, acc.a1.y, acc.a2.y, acc.a3.y, acc.a4.y, acc.a5.y, acc.a6.y, acc.a7.y);
    red_row(2, acc.a0.z, acc.a1.z, acc.a2.z, acc.a3.z, acc.a4.z, acc.a5.z, acc.a6.z, acc.a7.z);
    red_row(3, acc.a0.w, acc.a1.w, acc.a2.w, acc.a3.w, acc.a4.w, acc.a5.w, acc.a6.w, acc.a7.w);
}

template <int MAX_M, bool IS_GROUPED>
__device__ __forceinline__ void v6_gemv_a8_multi_dot_soa23(
    G_CPTR(Hix2Hi2V6Desc) desc,
    uint32_t rt,
    uint32_t wave,
    uint32_t lane,
    uint32_t m_cnt,
    uint32_t m_base,
    uint32_t xr_lo,
    uint32_t xr_hi,
    uint64_t x_i8_va,
    V6MultiRowVal& mv) {
    const uint32_t n_kt_u = hix2_readfirst_u32(desc->k_cols / HIX2_HI2V6_TILE_W);
    G_CPTR(uint16_t) blk_scale = (desc->blk_scale_va != 0ull) ? reinterpret_cast<G_CPTR(uint16_t)>(desc->blk_scale_va) : nullptr;
    const bool has_bs = (blk_scale != nullptr);
    const bool single_blk = has_bs && (desc->blk_k == desc->k_cols);
    const int tiles_per_blk = has_bs ? static_cast<int>(desc->blk_k / HIX2_HI2V6_TILE_W) : 0;
    const uint32_t n_bk_u = has_bs ? hix2_readfirst_u32(n_kt_u / static_cast<uint32_t>(tiles_per_blk)) : 0u;
    const uint32_t k_cols = desc->k_cols;
    auto get_xrow = [&](uint32_t m) __attribute__((always_inline)) -> uint32_t {
        if constexpr (IS_GROUPED) {
            return (((m < 4u) ? xr_lo : xr_hi) >> ((m & 3u) * 8u)) & 0xFFu;
        } else {
            return m_base + m;
        }
    };
    const uint32_t xr0_u = hix2_readfirst_u32(get_xrow(0u));
    const int64_t xr0_i = static_cast<int64_t>(xr0_u);
    G_CPTR(int8_t) x_i8_base = reinterpret_cast<G_CPTR(int8_t)>(x_i8_va) + static_cast<uint64_t>(xr0_u) * k_cols;

    V6MultiDotAcc acc = {
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
    };

    G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
    const uint32_t rt_u = hix2_readfirst_u32(rt);
    const uint32_t q_u = hix2_readfirst_u32(wave);
    const size_t row_base = static_cast<size_t>(rt_u) * 64ull + static_cast<size_t>(q_u) * 16ull;
    G_CPTR(uint32_t) w_base = codes + row_base * static_cast<size_t>(n_kt_u);
    G_CPTR(uint16_t) bs_row_base = (has_bs && !single_blk)
        ? (blk_scale + (static_cast<size_t>(rt_u) * 16ull + static_cast<size_t>(q_u) * 4ull) * static_cast<size_t>(n_bk_u))
        : nullptr;
    const size_t n_kt_s = static_cast<size_t>(n_kt_u);
    const size_t n_bk_s = static_cast<size_t>(n_bk_u);

    #pragma nounroll
    for (int kt = static_cast<int>(lane); kt < static_cast<int>(n_kt_u); kt += 32) {
        uint32_t kt_v = static_cast<uint32_t>(kt);
        asm volatile("" : "+v"(kt_v));
        const int b = (bs_row_base != nullptr) ? hix2_v6_div_blk(static_cast<int>(kt_v), tiles_per_blk) : 0;
        uint32_t h01 = 0u, h23 = 0u;
        if (bs_row_base != nullptr) {
            const uint32_t h0 = bs_row_base[0u * n_bk_s + b];
            const uint32_t h1 = bs_row_base[1u * n_bk_s + b];
            const uint32_t h2 = bs_row_base[2u * n_bk_s + b];
            const uint32_t h3 = bs_row_base[3u * n_bk_s + b];
            h01 = h0 | (h1 << 16);
            h23 = h2 | (h3 << 16);
        }

        // Issue all 16 plain8 weight words (4 rows x 4 k-words) in one batch, then stream
        // x_i8 once per token across all 4 rows.
        G_CPTR(uint32_t) wp = w_base + kt_v;
        const uint32_t q00 = wp[0u * n_kt_s], q01 = wp[1u * n_kt_s], q02 = wp[2u * n_kt_s], q03 = wp[3u * n_kt_s];
        const uint32_t q10 = wp[4u * n_kt_s], q11 = wp[5u * n_kt_s], q12 = wp[6u * n_kt_s], q13 = wp[7u * n_kt_s];
        const uint32_t q20 = wp[8u * n_kt_s], q21 = wp[9u * n_kt_s], q22 = wp[10u * n_kt_s], q23 = wp[11u * n_kt_s];
        const uint32_t q30 = wp[12u * n_kt_s], q31 = wp[13u * n_kt_s], q32 = wp[14u * n_kt_s], q33 = wp[15u * n_kt_s];

        const float bs0 = (bs_row_base != nullptr) ? hix2_h_bits2f(static_cast<uint16_t>(h01 & 0xFFFFu)) : 1.0f;
        const float bs1 = (bs_row_base != nullptr) ? hix2_h_bits2f(static_cast<uint16_t>(h01 >> 16)) : 1.0f;
        const float bs2 = (bs_row_base != nullptr) ? hix2_h_bits2f(static_cast<uint16_t>(h23 & 0xFFFFu)) : 1.0f;
        const float bs3 = (bs_row_base != nullptr) ? hix2_h_bits2f(static_cast<uint16_t>(h23 >> 16)) : 1.0f;

        const int64_t x0_off = static_cast<int64_t>(kt_v) * 16;
        auto do_tok_all4 = [&](uint32_t m, float4& acc_m) __attribute__((always_inline)) {
            const int64_t rel = (static_cast<int64_t>(get_xrow(m)) - xr0_i) * static_cast<int64_t>(k_cols) + x0_off;
            const uint4 xv = *reinterpret_cast<G_CPTR(uint4)>(x_i8_base + rel);
            int32_t d0 = hix2_v6_sdot4(q00, xv.x, 0);
            d0 = hix2_v6_sdot4(q01, xv.y, d0);
            d0 = hix2_v6_sdot4(q02, xv.z, d0);
            d0 = hix2_v6_sdot4(q03, xv.w, d0);
            acc_m.x += static_cast<float>(d0) * bs0;

            int32_t d1 = hix2_v6_sdot4(q10, xv.x, 0);
            d1 = hix2_v6_sdot4(q11, xv.y, d1);
            d1 = hix2_v6_sdot4(q12, xv.z, d1);
            d1 = hix2_v6_sdot4(q13, xv.w, d1);
            acc_m.y += static_cast<float>(d1) * bs1;

            int32_t d2 = hix2_v6_sdot4(q20, xv.x, 0);
            d2 = hix2_v6_sdot4(q21, xv.y, d2);
            d2 = hix2_v6_sdot4(q22, xv.z, d2);
            d2 = hix2_v6_sdot4(q23, xv.w, d2);
            acc_m.z += static_cast<float>(d2) * bs2;

            int32_t d3 = hix2_v6_sdot4(q30, xv.x, 0);
            d3 = hix2_v6_sdot4(q31, xv.y, d3);
            d3 = hix2_v6_sdot4(q32, xv.z, d3);
            d3 = hix2_v6_sdot4(q33, xv.w, d3);
            acc_m.w += static_cast<float>(d3) * bs3;
        };

        do_tok_all4(0u, acc.a0);
        if (m_cnt > 1u) do_tok_all4(1u, acc.a1);
        if (m_cnt > 2u) do_tok_all4(2u, acc.a2);
        if (m_cnt > 3u) do_tok_all4(3u, acc.a3);
        if constexpr (MAX_M > 4) {
            if (m_cnt > 4u) do_tok_all4(4u, acc.a4);
            if (m_cnt > 5u) do_tok_all4(5u, acc.a5);
            if constexpr (MAX_M > 6) {
                if (m_cnt > 6u) do_tok_all4(6u, acc.a6);
                if (m_cnt > 7u) do_tok_all4(7u, acc.a7);
            }
        }
    }

    v6_gemv_a8_multi_reduce<MAX_M>(lane, m_cnt, acc, mv);
}

template <int MAX_M, bool IS_GROUPED>
__device__ __forceinline__ void v6_gemv_a8_multi_dot(
    G_CPTR(Hix2Hi2V6Desc) desc,
    uint32_t rt,
    uint32_t wave,
    uint32_t lane,
    uint32_t m_cnt,
    uint32_t m_base,
    uint32_t xr_lo,
    uint32_t xr_hi,
    uint64_t x_i8_va,
    V6MultiRowVal& mv) {
    const int q = static_cast<int>(wave);
    const int n_kt = static_cast<int>(desc->k_cols / HIX2_HI2V6_TILE_W);
    G_CPTR(uint16_t) blk_scale = (desc->blk_scale_va != 0ull) ? reinterpret_cast<G_CPTR(uint16_t)>(desc->blk_scale_va) : nullptr;
    const bool has_bs = (blk_scale != nullptr);
    const bool single_blk = has_bs && (desc->blk_k == desc->k_cols);
    const int tiles_per_blk = has_bs ? static_cast<int>(desc->blk_k / HIX2_HI2V6_TILE_W) : 0;
    const int n_blk_k = has_bs ? (n_kt / tiles_per_blk) : 0;
    const uint32_t k_cols = desc->k_cols;
    auto get_xrow = [&](uint32_t m) __attribute__((always_inline)) -> uint32_t {
        if constexpr (IS_GROUPED) {
            return (((m < 4u) ? xr_lo : xr_hi) >> ((m & 3u) * 8u)) & 0xFFu;
        } else {
            return m_base + m;
        }
    };
    const uint32_t xr0_u = get_xrow(0u);
    G_CPTR(int8_t) x_i8_base = reinterpret_cast<G_CPTR(int8_t)>(x_i8_va) + static_cast<uint64_t>(xr0_u) * k_cols;

    V6MultiDotAcc acc = {
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
    };

    hix2_v6_run_kt_loop<4, false>(
        desc, static_cast<int>(rt), q, static_cast<int>(lane), 32, n_kt,
        [&](int kt, int r_sub, uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3) {
            float bs_val = 1.0f;
            if (has_bs && !single_blk) {
                const int b = hix2_v6_div_blk(kt, tiles_per_blk);
                bs_val = hix2_h_bits2f(blk_scale[(static_cast<size_t>(rt) * 16 + q * 4 + r_sub) * n_blk_k + b]);
            }
            const int64_t x0_off = static_cast<int64_t>(kt) * 16;
            const int64_t xr0_i = static_cast<int64_t>(xr0_u);
            auto do_tok = [&](uint32_t xrow, float4& acc_m) __attribute__((always_inline)) {
                const int64_t rel = (static_cast<int64_t>(xrow) - xr0_i) * static_cast<int64_t>(k_cols) + x0_off;
                const uint4 xv = *reinterpret_cast<G_CPTR(uint4)>(x_i8_base + rel);
                int32_t d = hix2_v6_sdot4(q0, xv.x, 0);
                d = hix2_v6_sdot4(q1, xv.y, d);
                d = hix2_v6_sdot4(q2, xv.z, d);
                d = hix2_v6_sdot4(q3, xv.w, d);
                const float f = static_cast<float>(d) * bs_val;
                acc_m.x += (r_sub == 0) ? f : 0.0f;
                acc_m.y += (r_sub == 1) ? f : 0.0f;
                acc_m.z += (r_sub == 2) ? f : 0.0f;
                acc_m.w += (r_sub == 3) ? f : 0.0f;
            };
            do_tok(get_xrow(0u), acc.a0);
            if (m_cnt > 1u) do_tok(get_xrow(1u), acc.a1);
            if (m_cnt > 2u) do_tok(get_xrow(2u), acc.a2);
            if (m_cnt > 3u) do_tok(get_xrow(3u), acc.a3);
            if constexpr (MAX_M > 4) {
                if (m_cnt > 4u) do_tok(get_xrow(4u), acc.a4);
                if (m_cnt > 5u) do_tok(get_xrow(5u), acc.a5);
                if constexpr (MAX_M > 6) {
                    if (m_cnt > 6u) do_tok(get_xrow(6u), acc.a6);
                    if (m_cnt > 7u) do_tok(get_xrow(7u), acc.a7);
                }
            }
        });

    v6_gemv_a8_multi_reduce<MAX_M>(lane, m_cnt, acc, mv);
}

template <int MAX_M, bool IS_GROUPED>
__device__ __forceinline__ void v6_gemv_a8_multi_store(
    G_CPTR(Hix2Hi2V6Desc) desc,
    uint32_t rt,
    uint32_t wave,
    uint32_t lane,
    uint32_t m_cnt,
    uint32_t m_base,
    uint32_t xr_lo,
    uint32_t xr_hi,
    uint32_t op_lo,
    uint32_t op_hi,
    uint64_t x_sc_va,
    uint64_t out_va,
    uint32_t out_stride,
    uint32_t out_f32,
    const V6MultiRowVal& mv) {
    if (lane >= 4u) return;
    const uint32_t row = rt * 16u + wave * 4u + lane;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const float rs = apply_rs ? reinterpret_cast<G_CPTR(float)>(desc->row_scale_va)[row] : 1.0f;
    const bool single_blk = (desc->blk_scale_va != 0ull) && (desc->blk_k == desc->k_cols);
    const float bs = single_blk ? hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(desc->blk_scale_va)[row]) : 1.0f;
    const float sc_rb = rs * bs;
    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(x_sc_va);

    auto get_xrow = [&](uint32_t m) __attribute__((always_inline)) -> uint32_t {
        if constexpr (IS_GROUPED) {
            return (((m < 4u) ? xr_lo : xr_hi) >> ((m & 3u) * 8u)) & 0xFFu;
        } else {
            return m_base + m;
        }
    };
    auto get_op = [&](uint32_t m) __attribute__((always_inline)) -> uint32_t {
        if constexpr (IS_GROUPED) {
            return (((m < 4u) ? op_lo : op_hi) >> ((m & 3u) * 8u)) & 0xFFu;
        } else {
            return m_base + m;
        }
    };
    auto store_tok = [&](uint32_t xr, uint32_t op, float v) __attribute__((always_inline)) {
        const float val = v * (x_sc[xr] * sc_rb);
        const uint64_t dst_idx = static_cast<uint64_t>(op) * out_stride + row;
        if (out_f32 != 0u) {
            reinterpret_cast<G_PTR(float)>(out_va)[dst_idx] = val;
        } else {
            reinterpret_cast<G_PTR(uint16_t)>(out_va)[dst_idx] = hix2_f2h_bits(val);
        }
    };
    store_tok(get_xrow(0u), get_op(0u), mv.v0);
    if (m_cnt > 1u) store_tok(get_xrow(1u), get_op(1u), mv.v1);
    if (m_cnt > 2u) store_tok(get_xrow(2u), get_op(2u), mv.v2);
    if (m_cnt > 3u) store_tok(get_xrow(3u), get_op(3u), mv.v3);
    if constexpr (MAX_M > 4) {
        if (m_cnt > 4u) store_tok(get_xrow(4u), get_op(4u), mv.v4);
        if (m_cnt > 5u) store_tok(get_xrow(5u), get_op(5u), mv.v5);
        if constexpr (MAX_M > 6) {
            if (m_cnt > 6u) store_tok(get_xrow(6u), get_op(6u), mv.v6);
            if (m_cnt > 7u) store_tok(get_xrow(7u), get_op(7u), mv.v7);
        }
    }
}

template <int MAX_M, bool IS_GROUPED>
__device__ __forceinline__ void v6_gemv_a8_multi_coop_non_soa(
    G_CPTR(Hix2Hi2V6Desc) desc,
    uint32_t rt,
    uint32_t wave,
    uint32_t lane,
    uint32_t m_cnt,
    uint32_t m_base,
    uint32_t xr_lo,
    uint32_t xr_hi,
    uint32_t op_lo,
    uint32_t op_hi,
    uint64_t x_i8_va,
    uint64_t x_sc_va,
    uint64_t out_va,
    uint32_t out_stride,
    uint32_t out_f32) {
    constexpr bool USE_FAST_HOST = !IS_GROUPED && (MAX_M <= 6);
    constexpr int CHUNK_CAP = USE_FAST_HOST ? 160 : 64;
    __shared__ alignas(16) union {
        float f[16][16][MAX_M];
        uint32_t x_u32[MAX_M][CHUNK_CAP * 4];
    } s_buf;

    const uint32_t wave_s = hix2_readfirst_u32(wave);
    const uint32_t n_waves = hix2_readfirst_u32(static_cast<uint32_t>(blockDim.x)) >> 5;
    const uint32_t k_cols = hix2_readfirst_u32(desc->k_cols);
    const int n_kt = static_cast<int>(k_cols / HIX2_HI2V6_TILE_W);
    const uint32_t desc_flags = hix2_readfirst_u32(desc->flags);
    const bool has_cb3 = (desc_flags & HIX2_HI2V6_FLAG_HAS_CB3) != 0u;
    const uint32_t blk_k_s = hix2_readfirst_u32(desc->blk_k);
    G_CPTR(uint16_t) blk_scale = (desc->blk_scale_va != 0ull && blk_k_s >= HIX2_HI2V6_TILE_W)
        ? reinterpret_cast<G_CPTR(uint16_t)>(desc->blk_scale_va)
        : nullptr;
    const bool has_bs = (blk_scale != nullptr);
    const bool single_blk = has_bs && (blk_k_s == k_cols);
    const bool blk_per_kt = has_bs && !single_blk;
    const int tiles_per_blk = blk_per_kt ? static_cast<int>(blk_k_s / HIX2_HI2V6_TILE_W) : 0;
    const int n_blk_k = (blk_per_kt && tiles_per_blk > 0) ? ((n_kt + tiles_per_blk - 1) / tiles_per_blk) : 0;

    auto get_xrow = [&](uint32_t m) __attribute__((always_inline)) -> uint32_t {
        if constexpr (IS_GROUPED) {
            return (((m < 4u) ? xr_lo : xr_hi) >> ((m & 3u) * 8u)) & 0xFFu;
        } else {
            return m_base + m;
        }
    };
    auto get_op = [&](uint32_t m) __attribute__((always_inline)) -> uint32_t {
        if constexpr (IS_GROUPED) {
            return (((m < 4u) ? op_lo : op_hi) >> ((m & 3u) * 8u)) & 0xFFu;
        } else {
            return m_base + m;
        }
    };

    G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
    G_CPTR(uint32_t) tile_off = reinterpret_cast<G_CPTR(uint32_t)>(desc->tile_off_va);
    G_CPTR(uint8_t) tile_cid = reinterpret_cast<G_CPTR(uint8_t)>(desc->tile_cid_va);
    G_CPTR(int8_t) x_i8_base = reinterpret_cast<G_CPTR(int8_t)>(x_i8_va);

    const uint32_t tid = (wave_s << 5) + lane;
    const uint32_t n_threads = n_waves << 5;
    const int per_w = (n_waves == 4u) ? 16 : 8;

    bool x_preloaded = false;
    uint4 px0 = make_uint4(0u, 0u, 0u, 0u), px1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 px2 = make_uint4(0u, 0u, 0u, 0u), px3 = make_uint4(0u, 0u, 0u, 0u);
    uint32_t ptok0 = 0u, pt0 = 0u, ptok1 = 0u, pt1 = 0u, ptok2 = 0u, pt2 = 0u, ptok3 = 0u, pt3 = 0u;
    bool pv0 = false, pv1 = false, pv2 = false, pv3 = false;
    if constexpr (CHUNK_CAP == 160) {
        if (n_kt == 160 && n_threads >= 256u) {
            const uint32_t total_x = m_cnt * 160u;
            const uint32_t i0 = tid;
            const uint32_t i1 = tid + 256u;
            const uint32_t i2 = tid + 512u;
            const uint32_t i3 = tid + 768u;
            pv0 = (i0 < total_x);
            pv1 = (i1 < total_x);
            pv2 = (i2 < total_x);
            pv3 = (i3 < total_x);
            ptok0 = (i0 * 410u) >> 16; pt0 = i0 - ptok0 * 160u;
            ptok1 = (i1 * 410u) >> 16; pt1 = i1 - ptok1 * 160u;
            ptok2 = (i2 * 410u) >> 16; pt2 = i2 - ptok2 * 160u;
            ptok3 = (i3 * 410u) >> 16; pt3 = i3 - ptok3 * 160u;
            if (pv0) px0 = *reinterpret_cast<G_CPTR(uint4)>(x_i8_base + static_cast<uint64_t>(m_base + ptok0) * k_cols + static_cast<uint64_t>(pt0) * 16ull);
            if (pv1) px1 = *reinterpret_cast<G_CPTR(uint4)>(x_i8_base + static_cast<uint64_t>(m_base + ptok1) * k_cols + static_cast<uint64_t>(pt1) * 16ull);
            if (pv2) px2 = *reinterpret_cast<G_CPTR(uint4)>(x_i8_base + static_cast<uint64_t>(m_base + ptok2) * k_cols + static_cast<uint64_t>(pt2) * 16ull);
            if (pv3) px3 = *reinterpret_cast<G_CPTR(uint4)>(x_i8_base + static_cast<uint64_t>(m_base + ptok3) * k_cols + static_cast<uint64_t>(pt3) * 16ull);
            x_preloaded = true;
        }
    }

    float f_acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) f_acc[m] = 0.0f;

    V6Pre20_18 pre;
    pre.init(lane);

    if constexpr (CHUNK_CAP == 160) {
        if (x_preloaded) {
            if (pv0) *reinterpret_cast<uint4*>(&s_buf.x_u32[ptok0][pt0 * 4u]) = px0;
            if (pv1) *reinterpret_cast<uint4*>(&s_buf.x_u32[ptok1][pt1 * 4u]) = px1;
            if (pv2) *reinterpret_cast<uint4*>(&s_buf.x_u32[ptok2][pt2 * 4u]) = px2;
            if (pv3) *reinterpret_cast<uint4*>(&s_buf.x_u32[ptok3][pt3 * 4u]) = px3;
        }
    }

    const int step_cap = (n_waves == 8u) ? CHUNK_CAP : ((n_waves == 4u && CHUNK_CAP >= 128) ? 128 : 64);

    #pragma nounroll
    for (int kt_chunk = 0; kt_chunk < n_kt; kt_chunk += step_cap) {
        const int rem_chunk = n_kt - kt_chunk;
        const int chunk_tiles = (rem_chunk < step_cap) ? rem_chunk : step_cap;
        const int eff_per_w = (chunk_tiles <= 32 && n_waves == 8u)
            ? 4
            : ((chunk_tiles <= 64) ? per_w : ((n_waves == 4u) ? 32 : (((chunk_tiles + 31) >> 5) * 4)));
        const bool fast_blk = !blk_per_kt ||
            ((eff_per_w <= per_w) && (tiles_per_blk >= eff_per_w) && ((tiles_per_blk & (eff_per_w - 1)) == 0));
        const int w_kt = kt_chunk + static_cast<int>(wave_s) * eff_per_w;
        const int w_rem = kt_chunk + chunk_tiles - w_kt;
        const int w_cnt = (w_rem > 0) ? ((w_rem < eff_per_w) ? w_rem : eff_per_w) : 0;

        uint32_t toff_lane = 0u;
        uint32_t tcid_lane = 0u;
        if (static_cast<int>(lane) < w_cnt) {
            const int tid_tile = static_cast<int>(rt) * n_kt + w_kt + static_cast<int>(lane);
            toff_lane = tile_off[tid_tile];
            tcid_lane = static_cast<uint32_t>(tile_cid[tid_tile]);
        }

        if constexpr (CHUNK_CAP == 160) {
            if (!x_preloaded) {
                const uint32_t u_ct = static_cast<uint32_t>(chunk_tiles);
                const uint32_t total_x = m_cnt * u_ct;
                for (uint32_t idx = tid; idx < total_x; idx += n_threads) {
                    const uint32_t tok = idx / u_ct;
                    const uint32_t t_loc = idx - tok * u_ct;
                    const uint4 xv = *reinterpret_cast<G_CPTR(uint4)>(
                        x_i8_base + static_cast<uint64_t>(m_base + tok) * k_cols + static_cast<uint64_t>(kt_chunk + static_cast<int>(t_loc)) * 16ull);
                    *reinterpret_cast<uint4*>(&s_buf.x_u32[tok][t_loc * 4u]) = xv;
                }
            }
            v6_lds_barrier();
        } else if constexpr (CHUNK_CAP == 64) {
            const uint32_t total_x = m_cnt << 6;
            if (n_threads >= 256u && MAX_M <= 8) {
                const uint32_t idx0 = tid;
                const uint32_t idx1 = tid + n_threads;
                uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
                const uint32_t tok0 = idx0 >> 6, t0 = idx0 & 63u;
                const uint32_t tok1 = idx1 >> 6, t1 = idx1 & 63u;
                const bool v0 = (idx0 < total_x) && (static_cast<int>(t0) < chunk_tiles);
                const bool v1 = (idx1 < total_x) && (static_cast<int>(t1) < chunk_tiles);
                if (v0) {
                    xv0 = *reinterpret_cast<G_CPTR(uint4)>(
                        x_i8_base + static_cast<uint64_t>(get_xrow(tok0)) * k_cols + static_cast<uint64_t>(kt_chunk + static_cast<int>(t0)) * 16ull);
                }
                if (v1) {
                    xv1 = *reinterpret_cast<G_CPTR(uint4)>(
                        x_i8_base + static_cast<uint64_t>(get_xrow(tok1)) * k_cols + static_cast<uint64_t>(kt_chunk + static_cast<int>(t1)) * 16ull);
                }
                if (v0) *reinterpret_cast<uint4*>(&s_buf.x_u32[tok0][t0 * 4u]) = xv0;
                if (v1) *reinterpret_cast<uint4*>(&s_buf.x_u32[tok1][t1 * 4u]) = xv1;
            } else {
                for (uint32_t idx = tid; idx < total_x; idx += n_threads) {
                    const uint32_t tok = idx >> 6;
                    const uint32_t t_loc = idx & 63u;
                    if (static_cast<int>(t_loc) < chunk_tiles) {
                        const uint32_t xr = get_xrow(tok);
                        const uint4 xv = *reinterpret_cast<G_CPTR(uint4)>(
                            x_i8_base + static_cast<uint64_t>(xr) * k_cols + static_cast<uint64_t>(kt_chunk + static_cast<int>(t_loc)) * 16ull);
                        *reinterpret_cast<uint4*>(&s_buf.x_u32[tok][t_loc * 4u]) = xv;
                    }
                }
            }
            v6_lds_barrier();
        }

        if (w_cnt > 0) {
            const uint32_t fast_mask = __ballot(tcid_lane == 20u || (tcid_lane == 18u && !has_cb3));
            const uint32_t is20_mask = __ballot(tcid_lane == 20u);
            const uint32_t half_u32 = (lane & 1u) * 2u;
            const uint32_t x_w_base = static_cast<uint32_t>(w_kt - kt_chunk) * 4u + half_u32;
            const uint32_t w_mask = (w_cnt >= 32) ? 0xFFFFFFFFu : ((1u << w_cnt) - 1u);
            const bool seg2_aligned = ((w_kt & 1) == 0) && ((w_cnt & 1) == 0) && (!blk_per_kt || ((tiles_per_blk & 1) == 0));
            const bool alt_20_18 = ((is20_mask & w_mask) == (0x55555555u & w_mask));
            const bool all_fast = USE_FAST_HOST && seg2_aligned && ((fast_mask & w_mask) == w_mask) && alt_20_18;

            if constexpr (USE_FAST_HOST) {
                if (all_fast) {
                    const bool h_lane = (lane & 1u) != 0u;

                    auto decode_pair_20_18 = [&](uint32_t wa_a, uint32_t wb_a, uint32_t fr_a,
                                                 uint32_t wa_b, uint32_t wb_b, uint32_t fr_b,
                                                 uint32_t& qa0, uint32_t& qa1, uint32_t& qb0, uint32_t& qb1) __attribute__((always_inline)) {
                        const uint32_t vz = hix2_v6_vz_from_v(wa_a);
                        const uint32_t k0 = h_lane ? 0xBE79B1u : 0x9C08B7u;
                        const uint32_t k1 = h_lane ? 0x93FDEDu : 0x21C301u;
                        const uint32_t l1 = kHix2V6Cid20Lut[1] ^ vz;
                        const uint32_t l3 = kHix2V6Cid20Lut[3] ^ vz;
                        const uint32_t l5 = kHix2V6Cid20Lut[5] ^ vz;
                        const uint32_t l7 = kHix2V6Cid20Lut[7] ^ vz;
                        const uint32_t a1 = kHix2V6Cid18Lut[1] ^ vz;
                        const uint32_t b1 = kHix2V6Cid18Lut[3] ^ vz;
                        pre.decode_from_shfl_luts(true, wa_a, wb_a, fr_a, k0, k1, l1, l3, l5, l7, a1, b1, qa0, qa1);
                        pre.decode_from_shfl_luts(false, wa_b, wb_b, fr_b, k0, k1, l1, l3, l5, l7, a1, b1, qb0, qb1);
                    };

                    const uint32_t lane26 = (lane < 26u) ? lane : 0u;
                    const uint32_t lane30 = (lane < 30u) ? lane : 0u;
                    auto load_b2_20_18 = [&](int kb_s, uint32_t& o0, uint32_t& o1) __attribute__((always_inline)) {
                        uint32_t b_t0 = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>((kb_s + 0) << 2), static_cast<int>(toff_lane)));
                        uint32_t b_t1 = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>((kb_s + 1) << 2), static_cast<int>(toff_lane)));
                        asm volatile("" : "+v"(b_t0), "+v"(b_t1));
                        const size_t to0 = static_cast<size_t>(hix2_readfirst_u32(b_t0));
                        const size_t to1 = static_cast<size_t>(hix2_readfirst_u32(b_t1));
                        o0 = (codes + to0)[lane26];
                        o1 = (codes + to1)[lane30];
                    };

                    uint32_t pw0 = 0u, pw1 = 0u;
                    load_b2_20_18(0, pw0, pw1);

                    int pos = 0;
                    #pragma nounroll
                    while (pos < w_cnt) {
                        int seg_end = w_cnt;
                        int blk_idx = 0;
                        if (blk_per_kt) {
                            blk_idx = hix2_v6_div_blk(w_kt + pos, tiles_per_blk);
                            if (!fast_blk) {
                                const int blk_lim = (blk_idx + 1) * tiles_per_blk - w_kt;
                                if (blk_lim < seg_end) seg_end = blk_lim;
                            }
                        }
                        uint16_t bs_bits = 0u;
                        if (blk_per_kt && ((lane & 1u) == 0u)) {
                            const uint32_t r = lane >> 1;
                            bs_bits = blk_scale[(static_cast<size_t>(rt) * 16 + r) * n_blk_k + blk_idx];
                        }

                        int32_t i_acc[MAX_M];
                        #pragma unroll
                        for (int m = 0; m < MAX_M; ++m) i_acc[m] = 0;

                        auto dot_tile_fast_off = [&](uint32_t x_off, uint32_t q0, uint32_t q1) __attribute__((always_inline)) {
                            if constexpr (MAX_M == 6) {
                                const uint2 xv0 = *reinterpret_cast<const uint2*>(&s_buf.x_u32[0][x_off]);
                                const uint2 xv1 = *reinterpret_cast<const uint2*>(&s_buf.x_u32[1][x_off]);
                                const uint2 xv2 = *reinterpret_cast<const uint2*>(&s_buf.x_u32[2][x_off]);
                                const uint2 xv3 = *reinterpret_cast<const uint2*>(&s_buf.x_u32[3][x_off]);
                                i_acc[0] = hix2_v6_sdot4(q0, xv0.x, i_acc[0]);
                                i_acc[0] = hix2_v6_sdot4(q1, xv0.y, i_acc[0]);
                                i_acc[1] = hix2_v6_sdot4(q0, xv1.x, i_acc[1]);
                                i_acc[1] = hix2_v6_sdot4(q1, xv1.y, i_acc[1]);
                                const uint2 xv4 = *reinterpret_cast<const uint2*>(&s_buf.x_u32[4][x_off]);
                                const uint2 xv5 = *reinterpret_cast<const uint2*>(&s_buf.x_u32[5][x_off]);
                                i_acc[2] = hix2_v6_sdot4(q0, xv2.x, i_acc[2]);
                                i_acc[2] = hix2_v6_sdot4(q1, xv2.y, i_acc[2]);
                                i_acc[3] = hix2_v6_sdot4(q0, xv3.x, i_acc[3]);
                                i_acc[3] = hix2_v6_sdot4(q1, xv3.y, i_acc[3]);
                                i_acc[4] = hix2_v6_sdot4(q0, xv4.x, i_acc[4]);
                                i_acc[4] = hix2_v6_sdot4(q1, xv4.y, i_acc[4]);
                                i_acc[5] = hix2_v6_sdot4(q0, xv5.x, i_acc[5]);
                                i_acc[5] = hix2_v6_sdot4(q1, xv5.y, i_acc[5]);
                            } else {
                                uint2 xv[MAX_M];
                                #pragma unroll
                                for (int m = 0; m < MAX_M; ++m) {
                                    xv[m] = *reinterpret_cast<const uint2*>(&s_buf.x_u32[m][x_off]);
                                }
                                #pragma unroll
                                for (int m = 0; m < MAX_M; ++m) {
                                    i_acc[m] = hix2_v6_sdot4(q0, xv[m].x, i_acc[m]);
                                    i_acc[m] = hix2_v6_sdot4(q1, xv[m].y, i_acc[m]);
                                }
                            }
                        };

                        #pragma nounroll
                        for (int kb = pos; kb < seg_end; kb += 2) {
                            uint32_t wa0, wb0, fr0, wa1, wb1, fr1;
                            pre.shfl_pair(true, pw0, false, pw1, wa0, wb0, fr0, wa1, wb1, fr1);
                            uint32_t q00, q01, q10, q11;
                            decode_pair_20_18(wa0, wb0, fr0, wa1, wb1, fr1, q00, q01, q10, q11);

                            if (kb + 2 < w_cnt) {
                                load_b2_20_18(kb + 2, pw0, pw1);
                            }
                            uint32_t x_off0 = x_w_base + static_cast<uint32_t>(kb) * 4u;
                            asm volatile("" : "+v"(x_off0), "+v"(q00), "+v"(q01), "+v"(q10), "+v"(q11));
                            dot_tile_fast_off(x_off0, q00, q01);
                            uint32_t x_off1 = x_off0 + 4u;
                            asm volatile("" : "+v"(x_off1), "+v"(i_acc[0]));
                            dot_tile_fast_off(x_off1, q10, q11);
                        }

                        #pragma unroll
                        for (int m = 0; m < MAX_M; ++m) {
                            if (m < static_cast<int>(m_cnt)) {
                                i_acc[m] += hix2_shfl_xor_i32<1>(i_acc[m]);
                            }
                        }
                        if ((lane & 1u) == 0u) {
                            const float bs = blk_per_kt ? hix2_h_bits2f(bs_bits) : 1.0f;
                            #pragma unroll
                            for (int m = 0; m < MAX_M; ++m) {
                                if (m < static_cast<int>(m_cnt)) {
                                    f_acc[m] += static_cast<float>(i_acc[m]) * bs;
                                }
                            }
                        }
                        pos = seg_end;
                    }
                }
            }
            if (!all_fast) {
            int pos = 0;
            #pragma nounroll
            while (pos < w_cnt) {
                int seg_end = w_cnt;
                int blk_idx = 0;
                if (blk_per_kt) {
                    blk_idx = hix2_v6_div_blk(w_kt + pos, tiles_per_blk);
                    if (!fast_blk) {
                        const int blk_lim = (blk_idx + 1) * tiles_per_blk - w_kt;
                        if (blk_lim < seg_end) seg_end = blk_lim;
                    }
                }
                uint16_t bs_bits = 0u;
                if (blk_per_kt && ((lane & 1u) == 0u)) {
                    const uint32_t r = lane >> 1;
                    bs_bits = blk_scale[(static_cast<size_t>(rt) * 16 + r) * n_blk_k + blk_idx];
                }

                int32_t i_acc[MAX_M];
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) i_acc[m] = 0;

                auto dot_tile = [&](int tile_idx, uint32_t q0, uint32_t q1) __attribute__((always_inline)) {
                    const uint32_t x_off = x_w_base + static_cast<uint32_t>(tile_idx) * 4u;
                    auto dot_tok = [&](uint2 xv, int32_t& acc_m) __attribute__((always_inline)) {
                        acc_m = hix2_v6_sdot4(q0, xv.x, acc_m);
                        acc_m = hix2_v6_sdot4(q1, xv.y, acc_m);
                    };
                    if (m_cnt == static_cast<uint32_t>(MAX_M)) {
                        if constexpr (MAX_M == 6) {
                            const uint2 xv0 = *reinterpret_cast<const uint2*>(&s_buf.x_u32[0][x_off]);
                            const uint2 xv1 = *reinterpret_cast<const uint2*>(&s_buf.x_u32[1][x_off]);
                            const uint2 xv2 = *reinterpret_cast<const uint2*>(&s_buf.x_u32[2][x_off]);
                            const uint2 xv3 = *reinterpret_cast<const uint2*>(&s_buf.x_u32[3][x_off]);
                            dot_tok(xv0, i_acc[0]);
                            dot_tok(xv1, i_acc[1]);
                            const uint2 xv4 = *reinterpret_cast<const uint2*>(&s_buf.x_u32[4][x_off]);
                            const uint2 xv5 = *reinterpret_cast<const uint2*>(&s_buf.x_u32[5][x_off]);
                            dot_tok(xv2, i_acc[2]);
                            dot_tok(xv3, i_acc[3]);
                            dot_tok(xv4, i_acc[4]);
                            dot_tok(xv5, i_acc[5]);
                        } else {
                            uint2 xv[MAX_M];
                            #pragma unroll
                            for (int m = 0; m < MAX_M; ++m) {
                                xv[m] = *reinterpret_cast<const uint2*>(&s_buf.x_u32[m][x_off]);
                            }
                            #pragma unroll
                            for (int m = 0; m < MAX_M; ++m) {
                                dot_tok(xv[m], i_acc[m]);
                            }
                        }
                    } else {
                        const uint2 xv0 = *reinterpret_cast<const uint2*>(&s_buf.x_u32[0][x_off]);
                        const uint2 xv1 = (m_cnt > 1u) ? *reinterpret_cast<const uint2*>(&s_buf.x_u32[1][x_off]) : make_uint2(0u, 0u);
                        const uint2 xv2 = (m_cnt > 2u) ? *reinterpret_cast<const uint2*>(&s_buf.x_u32[2][x_off]) : make_uint2(0u, 0u);
                        const uint2 xv3 = (m_cnt > 3u) ? *reinterpret_cast<const uint2*>(&s_buf.x_u32[3][x_off]) : make_uint2(0u, 0u);
                        uint2 xv4 = make_uint2(0u, 0u);
                        uint2 xv5 = make_uint2(0u, 0u);
                        uint2 xv6 = make_uint2(0u, 0u);
                        uint2 xv7 = make_uint2(0u, 0u);
                        if constexpr (MAX_M > 4) {
                            if (m_cnt > 4u) xv4 = *reinterpret_cast<const uint2*>(&s_buf.x_u32[4][x_off]);
                            if (m_cnt > 5u) xv5 = *reinterpret_cast<const uint2*>(&s_buf.x_u32[5][x_off]);
                            if constexpr (MAX_M > 6) {
                                if (m_cnt > 6u) xv6 = *reinterpret_cast<const uint2*>(&s_buf.x_u32[6][x_off]);
                                if (m_cnt > 7u) xv7 = *reinterpret_cast<const uint2*>(&s_buf.x_u32[7][x_off]);
                            }
                        }
                        dot_tok(xv0, i_acc[0]);
                        if (m_cnt > 1u) dot_tok(xv1, i_acc[1]);
                        if (m_cnt > 2u) dot_tok(xv2, i_acc[2]);
                        if (m_cnt > 3u) dot_tok(xv3, i_acc[3]);
                        if constexpr (MAX_M > 4) {
                            if (m_cnt > 4u) dot_tok(xv4, i_acc[4]);
                            if (m_cnt > 5u) dot_tok(xv5, i_acc[5]);
                            if constexpr (MAX_M > 6) {
                                if (m_cnt > 6u) dot_tok(xv6, i_acc[6]);
                                if (m_cnt > 7u) dot_tok(xv7, i_acc[7]);
                            }
                        }
                    }
                };

                #pragma nounroll
                for (int kb = pos; kb < seg_end; kb += 4) {
                    const int b_cnt = (seg_end - kb < 4) ? (seg_end - kb) : 4;
                    const uint32_t need_m = (b_cnt == 4) ? 0xFu : ((1u << b_cnt) - 1u);
                    if (!USE_FAST_HOST && (((fast_mask >> kb) & need_m) == need_m)) {
                        uint32_t b_t0 = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>((kb + 0) << 2), static_cast<int>(toff_lane)));
                        uint32_t b_t1 = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>((kb + 1) << 2), static_cast<int>(toff_lane)));
                        uint32_t b_t2 = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>((kb + 2) << 2), static_cast<int>(toff_lane)));
                        uint32_t b_t3 = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>((kb + 3) << 2), static_cast<int>(toff_lane)));
                        asm volatile("" : "+v"(b_t0), "+v"(b_t1), "+v"(b_t2), "+v"(b_t3));
                        const uint32_t to0 = hix2_readfirst_u32(b_t0);
                        const uint32_t to1 = hix2_readfirst_u32(b_t1);
                        const uint32_t to2 = hix2_readfirst_u32(b_t2);
                        const uint32_t to3 = hix2_readfirst_u32(b_t3);
                        const uint32_t nw0 = ((is20_mask >> (kb + 0)) & 1u) ? 26u : 30u;
                        const uint32_t nw1 = ((is20_mask >> (kb + 1)) & 1u) ? 26u : 30u;
                        const uint32_t nw2 = ((is20_mask >> (kb + 2)) & 1u) ? 26u : 30u;
                        const uint32_t nw3 = ((is20_mask >> (kb + 3)) & 1u) ? 26u : 30u;
                        auto step_pair = [&](int p_off, uint32_t wa_lo, uint32_t wb_lo) __attribute__((always_inline)) {
                            const bool f0 = ((is20_mask >> (kb + p_off + 0)) & 1u) != 0u;
                            const bool f1 = ((is20_mask >> (kb + p_off + 1)) & 1u) != 0u;
                            uint32_t wa0, wb0, fr0, wa1, wb1, fr1;
                            pre.shfl_pair(f0, wa_lo, f1, wb_lo, wa0, wb0, fr0, wa1, wb1, fr1);
                            uint32_t q00, q01, q10, q11;
                            pre.decode_from_shfl(f0, wa_lo, wa0, wb0, fr0, q00, q01);
                            pre.decode_from_shfl(f1, wb_lo, wa1, wb1, fr1, q10, q11);
                            dot_tile(kb + p_off + 0, q00, q01);
                            dot_tile(kb + p_off + 1, q10, q11);
                        };
                        if constexpr (!USE_FAST_HOST) {
                            if (b_cnt == 4) {
                                const uint32_t w0 = codes[to0 + ((lane < nw0) ? lane : 0u)];
                                const uint32_t w1 = codes[to1 + ((lane < nw1) ? lane : 0u)];
                                const uint32_t w2 = codes[to2 + ((lane < nw2) ? lane : 0u)];
                                const uint32_t w3 = codes[to3 + ((lane < nw3) ? lane : 0u)];
                                step_pair(0, w0, w1);
                                step_pair(2, w2, w3);
                            } else {
                                const uint32_t w0 = codes[to0 + ((lane < nw0) ? lane : 0u)];
                                const uint32_t w1 = (1 < b_cnt) ? codes[to1 + ((lane < nw1) ? lane : 0u)] : 0u;
                                const uint32_t w2 = (2 < b_cnt) ? codes[to2 + ((lane < nw2) ? lane : 0u)] : 0u;
                                const uint32_t w3 = (3 < b_cnt) ? codes[to3 + ((lane < nw3) ? lane : 0u)] : 0u;
                                for (int t = 0; t < b_cnt; ++t) {
                                    const uint32_t wl = (t == 0) ? w0 : ((t == 1) ? w1 : ((t == 2) ? w2 : w3));
                                    const bool f = ((is20_mask >> (kb + t)) & 1u) != 0u;
                                    uint32_t wa, wb, fr, q0, q1;
                                    pre.shfl_single(f, wl, wa, wb, fr);
                                    pre.decode_from_shfl(f, wl, wa, wb, fr, q0, q1);
                                    dot_tile(kb + t, q0, q1);
                                }
                            }
                        } else {
                            // Slow fallback for mixed/non-aligned fast+slow tiles when all_fast is false
                            const uint32_t w0 = codes[to0 + ((lane < nw0) ? lane : 0u)];
                            const uint32_t w1 = (1 < b_cnt) ? codes[to1 + ((lane < nw1) ? lane : 0u)] : 0u;
                            const uint32_t w2 = (2 < b_cnt) ? codes[to2 + ((lane < nw2) ? lane : 0u)] : 0u;
                            const uint32_t w3 = (3 < b_cnt) ? codes[to3 + ((lane < nw3) ? lane : 0u)] : 0u;
                            if (b_cnt == 4) {
                                step_pair(0, w0, w1);
                                step_pair(2, w2, w3);
                            } else {
                                for (int t = 0; t < b_cnt; ++t) {
                                    const uint32_t wl = (t == 0) ? w0 : ((t == 1) ? w1 : ((t == 2) ? w2 : w3));
                                    const bool f = ((is20_mask >> (kb + t)) & 1u) != 0u;
                                    uint32_t wa, wb, fr, q0, q1;
                                    pre.shfl_single(f, wl, wa, wb, fr);
                                    pre.decode_from_shfl(f, wl, wa, wb, fr, q0, q1);
                                    dot_tile(kb + t, q0, q1);
                                }
                            }
                        }
                    } else {
                        v6_coop_decode_batch4<false, 4>(
                            desc, codes, has_cb3, lane, toff_lane, tcid_lane, kb, b_cnt,
                            [&](int t, uint32_t q0, uint32_t q1) __attribute__((always_inline)) {
                                dot_tile(kb + t, q0, q1);
                            });
                    }
                }

                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < static_cast<int>(m_cnt)) {
                        i_acc[m] += hix2_shfl_xor_i32<1>(i_acc[m]);
                    }
                }
                if ((lane & 1u) == 0u) {
                    const float bs = blk_per_kt ? hix2_h_bits2f(bs_bits) : 1.0f;
                    #pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < static_cast<int>(m_cnt)) {
                            f_acc[m] += static_cast<float>(i_acc[m]) * bs;
                        }
                    }
                }
                pos = seg_end;
            }
            }
        }

        v6_lds_barrier();
    }

    if ((lane & 1u) == 0u) {
        const uint32_t r = lane >> 1;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < static_cast<int>(m_cnt)) s_buf.f[wave_s][r][m] = f_acc[m];
        }
    }

    __syncthreads();
    if (wave_s < m_cnt && lane < 16u) {
        const uint32_t row = rt * 16u + lane;
        const bool apply_rs = (desc_flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
        const float rs = apply_rs ? reinterpret_cast<G_CPTR(float)>(desc->row_scale_va)[row] : 1.0f;
        const float bs = single_blk ? hix2_h_bits2f(blk_scale[row]) : 1.0f;
        G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(x_sc_va);
        const float sc_rb = rs * bs;

        for (uint32_t m = wave_s; m < m_cnt; m += n_waves) {
            const float xs_m = x_sc[get_xrow(m)];
            float sum = 0.0f;
            for (uint32_t w = 0u; w < n_waves; ++w) sum += s_buf.f[w][lane][m];
            const uint32_t op = get_op(m);
            const float val = sum * (xs_m * sc_rb);
            const uint64_t dst_idx = static_cast<uint64_t>(op) * out_stride + row;
            if (out_f32 != 0u) {
                reinterpret_cast<G_PTR(float)>(out_va)[dst_idx] = val;
            } else {
                reinterpret_cast<G_PTR(uint16_t)>(out_va)[dst_idx] = hix2_f2h_bits(val);
            }
        }
    }
}

template <int MAX_M>
__device__ __forceinline__ void v6_gemv_a8_multi_dense_impl(Hix2V5GemvA8Args args) {
    const uint32_t rt = static_cast<uint32_t>(blockIdx.x);
    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * static_cast<uint32_t>(MAX_M);
    if (m_base >= args.m_tokens) return;
    const uint32_t rem = args.m_tokens - m_base;
    const uint32_t m_cnt = (rem < static_cast<uint32_t>(MAX_M)) ? rem : static_cast<uint32_t>(MAX_M);

    G_CPTR(Hix2Hi2V6Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(args.desc_va);
    const uint32_t n_rt = desc->r_total / HIX2_HI2V6_TILE_H;
    if (rt >= n_rt) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    if ((hix2_readfirst_u32(desc->flags) & HIX2_HI2V6_FLAG_SOA) == 0u) {
        v6_gemv_a8_multi_coop_non_soa<MAX_M, false>(
            desc, rt, wave, lane, m_cnt, m_base, 0u, 0u, 0u, 0u,
            args.x_i8_va, args.x_sc_va, args.out_va, args.out_stride, args.out_f32);
        return;
    }
    if (wave >= 4u) return;
    V6MultiRowVal mv = {};
    if (hix2_readfirst_u32(static_cast<uint32_t>(desc->uniform_cid)) == 23u) {
        v6_gemv_a8_multi_dot_soa23<MAX_M, false>(desc, rt, wave, lane, m_cnt, m_base, 0u, 0u, args.x_i8_va, mv);
        v6_gemv_a8_multi_store<MAX_M, false>(desc, rt, wave, lane, m_cnt, m_base, 0u, 0u, 0u, 0u, args.x_sc_va, args.out_va, args.out_stride, args.out_f32, mv);
        return;
    }
    v6_gemv_a8_multi_dot<MAX_M, false>(desc, rt, wave, lane, m_cnt, m_base, 0u, 0u, args.x_i8_va, mv);
    v6_gemv_a8_multi_store<MAX_M, false>(desc, rt, wave, lane, m_cnt, m_base, 0u, 0u, 0u, 0u, args.x_sc_va, args.out_va, args.out_stride, args.out_f32, mv);
}

} // namespace

#include "hi2_v6_gemm_emit.hip"

// ---------------------------------------------------------------------------
// 3. Fused Post-Unrotation + outer_svh row_scale Epilogues (0 LDS, in-place)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(64)
void hix2_v6_unrot_out_128(Hix2V6UnrotOut128Args args) {
    const uint32_t wave_idx = static_cast<uint32_t>(blockIdx.x) * 2u + (static_cast<uint32_t>(threadIdx.x) >> 5);
    const uint32_t tiles_per_tok = args.n_cols >> 7;
    if (wave_idx >= args.m_tokens * tiles_per_tok) return;

    const uint32_t m = ((tiles_per_tok & (tiles_per_tok - 1u)) == 0u)
        ? (wave_idx >> (static_cast<uint32_t>(__ffs(static_cast<int>(tiles_per_tok))) - 1u))
        : (wave_idx / tiles_per_tok);
    const uint32_t t = ((tiles_per_tok & (tiles_per_tok - 1u)) == 0u)
        ? (wave_idx & (tiles_per_tok - 1u))
        : (wave_idx % tiles_per_tok);
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
    const uint32_t tile_col = t * 128u + lane * 4u;
    const uint32_t stride = (args.out_stride != 0u) ? args.out_stride : args.n_cols;
    const uint64_t off = static_cast<uint64_t>(m) * stride + tile_col;
    G_CPTR(float) rs_ptr = reinterpret_cast<G_CPTR(float)>(args.row_scale_va);
    hix2_kir::kir_unrot_out_128_tile<true>(args.in_va, args.out_va, rs_ptr, off, tile_col, args.row_off, args.seed, args.is_f32, lane);
}

extern "C" __global__ __launch_bounds__(64)
void hix2_v6_unrot_out_128_moe(Hix2V6MulRowScaleMoeArgs args) {
    const uint32_t wave_idx = static_cast<uint32_t>(blockIdx.x) * 2u + (static_cast<uint32_t>(threadIdx.x) >> 5);
    const uint32_t tiles_per_tok = args.n_cols >> 7;
    if (wave_idx >= args.pairs * tiles_per_tok) return;

    const uint32_t p = ((tiles_per_tok & (tiles_per_tok - 1u)) == 0u)
        ? (wave_idx >> (static_cast<uint32_t>(__ffs(static_cast<int>(tiles_per_tok))) - 1u))
        : (wave_idx / tiles_per_tok);
    const uint32_t t = ((tiles_per_tok & (tiles_per_tok - 1u)) == 0u)
        ? (wave_idx & (tiles_per_tok - 1u))
        : (wave_idx % tiles_per_tok);
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
    const uint32_t tile_col = t * 128u + lane * 4u;
    const uint64_t off = static_cast<uint64_t>(p) * args.n_cols + tile_col;
    const uint32_t ep_w = (args._pad >> 8) & 0xFFu;
    const uint32_t ep_r = (args._pad >> 16) & 0xFFu;
    const uint32_t geid = hix2_readfirst_u32(reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va)[p]) % args.expert_mod;
    if (ep_w > 1u && ((geid % ep_w) != ep_r)) return;
    const uint32_t eid = (ep_w > 1u) ? (geid / ep_w) : geid;
    const Hix2Hi2V6Desc& d = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(args.descs_va)[eid];
    const bool apply_rs = (d.flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    G_CPTR(float) rs_ptr = (!apply_rs && d.row_scale_va != 0ull) ? reinterpret_cast<G_CPTR(float)>(d.row_scale_va) : nullptr;
    hix2_kir::kir_unrot_out_128_tile<true>(args.inout_va, args.inout_va, rs_ptr, off, tile_col, d.row_off, d.row_seed, args._pad & 1u, lane);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_v6_mul_row_scale(Hix2V6MulRowScaleArgs args) {
    const uint32_t idx = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t total = args.m_tokens * args.n_cols;
    if (idx >= total) return;
    const uint32_t m = idx / args.n_cols;
    const uint32_t c = idx - m * args.n_cols;
    const float rs = reinterpret_cast<G_CPTR(float)>(args.row_scale_va)[c];
    const uint64_t off = static_cast<uint64_t>(m) * args.out_stride + c;
    if (args.is_f32 != 0u) {
        G_PTR(float) p = reinterpret_cast<G_PTR(float)>(args.inout_va);
        p[off] = p[off] * rs;
    } else {
        G_PTR(uint16_t) p = reinterpret_cast<G_PTR(uint16_t)>(args.inout_va);
        p[off] = hix2_f2h_bits(hix2_h_bits2f(p[off]) * rs);
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_v6_mul_row_scale_moe(Hix2V6MulRowScaleMoeArgs args) {
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t p = static_cast<uint32_t>(blockIdx.y);
    if (p >= args.pairs || c >= args.n_cols) return;
    const uint32_t ep_w = (args._pad >> 8) & 0xFFu;
    const uint32_t ep_r = (args._pad >> 16) & 0xFFu;
    const uint32_t geid = static_cast<uint32_t>(reinterpret_cast<G_CPTR(int32_t)>(args.router_ids_va)[p]) % args.expert_mod;
    if (ep_w > 1u && ((geid % ep_w) != ep_r)) return;
    const uint32_t eid = (ep_w > 1u) ? (geid / ep_w) : geid;
    const Hix2Hi2V6Desc& d = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(args.descs_va)[eid];
    const float rs = reinterpret_cast<G_CPTR(float)>(d.row_scale_va)[c];
    const uint64_t off = static_cast<uint64_t>(p) * args.n_cols + c;
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(args.inout_va);
    out[off] = hix2_f2h_bits(hix2_h_bits2f(out[off]) * rs);
}
