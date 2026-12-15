#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_hi2_v4.h"
#include "hix2_wmma.h"

static constexpr int kPrefillA16BM = 32;
static constexpr int kPrefillA16BN = 256;
static constexpr int kPrefillA16BK = 128;
static constexpr int kPrefillA16NT = 128;
static constexpr int kPrefillA16LdsStride = kPrefillA16BK + 8;  // 136 FP16s = 272 B (avoids RDNA3 bank conflicts)

// ---------------------------------------------------------------------------
// HI2 A16 Single-Copy Tiled Prefill GEMM:
//   - Reuses hix2_moe_sort_tiles_prefill (sorted_ids, cta_info, num_ctas)
//   - Takes FP16 rotated activations x_rot[pairs, k_pad] (passed in args.x_i8_va)
//   - RDNA3 (gfx11xx): BM=32, BN=256, BK=128, NT=128, Wave32 WMMA f32_16x16x16_f16
//   - RDNA2 (gfx103x): BM=32, BN=256, BK=128, NT=128, Wave32 v_dot2_f32_f16
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(kPrefillA16NT)
void hix2_moe_prefill_a16(Hix2MoePrefillA8Args args) {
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
    const uint32_t t3 = (c3 + 255u) >> 8;
    const uint32_t t4 = (c4 + 255u) >> 8;
    const uint32_t t2 = (c2 + 255u) >> 8;
    const uint32_t by = static_cast<uint32_t>(blockIdx.y);
    if (by >= t3 + t4 + t2) return;

    constexpr int kCPR = kPrefillA16BK / 8;  // 16 uint4s/row (8 FP16s/uint4)
    constexpr int kNS = (kPrefillA16BM * kCPR) / kPrefillA16NT;  // 4 uint4s/thread
    __shared__ __attribute__((aligned(16))) uint16_t lds_a[kPrefillA16BM * kPrefillA16LdsStride];
    __shared__ int32_t sh_id[kPrefillA16BM];
    __shared__ union {
        uint32_t i4_pair[256];
        uint2 i2_quad[256];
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
    if (tid < kPrefillA16BM) {
        const int32_t pid = (tid < ci.count) ? sorted_ids[ci.start + tid] : -1;
        const bool ok = (pid >= 0 && static_cast<uint32_t>(pid) < args.pairs);
        sh_id[tid] = ok ? pid : -1;
    }

    const uint32_t cb3_pos_lo = __builtin_amdgcn_readfirstlane(desc->cb3_pack[0]);
    const uint32_t cb3_pos_hi = __builtin_amdgcn_readfirstlane(desc->cb3_pack[1]);
    const uint32_t cb3_neg_lo = __builtin_amdgcn_readfirstlane(desc->cb3_pack[2]);
    const uint32_t cb3_neg_hi = __builtin_amdgcn_readfirstlane(desc->cb3_pack[3]);
    const bool sym = (cb3_neg_lo == cb3_pos_lo) && (cb3_neg_hi == (cb3_pos_hi ^ 0x80808080u));

    if (mode == 1) {
        G_CPTR(uint16_t) cb4 = reinterpret_cast<G_CPTR(uint16_t)>(desc->cb4_va);
        for (int t = tid; t < 256; t += kPrefillA16NT) {
            const uint32_t u = static_cast<uint32_t>(t);
            const uint32_t c0 = cb4[u & 0xFu];
            const uint32_t c1 = cb4[u >> 4];
            lds_lut.i4_pair[t] = c0 | (c1 << 16);
        }
    } else if (mode == 2) {
        G_CPTR(uint16_t) cb2 = reinterpret_cast<G_CPTR(uint16_t)>(desc->cb2_va);
        for (int t = tid; t < 256; t += kPrefillA16NT) {
            const uint32_t u = static_cast<uint32_t>(t);
            const uint32_t e0 = cb2[u & 3u];
            const uint32_t e1 = cb2[(u >> 2) & 3u];
            const uint32_t e2 = cb2[(u >> 4) & 3u];
            const uint32_t e3 = cb2[(u >> 6) & 3u];
            lds_lut.i2_quad[t] = make_uint2(e0 | (e1 << 16), e2 | (e3 << 16));
        }
    }
    __syncthreads();

    const int nrg = __builtin_amdgcn_readfirstlane((ci.count + 7) >> 3);
    const int nrows = __builtin_amdgcn_readfirstlane((kPrefillA16BM < (nrg * 8)) ? kPrefillA16BM : (nrg * 8));
    const int u_mode = __builtin_amdgcn_readfirstlane(mode);
    const int u_b_start = __builtin_amdgcn_readfirstlane(b_start);
    const int u_b_count = __builtin_amdgcn_readfirstlane(b_count);
    const int u_local_tile = __builtin_amdgcn_readfirstlane(local_tile);
    const bool u_sym = (__builtin_amdgcn_readfirstlane(sym ? 1 : 0) != 0);
    const int b_pad = __builtin_amdgcn_readfirstlane((u_b_count + 3) & ~3);
    const int k = __builtin_amdgcn_readfirstlane(static_cast<int>(desc->k_pad));
    const int nchunks = __builtin_amdgcn_readfirstlane(k / kPrefillA16BK);
    G_CPTR(uint16_t) x_rot = reinterpret_cast<G_CPTR(uint16_t)>(args.x_i8_va);

#if defined(HIX2_RDNA3)
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const bool lo_half = (lane < 16);
    const int wave_n0 = u_local_tile * kPrefillA16BN + wave * 64;
    const bool wave_active = (wave_n0 < u_b_count);
    G_CPTR(uint32_t) bp = w_base_va;

    hix2_f32x8 acc[2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) acc[mi][ni] = hix2_f32x8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    for (int ck = 0; ck < nchunks; ++ck) {
        const int64_t k0 = static_cast<int64_t>(ck) * kPrefillA16BK;
        #pragma unroll
        for (int i = 0; i < kNS; ++i) {
            const int idx = tid + i * kPrefillA16NT;
            const int r = idx >> 4;
            const int ch = idx & 15;
            const int xrow = sh_id[r];
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (xrow >= 0 && r < nrows) {
                v = *reinterpret_cast<G_CPTR(uint4)>(x_rot + static_cast<int64_t>(xrow) * k + k0 + ch * 8);
            }
            *reinterpret_cast<uint4*>(lds_a + r * kPrefillA16LdsStride + ch * 8) = v;
        }
        __syncthreads();

        if (wave_active) {
            uint32_t w1_save[2] = {0u, 0u};
            uint32_t w2_save[2] = {0u, 0u};
            #pragma unroll 1
            for (int step = 0; step < 8; ++step) {
                const uint16_t* a_step = lds_a + step * 16;
                const v4u32 a0_lo = *reinterpret_cast<const v4u32*>(a_step + l16 * kPrefillA16LdsStride);
                const v4u32 a0_hi = *reinterpret_cast<const v4u32*>(a_step + l16 * kPrefillA16LdsStride + 8);
                const hix2_f16x16 a0 = hix2_wmma_pack_f16x16(a0_lo, a0_hi);
                hix2_f16x16 a1 = a0;
                if (nrg > 2) {
                    const v4u32 a1_lo = *reinterpret_cast<const v4u32*>(a_step + (16 + l16) * kPrefillA16LdsStride);
                    const v4u32 a1_hi = *reinterpret_cast<const v4u32*>(a_step + (16 + l16) * kPrefillA16LdsStride + 8);
                    a1 = hix2_wmma_pack_f16x16(a1_lo, a1_hi);
                }

                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    uint32_t q[8];
                    const int r = wave_n0 + j * 32 + lane;
                    const bool ok = (r < u_b_count);
                    if (u_mode == 0) {
                        if ((step & 1) == 0) {
                            const uint32_t w0 = ok ? bp[r] : 0u;
                            w1_save[j] = ok ? bp[r + b_pad] : 0u;
                            w2_save[j] = ok ? bp[r + 2 * b_pad] : 0u;
                            hix2_decode8_i3(w0, w2_save[j], u_sym, cb3_pos_lo, cb3_pos_hi, cb3_neg_lo, cb3_neg_hi, q);
                        } else {
                            hix2_decode8_i3(w1_save[j], w2_save[j] >> 16, u_sym, cb3_pos_lo, cb3_pos_hi, cb3_neg_lo, cb3_neg_hi, q);
                        }
                    } else if (u_mode == 1) {
                        const uint32_t w0 = ok ? bp[r] : 0u;
                        const uint32_t w1 = ok ? bp[r + b_pad] : 0u;
                        q[0] = lds_lut.i4_pair[w0 & 0xFFu];
                        q[1] = lds_lut.i4_pair[(w0 >> 8) & 0xFFu];
                        q[2] = lds_lut.i4_pair[(w0 >> 16) & 0xFFu];
                        q[3] = lds_lut.i4_pair[w0 >> 24];
                        q[4] = lds_lut.i4_pair[w1 & 0xFFu];
                        q[5] = lds_lut.i4_pair[(w1 >> 8) & 0xFFu];
                        q[6] = lds_lut.i4_pair[(w1 >> 16) & 0xFFu];
                        q[7] = lds_lut.i4_pair[w1 >> 24];
                    } else {
                        const uint32_t w0 = ok ? bp[r] : 0u;
                        const uint2 d0 = lds_lut.i2_quad[w0 & 0xFFu];
                        const uint2 d1 = lds_lut.i2_quad[(w0 >> 8) & 0xFFu];
                        const uint2 d2 = lds_lut.i2_quad[(w0 >> 16) & 0xFFu];
                        const uint2 d3 = lds_lut.i2_quad[w0 >> 24];
                        q[0] = d0.x; q[1] = d0.y;
                        q[2] = d1.x; q[3] = d1.y;
                        q[4] = d2.x; q[5] = d2.y;
                        q[6] = d3.x; q[7] = d3.y;
                    }

                    hix2_u32x8 b_lo_w, b_hi_w;
                    #pragma unroll
                    for (int s = 0; s < 8; ++s) {
                        const uint32_t peer = hix2_shfl_xor_u32<16>(q[s]);
                        b_lo_w[s] = lo_half ? q[s] : peer;
                        b_hi_w[s] = lo_half ? peer : q[s];
                    }
                    const hix2_f16x16 b_lo = __builtin_bit_cast(hix2_f16x16, b_lo_w);
                    const hix2_f16x16 b_hi = __builtin_bit_cast(hix2_f16x16, b_hi_w);
                    acc[0][2 * j] = hix2_wmma_f32_f16(a0, b_lo, acc[0][2 * j]);
                    acc[0][2 * j + 1] = hix2_wmma_f32_f16(a0, b_hi, acc[0][2 * j + 1]);
                    if (nrg > 2) {
                        acc[1][2 * j] = hix2_wmma_f32_f16(a1, b_lo, acc[1][2 * j]);
                        acc[1][2 * j + 1] = hix2_wmma_f32_f16(a1, b_hi, acc[1][2 * j + 1]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }

                if (u_mode == 0) {
                    if ((step & 1) == 0) bp += 3 * b_pad;
                } else if (u_mode == 1) {
                    bp += 2 * b_pad;
                } else {
                    bp += b_pad;
                }
            }
        }
        __syncthreads();
    }

    if (!wave_active) return;
    G_CPTR(uint16_t) rsc_f16 = reinterpret_cast<G_CPTR(uint16_t)>(desc->row_scale_va);
    G_CPTR(uint16_t) row_id = reinterpret_cast<G_CPTR(uint16_t)>(desc->row_id_va);
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(args.out_f16_va);
    const int64_t out_stride = static_cast<int64_t>(args.out_stride);

    float sc[4];
    int32_t dst_col[4];
    const int col16 = hix2_wmma_col(lane);
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int r = wave_n0 + ni * 16 + col16;
        if (r < u_b_count) {
            const int grow = u_b_start + r;
            sc[ni] = hix2_h_bits2f(rsc_f16[grow]);
            dst_col[ni] = static_cast<int32_t>(row_id[grow]);
        } else {
            sc[ni] = 0.0f;
            dst_col[ni] = -1;
        }
    }

    const int n_m_tiles = (nrg > 2) ? 2 : 1;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        if (mi < n_m_tiles) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m = mi * 16 + hix2_wmma_row(lane, i);
                const int32_t pid = sh_id[m];
                if (pid >= 0) {
                    const int64_t row_off = static_cast<int64_t>(pid) * out_stride;
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int32_t col = dst_col[ni];
                        if (col >= 0) {
                            out[row_off + col] = hix2_f2h_bits(acc[mi][ni][i] * sc[ni]);
                        }
                    }
                }
            }
        }
    }
#else
    const int n = u_local_tile * kPrefillA16BN + tid * 2;
    const bool active = n < u_b_count;
    G_CPTR(uint32_t) bp = w_base_va + n;

    float acc[kPrefillA16BM][2];
    #pragma unroll
    for (int m = 0; m < kPrefillA16BM; ++m) {
        acc[m][0] = 0.0f;
        acc[m][1] = 0.0f;
    }

    for (int ck = 0; ck < nchunks; ++ck) {
        const int64_t k0 = static_cast<int64_t>(ck) * kPrefillA16BK;
        #pragma unroll
        for (int i = 0; i < kNS; ++i) {
            const int idx = tid + i * kPrefillA16NT;
            const int r = idx >> 4;
            const int ch = idx & 15;
            const int xrow = sh_id[r];
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (xrow >= 0 && r < nrows) {
                v = *reinterpret_cast<G_CPTR(uint4)>(x_rot + static_cast<int64_t>(xrow) * k + k0 + ch * 8);
            }
            *reinterpret_cast<uint4*>(lds_a + r * kPrefillA16LdsStride + ch * 8) = v;
        }
        __syncthreads();

        if (active) {
            uint2 w0_save = make_uint2(0u, 0u);
            uint2 w2_save = make_uint2(0u, 0u);
            #pragma unroll 1
            for (int step = 0; step < 8; ++step) {
                if (u_mode == 0) {
                    if ((step & 1) == 0) {
                        w0_save = *reinterpret_cast<G_CPTR(uint2)>(bp);
                        w2_save = *reinterpret_cast<G_CPTR(uint2)>(bp + 2 * b_pad);
                    } else {
                        w0_save = *reinterpret_cast<G_CPTR(uint2)>(bp + b_pad);
                        bp += 3 * b_pad;
                    }
                } else if (u_mode == 1) {
                    w0_save = *reinterpret_cast<G_CPTR(uint2)>(bp);
                    w2_save = *reinterpret_cast<G_CPTR(uint2)>(bp + b_pad);
                    bp += 2 * b_pad;
                } else {
                    w0_save = *reinterpret_cast<G_CPTR(uint2)>(bp);
                    bp += b_pad;
                }

                #pragma unroll 1
                for (int sub = 0; sub < 2; ++sub) {
                    uint32_t q[2][4];
                    if (u_mode == 0) {
                        const uint32_t s_shift = static_cast<uint32_t>(((step & 1) * 16) + (sub * 8));
                        const uint32_t w_shift = static_cast<uint32_t>(sub * 16);
                        const uint32_t wa[2] = {w0_save.x >> w_shift, w0_save.y >> w_shift};
                        const uint32_t sa[2] = {w2_save.x >> s_shift, w2_save.y >> s_shift};
                        #pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            if (u_sym) {
                                #pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    q[j][i] = hix2_decode_i3_pair_sym(wa[j] >> (4 * i), sa[j] >> (2 * i), cb3_pos_lo, cb3_pos_hi);
                                }
                            } else {
                                #pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    q[j][i] = hix2_decode_i3_pair(wa[j] >> (4 * i), sa[j] >> (2 * i), cb3_pos_lo, cb3_pos_hi, cb3_neg_lo, cb3_neg_hi);
                                }
                            }
                        }
                    } else if (u_mode == 1) {
                        const uint32_t wa[2] = {(sub == 0) ? w0_save.x : w2_save.x, (sub == 0) ? w0_save.y : w2_save.y};
                        #pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            q[j][0] = lds_lut.i4_pair[wa[j] & 0xFFu];
                            q[j][1] = lds_lut.i4_pair[(wa[j] >> 8) & 0xFFu];
                            q[j][2] = lds_lut.i4_pair[(wa[j] >> 16) & 0xFFu];
                            q[j][3] = lds_lut.i4_pair[wa[j] >> 24];
                        }
                    } else {
                        const uint32_t b_shift = static_cast<uint32_t>(sub * 16);
                        const uint32_t wa[2] = {w0_save.x >> b_shift, w0_save.y >> b_shift};
                        #pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            const uint2 d0 = lds_lut.i2_quad[wa[j] & 0xFFu];
                            const uint2 d1 = lds_lut.i2_quad[(wa[j] >> 8) & 0xFFu];
                            q[j][0] = d0.x;
                            q[j][1] = d0.y;
                            q[j][2] = d1.x;
                            q[j][3] = d1.y;
                        }
                    }

                    const uint16_t* a_sub = lds_a + step * 16 + sub * 8;
                    #pragma unroll
                    for (int rg = 0; rg < 4; ++rg) {
                        if (rg < nrg) {
                            #pragma unroll
                            for (int mi = 0; mi < 8; ++mi) {
                                const int m = rg * 8 + mi;
                                const uint4 av = *reinterpret_cast<const uint4*>(a_sub + m * kPrefillA16LdsStride);
                                #pragma unroll
                                for (int j = 0; j < 2; ++j) {
                                    float c = acc[m][j];
                                    c = hix2_dot2_u32(q[j][0], av.x, c);
                                    c = hix2_dot2_u32(q[j][1], av.y, c);
                                    c = hix2_dot2_u32(q[j][2], av.z, c);
                                    c = hix2_dot2_u32(q[j][3], av.w, c);
                                    acc[m][j] = c;
                                }
                                if ((mi & 3) == 3) __builtin_amdgcn_sched_barrier(0);
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!active) return;
    G_CPTR(uint16_t) rsc_f16 = reinterpret_cast<G_CPTR(uint16_t)>(desc->row_scale_va);
    G_CPTR(uint16_t) row_id = reinterpret_cast<G_CPTR(uint16_t)>(desc->row_id_va);
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(args.out_f16_va);
    const int64_t out_stride = static_cast<int64_t>(args.out_stride);

    float sc[2] = {0.0f, 0.0f};
    int32_t dst_col[2] = {-1, -1};
    if (n < u_b_count) {
        const int grow = u_b_start + n;
        sc[0] = hix2_h_bits2f(rsc_f16[grow]);
        dst_col[0] = static_cast<int32_t>(row_id[grow]);
    }
    if (n + 1 < u_b_count) {
        const int grow = u_b_start + n + 1;
        sc[1] = hix2_h_bits2f(rsc_f16[grow]);
        dst_col[1] = static_cast<int32_t>(row_id[grow]);
    }
    const bool contig2 = (n + 1 < u_b_count) && ((out_stride & 1) == 0) && ((dst_col[0] & 1) == 0) &&
        (dst_col[1] == dst_col[0] + 1);

    #pragma unroll
    for (int rg = 0; rg < 4; ++rg) {
        if (rg < nrg) {
            #pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                const int m = rg * 8 + mi;
                const int32_t pid = sh_id[m];
                if (pid >= 0) {
                    const int64_t row_off = static_cast<int64_t>(pid) * out_stride;
                    if (contig2) {
                        const uint32_t p01 = hix2_pack_h2_bits(acc[m][0] * sc[0], acc[m][1] * sc[1]);
                        *reinterpret_cast<G_PTR(uint32_t)>(out + row_off + dst_col[0]) = p01;
                    } else {
                        if (dst_col[0] >= 0) out[row_off + dst_col[0]] = hix2_f2h_bits(acc[m][0] * sc[0]);
                        if (dst_col[1] >= 0) out[row_off + dst_col[1]] = hix2_f2h_bits(acc[m][1] * sc[1]);
                    }
                }
            }
        }
    }
#endif
}
