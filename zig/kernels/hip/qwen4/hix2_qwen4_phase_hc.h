// Shared Qwen4 megakernel phase helpers: profiling marks, HyperConnections
// norm, and HyperConnections combine+norm. Header is LDS-agnostic: callers pass
// their own reduction / S_x4 shared buffers explicitly.
#pragma once

#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_mega_sync.h"

// Kernel wrapper attributes. Keep each exported kernel's launch bounds and
// waves-per-EU attribute identical to the per-kernel declarations they replace.
#define HIX2_QWEN4_MEGA_LAUNCH_BOUNDS __launch_bounds__(kMegaThreads)
#define HIX2_QWEN4_MEGA_WAVES_PER_EU_ATTR __attribute__((amdgpu_waves_per_eu(8, 16)))
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1151__)
#define HIX2_QWEN4_MEGA_GFX11_WAVES_ATTR __attribute__((amdgpu_waves_per_eu(8, 16)))
#else
#define HIX2_QWEN4_MEGA_GFX11_WAVES_ATTR __attribute__((amdgpu_waves_per_eu(8, 16)))
#endif
#define HIX2_QWEN4_MOE_VERIFY_KERNEL_ATTR \
    __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 12)))

#define HIX2_QWEN4_MEGA_KERNEL(NAME, ARGS_T, ARG) \
    extern "C" __global__ HIX2_QWEN4_MEGA_LAUNCH_BOUNDS \
    HIX2_QWEN4_MEGA_WAVES_PER_EU_ATTR \
    void NAME(ARGS_T ARG)

#define HIX2_QWEN4_MEGA_KERNEL_GFX11(NAME, ARGS_T, ARG) \
    extern "C" __global__ HIX2_QWEN4_MEGA_LAUNCH_BOUNDS \
    HIX2_QWEN4_MEGA_GFX11_WAVES_ATTR \
    void NAME(ARGS_T ARG)

#define HIX2_QWEN4_MOE_VERIFY_KERNEL(NAME, ARGS_T, ARG) \
    extern "C" __global__ HIX2_QWEN4_MOE_VERIFY_KERNEL_ATTR \
    void NAME(ARGS_T ARG)

template <bool Uniform>
__device__ __forceinline__ uint32_t hix2_qwen4_phase_u32(uint32_t v) {
    if constexpr (Uniform) {
        return hix2_uniform_u32<false>(v);
    } else {
        return v;
    }
}

__device__ __forceinline__ uint64_t hix2_qwen4_profile_va(G_CPTR(Hix2Qwen4MegaState) st) {
    return st->profile_va;
}

__device__ __forceinline__ uint64_t hix2_qwen4_profile_va(G_CPTR(Hix2Qwen4VerifyState) st) {
    return st->step_pkt_va + 256ull;
}

__device__ __forceinline__ void hix2_qwen4_prof_mark_va(uint64_t prof_va, uint32_t bucket) {
    if (__builtin_expect(prof_va != 0ull, 0)) {
        const uint64_t now = gpu_wall_clock64();
        G_PTR(uint64_t) p = reinterpret_cast<G_PTR(uint64_t)>(prof_va);
        if (bucket < 31u) {
            p[bucket] += now - p[31];
        }
        p[31] = now;
    }
}

template <bool EnableProfile, typename StateT>
__device__ __forceinline__ void hix2_qwen4_prof_mark(
    G_CPTR(StateT) st,
    uint32_t bucket,
    uint32_t cta,
    uint32_t tid) {
    if constexpr (EnableProfile) {
        if (hix2_uniform_u32<true>(hix2_phase_u32(cta)) == 0u && hix2_phase_u32(tid) == 0u) {
            hix2_qwen4_prof_mark_va(hix2_qwen4_profile_va(st), bucket);
        }
    } else {
        (void)st; (void)bucket; (void)cta; (void)tid;
    }
}

template <bool EnableProfile, typename StateT>
__device__ __forceinline__ void hix2_qwen4_prof_mark(
    uint64_t state_va,
    uint32_t bucket,
    uint32_t cta,
    uint32_t tid) {
    if constexpr (EnableProfile) {
        if (hix2_uniform_u32<true>(hix2_phase_u32(cta)) == 0u && hix2_phase_u32(tid) == 0u) {
            const uint64_t prof_va = hix2_qwen4_profile_va(
                reinterpret_cast<G_CPTR(StateT)>(hix2_uniform_u64<true>(state_va)));
            hix2_qwen4_prof_mark_va(prof_va, bucket);
        }
    } else {
        (void)state_va; (void)bucket; (void)cta; (void)tid;
    }
}

template <typename StateT, bool UniformFields = false, bool SingleToken = false>
__device__ __forceinline__ void hix2_qwen4_hc_norm_f16(
    G_CPTR(StateT) st,
    uint64_t norm_va,
    uint32_t m_tokens,
    uint32_t cta,
    uint32_t tid,
    uint32_t mega_ctas,
    float* lds_red) {
    const uint32_t H = hix2_qwen4_phase_u32<UniformFields>(st->hidden_size);
    const uint32_t HC = hix2_qwen4_phase_u32<UniformFields>(st->hc_count);
    const float eps = st->rms_eps;
    uint32_t tot_tc;
    if constexpr (SingleToken) {
        tot_tc = HC;
    } else {
        tot_tc = hix2_qwen4_phase_u32<UniformFields>(m_tokens * HC);
    }
    const uint32_t nv4 = H >> 3;
    const bool can_v4 = ((H & 7u) == 0u) && (((st->s_va | norm_va | st->s_hat_va) & 15ull) == 0ull);
    G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(norm_va);

    for (uint32_t tc = cta; tc < tot_tc; tc += mega_ctas) {
        uint32_t t = 0u;
        uint32_t c = tc;
        if constexpr (!SingleToken) {
            t = tc / HC;
            c = tc - t * HC;
        }
        uint64_t s_off;
        uint64_t n_off;
        if constexpr (SingleToken) {
            s_off = static_cast<uint64_t>(c) * H;
            n_off = s_off;
        } else {
            s_off = (static_cast<uint64_t>(t) * HC + c) * H;
            n_off = static_cast<uint64_t>(c) * H;
        }
        G_CPTR(uint16_t) x_p = reinterpret_cast<G_CPTR(uint16_t)>(st->s_va) + s_off;
        G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(st->s_hat_va) + s_off;
        G_CPTR(uint16_t) w_p = nw + n_off;
        if (can_v4 && nv4 <= 256u) {
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            float sq = 0.0f;
            if (tid < nv4) {
                xv = reinterpret_cast<G_CPTR(uint4)>(x_p)[tid];
                const uint32_t words[4] = { xv.x, xv.y, xv.z, xv.w };
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float a, b;
                    hix2_unpack_h2_word(words[k], a, b);
                    sq += a * a + b * b;
                }
            }
            const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + eps);
            if (tid < nv4) {
                const uint4 wv = reinterpret_cast<G_CPTR(uint4)>(w_p)[tid];
                const uint32_t xw[4] = { xv.x, xv.y, xv.z, xv.w };
                const uint32_t ww[4] = { wv.x, wv.y, wv.z, wv.w };
                uint32_t ow[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float x0, x1, w0, w1;
                    hix2_unpack_h2_word(xw[k], x0, x1);
                    hix2_unpack_h2_word(ww[k], w0, w1);
                    ow[k] = hix2_pack_h2_bits((x0 * inv_rms) * (1.0f + w0), (x1 * inv_rms) * (1.0f + w1));
                }
                reinterpret_cast<G_PTR(uint4)>(out_p)[tid] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
            }
        } else {
            float sq = 0.0f;
            for (uint32_t i = tid; i < H; i += 256u) {
                const float x = hix2_h_bits2f(x_p[i]);
                sq += x * x;
            }
            const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + eps);
            for (uint32_t i = tid; i < H; i += 256u) {
                out_p[i] = hix2_f2h_bits((hix2_h_bits2f(x_p[i]) * inv_rms) * (1.0f + hix2_h_bits2f(w_p[i])));
            }
        }
        if (tc + mega_ctas < tot_tc) __syncthreads();
    }
}

template <typename StateT, bool IsVerify, bool IS_V6, bool IsMtp, bool UniformFields>
__device__ __forceinline__ void hix2_qwen4_hc_combine_norm_core(
    G_CPTR(StateT) st,
    float* lds_red,
    uint4* s_x4,
    uint32_t m_tokens,
    uint64_t next_norm_va,
    uint64_t attn_desc_va,
    uint32_t attn_grid_sk,
    float attn_x_sc,
    uint32_t cta,
    uint32_t tid,
    uint32_t mega_ctas) {
    const uint32_t H = hix2_qwen4_phase_u32<UniformFields>(st->hidden_size);
    const uint32_t HC = hix2_qwen4_phase_u32<UniformFields>(st->hc_count);
    const float inv_hc = st->inv_hc;
    const float eps = st->rms_eps;

    uint32_t attn_s_grid = 1u;
    if constexpr (!IS_V6) {
        attn_s_grid = hix2_qwen4_phase_u32<UniformFields>(attn_grid_sk);
    }
    G_CPTR(float) attn_rs = nullptr;
    if constexpr (!IS_V6) {
        if (attn_s_grid > 1u) {
            attn_rs = reinterpret_cast<G_CPTR(float)>(
                reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(attn_desc_va)->row_scale_va);
        }
    }
    constexpr bool UseAttnGrid = (!IS_V6 && !IsVerify);
    uint32_t hv4 = 0u;
    uint64_t m_stride_u4 = 0ull;
    if constexpr (UseAttnGrid) {
        hv4 = H >> 2;
        m_stride_u4 = static_cast<uint64_t>(m_tokens) * hv4;
    }

    uint32_t tot_tc;
    if constexpr (IsMtp) {
        tot_tc = HC;
    } else {
        tot_tc = hix2_qwen4_phase_u32<UniformFields>(m_tokens * HC);
    }
    const uint32_t nv4 = H >> 3;
    const bool fast_v4_base = ((H & 7u) == 0u) && (((st->s_va | st->sub_out_va) & 15ull) == 0ull);
    bool fast_v4;
    if constexpr (IsMtp) {
        fast_v4 = fast_v4_base && (nv4 <= 512u) &&
                  (((st->s_hat_va | next_norm_va) & 15ull) == 0ull);
    } else {
        bool attn_ok = true;
        if constexpr (!IS_V6) {
            attn_ok = (attn_s_grid <= 1u) || ((reinterpret_cast<uint64_t>(attn_rs) & 15ull) == 0ull);
        }
        fast_v4 = fast_v4_base && (nv4 <= 1536u) && attn_ok;
    }
    bool fast_hat_v4 = false;
    if constexpr (!IsMtp) {
        fast_hat_v4 = fast_v4 && (next_norm_va != 0ull) &&
                      (((st->s_hat_va | next_norm_va) & 15ull) == 0ull);
    }
    G_CPTR(uint16_t) inj_p = reinterpret_cast<G_CPTR(uint16_t)>(st->hc_inj_va);

    for (uint32_t tc = cta; tc < tot_tc; tc += mega_ctas) {
        uint32_t t = 0u;
        uint32_t c = tc;
        if constexpr (!IsMtp) {
            t = tc / HC;
            c = tc - t * HC;
        }
        const float alpha = 2.0f / (1.0f + hw_exp2_f32(-(hix2_h_bits2f(inj_p[static_cast<uint64_t>(t) * HC + c]) * inv_hc) * HIX2_LOG2E));
        uint64_t s_off;
        uint64_t sub_off;
        uint64_t n_off;
        if constexpr (IsMtp) {
            s_off = static_cast<uint64_t>(c) * H;
            sub_off = 0ull;
            n_off = s_off;
        } else {
            s_off = (static_cast<uint64_t>(t) * HC + c) * H;
            sub_off = static_cast<uint64_t>(t) * H;
            n_off = static_cast<uint64_t>(c) * H;
        }
        if (fast_v4) {
            if constexpr (IsMtp) {
                uint4 out_p[2];
                float sq = 0.0f;
                G_PTR(uint4) s4 = reinterpret_cast<G_PTR(uint4)>(reinterpret_cast<G_PTR(uint16_t)>(st->s_va) + s_off);
                G_CPTR(uint4) sub4 = reinterpret_cast<G_CPTR(uint4)>(reinterpret_cast<G_CPTR(uint16_t)>(st->sub_out_va));
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const uint32_t idx = tid + static_cast<uint32_t>(p) * 256u;
                    if (idx < nv4) {
                        const uint4 sv = s4[idx];
                        const uint4 av = sub4[idx];
                        const uint32_t sw[4] = { sv.x, sv.y, sv.z, sv.w };
                        const uint32_t aw[4] = { av.x, av.y, av.z, av.w };
                        uint32_t ow[4];
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            float c0, c1, a0, a1;
                            hix2_unpack_h2_word(sw[k], c0, c1);
                            hix2_unpack_h2_word(aw[k], a0, a1);
                            const float o0 = hix2_round_f16_f(c0 + alpha * a0);
                            const float o1 = hix2_round_f16_f(c1 + alpha * a1);
                            sq += o0 * o0 + o1 * o1;
                            ow[k] = hix2_pack_h2_bits(o0, o1);
                        }
                        out_p[p] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
                        s4[idx] = out_p[p];
                    }
                }
                const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + eps);
                G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(reinterpret_cast<G_CPTR(uint16_t)>(next_norm_va) + n_off);
                G_PTR(uint4) sh4 = reinterpret_cast<G_PTR(uint4)>(reinterpret_cast<G_PTR(uint16_t)>(st->s_hat_va) + s_off);
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const uint32_t idx = tid + static_cast<uint32_t>(p) * 256u;
                    if (idx < nv4) {
                        const uint4 wv = w4[idx];
                        const uint32_t xw[4] = { out_p[p].x, out_p[p].y, out_p[p].z, out_p[p].w };
                        const uint32_t ww[4] = { wv.x, wv.y, wv.z, wv.w };
                        uint32_t ow[4];
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            float x0, x1, w0, w1;
                            hix2_unpack_h2_word(xw[k], x0, x1);
                            hix2_unpack_h2_word(ww[k], w0, w1);
                            ow[k] = hix2_pack_h2_bits((x0 * inv_rms) * (1.0f + w0), (x1 * inv_rms) * (1.0f + w1));
                        }
                        sh4[idx] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
                    }
                }
            } else {
                G_PTR(uint4) s_v4_p = reinterpret_cast<G_PTR(uint4)>(reinterpret_cast<G_PTR(uint16_t)>(st->s_va) + s_off);
                G_CPTR(uint4) sb_v4_p = reinterpret_cast<G_CPTR(uint4)>(reinterpret_cast<G_CPTR(uint16_t)>(st->sub_out_va) + sub_off);
                float sq = 0.0f;
                for (uint32_t p = tid; p < nv4; p += 256u) {
                    const uint4 sc4 = s_v4_p[p];
                    uint4 sb4;
                    if constexpr (UseAttnGrid) {
                        if (attn_s_grid > 1u) {
                            G_CPTR(int32_t) l_i32 = reinterpret_cast<G_CPTR(int32_t)>(st->logits_va);
                            G_CPTR(uint4) rs4_p = reinterpret_cast<G_CPTR(uint4)>(attn_rs);
                            const uint4 rs4_0 = rs4_p[p * 2u];
                            const uint4 rs4_1 = rs4_p[p * 2u + 1u];
                            const float rs_arr[8] = {
                                __uint_as_float(rs4_0.x), __uint_as_float(rs4_0.y), __uint_as_float(rs4_0.z), __uint_as_float(rs4_0.w),
                                __uint_as_float(rs4_1.x), __uint_as_float(rs4_1.y), __uint_as_float(rs4_1.z), __uint_as_float(rs4_1.w)
                            };
                            int32_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                            for (uint32_t sg = 0u; sg < attn_s_grid; ++sg) {
                                const uint64_t sg_off4 = (static_cast<uint64_t>(sg) * m_stride_u4 + static_cast<uint64_t>(t) * hv4 + p * 2u);
                                const uint4 p0 = reinterpret_cast<G_CPTR(uint4)>(l_i32)[sg_off4];
                                const uint4 p1 = reinterpret_cast<G_CPTR(uint4)>(l_i32)[sg_off4 + 1ull];
                                acc[0] += static_cast<int32_t>(p0.x); acc[1] += static_cast<int32_t>(p0.y);
                                acc[2] += static_cast<int32_t>(p0.z); acc[3] += static_cast<int32_t>(p0.w);
                                acc[4] += static_cast<int32_t>(p1.x); acc[5] += static_cast<int32_t>(p1.y);
                                acc[6] += static_cast<int32_t>(p1.z); acc[7] += static_cast<int32_t>(p1.w);
                            }
                            uint32_t aw[4];
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                float f0 = static_cast<float>(acc[j * 2]) * (rs_arr[j * 2] * attn_x_sc);
                                float f1 = static_cast<float>(acc[j * 2 + 1]) * (rs_arr[j * 2 + 1] * attn_x_sc);
                                const uint16_t h0 = hix2_f2h_bits(f0);
                                const uint16_t h1 = hix2_f2h_bits(f1);
                                aw[j] = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
                            }
                            sb4 = make_uint4(aw[0], aw[1], aw[2], aw[3]);
                        } else {
                            sb4 = sb_v4_p[p];
                        }
                    } else {
                        sb4 = sb_v4_p[p];
                    }
                    const uint32_t scw[4] = { sc4.x, sc4.y, sc4.z, sc4.w };
                    const uint32_t sbw[4] = { sb4.x, sb4.y, sb4.z, sb4.w };
                    uint32_t ow[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float c0, c1, b0, b1;
                        hix2_unpack_h2_word(scw[j], c0, c1);
                        hix2_unpack_h2_word(sbw[j], b0, b1);
                        const uint16_t h0 = hix2_f2h_bits(c0 + alpha * b0);
                        const uint16_t h1 = hix2_f2h_bits(c1 + alpha * b1);
                        ow[j] = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
                        if (next_norm_va != 0ull) {
                            const float n0 = hix2_h_bits2f(h0);
                            const float n1 = hix2_h_bits2f(h1);
                            sq += n0 * n0 + n1 * n1;
                        }
                    }
                    const uint4 out4 = make_uint4(ow[0], ow[1], ow[2], ow[3]);
                    s_v4_p[p] = out4;
                    if (fast_hat_v4) s_x4[p] = out4;
                }
                if (next_norm_va != 0ull) {
                    const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + eps);
                    if (fast_hat_v4) {
                        G_CPTR(uint4) nw_v4_p = reinterpret_cast<G_CPTR(uint4)>(reinterpret_cast<G_CPTR(uint16_t)>(next_norm_va) + n_off);
                        G_PTR(uint4) hat_v4_p = reinterpret_cast<G_PTR(uint4)>(reinterpret_cast<G_PTR(uint16_t)>(st->s_hat_va) + s_off);
                        for (uint32_t p = tid; p < nv4; p += 256u) {
                            const uint4 ow4 = s_x4[p];
                            const uint4 nw4 = nw_v4_p[p];
                            const uint32_t oww[4] = { ow4.x, ow4.y, ow4.z, ow4.w };
                            const uint32_t nww[4] = { nw4.x, nw4.y, nw4.z, nw4.w };
                            uint32_t hw[4];
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                float n0, n1, w0, w1;
                                hix2_unpack_h2_word(oww[j], n0, n1);
                                hix2_unpack_h2_word(nww[j], w0, w1);
                                hw[j] = hix2_pack_h2_bits((n0 * inv_rms) * (1.0f + w0), (n1 * inv_rms) * (1.0f + w1));
                            }
                            hat_v4_p[p] = make_uint4(hw[0], hw[1], hw[2], hw[3]);
                        }
                    } else {
                        G_CPTR(uint16_t) sc_r = reinterpret_cast<G_CPTR(uint16_t)>(st->s_va) + s_off;
                        G_CPTR(uint16_t) nw_p = reinterpret_cast<G_CPTR(uint16_t)>(next_norm_va) + n_off;
                        G_PTR(uint16_t) hat_p = reinterpret_cast<G_PTR(uint16_t)>(st->s_hat_va) + s_off;
                        for (uint32_t i = tid; i < H; i += 256u) {
                            hat_p[i] = hix2_f2h_bits((hix2_h_bits2f(sc_r[i]) * inv_rms) * (1.0f + hix2_h_bits2f(nw_p[i])));
                        }
                    }
                }
            }
        } else {
            G_PTR(uint16_t) sc = reinterpret_cast<G_PTR(uint16_t)>(st->s_va) + s_off;
            G_CPTR(uint16_t) sb = reinterpret_cast<G_CPTR(uint16_t)>(st->sub_out_va) + sub_off;
            float sq = 0.0f;
            if constexpr (IsMtp) {
                for (uint32_t i = tid; i < H; i += 256u) {
                    const float o = hix2_round_f16_f(hix2_h_bits2f(sc[i]) + alpha * hix2_h_bits2f(sb[i]));
                    sc[i] = hix2_f2h_bits(o);
                    sq += o * o;
                }
                const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + eps);
                G_CPTR(uint16_t) nw_p = reinterpret_cast<G_CPTR(uint16_t)>(next_norm_va) + n_off;
                G_PTR(uint16_t) hat_p = reinterpret_cast<G_PTR(uint16_t)>(st->s_hat_va) + s_off;
                for (uint32_t i = tid; i < H; i += 256u) {
                    hat_p[i] = hix2_f2h_bits((hix2_h_bits2f(sc[i]) * inv_rms) * (1.0f + hix2_h_bits2f(nw_p[i])));
                }
            } else {
                for (uint32_t i = tid; i < H; i += 256u) {
                    const uint16_t nv = hix2_f2h_bits(hix2_h_bits2f(sc[i]) + alpha * hix2_h_bits2f(sb[i]));
                    sc[i] = nv;
                    if (next_norm_va != 0ull) {
                        const float nf = hix2_h_bits2f(nv);
                        sq += nf * nf;
                    }
                }
                if (next_norm_va != 0ull) {
                    const float inv_rms = rsqrtf(hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(H) + eps);
                    G_CPTR(uint16_t) nw_p = reinterpret_cast<G_CPTR(uint16_t)>(next_norm_va) + n_off;
                    G_PTR(uint16_t) hat_p = reinterpret_cast<G_PTR(uint16_t)>(st->s_hat_va) + s_off;
                    for (uint32_t i = tid; i < H; i += 256u) {
                        hat_p[i] = hix2_f2h_bits((hix2_h_bits2f(sc[i]) * inv_rms) * (1.0f + hix2_h_bits2f(nw_p[i])));
                    }
                }
            }
        }
        if (tc + mega_ctas < tot_tc) __syncthreads();
    }
}
