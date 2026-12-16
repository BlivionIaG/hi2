// Shared Qwen4 FWHT-128 + INT8 quantization row helpers.
#pragma once

#include "hix2_hi2_v5.h"

__device__ __forceinline__ void hix2_qwen4_fwht_quant_row_seed(
    uint64_t x_va,
    uint64_t inv_col_scale_va,
    uint64_t experts_desc_va,
    uint64_t router_ids_va,
    uint64_t out_i8_va,
    uint64_t out_sc_va,
    uint32_t pid,
    uint32_t x_src_div,
    uint32_t expert_mod,
    uint32_t k_cols,
    uint32_t rot_in,
    uint32_t sw_mode,
    uint32_t col_off,
    uint32_t col_seed,
    float* lds_fwht_flat,
    float* s_am,
    float* lds_tiles = nullptr) {
    hix2_v5_fwht_quant_row<false>(
        x_va, inv_col_scale_va, experts_desc_va, router_ids_va, out_i8_va, out_sc_va,
        pid, x_src_div, expert_mod, k_cols, rot_in, sw_mode, col_off, col_seed,
        0.0f, 0.0f, lds_fwht_flat, s_am, lds_tiles);
}

// Reduce the per-wave abs-max `am` through `s_am`, then pack the FP32 FWHT
// tiles stored in `lds_tiles` into INT8 LDS words `s_xi8`. Returns the token
// abs-max scale (the per-row dequant scale).
template <bool SingleTileWave = false>
__device__ __forceinline__ float hix2_qwen4_fwht_pack_lds(
    float am,
    const float* lds_tiles,
    float* s_am,
    int32_t* s_xi8,
    uint32_t k_cols,
    uint32_t wave,
    uint32_t lane) {
    const uint32_t tiles = k_cols >> 7;
    am = hix2_wave_max_f32(am);
    if (lane == 0u) s_am[wave] = am;
    __syncthreads();

    float tok_am = s_am[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) tok_am = fmaxf(tok_am, s_am[i]);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;

    if constexpr (SingleTileWave) {
        if (wave < tiles) {
            const uint32_t base_c = wave * 128u + lane * 4u;
            const float4 v = *reinterpret_cast<const float4*>(lds_tiles + base_c);
            s_xi8[wave * 32u + lane] = static_cast<int32_t>(hix2_v5_pack_i8x4(v.x, v.y, v.z, v.w, inv));
        }
    } else {
        for (uint32_t t_base = 0u; t_base < tiles; t_base += 8u) {
            const uint32_t t = t_base + wave;
            if (t < tiles) {
                const uint32_t base_c = t * 128u + lane * 4u;
                const float4 v = *reinterpret_cast<const float4*>(lds_tiles + base_c);
                s_xi8[t * 32u + lane] = static_cast<int32_t>(hix2_v5_pack_i8x4(v.x, v.y, v.z, v.w, inv));
            }
        }
    }
    __syncthreads();
    return tok_am * (1.0f / 127.0f);
}
