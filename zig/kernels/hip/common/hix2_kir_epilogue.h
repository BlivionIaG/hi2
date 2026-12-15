#pragma once
// HIX2-KIR Header-Only Composable Epilogue DAG Primitives

#include "hix2_abi.h"
#include "hix2_common.h"

namespace hix2_kir {

__device__ __forceinline__ float kir_gelu_erf(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

__device__ __forceinline__ float kir_silu_round_f16(float x, float inv_scale) {
    const float v = hix2_round_f16_f(x) * inv_scale;
    return v / (1.0f + hw_exp2_f32(-v * HIX2_LOG2E));
}

struct KirDenseStoreEpilogue {
    G_PTR(float) c_f32;
    G_PTR(uint16_t) c_f16;
    int ldo;
    bool out_f32;

    struct ColData {};

    __device__ __forceinline__ ColData load_col(int, int) const { return {}; }

    __device__ __forceinline__ void store(int row, int col, float v, const ColData&) const {
        const size_t at = static_cast<size_t>(row) * ldo + col;
        if (out_f32) {
            c_f32[at] = v;
        } else {
            c_f16[at] = hix2_f2h_bits(v);
        }
    }
};

struct KirVitEpilogue {
    G_PTR(_Float16) cout16;
    G_PTR(float) cout32;
    G_CPTR(float) bias;
    G_CPTR(float) gamma;
    G_PTR(float) res;
    int ldc;
    uint32_t epi;
    bool has_bias;
    bool has_gamma;

    struct ColData {
        float b;
        float g;
    };

    __device__ __forceinline__ ColData load_col(int col, int N) const {
        return ColData{
            (has_bias && col < N) ? bias[col] : 0.0f,
            (has_gamma && col < N) ? gamma[col] : 0.0f,
        };
    }

    __device__ __forceinline__ void store(int row, int col, float v, const ColData& cd) const {
        const size_t at = static_cast<size_t>(row) * ldc + col;
        if (epi == HIX2_VIT_EPI_F16) {
            cout16[at] = static_cast<_Float16>(v);
        } else if (epi == HIX2_VIT_EPI_F16_BIAS) {
            cout16[at] = static_cast<_Float16>(v + cd.b);
        } else if (epi == HIX2_VIT_EPI_F16_BIAS_GELU) {
            cout16[at] = static_cast<_Float16>(kir_gelu_erf(v + cd.b));
        } else if (epi == HIX2_VIT_EPI_F16_GELU) {
            cout16[at] = static_cast<_Float16>(kir_gelu_erf(v));
        } else if (epi == HIX2_VIT_EPI_F32) {
            cout32[at] = v;
        } else {
            res[at] += cd.g * (v + cd.b);
        }
    }
};

} // namespace hix2_kir
