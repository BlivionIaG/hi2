// HIX2-KIR-METAL: FP32 Hessian accumulation H += X^T X.
//
// X is row-major [m, k] with m sample rows and k feature columns.
// H is row-major [k, k] and receives
//
//     H[i, j] = (accumulate ? H[i, j] : 0) + sum_{s=0}^{m-1} X[s, i] * X[s, j].
//
// Kernel arguments:
//   buffer(0): X, device float* row-major [m, k] (read-only)
//   buffer(1): H, device float* row-major [k, k] (read-modify-write when accumulating)
//   buffer(2): constant KirHessianAccumArgs& { uint m, k, flags, reserved; }
//              flags bit 0: accumulate into the existing H buffer.
//
// Metal 4 NAX tensor path: kir_metal_hessian_accum_nax
//   Compiled only when Metal 4 tensor ops are available. It uses a 64x32
//   output tile (M=64 H rows, N=32 H columns), a 16-sample reduction block,
//   4 SIMD groups, and 128 threads per threadgroup.
//   Dispatch threadgroups grid = (ceil(k / 32), ceil(k / 64), 1):
//     tgid.x tiles H columns (N), tgid.y tiles H rows (M).
//   The host must check Metal 4 tensor support and pipeline capabilities before
//   selecting this kernel; non-NAX devices use the fallback kernel instead.
//
// Threadgroup fallback: kir_metal_hessian_accum_fallback
//   16x16 output tile (M=16 H rows, N=16 H columns), 16-sample reduction block,
//   256 threads per threadgroup, 2048 B of threadgroup memory (two 16x16
//   sample tiles). It is a real threadgroup-tiled FP32 kernel and never
//   emulates or redirects to the NAX path.
//   Dispatch threadgroups grid = (ceil(k / 16), ceil(k / 16), 1):
//     tgid.x tiles H columns (N), tgid.y tiles H rows (M).

#include <metal_stdlib>
using namespace metal;

constant uint KIR_HESSIAN_ACCUM_FLAG_ACCUMULATE = 1u;

// Must match tools/kir-metal/metal_hessian_accum.m.
#define KIR_HESSIAN_ACCUM_NAX_TILE_M 64u
#define KIR_HESSIAN_ACCUM_NAX_TILE_N 32u
#define KIR_HESSIAN_ACCUM_NAX_TILE_K 16u
#define KIR_HESSIAN_ACCUM_NAX_SIMDGROUPS 4u
#define KIR_HESSIAN_ACCUM_FALLBACK_TILE_M 16u
#define KIR_HESSIAN_ACCUM_FALLBACK_TILE_N 16u
#define KIR_HESSIAN_ACCUM_FALLBACK_TILE_K 16u
#define KIR_HESSIAN_ACCUM_FALLBACK_THREADS 256u

struct KirHessianAccumArgs {
    uint m;        // sample rows of X
    uint k;        // feature columns of X; H is k x k
    uint flags;
    uint reserved;
};

#if defined(__HAVE_TENSOR__) && (__METAL_VERSION__ >= 400)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using KirHessianAccumTensor2D = tensor<device float, dextents<int32_t, 2>, tensor_inline>;

kernel void kir_metal_hessian_accum_nax(
    device float* X [[buffer(0)]],
    device float* H [[buffer(1)]],
    constant KirHessianAccumArgs& args [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    const uint rows = args.m;
    const uint feat = args.k;
    if (rows == 0u || feat == 0u) return;

    const uint f0 = tgid.y * KIR_HESSIAN_ACCUM_NAX_TILE_M;
    const uint g0 = tgid.x * KIR_HESSIAN_ACCUM_NAX_TILE_N;
    if (f0 >= feat || g0 >= feat) return;

    const int32_t F = (int32_t)feat;
    const int32_t ft = (int32_t)min(KIR_HESSIAN_ACCUM_NAX_TILE_M, feat - f0);
    const int32_t gt = (int32_t)min(KIR_HESSIAN_ACCUM_NAX_TILE_N, feat - g0);

    // H = X^T X uses the TN orientation: both operands are row-major
    // [samples, features] views of X, transposed by the left operand.
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        (int)KIR_HESSIAN_ACCUM_NAX_TILE_M,
        (int)KIR_HESSIAN_ACCUM_NAX_TILE_N,
        (int)KIR_HESSIAN_ACCUM_NAX_TILE_K,
        true,
        false,
        false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<KIR_HESSIAN_ACCUM_NAX_SIMDGROUPS>> op;

    auto cT = op.get_destination_cooperative_tensor<KirHessianAccumTensor2D, KirHessianAccumTensor2D, float>();
#pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    dextents<int32_t, 2> h_ext{gt, ft};
    array<int32_t, 2> h_strides{1, F};
    KirHessianAccumTensor2D tH(H + (size_t)f0 * (size_t)feat + (size_t)g0, h_ext, h_strides);
    if ((args.flags & KIR_HESSIAN_ACCUM_FLAG_ACCUMULATE) != 0u) {
        cT.load(tH);
    }

    for (uint kb = 0u; kb < rows; kb += KIR_HESSIAN_ACCUM_NAX_TILE_K) {
        const int32_t st = (int32_t)min(KIR_HESSIAN_ACCUM_NAX_TILE_K, rows - kb);

        // Left tile: logical [feature, sample] view of row-major X [sample, feature].
        dextents<int32_t, 2> a_ext{ft, st};
        array<int32_t, 2> a_strides{1, F};
        KirHessianAccumTensor2D tA(X + (size_t)kb * (size_t)feat + (size_t)f0, a_ext, a_strides);

        // Right tile: logical [feature, sample] view of the same row-major X.
        dextents<int32_t, 2> b_ext{gt, st};
        array<int32_t, 2> b_strides{1, F};
        KirHessianAccumTensor2D tB(X + (size_t)kb * (size_t)feat + (size_t)g0, b_ext, b_strides);

        op.run(tA, tB, cT);
    }

    cT.store(tH);
}
#endif

// Explicit threadgroup fallback for non-NAX devices and fallback verification.
// FP32 accumulation, 16x16 output tile, 16-sample reduction block, 256 threads.
kernel void kir_metal_hessian_accum_fallback(
    device const float* X [[buffer(0)]],
    device float* H [[buffer(1)]],
    constant KirHessianAccumArgs& args [[buffer(2)]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    const uint rows = args.m;
    const uint feat = args.k;
    if (rows == 0u || feat == 0u) return;
    const uint tid = tid2.x;
    if (tid >= KIR_HESSIAN_ACCUM_FALLBACK_THREADS) return;

    const uint f0 = tgid.y * KIR_HESSIAN_ACCUM_FALLBACK_TILE_M;
    const uint g0 = tgid.x * KIR_HESSIAN_ACCUM_FALLBACK_TILE_N;
    if (f0 >= feat || g0 >= feat) return;

    threadgroup float sA[KIR_HESSIAN_ACCUM_FALLBACK_TILE_M * KIR_HESSIAN_ACCUM_FALLBACK_TILE_K];
    threadgroup float sB[KIR_HESSIAN_ACCUM_FALLBACK_TILE_K * KIR_HESSIAN_ACCUM_FALLBACK_TILE_N];

    const uint row = tid >> 4;
    const uint col = tid & 15u;
    const bool accumulate = (args.flags & KIR_HESSIAN_ACCUM_FLAG_ACCUMULATE) != 0u;

    const uint out_f = f0 + row;
    const uint out_g = g0 + col;
    const bool out_in_bounds = (out_f < feat) && (out_g < feat);
    size_t out_idx = 0u;
    float acc = 0.0f;
    if (out_in_bounds) {
        out_idx = (size_t)out_f * (size_t)feat + (size_t)out_g;
        if (accumulate) acc = H[out_idx];
    }

    for (uint kb = 0u; kb < rows; kb += KIR_HESSIAN_ACCUM_FALLBACK_TILE_K) {
        // A tile is the transposed left operand: sA[feature_offset][sample_offset].
        const uint a_f = f0 + row;
        const uint a_s = kb + col;
        float a_val = 0.0f;
        if (a_f < feat && a_s < rows) {
            a_val = X[(size_t)a_s * (size_t)feat + (size_t)a_f];
        }
        sA[row * KIR_HESSIAN_ACCUM_FALLBACK_TILE_K + col] = a_val;

        // B tile is the row-major right operand: sB[sample_offset][feature_offset].
        const uint b_s = kb + row;
        const uint b_g = g0 + col;
        float b_val = 0.0f;
        if (b_s < rows && b_g < feat) {
            b_val = X[(size_t)b_s * (size_t)feat + (size_t)b_g];
        }
        sB[row * KIR_HESSIAN_ACCUM_FALLBACK_TILE_N + col] = b_val;

        threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
        for (uint kk = 0u; kk < KIR_HESSIAN_ACCUM_FALLBACK_TILE_K; ++kk) {
            acc = fma(sA[row * KIR_HESSIAN_ACCUM_FALLBACK_TILE_K + kk],
                      sB[kk * KIR_HESSIAN_ACCUM_FALLBACK_TILE_N + col],
                      acc);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (out_in_bounds) {
        H[out_idx] = acc;
    }
}
