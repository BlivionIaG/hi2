// HIX2-KIR-METAL: FP32 Hessian/GEMM with Metal 4 NAX tensor path and explicit scalar fallback.
//
// Shared ABI with tools/kir-metal/nax_plan.zig:
//   KirHessianGemmArgs { uint m, n, k, flags; }
//   flags bit 0: accumulate into C (C = A*B + C instead of C = A*B)
//   flags bit 1: left input is stored row-major [k, m] (logical A^T, e.g. Hessian X^T X
//                with A = B = X stored row-major [samples, k]); default left layout is [m, k].
//   B is row-major [k, n]. C is row-major [m, n].
//
// Dispatch contract:
//   * Only launch kir_metal_hessian_gemm_nax after the host has verified Metal 4
//     tensor support and NAX capability (see nax_plan.zig). It is compiled only
//     when the Metal 4 tensor API is available.
//   * Non-NAX devices must launch kir_metal_hessian_gemm_fallback. This kernel
//     never emulates or silently calls NAX paths.
//   * Launch threadgroups as (grid_n, grid_m, 1): tgid.x tiles N, tgid.y tiles M.

#include <metal_stdlib>
using namespace metal;

constant uint KIR_GEMM_FLAG_ACCUMULATE = 1u;
constant uint KIR_GEMM_FLAG_TRANSPOSE_LEFT = 2u;
constant uint KIR_GEMM_FLAG_TRANSPOSE_RIGHT = 4u;

// Must match tools/kir-metal/nax_plan.zig.
#define KIR_NAX_TILE_M 64u
#define KIR_NAX_TILE_N 32u
#define KIR_NAX_TILE_K 16u
#define KIR_NAX_SIMDGROUPS 4u
#define KIR_FALLBACK_TILE_M 16u
#define KIR_FALLBACK_TILE_N 16u
#define KIR_FALLBACK_TILE_K 16u
#define KIR_FALLBACK_THREADS 256u

struct KirHessianGemmArgs {
    uint m;
    uint n;
    uint k;
    uint flags;
};

#if defined(__HAVE_TENSOR__) && (__METAL_VERSION__ >= 400)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using KirTensor2D = tensor<device float, dextents<int32_t, 2>, tensor_inline>;

// C[m, n] += sum_k A[m, k] * B[k, n] with A row-major [m, k] and B row-major [k, n].
static inline void kir_metal_hessian_gemm_tile_nn(
    device float* A,
    device float* B,
    device float* C,
    uint m,
    uint n,
    uint k,
    uint flags,
    uint m0,
    uint n0)
{
    const int32_t M = (int32_t)m;
    const int32_t N = (int32_t)n;
    const int32_t K = (int32_t)k;
    const int32_t mt = (int32_t)min(KIR_NAX_TILE_M, m - m0);
    const int32_t nt = (int32_t)min(KIR_NAX_TILE_N, n - n0);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        (int)KIR_NAX_TILE_M,
        (int)KIR_NAX_TILE_N,
        (int)KIR_NAX_TILE_K,
        false,
        false,
        false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<KIR_NAX_SIMDGROUPS>> op;

    auto cT = op.get_destination_cooperative_tensor<KirTensor2D, KirTensor2D, float>();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    dextents<int32_t, 2> c_ext{nt, mt};
    array<int32_t, 2> c_strides{1, N};
    KirTensor2D tC(C + (size_t)m0 * (size_t)N + (size_t)n0, c_ext, c_strides);
    if ((flags & KIR_GEMM_FLAG_ACCUMULATE) != 0u) {
        cT.load(tC);
    }

    for (uint kb = 0u; kb < k; kb += KIR_NAX_TILE_K) {
        const int32_t kt = (int32_t)min(KIR_NAX_TILE_K, k - kb);

        // Left tile: logical [k, m] view of row-major A [m, k].
        dextents<int32_t, 2> a_ext{kt, mt};
        array<int32_t, 2> a_strides{1, K};
        KirTensor2D tA(A + (size_t)m0 * (size_t)K + (size_t)kb, a_ext, a_strides);

        // Right tile: logical [n, k] view of row-major B [k, n].
        dextents<int32_t, 2> b_ext{nt, kt};
        array<int32_t, 2> b_strides{1, N};
        KirTensor2D tB(B + (size_t)kb * (size_t)N + (size_t)n0, b_ext, b_strides);

        op.run(tA, tB, cT);
    }

    cT.store(tC);
}

// C[m, n] += sum_k A[k, m] * B[k, n] with A row-major [k, m] and B row-major [k, n].
// This is the Hessian X^T X orientation when A and B both alias row-major X [samples, k].
static inline void kir_metal_hessian_gemm_tile_tn(
    device float* A,
    device float* B,
    device float* C,
    uint m,
    uint n,
    uint k,
    uint flags,
    uint m0,
    uint n0)
{
    const int32_t M = (int32_t)m;
    const int32_t N = (int32_t)n;
    const int32_t mt = (int32_t)min(KIR_NAX_TILE_M, m - m0);
    const int32_t nt = (int32_t)min(KIR_NAX_TILE_N, n - n0);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        (int)KIR_NAX_TILE_M,
        (int)KIR_NAX_TILE_N,
        (int)KIR_NAX_TILE_K,
        true,
        false,
        false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<KIR_NAX_SIMDGROUPS>> op;

    auto cT = op.get_destination_cooperative_tensor<KirTensor2D, KirTensor2D, float>();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    dextents<int32_t, 2> c_ext{nt, mt};
    array<int32_t, 2> c_strides{1, N};
    KirTensor2D tC(C + (size_t)m0 * (size_t)N + (size_t)n0, c_ext, c_strides);
    if ((flags & KIR_GEMM_FLAG_ACCUMULATE) != 0u) {
        cT.load(tC);
    }

    for (uint kb = 0u; kb < k; kb += KIR_NAX_TILE_K) {
        const int32_t kt = (int32_t)min(KIR_NAX_TILE_K, k - kb);

        // With transpose_left, matmul2d expects the left tensor in (m, k) order.
        // A is stored row-major [k, m], so dim0=m is contiguous and dim1=k has stride M.
        dextents<int32_t, 2> a_ext{mt, kt};
        array<int32_t, 2> a_strides{1, M};
        KirTensor2D tA(A + (size_t)kb * (size_t)M + (size_t)m0, a_ext, a_strides);

        dextents<int32_t, 2> b_ext{nt, kt};
        array<int32_t, 2> b_strides{1, N};
        KirTensor2D tB(B + (size_t)kb * (size_t)N + (size_t)n0, b_ext, b_strides);

        op.run(tA, tB, cT);
    }

    cT.store(tC);
}

// C[m, n] += sum_k A[m, k] * B[n, k] with A row-major [m, k] and B row-major [n, k].
static inline void kir_metal_hessian_gemm_tile_nt(
    device float* A,
    device float* B,
    device float* C,
    uint m,
    uint n,
    uint k,
    uint flags,
    uint m0,
    uint n0)
{
    const int32_t M = (int32_t)m;
    const int32_t N = (int32_t)n;
    const int32_t K = (int32_t)k;
    const int32_t mt = (int32_t)min(KIR_NAX_TILE_M, m - m0);
    const int32_t nt = (int32_t)min(KIR_NAX_TILE_N, n - n0);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        (int)KIR_NAX_TILE_M,
        (int)KIR_NAX_TILE_N,
        (int)KIR_NAX_TILE_K,
        false,
        true,
        false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<KIR_NAX_SIMDGROUPS>> op;

    auto cT = op.get_destination_cooperative_tensor<KirTensor2D, KirTensor2D, float>();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    dextents<int32_t, 2> c_ext{nt, mt};
    array<int32_t, 2> c_strides{1, N};
    KirTensor2D tC(C + (size_t)m0 * (size_t)N + (size_t)n0, c_ext, c_strides);
    if ((flags & KIR_GEMM_FLAG_ACCUMULATE) != 0u) {
        cT.load(tC);
    }

    for (uint kb = 0u; kb < k; kb += KIR_NAX_TILE_K) {
        const int32_t kt = (int32_t)min(KIR_NAX_TILE_K, k - kb);

        dextents<int32_t, 2> a_ext{kt, mt};
        array<int32_t, 2> a_strides{1, K};
        KirTensor2D tA(A + (size_t)m0 * (size_t)K + (size_t)kb, a_ext, a_strides);

        // With transpose_right, matmul2d expects the right tensor in (k, n) order.
        // B is stored row-major [n, k], so dim0=k is contiguous and dim1=n has stride K.
        dextents<int32_t, 2> b_ext{kt, nt};
        array<int32_t, 2> b_strides{1, K};
        KirTensor2D tB(B + (size_t)n0 * (size_t)K + (size_t)kb, b_ext, b_strides);

        op.run(tA, tB, cT);
    }

    cT.store(tC);
}

// C[m, n] += sum_k A[k, m] * B[n, k] with A row-major [k, m] and B row-major [n, k].
static inline void kir_metal_hessian_gemm_tile_tt(
    device float* A,
    device float* B,
    device float* C,
    uint m,
    uint n,
    uint k,
    uint flags,
    uint m0,
    uint n0)
{
    const int32_t M = (int32_t)m;
    const int32_t N = (int32_t)n;
    const int32_t K = (int32_t)k;
    const int32_t mt = (int32_t)min(KIR_NAX_TILE_M, m - m0);
    const int32_t nt = (int32_t)min(KIR_NAX_TILE_N, n - n0);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        (int)KIR_NAX_TILE_M,
        (int)KIR_NAX_TILE_N,
        (int)KIR_NAX_TILE_K,
        true,
        true,
        false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<KIR_NAX_SIMDGROUPS>> op;

    auto cT = op.get_destination_cooperative_tensor<KirTensor2D, KirTensor2D, float>();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    dextents<int32_t, 2> c_ext{nt, mt};
    array<int32_t, 2> c_strides{1, N};
    KirTensor2D tC(C + (size_t)m0 * (size_t)N + (size_t)n0, c_ext, c_strides);
    if ((flags & KIR_GEMM_FLAG_ACCUMULATE) != 0u) {
        cT.load(tC);
    }

    for (uint kb = 0u; kb < k; kb += KIR_NAX_TILE_K) {
        const int32_t kt = (int32_t)min(KIR_NAX_TILE_K, k - kb);

        dextents<int32_t, 2> a_ext{mt, kt};
        array<int32_t, 2> a_strides{1, M};
        KirTensor2D tA(A + (size_t)kb * (size_t)M + (size_t)m0, a_ext, a_strides);

        dextents<int32_t, 2> b_ext{kt, nt};
        array<int32_t, 2> b_strides{1, K};
        KirTensor2D tB(B + (size_t)n0 * (size_t)K + (size_t)kb, b_ext, b_strides);

        op.run(tA, tB, cT);
    }

    cT.store(tC);
}

kernel void kir_metal_hessian_gemm_nax(
    device float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant KirHessianGemmArgs& args [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    if (args.m == 0u || args.n == 0u || args.k == 0u) return;

    const uint m0 = tgid.y * KIR_NAX_TILE_M;
    const uint n0 = tgid.x * KIR_NAX_TILE_N;
    if (m0 >= args.m || n0 >= args.n) return;

    const bool tl = (args.flags & KIR_GEMM_FLAG_TRANSPOSE_LEFT) != 0u;
    const bool tr = (args.flags & KIR_GEMM_FLAG_TRANSPOSE_RIGHT) != 0u;
    if (tl && tr) {
        kir_metal_hessian_gemm_tile_tt(A, B, C, args.m, args.n, args.k, args.flags, m0, n0);
    } else if (tl) {
        kir_metal_hessian_gemm_tile_tn(A, B, C, args.m, args.n, args.k, args.flags, m0, n0);
    } else if (tr) {
        kir_metal_hessian_gemm_tile_nt(A, B, C, args.m, args.n, args.k, args.flags, m0, n0);
    } else {
        kir_metal_hessian_gemm_tile_nn(A, B, C, args.m, args.n, args.k, args.flags, m0, n0);
    }
}
#endif

// Explicit scalar fallback for non-NAX devices. FP32 accumulation, 16x16x16 tile,
// 256 threads; each thread owns one output element and loads one A/B element per K block.
kernel void kir_metal_hessian_gemm_fallback(
    device float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant KirHessianGemmArgs& args [[buffer(3)]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid2.x;
    if (args.m == 0u || args.n == 0u || args.k == 0u) return;

    const uint m0 = tgid.y * KIR_FALLBACK_TILE_M;
    const uint n0 = tgid.x * KIR_FALLBACK_TILE_N;
    if (m0 >= args.m || n0 >= args.n) return;

    threadgroup float sA[KIR_FALLBACK_TILE_M * KIR_FALLBACK_TILE_K];
    threadgroup float sB[KIR_FALLBACK_TILE_K * KIR_FALLBACK_TILE_N];

    // Fixed 16x16x16 tile: 256 threads, each loads one A and one B element per K block.
    const uint row = tid >> 4;
    const uint col = tid & 15u;
    const bool transpose_left = (args.flags & KIR_GEMM_FLAG_TRANSPOSE_LEFT) != 0u;
    const bool transpose_right = (args.flags & KIR_GEMM_FLAG_TRANSPOSE_RIGHT) != 0u;
    const bool accumulate = (args.flags & KIR_GEMM_FLAG_ACCUMULATE) != 0u;

    const uint out_m = m0 + row;
    const uint out_n = n0 + col;
    const bool out_in_bounds = (out_m < args.m) && (out_n < args.n);
    size_t out_idx = 0u;
    float acc = 0.0f;
    if (out_in_bounds) {
        out_idx = (size_t)out_m * (size_t)args.n + (size_t)out_n;
        if (accumulate) acc = C[out_idx];
    }

    for (uint k0 = 0u; k0 < args.k; k0 += KIR_FALLBACK_TILE_K) {
        const uint a_m = m0 + row;
        const uint a_k = k0 + col;
        float a_val = 0.0f;
        if (a_m < args.m && a_k < args.k) {
            if (transpose_left) {
                a_val = A[(size_t)a_k * (size_t)args.m + (size_t)a_m];
            } else {
                a_val = A[(size_t)a_m * (size_t)args.k + (size_t)a_k];
            }
        }
        sA[row * KIR_FALLBACK_TILE_K + col] = a_val;

        const uint b_k = k0 + row;
        const uint b_n = n0 + col;
        float b_val = 0.0f;
        if (b_k < args.k && b_n < args.n) {
            if (transpose_right) {
                b_val = B[(size_t)b_n * (size_t)args.k + (size_t)b_k];
            } else {
                b_val = B[(size_t)b_k * (size_t)args.n + (size_t)b_n];
            }
        }
        sB[row * KIR_FALLBACK_TILE_N + col] = b_val;

        threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
        for (uint kk = 0u; kk < KIR_FALLBACK_TILE_K; ++kk) {
            acc = fma(sA[row * KIR_FALLBACK_TILE_K + kk],
                      sB[kk * KIR_FALLBACK_TILE_N + col],
                      acc);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (out_in_bounds) {
        C[out_idx] = acc;
    }
}
