// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// HIX2-KIR-HIP: HI4 calibration accelerator kernels (V620 / gfx1030).
//
// Plain AMDGCN/HIP-source kernels: no ROCm/HIP runtime headers and no runtime
// API calls. Compiled offline to `hi4_calib_accel.hsaco` and dispatched via
// hix2's native KFD/AQL HAL. ABI shared with
// `src/quantizer/port/hi4_calib_kfd.zig`.
//
// Kernels:
//   kir_hip_hi4_rotate_hessian      signed normalized FWHT-128 rows in f64
//   kir_hip_hi4_transpose_hessian_f64 16x16 tiled f64 transpose
//   kir_hip_hi4_rotate_weights      signed normalized FWHT-128 normalized rows
//   kir_hip_hi4_gemm_f32            f32 GEMM with optional transpose-left/accum
//   kir_hip_hi4_group_search        Hessian-weighted HI4 group scale search
//   kir_hip_hi4_gptq_update         in-place GPTQ rank-group update

#define HI4_HIP_GLOBAL_PTR(T) T __attribute__((address_space(1))) *
#define HI4_HIP_GLOBAL_CPTR(T) const T __attribute__((address_space(1))) *

struct Hi4RotateHessianArgs {
    unsigned long long in_va;
    unsigned long long out_va;
    unsigned int rows;
    unsigned int cols;
    unsigned int seed;
    unsigned int col_off;
};
static_assert(sizeof(Hi4RotateHessianArgs) == 32, "Hi4RotateHessianArgs size");

struct Hi4TransposeF64Args {
    unsigned long long src_va;
    unsigned long long dst_va;
    unsigned int rows;
    unsigned int cols;
};
static_assert(sizeof(Hi4TransposeF64Args) == 24, "Hi4TransposeF64Args size");

struct Hi4RotateWeightsArgs {
    unsigned long long src_va;
    unsigned long long row_scale_va;
    unsigned long long dst_va;
    unsigned int rows;
    unsigned int cols;
    unsigned int seed;
    unsigned int col_off;
};
static_assert(sizeof(Hi4RotateWeightsArgs) == 40, "Hi4RotateWeightsArgs size");

struct Hi4GemmF32Args {
    unsigned long long a_va;
    unsigned long long b_va;
    unsigned long long c_va;
    unsigned int m;
    unsigned int n;
    unsigned int k;
    unsigned int flags;
};
static_assert(sizeof(Hi4GemmF32Args) == 40, "Hi4GemmF32Args size");

struct Hi4GroupSearchArgs {
    unsigned long long work_va;
    unsigned long long hgg_va;
    unsigned long long q_va;
    unsigned long long e_va;
    unsigned long long scale_va;
    unsigned int rows;
    unsigned int cols;
    unsigned int group;
    unsigned int ng;
    unsigned int g0;
    unsigned int group_index;
    int qmin;
    int qmax;
    float clips[3];
    unsigned int nclips;
    unsigned int qad;
    unsigned int has_h;
};
static_assert(sizeof(Hi4GroupSearchArgs) == 96, "Hi4GroupSearchArgs size");

struct Hi4GptqUpdateArgs {
    unsigned long long work_va;
    unsigned long long e_va;
    unsigned long long p_va;
    unsigned int rows;
    unsigned int cols;
    unsigned int k;
    unsigned int group;
    unsigned int g0;
    unsigned int start_col;
    unsigned int width;
    unsigned int pad;
};
static_assert(sizeof(Hi4GptqUpdateArgs) == 56, "Hi4GptqUpdateArgs size");

struct Hi4QadFwhtRfsArgs {
    unsigned long long src_va;
    unsigned long long out_q_va;
    unsigned long long out_aux_va;
    unsigned int rows;
    unsigned int cols;
    unsigned int seed;
    unsigned int col_off;
    float rfs_a;
    unsigned int want_grad;
};
static_assert(sizeof(Hi4QadFwhtRfsArgs) == 48, "Hi4QadFwhtRfsArgs size");

struct Hi4QadScaleActArgs {
    unsigned long long y_pre_va;
    unsigned long long dx_va;
    unsigned long long eff_table_va;
    unsigned long long row_expert_va;
    unsigned long long out_pre_va;
    unsigned long long out_act_va;
    unsigned int rows;
    unsigned int cols;
    float clamp_scale;
    unsigned int flags;
};
static_assert(sizeof(Hi4QadScaleActArgs) == 64, "Hi4QadScaleActArgs size");

struct Hi4QadAccumScaleArgs {
    unsigned long long grad_out_va;
    unsigned long long y_pre_va;
    unsigned long long eff_table_va;
    unsigned long long row_offsets_va;
    unsigned long long grad_eff_va;
    unsigned long long grad_raw_va;
    unsigned int cols;
    unsigned int num_experts;
};
static_assert(sizeof(Hi4QadAccumScaleArgs) == 56, "Hi4QadAccumScaleArgs size");

struct Hi4QadRfsUnrotBwdArgs {
    unsigned long long grad_rot_va;
    unsigned long long g_saved_va;
    unsigned long long out_va;
    unsigned int rows;
    unsigned int cols;
    unsigned int seed;
    unsigned int col_off;
};
static_assert(sizeof(Hi4QadRfsUnrotBwdArgs) == 40, "Hi4QadRfsUnrotBwdArgs size");

struct Hi4QadActBwdArgs {
    unsigned long long x_va;
    unsigned long long grad_act_va;
    unsigned long long grad_x_va;
    unsigned int total_elems;
    float clamp_scale;
};
static_assert(sizeof(Hi4QadActBwdArgs) == 32, "Hi4QadActBwdArgs size");

__device__ __forceinline__ unsigned int hi4_hash_sign(unsigned int seed, unsigned int idx) {
    const unsigned int h = (seed ^ idx) * 2654435761u;
    return (h >> 31) != 0u ? 0xFFFFFFFFu : 0u;
}

__device__ __forceinline__ unsigned int hi4_f2u(float x) {
    return __builtin_bit_cast(unsigned int, x);
}

__device__ __forceinline__ float hi4_u2f(unsigned int x) {
    return __builtin_bit_cast(float, x);
}

__device__ __forceinline__ float hi4_f32_abs(float x) {
    return hi4_u2f(hi4_f2u(x) & 0x7FFFFFFFu);
}

__device__ __forceinline__ bool hi4_f32_isfinite(float x) {
    return ((hi4_f2u(x) >> 23) & 0xFFu) != 0xFFu;
}

__device__ __forceinline__ float hi4_round_half_even(float x) {
    if (!hi4_f32_isfinite(x)) return x;
    const float f = __builtin_floorf(x);
    if (x - f == 0.5f) {
        const int fi = static_cast<int>(f);
        return ((fi & 1) == 0) ? f : f + 1.0f;
    }
    return __builtin_rintf(x);
}

__device__ __forceinline__ float hi4_e4m3_round_f32(float x) {
    const unsigned int bits = hi4_f2u(x);
    const unsigned int sign = (bits >> 31) & 1u;
    const unsigned int sign_bit = sign << 7;
    const unsigned int exp_bits = (bits >> 23) & 0xFFu;
    const unsigned int mant_bits = bits & 0x7FFFFFu;
    unsigned int code = 0u;

    if (exp_bits == 0xFFu) {
        code = sign_bit | ((mant_bits != 0u) ? 0x7Fu : 0x7Eu);
    } else if (exp_bits == 0u) {
        code = sign_bit;
    } else {
        const unsigned int ax_bits = bits & 0x7FFFFFFFu;
        const float ax = hi4_u2f(ax_bits);
        if (ax >= 448.0f) {
            code = sign_bit | 0x7Eu;
        } else if (ax < 0.015625f) {
            const float scaled = ax * 512.0f;
            const float fl = __builtin_floorf(scaled);
            int m = static_cast<int>(fl);
            const float frac = scaled - fl;
            if (frac > 0.5f || (frac == 0.5f && (m & 1) != 0)) m += 1;
            if (m >= 8) {
                code = sign_bit | 0x08u;
            } else {
                code = sign_bit | static_cast<unsigned int>(m);
            }
        } else {
            const int exp_unbiased = static_cast<int>(exp_bits) - 127;
            const unsigned int q = mant_bits >> 20;
            const unsigned int rem = mant_bits & 0xFFFFFu;
            int sig = 8 + static_cast<int>(q);
            if (rem > 0x80000u || (rem == 0x80000u && (sig & 1) != 0)) sig += 1;
            int e_biased = exp_unbiased + 7;
            if (sig == 16) {
                sig = 8;
                e_biased += 1;
            }
            if (e_biased > 15 || (e_biased == 15 && sig > 14)) {
                code = sign_bit | 0x7Eu;
            } else if (e_biased < 1) {
                code = sign_bit;
            } else {
                code = sign_bit |
                    (static_cast<unsigned int>(e_biased) << 3) |
                    static_cast<unsigned int>(sig - 8);
            }
        }
    }

    const unsigned int dsign = (code >> 7) << 31;
    const unsigned int dexp = (code >> 3) & 0xFu;
    const unsigned int dman = code & 0x7u;
    if (dexp == 0xFu && dman == 0x7u) {
        return hi4_u2f(dsign | 0x7FC00000u);
    }
    if (dexp == 0u) {
        const float mag = static_cast<float>(dman) * (1.0f / 512.0f);
        return (dsign != 0u) ? -mag : mag;
    }
    const unsigned int fbits = dsign | ((dexp + 120u) << 23) | (dman << 20);
    return hi4_u2f(fbits);
}

template <int Mask>
__device__ __forceinline__ float hi4_shfl_xor_mask(float v) {
    return __builtin_bit_cast(
        float,
        __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), (Mask << 10) | 0x1F));
}

__device__ __forceinline__ float hi4_read_lane_f32(float v, int lane) {
    return __builtin_bit_cast(
        float,
        __builtin_amdgcn_readlane(__builtin_bit_cast(unsigned int, v), lane));
}

__device__ __forceinline__ float hi4_warp_max(float v) {
    float o;
    o = hi4_shfl_xor_mask<16>(v); v = (o > v) ? o : v;
    o = hi4_shfl_xor_mask<8>(v); v = (o > v) ? o : v;
    o = hi4_shfl_xor_mask<4>(v); v = (o > v) ? o : v;
    o = hi4_shfl_xor_mask<2>(v); v = (o > v) ? o : v;
    o = hi4_shfl_xor_mask<1>(v); v = (o > v) ? o : v;
    return v;
}

__device__ __forceinline__ float hi4_warp_sum(float v) {
    v += hi4_shfl_xor_mask<16>(v);
    v += hi4_shfl_xor_mask<8>(v);
    v += hi4_shfl_xor_mask<4>(v);
    v += hi4_shfl_xor_mask<2>(v);
    v += hi4_shfl_xor_mask<1>(v);
    return v;
}

// ---------------------------------------------------------------------------
// Hessian row rotation: double FWHT-128 with column signs.
// Grid: cols/128 * rows blocks, 128 threads each.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128)
void kir_hip_hi4_rotate_hessian(const Hi4RotateHessianArgs args) {
    const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
    if (tid >= 128u) return;
    const unsigned int blocks = args.cols >> 7;
    const unsigned int row = static_cast<unsigned int>(blockIdx.x) / blocks;
    const unsigned int block = static_cast<unsigned int>(blockIdx.x) - row * blocks;
    if (row >= args.rows || block * 128u >= args.cols) return;
    __shared__ double s[128];
    HI4_HIP_GLOBAL_CPTR(double) src =
        reinterpret_cast<HI4_HIP_GLOBAL_CPTR(double)>(args.in_va);
    HI4_HIP_GLOBAL_PTR(double) dst =
        reinterpret_cast<HI4_HIP_GLOBAL_PTR(double)>(args.out_va);
    const unsigned long long idx =
        static_cast<unsigned long long>(row) * args.cols + block * 128u + tid;
    const unsigned int sign_idx = args.col_off + block * 128u + tid;
    const unsigned int h = (args.seed ^ sign_idx) * 2654435761u;
    const double sign = ((h >> 31) != 0u) ? -1.0 : 1.0;
    s[tid] = src[idx] * sign;
    __syncthreads();

#pragma unroll
    for (unsigned int n = 1u; n < 128u; n <<= 1) {
        const unsigned int span = n << 1;
        if ((tid & (span - 1u)) < n) {
            const unsigned int i = (tid / span) * span + (tid & (n - 1u));
            const double a = s[i];
            const double b = s[i + n];
            s[i] = a + b;
            s[i + n] = a - b;
        }
        __syncthreads();
    }
    const double inv_sqrt128 = 0.08838834764831845;
    dst[idx] = s[tid] * inv_sqrt128;
}

// ---------------------------------------------------------------------------
// 16x16 tiled f64 transpose. Grid: tile_x * tile_y blocks, 256 threads.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void kir_hip_hi4_transpose_hessian_f64(const Hi4TransposeF64Args args) {
    __shared__ double sh[16][16];
    const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
    const unsigned int tx = tid & 15u;
    const unsigned int ty = tid >> 4;
    const unsigned int tiles_x = (args.cols + 15u) >> 4;
    const unsigned int tile_x = static_cast<unsigned int>(blockIdx.x) % tiles_x;
    const unsigned int tile_y = static_cast<unsigned int>(blockIdx.x) / tiles_x;
    const unsigned int x = tile_x * 16u + tx;
    const unsigned int y = tile_y * 16u + ty;
    HI4_HIP_GLOBAL_CPTR(double) src =
        reinterpret_cast<HI4_HIP_GLOBAL_CPTR(double)>(args.src_va);
    HI4_HIP_GLOBAL_PTR(double) dst =
        reinterpret_cast<HI4_HIP_GLOBAL_PTR(double)>(args.dst_va);
    if (x < args.cols && y < args.rows) {
        sh[ty][tx] = src[static_cast<unsigned long long>(y) * args.cols + x];
    }
    __syncthreads();
    const unsigned int ox = tile_y * 16u + tx;
    const unsigned int oy = tile_x * 16u + ty;
    if (ox < args.rows && oy < args.cols) {
        dst[static_cast<unsigned long long>(oy) * args.rows + ox] = sh[tx][ty];
    }
}

// ---------------------------------------------------------------------------
// Weight row rotation: f32 row divided by row_scale, sign, double FWHT-128.
// Grid: cols/128 * rows blocks, 128 threads each.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128)
void kir_hip_hi4_rotate_weights(const Hi4RotateWeightsArgs args) {
    const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
    if (tid >= 128u) return;
    const unsigned int blocks = args.cols >> 7;
    const unsigned int row = static_cast<unsigned int>(blockIdx.x) / blocks;
    const unsigned int block = static_cast<unsigned int>(blockIdx.x) - row * blocks;
    if (row >= args.rows || block * 128u >= args.cols) return;
    __shared__ double s[128];
    HI4_HIP_GLOBAL_CPTR(float) src =
        reinterpret_cast<HI4_HIP_GLOBAL_CPTR(float)>(args.src_va);
    HI4_HIP_GLOBAL_CPTR(float) row_scale =
        reinterpret_cast<HI4_HIP_GLOBAL_CPTR(float)>(args.row_scale_va);
    HI4_HIP_GLOBAL_PTR(float) dst =
        reinterpret_cast<HI4_HIP_GLOBAL_PTR(float)>(args.dst_va);
    const unsigned long long idx =
        static_cast<unsigned long long>(row) * args.cols + block * 128u + tid;
    const unsigned int sign_idx = args.col_off + block * 128u + tid;
    const unsigned int h = (args.seed ^ sign_idx) * 2654435761u;
    const float sign = ((h >> 31) != 0u) ? -1.0f : 1.0f;
    const float vf = (src[idx] / row_scale[row]) * sign;
    s[tid] = static_cast<double>(vf);
    __syncthreads();

#pragma unroll
    for (unsigned int n = 1u; n < 128u; n <<= 1) {
        const unsigned int span = n << 1;
        if ((tid & (span - 1u)) < n) {
            const unsigned int i = (tid / span) * span + (tid & (n - 1u));
            const double a = s[i];
            const double b = s[i + n];
            s[i] = a + b;
            s[i + n] = a - b;
        }
        __syncthreads();
    }
    const double inv_sqrt128 = 0.08838834764831845;
    dst[idx] = static_cast<float>(s[tid] * inv_sqrt128);
}

// ---------------------------------------------------------------------------
// FP32 GEMM: C[m,n] = A[m,k] * B[k,n] (+ C when flags & 1).
// flags & 2: A is stored row-major [k,m] (logical A^T).
// flags & 4: B is stored row-major [n,k] (logical B^T).
// 64x64x32 tile, 16x16 threads each computing 4x4 outputs, coalesced LDS loads.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void kir_hip_hi4_gemm_f32(const Hi4GemmF32Args args) {
    __shared__ float sA[64][33];
    __shared__ float sB[32][65];
    const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
    const unsigned int tx = tid & 15u;
    const unsigned int ty = tid >> 4;
    const unsigned int row0 = static_cast<unsigned int>(blockIdx.y) * 64u;
    const unsigned int col0 = static_cast<unsigned int>(blockIdx.x) * 64u;
    const bool accumulate = (args.flags & 1u) != 0u;
    const bool transpose_left = (args.flags & 2u) != 0u;
    const bool transpose_right = (args.flags & 4u) != 0u;
    HI4_HIP_GLOBAL_CPTR(float) a = reinterpret_cast<HI4_HIP_GLOBAL_CPTR(float)>(args.a_va);
    HI4_HIP_GLOBAL_CPTR(float) b = reinterpret_cast<HI4_HIP_GLOBAL_CPTR(float)>(args.b_va);
    HI4_HIP_GLOBAL_PTR(float) c = reinterpret_cast<HI4_HIP_GLOBAL_PTR(float)>(args.c_va);

    float c_acc[4][4] = {
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f}
    };

    for (unsigned int p0 = 0u; p0 < args.k; p0 += 32u) {
#pragma unroll
        for (unsigned int idx = tid; idx < 2048u; idx += 256u) {
            if (!transpose_left) {
                const unsigned int ar = idx >> 5;
                const unsigned int ap = idx & 31u;
                const unsigned int grow = row0 + ar;
                const unsigned int gk = p0 + ap;
                sA[ar][ap] = (grow < args.m && gk < args.k)
                    ? a[static_cast<unsigned long long>(grow) * args.k + gk]
                    : 0.0f;
            } else {
                const unsigned int ap = idx >> 6;
                const unsigned int ar = idx & 63u;
                const unsigned int gk = p0 + ap;
                const unsigned int grow = row0 + ar;
                sA[ar][ap] = (grow < args.m && gk < args.k)
                    ? a[static_cast<unsigned long long>(gk) * args.m + grow]
                    : 0.0f;
            }
            if (!transpose_right) {
                const unsigned int bp = idx >> 6;
                const unsigned int bc = idx & 63u;
                const unsigned int gk2 = p0 + bp;
                const unsigned int gcol = col0 + bc;
                sB[bp][bc] = (gk2 < args.k && gcol < args.n)
                    ? b[static_cast<unsigned long long>(gk2) * args.n + gcol]
                    : 0.0f;
            } else {
                const unsigned int bc = idx >> 5;
                const unsigned int bp = idx & 31u;
                const unsigned int gcol = col0 + bc;
                const unsigned int gk2 = p0 + bp;
                sB[bp][bc] = (gk2 < args.k && gcol < args.n)
                    ? b[static_cast<unsigned long long>(gcol) * args.k + gk2]
                    : 0.0f;
            }
        }
        __syncthreads();

#pragma unroll
        for (unsigned int p = 0u; p < 32u; p++) {
            const float a0 = sA[ty + 0u][p];
            const float a1 = sA[ty + 16u][p];
            const float a2 = sA[ty + 32u][p];
            const float a3 = sA[ty + 48u][p];
            const float b0 = sB[p][tx + 0u];
            const float b1 = sB[p][tx + 16u];
            const float b2 = sB[p][tx + 32u];
            const float b3 = sB[p][tx + 48u];
            c_acc[0][0] = a0 * b0 + c_acc[0][0];
            c_acc[0][1] = a0 * b1 + c_acc[0][1];
            c_acc[0][2] = a0 * b2 + c_acc[0][2];
            c_acc[0][3] = a0 * b3 + c_acc[0][3];
            c_acc[1][0] = a1 * b0 + c_acc[1][0];
            c_acc[1][1] = a1 * b1 + c_acc[1][1];
            c_acc[1][2] = a1 * b2 + c_acc[1][2];
            c_acc[1][3] = a1 * b3 + c_acc[1][3];
            c_acc[2][0] = a2 * b0 + c_acc[2][0];
            c_acc[2][1] = a2 * b1 + c_acc[2][1];
            c_acc[2][2] = a2 * b2 + c_acc[2][2];
            c_acc[2][3] = a2 * b3 + c_acc[2][3];
            c_acc[3][0] = a3 * b0 + c_acc[3][0];
            c_acc[3][1] = a3 * b1 + c_acc[3][1];
            c_acc[3][2] = a3 * b2 + c_acc[3][2];
            c_acc[3][3] = a3 * b3 + c_acc[3][3];
        }
        __syncthreads();
    }

#pragma unroll
    for (unsigned int i = 0u; i < 4u; i++) {
        const unsigned int r = row0 + ty + i * 16u;
        if (r < args.m) {
#pragma unroll
            for (unsigned int j = 0u; j < 4u; j++) {
                const unsigned int cc = col0 + tx + j * 16u;
                if (cc < args.n) {
                    const unsigned long long out_i = static_cast<unsigned long long>(r) * args.n + cc;
                    const float v = c_acc[i][j];
                    c[out_i] = accumulate ? (c[out_i] + v) : v;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// HI4 Hessian-weighted group-scale search.
// Grid: ceil(rows/8) blocks, 256 threads (8 waves of 32).
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void kir_hip_hi4_group_search(const Hi4GroupSearchArgs args) {
    __shared__ float s_hgg[1024];
    const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
    const unsigned int lane = tid & 31u;
    const unsigned int wave = tid >> 5;
    const unsigned int group = args.group;
    const unsigned int hgg_elems = group * group;
    HI4_HIP_GLOBAL_CPTR(float) work =
        reinterpret_cast<HI4_HIP_GLOBAL_CPTR(float)>(args.work_va);
    HI4_HIP_GLOBAL_CPTR(float) hgg =
        reinterpret_cast<HI4_HIP_GLOBAL_CPTR(float)>(args.hgg_va);
    HI4_HIP_GLOBAL_PTR(signed char) q_out =
        reinterpret_cast<HI4_HIP_GLOBAL_PTR(signed char)>(args.q_va);
    HI4_HIP_GLOBAL_PTR(float) e_out =
        reinterpret_cast<HI4_HIP_GLOBAL_PTR(float)>(args.e_va);
    HI4_HIP_GLOBAL_PTR(float) scale_out =
        reinterpret_cast<HI4_HIP_GLOBAL_PTR(float)>(args.scale_va);

    for (unsigned int i = tid; i < hgg_elems; i += 256u) {
        s_hgg[i] = (args.has_h != 0u)
            ? hgg[static_cast<unsigned long long>(args.group_index) * hgg_elems + i]
            : 0.0f;
    }
    __syncthreads();

    const unsigned long long row =
        static_cast<unsigned long long>(blockIdx.x) * 8u + wave;
    if (row >= args.rows || wave >= 8u) return;
    const bool active = lane < group;
    float blk = 0.0f;
    if (active) {
        blk = work[row * args.cols + args.g0 + lane];
    }
    float amax = hi4_warp_max(hi4_f32_abs(blk));
    if (!(amax > 1e-12f)) amax = 1e-12f;
    const float qmin_f = static_cast<float>(args.qmin);
    const float qmax_f = static_cast<float>(args.qmax);
    float best_cost = __builtin_inff();
    float best_s = 0.0f;
    int best_q = 0;
    const unsigned int nscales = (args.qad != 0u) ? 3u : 1u;

    for (unsigned int ci = 0u; ci < args.nclips; ci++) {
        const float clip = args.clips[ci];
        const float s8 = hi4_e4m3_round_f32(amax / clip);
        for (unsigned int si = 0u; si < nscales; si++) {
            float s = s8;
            if (si == 1u) s = hi4_e4m3_round_f32(s8 * 1.125f);
            else if (si == 2u) s = hi4_e4m3_round_f32(s8 * 0.875f);
            const float s_div = (s < 1e-30f) ? 1e-30f : s;
            const float ratio = blk / s_div;
            float qf = hi4_round_half_even(ratio);
            if (qf < qmin_f) qf = qmin_f;
            if (qf > qmax_f) qf = qmax_f;
            const int qi = static_cast<int>(qf);
            const float err = active ? (blk - qf * s) : 0.0f;
            float cost_lane = 0.0f;
            if (args.has_h != 0u) {
                float he = 0.0f;
                if (active) {
                    const unsigned int row_base = lane * group;
                    for (unsigned int j = 0u; j < group; j++) {
                        const float ej = hi4_read_lane_f32(err, static_cast<int>(j));
                        he = s_hgg[row_base + j] * ej + he;
                    }
                    cost_lane = err * he;
                }
            } else {
                cost_lane = err * err;
            }
            const float cost = hi4_warp_sum(cost_lane);
            if (cost < best_cost) {
                best_cost = cost;
                best_s = s;
                best_q = qi;
            }
        }
    }

    if (active) {
        const unsigned long long qidx = row * group + lane;
        q_out[qidx] = static_cast<signed char>(best_q);
        e_out[qidx] = blk - static_cast<float>(best_q) * best_s;
    }
    if (lane == 0u) {
        scale_out[row] = best_s;
    }
}

// ---------------------------------------------------------------------------
// GPTQ rank-group update on far-column work rows.
// Grid: ceil(width/16) * ceil(rows/16) blocks, 256 threads (16x16 tile).
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void kir_hip_hi4_gptq_update(const Hi4GptqUpdateArgs args) {
    __shared__ float sE[16][32];
    __shared__ float sP[16][32];
    const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
    const unsigned int tx = tid & 15u;
    const unsigned int ty = tid >> 4;
    const unsigned int tiles_x = (args.width + 15u) >> 4;
    const unsigned int tile_x = static_cast<unsigned int>(blockIdx.x) % tiles_x;
    const unsigned int tile_y = static_cast<unsigned int>(blockIdx.x) / tiles_x;
    const unsigned int row0 = tile_y * 16u;
    const unsigned int col_tile0 = tile_x * 16u;
    const unsigned int row_base = row0 + ty;
    const unsigned int col_base = col_tile0 + ty;
    const unsigned int group = args.group;
    HI4_HIP_GLOBAL_PTR(float) work =
        reinterpret_cast<HI4_HIP_GLOBAL_PTR(float)>(args.work_va);
    HI4_HIP_GLOBAL_CPTR(float) e =
        reinterpret_cast<HI4_HIP_GLOBAL_CPTR(float)>(args.e_va);
    HI4_HIP_GLOBAL_CPTR(float) p =
        reinterpret_cast<HI4_HIP_GLOBAL_CPTR(float)>(args.p_va);

    for (unsigned int half = 0u; half < 2u; half++) {
        const unsigned int gi = tx + half * 16u;
        if (gi < group) {
            sE[ty][gi] = (row_base < args.rows)
                ? e[static_cast<unsigned long long>(row_base) * group + gi]
                : 0.0f;
            sP[ty][gi] = (col_base < args.width)
                ? p[static_cast<unsigned long long>(col_base) * group + gi]
                : 0.0f;
        }
    }
    __syncthreads();

    const unsigned int col = col_tile0 + tx;
    if (row_base < args.rows && col < args.width) {
        float acc = 0.0f;
        for (unsigned int i = 0u; i < group; i++) {
            acc = sE[ty][i] * sP[tx][i] + acc;
        }
        const unsigned long long widx =
            static_cast<unsigned long long>(row_base) * args.k +
            args.start_col + col;
        work[widx] -= acc;
    }
}

__device__ __forceinline__ float hi4_tanh_pos_f32(float u) {
    if (u >= 12.0f) return 1.0f;
    const float e = __builtin_amdgcn_exp2f(-2.88539008178f * u);
    return (1.0f - e) / (1.0f + e);
}

__device__ __forceinline__ float hi4_cos_pi_rfs_f32(float x_norm, float q) {
    const int qi = static_cast<int>(q);
    float sign = ((qi & 1) != 0) ? -1.0f : 1.0f;
    float u = x_norm;
    if (u > 0.5f) {
        sign = -sign;
        u = 1.0f - u;
    }
    const float w = 3.14159265359f * u;
    const float w2 = w * w;
    const float c = 1.0f - w2 * (0.5f - w2 * (0.04166666667f - w2 * (0.00138888889f -
        w2 * (0.000024801587f - w2 * 0.00000027557319f))));
    return sign * c;
}

__device__ __forceinline__ void hi4_fwht128_lds_f32(__shared__ float s[128], unsigned int tid) {
#pragma unroll
    for (unsigned int n = 1u; n < 128u; n <<= 1) {
        const unsigned int span = n << 1;
        if ((tid & (span - 1u)) < n) {
            const unsigned int i = (tid / span) * span + (tid & (n - 1u));
            const float a = s[i];
            const float b = s[i + n];
            s[i] = a + b;
            s[i + n] = a - b;
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// QAD MoE Kernels (Wave32, 0 spills): FWHT-128 + RFS-Act, Scale/Act, Grads
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128)
void kir_hip_qad_fwht128_rfs_f32(const Hi4QadFwhtRfsArgs args) {
    __shared__ float s[128];
    __shared__ float s_red[4];
    __shared__ unsigned int s_nan[4];
    const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
    const unsigned int row = static_cast<unsigned int>(blockIdx.x);
    if (tid >= 128u || row >= args.rows) return;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int n_tiles = args.cols >> 7;
    const unsigned long long row_off = static_cast<unsigned long long>(row) * args.cols;
    const float inv_sqrt128 = 0.08838834764831845f;

    HI4_HIP_GLOBAL_CPTR(float) src = reinterpret_cast<HI4_HIP_GLOBAL_CPTR(float)>(args.src_va);
    HI4_HIP_GLOBAL_PTR(float) out_q = reinterpret_cast<HI4_HIP_GLOBAL_PTR(float)>(args.out_q_va);
    HI4_HIP_GLOBAL_PTR(float) out_aux = reinterpret_cast<HI4_HIP_GLOBAL_PTR(float)>(args.out_aux_va);

    float thread_max = 0.0f;
    unsigned int thread_nan = 0u;
    for (unsigned int tile = 0u; tile < n_tiles; tile++) {
        const unsigned int col = tile * 128u + tid;
        const float sgn = (hi4_hash_sign(args.seed, args.col_off + col) != 0u) ? -1.0f : 1.0f;
        s[tid] = src[row_off + col] * sgn;
        __syncthreads();
        hi4_fwht128_lds_f32(s, tid);
        const float vr = s[tid] * inv_sqrt128;
        out_q[row_off + col] = vr;
        if (!hi4_f32_isfinite(vr)) {
            thread_nan = 1u;
        } else {
            const float av = hi4_f32_abs(vr);
            thread_max = (av > thread_max) ? av : thread_max;
        }
        __syncthreads();
    }

    const float w_max = hi4_warp_max(thread_max);
    unsigned int w_nan = thread_nan;
    w_nan |= static_cast<unsigned int>(__builtin_amdgcn_ds_swizzle(static_cast<int>(w_nan), (16 << 10) | 0x1F));
    w_nan |= static_cast<unsigned int>(__builtin_amdgcn_ds_swizzle(static_cast<int>(w_nan), (8 << 10) | 0x1F));
    w_nan |= static_cast<unsigned int>(__builtin_amdgcn_ds_swizzle(static_cast<int>(w_nan), (4 << 10) | 0x1F));
    w_nan |= static_cast<unsigned int>(__builtin_amdgcn_ds_swizzle(static_cast<int>(w_nan), (2 << 10) | 0x1F));
    w_nan |= static_cast<unsigned int>(__builtin_amdgcn_ds_swizzle(static_cast<int>(w_nan), (1 << 10) | 0x1F));
    if (lane == 0u) {
        s_red[warp] = w_max;
        s_nan[warp] = w_nan;
    }
    __syncthreads();

    if (tid == 0u) {
        float bm = s_red[0];
        bm = (s_red[1] > bm) ? s_red[1] : bm;
        bm = (s_red[2] > bm) ? s_red[2] : bm;
        bm = (s_red[3] > bm) ? s_red[3] : bm;
        s_red[0] = bm;
        s_nan[0] = s_nan[0] | s_nan[1] | s_nan[2] | s_nan[3];
    }
    __syncthreads();

    if (s_nan[0] != 0u) {
        const float nan_v = hi4_u2f(0x7FC00000u);
        if (args.want_grad == 0u && tid == 0u) out_aux[row] = hi4_u2f(0x7F800000u);
        for (unsigned int tile = 0u; tile < n_tiles; tile++) {
            const unsigned int col = tile * 128u + tid;
            out_q[row_off + col] = nan_v;
            if (args.want_grad != 0u) out_aux[row_off + col] = nan_v;
        }
        return;
    }

    const float amax = (s_red[0] > 1e-12f) ? s_red[0] : 1e-12f;
    const float dx = amax / 127.0f;

    if (args.want_grad == 0u) {
        if (tid == 0u) out_aux[row] = dx;
        for (unsigned int tile = 0u; tile < n_tiles; tile++) {
            const unsigned int col = tile * 128u + tid;
            const float z = out_q[row_off + col] / dx;
            const float zc = (z < -127.0f) ? -127.0f : ((z > 127.0f) ? 127.0f : z);
            out_q[row_off + col] = hi4_round_half_even(zc);
        }
        return;
    }

    const float rfs_c = 4.442882938f * args.rfs_a;
    float thread_sum_g = 0.0f;
    for (unsigned int tile = 0u; tile < n_tiles; tile++) {
        const unsigned int col = tile * 128u + tid;
        const float v = out_q[row_off + col];
        const float z = v / dx;
        const float zc = (z < -127.0f) ? -127.0f : ((z > 127.0f) ? 127.0f : z);
        const float q = hi4_round_half_even(zc);
        const float in_range = (hi4_f32_abs(z) <= 127.5f) ? 1.0f : 0.0f;
        out_q[row_off + col] = q * dx;
        if (args.rfs_a > 0.0f) {
            const float x_norm = z - __builtin_floorf(z);
            const float cs = hi4_cos_pi_rfs_f32(x_norm, q);
            const float g = (1.0f - rfs_c * cs) / (1.0f + rfs_c * cs);
            thread_sum_g += g;
            out_aux[row_off + col] = g * in_range;
        } else {
            out_aux[row_off + col] = in_range;
        }
    }
    if (args.rfs_a > 0.0f) {
        const float w_sum = hi4_warp_sum(thread_sum_g);
        if (lane == 0u) s_red[warp] = w_sum;
        __syncthreads();
        if (tid == 0u) s_red[0] = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        __syncthreads();
        const float mean_g = s_red[0] / static_cast<float>(args.cols);
        const float inv_denom = 1.0f / ((mean_g > 1e-6f) ? mean_g : 1e-6f);
        for (unsigned int tile = 0u; tile < n_tiles; tile++) {
            const unsigned int col = tile * 128u + tid;
            out_aux[row_off + col] *= inv_denom;
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void kir_hip_qad_scale_act_f32(const Hi4QadScaleActArgs args) {
    const unsigned long long gid =
        static_cast<unsigned long long>(blockIdx.x) * 256u +
        static_cast<unsigned int>(threadIdx.x);
    const unsigned long long total = static_cast<unsigned long long>(args.rows) * args.cols;
    if (gid >= total) return;
    const unsigned int row = static_cast<unsigned int>(gid / args.cols);
    const unsigned int col = static_cast<unsigned int>(gid - static_cast<unsigned long long>(row) * args.cols);

    HI4_HIP_GLOBAL_CPTR(float) y_pre = reinterpret_cast<HI4_HIP_GLOBAL_CPTR(float)>(args.y_pre_va);
    HI4_HIP_GLOBAL_CPTR(float) eff_table = reinterpret_cast<HI4_HIP_GLOBAL_CPTR(float)>(args.eff_table_va);
    HI4_HIP_GLOBAL_CPTR(unsigned int) row_expert = reinterpret_cast<HI4_HIP_GLOBAL_CPTR(unsigned int)>(args.row_expert_va);

    float v = y_pre[gid];
    if ((args.flags & 1u) != 0u) {
        HI4_HIP_GLOBAL_CPTR(float) dx = reinterpret_cast<HI4_HIP_GLOBAL_CPTR(float)>(args.dx_va);
        v *= dx[row];
    }
    const unsigned int e = row_expert[row];
    const float scaled = v * eff_table[static_cast<unsigned long long>(e) * args.cols + col];
    if ((args.flags & 4u) != 0u) {
        HI4_HIP_GLOBAL_PTR(float) out_pre = reinterpret_cast<HI4_HIP_GLOBAL_PTR(float)>(args.out_pre_va);
        out_pre[gid] = scaled;
    }
    if ((args.flags & 2u) != 0u) {
        HI4_HIP_GLOBAL_PTR(float) out_act = reinterpret_cast<HI4_HIP_GLOBAL_PTR(float)>(args.out_act_va);
        float act = 0.0f;
        if (scaled > 0.0f) {
            const float u = scaled / args.clamp_scale;
            const float z = args.clamp_scale * hi4_tanh_pos_f32(u);
            act = z * z;
        }
        out_act[gid] = act;
    }
}

extern "C" __global__ __launch_bounds__(256)
void kir_hip_qad_accum_scale_grad_raw_f32(const Hi4QadAccumScaleArgs args) {
    const unsigned int col = static_cast<unsigned int>(blockIdx.x) * 256u +
        static_cast<unsigned int>(threadIdx.x);
    const unsigned int e = static_cast<unsigned int>(blockIdx.y);
    if (col >= args.cols || e >= args.num_experts) return;

    HI4_HIP_GLOBAL_CPTR(unsigned int) row_offsets = reinterpret_cast<HI4_HIP_GLOBAL_CPTR(unsigned int)>(args.row_offsets_va);
    const unsigned int r0 = row_offsets[e];
    const unsigned int r1 = row_offsets[e + 1u];

    HI4_HIP_GLOBAL_CPTR(float) grad_out = reinterpret_cast<HI4_HIP_GLOBAL_CPTR(float)>(args.grad_out_va);
    HI4_HIP_GLOBAL_CPTR(float) y_pre = reinterpret_cast<HI4_HIP_GLOBAL_CPTR(float)>(args.y_pre_va);
    HI4_HIP_GLOBAL_CPTR(float) eff_table = reinterpret_cast<HI4_HIP_GLOBAL_CPTR(float)>(args.eff_table_va);
    HI4_HIP_GLOBAL_PTR(float) grad_eff = reinterpret_cast<HI4_HIP_GLOBAL_PTR(float)>(args.grad_eff_va);
    const bool write_raw = args.grad_raw_va != 0ull;
    HI4_HIP_GLOBAL_PTR(float) grad_raw = write_raw
        ? reinterpret_cast<HI4_HIP_GLOBAL_PTR(float)>(args.grad_raw_va)
        : nullptr;

    const float eff = eff_table[static_cast<unsigned long long>(e) * args.cols + col];
    float acc = 0.0f;
    for (unsigned int r = r0; r < r1; r++) {
        const unsigned long long idx = static_cast<unsigned long long>(r) * args.cols + col;
        const float g = grad_out[idx];
        acc += g * y_pre[idx];
        if (write_raw) grad_raw[idx] = g * eff;
    }
    grad_eff[static_cast<unsigned long long>(e) * args.cols + col] = acc;
}

extern "C" __global__ __launch_bounds__(128)
void kir_hip_qad_rfs_unrot128_bwd_f32(const Hi4QadRfsUnrotBwdArgs args) {
    __shared__ float s[128];
    const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
    const unsigned int row = static_cast<unsigned int>(blockIdx.x);
    if (tid >= 128u || row >= args.rows) return;
    const unsigned int n_tiles = args.cols >> 7;
    const unsigned long long row_off = static_cast<unsigned long long>(row) * args.cols;
    const float inv_sqrt128 = 0.08838834764831845f;

    HI4_HIP_GLOBAL_CPTR(float) grad_rot = reinterpret_cast<HI4_HIP_GLOBAL_CPTR(float)>(args.grad_rot_va);
    HI4_HIP_GLOBAL_CPTR(float) g_saved = reinterpret_cast<HI4_HIP_GLOBAL_CPTR(float)>(args.g_saved_va);
    HI4_HIP_GLOBAL_PTR(float) out = reinterpret_cast<HI4_HIP_GLOBAL_PTR(float)>(args.out_va);

    for (unsigned int tile = 0u; tile < n_tiles; tile++) {
        const unsigned int col = tile * 128u + tid;
        s[tid] = grad_rot[row_off + col] * g_saved[row_off + col];
        __syncthreads();
        hi4_fwht128_lds_f32(s, tid);
        const float sgn = (hi4_hash_sign(args.seed, args.col_off + col) != 0u) ? -1.0f : 1.0f;
        out[row_off + col] = s[tid] * (inv_sqrt128 * sgn);
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256)
void kir_hip_qad_clamped_relu2_bwd_f32(const Hi4QadActBwdArgs args) {
    const unsigned int gid = static_cast<unsigned int>(blockIdx.x) * 256u +
        static_cast<unsigned int>(threadIdx.x);
    if (gid >= args.total_elems) return;

    HI4_HIP_GLOBAL_CPTR(float) x = reinterpret_cast<HI4_HIP_GLOBAL_CPTR(float)>(args.x_va);
    HI4_HIP_GLOBAL_CPTR(float) grad_act = reinterpret_cast<HI4_HIP_GLOBAL_CPTR(float)>(args.grad_act_va);
    HI4_HIP_GLOBAL_PTR(float) grad_x = reinterpret_cast<HI4_HIP_GLOBAL_PTR(float)>(args.grad_x_va);

    const float xv = x[gid];
    if (xv <= 0.0f) {
        grad_x[gid] = 0.0f;
        return;
    }
    const float t = hi4_tanh_pos_f32(xv / args.clamp_scale);
    grad_x[gid] = grad_act[gid] * (2.0f * args.clamp_scale * t * (1.0f - t * t));
}
