// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hi2 project
#include <torch/extension.h>

#ifdef __HIP_PLATFORM_AMD__
#include <c10/hip/HIPStream.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define HI2_CURRENT_STREAM() c10::hip::getCurrentHIPStream().stream()
#else
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define HI2_CURRENT_STREAM() c10::cuda::getCurrentCUDAStream().stream()
#endif

namespace {

constexpr int R_TILE = 8;
constexpr int BLOCK_THREADS = 128;

__global__ void gptq_block_v4_kernel(
    const float* __restrict__ wc,
    int64_t i1,
    int64_t blk,
    int64_t R,
    int64_t K,
    const float* __restrict__ sc,
    const uint8_t* __restrict__ nb,
    const float* __restrict__ u,
    const float* __restrict__ cb2,
    const float* __restrict__ cb3,
    const float* __restrict__ cb4,
    uint8_t* __restrict__ codes,
    float* __restrict__ err) {
    const int tx = threadIdx.x;
    const int64_t r_base = static_cast<int64_t>(blockIdx.x) * R_TILE;
    const int64_t b = static_cast<int64_t>(blockIdx.y);

    __shared__ float s_sc[R_TILE];
    __shared__ uint8_t s_nb[R_TILE];
    __shared__ float s_cb2[4];
    __shared__ float s_cb3[8];
    __shared__ float s_cb4[16];
    __shared__ float s_b2[3];
    __shared__ float s_b3[7];
    __shared__ float s_b4[15];
    __shared__ float s_e[2][R_TILE];

    if (tx < R_TILE) {
        const int64_t row = r_base + tx;
        if (row < R) {
            s_sc[tx] = sc[b * R + row];
            s_nb[tx] = nb[b * R + row];
        } else {
            s_sc[tx] = 0.0f;
            s_nb[tx] = 2;
        }
    }
    if (tx < 4) {
        s_cb2[tx] = cb2[tx];
    }
    if (tx < 8) {
        s_cb3[tx] = cb3[tx];
    }
    if (tx < 16) {
        s_cb4[tx] = cb4[tx];
    }
    __syncthreads();

    if (tx < 3) {
        s_b2[tx] = 0.5f * (s_cb2[tx] + s_cb2[tx + 1]);
    }
    if (tx < 7) {
        s_b3[tx] = 0.5f * (s_cb3[tx] + s_cb3[tx + 1]);
    }
    if (tx < 15) {
        s_b4[tx] = 0.5f * (s_cb4[tx] + s_cb4[tx + 1]);
    }
    __syncthreads();

    float w_reg[R_TILE];
    const int64_t wc_base = b * R * K + i1;
#pragma unroll
    for (int rr = 0; rr < R_TILE; ++rr) {
        const int64_t row = r_base + rr;
        w_reg[rr] = (row < R && tx < blk) ? wc[wc_base + row * K + tx] : 0.0f;
    }

    const float* u_ptr = u + b * K * K + i1 * K + i1;
    uint8_t* codes_ptr = codes + b * R * K + i1;
    float* err_ptr = err + b * R * blk;

    for (int i = 0; i < blk; ++i) {
        if (tx == i) {
            const float uii = u_ptr[static_cast<int64_t>(i) * K + i];
#pragma unroll
            for (int rr = 0; rr < R_TILE; ++rr) {
                const int64_t row = r_base + rr;
                if (row < R) {
                    const float wval = w_reg[rr];
                    const float sc_val = s_sc[rr];
                    const uint8_t nbits = s_nb[rr];
                    uint8_t q = 0;
                    float c = 0.0f;

                    if (sc_val == 0.0f) {
                        q = 0;
                        c = (nbits == 2) ? s_cb2[0]
                                         : (nbits == 3 ? s_cb3[0] : s_cb4[0]);
                    } else {
                        const float safe_sc = fmaxf(sc_val, 1e-30f);
                        const float v = wval / safe_sc;
                        if (nbits == 2) {
                            int idx = 0;
#pragma unroll
                            for (int m = 0; m < 3; ++m) {
                                idx += (s_b2[m] < v) ? 1 : 0;
                            }
                            q = static_cast<uint8_t>(idx);
                            c = s_cb2[idx];
                        } else if (nbits == 3) {
                            int idx = 0;
#pragma unroll
                            for (int m = 0; m < 7; ++m) {
                                idx += (s_b3[m] < v) ? 1 : 0;
                            }
                            q = static_cast<uint8_t>(idx);
                            c = s_cb3[idx];
                        } else {
                            int idx = 0;
#pragma unroll
                            for (int m = 0; m < 15; ++m) {
                                idx += (s_b4[m] < v) ? 1 : 0;
                            }
                            q = static_cast<uint8_t>(idx);
                            c = s_cb4[idx];
                        }
                    }

                    const float wq = __half2float(__float2half(sc_val * c));
                    const float e = (wval - wq) / uii;
                    s_e[i & 1][rr] = e;
                    codes_ptr[row * K + i] = q;
                    err_ptr[row * blk + i] = e;
                }
            }
        }
        __syncthreads();

        if (tx > i && tx < blk) {
            const float uij = u_ptr[static_cast<int64_t>(i) * K + tx];
            const int buf = i & 1;
#pragma unroll
            for (int rr = 0; rr < R_TILE; ++rr) {
                w_reg[rr] = fmaf(-s_e[buf][rr], uij, w_reg[rr]);
            }
        }
    }
}

__global__ void gptq_block_v5_kernel(
    const float* __restrict__ wc,
    int64_t i1,
    int64_t blk,
    int64_t R,
    int64_t K,
    const float* __restrict__ sc,
    const uint8_t* __restrict__ nb,
    const float* __restrict__ u,
    const float* __restrict__ cb2,
    const float* __restrict__ cb3,
    const float* __restrict__ cb4,
    int16_t* __restrict__ codes,
    float* __restrict__ err) {
    const int tx = threadIdx.x;
    const int64_t r_base = static_cast<int64_t>(blockIdx.x) * R_TILE;
    const int64_t b = static_cast<int64_t>(blockIdx.y);

    __shared__ float s_sc[R_TILE];
    __shared__ uint8_t s_nb[R_TILE];
    __shared__ float s_cb2[4];
    __shared__ float s_cb3[8];
    __shared__ float s_cb4[16];
    __shared__ float s_b2[3];
    __shared__ float s_b3[7];
    __shared__ float s_b4[15];
    __shared__ float s_e[2][R_TILE];

    if (tx < R_TILE) {
        const int64_t row = r_base + tx;
        if (row < R) {
            s_sc[tx] = sc[b * R + row];
            s_nb[tx] = nb[b * R + row];
        } else {
            s_sc[tx] = 0.0f;
            s_nb[tx] = 2;
        }
    }
    if (tx < 4) {
        s_cb2[tx] = cb2[tx];
    }
    if (tx < 8) {
        s_cb3[tx] = cb3[tx];
    }
    if (tx < 16) {
        s_cb4[tx] = cb4[tx];
    }
    __syncthreads();

    if (tx < 3) {
        s_b2[tx] = 0.5f * (s_cb2[tx] + s_cb2[tx + 1]);
    }
    if (tx < 7) {
        s_b3[tx] = 0.5f * (s_cb3[tx] + s_cb3[tx + 1]);
    }
    if (tx < 15) {
        s_b4[tx] = 0.5f * (s_cb4[tx] + s_cb4[tx + 1]);
    }
    __syncthreads();

    float w_reg[R_TILE];
    const int64_t wc_base = b * R * K + i1;
#pragma unroll
    for (int rr = 0; rr < R_TILE; ++rr) {
        const int64_t row = r_base + rr;
        w_reg[rr] = (row < R && tx < blk) ? wc[wc_base + row * K + tx] : 0.0f;
    }

    const float* u_ptr = u + b * K * K + i1 * K + i1;
    int16_t* codes_ptr = codes + b * R * K + i1;
    float* err_ptr = err + b * R * blk;

    for (int i = 0; i < blk; ++i) {
        if (tx == i) {
            const float uii = u_ptr[static_cast<int64_t>(i) * K + i];
#pragma unroll
            for (int rr = 0; rr < R_TILE; ++rr) {
                const int64_t row = r_base + rr;
                if (row < R) {
                    const float wval = w_reg[rr];
                    const float sc_val = s_sc[rr];
                    const uint8_t nbits = s_nb[rr];
                    int16_t q = 0;
                    float c = 0.0f;

                    if (sc_val <= 0.0f) {
                        q = 0;
                        if (nbits == 8) {
                            c = 0.0f;
                        } else {
                            c = (nbits == 2) ? s_cb2[0]
                                             : (nbits == 3 ? s_cb3[0] : s_cb4[0]);
                        }
                    } else {
                        const float safe_sc = fmaxf(sc_val, 1e-30f);
                        const float v = wval / safe_sc;
                        if (nbits == 8) {
                            const int qi =
                                static_cast<int>(fminf(fmaxf(rintf(v), -127.0f), 127.0f));
                            q = static_cast<int16_t>(qi);
                            c = static_cast<float>(qi);
                        } else if (nbits == 2) {
                            int idx = 0;
#pragma unroll
                            for (int m = 0; m < 3; ++m) {
                                idx += (s_b2[m] < v) ? 1 : 0;
                            }
                            q = static_cast<int16_t>(idx);
                            c = s_cb2[idx];
                        } else if (nbits == 3) {
                            int idx = 0;
#pragma unroll
                            for (int m = 0; m < 7; ++m) {
                                idx += (s_b3[m] < v) ? 1 : 0;
                            }
                            q = static_cast<int16_t>(idx);
                            c = s_cb3[idx];
                        } else {
                            int idx = 0;
#pragma unroll
                            for (int m = 0; m < 15; ++m) {
                                idx += (s_b4[m] < v) ? 1 : 0;
                            }
                            q = static_cast<int16_t>(idx);
                            c = s_cb4[idx];
                        }
                    }

                    const float wq = sc_val * c;
                    const float e = (wval - wq) / uii;
                    s_e[i & 1][rr] = e;
                    codes_ptr[row * K + i] = q;
                    err_ptr[row * blk + i] = e;
                }
            }
        }
        __syncthreads();

        if (tx > i && tx < blk) {
            const float uij = u_ptr[static_cast<int64_t>(i) * K + tx];
            const int buf = i & 1;
#pragma unroll
            for (int rr = 0; rr < R_TILE; ++rr) {
                w_reg[rr] = fmaf(-s_e[buf][rr], uij, w_reg[rr]);
            }
        }
    }
}

}  // namespace

void gptq_block_v4(
    torch::Tensor wc,
    int64_t i1,
    int64_t blk,
    torch::Tensor sc,
    torch::Tensor nb,
    torch::Tensor u,
    torch::Tensor cb2,
    torch::Tensor cb3,
    torch::Tensor cb4,
    torch::Tensor codes,
    torch::Tensor err) {
    TORCH_CHECK(wc.is_cuda(), "wc must be on GPU");
    TORCH_CHECK(wc.dim() == 3 && wc.is_contiguous(), "wc must be contiguous [B, R, K]");
    TORCH_CHECK(wc.scalar_type() == torch::kFloat32, "wc must be float32");
    TORCH_CHECK(sc.is_contiguous() && sc.scalar_type() == torch::kFloat32, "sc must be contiguous float32");
    TORCH_CHECK(nb.is_contiguous() && nb.scalar_type() == torch::kUInt8, "nb must be contiguous uint8");
    TORCH_CHECK(u.is_contiguous() && u.scalar_type() == torch::kFloat32, "u must be contiguous float32");
    TORCH_CHECK(cb2.is_contiguous() && cb2.numel() == 4, "cb2 must have 4 elements");
    TORCH_CHECK(cb3.is_contiguous() && cb3.numel() == 8, "cb3 must have 8 elements");
    TORCH_CHECK(cb4.is_contiguous() && cb4.numel() == 16, "cb4 must have 16 elements");
    TORCH_CHECK(codes.is_contiguous() && codes.scalar_type() == torch::kUInt8, "codes must be contiguous uint8");
    TORCH_CHECK(err.is_contiguous() && err.scalar_type() == torch::kFloat32, "err must be contiguous float32");
    TORCH_CHECK(blk > 0 && blk <= BLOCK_THREADS, "blk must be in 1..128");

    const int64_t B = wc.size(0);
    const int64_t R = wc.size(1);
    const int64_t K = wc.size(2);
    if (B == 0 || R == 0) {
        return;
    }

    const dim3 grid(
        static_cast<unsigned int>((R + R_TILE - 1) / R_TILE),
        static_cast<unsigned int>(B));
    const dim3 block(BLOCK_THREADS);
    auto stream = HI2_CURRENT_STREAM();

    gptq_block_v4_kernel<<<grid, block, 0, stream>>>(
        wc.data_ptr<float>(),
        i1,
        blk,
        R,
        K,
        sc.data_ptr<float>(),
        nb.data_ptr<uint8_t>(),
        u.data_ptr<float>(),
        cb2.data_ptr<float>(),
        cb3.data_ptr<float>(),
        cb4.data_ptr<float>(),
        codes.data_ptr<uint8_t>(),
        err.data_ptr<float>());
}

void gptq_block_v5(
    torch::Tensor wc,
    int64_t i1,
    int64_t blk,
    torch::Tensor sc,
    torch::Tensor nb,
    torch::Tensor u,
    torch::Tensor cb2,
    torch::Tensor cb3,
    torch::Tensor cb4,
    torch::Tensor codes,
    torch::Tensor err) {
    TORCH_CHECK(wc.is_cuda(), "wc must be on GPU");
    TORCH_CHECK(wc.dim() == 3 && wc.is_contiguous(), "wc must be contiguous [B, R, K]");
    TORCH_CHECK(wc.scalar_type() == torch::kFloat32, "wc must be float32");
    TORCH_CHECK(sc.is_contiguous() && sc.scalar_type() == torch::kFloat32, "sc must be contiguous float32");
    TORCH_CHECK(nb.is_contiguous() && nb.scalar_type() == torch::kUInt8, "nb must be contiguous uint8");
    TORCH_CHECK(u.is_contiguous() && u.scalar_type() == torch::kFloat32, "u must be contiguous float32");
    TORCH_CHECK(cb2.is_contiguous() && cb2.numel() == 4, "cb2 must have 4 elements");
    TORCH_CHECK(cb3.is_contiguous() && cb3.numel() == 8, "cb3 must have 8 elements");
    TORCH_CHECK(cb4.is_contiguous() && cb4.numel() == 16, "cb4 must have 16 elements");
    TORCH_CHECK(codes.is_contiguous() && codes.scalar_type() == torch::kInt16, "codes must be contiguous int16");
    TORCH_CHECK(err.is_contiguous() && err.scalar_type() == torch::kFloat32, "err must be contiguous float32");
    TORCH_CHECK(blk > 0 && blk <= BLOCK_THREADS, "blk must be in 1..128");

    const int64_t B = wc.size(0);
    const int64_t R = wc.size(1);
    const int64_t K = wc.size(2);
    if (B == 0 || R == 0) {
        return;
    }

    const dim3 grid(
        static_cast<unsigned int>((R + R_TILE - 1) / R_TILE),
        static_cast<unsigned int>(B));
    const dim3 block(BLOCK_THREADS);
    auto stream = HI2_CURRENT_STREAM();

    gptq_block_v5_kernel<<<grid, block, 0, stream>>>(
        wc.data_ptr<float>(),
        i1,
        blk,
        R,
        K,
        sc.data_ptr<float>(),
        nb.data_ptr<uint8_t>(),
        u.data_ptr<float>(),
        cb2.data_ptr<float>(),
        cb3.data_ptr<float>(),
        cb4.data_ptr<float>(),
        codes.data_ptr<int16_t>(),
        err.data_ptr<float>());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gptq_block_v4", &gptq_block_v4, "HI2 v4 lazy-block GPTQ column sweep (HIP/CUDA)");
    m.def("gptq_block_v5", &gptq_block_v5, "HI2 v5 lazy-block GPTQ column sweep (HIP/CUDA)");
}
