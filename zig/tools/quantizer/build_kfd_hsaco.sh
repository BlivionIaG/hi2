#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hix2 project
#
# Build the V620 (gfx1030) quantizer HSACO pair offline with the same
# clang -> llvm-mc -> ld.lld flow used by the root build.zig:
#
#   clang -x hip --cuda-device-only -O3 --offload-arch=gfx1030 -S ...
#     -> llvm-mc -triple amdgcn-amd-amdhsa -mcpu=gfx1030 -filetype=obj
#     -> ld.lld -shared
#
# Outputs:
#   <OUT_DIR>/fwht128.hsaco
#   <OUT_DIR>/preprocess_rows.hsaco
#   <OUT_DIR>/viterbi_u24_k2p5.hsaco
#   <OUT_DIR>/viterbi_u24_k3.hsaco
#   <OUT_DIR>/viterbi_u24_f1.hsaco
#   <OUT_DIR>/viterbi_u24_generic.hsaco
#
# No ROCm runtime, HIP runtime libraries, or Python are required. The
# quantizer kernels include no HIP runtime headers; a minimal device prelude
# supplies the HIP builtins, and clang runs with -nogpuinc -nogpulib. The
# Viterbi kernels include the shared HIX2-KIR header hix2_viterbi_u24.h; the
# preprocess kernel includes hix2_quant_compute.h. Tool
# paths can be overridden with CLANG, LLVM_MC, LD_LLD, or LLVM_BIN; otherwise
# the script looks in ROCm's llvm/bin, Homebrew LLVM, and PATH.
#
# Usage:
#   tools/quantizer/build_kfd_hsaco.sh [OUT_DIR]
#   ./zig-out/bin/hi2-zig quantize-model ... --kfd-hsaco <OUT_DIR>
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
OUT_DIR="${1:-${REPO_ROOT}/zig-out/hsaco}"
GFX_ARCH="gfx1030"

pick_tool() {
    local name="$1"
    local override_var="$2"
    local override="${!override_var:-}"
    if [[ -n "${override}" ]]; then
        if [[ -x "${override}" || -n "$(command -v "${override}" 2>/dev/null || true)" ]]; then
            printf '%s\n' "${override}"
            return 0
        fi
        echo "error: ${override_var}=${override} is not executable" >&2
        return 1
    fi
    if [[ -n "${LLVM_BIN:-}" && -x "${LLVM_BIN}/${name}" ]]; then
        printf '%s\n' "${LLVM_BIN}/${name}"
        return 0
    fi
    local candidate
    for candidate in \
        "/opt/rocm/llvm/bin/${name}" \
        "/opt/rocm/core-7.14/llvm/bin/${name}" \
        "/opt/rocm-7.2.4/llvm/bin/${name}" \
        "/opt/rocm-7.2.3/llvm/bin/${name}" \
        "/opt/rocm-7.2.2/llvm/bin/${name}" \
        "/opt/rocm-7.2.1/llvm/bin/${name}" \
        "/opt/homebrew/opt/llvm/bin/${name}"; do
        if [[ -x "${candidate}" ]]; then
            printf '%s\n' "${candidate}"
            return 0
        fi
    done
    if command -v "${name}" >/dev/null 2>&1; then
        command -v "${name}"
        return 0
    fi
    echo "error: ${name} not found; set ${override_var} or LLVM_BIN" >&2
    return 1
}

CLANG_BIN="$(pick_tool clang CLANG)"
LLVM_MC_BIN="$(pick_tool llvm-mc LLVM_MC)"
LD_LLD_BIN="$(pick_tool ld.lld LD_LLD)"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/hix2-kfd-hsaco.XXXXXX")"
cleanup() {
    rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

# kernels/hip/quant/*.hip use only HIP device syntax, clang builtins, and the
# HIX2-KIR headers (hix2_abi.h / hix2_arch_spec.h / hix2_viterbi_u24.h) with no
# HIP runtime headers. Supply the minimal builtins so the offline compile needs
# only clang/llvm-mc/ld.lld.
cat > "${TMP_DIR}/hip_prelude.hpp" <<'EOF'
#pragma once
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __shared__ __attribute__((shared))
#define __forceinline__ __attribute__((always_inline)) inline
#define __launch_bounds__(x, ...) __attribute__((amdgpu_flat_work_group_size(1, x)))
struct __hip_dim3 {
    unsigned int x, y, z;
};
static __device__ __attribute__((always_inline)) __hip_dim3 __hip_thread_idx(void) {
    return {
        __builtin_amdgcn_workitem_id_x(),
        __builtin_amdgcn_workitem_id_y(),
        __builtin_amdgcn_workitem_id_z(),
    };
}
static __device__ __attribute__((always_inline)) __hip_dim3 __hip_block_idx(void) {
    return {
        __builtin_amdgcn_workgroup_id_x(),
        __builtin_amdgcn_workgroup_id_y(),
        __builtin_amdgcn_workgroup_id_z(),
    };
}
#define threadIdx (__hip_thread_idx())
#define blockIdx (__hip_block_idx())
#define __syncthreads() asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory")
EOF

mkdir -p "${OUT_DIR}"

compile_kernel() {
    local stem="$1"
    local src="${REPO_ROOT}/kernels/hip/quant/${stem}.hip"
    local asm_out="${TMP_DIR}/${stem}.s"
    local obj_out="${TMP_DIR}/${stem}.o"
    local hsaco_out="${OUT_DIR}/${stem}.hsaco"

    "${CLANG_BIN}" \
        -x hip \
        --cuda-device-only \
        -O3 \
        "--offload-arch=${GFX_ARCH}" \
        -S \
        -nogpuinc \
        -nogpulib \
        -include "${TMP_DIR}/hip_prelude.hpp" \
        -I "${REPO_ROOT}/abi" \
        -I "${REPO_ROOT}/kernels/hip/common" \
        -I "${REPO_ROOT}/kernels/hip/quant" \
        "${src}" \
        -o "${asm_out}"

    "${LLVM_MC_BIN}" \
        -triple amdgcn-amd-amdhsa \
        "-mcpu=${GFX_ARCH}" \
        -filetype=obj \
        "${asm_out}" \
        -o "${obj_out}"

    "${LD_LLD_BIN}" -shared "${obj_out}" -o "${hsaco_out}"
    printf 'built %s\n' "${hsaco_out}"
}

compile_kernel fwht128
compile_kernel preprocess_rows
compile_kernel viterbi_u24_k2p5
compile_kernel viterbi_u24_k3
compile_kernel viterbi_u24_f1
compile_kernel viterbi_u24_generic
compile_kernel hi4_calib_accel

printf 'quantizer HSACO dir: %s\n' "${OUT_DIR}"
