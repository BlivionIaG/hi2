#pragma once
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#if defined(__HIPCC__) && ( \
    defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1033__) || defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__))
#define HIX2_RDNA2 1
#define HIX2_RDNA 1
#elif defined(__HIPCC__) && ( \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__))
#define HIX2_RDNA3 1
#define HIX2_RDNA 1
#elif defined(__HIP_DEVICE_COMPILE__)
#error "hix2 kernels require RDNA2 (gfx1030..gfx1036) or RDNA3 (gfx1100..gfx1103)"
#endif

#if defined(HIX2_RDNA)
#define G_PTR(T) T __attribute__((address_space(1))) *
#define G_CPTR(T) const T __attribute__((address_space(1))) *
#else
#define G_PTR(T) T*
#define G_CPTR(T) const T*
#endif

__device__ __forceinline__ int sdot4_i8(int32_t a, int32_t b, int32_t c) {
#if defined(HIX2_RDNA2)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#elif defined(HIX2_RDNA3)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif defined(__HIP_DEVICE_COMPILE__)
#error "sdot4_i8 requires RDNA2 or RDNA3"
#else
    return c;
#endif
}

__device__ __forceinline__ uint64_t gpu_wall_clock64() {
#if defined(HIX2_RDNA2)
    uint64_t clk;
    asm volatile("s_memrealtime %0\n\ts_waitcnt lgkmcnt(0)" : "=s"(clk));
    return clk;
#elif defined(HIX2_RDNA3)
    return static_cast<uint64_t>(wall_clock64());
#elif defined(__HIP_DEVICE_COMPILE__)
#error "gpu_wall_clock64 requires RDNA2 or RDNA3"
#else
    return 0ull;
#endif
}

__device__ __forceinline__ float hw_exp2_f32(float x) {
#if defined(HIX2_RDNA2)
    float r;
    asm("v_exp_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
#elif defined(HIX2_RDNA3)
    float r;
    // GFX11 VALUTransUseHazard: inline-asm TRANS (v_exp_f32) is opaque to LLVM's
    // hazard recognizer; drain VA_VDST before any VALU consumer reads r.
    // Note: __builtin_amdgcn_exp2f causes gfx1100 hix2_decode_megakernel divergence under ROCm 7.14 clang.
    asm("v_exp_f32 %0, %1\n\ts_waitcnt_depctr depctr_va_vdst(0)" : "=v"(r) : "v"(x));
    return r;
#elif defined(__HIP_DEVICE_COMPILE__)
#error "hw_exp2_f32 requires RDNA2 or RDNA3"
#else
    return exp2f(x);
#endif
}
