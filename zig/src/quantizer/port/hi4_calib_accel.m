// HIX2 HI4 calibration Metal host bridge (Objective-C, C ABI for Zig).
//
// Compiles the embedded MSL strings passed by hi4_calib_accel.zig:
//   - kernels/metal/quant/hi4_calib_accel.metal  (rotation/search/update)
//   - kernels/metal/quant/hessian_gemm.metal     (FP32 GEMM + Metal 4 NAX)
// and exposes coarse-grained primitives used by the Zig accelerator:
//   rotate Hessian (f64), rotate weights (f32), f32 GEMM, persistent GPTQ work.
//
// No Python. No f64 Metal arithmetic: Hessian f64 values are split into f32
// hi/lo pairs on the host and combined back on the host.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>

#include <mach-o/dyld.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum {
    HI4_GEMM_FLAG_ACCUMULATE = 1u << 0,
    HI4_GEMM_FLAG_TRANSPOSE_LEFT = 1u << 1,
    HI4_GEMM_FLAG_TRANSPOSE_RIGHT = 1u << 2,
    HI4_GEMM_NAX_TILE_M = 64,
    HI4_GEMM_NAX_TILE_N = 32,
    HI4_GEMM_NAX_TILE_K = 16,
    HI4_GEMM_NAX_SIMDGROUPS = 4,
    HI4_GEMM_NAX_SIMD_WIDTH = 32,
    HI4_GEMM_NAX_THREADS = HI4_GEMM_NAX_SIMDGROUPS * HI4_GEMM_NAX_SIMD_WIDTH,
    HI4_GEMM_FALLBACK_TILE_M = 16,
    HI4_GEMM_FALLBACK_TILE_N = 16,
    HI4_GEMM_FALLBACK_TILE_K = 16,
    HI4_GEMM_FALLBACK_THREADS = 256,
};

typedef struct Hi4GemmArgs {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t flags;
} Hi4GemmArgs;

typedef struct Hi4BatchedSeg {
    uint64_t a_elem_off;
    uint64_t w_elem_off;
    uint64_t c_elem_off;
    uint32_t m;
    uint32_t _pad;
} Hi4BatchedSeg;

typedef struct Hi4RotArgsC {
    uint32_t rows;
    uint32_t cols;
    uint32_t seed;
    uint32_t col_off;
} Hi4RotArgsC;

typedef struct Hi4TransposeArgsC {
    uint32_t rows;
    uint32_t cols;
} Hi4TransposeArgsC;

typedef struct Hi4GroupSearchArgsC {
    uint32_t rows;
    uint32_t cols;
    uint32_t group;
    uint32_t ng;
    uint32_t g0;
    uint32_t group_index;
    int32_t qmin;
    int32_t qmax;
    float clips[3];
    uint32_t nclips;
    uint32_t qad;
    uint32_t has_h;
} Hi4GroupSearchArgsC;

typedef struct Hi4UpdateArgsC {
    uint32_t rows;
    uint32_t cols;
    uint32_t k;
    uint32_t group;
    uint32_t g0;
    uint32_t start_col;
    uint32_t width;
} Hi4UpdateArgsC;

_Static_assert(sizeof(Hi4GemmArgs) == 16, "Hi4GemmArgs ABI mismatch");
_Static_assert(sizeof(Hi4RotArgsC) == 16, "Hi4RotArgs ABI mismatch");
_Static_assert(sizeof(Hi4TransposeArgsC) == 8, "Hi4TransposeArgs ABI mismatch");
_Static_assert(sizeof(Hi4GroupSearchArgsC) == 56, "Hi4GroupSearchArgs ABI mismatch");
_Static_assert(sizeof(Hi4UpdateArgsC) == 28, "Hi4UpdateArgs ABI mismatch");

static void hi4_set_error(char *buf, size_t cap, const char *msg) {
    if (buf == NULL || cap == 0) return;
    if (msg == NULL) msg = "unknown Metal error";
    size_t n = strlen(msg);
    if (n >= cap) n = cap - 1;
    memcpy(buf, msg, n);
    buf[n] = '\0';
}

static void hi4_set_nserror(char *buf, size_t cap, NSString *msg) {
    if (buf == NULL || cap == 0) return;
    const char *text = msg != nil ? [msg UTF8String] : NULL;
    hi4_set_error(buf, cap, text != NULL ? text : "unknown Metal error");
}

static id<MTLBuffer> hi4_make_shared(id<MTLDevice> device, size_t bytes,
                                     const void *src, char *err, size_t cap) {
    if (bytes == 0) {
        hi4_set_error(err, cap, "zero-size Metal buffer");
        return nil;
    }
    id<MTLBuffer> buf = [device newBufferWithLength:bytes
                                            options:MTLResourceStorageModeShared];
    if (buf == nil) {
        hi4_set_error(err, cap, "failed to allocate Metal shared buffer");
        return nil;
    }
    void *dst = [buf contents];
    if (dst == NULL) {
        hi4_set_error(err, cap, "Metal shared buffer has no host pointer");
        return nil;
    }
    if (src != NULL) memcpy(dst, src, bytes);
    else memset(dst, 0, bytes);
    return buf;
}

static id<MTLBuffer> hi4_ensure_shared(id<MTLDevice> device,
                                       id<MTLBuffer> __strong *slot,
                                       size_t *cap,
                                       size_t bytes,
                                       const void *src,
                                       char *err,
                                       size_t err_cap) {
    if (bytes == 0) {
        hi4_set_error(err, err_cap, "zero-size Metal buffer");
        return nil;
    }
    if (*slot == nil || *cap < bytes) {
        id<MTLBuffer> buf = [device newBufferWithLength:bytes
                                                options:MTLResourceStorageModeShared];
        if (buf == nil) {
            hi4_set_error(err, err_cap, "failed to allocate Metal shared buffer");
            return nil;
        }
        *slot = buf;
        *cap = bytes;
    }
    if (src != NULL) {
        void *dst = [*slot contents];
        if (dst == NULL) {
            hi4_set_error(err, err_cap, "Metal shared buffer has no host pointer");
            return nil;
        }
        memcpy(dst, src, bytes);
    }
    return *slot;
}

static int hi4_wait_command(id<MTLCommandBuffer> cmd, char *err, size_t cap) {
    if (cmd == nil) {
        hi4_set_error(err, cap, "failed to create Metal command buffer");
        return 7;
    }
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) {
        NSError *e = cmd.error;
        hi4_set_nserror(err, cap, e != nil ? e.localizedDescription : @"Metal command failed");
        return 7;
    }
    return 0;
}

@interface Hi4MetalCtx : NSObject {
@public
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> rotate_rows;
    id<MTLComputePipelineState> rotate_weights;
    id<MTLComputePipelineState> transpose_dd;
    id<MTLComputePipelineState> group_search;
    id<MTLComputePipelineState> gptq_update;
    id<MTLComputePipelineState> gemm_fallback;
    id<MTLComputePipelineState> gemm_nax;
    BOOL gemm_nax_available;
    char nax_reason[256];
    id<MTLBuffer> gemm_buf_a;
    size_t gemm_cap_a;
    id<MTLBuffer> gemm_buf_b;
    size_t gemm_cap_b;
    id<MTLBuffer> gemm_buf_c;
    size_t gemm_cap_c;
    id<MTLBuffer> gemm_buf_args;
    size_t gemm_cap_args;
}
@end

@implementation Hi4MetalCtx
@end

@interface Hi4GptqCtx : NSObject {
@public
    Hi4MetalCtx *parent;
    id<MTLBuffer> work;
    id<MTLBuffer> hgg;
    id<MTLBuffer> q_buf;
    id<MTLBuffer> e_buf;
    id<MTLBuffer> scale_buf;
    id<MTLBuffer> p_buf;
    uint32_t rows;
    uint32_t cols;
    uint32_t group;
    uint32_t ng;
}
@end

@implementation Hi4GptqCtx
@end

static id<MTLComputePipelineState> hi4_make_pipeline(id<MTLDevice> device,
                                                     id<MTLLibrary> lib,
                                                     NSString *name,
                                                     char *err, size_t cap) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        NSString *msg = [NSString stringWithFormat:@"kernel %@ not found", name];
        hi4_set_nserror(err, cap, msg);
        return nil;
    }
    NSError *error = nil;
    id<MTLComputePipelineState> p =
        [device newComputePipelineStateWithFunction:fn error:&error];
    if (p == nil) {
        hi4_set_nserror(err, cap,
            error != nil ? error.localizedDescription : @"pipeline creation failed");
        return nil;
    }
    return p;
}

static bool hi4_find_msl_dir(const char *requested, char *out, size_t out_cap) {
    char exe_path[4096];
    char exe_dir[4096];
    uint32_t exe_size = (uint32_t)sizeof(exe_path);
    exe_dir[0] = '\0';
    if (_NSGetExecutablePath(exe_path, &exe_size) == 0) {
        char resolved[4096];
        if (realpath(exe_path, resolved) != NULL) {
            snprintf(exe_dir, sizeof(exe_dir), "%s", resolved);
        } else {
            snprintf(exe_dir, sizeof(exe_dir), "%s", exe_path);
        }
        char *slash = strrchr(exe_dir, '/');
        if (slash != NULL) *slash = '\0';
    }
    const char *env_dir = getenv("HI2_HI4_METAL_DIR");
    const char *candidates[16];
    char joined[16][4352];
    size_t count = 0;
    if (requested != NULL && requested[0] != '\0') candidates[count++] = requested;
    if (env_dir != NULL && env_dir[0] != '\0') candidates[count++] = env_dir;
    candidates[count++] = "kernels/metal/quant";
    candidates[count++] = "../kernels/metal/quant";
    candidates[count++] = "../../kernels/metal/quant";
    candidates[count++] = "hi2-zig-migration/zig/kernels/metal/quant";
    const char *rel[] = {
        "../../../../kernels/metal/quant",
        "../../../kernels/metal/quant",
        "../../kernels/metal/quant",
        "../../../../../kernels/metal/quant",
    };
    if (exe_dir[0] != '\0') {
        for (size_t i = 0; i < sizeof(rel) / sizeof(rel[0]); i++) {
            snprintf(joined[count], sizeof(joined[0]), "%s/%s", exe_dir, rel[i]);
            candidates[count] = joined[count];
            count++;
        }
    }
    for (size_t i = 0; i < count; i++) {
        char p1[4352];
        char p2[4352];
        snprintf(p1, sizeof(p1), "%s/hi4_calib_accel.metal", candidates[i]);
        snprintf(p2, sizeof(p2), "%s/hessian_gemm.metal", candidates[i]);
        if (access(p1, R_OK) == 0 && access(p2, R_OK) == 0) {
            snprintf(out, out_cap, "%s", candidates[i]);
            return true;
        }
    }
    return false;
}

int hi4_accel_metal_create(const char *msl_dir,
                           void **out_handle,
                           char *err,
                           size_t err_cap) {
    if (err != NULL && err_cap > 0) err[0] = '\0';
    if (out_handle == NULL) {
        hi4_set_error(err, err_cap, "invalid create arguments");
        return 1;
    }
    *out_handle = NULL;
    @autoreleasepool {
        char dir[4096];
        if (!hi4_find_msl_dir(msl_dir, dir, sizeof(dir))) {
            hi4_set_error(err, err_cap, "Metal MSL directory not found (set HI2_HI4_METAL_DIR)");
            return 3;
        }
        char calib_path[4352];
        char gemm_path[4352];
        snprintf(calib_path, sizeof(calib_path), "%s/hi4_calib_accel.metal", dir);
        snprintf(gemm_path, sizeof(gemm_path), "%s/hessian_gemm.metal", dir);
        NSError *error = nil;
        NSString *calib_src = [NSString stringWithContentsOfFile:
            [NSString stringWithUTF8String:calib_path]
            encoding:NSUTF8StringEncoding error:&error];
        if (calib_src == nil) {
            hi4_set_nserror(err, err_cap,
                error != nil ? error.localizedDescription : @"failed to read calibration MSL");
            return 3;
        }
        error = nil;
        NSString *gemm_src = [NSString stringWithContentsOfFile:
            [NSString stringWithUTF8String:gemm_path]
            encoding:NSUTF8StringEncoding error:&error];
        if (gemm_src == nil) {
            hi4_set_nserror(err, err_cap,
                error != nil ? error.localizedDescription : @"failed to read GEMM MSL");
            return 3;
        }
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            hi4_set_error(err, err_cap, "no Metal device");
            return 2;
        }
        MTLCompileOptions *compile_opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            compile_opts.mathMode = MTLMathModeSafe;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            compile_opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
        error = nil;
        id<MTLLibrary> calib_lib = [device newLibraryWithSource:calib_src options:compile_opts error:&error];
        if (calib_lib == nil) {
            hi4_set_nserror(err, err_cap,
                error != nil ? error.localizedDescription : @"failed to compile calibration MSL");
            return 3;
        }
        error = nil;
        id<MTLLibrary> gemm_lib = [device newLibraryWithSource:gemm_src options:compile_opts error:&error];
        if (gemm_lib == nil) {
            hi4_set_nserror(err, err_cap,
                error != nil ? error.localizedDescription : @"failed to compile GEMM MSL");
            return 3;
        }

        Hi4MetalCtx *ctx = [[Hi4MetalCtx alloc] init];
        ctx->device = device;
        ctx->queue = [device newCommandQueue];
        if (ctx->queue == nil) {
            hi4_set_error(err, err_cap, "failed to create Metal command queue");
            return 2;
        }
        ctx->rotate_rows = hi4_make_pipeline(device, calib_lib, @"kir_hi4_rotate_rows_dd", err, err_cap);
        if (ctx->rotate_rows == nil) return 4;
        ctx->rotate_weights = hi4_make_pipeline(device, calib_lib, @"kir_hi4_rotate_weights_dd", err, err_cap);
        if (ctx->rotate_weights == nil) return 4;
        ctx->transpose_dd = hi4_make_pipeline(device, calib_lib, @"kir_hi4_transpose_dd", err, err_cap);
        if (ctx->transpose_dd == nil) return 4;
        ctx->group_search = hi4_make_pipeline(device, calib_lib, @"kir_hi4_group_search", err, err_cap);
        if (ctx->group_search == nil) return 4;
        ctx->gptq_update = hi4_make_pipeline(device, calib_lib, @"kir_hi4_gptq_update", err, err_cap);
        if (ctx->gptq_update == nil) return 4;

        ctx->gemm_fallback = hi4_make_pipeline(device, gemm_lib, @"kir_metal_hessian_gemm_fallback", err, err_cap);
        if (ctx->gemm_fallback == nil) return 4;

        ctx->gemm_nax_available = NO;
        ctx->nax_reason[0] = '\0';
        bool has_metal4 = false;
        if (@available(macOS 26.0, *)) {
            has_metal4 = [device supportsFamily:MTLGPUFamilyMetal4];
        }
        if (!has_metal4) {
            snprintf(ctx->nax_reason, sizeof(ctx->nax_reason), "Metal 4 GPU family unavailable");
        } else if (device.maxThreadsPerThreadgroup.width < HI4_GEMM_NAX_THREADS) {
            snprintf(ctx->nax_reason, sizeof(ctx->nax_reason), "device threadgroup limit below 128");
        } else {
            id<MTLFunction> fn = [gemm_lib newFunctionWithName:@"kir_metal_hessian_gemm_nax"];
            if (fn == nil) {
                snprintf(ctx->nax_reason, sizeof(ctx->nax_reason), "NAX kernel not compiled");
            } else {
                error = nil;
                id<MTLComputePipelineState> p =
                    [device newComputePipelineStateWithFunction:fn error:&error];
                if (p == nil) {
                    NSString *msg = [NSString stringWithFormat:@"NAX pipeline failed: %@",
                        error != nil ? error.localizedDescription : @"unknown"];
                    snprintf(ctx->nax_reason, sizeof(ctx->nax_reason), "%s", [msg UTF8String]);
                } else if (p.threadExecutionWidth != HI4_GEMM_NAX_SIMD_WIDTH) {
                    snprintf(ctx->nax_reason, sizeof(ctx->nax_reason), "NAX SIMD width != 32");
                } else if (p.maxTotalThreadsPerThreadgroup < HI4_GEMM_NAX_THREADS) {
                    snprintf(ctx->nax_reason, sizeof(ctx->nax_reason), "NAX max threads < 128");
                } else {
                    ctx->gemm_nax = p;
                    ctx->gemm_nax_available = YES;
                }
            }
        }
        *out_handle = (__bridge_retained void *)ctx;
    }
    return 0;
}

void hi4_accel_metal_destroy(void *handle) {
    if (handle == NULL) return;
    @autoreleasepool {
        Hi4MetalCtx *ctx = (__bridge_transfer Hi4MetalCtx *)handle;
        (void)ctx;
    }
}

int hi4_accel_metal_info(void *handle, int32_t *nax_available, char *detail, size_t detail_cap) {
    if (detail != NULL && detail_cap > 0) detail[0] = '\0';
    if (handle == NULL || nax_available == NULL) {
        hi4_set_error(detail, detail_cap, "invalid info arguments");
        return 1;
    }
    @autoreleasepool {
        Hi4MetalCtx *ctx = (__bridge Hi4MetalCtx *)handle;
        *nax_available = ctx->gemm_nax_available ? 1 : 0;
        hi4_set_error(detail, detail_cap, ctx->gemm_nax_available ? "Metal 4 NAX active" : ctx->nax_reason);
    }
    return 0;
}

static int hi4_dispatch_one(Hi4MetalCtx *ctx,
                            id<MTLComputePipelineState> pipeline,
                            id<MTLBuffer> b0, id<MTLBuffer> b1, id<MTLBuffer> b2,
                            id<MTLBuffer> b3, id<MTLBuffer> b4,
                            MTLSize grid, MTLSize threads, char *err, size_t cap) {
    id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
    if (cmd == nil) {
        hi4_set_error(err, cap, "failed to create command buffer");
        return 7;
    }
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (enc == nil) {
        hi4_set_error(err, cap, "failed to create compute encoder");
        return 7;
    }
    [enc setComputePipelineState:pipeline];
    if (b0 != nil) [enc setBuffer:b0 offset:0 atIndex:0];
    if (b1 != nil) [enc setBuffer:b1 offset:0 atIndex:1];
    if (b2 != nil) [enc setBuffer:b2 offset:0 atIndex:2];
    if (b3 != nil) [enc setBuffer:b3 offset:0 atIndex:3];
    if (b4 != nil) [enc setBuffer:b4 offset:0 atIndex:4];
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:threads];
    [enc endEncoding];
    return hi4_wait_command(cmd, err, cap);
}

int hi4_accel_metal_rotate_hessian(void *handle,
                                   const double *in,
                                   uint32_t cols,
                                   uint32_t seed,
                                   uint32_t col_off,
                                   double *out,
                                   char *err,
                                   size_t err_cap) {
    if (err != NULL && err_cap > 0) err[0] = '\0';
    if (handle == NULL || in == NULL || out == NULL || cols == 0 || (cols % 128u) != 0u) {
        hi4_set_error(err, err_cap, "invalid Hessian rotation arguments");
        return 1;
    }
    @autoreleasepool {
        Hi4MetalCtx *ctx = (__bridge Hi4MetalCtx *)handle;
        const uint64_t elems64 = (uint64_t)cols * (uint64_t)cols;
        if (elems64 > (uint64_t)(SIZE_MAX / sizeof(float))) {
            hi4_set_error(err, err_cap, "Hessian rotation size overflow");
            return 1;
        }
        const size_t elems = (size_t)elems64;
        const size_t bytes = elems * sizeof(float);
        id<MTLBuffer> a_hi = hi4_make_shared(ctx->device, bytes, NULL, err, err_cap);
        if (a_hi == nil) return 6;
        id<MTLBuffer> a_lo = hi4_make_shared(ctx->device, bytes, NULL, err, err_cap);
        if (a_lo == nil) return 6;
        id<MTLBuffer> b_hi = hi4_make_shared(ctx->device, bytes, NULL, err, err_cap);
        if (b_hi == nil) return 6;
        id<MTLBuffer> b_lo = hi4_make_shared(ctx->device, bytes, NULL, err, err_cap);
        if (b_lo == nil) return 6;

        float *ahi = (float *)[a_hi contents];
        float *alo = (float *)[a_lo contents];
        for (size_t i = 0; i < elems; i++) {
            double v = in[i];
            float hi = (float)v;
            float lo = (float)(v - (double)hi);
            ahi[i] = hi;
            alo[i] = lo;
        }

        Hi4RotArgsC rot = { .rows = cols, .cols = cols, .seed = seed, .col_off = col_off };
        id<MTLBuffer> rot_args = hi4_make_shared(ctx->device, sizeof(rot), &rot, err, err_cap);
        if (rot_args == nil) return 6;
        Hi4TransposeArgsC trans = { .rows = cols, .cols = cols };
        id<MTLBuffer> trans_args = hi4_make_shared(ctx->device, sizeof(trans), &trans, err, err_cap);
        if (trans_args == nil) return 6;

        const MTLSize rot_grid = MTLSizeMake((cols / 128u) * cols, 1, 1);
        const MTLSize rot_threads = MTLSizeMake(128, 1, 1);
        const uint32_t tiles = (cols + 15u) / 16u;
        const MTLSize trans_grid = MTLSizeMake(tiles * tiles, 1, 1);
        const MTLSize trans_threads = MTLSizeMake(256, 1, 1);

        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        if (cmd == nil) {
            hi4_set_error(err, err_cap, "failed to create command buffer");
            return 7;
        }
        // 1) row rotate a -> b
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:ctx->rotate_rows];
            [enc setBuffer:a_hi offset:0 atIndex:0];
            [enc setBuffer:a_lo offset:0 atIndex:1];
            [enc setBuffer:b_hi offset:0 atIndex:2];
            [enc setBuffer:b_lo offset:0 atIndex:3];
            [enc setBuffer:rot_args offset:0 atIndex:4];
            [enc dispatchThreadgroups:rot_grid threadsPerThreadgroup:rot_threads];
            [enc endEncoding];
        }
        // 2) transpose b -> a
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:ctx->transpose_dd];
            [enc setBuffer:b_hi offset:0 atIndex:0];
            [enc setBuffer:b_lo offset:0 atIndex:1];
            [enc setBuffer:a_hi offset:0 atIndex:2];
            [enc setBuffer:a_lo offset:0 atIndex:3];
            [enc setBuffer:trans_args offset:0 atIndex:4];
            [enc dispatchThreadgroups:trans_grid threadsPerThreadgroup:trans_threads];
            [enc endEncoding];
        }
        // 3) row rotate a -> b
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:ctx->rotate_rows];
            [enc setBuffer:a_hi offset:0 atIndex:0];
            [enc setBuffer:a_lo offset:0 atIndex:1];
            [enc setBuffer:b_hi offset:0 atIndex:2];
            [enc setBuffer:b_lo offset:0 atIndex:3];
            [enc setBuffer:rot_args offset:0 atIndex:4];
            [enc dispatchThreadgroups:rot_grid threadsPerThreadgroup:rot_threads];
            [enc endEncoding];
        }
        // 4) transpose b -> a (result symmetrized below)
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:ctx->transpose_dd];
            [enc setBuffer:b_hi offset:0 atIndex:0];
            [enc setBuffer:b_lo offset:0 atIndex:1];
            [enc setBuffer:a_hi offset:0 atIndex:2];
            [enc setBuffer:a_lo offset:0 atIndex:3];
            [enc setBuffer:trans_args offset:0 atIndex:4];
            [enc dispatchThreadgroups:trans_grid threadsPerThreadgroup:trans_threads];
            [enc endEncoding];
        }
        int rc = hi4_wait_command(cmd, err, err_cap);
        if (rc != 0) return rc;

        float *rhi = (float *)[a_hi contents];
        float *rlo = (float *)[a_lo contents];
        for (size_t i = 0; i < elems; i++) {
            out[i] = (double)rhi[i] + (double)rlo[i];
        }
        for (uint32_t i = 0; i < cols; i++) {
            for (uint32_t j = i + 1u; j < cols; j++) {
                size_t ij = (size_t)i * cols + j;
                size_t ji = (size_t)j * cols + i;
                double avg = 0.5 * (out[ij] + out[ji]);
                out[ij] = avg;
                out[ji] = avg;
            }
        }
    }
    return 0;
}

int hi4_accel_metal_rotate_weights(void *handle,
                                   const float *src,
                                   const float *row_scale,
                                   float *dst,
                                   uint32_t rows,
                                   uint32_t cols,
                                   uint32_t seed,
                                   uint32_t col_off,
                                   char *err,
                                   size_t err_cap) {
    if (err != NULL && err_cap > 0) err[0] = '\0';
    if (handle == NULL || src == NULL || dst == NULL || row_scale == NULL ||
        rows == 0 || cols == 0 || (cols % 128u) != 0u) {
        hi4_set_error(err, err_cap, "invalid weight rotation arguments");
        return 1;
    }
    @autoreleasepool {
        Hi4MetalCtx *ctx = (__bridge Hi4MetalCtx *)handle;
        const uint64_t elems64 = (uint64_t)rows * (uint64_t)cols;
        if (elems64 > (uint64_t)(SIZE_MAX / sizeof(float))) {
            hi4_set_error(err, err_cap, "weight rotation size overflow");
            return 1;
        }
        id<MTLBuffer> b_src = hi4_make_shared(ctx->device, (size_t)elems64 * sizeof(float),
                                              src, err, err_cap);
        if (b_src == nil) return 6;
        id<MTLBuffer> b_dst = hi4_make_shared(ctx->device, (size_t)elems64 * sizeof(float),
                                              NULL, err, err_cap);
        if (b_dst == nil) return 6;
        id<MTLBuffer> b_scale = hi4_make_shared(ctx->device, (size_t)rows * sizeof(float),
                                                row_scale, err, err_cap);
        if (b_scale == nil) return 6;
        Hi4RotArgsC rot = { .rows = rows, .cols = cols, .seed = seed, .col_off = col_off };
        id<MTLBuffer> b_args = hi4_make_shared(ctx->device, sizeof(rot), &rot, err, err_cap);
        if (b_args == nil) return 6;

        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        if (cmd == nil) return 7;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ctx->rotate_weights];
        [enc setBuffer:b_src offset:0 atIndex:0];
        [enc setBuffer:b_scale offset:0 atIndex:1];
        [enc setBuffer:b_dst offset:0 atIndex:2];
        [enc setBuffer:b_args offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((cols / 128u) * rows, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        int rc = hi4_wait_command(cmd, err, err_cap);
        if (rc != 0) return rc;
        memcpy(dst, [b_dst contents], (size_t)elems64 * sizeof(float));
    }
    return 0;
}

int hi4_accel_metal_gemm_f32(void *handle,
                             const float *a,
                             const float *b,
                             float *c,
                             uint32_t m,
                             uint32_t n,
                             uint32_t k,
                             uint32_t flags,
                             char *err,
                             size_t err_cap) {
    if (err != NULL && err_cap > 0) err[0] = '\0';
    if (handle == NULL || a == NULL || b == NULL || c == NULL || m == 0 || n == 0 || k == 0) {
        hi4_set_error(err, err_cap, "invalid GEMM arguments");
        return 1;
    }
    if ((flags & ~(uint32_t)(HI4_GEMM_FLAG_ACCUMULATE | HI4_GEMM_FLAG_TRANSPOSE_LEFT | HI4_GEMM_FLAG_TRANSPOSE_RIGHT)) != 0u) {
        hi4_set_error(err, err_cap, "unsupported GEMM flags");
        return 1;
    }
    @autoreleasepool {
        Hi4MetalCtx *ctx = (__bridge Hi4MetalCtx *)handle;
        const uint64_t ea = (uint64_t)m * k;
        const uint64_t eb = (uint64_t)k * n;
        const uint64_t ec = (uint64_t)m * n;
        const uint64_t max_elems = (uint64_t)(SIZE_MAX / sizeof(float));
        if (ea > max_elems || eb > max_elems || ec > max_elems) {
            hi4_set_error(err, err_cap, "GEMM size overflow");
            return 1;
        }
        @synchronized(ctx) {
            const bool accumulate = (flags & HI4_GEMM_FLAG_ACCUMULATE) != 0u;
            id<MTLBuffer> ba = hi4_ensure_shared(ctx->device, &ctx->gemm_buf_a, &ctx->gemm_cap_a,
                                                 (size_t)ea * sizeof(float), a, err, err_cap);
            if (ba == nil) return 6;
            id<MTLBuffer> bb = hi4_ensure_shared(ctx->device, &ctx->gemm_buf_b, &ctx->gemm_cap_b,
                                                 (size_t)eb * sizeof(float), b, err, err_cap);
            if (bb == nil) return 6;
            id<MTLBuffer> bc = hi4_ensure_shared(ctx->device, &ctx->gemm_buf_c, &ctx->gemm_cap_c,
                                                 (size_t)ec * sizeof(float),
                                                 accumulate ? c : NULL, err, err_cap);
            if (bc == nil) return 6;
            Hi4GemmArgs args = { .m = m, .n = n, .k = k, .flags = flags };
            id<MTLBuffer> bargs = hi4_ensure_shared(ctx->device, &ctx->gemm_buf_args, &ctx->gemm_cap_args,
                                                    sizeof(args), &args, err, err_cap);
            if (bargs == nil) return 6;

            id<MTLComputePipelineState> pipeline = ctx->gemm_fallback;
            uint32_t grid_x = 0, grid_y = 0, threads = 0;
            if (ctx->gemm_nax_available) {
                pipeline = ctx->gemm_nax;
                grid_x = (m + HI4_GEMM_NAX_TILE_M - 1) / HI4_GEMM_NAX_TILE_M;
                grid_y = (n + HI4_GEMM_NAX_TILE_N - 1) / HI4_GEMM_NAX_TILE_N;
                threads = HI4_GEMM_NAX_THREADS;
            } else {
                pipeline = ctx->gemm_fallback;
                grid_x = (m + HI4_GEMM_FALLBACK_TILE_M - 1) / HI4_GEMM_FALLBACK_TILE_M;
                grid_y = (n + HI4_GEMM_FALLBACK_TILE_N - 1) / HI4_GEMM_FALLBACK_TILE_N;
                threads = HI4_GEMM_FALLBACK_THREADS;
            }
            id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
            if (cmd == nil) return 7;
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pipeline];
            [enc setBuffer:ba offset:0 atIndex:0];
            [enc setBuffer:bb offset:0 atIndex:1];
            [enc setBuffer:bc offset:0 atIndex:2];
            [enc setBuffer:bargs offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(grid_y, grid_x, 1)
                    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            [enc endEncoding];
            int rc = hi4_wait_command(cmd, err, err_cap);
            if (rc != 0) return rc;
            memcpy(c, [bc contents], (size_t)ec * sizeof(float));
        }
    }
    return 0;
}

int hi4_accel_metal_wrap_weight(void *handle,
                                const void *ptr,
                                size_t bytes,
                                void **out_buf,
                                char *err,
                                size_t err_cap) {
    if (err != NULL && err_cap > 0) err[0] = '\0';
    if (handle == NULL || ptr == NULL || bytes == 0 || out_buf == NULL) {
        hi4_set_error(err, err_cap, "invalid wrap_weight arguments");
        return 1;
    }
    *out_buf = NULL;
    const size_t pg = (size_t)getpagesize();
    if (((uintptr_t)ptr % pg) != 0 || (bytes % pg) != 0) {
        hi4_set_error(err, err_cap, "weight pointer/size not page-aligned");
        return 1;
    }
    @autoreleasepool {
        Hi4MetalCtx *ctx = (__bridge Hi4MetalCtx *)handle;
        id<MTLBuffer> buf = [ctx->device newBufferWithBytesNoCopy:(void *)ptr
                                                           length:bytes
                                                          options:MTLResourceStorageModeShared
                                                      deallocator:nil];
        if (buf == nil) {
            hi4_set_error(err, err_cap, "newBufferWithBytesNoCopy failed");
            return 6;
        }
        *out_buf = (__bridge_retained void *)buf;
    }
    return 0;
}

void hi4_accel_metal_free_weight(void *buf) {
    if (buf == NULL) return;
    @autoreleasepool {
        id<MTLBuffer> b = (__bridge_transfer id<MTLBuffer>)buf;
        (void)b;
    }
}

int hi4_accel_metal_batched_gemm_f32(void *handle,
                                     const float *a,
                                     size_t a_elems,
                                     const float *w_ptr,
                                     void *w_buf_opt,
                                     size_t w_elems,
                                     float *c,
                                     size_t c_elems,
                                     uint32_t n,
                                     uint32_t k,
                                     uint32_t flags,
                                     const Hi4BatchedSeg *segs,
                                     uint32_t n_segs,
                                     char *err,
                                     size_t err_cap) {
    if (err != NULL && err_cap > 0) err[0] = '\0';
    if (handle == NULL || a == NULL || c == NULL || (w_buf_opt == NULL && w_ptr == NULL) ||
        n == 0 || k == 0 || (n_segs > 0 && segs == NULL)) {
        hi4_set_error(err, err_cap, "invalid batched GEMM arguments");
        return 1;
    }
    if (n_segs == 0) return 0;
    if ((flags & ~(uint32_t)(HI4_GEMM_FLAG_ACCUMULATE | HI4_GEMM_FLAG_TRANSPOSE_LEFT | HI4_GEMM_FLAG_TRANSPOSE_RIGHT)) != 0u) {
        hi4_set_error(err, err_cap, "unsupported GEMM flags");
        return 1;
    }
    const size_t max_elems = (size_t)(SIZE_MAX / sizeof(float));
    if (a_elems == 0 || w_elems == 0 || c_elems == 0 ||
        a_elems > max_elems || w_elems > max_elems || c_elems > max_elems) {
        hi4_set_error(err, err_cap, "batched GEMM size overflow");
        return 1;
    }
    @autoreleasepool {
        Hi4MetalCtx *ctx = (__bridge Hi4MetalCtx *)handle;
        @synchronized(ctx) {
            const bool accumulate = (flags & HI4_GEMM_FLAG_ACCUMULATE) != 0u;
            id<MTLBuffer> ba = hi4_ensure_shared(ctx->device, &ctx->gemm_buf_a, &ctx->gemm_cap_a,
                                                 a_elems * sizeof(float), a, err, err_cap);
            if (ba == nil) return 6;
            id<MTLBuffer> bw = nil;
            if (w_buf_opt != NULL) {
                bw = (__bridge id<MTLBuffer>)w_buf_opt;
            } else {
                bw = hi4_ensure_shared(ctx->device, &ctx->gemm_buf_b, &ctx->gemm_cap_b,
                                       w_elems * sizeof(float), w_ptr, err, err_cap);
                if (bw == nil) return 6;
            }
            id<MTLBuffer> bc = hi4_ensure_shared(ctx->device, &ctx->gemm_buf_c, &ctx->gemm_cap_c,
                                                 c_elems * sizeof(float),
                                                 accumulate ? c : NULL, err, err_cap);
            if (bc == nil) return 6;

            id<MTLComputePipelineState> pipeline = ctx->gemm_nax_available ? ctx->gemm_nax : ctx->gemm_fallback;
            const uint32_t tile_m = ctx->gemm_nax_available ? HI4_GEMM_NAX_TILE_M : HI4_GEMM_FALLBACK_TILE_M;
            const uint32_t tile_n = ctx->gemm_nax_available ? HI4_GEMM_NAX_TILE_N : HI4_GEMM_FALLBACK_TILE_N;
            const uint32_t threads = ctx->gemm_nax_available ? HI4_GEMM_NAX_THREADS : HI4_GEMM_FALLBACK_THREADS;
            const uint32_t grid_y = (n + tile_n - 1u) / tile_n;

            id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
            if (cmd == nil) return 7;
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (enc == nil) return 7;
            [enc setComputePipelineState:pipeline];
            [enc setBuffer:ba offset:0 atIndex:0];
            [enc setBuffer:bw offset:0 atIndex:1];
            [enc setBuffer:bc offset:0 atIndex:2];
            for (uint32_t i = 0; i < n_segs; i++) {
                const uint32_t m = segs[i].m;
                if (m == 0u) continue;
                const uint32_t grid_x = (m + tile_m - 1u) / tile_m;
                Hi4GemmArgs args = { .m = m, .n = n, .k = k, .flags = flags };
                [enc setBufferOffset:(NSUInteger)segs[i].a_elem_off * sizeof(float) atIndex:0];
                [enc setBufferOffset:(NSUInteger)segs[i].w_elem_off * sizeof(float) atIndex:1];
                [enc setBufferOffset:(NSUInteger)segs[i].c_elem_off * sizeof(float) atIndex:2];
                [enc setBytes:&args length:sizeof(args) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(grid_y, grid_x, 1)
                        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            }
            [enc endEncoding];
            int rc = hi4_wait_command(cmd, err, err_cap);
            if (rc != 0) return rc;
            memcpy(c, [bc contents], c_elems * sizeof(float));
        }
    }
    return 0;
}

int hi4_accel_metal_gptq_create(void *handle,
                                uint32_t rows,
                                uint32_t cols,
                                uint32_t group,
                                const float *work,
                                const float *hgg,
                                void **out_ctx,
                                char *err,
                                size_t err_cap) {
    if (err != NULL && err_cap > 0) err[0] = '\0';
    if (handle == NULL || work == NULL || hgg == NULL || out_ctx == NULL ||
        rows == 0 || cols == 0 || (cols % group) != 0u || group == 0 || group > 32u) {
        hi4_set_error(err, err_cap, "invalid GPTQ context arguments");
        return 1;
    }
    *out_ctx = NULL;
    @autoreleasepool {
        Hi4MetalCtx *parent = (__bridge Hi4MetalCtx *)handle;
        const uint64_t work_elems = (uint64_t)rows * cols;
        const uint64_t ng = cols / group;
        const uint64_t hgg_elems = ng * group * group;
        const uint64_t work_bytes = work_elems * sizeof(float);
        const uint64_t hgg_bytes = hgg_elems * sizeof(float);
        if (work_elems > (uint64_t)(SIZE_MAX / sizeof(float)) ||
            hgg_elems > (uint64_t)(SIZE_MAX / sizeof(float))) {
            hi4_set_error(err, err_cap, "GPTQ buffer size overflow");
            return 1;
        }
        Hi4GptqCtx *g = [[Hi4GptqCtx alloc] init];
        g->parent = parent;
        g->rows = rows;
        g->cols = cols;
        g->group = group;
        g->ng = (uint32_t)ng;
        g->work = hi4_make_shared(parent->device, (size_t)work_bytes, work, err, err_cap);
        if (g->work == nil) return 6;
        g->hgg = hi4_make_shared(parent->device, (size_t)hgg_bytes, hgg, err, err_cap);
        if (g->hgg == nil) return 6;
        const uint64_t q_bytes = (uint64_t)rows * group;
        const uint64_t e_bytes = q_bytes * sizeof(float);
        g->q_buf = hi4_make_shared(parent->device, (size_t)q_bytes, NULL, err, err_cap);
        if (g->q_buf == nil) return 6;
        g->e_buf = hi4_make_shared(parent->device, (size_t)e_bytes, NULL, err, err_cap);
        if (g->e_buf == nil) return 6;
        g->scale_buf = hi4_make_shared(parent->device, (size_t)rows * sizeof(float), NULL, err, err_cap);
        if (g->scale_buf == nil) return 6;
        g->p_buf = nil;
        *out_ctx = (__bridge_retained void *)g;
    }
    return 0;
}

void hi4_accel_metal_gptq_destroy(void *ctx) {
    if (ctx == NULL) return;
    @autoreleasepool {
        Hi4GptqCtx *g = (__bridge_transfer Hi4GptqCtx *)ctx;
        (void)g;
    }
}

int hi4_accel_metal_gptq_search(void *ctx,
                                uint32_t group_idx,
                                uint32_t g0,
                                int32_t qmin,
                                int32_t qmax,
                                const float *clips,
                                uint32_t nclips,
                                int32_t qad,
                                int32_t has_h,
                                int8_t *out_q,
                                float *out_scale,
                                char *err,
                                size_t err_cap) {
    if (err != NULL && err_cap > 0) err[0] = '\0';
    if (ctx == NULL || out_q == NULL || out_scale == NULL || clips == NULL || nclips == 0 || nclips > 3) {
        hi4_set_error(err, err_cap, "invalid GPTQ search arguments");
        return 1;
    }
    @autoreleasepool {
        Hi4GptqCtx *g = (__bridge Hi4GptqCtx *)ctx;
        Hi4MetalCtx *parent = g->parent;
        if (group_idx >= g->ng || g0 + g->group > g->cols) {
            hi4_set_error(err, err_cap, "GPTQ group index out of range");
            return 1;
        }
        Hi4GroupSearchArgsC args;
        memset(&args, 0, sizeof(args));
        args.rows = g->rows;
        args.cols = g->cols;
        args.group = g->group;
        args.ng = g->ng;
        args.g0 = g0;
        args.group_index = group_idx;
        args.qmin = qmin;
        args.qmax = qmax;
        for (uint32_t i = 0; i < nclips; i++) args.clips[i] = clips[i];
        args.nclips = nclips;
        args.qad = qad != 0 ? 1u : 0u;
        args.has_h = has_h != 0 ? 1u : 0u;
        id<MTLBuffer> bargs = hi4_make_shared(parent->device, sizeof(args), &args, err, err_cap);
        if (bargs == nil) return 6;
        const MTLSize grid = MTLSizeMake((g->rows + 7u) / 8u, 1, 1);
        const MTLSize threads = MTLSizeMake(256, 1, 1);
        id<MTLCommandBuffer> cmd = [parent->queue commandBuffer];
        if (cmd == nil) return 7;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:parent->group_search];
        [enc setBuffer:g->work offset:0 atIndex:0];
        [enc setBuffer:g->hgg offset:0 atIndex:1];
        [enc setBuffer:g->q_buf offset:0 atIndex:2];
        [enc setBuffer:g->e_buf offset:0 atIndex:3];
        [enc setBuffer:g->scale_buf offset:0 atIndex:4];
        [enc setBuffer:bargs offset:0 atIndex:5];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:threads];
        [enc endEncoding];
        int rc = hi4_wait_command(cmd, err, err_cap);
        if (rc != 0) return rc;
        memcpy(out_q, [g->q_buf contents], (size_t)g->rows * g->group * sizeof(int8_t));
        memcpy(out_scale, [g->scale_buf contents], (size_t)g->rows * sizeof(float));
    }
    return 0;
}

int hi4_accel_metal_gptq_update(void *ctx,
                                uint32_t group_idx,
                                uint32_t start_col,
                                uint32_t width,
                                const float *p_cols,
                                char *err,
                                size_t err_cap) {
    if (err != NULL && err_cap > 0) err[0] = '\0';
    if (ctx == NULL || p_cols == NULL) {
        hi4_set_error(err, err_cap, "invalid GPTQ update arguments");
        return 1;
    }
    @autoreleasepool {
        Hi4GptqCtx *g = (__bridge Hi4GptqCtx *)ctx;
        Hi4MetalCtx *parent = g->parent;
        if (group_idx >= g->ng || width == 0 || start_col + width > g->cols) {
            hi4_set_error(err, err_cap, "GPTQ update range out of bounds");
            return 1;
        }
        const size_t p_bytes = (size_t)width * g->group * sizeof(float);
        id<MTLBuffer> pbuf = [parent->device newBufferWithLength:p_bytes
                                                        options:MTLResourceStorageModeShared];
        if (pbuf == nil) {
            hi4_set_error(err, err_cap, "failed to allocate GPTQ p buffer");
            return 6;
        }
        memcpy([pbuf contents], p_cols, p_bytes);
        Hi4UpdateArgsC args;
        memset(&args, 0, sizeof(args));
        args.rows = g->rows;
        args.cols = g->cols;
        args.k = g->cols;
        args.group = g->group;
        args.g0 = group_idx * g->group;
        args.start_col = start_col;
        args.width = width;
        id<MTLBuffer> bargs = hi4_make_shared(parent->device, sizeof(args), &args, err, err_cap);
        if (bargs == nil) return 6;

        const uint32_t tiles_x = (width + 15u) / 16u;
        const uint32_t tiles_y = (g->rows + 15u) / 16u;
        const MTLSize grid = MTLSizeMake(tiles_x * tiles_y, 1, 1);
        const MTLSize threads = MTLSizeMake(256, 1, 1);
        id<MTLCommandBuffer> cmd = [parent->queue commandBuffer];
        if (cmd == nil) return 7;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:parent->gptq_update];
        [enc setBuffer:g->work offset:0 atIndex:0];
        [enc setBuffer:g->e_buf offset:0 atIndex:1];
        [enc setBuffer:pbuf offset:0 atIndex:2];
        [enc setBuffer:bargs offset:0 atIndex:3];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:threads];
        [enc endEncoding];
        return hi4_wait_command(cmd, err, err_cap);
    }
}

int hi4_accel_metal_gptq_read_work(void *ctx,
                                   float *out_work,
                                   char *err,
                                   size_t err_cap) {
    if (err != NULL && err_cap > 0) err[0] = '\0';
    if (ctx == NULL || out_work == NULL) {
        hi4_set_error(err, err_cap, "invalid read-work arguments");
        return 1;
    }
    @autoreleasepool {
        Hi4GptqCtx *g = (__bridge Hi4GptqCtx *)ctx;
        const size_t bytes = (size_t)g->rows * g->cols * sizeof(float);
        memcpy(out_work, [g->work contents], bytes);
    }
    return 0;
}
