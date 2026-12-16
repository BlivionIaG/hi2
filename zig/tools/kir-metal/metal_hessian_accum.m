// HIX2-KIR-METAL Hessian accumulation host and C ABI.
//
// Implements H += X^T X for row-major fp32 X [m, k] and row-major fp32
// H [k, k] (m sample rows, k features). Compiles
// kernels/metal/quant/hessian_accum.metal at runtime once per MSL path,
// caches the explicit fallback and Metal 4 NAX compute pipelines, and dispatches
// with the grid documented below. No Python.
//
// MSL argument layout (matches kernels/metal/quant/hessian_accum.metal):
//   KirHessianAccumArgs { uint32_t m, k, flags, reserved; }  (16 bytes)
//   flags bit 0: accumulate into H (H = H + X^T X); clear replaces H with X^T X.
//   buffer(0) = X, buffer(1) = H, buffer(2) = KirHessianAccumArgs.
//
// Dispatch grids (tgid.x tiles H columns / N, tgid.y tiles H rows / M):
//   NAX path:      grid = (ceil(k / 32), ceil(k / 64), 1), 128 threads/group
//                  (4 SIMD groups of 32), 64x32 output tile, 16-sample K block.
//   Fallback path: grid = (ceil(k / 16), ceil(k / 16), 1), 256 threads/group,
//                  16x16 output tile, 16-sample K block, 2048 B threadgroup memory.
//   The NAX path is selected only after runtime verification of Metal 4 tensor
//   support, the NAX function, pipeline creation, SIMD width 32, and 128 threads
//   per threadgroup. Non-NAX devices always use the fallback kernel.
//
// C ABI:
//
//   enum {
//       KIR_HESSIAN_ACCUM_FLAG_ACCUMULATE = 1u << 0,
//   };
//   enum {
//       KIR_HESSIAN_ACCUM_PATH_AUTO = 0,
//       KIR_HESSIAN_ACCUM_PATH_FALLBACK = 1,
//       KIR_HESSIAN_ACCUM_PATH_NAX = 2,
//   };
//
//   int kir_metal_hessian_accum(
//       const char *msl_path,
//       const float *x, float *h,
//       uint32_t m, uint32_t k, uint32_t flags,
//       char *error_buf, size_t error_cap);
//
//   int kir_metal_hessian_accum_with_path(
//       const char *msl_path,
//       const float *x, float *h,
//       uint32_t m, uint32_t k, uint32_t flags,
//       int path, int *used_path,
//       char *error_buf, size_t error_cap);
//
//   int kir_metal_hessian_accum_nax_status(
//       const char *msl_path, int *available,
//       char *detail_buf, size_t detail_cap);
//
// Return codes: 0 success; 1 invalid arguments; 2 Metal device/cache failure;
// 3 MSL read/compile failure; 4 fallback kernel/pipeline failure; 5 requested
// NAX path unavailable; 6 Metal buffer allocation failure; 7 command failure.
//
// Harness build (no Python):
//   xcrun -sdk macosx clang -fobjc-arc -fblocks -O2 -Wall -Wextra -Werror \
//       -DKIR_METAL_HESSIAN_ACCUM_HARNESS=1 \
//       -framework Foundation -framework Metal -framework QuartzCore \
//       tools/kir-metal/metal_hessian_accum.m -o /tmp/kir-metal-hessian-accum-harness
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(KIR_METAL_HESSIAN_ACCUM_HARNESS)
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#endif

// Must match kernels/metal/quant/hessian_accum.metal.
enum {
    KIR_HESSIAN_ACCUM_FLAG_ACCUMULATE = 1u << 0,
    KIR_HESSIAN_ACCUM_NAX_TILE_M = 64,
    KIR_HESSIAN_ACCUM_NAX_TILE_N = 32,
    KIR_HESSIAN_ACCUM_NAX_TILE_K = 16,
    KIR_HESSIAN_ACCUM_NAX_SIMDGROUPS = 4,
    KIR_HESSIAN_ACCUM_NAX_SIMD_WIDTH = 32,
    KIR_HESSIAN_ACCUM_NAX_THREADS =
        KIR_HESSIAN_ACCUM_NAX_SIMDGROUPS * KIR_HESSIAN_ACCUM_NAX_SIMD_WIDTH,
    KIR_HESSIAN_ACCUM_FALLBACK_TILE_M = 16,
    KIR_HESSIAN_ACCUM_FALLBACK_TILE_N = 16,
    KIR_HESSIAN_ACCUM_FALLBACK_TILE_K = 16,
    KIR_HESSIAN_ACCUM_FALLBACK_THREADS = 256,
    KIR_HESSIAN_ACCUM_FALLBACK_SHARED_BYTES =
        (KIR_HESSIAN_ACCUM_FALLBACK_TILE_M * KIR_HESSIAN_ACCUM_FALLBACK_TILE_K +
         KIR_HESSIAN_ACCUM_FALLBACK_TILE_K * KIR_HESSIAN_ACCUM_FALLBACK_TILE_N) *
        (int)sizeof(float),
};

enum {
    KIR_HESSIAN_ACCUM_PATH_AUTO = 0,
    KIR_HESSIAN_ACCUM_PATH_FALLBACK = 1,
    KIR_HESSIAN_ACCUM_PATH_NAX = 2,
};

typedef struct KirHessianAccumArgs {
    uint32_t m;
    uint32_t k;
    uint32_t flags;
    uint32_t reserved;
} KirHessianAccumArgs;

_Static_assert(sizeof(KirHessianAccumArgs) == 16,
               "KirHessianAccumArgs must match the MSL constant buffer layout");

static void kir_hessian_accum_set_error_cstr(char *buf, size_t cap, const char *message) {
    if (buf == NULL || cap == 0) return;
    if (message == NULL) message = "unknown Metal error";
    size_t n = strlen(message);
    if (n >= cap) n = cap - 1;
    memcpy(buf, message, n);
    buf[n] = '\0';
}

static void kir_hessian_accum_set_error(char *buf, size_t cap, NSString *message) {
    if (buf == NULL || cap == 0) return;
    const char *text = message != nil ? [message UTF8String] : NULL;
    kir_hessian_accum_set_error_cstr(buf, cap, text != NULL ? text : "unknown Metal error");
}

static void kir_hessian_accum_set_error_joined(char *buf, size_t cap,
                                               const char *prefix,
                                               const char *detail) {
    if (buf == NULL || cap == 0) return;
    if (prefix == NULL) prefix = "Metal error";
    size_t pos = 0;
    const size_t prefix_len = strlen(prefix);
    for (size_t i = 0; i < prefix_len && pos + 1 < cap; i++) {
        buf[pos++] = prefix[i];
    }
    if (detail != NULL && detail[0] != '\0') {
        const size_t sep_len = 2;
        if (pos + sep_len < cap) {
            buf[pos++] = ':';
            buf[pos++] = ' ';
        }
        const size_t detail_len = strlen(detail);
        for (size_t i = 0; i < detail_len && pos + 1 < cap; i++) {
            buf[pos++] = detail[i];
        }
    }
    buf[pos] = '\0';
}

typedef struct {
    id<MTLDevice> device;
    id<MTLComputePipelineState> fallback_pipeline;
    id<MTLComputePipelineState> nax_pipeline;
    id<MTLCommandQueue> queue;
    char msl_path[1024];
    char nax_reason[256];
    bool nax_available;
} HessianAccumCache;

enum {
    KIR_HESSIAN_ACCUM_CACHE_CAP = 8,
};

static HessianAccumCache g_hessian_accum_cache[KIR_HESSIAN_ACCUM_CACHE_CAP];
static size_t g_hessian_accum_cache_count = 0;

static void kir_hessian_accum_copy_cstr(char *dst, size_t cap, const char *src) {
    if (dst == NULL || cap == 0) return;
    if (src == NULL) {
        dst[0] = '\0';
        return;
    }
    size_t n = strlen(src);
    if (n >= cap) n = cap - 1;
    memcpy(dst, src, n);
    dst[n] = '\0';
}

static int kir_hessian_accum_cache_get(const char *msl_path,
                                       HessianAccumCache **out_cache,
                                       char *error_buf,
                                       size_t error_cap) {
    *out_cache = NULL;
    if (msl_path == NULL) {
        kir_hessian_accum_set_error_cstr(error_buf, error_cap, "invalid MSL path");
        return 1;
    }
    const size_t path_len = strlen(msl_path);
    if (path_len == 0 || path_len >= sizeof(g_hessian_accum_cache[0].msl_path)) {
        kir_hessian_accum_set_error_cstr(error_buf, error_cap, "invalid MSL path length");
        return 1;
    }

    for (size_t i = 0; i < g_hessian_accum_cache_count; i++) {
        if (strcmp(g_hessian_accum_cache[i].msl_path, msl_path) == 0) {
            *out_cache = &g_hessian_accum_cache[i];
            return 0;
        }
    }
    if (g_hessian_accum_cache_count >= KIR_HESSIAN_ACCUM_CACHE_CAP) {
        kir_hessian_accum_set_error_cstr(error_buf, error_cap,
            "Metal Hessian accumulation cache is full");
        return 2;
    }

    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            kir_hessian_accum_set_error_cstr(error_buf, error_cap, "no Metal device");
            return 2;
        }

        NSError *error = nil;
        NSString *path = [NSString stringWithUTF8String:msl_path];
        if (path == nil) {
            kir_hessian_accum_set_error_cstr(error_buf, error_cap,
                "invalid MSL path encoding");
            return 3;
        }
        NSString *source = [NSString stringWithContentsOfFile:path
                                                     encoding:NSUTF8StringEncoding
                                                        error:&error];
        if (source == nil) {
            kir_hessian_accum_set_error(error_buf, error_cap,
                error != nil ? error.localizedDescription : @"failed to read MSL file");
            return 3;
        }

        error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:&error];
        if (library == nil) {
            kir_hessian_accum_set_error(error_buf, error_cap,
                error != nil ? error.localizedDescription : @"failed to compile MSL");
            return 3;
        }

        id<MTLFunction> fallback_function =
            [library newFunctionWithName:@"kir_metal_hessian_accum_fallback"];
        if (fallback_function == nil) {
            kir_hessian_accum_set_error_cstr(error_buf, error_cap,
                "kernel kir_metal_hessian_accum_fallback not found");
            return 4;
        }

        error = nil;
        id<MTLComputePipelineState> fallback_pipeline =
            [device newComputePipelineStateWithFunction:fallback_function error:&error];
        if (fallback_pipeline == nil) {
            kir_hessian_accum_set_error(error_buf, error_cap,
                error != nil ? error.localizedDescription
                             : @"failed to create fallback pipeline");
            return 4;
        }
        if (fallback_pipeline.maxTotalThreadsPerThreadgroup <
                KIR_HESSIAN_ACCUM_FALLBACK_THREADS ||
            device.maxThreadsPerThreadgroup.width <
                KIR_HESSIAN_ACCUM_FALLBACK_THREADS ||
            device.maxThreadgroupMemoryLength <
                (NSUInteger)KIR_HESSIAN_ACCUM_FALLBACK_SHARED_BYTES) {
            kir_hessian_accum_set_error_cstr(error_buf, error_cap,
                "device cannot launch the 16x16x16 fallback kernel (256 threads, 2048 B threadgroup memory)");
            return 4;
        }

        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (queue == nil) {
            kir_hessian_accum_set_error_cstr(error_buf, error_cap,
                "failed to create Metal command queue");
            return 2;
        }

        bool has_metal4 = false;
        if (@available(macOS 26.0, *)) {
            has_metal4 = [device supportsFamily:MTLGPUFamilyMetal4];
        }

        NSString *nax_reason = nil;
        id<MTLComputePipelineState> nax_pipeline = nil;
        if (!has_metal4) {
            nax_reason = @"Metal 4 GPU family unavailable";
        } else if (device.maxThreadsPerThreadgroup.width <
                   KIR_HESSIAN_ACCUM_NAX_THREADS) {
            nax_reason = @"device threadgroup limit below 128 threads";
        } else {
            id<MTLFunction> nax_function =
                [library newFunctionWithName:@"kir_metal_hessian_accum_nax"];
            if (nax_function == nil) {
                nax_reason = @"NAX kernel not compiled for this device";
            } else {
                error = nil;
                id<MTLComputePipelineState> pipeline =
                    [device newComputePipelineStateWithFunction:nax_function error:&error];
                if (pipeline == nil) {
                    nax_reason = [NSString stringWithFormat:
                        @"NAX pipeline creation failed: %@",
                        error != nil ? error.localizedDescription : @"unknown error"];
                } else if (pipeline.threadExecutionWidth !=
                           KIR_HESSIAN_ACCUM_NAX_SIMD_WIDTH) {
                    nax_reason = [NSString stringWithFormat:
                        @"NAX pipeline SIMD width %lu is not 32",
                        (unsigned long)pipeline.threadExecutionWidth];
                } else if (pipeline.maxTotalThreadsPerThreadgroup <
                           KIR_HESSIAN_ACCUM_NAX_THREADS) {
                    nax_reason = [NSString stringWithFormat:
                        @"NAX pipeline supports %lu threads per threadgroup (< 128)",
                        (unsigned long)pipeline.maxTotalThreadsPerThreadgroup];
                } else {
                    nax_pipeline = pipeline;
                }
            }
        }

        HessianAccumCache *cache = &g_hessian_accum_cache[g_hessian_accum_cache_count++];
        cache->device = device;
        cache->fallback_pipeline = fallback_pipeline;
        cache->nax_pipeline = nax_pipeline;
        cache->queue = queue;
        kir_hessian_accum_copy_cstr(cache->msl_path, sizeof(cache->msl_path), msl_path);
        cache->nax_reason[0] = '\0';
        if (nax_reason != nil) {
            kir_hessian_accum_copy_cstr(cache->nax_reason, sizeof(cache->nax_reason),
                                        [nax_reason UTF8String]);
        }
        cache->nax_available = nax_pipeline != nil;
        *out_cache = cache;
    }
    return 0;
}

static id<MTLBuffer> kir_hessian_accum_shared_buffer(id<MTLDevice> device,
                                                     size_t bytes,
                                                     const void *src,
                                                     char *error_buf,
                                                     size_t error_cap) {
    if (bytes == 0) {
        kir_hessian_accum_set_error_cstr(error_buf, error_cap, "empty Metal buffer size");
        return nil;
    }
    id<MTLBuffer> buffer = [device newBufferWithLength:bytes
                                               options:MTLResourceStorageModeShared];
    if (buffer == nil) {
        kir_hessian_accum_set_error_cstr(error_buf, error_cap,
            "failed to allocate shared Metal buffer");
        return nil;
    }
    void *contents = [buffer contents];
    if (contents == NULL) {
        kir_hessian_accum_set_error_cstr(error_buf, error_cap,
            "shared Metal buffer has no host pointer");
        return nil;
    }
    if (src != NULL) {
        memcpy(contents, src, bytes);
    } else {
        memset(contents, 0, bytes);
    }
    return buffer;
}

int kir_metal_hessian_accum_nax_status(const char *msl_path,
                                       int *available,
                                       char *detail_buf,
                                       size_t detail_cap) {
    if (detail_buf != NULL && detail_cap > 0) detail_buf[0] = '\0';
    if (available == NULL) {
        kir_hessian_accum_set_error_cstr(detail_buf, detail_cap,
            "invalid NAX status output pointer");
        return 1;
    }
    *available = 0;
    if (msl_path == NULL) {
        kir_hessian_accum_set_error_cstr(detail_buf, detail_cap, "invalid MSL path");
        return 1;
    }

    HessianAccumCache *cache = NULL;
    int rc = 0;
    @autoreleasepool {
        rc = kir_hessian_accum_cache_get(msl_path, &cache, detail_buf, detail_cap);
        if (rc != 0) return rc;
        *available = cache->nax_available ? 1 : 0;
        kir_hessian_accum_copy_cstr(detail_buf, detail_cap,
            cache->nax_available
                ? "Metal 4 tensor pipeline cached"
                : (cache->nax_reason[0] != '\0' ? cache->nax_reason : "NAX unavailable"));
    }
    return 0;
}

int kir_metal_hessian_accum_with_path(
    const char *msl_path,
    const float *x,
    float *h,
    uint32_t m,
    uint32_t k,
    uint32_t flags,
    int path,
    int *used_path,
    char *error_buf,
    size_t error_cap)
{
    if (used_path != NULL) *used_path = -1;
    if (error_buf != NULL && error_cap > 0) error_buf[0] = '\0';

    if (msl_path == NULL || x == NULL || h == NULL) {
        kir_hessian_accum_set_error_cstr(error_buf, error_cap,
            "invalid Hessian accumulation buffer or MSL path pointer");
        return 1;
    }
    if (m == 0 || k == 0) {
        kir_hessian_accum_set_error_cstr(error_buf, error_cap,
            "Hessian accumulation dimensions must be positive");
        return 1;
    }
    const uint32_t known_flags = (uint32_t)KIR_HESSIAN_ACCUM_FLAG_ACCUMULATE;
    if ((flags & ~known_flags) != 0) {
        kir_hessian_accum_set_error_cstr(error_buf, error_cap,
            "unsupported Hessian accumulation flags");
        return 1;
    }
    if (path != KIR_HESSIAN_ACCUM_PATH_AUTO &&
        path != KIR_HESSIAN_ACCUM_PATH_FALLBACK &&
        path != KIR_HESSIAN_ACCUM_PATH_NAX) {
        kir_hessian_accum_set_error_cstr(error_buf, error_cap,
            "invalid Hessian accumulation path");
        return 1;
    }

    const uint64_t x_elems = (uint64_t)m * (uint64_t)k;
    const uint64_t h_elems = (uint64_t)k * (uint64_t)k;
    const uint64_t max_elems = (uint64_t)(SIZE_MAX / sizeof(float));
    if (x_elems > max_elems || h_elems > max_elems) {
        kir_hessian_accum_set_error_cstr(error_buf, error_cap,
            "Hessian accumulation buffer size overflow");
        return 1;
    }
    const size_t x_bytes = (size_t)x_elems * sizeof(float);
    const size_t h_bytes = (size_t)h_elems * sizeof(float);
    const bool accumulate = (flags & KIR_HESSIAN_ACCUM_FLAG_ACCUMULATE) != 0;

    @autoreleasepool {
        HessianAccumCache *cache = NULL;
        int rc = kir_hessian_accum_cache_get(msl_path, &cache, error_buf, error_cap);
        if (rc != 0) return rc;

        int selected_path = path;
        if (selected_path == KIR_HESSIAN_ACCUM_PATH_AUTO) {
            selected_path = cache->nax_available
                ? KIR_HESSIAN_ACCUM_PATH_NAX
                : KIR_HESSIAN_ACCUM_PATH_FALLBACK;
        }
        if (selected_path == KIR_HESSIAN_ACCUM_PATH_NAX && !cache->nax_available) {
            kir_hessian_accum_set_error_joined(error_buf, error_cap,
                "NAX path unavailable",
                cache->nax_reason[0] != '\0' ? cache->nax_reason
                                             : "NAX pipeline not cached");
            return 5;
        }

        id<MTLComputePipelineState> pipeline =
            selected_path == KIR_HESSIAN_ACCUM_PATH_NAX
                ? cache->nax_pipeline
                : cache->fallback_pipeline;
        if (pipeline == nil) {
            kir_hessian_accum_set_error_cstr(error_buf, error_cap,
                "selected Metal pipeline is nil");
            return 5;
        }

        uint32_t tile_m = 0;
        uint32_t tile_n = 0;
        uint32_t threads_per_threadgroup = 0;
        if (selected_path == KIR_HESSIAN_ACCUM_PATH_NAX) {
            tile_m = KIR_HESSIAN_ACCUM_NAX_TILE_M;
            tile_n = KIR_HESSIAN_ACCUM_NAX_TILE_N;
            threads_per_threadgroup = KIR_HESSIAN_ACCUM_NAX_THREADS;
        } else {
            tile_m = KIR_HESSIAN_ACCUM_FALLBACK_TILE_M;
            tile_n = KIR_HESSIAN_ACCUM_FALLBACK_TILE_N;
            threads_per_threadgroup = KIR_HESSIAN_ACCUM_FALLBACK_THREADS;
        }
        // H is k x k: both grid axes are derived from the feature count k.
        const uint32_t grid_m = (uint32_t)(((uint64_t)k + tile_m - 1) / tile_m);
        const uint32_t grid_n = (uint32_t)(((uint64_t)k + tile_n - 1) / tile_n);

        id<MTLBuffer> buffer_x = kir_hessian_accum_shared_buffer(
            cache->device, x_bytes, x, error_buf, error_cap);
        if (buffer_x == nil) return 6;
        id<MTLBuffer> buffer_h = kir_hessian_accum_shared_buffer(
            cache->device, h_bytes, accumulate ? h : NULL, error_buf, error_cap);
        if (buffer_h == nil) return 6;

        KirHessianAccumArgs args = {
            .m = m,
            .k = k,
            .flags = flags,
            .reserved = 0,
        };
        id<MTLBuffer> buffer_args =
            [cache->device newBufferWithBytes:&args
                                       length:sizeof(args)
                                      options:MTLResourceStorageModeShared];
        if (buffer_args == nil) {
            kir_hessian_accum_set_error_cstr(error_buf, error_cap,
                "failed to allocate Metal args buffer");
            return 6;
        }

        id<MTLCommandBuffer> command_buffer = [cache->queue commandBuffer];
        if (command_buffer == nil) {
            kir_hessian_accum_set_error_cstr(error_buf, error_cap,
                "failed to create Metal command buffer");
            return 7;
        }
        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
        if (encoder == nil) {
            kir_hessian_accum_set_error_cstr(error_buf, error_cap,
                "failed to create Metal compute encoder");
            return 7;
        }

        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:buffer_x offset:0 atIndex:0];
        [encoder setBuffer:buffer_h offset:0 atIndex:1];
        [encoder setBuffer:buffer_args offset:0 atIndex:2];
        [encoder dispatchThreadgroups:MTLSizeMake((NSUInteger)grid_n,
                                                  (NSUInteger)grid_m, 1)
                threadsPerThreadgroup:MTLSizeMake(
                    (NSUInteger)threads_per_threadgroup, 1, 1)];
        [encoder endEncoding];

        [command_buffer commit];
        [command_buffer waitUntilCompleted];
        if (command_buffer.status != MTLCommandBufferStatusCompleted) {
            NSError *command_error = command_buffer.error;
            kir_hessian_accum_set_error(error_buf, error_cap,
                command_error != nil ? command_error.localizedDescription
                                     : @"Metal command buffer failed");
            return 7;
        }

        void *contents = [buffer_h contents];
        if (contents == NULL) {
            kir_hessian_accum_set_error_cstr(error_buf, error_cap,
                "Metal output buffer has no host pointer");
            return 7;
        }
        memcpy(h, contents, h_bytes);
        if (used_path != NULL) *used_path = selected_path;
    }
    return 0;
}

int kir_metal_hessian_accum(
    const char *msl_path,
    const float *x,
    float *h,
    uint32_t m,
    uint32_t k,
    uint32_t flags,
    char *error_buf,
    size_t error_cap)
{
    return kir_metal_hessian_accum_with_path(
        msl_path, x, h, m, k, flags,
        KIR_HESSIAN_ACCUM_PATH_AUTO, NULL, error_buf, error_cap);
}

#if defined(KIR_METAL_HESSIAN_ACCUM_HARNESS)

static float kir_hessian_accum_input_x(uint32_t sample, uint32_t feature) {
    int value = (int)((sample * 13u + feature * 7u + 3u) % 17u) - 8;
    return (float)value * 0.0625f;
}

static float kir_hessian_accum_input_h(uint32_t row, uint32_t col) {
    int value = (int)((row * 5u + col * 11u + 2u) % 9u) - 4;
    return (float)value * 0.25f;
}

static void kir_hessian_accum_fill_case(uint32_t m, uint32_t k, bool accumulate,
                                        float *x, float *h_init, float *reference) {
    for (uint32_t s = 0; s < m; s++) {
        for (uint32_t f = 0; f < k; f++) {
            x[(size_t)s * k + f] = kir_hessian_accum_input_x(s, f);
        }
    }
    for (uint32_t i = 0; i < k; i++) {
        for (uint32_t j = 0; j < k; j++) {
            h_init[(size_t)i * k + j] = kir_hessian_accum_input_h(i, j);
        }
    }
    for (uint32_t i = 0; i < k; i++) {
        for (uint32_t j = 0; j < k; j++) {
            double acc = accumulate ? (double)h_init[(size_t)i * k + j] : 0.0;
            for (uint32_t s = 0; s < m; s++) {
                acc += (double)x[(size_t)s * k + i] * (double)x[(size_t)s * k + j];
            }
            reference[(size_t)i * k + j] = (float)acc;
        }
    }
}

static float kir_hessian_accum_max_abs_diff(const float *lhs, const float *rhs,
                                            size_t count) {
    float max_diff = 0.0f;
    for (size_t i = 0; i < count; i++) {
        const float diff = fabsf(lhs[i] - rhs[i]);
        if (diff > max_diff) max_diff = diff;
    }
    return max_diff;
}

static float kir_hessian_accum_tolerance(const float *reference, size_t count) {
    float max_abs = 0.0f;
    for (size_t i = 0; i < count; i++) {
        const float magnitude = fabsf(reference[i]);
        if (magnitude > max_abs) max_abs = magnitude;
    }
    const float scale = max_abs > 1.0f ? max_abs : 1.0f;
    return 1e-4f * scale;
}

static int kir_hessian_accum_run_shape(const char *msl_path,
                                       uint32_t m, uint32_t k,
                                       int nax_available) {
    const size_t x_count = (size_t)m * (size_t)k;
    const size_t h_count = (size_t)k * (size_t)k;
    const size_t h_bytes = h_count * sizeof(float);
    float *x = (float *)calloc(x_count, sizeof(float));
    float *h_init = (float *)calloc(h_count, sizeof(float));
    float *reference = (float *)calloc(h_count, sizeof(float));
    float *output = (float *)calloc(h_count, sizeof(float));
    float *fallback_output = (float *)calloc(h_count, sizeof(float));
    if (x == NULL || h_init == NULL || reference == NULL ||
        output == NULL || fallback_output == NULL) {
        fprintf(stderr, "hessian accum harness: out of memory for m=%u k=%u test\n", m, k);
        free(x);
        free(h_init);
        free(reference);
        free(output);
        free(fallback_output);
        return 1;
    }

    static const struct {
        bool accumulate;
        const char *name;
    } cases[] = {
        { false, "accumulate=false" },
        { true, "accumulate=true" },
    };
    const size_t case_count = sizeof(cases) / sizeof(cases[0]);
    char detail[256];
    int failures = 0;

    for (size_t case_index = 0; case_index < case_count; case_index++) {
        const bool accumulate = cases[case_index].accumulate;
        const char *case_name = cases[case_index].name;
        const uint32_t flags = accumulate ? (uint32_t)KIR_HESSIAN_ACCUM_FLAG_ACCUMULATE : 0u;
        kir_hessian_accum_fill_case(m, k, accumulate, x, h_init, reference);
        const float tolerance = kir_hessian_accum_tolerance(reference, h_count);

        memcpy(output, h_init, h_bytes);
        int used_path = -1;
        detail[0] = '\0';
        int rc = kir_metal_hessian_accum_with_path(
            msl_path, x, output, m, k, flags,
            KIR_HESSIAN_ACCUM_PATH_FALLBACK, &used_path,
            detail, sizeof(detail));
        if (rc != 0) {
            fprintf(stderr, "fallback m=%u k=%u %s failed (rc=%d): %s\n",
                    m, k, case_name, rc, detail);
            failures++;
            continue;
        }
        if (used_path != KIR_HESSIAN_ACCUM_PATH_FALLBACK) {
            fprintf(stderr, "fallback m=%u k=%u %s selected unexpected path %d\n",
                    m, k, case_name, used_path);
            failures++;
            continue;
        }
        const float fallback_err =
            kir_hessian_accum_max_abs_diff(output, reference, h_count);
        if (fallback_err > tolerance) {
            fprintf(stderr, "fallback m=%u k=%u %s mismatch max_err=%.6g tol=%.6g\n",
                    m, k, case_name, (double)fallback_err, (double)tolerance);
            failures++;
            continue;
        }
        memcpy(fallback_output, output, h_bytes);
        printf("fallback m=%2u k=%2u %-16s max_err=%.3e tol=%.3e OK\n",
               m, k, case_name, (double)fallback_err, (double)tolerance);

        if (nax_available) {
            memcpy(output, h_init, h_bytes);
            used_path = -1;
            detail[0] = '\0';
            rc = kir_metal_hessian_accum_with_path(
                msl_path, x, output, m, k, flags,
                KIR_HESSIAN_ACCUM_PATH_NAX, &used_path,
                detail, sizeof(detail));
            if (rc != 0) {
                fprintf(stderr, "nax m=%u k=%u %s failed (rc=%d): %s\n",
                        m, k, case_name, rc, detail);
                failures++;
                continue;
            }
            if (used_path != KIR_HESSIAN_ACCUM_PATH_NAX) {
                fprintf(stderr, "nax m=%u k=%u %s selected unexpected path %d\n",
                        m, k, case_name, used_path);
                failures++;
                continue;
            }
            const float nax_err =
                kir_hessian_accum_max_abs_diff(output, reference, h_count);
            const float parity_err =
                kir_hessian_accum_max_abs_diff(output, fallback_output, h_count);
            const float parity_tol = kir_hessian_accum_tolerance(fallback_output, h_count);
            if (nax_err > tolerance || parity_err > parity_tol) {
                fprintf(stderr,
                        "nax m=%u k=%u %s mismatch max_err=%.6g tol=%.6g fallback_parity=%.6g tol=%.6g\n",
                        m, k, case_name, (double)nax_err, (double)tolerance,
                        (double)parity_err, (double)parity_tol);
                failures++;
                continue;
            }
            printf("nax      m=%2u k=%2u %-16s max_err=%.3e fallback_parity=%.3e OK\n",
                   m, k, case_name, (double)nax_err, (double)parity_err);
        }

        memcpy(output, h_init, h_bytes);
        used_path = -1;
        detail[0] = '\0';
        rc = kir_metal_hessian_accum_with_path(
            msl_path, x, output, m, k, flags,
            KIR_HESSIAN_ACCUM_PATH_AUTO, &used_path,
            detail, sizeof(detail));
        const int expected_auto = nax_available
            ? KIR_HESSIAN_ACCUM_PATH_NAX
            : KIR_HESSIAN_ACCUM_PATH_FALLBACK;
        if (rc != 0 || used_path != expected_auto) {
            fprintf(stderr, "auto m=%u k=%u %s failed (rc=%d used=%d expected=%d): %s\n",
                    m, k, case_name, rc, used_path, expected_auto, detail);
            failures++;
            continue;
        }
        const float auto_err =
            kir_hessian_accum_max_abs_diff(output, reference, h_count);
        if (auto_err > tolerance) {
            fprintf(stderr, "auto m=%u k=%u %s mismatch max_err=%.6g tol=%.6g\n",
                    m, k, case_name, (double)auto_err, (double)tolerance);
            failures++;
            continue;
        }
        printf("auto     m=%2u k=%2u %-16s path=%-8s max_err=%.3e OK\n",
               m, k, case_name,
               used_path == KIR_HESSIAN_ACCUM_PATH_NAX ? "nax" : "fallback",
               (double)auto_err);
    }

    free(x);
    free(h_init);
    free(reference);
    free(output);
    free(fallback_output);
    return failures;
}

int main(int argc, char **argv) {
    const char *msl_path = argc > 1 ? argv[1] : "kernels/metal/quant/hessian_accum.metal";

    char detail[256] = {0};
    int nax_available = 0;
    int rc = kir_metal_hessian_accum_nax_status(
        msl_path, &nax_available, detail, sizeof(detail));
    if (rc != 0) {
        fprintf(stderr, "NAX status failed (rc=%d): %s\n", rc, detail);
        return 1;
    }
    printf("hessian accum host: msl=%s\n", msl_path);
    printf("hessian accum host: NAX %s%s%s%s\n",
           nax_available ? "available" : "unavailable",
           detail[0] != '\0' ? " (" : "",
           detail[0] != '\0' ? detail : "",
           detail[0] != '\0' ? ")" : "");

    int failures = 0;
    if (!nax_available) {
        const float x[1] = { 1.0f };
        float h[1] = { 0.0f };
        int used_path = -1;
        char force_detail[256] = {0};
        rc = kir_metal_hessian_accum_with_path(
            msl_path, x, h, 1u, 1u,
            (uint32_t)KIR_HESSIAN_ACCUM_FLAG_ACCUMULATE,
            KIR_HESSIAN_ACCUM_PATH_NAX, &used_path,
            force_detail, sizeof(force_detail));
        if (rc != 5 || used_path != -1) {
            fprintf(stderr, "forced NAX on non-NAX device returned rc=%d used=%d: %s\n",
                    rc, used_path, force_detail);
            failures++;
        } else {
            printf("nax      forced unavailable path rc=5 OK (%s)\n", force_detail);
        }
    }

    static const struct {
        uint32_t m;
        uint32_t k;
    } shapes[] = {
        { 1u, 1u },
        { 5u, 3u },
        { 16u, 16u },
        { 17u, 19u },
        { 17u, 64u },
        { 33u, 65u },
        { 19u, 70u },
    };
    const size_t shape_count = sizeof(shapes) / sizeof(shapes[0]);
    for (size_t i = 0; i < shape_count; i++) {
        failures += kir_hessian_accum_run_shape(
            msl_path, shapes[i].m, shapes[i].k, nax_available);
    }

    if (failures != 0) {
        fprintf(stderr, "hessian accum harness: FAIL (%d failures)\n", failures);
        return 1;
    }
    const size_t total_cases = shape_count * 2u;
    if (nax_available) {
        printf("hessian accum harness: PASS fallback=%zu nax=%zu auto=%zu\n",
               total_cases, total_cases, total_cases);
    } else {
        printf("hessian accum harness: PASS fallback=%zu nax=skipped auto=%zu\n",
               total_cases, total_cases);
    }
    return 0;
}

#endif
