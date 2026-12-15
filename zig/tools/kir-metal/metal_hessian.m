// HIX2-KIR-METAL Hessian/GEMM Objective-C host and C ABI for the Zig quantizer.
//
// Compiles kernels/metal/quant/hessian_gemm.metal once per MSL path, caches the
// fallback and Metal 4 NAX compute pipelines, and dispatches NN/TN with optional
// C accumulation. The kernel argument layout and flags match
// kernels/metal/quant/hessian_gemm.metal and tools/kir-metal/nax_plan.zig:
//
//   KirHessianGemmArgs { uint32_t m, n, k, flags; }  (16 bytes)
//   flags bit 0: accumulate into C (C = A*B + C instead of C = A*B)
//   flags bit 1: left input is row-major [k, m] (logical A^T, TN Hessian X^T X)
//
// C ABI:
//
//   enum {
//       KIR_HESSIAN_FLAG_ACCUMULATE = 1u << 0,
//       KIR_HESSIAN_FLAG_TRANSPOSE_LEFT = 1u << 1,
//   };
//   enum {
//       KIR_HESSIAN_PATH_AUTO = 0,
//       KIR_HESSIAN_PATH_FALLBACK = 1,
//       KIR_HESSIAN_PATH_NAX = 2,
//   };
//
//   int kir_metal_hessian_gemm(
//       const char *msl_path,
//       const float *a, const float *b, float *c,
//       uint32_t m, uint32_t n, uint32_t k, uint32_t flags,
//       char *error_buf, size_t error_cap);
//
//   int kir_metal_hessian_gemm_with_path(
//       const char *msl_path,
//       const float *a, const float *b, float *c,
//       uint32_t m, uint32_t n, uint32_t k, uint32_t flags,
//       int path, int *used_path,
//       char *error_buf, size_t error_cap);
//
//   int kir_metal_hessian_nax_status(
//       const char *msl_path, int *available,
//       char *detail_buf, size_t detail_cap);
//
// Return codes: 0 success; 1 invalid arguments; 2 Metal device/cache failure;
// 3 MSL read/compile failure; 4 fallback kernel/pipeline failure; 5 requested
// NAX path unavailable; 6 Metal buffer allocation failure; 7 command failure.
//
// Harness build (no Python):
//   xcrun -sdk macosx clang -fobjc-arc -fblocks -O2 \
//       -DKIR_METAL_HESSIAN_HARNESS=1 \
//       -framework Foundation -framework Metal -framework QuartzCore \
//       tools/kir-metal/metal_hessian.m -o /tmp/kir-metal-hessian-harness
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(KIR_METAL_HESSIAN_HARNESS)
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#endif

// Must match kernels/metal/quant/hessian_gemm.metal and nax_plan.zig.
enum {
    KIR_HESSIAN_FLAG_ACCUMULATE = 1u << 0,
    KIR_HESSIAN_FLAG_TRANSPOSE_LEFT = 1u << 1,
    KIR_HESSIAN_NAX_TILE_M = 64,
    KIR_HESSIAN_NAX_TILE_N = 32,
    KIR_HESSIAN_NAX_TILE_K = 16,
    KIR_HESSIAN_NAX_SIMDGROUPS = 4,
    KIR_HESSIAN_NAX_SIMD_WIDTH = 32,
    KIR_HESSIAN_NAX_THREADS = KIR_HESSIAN_NAX_SIMDGROUPS * KIR_HESSIAN_NAX_SIMD_WIDTH,
    KIR_HESSIAN_FALLBACK_TILE_M = 16,
    KIR_HESSIAN_FALLBACK_TILE_N = 16,
    KIR_HESSIAN_FALLBACK_TILE_K = 16,
    KIR_HESSIAN_FALLBACK_THREADS = 256,
    KIR_HESSIAN_FALLBACK_SHARED_BYTES =
        (KIR_HESSIAN_FALLBACK_TILE_M * KIR_HESSIAN_FALLBACK_TILE_K +
         KIR_HESSIAN_FALLBACK_TILE_K * KIR_HESSIAN_FALLBACK_TILE_N) *
        (int)sizeof(float),
};

enum {
    KIR_HESSIAN_PATH_AUTO = 0,
    KIR_HESSIAN_PATH_FALLBACK = 1,
    KIR_HESSIAN_PATH_NAX = 2,
};

typedef struct KirHessianGemmArgs {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t flags;
} KirHessianGemmArgs;

_Static_assert(sizeof(KirHessianGemmArgs) == 16,
               "KirHessianGemmArgs must match the MSL constant buffer layout");

static void kir_hessian_set_error_cstr(char *buf, size_t cap, const char *message) {
    if (buf == NULL || cap == 0) return;
    if (message == NULL) message = "unknown Metal error";
    size_t n = strlen(message);
    if (n >= cap) n = cap - 1;
    memcpy(buf, message, n);
    buf[n] = '\0';
}

static void kir_hessian_set_error(char *buf, size_t cap, NSString *message) {
    if (buf == NULL || cap == 0) return;
    const char *text = message != nil ? [message UTF8String] : NULL;
    kir_hessian_set_error_cstr(buf, cap, text != NULL ? text : "unknown Metal error");
}

static void kir_hessian_set_error_joined(char *buf, size_t cap,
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
} HessianCache;

enum {
    KIR_HESSIAN_CACHE_CAP = 8,
};

static HessianCache g_hessian_cache[KIR_HESSIAN_CACHE_CAP];
static size_t g_hessian_cache_count = 0;

static void kir_hessian_copy_cstr(char *dst, size_t cap, const char *src) {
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

static int kir_hessian_cache_get(const char *msl_path,
                                 HessianCache **out_cache,
                                 char *error_buf,
                                 size_t error_cap) {
    *out_cache = NULL;
    if (msl_path == NULL) {
        kir_hessian_set_error_cstr(error_buf, error_cap, "invalid MSL path");
        return 1;
    }
    const size_t path_len = strlen(msl_path);
    if (path_len == 0 || path_len >= sizeof(g_hessian_cache[0].msl_path)) {
        kir_hessian_set_error_cstr(error_buf, error_cap, "invalid MSL path length");
        return 1;
    }

    for (size_t i = 0; i < g_hessian_cache_count; i++) {
        if (strcmp(g_hessian_cache[i].msl_path, msl_path) == 0) {
            *out_cache = &g_hessian_cache[i];
            return 0;
        }
    }
    if (g_hessian_cache_count >= KIR_HESSIAN_CACHE_CAP) {
        kir_hessian_set_error_cstr(error_buf, error_cap, "Metal Hessian cache is full");
        return 2;
    }

    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            kir_hessian_set_error_cstr(error_buf, error_cap, "no Metal device");
            return 2;
        }

        NSError *error = nil;
        NSString *path = [NSString stringWithUTF8String:msl_path];
        if (path == nil) {
            kir_hessian_set_error_cstr(error_buf, error_cap, "invalid MSL path encoding");
            return 3;
        }
        NSString *source = [NSString stringWithContentsOfFile:path
                                                     encoding:NSUTF8StringEncoding
                                                        error:&error];
        if (source == nil) {
            kir_hessian_set_error(error_buf, error_cap,
                error != nil ? error.localizedDescription : @"failed to read MSL file");
            return 3;
        }

        error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:&error];
        if (library == nil) {
            kir_hessian_set_error(error_buf, error_cap,
                error != nil ? error.localizedDescription : @"failed to compile MSL");
            return 3;
        }

        id<MTLFunction> fallback_function =
            [library newFunctionWithName:@"kir_metal_hessian_gemm_fallback"];
        if (fallback_function == nil) {
            kir_hessian_set_error_cstr(error_buf, error_cap,
                "kernel kir_metal_hessian_gemm_fallback not found");
            return 4;
        }

        error = nil;
        id<MTLComputePipelineState> fallback_pipeline =
            [device newComputePipelineStateWithFunction:fallback_function error:&error];
        if (fallback_pipeline == nil) {
            kir_hessian_set_error(error_buf, error_cap,
                error != nil ? error.localizedDescription : @"failed to create fallback pipeline");
            return 4;
        }
        if (fallback_pipeline.maxTotalThreadsPerThreadgroup < KIR_HESSIAN_FALLBACK_THREADS ||
            device.maxThreadsPerThreadgroup.width < KIR_HESSIAN_FALLBACK_THREADS ||
            device.maxThreadgroupMemoryLength < (NSUInteger)KIR_HESSIAN_FALLBACK_SHARED_BYTES) {
            kir_hessian_set_error_cstr(error_buf, error_cap,
                "device cannot launch the 16x16x16 fallback kernel (256 threads, 2048 B threadgroup memory)");
            return 4;
        }

        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (queue == nil) {
            kir_hessian_set_error_cstr(error_buf, error_cap, "failed to create Metal command queue");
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
        } else if (device.maxThreadsPerThreadgroup.width < KIR_HESSIAN_NAX_THREADS) {
            nax_reason = @"device threadgroup limit below 128 threads";
        } else {
            id<MTLFunction> nax_function =
                [library newFunctionWithName:@"kir_metal_hessian_gemm_nax"];
            if (nax_function == nil) {
                nax_reason = @"NAX kernel not compiled for this device";
            } else {
                error = nil;
                id<MTLComputePipelineState> pipeline =
                    [device newComputePipelineStateWithFunction:nax_function error:&error];
                if (pipeline == nil) {
                    nax_reason = [NSString stringWithFormat:@"NAX pipeline creation failed: %@",
                        error != nil ? error.localizedDescription : @"unknown error"];
                } else if (pipeline.threadExecutionWidth != KIR_HESSIAN_NAX_SIMD_WIDTH) {
                    nax_reason = [NSString stringWithFormat:
                        @"NAX pipeline SIMD width %lu is not 32",
                        (unsigned long)pipeline.threadExecutionWidth];
                } else if (pipeline.maxTotalThreadsPerThreadgroup < KIR_HESSIAN_NAX_THREADS) {
                    nax_reason = [NSString stringWithFormat:
                        @"NAX pipeline supports %lu threads per threadgroup (< 128)",
                        (unsigned long)pipeline.maxTotalThreadsPerThreadgroup];
                } else {
                    nax_pipeline = pipeline;
                }
            }
        }

        HessianCache *cache = &g_hessian_cache[g_hessian_cache_count++];
        cache->device = device;
        cache->fallback_pipeline = fallback_pipeline;
        cache->nax_pipeline = nax_pipeline;
        cache->queue = queue;
        kir_hessian_copy_cstr(cache->msl_path, sizeof(cache->msl_path), msl_path);
        cache->nax_reason[0] = '\0';
        if (nax_reason != nil) {
            kir_hessian_copy_cstr(cache->nax_reason, sizeof(cache->nax_reason),
                                  [nax_reason UTF8String]);
        }
        cache->nax_available = nax_pipeline != nil;
        *out_cache = cache;
    }
    return 0;
}

static id<MTLBuffer> kir_hessian_shared_buffer(id<MTLDevice> device,
                                               size_t bytes,
                                               const void *src,
                                               char *error_buf,
                                               size_t error_cap) {
    if (bytes == 0) {
        kir_hessian_set_error_cstr(error_buf, error_cap, "empty Metal buffer size");
        return nil;
    }
    id<MTLBuffer> buffer = [device newBufferWithLength:bytes
                                               options:MTLResourceStorageModeShared];
    if (buffer == nil) {
        kir_hessian_set_error_cstr(error_buf, error_cap, "failed to allocate shared Metal buffer");
        return nil;
    }
    void *contents = [buffer contents];
    if (contents == NULL) {
        kir_hessian_set_error_cstr(error_buf, error_cap, "shared Metal buffer has no host pointer");
        return nil;
    }
    if (src != NULL) {
        memcpy(contents, src, bytes);
    } else {
        memset(contents, 0, bytes);
    }
    return buffer;
}

int kir_metal_hessian_nax_status(const char *msl_path,
                                 int *available,
                                 char *detail_buf,
                                 size_t detail_cap) {
    if (detail_buf != NULL && detail_cap > 0) detail_buf[0] = '\0';
    if (available == NULL) {
        kir_hessian_set_error_cstr(detail_buf, detail_cap, "invalid NAX status output pointer");
        return 1;
    }
    *available = 0;
    if (msl_path == NULL) {
        kir_hessian_set_error_cstr(detail_buf, detail_cap, "invalid MSL path");
        return 1;
    }

    HessianCache *cache = NULL;
    int rc = 0;
    @autoreleasepool {
        rc = kir_hessian_cache_get(msl_path, &cache, detail_buf, detail_cap);
        if (rc != 0) return rc;
        *available = cache->nax_available ? 1 : 0;
        kir_hessian_copy_cstr(detail_buf, detail_cap,
            cache->nax_available
                ? "Metal 4 tensor pipeline cached"
                : (cache->nax_reason[0] != '\0' ? cache->nax_reason : "NAX unavailable"));
    }
    return 0;
}

int kir_metal_hessian_gemm_with_path(
    const char *msl_path,
    const float *a,
    const float *b,
    float *c,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t flags,
    int path,
    int *used_path,
    char *error_buf,
    size_t error_cap)
{
    if (used_path != NULL) *used_path = -1;
    if (error_buf != NULL && error_cap > 0) error_buf[0] = '\0';

    if (msl_path == NULL || a == NULL || b == NULL || c == NULL) {
        kir_hessian_set_error_cstr(error_buf, error_cap, "invalid GEMM buffer or MSL path pointer");
        return 1;
    }
    if (m == 0 || n == 0 || k == 0) {
        kir_hessian_set_error_cstr(error_buf, error_cap, "GEMM dimensions must be positive");
        return 1;
    }
    const uint32_t known_flags =
        (uint32_t)KIR_HESSIAN_FLAG_ACCUMULATE | (uint32_t)KIR_HESSIAN_FLAG_TRANSPOSE_LEFT;
    if ((flags & ~known_flags) != 0) {
        kir_hessian_set_error_cstr(error_buf, error_cap, "unsupported Hessian GEMM flags");
        return 1;
    }
    if (path != KIR_HESSIAN_PATH_AUTO &&
        path != KIR_HESSIAN_PATH_FALLBACK &&
        path != KIR_HESSIAN_PATH_NAX) {
        kir_hessian_set_error_cstr(error_buf, error_cap, "invalid Hessian GEMM path");
        return 1;
    }

    const uint64_t elems_a = (uint64_t)m * (uint64_t)k;
    const uint64_t elems_b = (uint64_t)k * (uint64_t)n;
    const uint64_t elems_c = (uint64_t)m * (uint64_t)n;
    const uint64_t max_elems = (uint64_t)(SIZE_MAX / sizeof(float));
    if (elems_a > max_elems || elems_b > max_elems || elems_c > max_elems) {
        kir_hessian_set_error_cstr(error_buf, error_cap, "GEMM buffer size overflow");
        return 1;
    }
    const size_t a_bytes = (size_t)elems_a * sizeof(float);
    const size_t b_bytes = (size_t)elems_b * sizeof(float);
    const size_t c_bytes = (size_t)elems_c * sizeof(float);
    const bool accumulate = (flags & KIR_HESSIAN_FLAG_ACCUMULATE) != 0;

    @autoreleasepool {
        HessianCache *cache = NULL;
        int rc = kir_hessian_cache_get(msl_path, &cache, error_buf, error_cap);
        if (rc != 0) return rc;

        int selected_path = path;
        if (selected_path == KIR_HESSIAN_PATH_AUTO) {
            selected_path = cache->nax_available
                ? KIR_HESSIAN_PATH_NAX
                : KIR_HESSIAN_PATH_FALLBACK;
        }
        if (selected_path == KIR_HESSIAN_PATH_NAX && !cache->nax_available) {
            kir_hessian_set_error_joined(error_buf, error_cap,
                "NAX path unavailable",
                cache->nax_reason[0] != '\0' ? cache->nax_reason : "NAX pipeline not cached");
            return 5;
        }

        id<MTLComputePipelineState> pipeline =
            selected_path == KIR_HESSIAN_PATH_NAX
                ? cache->nax_pipeline
                : cache->fallback_pipeline;
        if (pipeline == nil) {
            kir_hessian_set_error_cstr(error_buf, error_cap, "selected Metal pipeline is nil");
            return 5;
        }

        uint32_t grid_m = 0;
        uint32_t grid_n = 0;
        uint32_t threads_per_threadgroup = 0;
        if (selected_path == KIR_HESSIAN_PATH_NAX) {
            grid_m = (uint32_t)(((uint64_t)m + KIR_HESSIAN_NAX_TILE_M - 1) /
                                KIR_HESSIAN_NAX_TILE_M);
            grid_n = (uint32_t)(((uint64_t)n + KIR_HESSIAN_NAX_TILE_N - 1) /
                                KIR_HESSIAN_NAX_TILE_N);
            threads_per_threadgroup = KIR_HESSIAN_NAX_THREADS;
        } else {
            grid_m = (uint32_t)(((uint64_t)m + KIR_HESSIAN_FALLBACK_TILE_M - 1) /
                                KIR_HESSIAN_FALLBACK_TILE_M);
            grid_n = (uint32_t)(((uint64_t)n + KIR_HESSIAN_FALLBACK_TILE_N - 1) /
                                KIR_HESSIAN_FALLBACK_TILE_N);
            threads_per_threadgroup = KIR_HESSIAN_FALLBACK_THREADS;
        }

        id<MTLBuffer> buffer_a = kir_hessian_shared_buffer(cache->device, a_bytes, a,
                                                           error_buf, error_cap);
        if (buffer_a == nil) return 6;
        id<MTLBuffer> buffer_b = kir_hessian_shared_buffer(cache->device, b_bytes, b,
                                                           error_buf, error_cap);
        if (buffer_b == nil) return 6;
        id<MTLBuffer> buffer_c = kir_hessian_shared_buffer(cache->device, c_bytes,
                                                           accumulate ? c : NULL,
                                                           error_buf, error_cap);
        if (buffer_c == nil) return 6;

        KirHessianGemmArgs args = {
            .m = m,
            .n = n,
            .k = k,
            .flags = flags,
        };
        id<MTLBuffer> buffer_args =
            [cache->device newBufferWithBytes:&args
                                       length:sizeof(args)
                                      options:MTLResourceStorageModeShared];
        if (buffer_args == nil) {
            kir_hessian_set_error_cstr(error_buf, error_cap, "failed to allocate Metal args buffer");
            return 6;
        }

        id<MTLCommandBuffer> command_buffer = [cache->queue commandBuffer];
        if (command_buffer == nil) {
            kir_hessian_set_error_cstr(error_buf, error_cap, "failed to create Metal command buffer");
            return 7;
        }
        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
        if (encoder == nil) {
            kir_hessian_set_error_cstr(error_buf, error_cap, "failed to create Metal compute encoder");
            return 7;
        }

        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:buffer_a offset:0 atIndex:0];
        [encoder setBuffer:buffer_b offset:0 atIndex:1];
        [encoder setBuffer:buffer_c offset:0 atIndex:2];
        [encoder setBuffer:buffer_args offset:0 atIndex:3];
        [encoder dispatchThreadgroups:MTLSizeMake((NSUInteger)grid_n, (NSUInteger)grid_m, 1)
                threadsPerThreadgroup:MTLSizeMake((NSUInteger)threads_per_threadgroup, 1, 1)];
        [encoder endEncoding];

        [command_buffer commit];
        [command_buffer waitUntilCompleted];
        if (command_buffer.status != MTLCommandBufferStatusCompleted) {
            NSError *command_error = command_buffer.error;
            kir_hessian_set_error(error_buf, error_cap,
                command_error != nil ? command_error.localizedDescription
                                     : @"Metal command buffer failed");
            return 7;
        }

        void *contents = [buffer_c contents];
        if (contents == NULL) {
            kir_hessian_set_error_cstr(error_buf, error_cap, "Metal output buffer has no host pointer");
            return 7;
        }
        memcpy(c, contents, c_bytes);
        if (used_path != NULL) *used_path = selected_path;
    }
    return 0;
}

int kir_metal_hessian_gemm(
    const char *msl_path,
    const float *a,
    const float *b,
    float *c,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t flags,
    char *error_buf,
    size_t error_cap)
{
    return kir_metal_hessian_gemm_with_path(
        msl_path, a, b, c, m, n, k, flags,
        KIR_HESSIAN_PATH_AUTO, NULL, error_buf, error_cap);
}

#if defined(KIR_METAL_HESSIAN_HARNESS)

static float kir_hessian_input_a(uint32_t row, uint32_t col) {
    int value = (int)((row * 7u + col * 3u + 1u) % 11u) - 5;
    return (float)value * 0.125f;
}

static float kir_hessian_input_b(uint32_t row, uint32_t col) {
    int value = (int)((row * 5u + col * 13u + 2u) % 13u) - 6;
    return (float)value * 0.0625f;
}

static float kir_hessian_input_c(uint32_t row, uint32_t col) {
    int value = (int)((row * 11u + col * 17u + 3u) % 7u) - 3;
    return (float)value * 0.25f;
}

static void kir_hessian_fill_case(uint32_t m, uint32_t n, uint32_t k, uint32_t flags,
                                  float *a, float *b, float *c_init, float *reference) {
    const bool transpose_left = (flags & KIR_HESSIAN_FLAG_TRANSPOSE_LEFT) != 0;
    const bool accumulate = (flags & KIR_HESSIAN_FLAG_ACCUMULATE) != 0;

    for (uint32_t i = 0; i < m; i++) {
        for (uint32_t t = 0; t < k; t++) {
            const float value = kir_hessian_input_a(i, t);
            if (transpose_left) {
                a[(size_t)t * m + i] = value;
            } else {
                a[(size_t)i * k + t] = value;
            }
        }
    }
    for (uint32_t t = 0; t < k; t++) {
        for (uint32_t j = 0; j < n; j++) {
            b[(size_t)t * n + j] = kir_hessian_input_b(t, j);
        }
    }
    for (uint32_t i = 0; i < m; i++) {
        for (uint32_t j = 0; j < n; j++) {
            c_init[(size_t)i * n + j] = kir_hessian_input_c(i, j);
        }
    }
    for (uint32_t i = 0; i < m; i++) {
        for (uint32_t j = 0; j < n; j++) {
            double acc = accumulate ? (double)c_init[(size_t)i * n + j] : 0.0;
            for (uint32_t t = 0; t < k; t++) {
                const float av = transpose_left
                    ? a[(size_t)t * m + i]
                    : a[(size_t)i * k + t];
                const float bv = b[(size_t)t * n + j];
                acc += (double)av * (double)bv;
            }
            reference[(size_t)i * n + j] = (float)acc;
        }
    }
}

static float kir_hessian_max_abs_diff(const float *lhs, const float *rhs, size_t count) {
    float max_diff = 0.0f;
    for (size_t i = 0; i < count; i++) {
        const float diff = fabsf(lhs[i] - rhs[i]);
        if (diff > max_diff) max_diff = diff;
    }
    return max_diff;
}

static int kir_hessian_run_shape(const char *msl_path,
                                 uint32_t m, uint32_t n, uint32_t k,
                                 int nax_available) {
    const size_t a_count = (size_t)m * (size_t)k;
    const size_t b_count = (size_t)k * (size_t)n;
    const size_t c_count = (size_t)m * (size_t)n;
    float *a = (float *)calloc(a_count, sizeof(float));
    float *b = (float *)calloc(b_count, sizeof(float));
    float *c_init = (float *)calloc(c_count, sizeof(float));
    float *reference = (float *)calloc(c_count, sizeof(float));
    float *output = (float *)calloc(c_count, sizeof(float));
    float *fallback_output = (float *)calloc(c_count, sizeof(float));
    if (a == NULL || b == NULL || c_init == NULL || reference == NULL ||
        output == NULL || fallback_output == NULL) {
        fprintf(stderr, "hessian harness: out of memory for %ux%ux%u test\n", m, n, k);
        free(a);
        free(b);
        free(c_init);
        free(reference);
        free(output);
        free(fallback_output);
        return 1;
    }

    static const struct {
        uint32_t flags;
        const char *name;
    } cases[] = {
        { 0u, "NN" },
        { KIR_HESSIAN_FLAG_ACCUMULATE, "NN+accumulate" },
        { KIR_HESSIAN_FLAG_TRANSPOSE_LEFT, "TN" },
        { KIR_HESSIAN_FLAG_TRANSPOSE_LEFT | KIR_HESSIAN_FLAG_ACCUMULATE,
          "TN+accumulate" },
    };
    const float tolerance = 1e-4f;
    char detail[256];
    int failures = 0;
    const size_t case_count = sizeof(cases) / sizeof(cases[0]);

    for (size_t case_index = 0; case_index < case_count; case_index++) {
        const uint32_t flags = cases[case_index].flags;
        const char *case_name = cases[case_index].name;
        kir_hessian_fill_case(m, n, k, flags, a, b, c_init, reference);

        memcpy(output, c_init, c_count * sizeof(float));
        int used_path = -1;
        detail[0] = '\0';
        int rc = kir_metal_hessian_gemm_with_path(
            msl_path, a, b, output, m, n, k, flags,
            KIR_HESSIAN_PATH_FALLBACK, &used_path,
            detail, sizeof(detail));
        if (rc != 0) {
            fprintf(stderr, "fallback %ux%ux%u %s failed (rc=%d): %s\n",
                    m, n, k, case_name, rc, detail);
            failures++;
            continue;
        }
        if (used_path != KIR_HESSIAN_PATH_FALLBACK) {
            fprintf(stderr, "fallback %ux%ux%u %s selected unexpected path %d\n",
                    m, n, k, case_name, used_path);
            failures++;
            continue;
        }
        const float fallback_err =
            kir_hessian_max_abs_diff(output, reference, c_count);
        memcpy(fallback_output, output, c_count * sizeof(float));
        if (fallback_err > tolerance) {
            fprintf(stderr, "fallback %ux%ux%u %s mismatch max_err=%.6g\n",
                    m, n, k, case_name, (double)fallback_err);
            failures++;
            continue;
        }
        printf("fallback %ux%ux%u %-14s max_err=%.3e OK\n",
               m, n, k, case_name, (double)fallback_err);

        if (nax_available) {
            memcpy(output, c_init, c_count * sizeof(float));
            used_path = -1;
            detail[0] = '\0';
            rc = kir_metal_hessian_gemm_with_path(
                msl_path, a, b, output, m, n, k, flags,
                KIR_HESSIAN_PATH_NAX, &used_path,
                detail, sizeof(detail));
            if (rc != 0) {
                fprintf(stderr, "nax %ux%ux%u %s failed (rc=%d): %s\n",
                        m, n, k, case_name, rc, detail);
                failures++;
                continue;
            }
            if (used_path != KIR_HESSIAN_PATH_NAX) {
                fprintf(stderr, "nax %ux%ux%u %s selected unexpected path %d\n",
                        m, n, k, case_name, used_path);
                failures++;
                continue;
            }
            const float nax_err =
                kir_hessian_max_abs_diff(output, reference, c_count);
            const float parity_err =
                kir_hessian_max_abs_diff(output, fallback_output, c_count);
            if (nax_err > tolerance || parity_err > tolerance) {
                fprintf(stderr,
                        "nax %ux%ux%u %s mismatch max_err=%.6g fallback_parity=%.6g\n",
                        m, n, k, case_name, (double)nax_err, (double)parity_err);
                failures++;
                continue;
            }
            printf("nax      %ux%ux%u %-14s max_err=%.3e fallback_parity=%.3e OK\n",
                   m, n, k, case_name, (double)nax_err, (double)parity_err);
        }
    }

    if (failures == 0) {
        kir_hessian_fill_case(m, n, k, 0u, a, b, c_init, reference);
        memcpy(output, c_init, c_count * sizeof(float));
        int used_path = -1;
        detail[0] = '\0';
        int rc = kir_metal_hessian_gemm_with_path(
            msl_path, a, b, output, m, n, k, 0u,
            KIR_HESSIAN_PATH_AUTO, &used_path, detail, sizeof(detail));
        const int expected_auto =
            nax_available ? KIR_HESSIAN_PATH_NAX : KIR_HESSIAN_PATH_FALLBACK;
        if (rc != 0 || used_path != expected_auto) {
            fprintf(stderr, "auto %ux%ux%u failed (rc=%d used=%d expected=%d): %s\n",
                    m, n, k, rc, used_path, expected_auto, detail);
            failures++;
        } else {
            const float auto_err =
                kir_hessian_max_abs_diff(output, reference, c_count);
            if (auto_err > tolerance) {
                fprintf(stderr, "auto %ux%ux%u mismatch max_err=%.6g\n",
                        m, n, k, (double)auto_err);
                failures++;
            } else {
                printf("auto     %ux%ux%u path=%s max_err=%.3e OK\n",
                       m, n, k,
                       used_path == KIR_HESSIAN_PATH_NAX ? "nax" : "fallback",
                       (double)auto_err);
            }
        }
    }

    free(a);
    free(b);
    free(c_init);
    free(reference);
    free(output);
    free(fallback_output);
    return failures;
}

int main(int argc, char **argv) {
    const char *msl_path = argc > 1 ? argv[1] : "kernels/metal/quant/hessian_gemm.metal";

    char detail[256] = {0};
    int nax_available = 0;
    int rc = kir_metal_hessian_nax_status(msl_path, &nax_available, detail, sizeof(detail));
    if (rc != 0) {
        fprintf(stderr, "NAX status failed (rc=%d): %s\n", rc, detail);
        return 1;
    }
    printf("hessian host: msl=%s\n", msl_path);
    printf("hessian host: NAX %s%s%s%s\n",
           nax_available ? "available" : "unavailable",
           detail[0] != '\0' ? " (" : "",
           detail[0] != '\0' ? detail : "",
           detail[0] != '\0' ? ")" : "");

    int failures = 0;
    failures += kir_hessian_run_shape(msl_path, 16u, 16u, 16u, nax_available);
    failures += kir_hessian_run_shape(msl_path, 65u, 33u, 20u, nax_available);

    if (failures != 0) {
        fprintf(stderr, "hessian harness: FAIL (%d failures)\n", failures);
        return 1;
    }
    printf("hessian harness: PASS fallback=8 nax=%s auto=ok\n",
           nax_available ? "8" : "skipped");
    return 0;
}

#endif
