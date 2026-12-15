// HIX2-KIR-METAL batch Viterbi ABI for the Zig quantizer (no Python runtime).
// C/Objective-C only: compiles the u24 MSL once per codec configuration,
// dispatches one threadgroup per 16x16 tile, and copies q/words back to shared
// host buffers.
//
// int kir_metal_encode_batch(const char *msl_path,
//                            const float *src,      // n_tiles*256
//                            uint32_t n_tiles,
//                            uint32_t ks,           // 10, 12 or 7 (legacy)
//                            uint32_t nw,           // 20, 24 or 22
//                            int8_t *q,             // n_tiles*256
//                            uint32_t *words,       // n_tiles*nw
//                            char *error_buf,
//                            size_t error_cap);
//
// int kir_metal_encode_batch_codec(const char *msl_path,
//                                  const float *src,   // n_tiles*256
//                                  uint32_t n_tiles,
//                                  uint32_t cid,
//                                  int8_t *q,          // n_tiles*256
//                                  uint32_t *words,    // n_tiles*nw
//                                  char *error_buf,
//                                  size_t error_cap);
//
// Optional raw-row preprocess entry point (one dispatch per matrix strip):
//
// Benchmark note (Apple M4 Pro, synthetic 7680x2048 f32, 2.75 bpw cid 5,
// blk_k=0, QAD off, ReleaseFast; median of 3 quantize-tensor runs):
//   before: CPU rot1d/RMS + Metal Viterbi -> 5.95 s wall / 0.72 s user
//   after:  kir_metal_preprocess_rows + Metal Viterbi -> 5.40 s wall / 0.20 s user
//   (~17 ms warm preprocess dispatch including shared-buffer copies).
//
// int kir_metal_preprocess_rows(const char *msl_path,
//                               const float *src,    // rows*cols raw f32 rows
//                               uint32_t rows,
//                               uint32_t cols,       // multiple of 128
//                               float sigma_c,
//                               uint32_t blk_k,      // 0 or multiple of 128 dividing cols
//                               float *targets,      // rows*cols, 16x16 tile-major
//                               float *row_scale,    // rows
//                               void *blk_scale,     // optional f16 bits [rows,n_blk]
//                               char *error_buf,
//                               size_t error_cap);
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>

#include <stdint.h>
#include <stddef.h>
#include <string.h>

static void set_error(char *buf, size_t cap, NSString *msg) {
    if (buf == NULL || cap == 0) return;
    const char *s = msg != nil ? [msg UTF8String] : "unknown Metal error";
    if (s == NULL) s = "unknown Metal error";
    size_t n = strlen(s);
    if (n >= cap) n = cap - 1;
    memcpy(buf, s, n);
    buf[n] = 0;
}

typedef struct {
    uint32_t cid;
    uint32_t ks;
    uint32_t nw;
    uint32_t fam;
    uint32_t fb;
    uint32_t delta;
    const char *kernel_name;
} BatchCodecSpec;

static const BatchCodecSpec kCodecs[] = {
    { 2u, 10u, 20u, 0u, 0u, 0u, "kir_metal_viterbi_u24_k2p5" },
    { 5u, 7u, 22u, 0u, 1u, 4u, "kir_metal_viterbi_u24_f1_k2p75" },
    { 8u, 12u, 24u, 0u, 0u, 0u, "kir_metal_viterbi_u24_k2p5" },
    { 11u, 6u, 28u, 1u, 2u, 3u, "kir_metal_viterbi_u24_generic" },
    { 12u, 6u, 28u, 1u, 2u, 4u, "kir_metal_viterbi_u24_generic" },
    { 15u, 7u, 22u, 3u, 1u, 16u, "kir_metal_viterbi_u24_generic" },
};

static const BatchCodecSpec *codec_find(uint32_t cid) {
    for (size_t i = 0; i < sizeof(kCodecs) / sizeof(kCodecs[0]); i++) {
        if (kCodecs[i].cid == cid) return &kCodecs[i];
    }
    return NULL;
}

typedef struct {
    id<MTLDevice> device;
    id<MTLComputePipelineState> pipeline;
    uint32_t cid;
    uint32_t ks;
    uint32_t nw;
    uint32_t fam;
    uint32_t fb;
    uint32_t delta;
    char path[4096];
} BatchCache;

static BatchCache g_cache[16];
static size_t g_cache_count = 0;

static BatchCache *cache_get(const char *path, const BatchCodecSpec *spec,
                             char *err, size_t err_cap) {
    for (size_t i = 0; i < g_cache_count; i++) {
        BatchCache *c = &g_cache[i];
        if (c->cid == spec->cid && c->ks == spec->ks && c->nw == spec->nw &&
            c->fam == spec->fam && c->fb == spec->fb &&
            c->delta == spec->delta && strcmp(c->path, path) == 0) {
            return c;
        }
    }
    if (g_cache_count >= sizeof(g_cache) / sizeof(g_cache[0])) {
        set_error(err, err_cap, @"Metal batch cache is full");
        return NULL;
    }
    const size_t path_len = strlen(path);
    if (path_len >= sizeof(g_cache[0].path)) {
        set_error(err, err_cap, @"Metal batch MSL path is too long");
        return NULL;
    }

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (dev == nil) {
        set_error(err, err_cap, @"no Metal device");
        return NULL;
    }

    NSError *e = nil;
    NSString *p = [NSString stringWithUTF8String:path];
    NSString *body = [NSString stringWithContentsOfFile:p encoding:NSUTF8StringEncoding error:&e];
    if (body == nil) {
        set_error(err, err_cap, e != nil ? e.localizedDescription : @"failed to read MSL");
        return NULL;
    }
    NSString *source = [NSString stringWithFormat:
        @"#define KIR_KS %uu\n#define KIR_NW %uu\n#define KIR_FAM %uu\n#define KIR_FB %uu\n#define KIR_DELTA %uu\n%@",
        spec->ks, spec->nw, spec->fam, spec->fb, spec->delta, body];
    id<MTLLibrary> lib = [dev newLibraryWithSource:source options:nil error:&e];
    if (lib == nil) {
        set_error(err, err_cap, e != nil ? e.localizedDescription : @"failed to compile MSL");
        return NULL;
    }
    id<MTLFunction> fn = [lib newFunctionWithName:
        [NSString stringWithUTF8String:spec->kernel_name]];
    if (fn == nil) {
        set_error(err, err_cap, [NSString stringWithFormat:@"kernel %s not found",
                                 spec->kernel_name]);
        return NULL;
    }
    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&e];
    if (ps == nil) {
        set_error(err, err_cap, e != nil ? e.localizedDescription : @"failed to create pipeline");
        return NULL;
    }
    BatchCache *c = &g_cache[g_cache_count++];
    c->device = dev;
    c->pipeline = ps;
    c->cid = spec->cid;
    c->ks = spec->ks;
    c->nw = spec->nw;
    c->fam = spec->fam;
    c->fb = spec->fb;
    c->delta = spec->delta;
    memcpy(c->path, path, path_len + 1);
    return c;
}

static id<MTLBuffer> shared_buffer(id<MTLDevice> dev, size_t bytes,
                                   const void *src, char *err, size_t err_cap) {
    id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (b == nil) {
        set_error(err, err_cap, @"failed to allocate shared Metal buffer");
        return nil;
    }
    void *dst = [b contents];
    if (dst == NULL) {
        set_error(err, err_cap, @"shared Metal buffer has no host pointer");
        return nil;
    }
    if (src != NULL) memcpy(dst, src, bytes);
    else memset(dst, 0, bytes);
    return b;
}

static int encode_batch_impl(const char *msl_path,
                             const float *src, uint32_t n_tiles,
                             const BatchCodecSpec *spec,
                             int8_t *q, uint32_t *words,
                             char *err, size_t err_cap) {
    @autoreleasepool {
        BatchCache *c = cache_get(msl_path, spec, err, err_cap);
        if (c == NULL) return 2;

        const uint32_t nw = spec->nw;
        const size_t src_bytes = (size_t)n_tiles * 256u * sizeof(float);
        const size_t q_bytes = (size_t)n_tiles * 256u;
        const size_t w_bytes = (size_t)n_tiles * nw * sizeof(uint32_t);

        id<MTLBuffer> bs = shared_buffer(c->device, src_bytes, src, err, err_cap);
        if (bs == nil) return 3;
        id<MTLBuffer> bq = shared_buffer(c->device, q_bytes, NULL, err, err_cap);
        if (bq == nil) return 3;
        id<MTLBuffer> bw = shared_buffer(c->device, w_bytes, NULL, err, err_cap);
        if (bw == nil) return 3;

        id<MTLCommandQueue> queue = [c->device newCommandQueue];
        if (queue == nil) {
            set_error(err, err_cap, @"failed to create command queue");
            return 4;
        }
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:c->pipeline];
        [enc setBuffer:bs offset:0 atIndex:0];
        [enc setBuffer:bq offset:0 atIndex:1];
        [enc setBuffer:bw offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(n_tiles, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            set_error(err, err_cap, cb.error != nil ? cb.error.localizedDescription : @"command buffer failed");
            return 5;
        }
        memcpy(q, [bq contents], q_bytes);
        memcpy(words, [bw contents], w_bytes);
    }
    return 0;
}

int kir_metal_encode_batch_codec(const char *msl_path,
                                 const float *src, uint32_t n_tiles,
                                 uint32_t cid,
                                 int8_t *q, uint32_t *words,
                                 char *err, size_t err_cap) {
    if (msl_path == NULL || src == NULL || q == NULL || words == NULL ||
        n_tiles == 0u) {
        set_error(err, err_cap, @"invalid batch arguments");
        return 1;
    }
    const BatchCodecSpec *spec = codec_find(cid);
    if (spec == NULL) {
        set_error(err, err_cap,
                  [NSString stringWithFormat:@"unsupported batch codec cid %u", cid]);
        return 1;
    }
    return encode_batch_impl(msl_path, src, n_tiles, spec, q, words, err, err_cap);
}

int kir_metal_encode_batch(const char *msl_path,
                           const float *src, uint32_t n_tiles,
                           uint32_t ks, uint32_t nw,
                           int8_t *q, uint32_t *words,
                           char *err, size_t err_cap) {
    uint32_t cid = 0u;
    if (ks == 10u && nw == 20u) cid = 2u;
    else if (ks == 12u && nw == 24u) cid = 8u;
    else if (ks == 7u && nw == 22u) cid = 5u;
    else {
        set_error(err, err_cap, @"invalid batch arguments");
        return 1;
    }
    return kir_metal_encode_batch_codec(msl_path, src, n_tiles, cid, q, words, err, err_cap);
}

// Must match kernels/metal/quant/preprocess_rows.metal.
typedef struct {
    uint32_t rows;
    uint32_t cols;
    uint32_t blk_k;
    uint32_t n_blk;
    float sigma_c;
    uint32_t reserved;
} PreprocessRowsParams;

_Static_assert(sizeof(PreprocessRowsParams) == 24,
               "PreprocessRowsParams must match the MSL constant buffer layout");

typedef struct {
    id<MTLDevice> device;
    id<MTLComputePipelineState> pipeline;
    char path[4096];
} PreprocessCache;

static PreprocessCache g_pre_cache[8];
static size_t g_pre_cache_count = 0;

static PreprocessCache *preprocess_cache_get(const char *path,
                                             char *err, size_t err_cap) {
    for (size_t i = 0; i < g_pre_cache_count; i++) {
        if (strcmp(g_pre_cache[i].path, path) == 0) return &g_pre_cache[i];
    }
    if (g_pre_cache_count >= sizeof(g_pre_cache) / sizeof(g_pre_cache[0])) {
        set_error(err, err_cap, @"Metal preprocess cache is full");
        return NULL;
    }
    const size_t path_len = strlen(path);
    if (path_len >= sizeof(g_pre_cache[0].path)) {
        set_error(err, err_cap, @"Metal preprocess MSL path is too long");
        return NULL;
    }

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (dev == nil) {
        set_error(err, err_cap, @"no Metal device");
        return NULL;
    }

    NSError *e = nil;
    NSString *p = [NSString stringWithUTF8String:path];
    if (p == nil) {
        set_error(err, err_cap, @"invalid Metal preprocess MSL path");
        return NULL;
    }
    NSString *body = [NSString stringWithContentsOfFile:p
                                               encoding:NSUTF8StringEncoding
                                                  error:&e];
    if (body == nil) {
        set_error(err, err_cap, e != nil ? e.localizedDescription : @"failed to read MSL");
        return NULL;
    }
    id<MTLLibrary> lib = [dev newLibraryWithSource:body options:nil error:&e];
    if (lib == nil) {
        set_error(err, err_cap, e != nil ? e.localizedDescription : @"failed to compile MSL");
        return NULL;
    }
    id<MTLFunction> fn = [lib newFunctionWithName:@"kir_metal_preprocess_rows"];
    if (fn == nil) {
        set_error(err, err_cap, @"kernel kir_metal_preprocess_rows not found");
        return NULL;
    }
    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&e];
    if (ps == nil) {
        set_error(err, err_cap, e != nil ? e.localizedDescription : @"failed to create pipeline");
        return NULL;
    }
    PreprocessCache *c = &g_pre_cache[g_pre_cache_count++];
    c->device = dev;
    c->pipeline = ps;
    memcpy(c->path, path, path_len + 1);
    return c;
}

int kir_metal_preprocess_rows(const char *msl_path,
                              const float *src,
                              uint32_t rows,
                              uint32_t cols,
                              float sigma_c,
                              uint32_t blk_k,
                              float *targets,
                              float *row_scale,
                              void *blk_scale,
                              char *error_buf,
                              size_t error_cap) {
    if (msl_path == NULL || src == NULL || targets == NULL ||
        row_scale == NULL || rows == 0u || cols == 0u ||
        (rows % 16u) != 0u || (cols % 128u) != 0u) {
        set_error(error_buf, error_cap, @"invalid preprocess arguments");
        return 1;
    }
    uint32_t n_blk = 0u;
    if (blk_k != 0u) {
        if ((blk_k % 128u) != 0u || (cols % blk_k) != 0u ||
            blk_scale == NULL) {
            set_error(error_buf, error_cap, @"invalid preprocess block size");
            return 1;
        }
        n_blk = cols / blk_k;
    }
    const uint64_t n_elems = (uint64_t)rows * (uint64_t)cols;
    const uint64_t n_blk_elems = (uint64_t)rows * (uint64_t)n_blk;
    if (n_elems > (uint64_t)SIZE_MAX / sizeof(float) ||
        n_blk_elems > (uint64_t)SIZE_MAX / sizeof(uint16_t)) {
        set_error(error_buf, error_cap, @"preprocess dimensions overflow");
        return 1;
    }
    const size_t src_bytes = (size_t)n_elems * sizeof(float);
    const size_t target_bytes = src_bytes;
    const size_t scale_bytes = (size_t)rows * sizeof(float);
    const size_t blk_bytes = n_blk != 0u
        ? (size_t)n_blk_elems * sizeof(uint16_t) : 2u;

    @autoreleasepool {
        PreprocessCache *c = preprocess_cache_get(msl_path, error_buf, error_cap);
        if (c == NULL) return 2;

        id<MTLBuffer> bsrc = shared_buffer(c->device, src_bytes, src, error_buf, error_cap);
        if (bsrc == nil) return 3;
        id<MTLBuffer> bdst = shared_buffer(c->device, target_bytes, NULL, error_buf, error_cap);
        if (bdst == nil) return 3;
        id<MTLBuffer> brs = shared_buffer(c->device, scale_bytes, NULL, error_buf, error_cap);
        if (brs == nil) return 3;
        id<MTLBuffer> bblk = shared_buffer(c->device, blk_bytes, NULL, error_buf, error_cap);
        if (bblk == nil) return 3;

        id<MTLCommandQueue> queue = [c->device newCommandQueue];
        if (queue == nil) {
            set_error(error_buf, error_cap, @"failed to create command queue");
            return 4;
        }
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        PreprocessRowsParams params = { rows, cols, blk_k, n_blk, sigma_c, 0u };
        [enc setComputePipelineState:c->pipeline];
        [enc setBuffer:bsrc offset:0 atIndex:0];
        [enc setBuffer:bdst offset:0 atIndex:1];
        [enc setBuffer:brs offset:0 atIndex:2];
        [enc setBuffer:bblk offset:0 atIndex:3];
        [enc setBytes:&params length:sizeof(params) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            set_error(error_buf, error_cap,
                      cb.error != nil ? cb.error.localizedDescription
                                      : @"preprocess command buffer failed");
            return 5;
        }
        memcpy(targets, [bdst contents], target_bytes);
        memcpy(row_scale, [brs contents], scale_bytes);
        if (n_blk != 0u) {
            memcpy(blk_scale, [bblk contents],
                   (size_t)n_blk_elems * sizeof(uint16_t));
        }
    }
    return 0;
}
