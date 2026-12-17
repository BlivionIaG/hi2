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
#include <stdbool.h>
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

// Descriptor table shared with the Zig/KFD paths. Keep in sync through
// src/quantizer/kir_viterbi_codecs.inc.
#define HIX2_KIR_CODEC(CID, FAM, KS, FB, DELTA, NW, MSL, MK, HIPF, HK) \
    { (uint32_t)(CID), (uint32_t)(KS), (uint32_t)(NW), (uint32_t)(FAM),  \
      (uint32_t)(FB), (uint32_t)(DELTA), MK },
static const BatchCodecSpec kCodecs[] = {
#include "../../src/quantizer/kir_viterbi_codecs.inc"
};
#undef HIX2_KIR_CODEC

static const BatchCodecSpec *codec_find(uint32_t cid) {
    for (size_t i = 0; i < sizeof(kCodecs) / sizeof(kCodecs[0]); i++) {
        if (kCodecs[i].cid == cid) return &kCodecs[i];
    }
    return NULL;
}

typedef struct {
    id<MTLDevice> device;
    id<MTLComputePipelineState> pipeline;
    id<MTLCommandQueue> queue;
    uint32_t cid;
    uint32_t ks;
    uint32_t nw;
    uint32_t fam;
    uint32_t fb;
    uint32_t delta;
    char path[4096];
} BatchCache;

static BatchCache g_cache[64];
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
    // The generic MSL exports one kernel for every family. A generic-path
    // batch is shared by map codecs, so its cid descriptor may name a
    // codec-specific kernel that this library does not contain.
    const char *kernel_name = spec->kernel_name;
    if (strstr(path, "viterbi_u24_generic.metal") != NULL) {
        kernel_name = "kir_metal_viterbi_u24_generic";
    }
    id<MTLFunction> fn = [lib newFunctionWithName:
        [NSString stringWithUTF8String:kernel_name]];
    if (fn == nil) {
        set_error(err, err_cap, [NSString stringWithFormat:@"kernel %s not found",
                                 kernel_name]);
        return NULL;
    }
    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&e];
    if (ps == nil) {
        set_error(err, err_cap, e != nil ? e.localizedDescription : @"failed to create pipeline");
        return NULL;
    }
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    if (queue == nil) {
        set_error(err, err_cap, @"failed to create command queue");
        return NULL;
    }
    // Publish only after every resource exists so a failed lookup leaves no
    // partially initialized cache slot behind.
    BatchCache *c = &g_cache[g_cache_count];
    c->device = dev;
    c->pipeline = ps;
    c->queue = queue;
    c->cid = spec->cid;
    c->ks = spec->ks;
    c->nw = spec->nw;
    c->fam = spec->fam;
    c->fb = spec->fb;
    c->delta = spec->delta;
    memcpy(c->path, path, path_len + 1);
    g_cache_count++;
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
        b = nil;
        return nil;
    }
    if (src != NULL) memcpy(dst, src, bytes);
    else memset(dst, 0, bytes);
    return b;
}

// ---------------------------------------------------------------------------
// Async Metal session: one command buffer and one wait for a full all-preprocess
// plan (preprocess low, preprocess high, encode low, encode high). Outputs are
// copied back to the caller's host slices in kir_metal_session_end. Shared
// buffers stay retained by the session until the command buffer completes.
// ---------------------------------------------------------------------------

#define KIR_SESSION_MAX_BUFFERS 64
#define KIR_SESSION_MAX_COPIES 64
#define KIR_SESSION_MAX_SOURCES 16

typedef struct {
    void *dst;
    size_t bytes;
    int buffer_index;
    bool is_target;
} KirSessionCopy;

typedef struct {
    const void *src_ptr;
    size_t bytes;
    int buffer_index;
} KirSessionSource;

typedef struct {
    bool active;
    id<MTLCommandBuffer> cb;
    id<MTLBuffer> buffers[KIR_SESSION_MAX_BUFFERS];
    size_t buffer_count;
    KirSessionCopy copies[KIR_SESSION_MAX_COPIES];
    size_t copy_count;
    KirSessionSource sources[KIR_SESSION_MAX_SOURCES];
    size_t source_count;
} KirMetalSession;

static KirMetalSession g_session;
static id<MTLCommandQueue> g_session_queue = nil;
static uint64_t g_wait_count = 0;

static void session_clear(void) {
    for (size_t i = 0; i < g_session.buffer_count; i++) {
        g_session.buffers[i] = nil;
    }
    g_session.buffer_count = 0;
    g_session.copy_count = 0;
    g_session.source_count = 0;
    g_session.cb = nil;
    g_session.active = false;
}

static int session_add_buffer(id<MTLBuffer> buf) {
    if (g_session.buffer_count >= KIR_SESSION_MAX_BUFFERS) return -1;
    const int idx = (int)g_session.buffer_count;
    g_session.buffers[g_session.buffer_count++] = buf;
    return idx;
}

static int session_add_copy(void *dst, size_t bytes, int buffer_index,
                            bool is_target) {
    if (g_session.copy_count >= KIR_SESSION_MAX_COPIES) return -1;
    KirSessionCopy *cp = &g_session.copies[g_session.copy_count++];
    cp->dst = dst;
    cp->bytes = bytes;
    cp->buffer_index = buffer_index;
    cp->is_target = is_target;
    return 0;
}

static int session_find_target_buffer(const void *src, size_t bytes) {
    for (size_t i = 0; i < g_session.copy_count; i++) {
        const KirSessionCopy *cp = &g_session.copies[i];
        if (cp->is_target && (const void *)cp->dst == src &&
            cp->bytes == bytes) {
            return cp->buffer_index;
        }
    }
    return -1;
}

static int session_find_mapped_source(const void *src, size_t bytes) {
    for (size_t i = 0; i < g_session.source_count; i++) {
        const KirSessionSource *s = &g_session.sources[i];
        if (s->src_ptr == src && s->bytes == bytes) return s->buffer_index;
    }
    return -1;
}

static int session_record_source(const void *src, size_t bytes, int idx) {
    if (g_session.source_count >= KIR_SESSION_MAX_SOURCES) return -1;
    KirSessionSource *s = &g_session.sources[g_session.source_count++];
    s->src_ptr = src;
    s->bytes = bytes;
    s->buffer_index = idx;
    return 0;
}

int kir_metal_session_begin(char *err, size_t err_cap) {
    if (g_session.active) {
        set_error(err, err_cap, @"Metal session already active");
        return 1;
    }
    @autoreleasepool {
        if (g_session_queue == nil) {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                set_error(err, err_cap, @"no Metal device");
                return 2;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            if (q == nil) {
                set_error(err, err_cap, @"failed to create command queue");
                return 2;
            }
            g_session_queue = q;
        }
        id<MTLCommandBuffer> cb = [g_session_queue commandBuffer];
        if (cb == nil) {
            set_error(err, err_cap, @"failed to create command buffer");
            return 2;
        }
        session_clear();
        g_session.cb = cb;
        g_session.active = true;
    }
    return 0;
}

int kir_metal_session_end(char *err, size_t err_cap) {
    if (!g_session.active) return 0;
    int rc = 0;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = g_session.cb;
        if (cb == nil) {
            set_error(err, err_cap, @"active Metal session has no command buffer");
            rc = 2;
        } else {
            [cb commit];
            [cb waitUntilCompleted];
            g_wait_count++;
            if (cb.status != MTLCommandBufferStatusCompleted) {
                set_error(err, err_cap,
                          cb.error != nil ? cb.error.localizedDescription
                                          : @"command buffer failed");
                rc = 5;
            } else {
                for (size_t i = 0; i < g_session.copy_count; i++) {
                    const KirSessionCopy cp = g_session.copies[i];
                    if (cp.bytes == 0) continue;
                    id<MTLBuffer> b = g_session.buffers[cp.buffer_index];
                    memcpy(cp.dst, [b contents], cp.bytes);
                }
            }
        }
        session_clear();
    }
    return rc;
}

void kir_metal_session_abort(void) {
    @autoreleasepool {
        session_clear();
    }
}

uint64_t kir_metal_wait_count(void) {
    return g_wait_count;
}

void kir_metal_wait_count_reset(void) {
    g_wait_count = 0;
}

static int encode_batch_impl(const char *msl_path,
                             const float *src, uint32_t n_tiles,
                             const BatchCodecSpec *spec,
                             int8_t *q, uint32_t *words,
                             char *err, size_t err_cap) {
    @autoreleasepool {
        BatchCache *c = cache_get(msl_path, spec, err, err_cap);
        if (c == NULL) {
            if (g_session.active) session_clear();
            return 2;
        }
        const bool in_session = g_session.active;

        const uint32_t nw = spec->nw;
        const size_t src_bytes = (size_t)n_tiles * 256u * sizeof(float);
        const size_t q_bytes = (size_t)n_tiles * 256u;
        const size_t w_bytes = (size_t)n_tiles * nw * sizeof(uint32_t);

        id<MTLBuffer> bs = nil;
        if (in_session) {
            const int found = session_find_target_buffer(src, src_bytes);
            if (found >= 0) bs = g_session.buffers[found];
        }
        if (bs == nil) {
            bs = shared_buffer(c->device, src_bytes, src, err, err_cap);
            if (bs == nil) {
                if (in_session) session_clear();
                return 3;
            }
            if (in_session && session_add_buffer(bs) < 0) {
                set_error(err, err_cap, @"Metal session buffer table is full");
                session_clear();
                return 3;
            }
        }
        id<MTLBuffer> bq = shared_buffer(c->device, q_bytes, NULL, err, err_cap);
        if (bq == nil) {
            if (in_session) session_clear();
            return 3;
        }
        id<MTLBuffer> bw = shared_buffer(c->device, w_bytes, NULL, err, err_cap);
        if (bw == nil) {
            if (in_session) session_clear();
            return 3;
        }

        id<MTLCommandBuffer> cb = in_session ? g_session.cb : [c->queue commandBuffer];
        if (cb == nil) {
            set_error(err, err_cap, @"failed to create command buffer");
            if (in_session) session_clear();
            return 4;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            set_error(err, err_cap, @"failed to create compute encoder");
            if (in_session) session_clear();
            return 4;
        }
        [enc setComputePipelineState:c->pipeline];
        [enc setBuffer:bs offset:0 atIndex:0];
        [enc setBuffer:bq offset:0 atIndex:1];
        [enc setBuffer:bw offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(n_tiles, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        if (in_session) {
            const int iq = session_add_buffer(bq);
            const int iw = session_add_buffer(bw);
            if (iq < 0 || iw < 0 ||
                session_add_copy(q, q_bytes, iq, false) != 0 ||
                session_add_copy(words, w_bytes, iw, false) != 0) {
                set_error(err, err_cap, @"Metal session table is full");
                session_clear();
                return 3;
            }
            return 0;
        }
        [cb commit];
        [cb waitUntilCompleted];
        g_wait_count++;
        if (cb.status != MTLCommandBufferStatusCompleted) {
            set_error(err, err_cap, cb.error != nil ? cb.error.localizedDescription : @"command buffer failed");
            return 5;
        }
        memcpy(q, [bq contents], q_bytes);
        memcpy(words, [bw contents], w_bytes);
    }
    return 0;
}

static int kir_metal_preprocess_rows_impl(const char *msl_path,
                                          const float *src,
                                          const uint32_t *row_map,
                                          uint32_t src_rows,
                                          uint32_t rows,
                                          uint32_t cols,
                                          float sigma_c,
                                          uint32_t blk_k,
                                          float *targets,
                                          float *row_scale,
                                          void *blk_scale,
                                          char *error_buf,
                                          size_t error_cap);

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
    return kir_metal_preprocess_rows_impl(msl_path, src, NULL, rows, rows, cols,
                                          sigma_c, blk_k, targets, row_scale,
                                          blk_scale, error_buf, error_cap);
}

int kir_metal_preprocess_rows_mapped(const char *msl_path,
                                     const float *src,
                                     uint32_t src_rows,
                                     const uint32_t *row_map,
                                     uint32_t rows,
                                     uint32_t cols,
                                     float sigma_c,
                                     uint32_t blk_k,
                                     float *targets,
                                     float *row_scale,
                                     void *blk_scale,
                                     char *error_buf,
                                     size_t error_cap) {
    if (row_map == NULL) {
        set_error(error_buf, error_cap, @"mapped preprocess requires a row map");
        return 1;
    }
    return kir_metal_preprocess_rows_impl(msl_path, src, row_map, src_rows, rows, cols,
                                          sigma_c, blk_k, targets, row_scale,
                                          blk_scale, error_buf, error_cap);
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
    id<MTLCommandQueue> queue;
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
    MTLCompileOptions *compile_opts = [MTLCompileOptions new];
    if (@available(macOS 15.0, *)) {
        compile_opts.mathMode = MTLMathModeSafe;
        compile_opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    } else {
        compile_opts.fastMathEnabled = NO;
    }
    id<MTLLibrary> lib = [dev newLibraryWithSource:body options:compile_opts error:&e];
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
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    if (queue == nil) {
        set_error(err, err_cap, @"failed to create command queue");
        return NULL;
    }
    // Publish only after every resource exists so a failed lookup leaves no
    // partially initialized cache slot behind.
    PreprocessCache *c = &g_pre_cache[g_pre_cache_count];
    c->device = dev;
    c->pipeline = ps;
    c->queue = queue;
    memcpy(c->path, path, path_len + 1);
    g_pre_cache_count++;
    return c;
}

static int kir_metal_preprocess_rows_impl(const char *msl_path,
                                          const float *src,
                                          const uint32_t *row_map,
                                          uint32_t src_rows,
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
    if (src_rows == 0u) {
        set_error(error_buf, error_cap, @"invalid preprocess source rows");
        return 1;
    }
    if (row_map == NULL && src_rows != rows) {
        set_error(error_buf, error_cap, @"invalid preprocess source rows");
        return 1;
    }
    if (row_map != NULL) {
        for (uint32_t r = 0u; r < rows; r++) {
            if (row_map[r] >= src_rows) {
                set_error(error_buf, error_cap, @"invalid preprocess row map");
                return 1;
            }
        }
    }
    const uint64_t src_elems = (uint64_t)src_rows * (uint64_t)cols;
    if (src_elems > (uint64_t)SIZE_MAX / sizeof(float)) {
        set_error(error_buf, error_cap, @"preprocess source overflow");
        return 1;
    }
    const size_t src_bytes = (size_t)src_elems * sizeof(float);
    const size_t target_bytes = (size_t)n_elems * sizeof(float);
    const size_t scale_bytes = (size_t)rows * sizeof(float);
    const size_t blk_bytes = n_blk != 0u
        ? (size_t)n_blk_elems * sizeof(uint16_t) : 2u;

    @autoreleasepool {
        PreprocessCache *c = preprocess_cache_get(msl_path, error_buf, error_cap);
        if (c == NULL) {
            if (g_session.active) session_clear();
            return 2;
        }
        const bool in_session = g_session.active;

        id<MTLBuffer> bsrc = nil;
        if (in_session && row_map != NULL) {
            const int cached = session_find_mapped_source(src, src_bytes);
            if (cached >= 0) bsrc = g_session.buffers[cached];
        }
        if (bsrc == nil) {
            bsrc = shared_buffer(c->device, src_bytes, src, error_buf, error_cap);
            if (bsrc == nil) {
                if (in_session) session_clear();
                return 3;
            }
            if (in_session) {
                const int src_idx = session_add_buffer(bsrc);
                if (src_idx < 0 ||
                    (row_map != NULL &&
                     session_record_source(src, src_bytes, src_idx) != 0)) {
                    set_error(error_buf, error_cap,
                              @"Metal session source table is full");
                    session_clear();
                    return 3;
                }
            }
        }
        id<MTLBuffer> bdst = shared_buffer(c->device, target_bytes, NULL, error_buf, error_cap);
        if (bdst == nil) {
            if (in_session) session_clear();
            return 3;
        }
        id<MTLBuffer> brs = shared_buffer(c->device, scale_bytes, NULL, error_buf, error_cap);
        if (brs == nil) {
            if (in_session) session_clear();
            return 3;
        }
        id<MTLBuffer> bblk = shared_buffer(c->device, blk_bytes, NULL, error_buf, error_cap);
        if (bblk == nil) {
            if (in_session) session_clear();
            return 3;
        }
        // Keep bmap alive for the whole @autoreleasepool scope. Under ARC a
        // block-scoped buffer would be released before commit/wait, leaving
        // the kernel's row_map binding dangling (M5U mapped-parity failure).
        id<MTLBuffer> bmap = nil;
        if (row_map != NULL) {
            bmap = shared_buffer(c->device, (size_t)rows * sizeof(uint32_t),
                                 row_map, error_buf, error_cap);
            if (bmap == nil) {
                if (in_session) session_clear();
                return 3;
            }
        }
        int dst_idx = -1;
        int rs_idx = -1;
        int blk_idx = -1;
        if (in_session) {
            dst_idx = session_add_buffer(bdst);
            rs_idx = session_add_buffer(brs);
            blk_idx = session_add_buffer(bblk);
            const int map_idx = bmap != nil ? session_add_buffer(bmap) : -1;
            if (dst_idx < 0 || rs_idx < 0 || blk_idx < 0 ||
                (bmap != nil && map_idx < 0)) {
                set_error(error_buf, error_cap, @"Metal session buffer table is full");
                session_clear();
                return 3;
            }
        }

        id<MTLCommandBuffer> cb = in_session ? g_session.cb : [c->queue commandBuffer];
        if (cb == nil) {
            set_error(error_buf, error_cap, @"failed to create command buffer");
            if (in_session) session_clear();
            return 4;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            set_error(error_buf, error_cap, @"failed to create compute encoder");
            if (in_session) session_clear();
            return 4;
        }
        PreprocessRowsParams params = { rows, cols, blk_k, n_blk, sigma_c,
                                        row_map != NULL ? 1u : 0u };
        [enc setComputePipelineState:c->pipeline];
        [enc setBuffer:bsrc offset:0 atIndex:0];
        [enc setBuffer:bdst offset:0 atIndex:1];
        [enc setBuffer:brs offset:0 atIndex:2];
        [enc setBuffer:bblk offset:0 atIndex:3];
        [enc setBytes:&params length:sizeof(params) atIndex:4];
        if (bmap != nil) {
            [enc setBuffer:bmap offset:0 atIndex:5];
        } else {
            uint32_t dummy_row_map = 0u;
            [enc setBytes:&dummy_row_map length:sizeof(dummy_row_map) atIndex:5];
        }
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        if (in_session) {
            if (session_add_copy(targets, target_bytes, dst_idx, true) != 0 ||
                session_add_copy(row_scale, scale_bytes, rs_idx, false) != 0 ||
                (n_blk != 0u &&
                 session_add_copy(blk_scale,
                                  (size_t)n_blk_elems * sizeof(uint16_t),
                                  blk_idx, false) != 0)) {
                set_error(error_buf, error_cap, @"Metal session copy table is full");
                session_clear();
                return 3;
            }
            return 0;
        }
        [cb commit];
        [cb waitUntilCompleted];
        g_wait_count++;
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
