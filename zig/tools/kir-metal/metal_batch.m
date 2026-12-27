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
// Host resources: one MTLDevice and one MTLCommandQueue per process, shared
// by every pipeline (pipelines are still cached per MSL path and codec).
// Shared MTLBuffers come from a bounded persistent pool instead of a fresh,
// zero-filled allocation per call; HI2_METAL_POOL_MB caps the idle bytes the
// pool keeps (default 2048). HI2_METAL_TRACE=1 prints per-command-buffer GPU
// and wait times to stderr.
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
#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>
#include <stdatomic.h>

#include "msl_include.h"

static pthread_mutex_t g_metal_lock = PTHREAD_MUTEX_INITIALIZER;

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

static const BatchCodecSpec kV7MxfpCodecs[] = {
    { 41u, 8u, 16u, 9u, 0u, 0u, "viterbi_u24_generic.metal" },
    { 42u, 12u, 24u, 9u, 0u, 0u, "viterbi_u24_generic.metal" },
};

static const BatchCodecSpec *codec_find(uint32_t cid) {
    for (size_t i = 0; i < sizeof(kCodecs) / sizeof(kCodecs[0]); i++) {
        if (kCodecs[i].cid == cid) return &kCodecs[i];
    }
    for (size_t i = 0; i < sizeof(kV7MxfpCodecs) / sizeof(kV7MxfpCodecs[0]); i++) {
        if (kV7MxfpCodecs[i].cid == cid) return &kV7MxfpCodecs[i];
    }
    return NULL;
}

// ---------------------------------------------------------------------------
// Process-wide Metal context: one device and a ring of independent command
// queues (session and preprocess stay pinned to g_queues[0]).
// ---------------------------------------------------------------------------

#define KIR_NUM_QUEUES 8u

static id<MTLDevice> g_device = nil;
static id<MTLCommandQueue> g_queues[KIR_NUM_QUEUES];
static _Atomic uint32_t g_queue_rr = 0u;

static bool metal_context(char *err, size_t err_cap) {
    if (g_device != nil && g_queues[0] != nil) return true;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (dev == nil) {
        set_error(err, err_cap, @"no Metal device");
        return false;
    }
    id<MTLCommandQueue> queues[KIR_NUM_QUEUES];
    for (uint32_t i = 0u; i < KIR_NUM_QUEUES; i++) {
        queues[i] = [dev newCommandQueue];
        if (queues[i] == nil) {
            set_error(err, err_cap, @"failed to create command queue");
            return false;
        }
    }
    g_device = dev;
    for (uint32_t i = 0u; i < KIR_NUM_QUEUES; i++) g_queues[i] = queues[i];
    return true;
}

static id<MTLCommandQueue> next_batch_queue(void) {
    const uint32_t idx = atomic_fetch_add_explicit(&g_queue_rr, 1u, memory_order_relaxed);
    return g_queues[idx % KIR_NUM_QUEUES];
}

static int g_trace = -1;

static bool metal_trace(void) {
    if (g_trace < 0) {
        const char *v = getenv("HI2_METAL_TRACE");
        g_trace = (v != NULL && v[0] != 0 && strcmp(v, "0") != 0) ? 1 : 0;
    }
    return g_trace == 1;
}

static void trace_cb(const char *what, id<MTLCommandBuffer> cb, double wait_s) {
    if (!metal_trace()) return;
    fprintf(stderr, "metal-trace %s gpu_ms=%.3f wait_ms=%.3f\n", what,
            (cb.GPUEndTime - cb.GPUStartTime) * 1e3, wait_s * 1e3);
}

// ---------------------------------------------------------------------------
// Persistent shared-buffer pool. A slot is busy from acquire until the
// command buffer that uses it has completed (or was never committed).
// Contents of a reused buffer are not cleared: every caller either uploads
// all of it or uses it only as a kernel output that the kernel fully writes
// (every Viterbi kernel writes all 0..NW-1 words unconditionally per tile).
// ---------------------------------------------------------------------------

#define KIR_POOL_SLOTS 256
#define KIR_POOL_ALIGN ((size_t)1 << 16)

typedef struct {
    id<MTLBuffer> buf;
    size_t cap;
    bool busy;
} KirPoolSlot;

static KirPoolSlot g_pool[KIR_POOL_SLOTS];
static size_t g_pool_budget = 0;

static size_t pool_budget(void) {
    if (g_pool_budget == 0) {
        size_t mb = 2048;
        const char *v = getenv("HI2_METAL_POOL_MB");
        if (v != NULL && v[0] != 0) {
            char *end = NULL;
            const unsigned long long x = strtoull(v, &end, 10);
            if (end != v) mb = (size_t)x;
        }
        g_pool_budget = mb * ((size_t)1 << 20);
        if (g_pool_budget == 0) g_pool_budget = 1; // 0 MB: keep nothing idle
    }
    return g_pool_budget;
}

// Drop idle buffers, largest first, until idle bytes fit the budget.
static void pool_trim(void) {
    const size_t budget = pool_budget();
    for (;;) {
        size_t idle = 0;
        int largest = -1;
        for (int i = 0; i < KIR_POOL_SLOTS; i++) {
            if (g_pool[i].buf == nil || g_pool[i].busy) continue;
            idle += g_pool[i].cap;
            if (largest < 0 || g_pool[i].cap > g_pool[largest].cap) largest = i;
        }
        if (idle <= budget || largest < 0) return;
        g_pool[largest].buf = nil;
        g_pool[largest].cap = 0;
    }
}

// Returns a buffer of at least `bytes` (contents unspecified) marked busy.
// Reuses the smallest idle buffer that fits without wasting more than half
// of it; otherwise allocates. When every slot is busy the buffer is still
// returned but is not pooled (ARC frees it with its last reference).
static id<MTLBuffer> pool_acquire(size_t bytes, char *err, size_t err_cap) {
    if (bytes == 0) bytes = 1;
    int best = -1;
    for (int i = 0; i < KIR_POOL_SLOTS; i++) {
        const KirPoolSlot *sl = &g_pool[i];
        if (sl->buf == nil || sl->busy || sl->cap < bytes) continue;
        if (sl->cap / 2 > bytes && sl->cap - bytes > KIR_POOL_ALIGN) continue;
        if (best < 0 || sl->cap < g_pool[best].cap) best = i;
    }
    if (best >= 0) {
        g_pool[best].busy = true;
        return g_pool[best].buf;
    }
    const size_t cap = (bytes + KIR_POOL_ALIGN - 1) & ~(KIR_POOL_ALIGN - 1);
    id<MTLBuffer> b = [g_device newBufferWithLength:cap options:MTLResourceStorageModeShared];
    if (b == nil || [b contents] == NULL) {
        set_error(err, err_cap, @"failed to allocate shared Metal buffer");
        return nil;
    }
    int slot = -1;
    for (int i = 0; i < KIR_POOL_SLOTS; i++) {
        if (g_pool[i].buf == nil) {
            slot = i;
            break;
        }
    }
    if (slot < 0) {
        // Evict the largest idle buffer to make room.
        for (int i = 0; i < KIR_POOL_SLOTS; i++) {
            if (g_pool[i].busy) continue;
            if (slot < 0 || g_pool[i].cap > g_pool[slot].cap) slot = i;
        }
    }
    if (slot >= 0) {
        g_pool[slot].buf = b;
        g_pool[slot].cap = cap;
        g_pool[slot].busy = true;
    }
    return b;
}

static void pool_release(id<MTLBuffer> b) {
    if (b == nil) return;
    for (int i = 0; i < KIR_POOL_SLOTS; i++) {
        if (g_pool[i].buf == b) {
            g_pool[i].busy = false;
            return;
        }
    }
}

// Acquire and fill: copy `src`, or zero when `zero` is set, else leave as is.
static id<MTLBuffer> shared_buffer(size_t bytes, const void *src, bool zero,
                                   char *err, size_t err_cap) {
    id<MTLBuffer> b = pool_acquire(bytes, err, err_cap);
    if (b == nil) return nil;
    void *dst = [b contents];
    if (src != NULL) memcpy(dst, src, bytes);
    else if (zero) memset(dst, 0, bytes);
    return b;
}

// Buffers held by one non-session call, released after its wait.
#define KIR_CALL_MAX_BUFFERS 8

typedef struct {
    id<MTLBuffer> bufs[KIR_CALL_MAX_BUFFERS];
    size_t n;
} KirCallBuffers;

static void call_hold(KirCallBuffers *cb, id<MTLBuffer> b) {
    if (b != nil && cb->n < KIR_CALL_MAX_BUFFERS) cb->bufs[cb->n++] = b;
}

static void call_release(KirCallBuffers *cb) {
    for (size_t i = 0; i < cb->n; i++) {
        pool_release(cb->bufs[i]);
        cb->bufs[i] = nil;
    }
    cb->n = 0;
    pool_trim();
}

typedef struct {
    id<MTLComputePipelineState> pipeline;
    uint32_t cid;
    uint32_t ks;
    uint32_t nw;
    uint32_t fam;
    uint32_t fb;
    uint32_t delta;
    uint32_t beam;
    uint32_t ht_n;
    uint32_t nsg;
    bool simd32;
    bool weighted;
    char path[4096];
} BatchCache;

static BatchCache g_cache[128];
static size_t g_cache_count = 0;

static bool g_beam_initialized = false;
static uint32_t g_beam_cands = 512u;
static bool g_exact_legacy = false;

static uint32_t normalize_beam_cands(uint32_t beam_cands) {
    if (beam_cands <= 128u) return 128u;
    if (beam_cands <= 256u) return 256u;
    return 512u;
}

void kir_metal_set_beam_mode(uint32_t beam_cands, bool exact_legacy) {
    g_beam_initialized = true;
    g_beam_cands = exact_legacy ? 512u : normalize_beam_cands(beam_cands);
    g_exact_legacy = exact_legacy;
}

static void resolve_beam_mode(uint32_t *beam_cands_out, bool *exact_legacy_out) {
    if (!g_beam_initialized) {
        const char *ex = getenv("HI2_METAL_EXACT_BEAM");
        const char *bm = getenv("HI2_METAL_BEAM");
        g_exact_legacy = (ex != NULL && ex[0] != 0 && strcmp(ex, "0") != 0 &&
                          strcasecmp(ex, "false") != 0);
        if (bm != NULL && bm[0] != 0 && !g_exact_legacy) {
            char *end = NULL;
            const unsigned long long x = strtoull(bm, &end, 10);
            if (end != bm && x > 0) g_beam_cands = normalize_beam_cands((uint32_t)x);
        }
        g_beam_initialized = true;
    }
    *beam_cands_out = g_beam_cands;
    *exact_legacy_out = g_exact_legacy;
}

static BatchCache *cache_get(const char *path, const BatchCodecSpec *spec,
                             bool weighted, char *err, size_t err_cap) {
    uint32_t beam_cands = 512u;
    bool exact_legacy = false;
    resolve_beam_mode(&beam_cands, &exact_legacy);
    const uint32_t cand_beam = (weighted || exact_legacy) ? 128u : (beam_cands / 4u);
    // At full 512 candidates (beam=128) on KS=10, the 8-warp/tile s_head kernel
    // keeps higher core occupancy across the 1024-branch inner loop. All other
    // widths (KS<=9, KS>=11), reduced-beam runs, and weighted HI2 v7 runs use simd32.
    const bool use_simd32 = weighted || (!exact_legacy && spec->fam != 6u &&
                             !(cand_beam == 128u && spec->ks == 10u));
    const uint32_t beam = use_simd32 ? cand_beam : 128u;
    const uint32_t ht_n = use_simd32 ? (beam * 8u) : 1024u;
    uint32_t nsg = 8u;
    if (use_simd32) {
        if (spec->fam == 4u && beam == 128u) nsg = 2u;
        else if (beam <= 64u) nsg = (spec->fam == 4u) ? 3u : 4u;
        else nsg = 3u;
    }

    for (size_t i = 0; i < g_cache_count; i++) {
        BatchCache *c = &g_cache[i];
        if (c->cid == spec->cid && c->ks == spec->ks && c->nw == spec->nw &&
            c->fam == spec->fam && c->fb == spec->fb &&
            c->delta == spec->delta && c->beam == beam && c->ht_n == ht_n &&
            c->nsg == nsg && c->simd32 == use_simd32 && c->weighted == weighted &&
            strcmp(c->path, path) == 0) {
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

    if (!metal_context(err, err_cap)) return NULL;
    id<MTLDevice> dev = g_device;

    NSError *e = nil;
    NSString *p = [NSString stringWithUTF8String:path];
    NSString *body = kir_metal_load_msl_with_includes(p, &e);
    if (body == nil) {
        set_error(err, err_cap, e != nil ? e.localizedDescription : @"failed to read MSL");
        return NULL;
    }
    // Legacy 256-thread compiles never launch the simd32 entry point, so keep
    // KIR_NSG at 1u for them so the simd32 threadgroup static_assert passes.
    const uint32_t msl_nsg = use_simd32 ? nsg : 1u;
    NSString *source = [NSString stringWithFormat:
        @"#define KIR_KS %uu\n#define KIR_NW %uu\n#define KIR_FAM %uu\n"
        @"#define KIR_FB %uu\n#define KIR_DELTA %uu\n"
        @"#define KIR_BEAM %uu\n#define KIR_HT_N %uu\n#define KIR_NSG %uu\n"
        @"#define KIR_WEIGHTED %uu\n%@",
        spec->ks, spec->nw, spec->fam, spec->fb, spec->delta,
        beam, ht_n, msl_nsg, weighted ? 1u : 0u, body];
    id<MTLLibrary> lib = [dev newLibraryWithSource:source options:nil error:&e];
    if (lib == nil) {
        set_error(err, err_cap, e != nil ? e.localizedDescription : @"failed to compile MSL");
        return NULL;
    }
    // The generic MSL exports one kernel for every family except plain8 (fam 6).
    // A generic-path batch is shared by map codecs, so its cid descriptor may
    // name a codec-specific kernel that this library does not contain.
    const char *base_name = spec->kernel_name;
    if (strstr(path, "viterbi_u24_generic.metal") != NULL && spec->fam != 6u) {
        base_name = "kir_metal_viterbi_u24_generic";
    }
    char kernel_buf[128];
    if (use_simd32) {
        snprintf(kernel_buf, sizeof(kernel_buf), "%s_simd32", base_name);
    } else {
        snprintf(kernel_buf, sizeof(kernel_buf), "%s", base_name);
    }
    const char *kernel_name = kernel_buf;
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
    // The Viterbi kernels exchange sort/top-k elements with simdgroup shuffles
    // and assume 32-wide simdgroups.
    const uint32_t req_threads = use_simd32 ? (nsg * 32u) : 256u;
    if (ps.threadExecutionWidth != 32 || ps.maxTotalThreadsPerThreadgroup < req_threads) {
        set_error(err, err_cap, [NSString stringWithFormat:
            @"kernel %s needs 32-wide simdgroups and %u threads (got %lu, %lu)",
            kernel_name, req_threads, (unsigned long)ps.threadExecutionWidth,
            (unsigned long)ps.maxTotalThreadsPerThreadgroup]);
        return NULL;
    }
    // Publish only after every resource exists so a failed lookup leaves no
    // partially initialized cache slot behind.
    BatchCache *c = &g_cache[g_cache_count];
    c->pipeline = ps;
    c->cid = spec->cid;
    c->ks = spec->ks;
    c->nw = spec->nw;
    c->fam = spec->fam;
    c->fb = spec->fb;
    c->delta = spec->delta;
    c->beam = beam;
    c->ht_n = ht_n;
    c->nsg = nsg;
    c->simd32 = use_simd32;
    c->weighted = weighted;
    memcpy(c->path, path, path_len + 1);
    g_cache_count++;
    return c;
}

// ---------------------------------------------------------------------------
// Async Metal session: one command buffer and one wait per tensor (preprocess
// and encode for every codec group). Outputs are copied back to the caller's
// host slices in kir_metal_session_end. Pool buffers stay busy until the
// command buffer completes. Inside a session two outputs stay device-only:
//   - the Viterbi q output (callers use it as scratch), and
//   - preprocess targets consumed by a later in-session encode.
// Callers may therefore free those host slices before kir_metal_session_end.
// ---------------------------------------------------------------------------

#define KIR_SESSION_MAX_BUFFERS 96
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
static uint64_t g_wait_count = 0;

static void session_clear(void) {
    for (size_t i = 0; i < g_session.buffer_count; i++) {
        pool_release(g_session.buffers[i]);
        g_session.buffers[i] = nil;
    }
    g_session.buffer_count = 0;
    g_session.copy_count = 0;
    g_session.source_count = 0;
    g_session.cb = nil;
    g_session.active = false;
    pool_trim();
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

// Find the preprocess output for `src` and drop its host copy-back: the
// encode consumes it on the device.
static int session_take_target_buffer(const void *src, size_t bytes) {
    for (size_t i = 0; i < g_session.copy_count; i++) {
        KirSessionCopy *cp = &g_session.copies[i];
        if (cp->is_target && (const void *)cp->dst == src &&
            cp->bytes == bytes) {
            cp->bytes = 0;
            cp->is_target = false;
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
        if (!metal_context(err, err_cap)) return 2;
        id<MTLCommandBuffer> cb = [g_queues[0] commandBuffer];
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
            const double t0 = metal_trace() ? CACurrentMediaTime() : 0.0;
            [cb waitUntilCompleted];
            trace_cb("session", cb, metal_trace() ? CACurrentMediaTime() - t0 : 0.0);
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
                             const float *src, const float *weights,
                             uint32_t n_tiles,
                             const BatchCodecSpec *spec,
                             int8_t *q, uint32_t *words,
                             char *err, size_t err_cap) {
    @autoreleasepool {
        pthread_mutex_lock(&g_metal_lock);
        const bool weighted = (weights != NULL);
        BatchCache *c = cache_get(msl_path, spec, weighted, err, err_cap);
        if (c == NULL) {
            if (g_session.active) session_clear();
            pthread_mutex_unlock(&g_metal_lock);
            return 2;
        }
        const bool in_session = g_session.active;
        KirCallBuffers held = {0};

        const uint32_t nw = spec->nw;
        const size_t src_bytes = (size_t)n_tiles * 256u * sizeof(float);
        const size_t q_bytes = (size_t)n_tiles * 256u;
        const size_t w_bytes = (size_t)n_tiles * nw * sizeof(uint32_t);

        id<MTLBuffer> bs = nil;
        bool need_src_copy = true;
        if (in_session) {
            const int found = session_take_target_buffer(src, src_bytes);
            if (found >= 0) {
                bs = g_session.buffers[found];
                need_src_copy = false;
            }
        }
        if (bs == nil) {
            bs = pool_acquire(src_bytes, err, err_cap);
            if (bs == nil) {
                if (in_session) session_clear();
                pthread_mutex_unlock(&g_metal_lock);
                return 3;
            }
            if (in_session) {
                if (session_add_buffer(bs) < 0) {
                    pool_release(bs);
                    set_error(err, err_cap, @"Metal session buffer table is full");
                    session_clear();
                    pthread_mutex_unlock(&g_metal_lock);
                    return 3;
                }
            } else {
                call_hold(&held, bs);
            }
        }
        // The kernels write every q byte and every word [0..NW-1]; no clearing needed.
        id<MTLBuffer> bq = pool_acquire(q_bytes, err, err_cap);
        if (bq == nil) {
            if (in_session) session_clear();
            call_release(&held);
            pthread_mutex_unlock(&g_metal_lock);
            return 3;
        }
        if (in_session) {
            if (session_add_buffer(bq) < 0) {
                pool_release(bq);
                set_error(err, err_cap, @"Metal session buffer table is full");
                session_clear();
                pthread_mutex_unlock(&g_metal_lock);
                return 3;
            }
        } else {
            call_hold(&held, bq);
        }
        id<MTLBuffer> bw = pool_acquire(w_bytes, err, err_cap);
        if (bw == nil) {
            if (in_session) session_clear();
            call_release(&held);
            pthread_mutex_unlock(&g_metal_lock);
            return 3;
        }
        int iw = -1;
        if (in_session) {
            iw = session_add_buffer(bw);
            if (iw < 0) {
                pool_release(bw);
                set_error(err, err_cap, @"Metal session buffer table is full");
                session_clear();
                pthread_mutex_unlock(&g_metal_lock);
                return 3;
            }
        } else {
            call_hold(&held, bw);
        }

        id<MTLBuffer> bbt = nil;
        uint32_t n_tgs = n_tiles;
        uint32_t tpg = 256u;
        if (c->simd32) {
            const uint32_t max_tgs = (c->beam <= 64u) ? 384u : 1024u;
            const uint32_t need_tgs = (n_tiles + c->nsg - 1u) / c->nsg;
            n_tgs = need_tgs < max_tgs ? need_tgs : max_tgs;
            if (n_tgs == 0u) n_tgs = 1u;
            tpg = c->nsg * 32u;
            const size_t total_sg = (size_t)n_tgs * (size_t)c->nsg;
            const size_t bt_bytes = total_sg * 64u * (size_t)c->beam * sizeof(uint32_t);
            bbt = pool_acquire(bt_bytes, err, err_cap);
            if (bbt == nil) {
                if (in_session) session_clear();
                call_release(&held);
                pthread_mutex_unlock(&g_metal_lock);
                return 3;
            }
            if (in_session) {
                if (session_add_buffer(bbt) < 0) {
                    pool_release(bbt);
                    set_error(err, err_cap, @"Metal session buffer table is full");
                    session_clear();
                    pthread_mutex_unlock(&g_metal_lock);
                    return 3;
                }
            } else {
                call_hold(&held, bbt);
            }
        }

        id<MTLBuffer> bwt = nil;
        if (weighted) {
            bwt = pool_acquire(src_bytes, err, err_cap);
            if (bwt == nil) {
                if (in_session) session_clear();
                call_release(&held);
                pthread_mutex_unlock(&g_metal_lock);
                return 3;
            }
            if (in_session) {
                if (session_add_buffer(bwt) < 0) {
                    pool_release(bwt);
                    set_error(err, err_cap, @"Metal session buffer table is full");
                    session_clear();
                    pthread_mutex_unlock(&g_metal_lock);
                    return 3;
                }
            } else {
                call_hold(&held, bwt);
            }
        }

        // Release g_metal_lock before host<->shared memcpy and command encoding
        // on non-session calls so 16+ workers overlap copies and GPU dispatches.
        id<MTLCommandQueue> batch_queue = nil;
        if (!in_session) {
            batch_queue = next_batch_queue();
            pthread_mutex_unlock(&g_metal_lock);
        }

        if (need_src_copy) memcpy([bs contents], src, src_bytes);
        if (weighted) memcpy([bwt contents], weights, src_bytes);

        id<MTLCommandBuffer> cb = in_session ? g_session.cb : [batch_queue commandBuffer];
        if (cb == nil) {
            set_error(err, err_cap, @"failed to create command buffer");
            if (in_session) {
                session_clear();
                pthread_mutex_unlock(&g_metal_lock);
            } else {
                pthread_mutex_lock(&g_metal_lock);
                call_release(&held);
                pthread_mutex_unlock(&g_metal_lock);
            }
            return 4;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            set_error(err, err_cap, @"failed to create compute encoder");
            if (in_session) {
                session_clear();
                pthread_mutex_unlock(&g_metal_lock);
            } else {
                pthread_mutex_lock(&g_metal_lock);
                call_release(&held);
                pthread_mutex_unlock(&g_metal_lock);
            }
            return 4;
        }
        [enc setComputePipelineState:c->pipeline];
        [enc setBuffer:bs offset:0 atIndex:0];
        [enc setBuffer:bq offset:0 atIndex:1];
        [enc setBuffer:bw offset:0 atIndex:2];
        if (c->simd32) {
            [enc setBuffer:bbt offset:0 atIndex:3];
            [enc setBytes:&n_tiles length:sizeof(n_tiles) atIndex:4];
            if (weighted) {
                [enc setBuffer:bwt offset:0 atIndex:5];
            }
        }
        [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
        [enc endEncoding];
        if (in_session) {
            // q stays device-only inside a session (see the session notes).
            if (session_add_copy(words, w_bytes, iw, false) != 0) {
                set_error(err, err_cap, @"Metal session table is full");
                session_clear();
                pthread_mutex_unlock(&g_metal_lock);
                return 3;
            }
            pthread_mutex_unlock(&g_metal_lock);
            return 0;
        }
        [cb commit];
        const bool trace = metal_trace();
        const double t0 = trace ? CACurrentMediaTime() : 0.0;
        [cb waitUntilCompleted];
        if (trace) trace_cb("encode", cb, CACurrentMediaTime() - t0);
        if (cb.status != MTLCommandBufferStatusCompleted) {
            pthread_mutex_lock(&g_metal_lock);
            g_wait_count++;
            set_error(err, err_cap, cb.error != nil ? cb.error.localizedDescription : @"command buffer failed");
            call_release(&held);
            pthread_mutex_unlock(&g_metal_lock);
            return 5;
        }
        memcpy(q, [bq contents], q_bytes);
        memcpy(words, [bw contents], w_bytes);
        pthread_mutex_lock(&g_metal_lock);
        g_wait_count++;
        call_release(&held);
        pthread_mutex_unlock(&g_metal_lock);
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

int kir_metal_encode_batch_codec_weighted(const char *msl_path,
                                          const float *src,
                                          const float *weights,
                                          uint32_t n_tiles,
                                          uint32_t cid,
                                          int8_t *q, uint32_t *words,
                                          char *err, size_t err_cap) {
    if (msl_path == NULL || src == NULL || weights == NULL ||
        q == NULL || words == NULL || n_tiles == 0u) {
        set_error(err, err_cap, @"invalid weighted batch arguments");
        return 1;
    }
    const BatchCodecSpec *spec = codec_find(cid);
    if (spec == NULL || spec->fam == 6u) {
        set_error(err, err_cap,
                  [NSString stringWithFormat:@"unsupported weighted batch codec cid %u", cid]);
        return 1;
    }
    return encode_batch_impl(msl_path, src, weights, n_tiles, spec, q, words, err, err_cap);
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
    return encode_batch_impl(msl_path, src, NULL, n_tiles, spec, q, words, err, err_cap);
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

    if (!metal_context(err, err_cap)) return NULL;
    id<MTLDevice> dev = g_device;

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
    // Publish only after every resource exists so a failed lookup leaves no
    // partially initialized cache slot behind.
    PreprocessCache *c = &g_pre_cache[g_pre_cache_count];
    c->pipeline = ps;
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
        KirCallBuffers held = {0};

        // Every buffer acquired below is registered with the session (or the
        // call) right away, so an error path releases it exactly once.
#define KIR_PRE_FAIL(code)                         \
        do {                                       \
            if (in_session) session_clear();       \
            call_release(&held);                   \
            return (code);                         \
        } while (0)
#define KIR_PRE_HOLD(buf, idx_out)                                          \
        do {                                                                \
            if (in_session) {                                               \
                (idx_out) = session_add_buffer(buf);                        \
                if ((idx_out) < 0) {                                        \
                    pool_release(buf);                                      \
                    set_error(error_buf, error_cap,                         \
                              @"Metal session buffer table is full");       \
                    KIR_PRE_FAIL(3);                                        \
                }                                                           \
            } else {                                                        \
                call_hold(&held, buf);                                      \
            }                                                               \
        } while (0)

        id<MTLBuffer> bsrc = nil;
        if (in_session && row_map != NULL) {
            const int cached = session_find_mapped_source(src, src_bytes);
            if (cached >= 0) bsrc = g_session.buffers[cached];
        }
        if (bsrc == nil) {
            bsrc = shared_buffer(src_bytes, src, false, error_buf, error_cap);
            if (bsrc == nil) KIR_PRE_FAIL(3);
            int src_idx = -1;
            KIR_PRE_HOLD(bsrc, src_idx);
            if (in_session && row_map != NULL &&
                session_record_source(src, src_bytes, src_idx) != 0) {
                set_error(error_buf, error_cap,
                          @"Metal session source table is full");
                KIR_PRE_FAIL(3);
            }
        }
        // The kernel writes every target, row scale and (n_blk > 0) block
        // scale, so the outputs need no clearing.
        id<MTLBuffer> bdst = shared_buffer(target_bytes, NULL, false, error_buf, error_cap);
        if (bdst == nil) KIR_PRE_FAIL(3);
        int dst_idx = -1;
        KIR_PRE_HOLD(bdst, dst_idx);
        id<MTLBuffer> brs = shared_buffer(scale_bytes, NULL, false, error_buf, error_cap);
        if (brs == nil) KIR_PRE_FAIL(3);
        int rs_idx = -1;
        KIR_PRE_HOLD(brs, rs_idx);
        id<MTLBuffer> bblk = shared_buffer(blk_bytes, NULL, false, error_buf, error_cap);
        if (bblk == nil) KIR_PRE_FAIL(3);
        int blk_idx = -1;
        KIR_PRE_HOLD(bblk, blk_idx);
        // Keep bmap alive for the whole @autoreleasepool scope. Under ARC a
        // block-scoped buffer would be released before commit/wait, leaving
        // the kernel's row_map binding dangling (M5U mapped-parity failure).
        id<MTLBuffer> bmap = nil;
        if (row_map != NULL) {
            bmap = shared_buffer((size_t)rows * sizeof(uint32_t), row_map, false,
                                 error_buf, error_cap);
            if (bmap == nil) KIR_PRE_FAIL(3);
            int map_idx = -1;
            KIR_PRE_HOLD(bmap, map_idx);
            (void)map_idx;
        }

        id<MTLCommandBuffer> cb = in_session ? g_session.cb : [g_queues[0] commandBuffer];
        if (cb == nil) {
            set_error(error_buf, error_cap, @"failed to create command buffer");
            KIR_PRE_FAIL(4);
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            set_error(error_buf, error_cap, @"failed to create compute encoder");
            KIR_PRE_FAIL(4);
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
                KIR_PRE_FAIL(3);
            }
            return 0;
        }
        [cb commit];
        const double t0 = metal_trace() ? CACurrentMediaTime() : 0.0;
        [cb waitUntilCompleted];
        trace_cb("preprocess", cb, metal_trace() ? CACurrentMediaTime() - t0 : 0.0);
        g_wait_count++;
        if (cb.status != MTLCommandBufferStatusCompleted) {
            set_error(error_buf, error_cap,
                      cb.error != nil ? cb.error.localizedDescription
                                      : @"preprocess command buffer failed");
            KIR_PRE_FAIL(5);
        }
        memcpy(targets, [bdst contents], target_bytes);
        memcpy(row_scale, [brs contents], scale_bytes);
        if (n_blk != 0u) {
            memcpy(blk_scale, [bblk contents],
                   (size_t)n_blk_elems * sizeof(uint16_t));
        }
        call_release(&held);
#undef KIR_PRE_HOLD
#undef KIR_PRE_FAIL
    }
    return 0;
}
