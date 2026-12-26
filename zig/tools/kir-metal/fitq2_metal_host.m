// SPDX-License-Identifier: Apache-2.0
// Attribution: FITQ 2.0 (Morrowmake/fitq, https://github.com/Morrowmake/fitq)
//
// Standalone Objective-C Metal 4 host bridge for FITQ 2.0 `convert` + `--heal`.
// Deliberately separate from `metal_batch.m` to avoid overlap with concurrent PRs.
// Compiles `fitq2_quantize.metal` using MTLLanguageVersion4_0 (fallback 3_2),
// strict IEEE-754 math (MTLMathModeSafe + MTLMathFloatingPointFunctionsPrecise).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <pthread.h>

static void fq2_set_err(char *buf, size_t cap, NSString *msg) {
    if (buf == NULL || cap == 0) return;
    const char *s = msg != nil ? [msg UTF8String] : "unknown Metal error";
    if (s == NULL) s = "unknown Metal error";
    size_t n = strlen(s);
    if (n >= cap) n = cap - 1;
    memcpy(buf, s, n);
    buf[n] = 0;
}

typedef struct {
    int32_t mode;
    int32_t V;
    int32_t L;
    int32_t kS_c;
    int32_t f_bits;
    int32_t sc;
    int32_t delta;
    int32_t max_c;
    float centre;
    float unit;
} Fitq2Cfg;

typedef struct {
    int32_t B;
    int32_t nsteps;
    int32_t K;
    int32_t roll_steps;
    int32_t max_trans;
    int32_t has_start;
    int32_t has_end;
    int32_t has_states_out;
    int32_t has_fine_out;
    int32_t has_overlap_out;
    int32_t has_mse_out;
    int32_t unroll_output;
    int32_t check_prev_status;
    Fitq2Cfg cfg;
} Fitq2PassParams;

typedef struct {
    int32_t B;
    int32_t nsteps;
    int32_t first_start;
    int32_t has_fine;
} Fitq2MergeParams;

typedef struct {
    uint64_t total;
    uint64_t nsteps;
    int32_t par0;
    Fitq2Cfg cfg;
    int32_t _pad;
} Fitq2DecodeParams;

typedef struct {
    uint32_t rows;
    uint32_t cols;
    uint32_t block;
    uint32_t is_inv;
    uint32_t has_signs;
    float inv_sqrt_b;
} Fitq2FwhtParams;

typedef struct {
    uint32_t n_tiles;
    uint32_t n_steps;
    uint32_t kS_c;
    uint32_t f_bits;
    uint32_t w_c;
    uint32_t w_f;
    uint32_t w_total;
} Fitq2PackParams;

typedef struct {
    uint32_t rows;
    uint32_t cols;
    float alpha_lo;
    float alpha_hi;
    float f32_min;
} Fitq2HealParams;

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static id<MTLDevice> g_dev = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLLibrary> g_lib = nil;
static id<MTLComputePipelineState> g_pass_pipe = nil;
static id<MTLComputePipelineState> g_merge_pipe = nil;
static id<MTLComputePipelineState> g_dec_pipe = nil;
static id<MTLComputePipelineState> g_fwht_r_pipe = nil;
static id<MTLComputePipelineState> g_fwht_c_pipe = nil;
static id<MTLComputePipelineState> g_pack_pipe = nil;
static id<MTLComputePipelineState> g_heal_pipe = nil;
// Specialized fast-path pipelines: [mode_idx: Q2=0,Q3=1,Q4=2][fbits: 0..4][kidx: 256=0,512=1,1024=2]
static id<MTLComputePipelineState> g_fast_pipes[3][5][3];
static char g_loaded_path[4096] = {0};

static id<MTLBuffer> g_bt = nil;     static size_t g_bt_cap = 0;
static id<MTLBuffer> g_gcost = nil;  static size_t g_gcost_cap = 0;
static id<MTLBuffer> g_gtag = nil;   static size_t g_gtag_cap = 0;
static id<MTLBuffer> g_gl = nil;     static size_t g_gl_cap = 0;
static id<MTLBuffer> g_gp = nil;     static size_t g_gp_cap = 0;
static id<MTLBuffer> g_cand = nil;   static size_t g_cand_cap = 0;
static id<MTLBuffer> g_st = nil;     static size_t g_st_cap = 0;
static id<MTLBuffer> g_fi = nil;     static size_t g_fi_cap = 0;
static id<MTLBuffer> g_ov = nil;     static size_t g_ov_cap = 0;
static id<MTLBuffer> g_mse = nil;    static size_t g_mse_cap = 0;
static id<MTLBuffer> g_stat = nil;   static size_t g_stat_cap = 0;
static id<MTLBuffer> g_bmse = nil;   static size_t g_bmse_cap = 0;
static id<MTLBuffer> g_io_x = nil;   static size_t g_io_x_cap = 0;
static id<MTLBuffer> g_io_st = nil;  static size_t g_io_st_cap = 0;
static id<MTLBuffer> g_io_stat = nil; static size_t g_io_stat_cap = 0;
static id<MTLBuffer> g_io_dec = nil; static size_t g_io_dec_cap = 0;
static id<MTLBuffer> g_io_pw = nil;  static size_t g_io_pw_cap = 0;

static bool fq2_ensure_shared(id<MTLBuffer> __strong *buf, size_t *cap, size_t need, char *err, size_t err_cap) {
    if (need < 64u) need = 64u;
    if (*buf == nil || *cap < need) {
        size_t alloc_sz = (*cap == 0) ? need : ((*cap * 2u > need) ? (*cap * 2u) : need);
        id<MTLBuffer> nb = [g_dev newBufferWithLength:alloc_sz options:MTLResourceStorageModeShared];
        if (nb == nil) {
            fq2_set_err(err, err_cap, [NSString stringWithFormat:@"failed to allocate %zu B shared buffer", alloc_sz]);
            return false;
        }
        *buf = nb;
        *cap = alloc_sz;
    }
    return true;
}

static bool fq2_ensure_buf(id<MTLBuffer> __strong *buf, size_t *cap, size_t need, char *err, size_t err_cap) {
    if (need < 16u) need = 16u;
    if (*buf == nil || *cap < need) {
        id<MTLBuffer> nb = [g_dev newBufferWithLength:need options:MTLResourceStorageModePrivate];
        if (nb == nil) {
            fq2_set_err(err, err_cap, [NSString stringWithFormat:@"failed to allocate %zu B private buffer", need]);
            return false;
        }
        *buf = nb;
        *cap = need;
    }
    return true;
}

static bool fq2_ensure_init(const char *msl_path, char *err, size_t err_cap) {
    if (msl_path == NULL || msl_path[0] == 0) {
        fq2_set_err(err, err_cap, @"empty fitq2_quantize.metal path");
        return false;
    }
    if (g_dev != nil && g_pass_pipe != nil && strcmp(g_loaded_path, msl_path) == 0) {
        return true;
    }
    if (g_dev == nil) {
        g_dev = MTLCreateSystemDefaultDevice();
        if (g_dev == nil) {
            fq2_set_err(err, err_cap, @"no Metal device available");
            return false;
        }
        g_queue = [g_dev newCommandQueue];
        if (g_queue == nil) {
            fq2_set_err(err, err_cap, @"failed to create Metal command queue");
            return false;
        }
    }
    NSError *ns_err = nil;
    NSString *src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:msl_path]
                                              encoding:NSUTF8StringEncoding
                                                 error:&ns_err];
    if (src == nil) {
        fq2_set_err(err, err_cap, ns_err != nil ? ns_err.localizedDescription : @"cannot read MSL");
        return false;
    }
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    if (@available(macOS 26.0, *)) {
        opts.languageVersion = MTLLanguageVersion4_0;
    } else {
        opts.languageVersion = MTLLanguageVersion3_2;
    }
    if (@available(macOS 15.0, *)) {
        opts.mathMode = MTLMathModeSafe;
        opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
    }
    id<MTLLibrary> lib = [g_dev newLibraryWithSource:src options:opts error:&ns_err];
    if (lib == nil) {
        fq2_set_err(err, err_cap, ns_err != nil ? ns_err.localizedDescription : @"MSL compile failed");
        return false;
    }
    const char *names[7] = {
        "fitq2_viterbi_pass_kernel",
        "fitq2_merge_best_kernel",
        "fitq2_decode_kernel",
        "fitq2_fwht_rows_kernel",
        "fitq2_fwht_cols_kernel",
        "fitq2_pack_tiles_kernel",
        "fitq2_heal_srow_kernel",
    };
    id<MTLComputePipelineState> pipes[7];
    for (int i = 0; i < 7; ++i) {
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:names[i]]];
        if (fn == nil) {
            fq2_set_err(err, err_cap, [NSString stringWithFormat:@"missing Metal kernel %s", names[i]]);
            return false;
        }
        pipes[i] = [g_dev newComputePipelineStateWithFunction:fn error:&ns_err];
        if (pipes[i] == nil) {
            fq2_set_err(err, err_cap, ns_err != nil ? ns_err.localizedDescription : @"pipeline creation failed");
            return false;
        }
    }
    g_lib         = lib;
    g_pass_pipe   = pipes[0];
    g_merge_pipe  = pipes[1];
    g_dec_pipe    = pipes[2];
    g_fwht_r_pipe = pipes[3];
    g_fwht_c_pipe = pipes[4];
    g_pack_pipe   = pipes[5];
    g_heal_pipe   = pipes[6];
    for (int m = 0; m < 3; ++m)
        for (int f = 0; f < 5; ++f)
            for (int k = 0; k < 3; ++k)
                g_fast_pipes[m][f][k] = nil;
    strncpy(g_loaded_path, msl_path, sizeof(g_loaded_path) - 1);
    g_loaded_path[sizeof(g_loaded_path) - 1] = 0;
    return true;
}

static id<MTLComputePipelineState> fq2_get_fast_pipe(int32_t mode, int32_t f_bits, int32_t K, char *err, size_t err_cap) {
    int mi = (mode == 1) ? 0 : (mode == 2) ? 1 : (mode == 3) ? 2 : -1;
    if (mi < 0 || f_bits < 0 || f_bits > 4) return nil;
    int ki = (K <= 256) ? 0 : (K <= 512) ? 1 : (K <= 1024) ? 2 : -1;
    if (ki < 0) return nil;
    if (g_fast_pipes[mi][f_bits][ki] != nil) return g_fast_pipes[mi][f_bits][ki];

    MTLFunctionConstantValues *fcv = [[MTLFunctionConstantValues alloc] init];
    [fcv setConstantValue:&mode type:MTLDataTypeInt atIndex:0];
    [fcv setConstantValue:&f_bits type:MTLDataTypeInt atIndex:1];
    NSString *fname = (ki == 0) ? @"fitq2_viterbi_fast_k256" :
                      (ki == 1) ? @"fitq2_viterbi_fast_k512" :
                                  @"fitq2_viterbi_fast_k1024";
    NSError *ns_err = nil;
    id<MTLFunction> fn = [g_lib newFunctionWithName:fname constantValues:fcv error:&ns_err];
    if (fn == nil) {
        fq2_set_err(err, err_cap, ns_err != nil ? ns_err.localizedDescription : @"fast function creation failed");
        return nil;
    }
    id<MTLComputePipelineState> pso = [g_dev newComputePipelineStateWithFunction:fn error:&ns_err];
    if (pso == nil) {
        fq2_set_err(err, err_cap, ns_err != nil ? ns_err.localizedDescription : @"fast pipeline creation failed");
        return nil;
    }
    g_fast_pipes[mi][f_bits][ki] = pso;
    return pso;
}

int fitq2_metal_available(void) {
    @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        return d != nil ? 1 : 0;
    }
}

void fitq2_metal_release(void) {
    pthread_mutex_lock(&g_mu);
    @autoreleasepool {
        g_bt = nil;    g_bt_cap = 0;
        g_gcost = nil; g_gcost_cap = 0;
        g_gtag = nil;  g_gtag_cap = 0;
        g_gl = nil;    g_gl_cap = 0;
        g_gp = nil;    g_gp_cap = 0;
        g_cand = nil;  g_cand_cap = 0;
        g_st = nil;    g_st_cap = 0;
        g_fi = nil;    g_fi_cap = 0;
        g_ov = nil;    g_ov_cap = 0;
        g_mse = nil;   g_mse_cap = 0;
        g_stat = nil;  g_stat_cap = 0;
        g_bmse = nil;  g_bmse_cap = 0;
        g_io_x = nil;  g_io_x_cap = 0;
        g_io_st = nil; g_io_st_cap = 0;
        g_io_stat = nil; g_io_stat_cap = 0;
        g_io_dec = nil; g_io_dec_cap = 0;
        g_io_pw = nil; g_io_pw_cap = 0;
    }
    pthread_mutex_unlock(&g_mu);
}

int fitq2_metal_encode_tiles(
    const char *msl_path,
    const float *x_in,
    int32_t B_total,
    int32_t nsteps,
    int32_t K,
    int32_t starts,
    int32_t mode,
    int32_t V,
    int32_t L,
    int32_t kS_c,
    int32_t f_bits,
    int32_t sc,
    int32_t delta,
    int32_t max_c,
    float centre,
    float unit,
    int64_t *best_states_out,
    int32_t *best_stat_out,
    char *err,
    size_t err_cap
) {
    if (B_total <= 0) return 0;
    if (nsteps < 4 || nsteps > 64 || (nsteps & 3) != 0 || K < 1 || K > 2048 ||
        (starts != 1 && starts != 2 && starts != 4)) {
        fq2_set_err(err, err_cap, @"invalid fitq2_metal_encode_tiles parameters");
        return -1;
    }

    pthread_mutex_lock(&g_mu);
    @autoreleasepool {
        if (!fq2_ensure_init(msl_path, err, err_cap)) {
            pthread_mutex_unlock(&g_mu);
            return -2;
        }
        const bool use_fast = (V == 4 && L == 32 && kS_c == 8 && nsteps == 64 && K <= 1024 &&
                               (mode == 1 || mode == 2 || mode == 3) && f_bits >= 0 && f_bits <= 4);
        id<MTLComputePipelineState> fast_pipe = use_fast ? fq2_get_fast_pipe(mode, f_bits, K, err, err_cap) : nil;
        if (use_fast && fast_pipe == nil) {
            pthread_mutex_unlock(&g_mu);
            return -2;
        }

        const int32_t max_trans = K << kS_c;
        int32_t chunk_b = B_total;
        if (fast_pipe != nil) {
            const size_t per_tile_fast = 64u * (size_t)K * 4u + 2048u;
            chunk_b = (int32_t)((512ull << 20) / (per_tile_fast > 0 ? per_tile_fast : 1));
        } else {
            const size_t per_tile_ws = (size_t)max_trans * 8u + (size_t)nsteps * (size_t)K * 6u + 65536u;
            chunk_b = (int32_t)((2048ull << 20) / (per_tile_ws > 0 ? per_tile_ws : 1));
        }
        if (chunk_b < 1) chunk_b = 1;
        if (chunk_b > B_total) chunk_b = B_total;

        Fitq2Cfg cfg = { mode, V, L, kS_c, f_bits, sc, delta, max_c, centre, unit };
        int32_t rolls[4] = {0, 0, 0, 0};
        int32_t n_starts = 0;
        for (int32_t s = 0; s < starts; ++s) {
            int32_t r = ((s * nsteps) / starts) & ~3;
            r %= nsteps;
            bool dup = false;
            for (int32_t j = 0; j < n_starts; ++j) if (rolls[j] == r) dup = true;
            if (!dup) rolls[n_starts++] = r;
        }

        const size_t n_vals = (size_t)nsteps * (size_t)V;
        if (!fq2_ensure_buf(&g_st,    &g_st_cap,    (size_t)chunk_b * (size_t)nsteps * 4u, err, err_cap) ||
            !fq2_ensure_buf(&g_fi,    &g_fi_cap,    (size_t)chunk_b * (size_t)nsteps * 4u, err, err_cap) ||
            !fq2_ensure_buf(&g_ov,    &g_ov_cap,    (size_t)chunk_b * 4u, err, err_cap) ||
            !fq2_ensure_buf(&g_mse,   &g_mse_cap,   (size_t)chunk_b * 4u, err, err_cap) ||
            !fq2_ensure_buf(&g_stat,  &g_stat_cap,  (size_t)chunk_b * 4u, err, err_cap) ||
            !fq2_ensure_buf(&g_bmse,  &g_bmse_cap,  (size_t)chunk_b * 4u, err, err_cap)) {
            pthread_mutex_unlock(&g_mu);
            return -3;
        }
        if (fast_pipe != nil) {
            if (!fq2_ensure_buf(&g_bt, &g_bt_cap, (size_t)chunk_b * 64u * (size_t)K * 4u, err, err_cap)) {
                pthread_mutex_unlock(&g_mu);
                return -3;
            }
        } else {
            if (!fq2_ensure_buf(&g_gcost, &g_gcost_cap, (size_t)chunk_b * (size_t)max_trans * 4u, err, err_cap) ||
                !fq2_ensure_buf(&g_gtag,  &g_gtag_cap,  (size_t)chunk_b * (size_t)max_trans * 4u, err, err_cap) ||
                !fq2_ensure_buf(&g_gl,    &g_gl_cap,    (size_t)chunk_b * (size_t)nsteps * (size_t)K * 4u, err, err_cap) ||
                !fq2_ensure_buf(&g_gp,    &g_gp_cap,    (size_t)chunk_b * (size_t)nsteps * (size_t)K * 2u, err, err_cap) ||
                !fq2_ensure_buf(&g_cand,  &g_cand_cap,  (size_t)chunk_b * 65536u, err, err_cap)) {
                pthread_mutex_unlock(&g_mu);
                return -3;
            }
        }

        for (int32_t b0 = 0; b0 < B_total; b0 += chunk_b) {
            const int32_t B = (b0 + chunk_b <= B_total) ? chunk_b : (B_total - b0);
            const size_t x_bytes = (size_t)B * n_vals * sizeof(float);
            const size_t bs_bytes = (size_t)B * (size_t)nsteps * sizeof(int64_t);
            const size_t bst_bytes = (size_t)B * sizeof(int32_t);
            if (!fq2_ensure_shared(&g_io_x, &g_io_x_cap, x_bytes, err, err_cap) ||
                !fq2_ensure_shared(&g_io_st, &g_io_st_cap, bs_bytes, err, err_cap) ||
                !fq2_ensure_shared(&g_io_stat, &g_io_stat_cap, bst_bytes, err, err_cap)) {
                pthread_mutex_unlock(&g_mu);
                return -3;
            }
            id<MTLBuffer> bx = g_io_x;
            id<MTLBuffer> b_out_st = g_io_st;
            id<MTLBuffer> b_out_stat = g_io_stat;
            memcpy([bx contents], x_in + (size_t)b0 * n_vals, x_bytes);

            id<MTLCommandBuffer> cb = [g_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            const MTLSize tg = MTLSizeMake(256, 1, 1);
            const MTLSize grid_b = MTLSizeMake((NSUInteger)B, 1, 1);

            for (int32_t si = 0; si < n_starts; ++si) {
                const int32_t roll_p1 = (rolls[si] + nsteps / 2) % nsteps;
                const int32_t roll_p2 = rolls[si];

                Fitq2PassParams p1 = {
                    B, nsteps, K, roll_p1, max_trans,
                    0, 0, 0, 0, 1, 0, 0, (si > 0) ? 1 : 0, cfg
                };
                if (fast_pipe != nil) {
                    [enc setComputePipelineState:fast_pipe];
                    [enc setBuffer:bx     offset:0 atIndex:0];
                    [enc setBuffer:g_ov   offset:0 atIndex:1];
                    [enc setBuffer:g_ov   offset:0 atIndex:2];
                    [enc setBuffer:g_bt   offset:0 atIndex:3];
                    [enc setBuffer:g_st   offset:0 atIndex:4];
                    [enc setBuffer:g_fi   offset:0 atIndex:5];
                    [enc setBuffer:g_ov   offset:0 atIndex:6];
                    [enc setBuffer:g_mse  offset:0 atIndex:7];
                    [enc setBuffer:g_stat offset:0 atIndex:8];
                    [enc setBytes:&p1 length:sizeof(p1) atIndex:9];
                } else {
                    [enc setComputePipelineState:g_pass_pipe];
                    [enc setBuffer:bx       offset:0 atIndex:0];
                    [enc setBuffer:g_ov     offset:0 atIndex:1];
                    [enc setBuffer:g_ov     offset:0 atIndex:2];
                    [enc setBuffer:g_gcost  offset:0 atIndex:3];
                    [enc setBuffer:g_gtag   offset:0 atIndex:4];
                    [enc setBuffer:g_gl     offset:0 atIndex:5];
                    [enc setBuffer:g_gp     offset:0 atIndex:6];
                    [enc setBuffer:g_cand   offset:0 atIndex:7];
                    [enc setBuffer:g_st     offset:0 atIndex:8];
                    [enc setBuffer:g_fi     offset:0 atIndex:9];
                    [enc setBuffer:g_ov     offset:0 atIndex:10];
                    [enc setBuffer:g_mse    offset:0 atIndex:11];
                    [enc setBuffer:g_stat   offset:0 atIndex:12];
                    [enc setBytes:&p1 length:sizeof(p1) atIndex:13];
                }
                [enc dispatchThreadgroups:grid_b threadsPerThreadgroup:tg];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                Fitq2PassParams p2 = {
                    B, nsteps, K, roll_p2, max_trans,
                    1, 1, 1, (f_bits > 0) ? 1 : 0, 0, 1, 1, 1, cfg
                };
                if (fast_pipe != nil) {
                    [enc setComputePipelineState:fast_pipe];
                    [enc setBytes:&p2 length:sizeof(p2) atIndex:9];
                } else {
                    [enc setComputePipelineState:g_pass_pipe];
                    [enc setBytes:&p2 length:sizeof(p2) atIndex:13];
                }
                [enc dispatchThreadgroups:grid_b threadsPerThreadgroup:tg];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                Fitq2MergeParams mp = { B, nsteps, (si == 0) ? 1 : 0, (f_bits > 0) ? 1 : 0 };
                [enc setComputePipelineState:g_merge_pipe];
                [enc setBuffer:g_st       offset:0 atIndex:0];
                [enc setBuffer:g_fi       offset:0 atIndex:1];
                [enc setBuffer:g_mse      offset:0 atIndex:2];
                [enc setBuffer:g_stat     offset:0 atIndex:3];
                [enc setBuffer:b_out_st   offset:0 atIndex:4];
                [enc setBuffer:g_bmse     offset:0 atIndex:5];
                [enc setBuffer:b_out_stat offset:0 atIndex:6];
                [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                NSUInteger mg = (NSUInteger)((B + 63) / 64) * 64u;
                [enc dispatchThreads:MTLSizeMake(mg, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                fq2_set_err(err, err_cap, cb.error != nil ? cb.error.localizedDescription : @"Metal command failed");
                pthread_mutex_unlock(&g_mu);
                return -4;
            }
            memcpy(best_states_out + (size_t)b0 * (size_t)nsteps, [b_out_st contents], bs_bytes);
            memcpy(best_stat_out + (size_t)b0, [b_out_stat contents], bst_bytes);

            // Fallback to exact generic kernel ONLY for rare tiles that hit tie-flood sentinel (-777777).
            if (fast_pipe != nil) {
                int32_t *st_slice = best_stat_out + (size_t)b0;
                for (int32_t bi = 0; bi < B; ++bi) {
                    if (st_slice[bi] != -777777) continue;
                    const size_t fb_x = n_vals * sizeof(float);
                    const size_t fb_s = (size_t)nsteps * sizeof(int64_t);
                    if (!fq2_ensure_buf(&g_gcost, &g_gcost_cap, (size_t)max_trans * 4u, err, err_cap) ||
                        !fq2_ensure_buf(&g_gtag,  &g_gtag_cap,  (size_t)max_trans * 4u, err, err_cap) ||
                        !fq2_ensure_buf(&g_gl,    &g_gl_cap,    (size_t)nsteps * (size_t)K * 4u, err, err_cap) ||
                        !fq2_ensure_buf(&g_gp,    &g_gp_cap,    (size_t)nsteps * (size_t)K * 2u, err, err_cap) ||
                        !fq2_ensure_buf(&g_cand,  &g_cand_cap,  65536u, err, err_cap)) {
                        pthread_mutex_unlock(&g_mu);
                        return -3;
                    }
                    memcpy([bx contents], x_in + (size_t)(b0 + bi) * n_vals, fb_x);
                    id<MTLCommandBuffer> fcb = [g_queue commandBuffer];
                    id<MTLComputeCommandEncoder> fenc = [fcb computeCommandEncoder];
                    for (int32_t si = 0; si < n_starts; ++si) {
                        const int32_t rp1 = (rolls[si] + nsteps / 2) % nsteps;
                        const int32_t rp2 = rolls[si];
                        Fitq2PassParams p1 = { 1, nsteps, K, rp1, max_trans, 0, 0, 0, 0, 1, 0, 0, (si > 0) ? 1 : 0, cfg };
                        [fenc setComputePipelineState:g_pass_pipe];
                        [fenc setBuffer:bx offset:0 atIndex:0];
                        [fenc setBuffer:g_ov offset:0 atIndex:1];
                        [fenc setBuffer:g_ov offset:0 atIndex:2];
                        [fenc setBuffer:g_gcost offset:0 atIndex:3];
                        [fenc setBuffer:g_gtag offset:0 atIndex:4];
                        [fenc setBuffer:g_gl offset:0 atIndex:5];
                        [fenc setBuffer:g_gp offset:0 atIndex:6];
                        [fenc setBuffer:g_cand offset:0 atIndex:7];
                        [fenc setBuffer:g_st offset:0 atIndex:8];
                        [fenc setBuffer:g_fi offset:0 atIndex:9];
                        [fenc setBuffer:g_ov offset:0 atIndex:10];
                        [fenc setBuffer:g_mse offset:0 atIndex:11];
                        [fenc setBuffer:g_stat offset:0 atIndex:12];
                        [fenc setBytes:&p1 length:sizeof(p1) atIndex:13];
                        [fenc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:tg];
                        [fenc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        Fitq2PassParams p2 = { 1, nsteps, K, rp2, max_trans, 1, 1, 1, (f_bits > 0) ? 1 : 0, 0, 1, 1, 1, cfg };
                        [fenc setBytes:&p2 length:sizeof(p2) atIndex:13];
                        [fenc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:tg];
                        [fenc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        Fitq2MergeParams mp = { 1, nsteps, (si == 0) ? 1 : 0, (f_bits > 0) ? 1 : 0 };
                        [fenc setComputePipelineState:g_merge_pipe];
                        [fenc setBuffer:g_st offset:0 atIndex:0];
                        [fenc setBuffer:g_fi offset:0 atIndex:1];
                        [fenc setBuffer:g_mse offset:0 atIndex:2];
                        [fenc setBuffer:g_stat offset:0 atIndex:3];
                        [fenc setBuffer:b_out_st offset:0 atIndex:4];
                        [fenc setBuffer:g_bmse offset:0 atIndex:5];
                        [fenc setBuffer:b_out_stat offset:0 atIndex:6];
                        [fenc setBytes:&mp length:sizeof(mp) atIndex:7];
                        [fenc dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        [fenc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                    [fenc endEncoding];
                    [fcb commit];
                    [fcb waitUntilCompleted];
                    if (fcb.status != MTLCommandBufferStatusCompleted) {
                        fq2_set_err(err, err_cap, fcb.error != nil ? fcb.error.localizedDescription : @"Metal fallback failed");
                        pthread_mutex_unlock(&g_mu);
                        return -4;
                    }
                    memcpy(best_states_out + (size_t)(b0 + bi) * (size_t)nsteps, [b_out_st contents], fb_s);
                    st_slice[bi] = ((int32_t *)[b_out_stat contents])[0];
                }
            }
        }
    }
    pthread_mutex_unlock(&g_mu);
    return 0;
}

int fitq2_metal_decode_states(
    const char *msl_path,
    const int64_t *states_in,
    uint64_t n_tiles,
    int32_t nsteps,
    int32_t mode,
    int32_t V,
    int32_t L,
    int32_t kS_c,
    int32_t f_bits,
    int32_t sc,
    int32_t delta,
    int32_t max_c,
    float centre,
    float unit,
    uint8_t *q_out,
    char *err,
    size_t err_cap
) {
    const uint64_t total = n_tiles * (uint64_t)nsteps;
    if (total == 0) return 0;
    pthread_mutex_lock(&g_mu);
    @autoreleasepool {
        if (!fq2_ensure_init(msl_path, err, err_cap)) {
            pthread_mutex_unlock(&g_mu);
            return -2;
        }
        const size_t st_bytes = total * sizeof(int64_t);
        const size_t q_bytes = total * (uint64_t)V;
        if (!fq2_ensure_shared(&g_io_st, &g_io_st_cap, st_bytes, err, err_cap) ||
            !fq2_ensure_shared(&g_io_dec, &g_io_dec_cap, q_bytes, err, err_cap)) {
            pthread_mutex_unlock(&g_mu);
            return -3;
        }
        id<MTLBuffer> bs = g_io_st;
        id<MTLBuffer> bq = g_io_dec;
        memcpy([bs contents], states_in, st_bytes);
        Fitq2Cfg cfg = { mode, V, L, kS_c, f_bits, sc, delta, max_c, centre, unit };
        Fitq2DecodeParams dp = { total, (uint64_t)nsteps, 0, cfg, 0 };
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_dec_pipe];
        [enc setBuffer:bs offset:0 atIndex:0];
        [enc setBuffer:bq offset:0 atIndex:1];
        [enc setBytes:&dp length:sizeof(dp) atIndex:2];
        NSUInteger nt = (NSUInteger)((total + 255ull) / 256ull) * 256u;
        [enc dispatchThreads:MTLSizeMake(nt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            fq2_set_err(err, err_cap, cb.error != nil ? cb.error.localizedDescription : @"Metal decode failed");
            pthread_mutex_unlock(&g_mu);
            return -4;
        }
        memcpy(q_out, [bq contents], total * (uint64_t)V);
    }
    pthread_mutex_unlock(&g_mu);
    return 0;
}

int fitq2_metal_fwht_rows(
    const char *msl_path,
    float *data,
    uint32_t rows,
    uint32_t cols,
    uint32_t block,
    const uint32_t *signs_opt,
    uint32_t is_inv,
    char *err,
    size_t err_cap
) {
    if (rows == 0 || cols == 0 || block <= 1 || block > 4096 || (cols % block) != 0) return -1;
    pthread_mutex_lock(&g_mu);
    @autoreleasepool {
        if (!fq2_ensure_init(msl_path, err, err_cap)) {
            pthread_mutex_unlock(&g_mu);
            return -2;
        }
        const size_t dbytes = (size_t)rows * (size_t)cols * sizeof(float);
        id<MTLBuffer> bd = [g_dev newBufferWithBytes:data length:dbytes options:MTLResourceStorageModeShared];
        const size_t sbytes = ((size_t)(cols + 31u) / 32u) * sizeof(uint32_t);
        id<MTLBuffer> bs = signs_opt != NULL
            ? [g_dev newBufferWithBytes:signs_opt length:sbytes options:MTLResourceStorageModeShared]
            : [g_dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
        Fitq2FwhtParams p = { rows, cols, block, is_inv, signs_opt != NULL ? 1u : 0u, 1.0f / sqrtf((float)block) };
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_fwht_r_pipe];
        [enc setBuffer:bd offset:0 atIndex:0];
        [enc setBuffer:bs offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)rows * (cols / block), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            fq2_set_err(err, err_cap, cb.error != nil ? cb.error.localizedDescription : @"Metal fwht_rows failed");
            pthread_mutex_unlock(&g_mu);
            return -4;
        }
        memcpy(data, [bd contents], dbytes);
    }
    pthread_mutex_unlock(&g_mu);
    return 0;
}

int fitq2_metal_fwht_cols(
    const char *msl_path,
    float *data,
    uint32_t rows,
    uint32_t cols,
    uint32_t block,
    const uint32_t *signs_opt,
    uint32_t is_inv,
    char *err,
    size_t err_cap
) {
    if (rows == 0 || cols == 0 || block <= 1 || block > 128 || (rows % block) != 0) return -1;
    pthread_mutex_lock(&g_mu);
    @autoreleasepool {
        if (!fq2_ensure_init(msl_path, err, err_cap)) {
            pthread_mutex_unlock(&g_mu);
            return -2;
        }
        const size_t dbytes = (size_t)rows * (size_t)cols * sizeof(float);
        id<MTLBuffer> bd = [g_dev newBufferWithBytes:data length:dbytes options:MTLResourceStorageModeShared];
        const size_t sbytes = ((size_t)(rows + 31u) / 32u) * sizeof(uint32_t);
        id<MTLBuffer> bs = signs_opt != NULL
            ? [g_dev newBufferWithBytes:signs_opt length:sbytes options:MTLResourceStorageModeShared]
            : [g_dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
        Fitq2FwhtParams p = { rows, cols, block, is_inv, signs_opt != NULL ? 1u : 0u, 1.0f / sqrtf((float)block) };
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_fwht_c_pipe];
        [enc setBuffer:bd offset:0 atIndex:0];
        [enc setBuffer:bs offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)cols * (rows / block), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            fq2_set_err(err, err_cap, cb.error != nil ? cb.error.localizedDescription : @"Metal fwht_cols failed");
            pthread_mutex_unlock(&g_mu);
            return -4;
        }
        memcpy(data, [bd contents], dbytes);
    }
    pthread_mutex_unlock(&g_mu);
    return 0;
}

int fitq2_metal_pack_tiles(
    const char *msl_path,
    const int64_t *states_in,
    uint32_t n_tiles,
    uint32_t n_steps,
    uint32_t kS_c,
    uint32_t f_bits,
    uint32_t w_c,
    uint32_t w_f,
    uint32_t w_total,
    uint32_t *words_out,
    char *err,
    size_t err_cap
) {
    if (n_tiles == 0) return 0;
    pthread_mutex_lock(&g_mu);
    @autoreleasepool {
        if (!fq2_ensure_init(msl_path, err, err_cap)) {
            pthread_mutex_unlock(&g_mu);
            return -2;
        }
        const size_t st_bytes = (size_t)n_tiles * n_steps * sizeof(int64_t);
        const size_t wbytes = (size_t)n_tiles * w_total * sizeof(uint32_t);
        if (!fq2_ensure_shared(&g_io_st, &g_io_st_cap, st_bytes, err, err_cap) ||
            !fq2_ensure_shared(&g_io_pw, &g_io_pw_cap, wbytes, err, err_cap)) {
            pthread_mutex_unlock(&g_mu);
            return -3;
        }
        id<MTLBuffer> bs = g_io_st;
        id<MTLBuffer> bw = g_io_pw;
        memcpy([bs contents], states_in, st_bytes);
        Fitq2PackParams p = { n_tiles, n_steps, kS_c, f_bits, w_c, w_f, w_total };
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_pack_pipe];
        [enc setBuffer:bs offset:0 atIndex:0];
        [enc setBuffer:bw offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        NSUInteger nt = (NSUInteger)((n_tiles + 63u) / 64u) * 64u;
        [enc dispatchThreads:MTLSizeMake(nt, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            fq2_set_err(err, err_cap, cb.error != nil ? cb.error.localizedDescription : @"Metal pack_tiles failed");
            pthread_mutex_unlock(&g_mu);
            return -4;
        }
        memcpy(words_out, [bw contents], wbytes);
    }
    pthread_mutex_unlock(&g_mu);
    return 0;
}

int fitq2_metal_heal_srow(
    const char *msl_path,
    const float *W,
    float *Q,
    const float *QH,
    float *s_row,
    uint32_t rows,
    uint32_t cols,
    float alpha_lo,
    float alpha_hi,
    float f32_min,
    char *err,
    size_t err_cap
) {
    if (rows == 0 || cols == 0) return 0;
    pthread_mutex_lock(&g_mu);
    @autoreleasepool {
        if (!fq2_ensure_init(msl_path, err, err_cap)) {
            pthread_mutex_unlock(&g_mu);
            return -2;
        }
        const size_t nbytes = (size_t)rows * (size_t)cols * sizeof(float);
        id<MTLBuffer> bw = [g_dev newBufferWithBytes:W length:nbytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bq = [g_dev newBufferWithBytes:Q length:nbytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bqh = [g_dev newBufferWithBytes:QH length:nbytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bs = [g_dev newBufferWithBytes:s_row length:(size_t)rows * sizeof(float) options:MTLResourceStorageModeShared];
        Fitq2HealParams p = { rows, cols, alpha_lo, alpha_hi, f32_min };
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_heal_pipe];
        [enc setBuffer:bw  offset:0 atIndex:0];
        [enc setBuffer:bq  offset:0 atIndex:1];
        [enc setBuffer:bqh offset:0 atIndex:2];
        [enc setBuffer:bs  offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            fq2_set_err(err, err_cap, cb.error != nil ? cb.error.localizedDescription : @"Metal heal_srow failed");
            pthread_mutex_unlock(&g_mu);
            return -4;
        }
        memcpy(Q, [bq contents], nbytes);
        memcpy(s_row, [bs contents], (size_t)rows * sizeof(float));
    }
    pthread_mutex_unlock(&g_mu);
    return 0;
}
