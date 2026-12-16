// HIX2-KIR-METAL C batch harness for libkir_metal_batch.dylib.
// Dispatches one-tile and multi-tile batches for:
//   u24_tri 2.5 bpw: ks=10, nw=20
//   u24_tri 3.0 bpw: ks=12, nw=24
// Checks q/word output shape and range, per-tile isolation against single-tile
// dispatches, and that ks=10 vs ks=12 produce different packed words.
// Bitstream decode consistency is validated in the Zig/Python layers, not here.
//
// Usage: ./batch_test [msl_path]
// Default msl_path: ../../kernels/metal/quant/viterbi_u24_k2p5.metal
#include <math.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int kir_metal_encode_batch(const char *msl_path,
                                  const float *src,
                                  uint32_t n_tiles,
                                  uint32_t ks,
                                  uint32_t nw,
                                  int8_t *q,
                                  uint32_t *words,
                                  char *error_buf,
                                  size_t error_cap);

enum { TILE_ELEMS = 256 };
enum { MULTI_TILES = 5 };

static int g_failures = 0;

static void fail(const char *label, const char *fmt, ...) {
    va_list ap;
    fprintf(stderr, "FAIL [%s]: ", label);
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
    g_failures++;
}

static float src_at(uint32_t tile, uint32_t i) {
    double x = (double)(i + tile * 61u);
    return (float)(sin(x * 0.113) * 4.0 +
                   cos(x * 0.037 + (double)tile * 0.71) * 2.0);
}

static void fill_src(float *dst, uint32_t n_tiles) {
    for (uint32_t t = 0; t < n_tiles; t++) {
        for (uint32_t i = 0; i < TILE_ELEMS; i++) {
            dst[(size_t)t * TILE_ELEMS + i] = src_at(t, i);
        }
    }
}

static int encode(const char *label,
                  const char *msl_path,
                  const float *src,
                  uint32_t n_tiles,
                  uint32_t ks,
                  uint32_t nw,
                  int8_t *q,
                  uint32_t *words) {
    char err[512];
    err[0] = '\0';
    int rc = kir_metal_encode_batch(msl_path, src, n_tiles, ks, nw,
                                    q, words, err, sizeof(err));
    if (rc != 0) {
        fail(label, "kir_metal_encode_batch rc=%d error='%s'", rc, err);
        return 0;
    }
    return 1;
}

static int validate_batch(const char *label,
                          uint32_t n_tiles,
                          uint32_t ks,
                          uint32_t nw,
                          const float *src,
                          const int8_t *q,
                          const uint32_t *words) {
    const int before = g_failures;
    const size_t nq = (size_t)n_tiles * TILE_ELEMS;
    const size_t nw_total = (size_t)n_tiles * nw;
    size_t bad_q = 0;
    size_t nonzero_q = 0;
    int q_min = 127;
    int q_max = -128;
    int q_finite = 1;
    double mse = 0.0;

    for (size_t i = 0; i < nq; i++) {
        int v = (int)q[i];
        if (!isfinite((double)(float)v)) q_finite = 0;
        if (v < -127 || v > 127) bad_q++;
        if (v != 0) nonzero_q++;
        if (v < q_min) q_min = v;
        if (v > q_max) q_max = v;
        double d = (double)src[i] - (double)v;
        mse += d * d;
    }
    mse /= (double)nq;

    if (!q_finite) fail(label, "q contains non-finite values");
    if (bad_q != 0) fail(label, "%zu q bytes outside [-127,127]", bad_q);
    if (nonzero_q == 0) fail(label, "all q bytes are zero");
    if (q_min == q_max) fail(label, "q values are constant (%d)", q_min);
    if (!isfinite(mse)) fail(label, "MSE is non-finite");

    uint64_t nonzero_words = 0;
    uint64_t set_bits = 0;
    for (size_t i = 0; i < nw_total; i++) {
        uint32_t w = words[i];
        if (w != 0u) nonzero_words++;
        set_bits += (uint64_t)__builtin_popcount(w);
    }
    const uint64_t total_bits = (uint64_t)nw_total * 32u;
    if (nonzero_words == 0) fail(label, "all packed words are zero");
    if (set_bits == 0 || set_bits == total_bits) {
        fail(label, "packed word bits degenerate (set=%llu/%llu)",
             (unsigned long long)set_bits, (unsigned long long)total_bits);
    }

    printf("PASS %-22s tiles=%u ks=%u nw=%u mse=%.4f q=[%d,%d] "
           "q_nonzero=%llu/%zu words_nonzero=%llu/%zu bits=%llu/%llu w0=0x%08x\n",
           label, n_tiles, ks, nw, mse, q_min, q_max,
           (unsigned long long)nonzero_q, nq,
           (unsigned long long)nonzero_words, nw_total,
           (unsigned long long)set_bits,
           (unsigned long long)total_bits,
           words[0]);
    return g_failures == before;
}

static int check_single_vs_multi(const char *tag,
                                 const char *msl_path,
                                 const float *src,
                                 uint32_t n_tiles,
                                 uint32_t ks,
                                 uint32_t nw,
                                 const int8_t *multi_q,
                                 const uint32_t *multi_words) {
    int ok = 1;
    int8_t *q1 = malloc(TILE_ELEMS);
    uint32_t *w1 = malloc((size_t)nw * sizeof(uint32_t));
    if (q1 == NULL || w1 == NULL) {
        fail(tag, "host allocation failed");
        free(q1);
        free(w1);
        return 0;
    }

    for (uint32_t t = 0; t < n_tiles; t++) {
        char label[96];
        snprintf(label, sizeof(label), "%s.1tile.t%u", tag, t);
        memset(q1, 0x80, TILE_ELEMS); /* -128 never emitted by the kernel */
        memset(w1, 0, (size_t)nw * sizeof(uint32_t));
        if (!encode(label, msl_path, src + (size_t)t * TILE_ELEMS, 1, ks, nw,
                    q1, w1)) {
            ok = 0;
            continue;
        }
        if (memcmp(q1, multi_q + (size_t)t * TILE_ELEMS, TILE_ELEMS) != 0) {
            fail(tag, "tile %u q differs between one-tile and multi-tile dispatch", t);
            ok = 0;
        }
        if (memcmp(w1, multi_words + (size_t)t * nw,
                   (size_t)nw * sizeof(uint32_t)) != 0) {
            fail(tag, "tile %u words differ between one-tile and multi-tile dispatch", t);
            ok = 0;
        }
    }

    free(q1);
    free(w1);
    if (ok) {
        printf("PASS %-22s one-tile == multi-tile for %u tiles\n", tag, n_tiles);
    }
    return ok;
}

static int run_codec(const char *msl_path,
                     uint32_t n_tiles,
                     uint32_t ks,
                     uint32_t nw,
                     const float *src,
                     int8_t *q,
                     uint32_t *words,
                     char *tag_out,
                     size_t tag_cap) {
    snprintf(tag_out, tag_cap, "u24_ks%u_nw%u", ks, nw);
    const size_t q_bytes = (size_t)n_tiles * TILE_ELEMS;
    const size_t w_bytes = (size_t)n_tiles * nw * sizeof(uint32_t);
    memset(q, 0x80, q_bytes);
    memset(words, 0, w_bytes);

    if (!encode(tag_out, msl_path, src, n_tiles, ks, nw, q, words)) return 0;
    int ok = validate_batch(tag_out, n_tiles, ks, nw, src, q, words);

    if (!check_single_vs_multi(tag_out, msl_path, src, n_tiles, ks, nw,
                               q, words)) {
        ok = 0;
    }
    return ok;
}

int main(int argc, char **argv) {
    const char *msl_path =
        (argc > 1) ? argv[1]
                   : "../../kernels/metal/quant/viterbi_u24_k2p5.metal";
    const uint32_t n_tiles = MULTI_TILES;
    const uint32_t ks10 = 10, nw10 = 20;
    const uint32_t ks12 = 12, nw12 = 24;

    float *src = malloc((size_t)n_tiles * TILE_ELEMS * sizeof(float));
    int8_t *q10 = malloc((size_t)n_tiles * TILE_ELEMS);
    int8_t *q12 = malloc((size_t)n_tiles * TILE_ELEMS);
    uint32_t *w10 = malloc((size_t)n_tiles * nw10 * sizeof(uint32_t));
    uint32_t *w12 = malloc((size_t)n_tiles * nw12 * sizeof(uint32_t));
    if (src == NULL || q10 == NULL || q12 == NULL ||
        w10 == NULL || w12 == NULL) {
        fprintf(stderr, "FAIL: host allocation failed\n");
        free(src); free(q10); free(q12); free(w10); free(w12);
        return 1;
    }
    fill_src(src, n_tiles);

    char tag10[64], tag12[64];
    int ok10 = run_codec(msl_path, n_tiles, ks10, nw10, src, q10, w10,
                         tag10, sizeof(tag10));
    int ok12 = run_codec(msl_path, n_tiles, ks12, nw12, src, q12, w12,
                         tag12, sizeof(tag12));

    size_t diff_words = 0;
    size_t diff_q = 0;
    const uint32_t common_nw = nw10 < nw12 ? nw10 : nw12;
    for (uint32_t t = 0; t < n_tiles; t++) {
        for (uint32_t j = 0; j < common_nw; j++) {
            if (w10[(size_t)t * nw10 + j] != w12[(size_t)t * nw12 + j]) {
                diff_words++;
            }
        }
        for (uint32_t i = 0; i < TILE_ELEMS; i++) {
            if (q10[(size_t)t * TILE_ELEMS + i] !=
                q12[(size_t)t * TILE_ELEMS + i]) {
                diff_q++;
            }
        }
    }
    if (diff_words == 0) {
        fail("ks10_vs_ks12", "ks=10 and ks=12 produced identical common words");
    } else if (diff_q == 0) {
        fail("ks10_vs_ks12", "ks=10 and ks=12 produced identical q");
    } else {
        printf("PASS %-22s differing_words=%zu/%zu differing_q=%zu/%zu "
               "w10[0]=0x%08x w12[0]=0x%08x\n",
               "ks10_vs_ks12", diff_words, (size_t)n_tiles * common_nw,
               diff_q, (size_t)n_tiles * TILE_ELEMS, w10[0], w12[0]);
    }

    free(src);
    free(q10);
    free(q12);
    free(w10);
    free(w12);

    if (g_failures != 0) {
        fprintf(stderr, "RESULT: FAIL (%d failures)\n", g_failures);
        return 1;
    }
    printf("RESULT: PASS\n");
    (void)ok10;
    (void)ok12;
    return 0;
}
