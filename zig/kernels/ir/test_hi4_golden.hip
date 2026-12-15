// Golden test for the HIX2-KIR HI4 v0 kernels (gfx1030).
// 1. prep_sums / GEMM / escaped-column correction / A8 escaped-row GEMM
//    for stage-2 group sizes 32 and 16.
// 2. act_quant: signed-Hadamard-128 + per-group asym int4, group 32 plain and
//    group 16 with the 9-pair QAD search, plus escaped-column fp16 capture.
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hix2_hi4_codec.h"
#include "hix2_kir_quant.h"

#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { \
    printf("HIP error %s at %s:%d\n", hipGetErrorString(e), __FILE__, __LINE__); exit(1); } } while (0)

static int nib(uint32_t w, int j) { int q = (w >> (4 * j)) & 0xF; return q >= 8 ? q - 16 : q; }
static uint32_t pack_nib(const int q[8]) {
    uint32_t w = 0;
    for (int j = 0; j < 8; ++j) w |= (uint32_t)(q[j] & 0xF) << (4 * j);
    return w;
}
static int rnd_nib(void) { return (rand() % 16) - 8 + ((rand() % 16) == 0); }
static float half2float(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1F, m = h & 0x3FF;
    uint32_t b;
    if (e == 0) {
        if (m == 0) b = s;
        else { int sh = 0; while (!(m & 0x400)) { m <<= 1; ++sh; } m &= 0x3FF;
               b = s | ((uint32_t)(127 - 15 - sh) << 23) | (m << 13); }
    } else if (e == 31) b = s | 0x7F800000u | (m << 13);
    else b = s | ((e - 15 + 127) << 23) | (m << 13);
    float f; memcpy(&f, &b, 4); return f;
}
static uint16_t float2half(float f) {
    uint32_t b; memcpy(&b, &f, 4);
    uint32_t s = (b >> 16) & 0x8000u;
    int e = (int)((b >> 23) & 0xFF) - 127 + 15;
    uint32_t m = b & 0x7FFFFF;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7C00u);
    return (uint16_t)(s | ((uint32_t)e << 10) | (m >> 13));
}
static int8_t signe4m3(unsigned char b) {
    return (int8_t)(b & 0x80u ? -1 : 1);
}
static int clamp_i4(int q) { return q < -8 ? -8 : (q > 7 ? 7 : q); }
static int host_clamp(int x, int lo, int hi) { return x < lo ? lo : (x > hi ? hi : x); }

// ---------------------------------------------------------------------------
// 1. GEMM + escapes for one group size
// ---------------------------------------------------------------------------
static int test_gemm(int group) {
    const int M = 5, K = 128, N = 7;
    const int KW = K / 8, G = K / group;
    const int ER = 2, EC = 3;
    const int esc_rows[2] = {1, 5};
    const int esc_cols[3] = {3, 40, 100};
    uint32_t* hw = (uint32_t*)calloc((size_t)N * KW, sizeof(uint32_t));
    uint32_t* ha = (uint32_t*)malloc(sizeof(uint32_t) * M * KW);
    int32_t* hsum = (int32_t*)malloc(sizeof(int32_t) * N * G);
    float* hsa = (float*)malloc(sizeof(float) * M * G);
    float* hzp = (float*)malloc(sizeof(float) * M * G);
    uint16_t* hs1 = (uint16_t*)malloc(sizeof(uint16_t) * N);
    uint8_t* hs2 = (uint8_t*)malloc(sizeof(uint8_t) * N * G);
    int8_t* hesc_w8 = (int8_t*)calloc((size_t)N * EC, sizeof(int8_t));
    uint16_t* hesc_x = (uint16_t*)malloc(sizeof(uint16_t) * M * EC);
    uint16_t* hesc_scale = (uint16_t*)malloc(sizeof(uint16_t) * EC);
    int8_t* hesc_row_w8 = (int8_t*)malloc(sizeof(int8_t) * ER * K);
    int32_t* hesc_row_sumq = (int32_t*)malloc(sizeof(int32_t) * ER * G);
    float* href = (float*)malloc(sizeof(float) * M * N);
    float* hout = (float*)malloc(sizeof(float) * M * N);
    srand(7 + group);
    for (int r = 0; r < N; ++r) {
        hs1[r] = float2half(0.5f + 0.1f * (float)(rand() % 5));
        for (int w = 0; w < KW; ++w) {
            int q[8]; for (int j = 0; j < 8; ++j) q[j] = rnd_nib();
            hw[r * KW + w] = pack_nib(q);
        }
        for (int g = 0; g < G; ++g) hs2[r * G + g] = (uint8_t)(rand() % 120);
    }
    // Zero escaped rows and escaped columns in the int4 stream (wire rule).
    for (int e = 0; e < ER; ++e)
        for (int w = 0; w < KW; ++w) hw[esc_rows[e] * KW + w] = 0u;
    for (int w = 0; w < KW; ++w) {
        int vals[8];
        for (int j = 0; j < 8; ++j) vals[j] = nib(hw[w], j);
        for (int e = 0; e < EC; ++e) {
            int c = esc_cols[e];
            if (c / 8 == w) vals[c % 8] = 0;
        }
        hw[w] = pack_nib(vals);
    }
    // Escaped column data (zero on escaped rows).
    for (int e = 0; e < EC; ++e) {
        hesc_scale[e] = float2half(0.02f + 0.01f * (float)(rand() % 4));
        for (int r = 0; r < N; ++r) hesc_w8[r * EC + e] = (int8_t)(rnd_nib() * 10);
    }
    for (int e = 0; e < ER; ++e)
        for (int c = 0; c < EC; ++c) hesc_w8[esc_rows[e] * EC + c] = 0;
    // Escaped row data (full int8 rows) and their group scales reuse hs2.
    for (int e = 0; e < ER; ++e) {
        hs2[esc_rows[e] * G + 0] = hs2[esc_rows[e] * G + 0]; // keep random E4M3 bytes
        for (int k = 0; k < K; ++k)
            hesc_row_w8[e * K + k] = (int8_t)((rand() % 255) - 127);
    }
    for (int m = 0; m < M; ++m) {
        for (int w = 0; w < KW; ++w) {
            int q[8]; for (int j = 0; j < 8; ++j) q[j] = rnd_nib();
            ha[m * KW + w] = pack_nib(q);
        }
        for (int g = 0; g < G; ++g) {
            hsa[m * G + g] = 0.25f + 0.01f * (float)(rand() % 10);
            hzp[m * G + g] = 0.1f * (float)((rand() % 7) - 3);
        }
        for (int e = 0; e < EC; ++e)
            hesc_x[m * EC + e] = float2half(0.3f * ((float)rand() / (float)RAND_MAX - 0.5f));
    }
    // CPU sumq for int4 rows and int8 escaped rows.
    for (int r = 0; r < N; ++r)
        for (int g = 0; g < G; ++g) {
            int s = 0;
            const int w0 = g * (group / 8), w1 = w0 + (group / 8);
            for (int w = w0; w < w1; ++w)
                for (int j = 0; j < 8; ++j) s += nib(hw[r * KW + w], j);
            hsum[r * G + g] = s;
        }
    for (int e = 0; e < ER; ++e)
        for (int g = 0; g < G; ++g) {
            int s = 0;
            for (int k = g * group; k < (g + 1) * group; ++k)
                s += hesc_row_w8[e * K + k];
            hesc_row_sumq[e * G + g] = s;
        }
    // CPU reference.
    for (int m = 0; m < M; ++m)
        for (int r = 0; r < N; ++r) {
            float y = 0.f;
            for (int g = 0; g < G; ++g) {
                int acc = 0;
                const int w0 = g * (group / 8), w1 = w0 + (group / 8);
                for (int w = w0; w < w1; ++w) {
                    uint32_t wa = hw[r * KW + w], aa = ha[m * KW + w];
                    for (int j = 0; j < 8; ++j) acc += nib(wa, j) * nib(aa, j);
                }
                float s2 = hix2_kir::hi4_e4m3_to_f32(hs2[r * G + g]);
                y += half2float(hs1[r]) * s2 *
                     (hsa[m * G + g] * (float)acc + hzp[m * G + g] * (float)hsum[r * G + g]);
            }
            for (int e = 0; e < EC; ++e)
                y += half2float(hesc_x[m * EC + e]) * half2float(hesc_scale[e]) *
                     (float)hesc_w8[r * EC + e];
            href[m * N + r] = y;
        }
    // Overwrite escaped rows with the A8-row path reference.
    for (int m = 0; m < M; ++m)
        for (int e = 0; e < ER; ++e) {
            int r = esc_rows[e];
            float y = 0.f;
            for (int g = 0; g < G; ++g) {
                int acc = 0;
                for (int k = g * group; k < (g + 1) * group; ++k) {
                    int w = k / 8, j = k % 8;
                    acc += nib(ha[m * KW + w], j) * (int)hesc_row_w8[e * K + k];
                }
                float s2 = hix2_kir::hi4_e4m3_to_f32(hs2[r * G + g]);
                y += half2float(hs1[r]) * s2 *
                     (hsa[m * G + g] * (float)acc +
                      hzp[m * G + g] * (float)hesc_row_sumq[e * G + g]);
            }
            href[m * N + r] = y;
        }

    uint64_t dw, da, ds, dsa, dzp, ds1, ds2, dout, dex_x, dex_w8, dex_sc, derows, derow_w8, derow_sq;
    CK(hipMalloc((void**)&dw, sizeof(uint32_t) * N * KW));
    CK(hipMalloc((void**)&da, sizeof(uint32_t) * M * KW));
    CK(hipMalloc((void**)&ds, sizeof(int32_t) * N * G));
    CK(hipMalloc((void**)&dsa, sizeof(float) * M * G));
    CK(hipMalloc((void**)&dzp, sizeof(float) * M * G));
    CK(hipMalloc((void**)&ds1, sizeof(uint16_t) * N));
    CK(hipMalloc((void**)&ds2, sizeof(uint8_t) * N * G));
    CK(hipMalloc((void**)&dout, sizeof(float) * M * N));
    CK(hipMalloc((void**)&dex_x, sizeof(uint16_t) * M * EC));
    CK(hipMalloc((void**)&dex_w8, sizeof(int8_t) * N * EC));
    CK(hipMalloc((void**)&dex_sc, sizeof(uint16_t) * EC));
    CK(hipMalloc((void**)&derows, sizeof(int32_t) * ER));
    CK(hipMalloc((void**)&derow_w8, sizeof(int8_t) * ER * K));
    CK(hipMalloc((void**)&derow_sq, sizeof(int32_t) * ER * G));
    CK(hipMemcpy((void*)dw, hw, sizeof(uint32_t) * N * KW, hipMemcpyHostToDevice));
    CK(hipMemcpy((void*)da, ha, sizeof(uint32_t) * M * KW, hipMemcpyHostToDevice));
    CK(hipMemcpy((void*)dsa, hsa, sizeof(float) * M * G, hipMemcpyHostToDevice));
    CK(hipMemcpy((void*)dzp, hzp, sizeof(float) * M * G, hipMemcpyHostToDevice));
    CK(hipMemcpy((void*)ds1, hs1, sizeof(uint16_t) * N, hipMemcpyHostToDevice));
    CK(hipMemcpy((void*)ds2, hs2, sizeof(uint8_t) * N * G, hipMemcpyHostToDevice));
    CK(hipMemcpy((void*)dex_x, hesc_x, sizeof(uint16_t) * M * EC, hipMemcpyHostToDevice));
    CK(hipMemcpy((void*)dex_w8, hesc_w8, sizeof(int8_t) * N * EC, hipMemcpyHostToDevice));
    CK(hipMemcpy((void*)dex_sc, hesc_scale, sizeof(uint16_t) * EC, hipMemcpyHostToDevice));
    CK(hipMemcpy((void*)derows, esc_rows, sizeof(int32_t) * ER, hipMemcpyHostToDevice));
    CK(hipMemcpy((void*)derow_w8, hesc_row_w8, sizeof(int8_t) * ER * K, hipMemcpyHostToDevice));
    CK(hipMemcpy((void*)derow_sq, hesc_row_sumq, sizeof(int32_t) * ER * G, hipMemcpyHostToDevice));

    // prep_sums
    hix2_kir::Hix2Hi4PrepSumsArgs ps{};
    ps.wq_va = dw; ps.sumq_va = ds; ps.n_rows = N; ps.k_cols = K; ps.group = group;
    hipLaunchKernelGGL(hix2_hi4_prep_sums, dim3((N * G + 255) / 256), dim3(256), 0, 0, ps);
    CK(hipDeviceSynchronize());
    int32_t* gsum = (int32_t*)malloc(sizeof(int32_t) * N * G);
    CK(hipMemcpy(gsum, (void*)ds, sizeof(int32_t) * N * G, hipMemcpyDeviceToHost));
    int sum_bad = 0;
    for (int i = 0; i < N * G; ++i) if (gsum[i] != hsum[i]) ++sum_bad;
    if (sum_bad) { printf("prep_sums g%d mismatch %d\n", group, sum_bad); return 1; }

    // prep_esc_sums
    hix2_kir::Hix2Hi4PrepEscSumsArgs pes{};
    pes.esc_w8_va = derow_w8; pes.esc_sumq_va = derow_sq;
    pes.n_esc_rows = ER; pes.k_cols = K; pes.group = group;
    hipLaunchKernelGGL(hix2_hi4_prep_esc_sums, dim3((ER * G + 255) / 256), dim3(256), 0, 0, pes);
    CK(hipDeviceSynchronize());
    int32_t* gesum = (int32_t*)malloc(sizeof(int32_t) * ER * G);
    CK(hipMemcpy(gesum, (void*)derow_sq, sizeof(int32_t) * ER * G, hipMemcpyDeviceToHost));
    for (int i = 0; i < ER * G; ++i)
        if (gesum[i] != hesc_row_sumq[i]) { printf("prep_esc_sums g%d mismatch\n", group); return 1; }

    // main GEMM with escaped columns
    hix2_kir::KirHi4GemmArgs p{};
    p.wq_va = dw; p.s1_va = ds1; p.s2_va = ds2; p.sumq_va = ds;
    p.aq_va = da; p.sa_va = dsa; p.zp_va = dzp; p.out_va = dout;
    p.m_tokens = M; p.n_rows = N; p.k_cols = K; p.ldo = N; p.out_f32 = 1;
    p.group = group; p.n_esc_cols = EC;
    p.esc_x_va = dex_x; p.esc_w8_va = dex_w8; p.esc_scale_va = dex_sc;
    hipLaunchKernelGGL(hix2_hi4_gemm, dim3((N + 31) / 32, (M + 31) / 32), dim3(256), 0, 0, p);
    CK(hipDeviceSynchronize());

    // escaped rows overwrite
    hix2_kir::Hix2Hi4EscRowsGemmArgs er{};
    er.esc_rows_va = derows; er.esc_w8_va = derow_w8; er.esc_sumq_va = derow_sq;
    er.s1_va = ds1; er.s2_va = ds2; er.aq_va = da; er.sa_va = dsa; er.zp_va = dzp;
    er.out_va = dout; er.m_tokens = M; er.n_esc_rows = ER; er.n_rows = N;
    er.k_cols = K; er.ldo = N; er.out_f32 = 1; er.group = group;
    hipLaunchKernelGGL(hix2_hi4_esc_rows_gemm, dim3((ER + 31) / 32, (M + 31) / 32), dim3(256), 0, 0, er);
    CK(hipDeviceSynchronize());
    CK(hipMemcpy(hout, (void*)dout, sizeof(float) * M * N, hipMemcpyDeviceToHost));

    float maxerr = 0.f, maxrel = 0.f;
    int bad_at = -1;
    for (int i = 0; i < M * N; ++i) {
        const float e = fabsf(hout[i] - href[i]);
        const float rel = e / (fabsf(href[i]) + 1.0f);
        if (rel > maxrel) { maxrel = rel; bad_at = i; maxerr = e; }
    }
    printf("gemm g%d (with esc rows/cols) max rel err = %.6g (abs %.6g at %d: ref=%g gpu=%g)\n",
           group, maxrel, maxerr, bad_at, bad_at >= 0 ? href[bad_at] : 0.f,
           bad_at >= 0 ? hout[bad_at] : 0.f);
    if (!(maxrel < 2e-4f)) { printf("GEMM g%d FAIL\n", group); return 1; }
    free(hw); free(ha); free(hsum); free(hsa); free(hzp); free(hs1); free(hs2);
    free(hesc_w8); free(hesc_x); free(hesc_scale); free(hesc_row_w8);
    free(hesc_row_sumq); free(href); free(hout); free(gsum); free(gesum);
    return 0;
}

// ---------------------------------------------------------------------------
// 2. activation quant: plain g32 + escaped columns, QAD g16
// ---------------------------------------------------------------------------
static int test_act_quant(int group, int qad, int n_esc) {
    const int M = 2, K = 128;
    const int G = K / group;
    int esc_cols[2] = {5, 77};
    uint16_t* hx = (uint16_t*)malloc(sizeof(uint16_t) * M * K);
    int8_t* hsign = (int8_t*)malloc(sizeof(int8_t) * K);
    srand(11 + group + qad);
    for (int i = 0; i < K; ++i) hsign[i] = (rand() & 1) ? 1 : -1;
    for (int i = 0; i < M * K; ++i)
        hx[i] = float2half(0.5f * ((float)rand() / (float)RAND_MAX) - 0.25f);

    double rot[2][128];
    for (int m = 0; m < M; ++m) {
        for (int i = 0; i < 128; ++i)
            rot[m][i] = (double)half2float(hx[m * K + i]) * hsign[i];
        for (int h = 1; h < 128; h <<= 1)
            for (int i = 0; i < 128; i += 2 * h)
                for (int j = 0; j < h; ++j) {
                    double a = rot[m][i + j], b = rot[m][i + j + h];
                    rot[m][i + j] = a + b; rot[m][i + j + h] = a - b;
                }
        for (int i = 0; i < 128; ++i) rot[m][i] *= 0.08838834764831845;
    }

    uint64_t dx, dsign, daq, dsa, dzp, decols, dex;
    CK(hipMalloc((void**)&dx, sizeof(uint16_t) * M * K));
    CK(hipMalloc((void**)&dsign, sizeof(int8_t) * K));
    CK(hipMalloc((void**)&daq, sizeof(uint32_t) * M * K / 8));
    CK(hipMalloc((void**)&dsa, sizeof(float) * M * G));
    CK(hipMalloc((void**)&dzp, sizeof(float) * M * G));
    CK(hipMalloc((void**)&decols, sizeof(int32_t) * (n_esc > 0 ? n_esc : 1)));
    CK(hipMalloc((void**)&dex, sizeof(uint16_t) * M * (n_esc > 0 ? n_esc : 1)));
    CK(hipMemcpy((void*)dx, hx, sizeof(uint16_t) * M * K, hipMemcpyHostToDevice));
    CK(hipMemcpy((void*)dsign, hsign, sizeof(int8_t) * K, hipMemcpyHostToDevice));
    if (n_esc > 0)
        CK(hipMemcpy((void*)decols, esc_cols, sizeof(int32_t) * n_esc, hipMemcpyHostToDevice));
    hix2_kir::Hix2Hi4ActQuantArgs q{};
    q.x_va = dx; q.signs_va = dsign; q.aq_va = daq; q.sa_va = dsa; q.zp_va = dzp;
    q.m_tokens = M; q.k_cols = K; q.n_blocks = 1; q.group = group; q.qad = qad;
    q.n_esc_cols = n_esc; q.esc_cols_va = n_esc > 0 ? decols : 0ull;
    q.esc_x_va = n_esc > 0 ? dex : 0ull;
    hipLaunchKernelGGL(hix2_hi4_act_quant, dim3(1, M), dim3(32), 0, 0, q);
    CK(hipDeviceSynchronize());

    uint32_t haq[2][16]; float hsa[16]; float hzp[16];
    CK(hipMemcpy(haq, (void*)daq, sizeof(uint32_t) * M * K / 8, hipMemcpyDeviceToHost));
    CK(hipMemcpy(hsa, (void*)dsa, sizeof(float) * M * G, hipMemcpyDeviceToHost));
    CK(hipMemcpy(hzp, (void*)dzp, sizeof(float) * M * G, hipMemcpyDeviceToHost));

    // Per-group MSE check against the plain (non-QAD) CPU quantization and,
    // for QAD, the 9-pair CPU candidate minimum.
    double worst_gain = 1e30, tot_plain = 0.0, tot_dut = 0.0;
    for (int m = 0; m < M; ++m) {
        for (int g = 0; g < G; ++g) {
            double mn = 1e30, mx = -1e30;
            for (int i = 0; i < group; ++i) {
                double v = rot[m][g * group + i];
                mn = fmin(mn, v); mx = fmax(mx, v);
            }
            double sa0 = (mx - mn) / 15.0;
            if (!(sa0 > 0.0)) sa0 = 1e-6;
            const double mid = 0.5 * (mn + mx);
            const double zp0 = mid + 0.5 * sa0;
            double e_plain = 0.0, e_dut = 0.0, e_best = 1e30;
            for (int i = 0; i < group; ++i) {
                double v = rot[m][g * group + i];
                int qr = (int)rint((v - zp0) / sa0);
                qr = host_clamp(qr, -8, 7);
                double dp = sa0 * (double)qr + zp0;
                e_plain += (v - dp) * (v - dp);
                int w = (g * group + i) / 8, j = (g * group + i) % 8;
                double dq = (double)hsa[m * G + g] * (double)nib(haq[m][w], j) + (double)hzp[m * G + g];
                e_dut += (v - dq) * (v - dq);
            }
            if (qad != 0) {
                const double mults[3] = {0.9375, 1.0, 1.0625};
                const double shifts[3] = {-0.25, 0.0, 0.25};
                for (int mi = 0; mi < 3; ++mi)
                    for (int si = 0; si < 3; ++si) {
                        const double sc = sa0 * mults[mi];
                        const double zc = mid + (0.5 + shifts[si]) * sc;
                        double c = 0.0;
                        for (int i = 0; i < group; ++i) {
                            double v = rot[m][g * group + i];
                            int qr = host_clamp((int)rint((v - zc) / sc), -8, 7);
                            double d = sc * (double)qr + zc;
                            c += (v - d) * (v - d);
                        }
                        e_best = fmin(e_best, c);
                    }
            }
            if (qad == 0) {
                if (e_dut > e_plain + 1e-6) {
                    printf("act_quant g%d plain mse worse m=%d g=%d dut=%g plain=%g\n",
                           group, m, g, e_dut, e_plain);
                    return 1;
                }
            } else {
                if (e_dut > e_plain + 1e-6 || e_dut > e_best + 1e-5) {
                    printf("act_quant g%d QAD mse worse m=%d g=%d dut=%g plain=%g best=%g\n",
                           group, m, g, e_dut, e_plain, e_best);
                    return 1;
                }
            }
            const double gain = e_plain - e_dut;
            if (gain < worst_gain) worst_gain = gain;
            tot_plain += e_plain; tot_dut += e_dut;
        }
    }
    if (n_esc > 0) {
        uint16_t hex[2][2];
        CK(hipMemcpy(hex, (void*)dex, sizeof(uint16_t) * M * n_esc, hipMemcpyDeviceToHost));
        double emax = 0.0;
        for (int m = 0; m < M; ++m)
            for (int e = 0; e < n_esc; ++e) {
                const double ref = rot[m][esc_cols[e]];
                const double got = half2float(hex[m][e]);
                emax = fmax(emax, fabs(got - ref));
            }
        if (!(emax < 5e-3)) {
            printf("act_quant g%d esc-column max err %g\n", group, emax);
            return 1;
        }
        printf("  act g%d qad=%d esc cols max err=%.6g\n", group, qad, emax);
    }
    printf("act_quant g%d qad=%d worst per-group MSE reduction=%.6g total MSE %.6g -> %.6g\n",
           group, qad, worst_gain, tot_plain, tot_dut);
    free(hx); free(hsign);
    return 0;
}

int main() {
    if (test_gemm(32)) return 1;
    if (test_gemm(16)) return 1;
    if (test_act_quant(32, 0, 2)) return 1;
    if (test_act_quant(16, 1, 2)) return 1;
    printf("HI4 GOLDEN PASS\n");
    return 0;
}
