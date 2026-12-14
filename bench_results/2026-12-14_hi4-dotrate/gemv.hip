#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>

__global__ void gemv4(const uint32_t *w, const uint32_t *a, const float *gs,
                      float *y, int N, int K) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int row = blockIdx.x * (blockDim.x >> 5) + warp;
  if (row >= N) return;
  const int wpl = (K / 8) / 32;   // words per lane
  const int gpl = wpl / 4;        // groups of 32 weights per lane
  const int wbase = row * (K / 8) + lane * wpl;
  const int abase = lane * wpl;
  int acc = 0;
  float accf = 0.f;
  for (int j = 0; j < wpl; j++) {
    acc = __builtin_amdgcn_sdot8(a[abase + j], w[wbase + j], acc, false);
    if ((j & 3) == 3) {
      accf += acc * gs[row * (K / 32) + lane * gpl + (j >> 2)];
      acc = 0;
    }
  }
  for (int off = 16; off; off >>= 1) accf += __shfl_down(accf, off);
  if (lane == 0) y[row] = accf;
}

__global__ void gemv8(const uint32_t *w, const uint32_t *a, const float *gs,
                      float *y, int N, int K) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int row = blockIdx.x * (blockDim.x >> 5) + warp;
  if (row >= N) return;
  const int wpl = (K / 4) / 32;   // int8 words per lane
  const int gpl = wpl / 8;        // group of 32 = 8 words
  const int wbase = row * (K / 4) + lane * wpl;
  const int abase = lane * wpl;
  int acc = 0;
  float accf = 0.f;
  for (int j = 0; j < wpl; j++) {
    acc = __builtin_amdgcn_sdot4(a[abase + j], w[wbase + j], acc, false);
    if ((j & 7) == 7) {
      accf += acc * gs[row * (K / 32) + lane * gpl + (j >> 3)];
      acc = 0;
    }
  }
  for (int off = 16; off; off >>= 1) accf += __shfl_down(accf, off);
  if (lane == 0) y[row] = accf;
}

template <typename K>
static float bench(K k, int N, int Kdim, int blocks, int threads, int reps,
                   const uint32_t *w, const uint32_t *a, const float *gs, float *y) {
  hipEvent_t s, e; hipEventCreate(&s); hipEventCreate(&e);
  k<<<blocks, threads>>>(w, a, gs, y, N, Kdim);
  hipDeviceSynchronize();
  hipEventRecord(s);
  for (int r = 0; r < reps; r++) k<<<blocks, threads>>>(w, a, gs, y, N, Kdim);
  hipEventRecord(e); hipEventSynchronize(e);
  float ms; hipEventElapsedTime(&ms, s, e); return ms / reps;
}

static void run(int N, int K, int reps) {
  const int threads = 256;  // 8 warps -> 8 rows/wg
  const int blocks = (N + 7) / 8;
  std::vector<uint32_t> w4((size_t)N * (K / 8), 0x12345678u);
  std::vector<uint32_t> w8((size_t)N * (K / 4), 0x12345678u);
  std::vector<uint32_t> a4(K / 8, 0x0fedcba9u), a8(K / 4, 0x0fedcba9u);
  std::vector<float> gs((size_t)N * (K / 32), 0.5f);
  float *y; hipMalloc(&y, N * sizeof(float));
  uint32_t *d4, *d8, *da4, *da8; float *dg;
  hipMalloc(&d4, w4.size() * 4); hipMalloc(&d8, w8.size() * 4);
  hipMalloc(&da4, a4.size() * 4); hipMalloc(&da8, a8.size() * 4);
  hipMalloc(&dg, gs.size() * 4);
  hipMemcpy(d4, w4.data(), w4.size() * 4, hipMemcpyHostToDevice);
  hipMemcpy(d8, w8.data(), w8.size() * 4, hipMemcpyHostToDevice);
  hipMemcpy(da4, a4.data(), a4.size() * 4, hipMemcpyHostToDevice);
  hipMemcpy(da8, a8.data(), a8.size() * 4, hipMemcpyHostToDevice);
  hipMemcpy(dg, gs.data(), gs.size() * 4, hipMemcpyHostToDevice);
  float m4 = bench(gemv4, N, K, blocks, threads, reps, d4, da4, dg, y);
  float m8 = bench(gemv8, N, K, blocks, threads, reps, d8, da8, dg, y);
  double macs = (double)N * K;
  double gb4 = (double)N * K / 2.0 / 1e9, gb8 = (double)N * K / 1e9;
  printf("N=%5d K=%4d  int4 %.3f ms  %.1f GMAC/s  %.0f GB/s | int8 %.3f ms  %.1f GMAC/s  %.0f GB/s | MAC ratio %.2fx\n",
         N, K, m4, macs / m4 / 1e6, gb4 / (m4 / 1e3), m8, macs / m8 / 1e6, gb8 / (m8 / 1e3),
         m8 / m4);
  hipFree(y); hipFree(d4); hipFree(d8); hipFree(da4); hipFree(da8); hipFree(dg);
}

int main() {
  hipDeviceProp_t p; hipGetDeviceProperties(&p, 0);
  printf("device: %s CU=%d clock=%d kHz\n", p.name, p.multiProcessorCount, p.clockRate);
  run(2048, 2048, 30);
  run(8192, 8192, 10);
  return 0;
}
