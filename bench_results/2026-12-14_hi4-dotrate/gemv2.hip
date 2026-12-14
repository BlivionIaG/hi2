#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>

template <int T>
__global__ void g4(const uint32_t *w, const uint32_t *a, const float *gs,
                   float *y, int N, int K) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int row = blockIdx.x * (blockDim.x >> 5) + warp;
  if (row >= N) return;
  const int words = K / 8;            // packed int4 words per row
  const int rounds = words / 32;
  int acc[T]; float accf[T];
  #pragma unroll
  for (int t = 0; t < T; t++) { acc[t] = 0; accf[t] = 0.f; }
  const int wrow = row * words;
  for (int r = 0; r < rounds; r++) {
    const int wi = r * 32 + lane;     // coalesced: 32 consecutive words
    const uint32_t ww = w[wrow + wi];
    const int g = wi >> 2;            // 4 words = one 32-weight group
    const float s = gs[row * (K / 32) + g];
    #pragma unroll
    for (int t = 0; t < T; t++) {
      acc[t] = __builtin_amdgcn_sdot8(a[t * words + wi], ww, acc[t], false);
      accf[t] = fmaf((float)acc[t], s, accf[t]);
      acc[t] = 0;
    }
  }
  #pragma unroll
  for (int t = 0; t < T; t++) {
    float v = accf[t];
    for (int off = 16; off; off >>= 1) v += __shfl_down(v, off);
    if (lane == 0) y[t * N + row] = v;
  }
}

template <int T>
__global__ void g8(const uint32_t *w, const uint32_t *a, const float *gs,
                   float *y, int N, int K) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int row = blockIdx.x * (blockDim.x >> 5) + warp;
  if (row >= N) return;
  const int words = K / 4;            // packed int8 words per row
  const int rounds = words / 32;
  int acc[T]; float accf[T];
  #pragma unroll
  for (int t = 0; t < T; t++) { acc[t] = 0; accf[t] = 0.f; }
  const int wrow = row * words;
  for (int r = 0; r < rounds; r++) {
    const int wi = r * 32 + lane;
    const uint32_t ww = w[wrow + wi];
    const int g = wi >> 3;            // 8 int8 words = one 32-weight group
    const float s = gs[row * (K / 32) + g];
    #pragma unroll
    for (int t = 0; t < T; t++) {
      acc[t] = __builtin_amdgcn_sdot4(a[t * words + wi], ww, acc[t], false);
      accf[t] = fmaf((float)acc[t], s, accf[t]);
      acc[t] = 0;
    }
  }
  #pragma unroll
  for (int t = 0; t < T; t++) {
    float v = accf[t];
    for (int off = 16; off; off >>= 1) v += __shfl_down(v, off);
    if (lane == 0) y[t * N + row] = v;
  }
}

template <typename K>
static float bench(K k, int N, int Kd, int blocks, int threads, int reps,
                   const uint32_t *w, const uint32_t *a, const float *gs, float *y) {
  hipEvent_t s, e; hipEventCreate(&s); hipEventCreate(&e);
  k<<<blocks, threads>>>(w, a, gs, y, N, Kd); hipDeviceSynchronize();
  hipEventRecord(s);
  for (int r = 0; r < reps; r++) k<<<blocks, threads>>>(w, a, gs, y, N, Kd);
  hipEventRecord(e); hipEventSynchronize(e);
  float ms; hipEventElapsedTime(&ms, s, e); return ms / reps;
}

template <int T>
static void run(int N, int K, int reps) {
  const int threads = 256, blocks = (N + 7) / 8;
  std::vector<uint32_t> w4((size_t)N * (K / 8), 0x12345678u);
  std::vector<uint32_t> w8((size_t)N * (K / 4), 0x76543210u);
  std::vector<uint32_t> a4((size_t)T * (K / 8), 0x0fedcba9u);
  std::vector<uint32_t> a8((size_t)T * (K / 4), 0x1a2b3c4du);
  std::vector<float> gs((size_t)N * (K / 32), 0.5f);
  float *y; hipMalloc(&y, (size_t)T * N * 4);
  uint32_t *d4, *d8, *da4, *da8; float *dg;
  hipMalloc(&d4, w4.size() * 4); hipMalloc(&d8, w8.size() * 4);
  hipMalloc(&da4, a4.size() * 4); hipMalloc(&da8, a8.size() * 4);
  hipMalloc(&dg, gs.size() * 4);
  hipMemcpy(d4, w4.data(), w4.size() * 4, hipMemcpyHostToDevice);
  hipMemcpy(d8, w8.data(), w8.size() * 4, hipMemcpyHostToDevice);
  hipMemcpy(da4, a4.data(), a4.size() * 4, hipMemcpyHostToDevice);
  hipMemcpy(da8, a8.data(), a8.size() * 4, hipMemcpyHostToDevice);
  hipMemcpy(dg, gs.data(), gs.size() * 4, hipMemcpyHostToDevice);
  float m4 = bench(g4<T>, N, K, blocks, threads, reps, d4, da4, dg, y);
  float m8 = bench(g8<T>, N, K, blocks, threads, reps, d8, da8, dg, y);
  double macs = (double)N * K * T;
  double wb4 = (double)N * K / 2.0 / 1e9, wb8 = (double)N * K / 1e9;
  printf("T=%d N=%5d K=%4d | int4 %.4f ms %7.1f GMAC/s %6.0f GB/s | int8 %.4f ms %7.1f GMAC/s %6.0f GB/s | %.2fx\n",
         T, N, K, m4, macs / m4 / 1e6, wb4 / (m4 / 1e3), m8, macs / m8 / 1e6, wb8 / (m8 / 1e3),
         m8 / m4);
  hipFree(y); hipFree(d4); hipFree(d8); hipFree(da4); hipFree(da8); hipFree(dg);
}

int main() {
  hipDeviceProp_t p; hipGetDeviceProperties(&p, 0);
  printf("device: %s CU=%d clock=%d kHz\n", p.name, p.multiProcessorCount, p.clockRate);
  run<1>(18432, 2560, 30); run<1>(2560, 9216, 30); run<1>(12288, 2560, 30); run<1>(2560, 4096, 30);
  run<8>(18432, 2560, 10); run<8>(2560, 9216, 10); run<8>(12288, 2560, 10); run<8>(2560, 4096, 10);
  return 0;
}
