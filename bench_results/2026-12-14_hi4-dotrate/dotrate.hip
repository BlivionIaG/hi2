#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>

__global__ void k_dot8(uint32_t a, uint32_t b, int iters, int *out) {
  int a0=0,a1=0,a2=0,a3=0;
  for (int i=0;i<iters;i++) {
    a0=__builtin_amdgcn_sdot8(a,b,a0,false);
    a1=__builtin_amdgcn_sdot8(a,b,a1,false);
    a2=__builtin_amdgcn_sdot8(a,b,a2,false);
    a3=__builtin_amdgcn_sdot8(a,b,a3,false);
  }
  out[blockIdx.x*blockDim.x+threadIdx.x]=a0+a1+a2+a3;
}

__global__ void k_dot4(uint32_t a, uint32_t b, int iters, int *out) {
  int a0=0,a1=0,a2=0,a3=0;
  for (int i=0;i<iters;i++) {
    a0=__builtin_amdgcn_sdot4(a,b,a0,false);
    a1=__builtin_amdgcn_sdot4(a,b,a1,false);
    a2=__builtin_amdgcn_sdot4(a,b,a2,false);
    a3=__builtin_amdgcn_sdot4(a,b,a3,false);
  }
  out[blockIdx.x*blockDim.x+threadIdx.x]=a0+a1+a2+a3;
}

__global__ void k_fma(float a, float b, int iters, float *out) {
  float a0=0,a1=0,a2=0,a3=0;
  for (int i=0;i<iters;i++) {
    a0=fmaf(a,b,a0); a1=fmaf(a,b,a1); a2=fmaf(a,b,a2); a3=fmaf(a,b,a3);
  }
  out[blockIdx.x*blockDim.x+threadIdx.x]=a0+a1+a2+a3;
}

template <typename K>
static float bench(K k, int blocks, int threads, int iters, int *out) {
  hipEvent_t s,e; hipEventCreate(&s); hipEventCreate(&e);
  k<<<blocks,threads>>>(0x12345678u,0x0fedcba9u,iters,out); hipDeviceSynchronize();
  hipEventRecord(s);
  for (int r=0;r<5;r++) k<<<blocks,threads>>>(0x12345678u,0x0fedcba9u,iters,out);
  hipEventRecord(e); hipEventSynchronize(e);
  float ms; hipEventElapsedTime(&ms,s,e); return ms/5.0f;
}

int main() {
  int dev=0; hipSetDevice(dev);
  hipDeviceProp_t p; hipGetDeviceProperties(&p,dev);
  printf("device: %s  CU=%d clock=%d kHz\n",p.name,p.multiProcessorCount,p.clockRate);
  int blocks=1024, threads=128, iters=20000;
  int *out; hipMalloc(&out, blocks*threads*sizeof(int));
  float md8=bench(k_dot8,blocks,threads,iters,out);
  float md4=bench(k_dot4,blocks,threads,iters,out);
  double n=double(blocks)*threads*iters*4.0;
  printf("dot8: %.3f ms  %.3f G instr/s  %.3f G MAC/s\n",md8,n/md8/1e6,n*8/md8/1e6);
  printf("dot4: %.3f ms  %.3f G instr/s  %.3f G MAC/s\n",md4,n/md4/1e6,n*4/md4/1e6);
  printf("ratio MAC dot8/dot4: %.3f\n", (n*8/md8)/(n*4/md4));
  hipFree(out); return 0;
}
